#!/usr/bin/env python3
"""Speculative decoding in the resident engine, at the protocol level (token ids), on the real engine (loads the model).

    /data/locks/gpu-run model /data/venv/bin/python serve/tests/spec_engine_check.py [--file ud|ad] [--long]

Every case runs the same request sequence once with "speculation": "off" and once with "auto" (a reset in between,
so both start from the same state) and compares, at temperature 0:
  - the generated tokens (must be identical: verify rows use the decode arithmetic),
  - the reuse source / reused count of the probe request (like with like),
  - the state left behind: the first-token logits of a continuation request (logits_out; that request itself runs
    plain steps) must be bit-identical between the two modes (max |dlogit| 0).
Cases: cold prompt; prompt checkpoint (ring); live extension; decode checkpoint; prompt checkpoint from the SWA
snapshot (--long); stop_ids, max_tokens and end of turn landing anywhere in a verify round; cancel in the middle of a
generation (state valid: live reuse at the right position, continuation vs a cold run); an image prompt and a
follow-up turn; presence / frequency penalties + logit_bias (greedy); seeded sampling twice (auto and off).
Writes .scratch/spec_engine_check_<file>.json.
"""
import argparse
import base64
import hashlib
import json
import os
import sys
import time
import uuid

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import chat  # noqa: E402
from engine import EngineProcess  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
MODELS = {"ud": "/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf", "ad": "/data/models/Inkling-2-Mini-AD-Q4_K.gguf"}
TEMPLATE = "/data/models/inkling2-mini-orig/chat_template.jinja"
IMG = "/data/orinfer-vision-ref/img/chart.png"
SCR = os.path.join(ROOT, ".scratch")
VOCAB = 200058
EOG = 200006
RES = []


def gen(eng, inp, cancel_after=None, **kw):
    gid = uuid.uuid4().hex[:8]
    if isinstance(inp, list) and inp and isinstance(inp[0], int):
        inp = [{"ids": inp}]
    q = eng.generate(gid, dict(input=inp, **kw))
    toks, pre, done = [], None, None
    while True:
        ev = q.get(timeout=900)
        if ev["ev"] == "tok":
            toks.append(ev["t"])
            if cancel_after is not None and len(toks) == cancel_after:
                eng.cancel(gid)
        elif ev["ev"] == "prefill":
            pre = ev
        elif ev["ev"] in ("done", "error", "dead"):
            done = ev
            break
    eng.release(gid)
    if done["ev"] != "done":
        raise RuntimeError(done)
    fed = toks[:-1] if toks and done["reason"] == "stop" else toks
    return {"toks": toks, "fed": fed, "pre": pre, "done": done}


def reset(eng):
    eng.send({"op": "reset"})


def logits(path):
    return np.fromfile(path, dtype=np.float32)[:VOCAB]


def show(name, ok, detail):
    print("%-4s %-46s %s" % ("OK" if ok else "FAIL", name, detail), flush=True)
    RES.append({"case": name, "ok": bool(ok), "detail": detail})


def spec_brief(d):
    s = d["done"].get("spec") or {}
    return "%s r%d tpr %.2f acc %.2f plain %d" % (s.get("mode"), s.get("rounds", 0), s.get("tokens_per_round", 0), s.get("accept_rate", 0),
                                                  s.get("plain_steps", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="ud", choices=sorted(MODELS))
    ap.add_argument("--long", action="store_true", help="also the SWA-snapshot path (> 3072 positions)")
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "orinfer"))
    args = ap.parse_args()
    os.makedirs(SCR, exist_ok=True)
    eng = EngineProcess([args.bin, MODELS[args.file], "serve", "--ctx", "16384"], log_path=os.path.join(SCR, "spec_engine_check.log"))
    eng.start()
    if not eng.wait_ready(300):
        print("engine failed to start, see .scratch/spec_engine_check.log")
        return 1
    print("ready:", json.dumps(eng.ready_info.get("speculation")))
    tmpl = chat.ChatTemplate(TEMPLATE)
    tok = lambda msgs, effort="low": eng.tokenize([{"text": tmpl.render(msgs, reasoning_effort=effort)}])
    text = lambda s: eng.tokenize([{"text": s}])
    sysm = {"role": "system", "content": "You are a careful assistant. Answer briefly."}
    u1 = {"role": "user", "content": "Write a Python function that merges overlapping intervals, with a docstring."}
    ids1 = tok([sysm, u1])
    ids2 = tok([sysm, u1, {"role": "assistant", "content": "def merge(iv): ..."}, {"role": "user", "content": "Now add three unit tests."}])
    assert ids2[:len(ids1)] == ids1
    tail = text("<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>Thanks. Shorter?<|end_message|><|message_model|>")
    G = dict(temperature=0)
    fl = {m: os.path.join(SCR, "spec_%s.f32" % m) for m in ("off", "auto", "cold")}

    def both(name, setup, probe, cont=None, expect=None):
        """setup(mode) -> anything; probe(mode, setup_result) -> gen result; cont(mode, probe_result) -> ids of a
        continuation whose first-token logits (logits_out) compare the state left behind."""
        out = {}
        for m in ("off", "auto"):
            reset(eng)
            s = setup(m) if setup else None
            r = probe(m, s)
            if cont:
                c = gen(eng, cont(m, r), logits_out=fl[m], max_tokens=1, **G)
                r["cont_src"] = (c["pre"]["source"], c["pre"]["reused"])
            out[m] = r
        a, b = out["off"], out["auto"]
        same = a["toks"] == b["toks"]
        n = min(len(a["toks"]), len(b["toks"]))
        agree = next((i for i in range(n) if a["toks"][i] != b["toks"][i]), n)
        src_same = (a["pre"]["source"], a["pre"]["reused"]) == (b["pre"]["source"], b["pre"]["reused"])
        ok = same and src_same and a["done"]["gen_tokens"] == b["done"]["gen_tokens"] and a["done"]["pos"] == b["done"]["pos"]
        if expect:
            ok = ok and a["pre"]["source"] == expect
        det = "tokens %s (%d/%d), source %s/%d vs %s/%d, gen %d/%d, pos %d/%d, reason %s/%s | auto: %s" % (
            "identical" if same else "DIFFER", agree, max(len(a["toks"]), len(b["toks"])), a["pre"]["source"], a["pre"]["reused"],
            b["pre"]["source"], b["pre"]["reused"], a["done"]["gen_tokens"], b["done"]["gen_tokens"], a["done"]["pos"], b["done"]["pos"],
            a["done"]["reason"], b["done"]["reason"], spec_brief(b))
        if cont:
            la, lb = logits(fl["off"]), logits(fl["auto"])
            md = float(np.abs(la - lb).max())
            ok = ok and md == 0.0 and a["cont_src"] == b["cont_src"]
            det += " | continuation %s/%d: max|dlogit| %.3g" % (a["cont_src"][0], a["cont_src"][1], md)
        show(name, ok, det)
        return out

    # 1. cold prompt
    both("cold prompt, 128 tokens", None, lambda m, s: gen(eng, ids2, cache=False, max_tokens=128, speculation=m, **G),
         cont=lambda m, r: ids2 + r["fed"] + tail)
    # 2. prompt checkpoint, SWA window in the ring
    both("prompt checkpoint (ring)", lambda m: gen(eng, ids1, max_tokens=300, speculation=m, **G),
         lambda m, s: gen(eng, ids2, max_tokens=96, speculation=m, **G), cont=lambda m, r: ids2 + r["fed"] + tail, expect="prompt_ckpt")
    # 3. live extension
    out = {}
    for m in ("off", "auto"):
        reset(eng)
        r0 = gen(eng, ids2, max_tokens=64, speculation=m, **G)
        ids3 = ids2 + r0["fed"] + tail
        r = gen(eng, ids3, max_tokens=96, speculation=m, **G)
        c = gen(eng, ids3 + r["fed"] + tail, logits_out=fl[m], max_tokens=1, **G)
        out[m] = (r0, r, c)
    (a0, a, ac), (b0, b, bc) = out["off"], out["auto"]
    md = float(np.abs(logits(fl["off"]) - logits(fl["auto"])).max())
    show("live extension", a0["toks"] == b0["toks"] and a["toks"] == b["toks"] and a["pre"]["source"] == b["pre"]["source"] == "live"
         and a["pre"]["reused"] == b["pre"]["reused"] and md == 0.0 and ac["pre"]["source"] == bc["pre"]["source"] == "live",
         "tokens %s, source %s/%d vs %s/%d | continuation live/%d vs live/%d max|dlogit| %.3g | auto: %s" % (
             "identical" if a["toks"] == b["toks"] else "DIFFER", a["pre"]["source"], a["pre"]["reused"], b["pre"]["source"], b["pre"]["reused"],
             ac["pre"]["reused"], bc["pre"]["reused"], md, spec_brief(b)))
    # 4. decode checkpoint: diverge 600 tokens into a 700-token generation
    def setup4(m):
        return gen(eng, ids1, max_tokens=700, ignore_eos=True, speculation=m, **G)
    extra = text(" Wait, let me restate that.")
    out = {}
    for m in ("off", "auto"):
        reset(eng)
        s = setup4(m)
        ids4 = ids1 + s["fed"][:600] + extra
        r = gen(eng, ids4, max_tokens=96, speculation=m, **G)
        c = gen(eng, ids4 + r["fed"] + tail, logits_out=fl[m], max_tokens=1, **G)
        out[m] = (s, r, c)
    (a0, a, ac), (b0, b, bc) = out["off"], out["auto"]
    md = float(np.abs(logits(fl["off"]) - logits(fl["auto"])).max())
    show("decode checkpoint", a0["toks"] == b0["toks"] and a["toks"] == b["toks"] and a["pre"]["source"] == b["pre"]["source"] == "decode_ckpt"
         and a["pre"]["reused"] == b["pre"]["reused"] and md == 0.0,
         "700-token setup %s (auto: %s) | probe tokens %s, source %s/%d vs %s/%d | continuation max|dlogit| %.3g" % (
             "identical" if a0["toks"] == b0["toks"] else "DIFFER", spec_brief(b0), "identical" if a["toks"] == b["toks"] else "DIFFER",
             a["pre"]["source"], a["pre"]["reused"], b["pre"]["source"], b["pre"]["reused"], md))
    # 5. prompt checkpoint whose SWA window comes from the snapshot
    if args.long:
        both("prompt checkpoint (SWA snapshot)", lambda m: gen(eng, ids1, max_tokens=3200, ignore_eos=True, speculation=m, **G),
             lambda m, s: gen(eng, ids2, max_tokens=64, speculation=m, **G), cont=lambda m, r: ids2 + r["fed"] + tail, expect="prompt_ckpt")

    # 6. stop_ids landing anywhere in a round; 7. max_tokens; 8. end of turn
    reset(eng)
    ref = gen(eng, ids2, max_tokens=200, speculation="off", **G)["toks"]
    for k in (9, 22, 37, 51, 66):
        stop = next((ref[i] for i in range(k, len(ref)) if ref[i] not in ref[:i]), None)
        if stop is None:
            continue
        ks = ref.index(stop)
        r = both("stop_ids at token %d" % ks, None, lambda m, s: gen(eng, ids2, max_tokens=200, stop_ids=[stop], speculation=m, **G),
                 cont=lambda m, r: ids2 + r["fed"] + tail)
        b = r["auto"]
        if not (b["toks"] == ref[:ks + 1] and b["done"]["reason"] == "stop" and b["done"]["pos"] == len(ids2) + ks and b["cont_src"] == ("live", len(ids2) + ks)):
            show("stop_ids at token %d: exact tokens / position" % ks, False, "toks %d reason %s pos %d cont %s" % (
                len(b["toks"]), b["done"]["reason"], b["done"]["pos"], b["cont_src"]))
    for mt in (17, 30, 45, 61):
        r = both("max_tokens %d" % mt, None, lambda m, s: gen(eng, ids2, max_tokens=mt, speculation=m, **G),
                 cont=lambda m, r: ids2 + r["fed"] + tail)
        b = r["auto"]
        if not (b["toks"] == ref[:mt] and b["done"]["reason"] == "length" and b["done"]["pos"] == len(ids2) + mt and b["cont_src"] == ("live", len(ids2) + mt)):
            show("max_tokens %d: exact tokens / position" % mt, False, "toks %d reason %s pos %d" % (len(b["toks"]), b["done"]["reason"], b["done"]["pos"]))
    q8 = tok([{"role": "user", "content": "What is the capital of France? One word."}], effort="none")
    r = both("end of turn (EOG not fed)", None, lambda m, s: gen(eng, q8, max_tokens=400, speculation=m, **G),
             cont=lambda m, r: q8 + r["fed"] + text("<|content_model_end_sampling|><|message_user|><|content_text|>And Spain?<|end_message|><|message_model|>"))
    b = r["auto"]
    show("end of turn: EOG last, unfed", b["toks"][-1] == EOG and b["done"]["reason"] == "stop" and b["done"]["pos"] == len(q8) + len(b["toks"]) - 1,
         "%d tokens, last %d, pos %d (prompt %d)" % (len(b["toks"]), b["toks"][-1], b["done"]["pos"], len(q8)))

    # 9. cancel in the middle of an auto generation: the state is valid for the next turn
    reset(eng)
    longp = tok([{"role": "user", "content": "Write a long essay about the history of mathematics."}])
    r = gen(eng, longp, cancel_after=50, max_tokens=2000, speculation="auto", **G)
    pos_ok = r["done"]["reason"] == "cancel" and r["done"]["pos"] == len(longp) + len(r["toks"])
    ids9 = longp + r["toks"] + tail
    w = gen(eng, ids9, logits_out=fl["auto"], max_tokens=16, **G)
    c = gen(eng, ids9, cache=False, checkpoint=False, logits_out=fl["cold"], max_tokens=16, **G)
    la, lc = logits(fl["auto"]).astype(np.float64), logits(fl["cold"]).astype(np.float64)
    lsa, lsc = la - la.max() - np.log(np.exp(la - la.max()).sum()), lc - lc.max() - np.log(np.exp(lc - lc.max()).sum())
    kld = float((np.exp(lsc) * (lsc - lsa)).sum())
    n = min(len(w["toks"]), len(c["toks"]))
    agree = next((i for i in range(n) if w["toks"][i] != c["toks"][i]), n)
    show("cancel mid-generation, then reuse", pos_ok and w["pre"]["source"] == "live" and w["pre"]["reused"] == r["done"]["pos"] and la.argmax() == lc.argmax()
         and kld < 1e-2,
         "cancelled after %d tokens (%s), pos %d; next turn %s/%d; vs cold: KLD %.2e top1 %s greedy %d/%d" % (
             len(r["toks"]), spec_brief(r), r["done"]["pos"], w["pre"]["source"], w["pre"]["reused"], kld,
             "same" if la.argmax() == lc.argmax() else "DIFF", agree, n))

    # 10. image prompt, then a follow-up turn
    with open(IMG, "rb") as f:
        raw = f.read()
    seg = {"image": {"data": base64.b64encode(raw).decode(), "sha256": hashlib.sha256(raw).hexdigest()}}
    pre = "<|message_user|><|content_image|>"
    post = "<|end_message|><|message_user|><|content_text|>Describe this chart briefly.<|end_message|><|message_model|>"
    p1 = tmpl.render([{"role": "user", "content": "X"}], reasoning_effort="low")
    head = p1[:p1.index("<|message_user|>")]
    inp1 = [{"text": head + pre}, seg, {"text": post}]
    r = both("image prompt", None, lambda m, s: gen(eng, inp1, max_tokens=96, speculation=m, **G))
    def follow(m, s):
        return gen(eng, inp1 + [{"ids": s["fed"]}, {"text": "<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>"
                                                               "Which value is largest?<|end_message|><|message_model|>"}],
                   max_tokens=64, speculation=m, **G)
    both("image conversation, turn 2", lambda m: gen(eng, inp1, max_tokens=96, speculation=m, **G), follow)

    # 11. penalties + logit_bias, greedy
    banned = next(t for t in ref[5:] if t < 199998)
    both("presence/frequency penalties + logit_bias", None,
         lambda m, s: gen(eng, ids2, max_tokens=128, presence_penalty=0.6, frequency_penalty=0.4, logit_bias=[[banned, -100]], speculation=m, **G))
    r = gen(eng, ids2, max_tokens=128, logit_bias=[[banned, -100]], speculation="auto", **G)
    show("logit_bias -100 bans the token", banned not in r["toks"], "token %d in output: %s" % (banned, banned in r["toks"]))

    # 12. seeded sampling: the same request twice gives the same text (auto twice, off twice)
    S = dict(temperature=1.0, top_k=40, top_p=0.95, seed=7, max_tokens=128)
    for m in ("auto", "off"):
        x = gen(eng, ids2, speculation=m, **S)
        y = gen(eng, ids2, speculation=m, **S)
        show("seeded T=1 twice (%s)" % m, x["toks"] == y["toks"], "%d tokens, sources %s/%s | %s" % (len(x["toks"]), x["pre"]["source"], y["pre"]["source"], spec_brief(x)))
    x = gen(eng, ids2, speculation="auto", temperature=0.8, min_p=0.05, top_k=0, top_p=1.0, seed=3, max_tokens=128)
    y = gen(eng, ids2, cache=False, speculation="auto", temperature=0.8, min_p=0.05, top_k=0, top_p=1.0, seed=3, max_tokens=128)
    show("seeded min_p twice (auto; checkpoint vs cold prefill)", x["toks"] == y["toks"], "%d tokens | %s" % (len(x["toks"]), spec_brief(x)))

    st = eng.status()
    print("status speculation:", json.dumps(st.get("speculation")))
    eng.stop()
    with open(os.path.join(SCR, "spec_engine_check_%s.json" % args.file), "w") as f:
        json.dump(RES, f, indent=1)
    bad = [r["case"] for r in RES if not r["ok"]]
    print("RESULT:", "all %d checks passed" % len(RES) if not bad else "FAILED: %s" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
