#!/usr/bin/env python3
"""Prefix-reuse correctness against cold runs, on the real engine (Jetson, loads the model).

    /data/locks/gpu-run model /data/venv/bin/python serve/tests/engine_reuse_check.py [--long] [--file ud|ad]

For every reuse path the engine has (prompt checkpoint with the SWA window still in the ring, prompt
checkpoint with the SWA window restored from its snapshot (--long: needs the ring to wrap past the checkpoint window), live-state
extension, decode checkpoint) the same prompt is run twice: once reusing state, once cold (cache=false). The
logits of the first sampled position and 16 greedy tokens are compared.
"""
import argparse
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
SCR = os.path.join(ROOT, ".scratch")
VOCAB = 200058


def gen(eng, ids, **kw):
    gid = uuid.uuid4().hex[:8]
    q = eng.generate(gid, dict(input=[{"ids": ids}], **kw))
    toks, pre, done = [], None, None
    while True:
        ev = q.get(timeout=600)
        if ev["ev"] == "tok":
            toks.append(ev["t"])
        elif ev["ev"] == "prefill":
            pre = ev
        elif ev["ev"] in ("done", "error", "dead"):
            done = ev
            break
    eng.release(gid)
    if done["ev"] != "done":
        raise RuntimeError(done)
    fed = toks if not toks or done["reason"] != "stop" else toks[:-1]
    return {"toks": toks, "fed": fed, "pre": pre, "done": done}


def lsm(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def compare(name, warm, cold, fa, fb, expect):
    a, b = np.fromfile(fa, dtype=np.float32), np.fromfile(fb, dtype=np.float32)
    la, lb = lsm(a[:VOCAB]), lsm(b[:VOCAB])
    kld = float((np.exp(lb) * (lb - la)).sum())
    maxd = float(np.abs(a[:VOCAB] - b[:VOCAB]).max())
    same_top = int(a[:VOCAB].argmax() == b[:VOCAB].argmax())
    n = min(len(warm["toks"]), len(cold["toks"]))
    agree = next((i for i in range(n) if warm["toks"][i] != cold["toks"][i]), n)
    p = warm["pre"]
    ok_src = p["source"] == expect
    print("%-34s source=%-12s reused=%5d/%-5d swa_restored=%-5s | KLD %.2e  max|dlogit| %.4f  top1 %s  greedy %d/%d same  %s" % (
        name, p["source"], p["reused"], p["prompt_tokens"], p.get("swa_restored"), kld, maxd, "same" if same_top else "DIFF", agree, n,
        "" if ok_src else "(EXPECTED %s)" % expect))
    print("    prefill: warm %.3f s (%d tokens) vs cold %.3f s (%d tokens)" % (
        p["prefill_s"], p["prompt_tokens"] - p["reused"], cold["pre"]["prefill_s"], cold["pre"]["prompt_tokens"]))
    return {"case": name, "source": p["source"], "reused": p["reused"], "prompt": p["prompt_tokens"], "kld": kld, "maxd": maxd,
            "top1": same_top, "greedy_same": agree, "greedy_n": n, "expected_source": ok_src,
            "warm_prefill_s": p["prefill_s"], "cold_prefill_s": cold["pre"]["prefill_s"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", action="store_true", help="also the SWA-snapshot path (> 3072 positions, ~100 s)")
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "orinfer"))
    ap.add_argument("--file", default="ud", choices=sorted(MODELS), help="weights file (default ud, as the server)")
    args = ap.parse_args()
    MODEL = MODELS[args.file]
    os.makedirs(SCR, exist_ok=True)
    eng = EngineProcess([args.bin, MODEL, "serve", "--ctx", "16384"], log_path=os.path.join(SCR, "engine_check.log"))
    eng.start()
    if not eng.wait_ready(300):
        print("engine failed to start, see .scratch/engine_check.log")
        return 1
    tmpl = chat.ChatTemplate(TEMPLATE)
    tok = lambda msgs: eng.tokenize([{"text": tmpl.render(msgs, reasoning_effort="low")}])
    sysm = {"role": "system", "content": "You are a careful assistant. Answer briefly."}
    u1 = {"role": "user", "content": "Explain in two sentences why the sky is blue."}
    ids1 = tok([sysm, u1])
    msgs2 = [sysm, u1, {"role": "assistant", "content": "Sunlight scatters off air molecules; blue light scatters most (Rayleigh scattering)."},
             {"role": "user", "content": "And why are sunsets red?"}]
    ids2 = tok(msgs2)
    assert ids2[:len(ids1)] == ids1, "turn 2 does not extend turn 1's prompt"
    fa, fb = os.path.join(SCR, "warm.f32"), os.path.join(SCR, "cold.f32")
    G = dict(temperature=0, max_tokens=16)
    res = []

    # determinism baseline: cold vs cold
    c1 = gen(eng, ids2, cache=False, checkpoint=False, logits_out=fa, **G)
    c2 = gen(eng, ids2, cache=False, checkpoint=False, logits_out=fb, **G)
    c1["pre"]["source"] = "cold"
    res.append(compare("baseline: cold vs cold", c1, c2, fa, fb, "cold"))

    # 1. prompt checkpoint, SWA window still in the ring
    gen(eng, ids1, temperature=0, max_tokens=300)
    w = gen(eng, ids2, logits_out=fa, **G)
    c = gen(eng, ids2, cache=False, checkpoint=False, logits_out=fb, **G)
    res.append(compare("1. prompt checkpoint (ring)", w, c, fa, fb, "prompt_ckpt"))

    # 2. live state extension: the previous prompt + everything generated + a new turn
    r = gen(eng, ids2, temperature=0, max_tokens=64)
    tail = eng.tokenize([{"text": "<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>Thanks. Shorter?<|end_message|><|message_model|>"}])
    ids3 = ids2 + r["fed"] + tail
    w = gen(eng, ids3, logits_out=fa, **G)
    c = gen(eng, ids3, cache=False, checkpoint=False, logits_out=fb, **G)
    res.append(compare("2. live extension", w, c, fa, fb, "live"))

    # 3. decode checkpoint: diverge 600 tokens into a 700-token generation
    r = gen(eng, ids1, temperature=0, max_tokens=700, ignore_eos=True)
    cut = min(600, len(r["fed"]) - 1)
    ids4 = ids1 + r["fed"][:cut] + eng.tokenize([{"text": " Wait, let me restate that."}])
    w = gen(eng, ids4, logits_out=fa, **G)
    c = gen(eng, ids4, cache=False, checkpoint=False, logits_out=fb, **G)
    res.append(compare("3. decode checkpoint", w, c, fa, fb, "decode_ckpt"))

    # 4. prompt checkpoint after > 2048 generated tokens: the SWA window comes from the snapshot
    if args.long:
        gen(eng, ids1, temperature=0, max_tokens=3200, ignore_eos=True)
        w = gen(eng, ids2, logits_out=fa, **G)
        c = gen(eng, ids2, cache=False, checkpoint=False, logits_out=fb, **G)
        res.append(compare("4. prompt checkpoint (snapshot)", w, c, fa, fb, "prompt_ckpt"))

    eng.stop()
    with open(os.path.join(SCR, "reuse_check.json"), "w") as f:
        json.dump(res, f, indent=1)
    bad = [r for r in res if not r["expected_source"] or not r["top1"] or r["kld"] > 1e-2]
    print("RESULT:", "all paths agree with cold runs" if not bad else "PROBLEMS: %s" % [r["case"] for r in bad])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
