#!/usr/bin/env python3
"""Images through the engine's serve mode, on the real engine (Jetson, loads the model):

    /data/locks/gpu-run model /data/venv/bin/python serve/tests/engine_vision_check.py [--file ud|ad]

1. layout parity: the server's rendering (chat.py template + prompt_segments + engine tokenize) of a vision
   verification case equals the prompt the vision CLI built for it (tools/vision/verify.sh, e2e_native/turn0.seq.i32);
2. greedy parity: 64 greedy tokens through serve mode equal the CLI's (e2e_native/out.txt) -- needs a verify.sh run
   for the same file (FILE=... tools/vision/verify_all.sh);
3. image prefix reuse: a second turn after an image turn, from the prompt checkpoint vs cold (logits + 16 greedy);
4. embedding cache: a cold prompt whose image embeddings come from the cache vs one with a fresh encode
   (cache cleared with reset {"images": true}): logits must be bit-identical;
5. an image whose rows straddle the 2048-position prefill chunk boundary: the answer must still name the shapes.
"""
import argparse
import base64
import json
import os
import sys
import uuid

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import chat  # noqa: E402
from engine import EngineProcess  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
MODELS = {"ud": "/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf", "ad": "/data/models/Inkling-2-Mini-AD-Q4_K.gguf"}
TEMPLATE = "/data/models/inkling2-mini-orig/chat_template.jinja"
IMG = "/data/orinfer-vision-ref/img"
SCR = os.path.join(ROOT, ".scratch")
VOCAB = 200058
RES = []


def show(name, ok, detail):
    RES.append((name, bool(ok)))
    print("%-4s %-46s %s" % ("OK" if ok else "FAIL", name, detail), flush=True)


def gen(eng, segs, **kw):
    gid = uuid.uuid4().hex[:8]
    q = eng.generate(gid, dict(input=segs, **kw))
    toks, pre, done = [], None, None
    while True:
        ev = q.get(timeout=900)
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
    return {"toks": toks, "pre": pre, "done": done}


def lsm(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def cmp_logits(fa, fb):
    a, b = np.fromfile(fa, dtype=np.float32)[:VOCAB], np.fromfile(fb, dtype=np.float32)[:VOCAB]
    la, lb = lsm(a), lsm(b)
    return float((np.exp(lb) * (lb - la)).sum()), float(np.abs(a - b).max()), bool(a.argmax() == b.argmax())


def image(name, max_tokens=0):
    raw = open(os.path.join(IMG, name), "rb").read()
    mt = "image/png" if name.endswith(".png") else "image/jpeg"
    ref = chat.ImageRef(base64.b64encode(raw).decode(), raw, mt, max_tokens)
    return {"type": "image", "image": ref}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="ud", choices=sorted(MODELS))
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "orinfer"))
    args = ap.parse_args()
    os.makedirs(SCR, exist_ok=True)
    eng = EngineProcess([args.bin, MODELS[args.file], "serve", "--ctx", "16384"], log_path=os.path.join(SCR, "engine_vision_check.log"))
    eng.start()
    if not eng.wait_ready(300):
        print("engine failed to start, see .scratch/engine_vision_check.log")
        return 1
    show("engine ready with vision", eng.ready_info.get("vision"), "image cap %s tokens" % eng.ready_info.get("image_max_tokens"))
    tmpl = chat.ChatTemplate(TEMPLATE)

    def segs_of(msgs, effort=None):
        return chat.prompt_segments(tmpl.render(msgs, reasoning_effort=effort), chat.collect_images(msgs))

    # 1 + 2. parity with the vision CLI on the verification cases
    V = "/data/orinfer-main-ref/vision/%s/verify" % args.file
    cases = [("shapes", ["shapes.png"], "Describe this image in detail."),
             ("two", ["test-1.jpeg", "chart.png"], "Compare these two images."),
             ("terminal", ["terminal.png"], "What does this screenshot show? Quote the error message exactly.")]
    for name, imgs, q in cases:
        msgs = [{"role": "user", "content": [image(i) for i in imgs] + [{"type": "text", "text": q}]}]
        segs = segs_of(msgs)
        keys = eng.tokenize(segs)
        d = os.path.join(V, name, "e2e_native")
        if not os.path.exists(os.path.join(d, "turn0.seq.i32")):
            show("layout = CLI (%s)" % name, False, "no CLI run in %s (run FILE=%s tools/vision/verify_all.sh first)" % (d, args.file))
            continue
        cli = np.fromfile(os.path.join(d, "turn0.seq.i32"), dtype=np.int32)
        k = np.array(keys)
        same = len(k) == len(cli) and bool(((k < 0) == (cli < 0)).all()) and bool((k[k >= 0] == cli[cli >= 0]).all())
        show("layout = CLI (%s)" % name, same, "%d positions (%d image) vs CLI %d (%d image)" % (len(k), (k < 0).sum(), len(cli), (cli < 0).sum()))
        cli_ids = [int(t) for t in open(os.path.join(d, "out.txt")).read().split("[ids]")[1].split()]
        r = gen(eng, segs, temperature=0, max_tokens=64, cache=False, checkpoint=False)
        n = min(len(r["toks"]), len(cli_ids))
        agree = next((i for i in range(n) if r["toks"][i] != cli_ids[i]), n)
        show("greedy 64 = CLI (%s)" % name, agree == n and n >= 1,
             "%d/%d identical; vision %s" % (agree, n, json.dumps(r["pre"].get("vision"))))

    # 3. second turn after an image turn: prompt checkpoint vs cold
    fa, fb = os.path.join(SCR, "v_warm.f32"), os.path.join(SCR, "v_cold.f32")
    sysm = {"role": "system", "content": "Answer briefly."}
    u1 = {"role": "user", "content": [image("chart.png"), {"type": "text", "text": "Which fruit sold the most?"}]}
    t1 = gen(eng, segs_of([sysm, u1], "low"), temperature=0, max_tokens=200)
    msgs2 = [sysm, u1, {"role": "assistant", "content": "Pears."}, {"role": "user", "content": "And the least?"}]
    w = gen(eng, segs_of(msgs2, "low"), temperature=0, max_tokens=16, logits_out=fa)
    c = gen(eng, segs_of(msgs2, "low"), temperature=0, max_tokens=16, logits_out=fb, cache=False, checkpoint=False)
    kld, maxd, top = cmp_logits(fa, fb)
    n = min(len(w["toks"]), len(c["toks"]))
    agree = next((i for i in range(n) if w["toks"][i] != c["toks"][i]), n)
    pv = w["pre"]
    show("image turn 2 from prompt checkpoint = cold", pv["source"] == "prompt_ckpt" and pv["vision"]["images_in_reused_prefix"] == 1
         and pv["vision"]["images_encoded"] == 0 and top and kld < 1e-6 and agree == n,
         "source %s reused %d/%d, KLD %.2e, max|dlogit| %.2e, greedy %d/%d; warm prefill %.3f s vs cold %.3f s" % (
             pv["source"], pv["reused"], pv["prompt_tokens"], kld, maxd, agree, n, pv["prefill_s"], c["pre"]["prefill_s"]))

    # 4. embeddings from the cache vs a fresh encode
    msgs = [{"role": "user", "content": [image("terminal.png"), {"type": "text", "text": "What is the error?"}]}]
    a = gen(eng, segs_of(msgs, "low"), temperature=0, max_tokens=8, logits_out=fa, cache=False, checkpoint=False)  # cached (from 1.)
    eng.send({"op": "reset", "images": True})
    b = gen(eng, segs_of(msgs, "low"), temperature=0, max_tokens=8, logits_out=fb, cache=False, checkpoint=False)  # fresh encode
    kld, maxd, top = cmp_logits(fa, fb)
    show("cached embeddings = fresh encode", a["pre"]["vision"]["images_cached"] == 1 and b["pre"]["vision"]["images_encoded"] == 1 and maxd == 0.0,
         "cached run %s | fresh run %s | max|dlogit| %.3g" % (json.dumps(a["pre"]["vision"]), json.dumps(b["pre"]["vision"]), maxd))

    # 5. image rows straddling the 2048-position chunk boundary (filler text before the image)
    filler = " ".join("word%d" % i for i in range(1000))
    msgs = [{"role": "user", "content": [{"type": "text", "text": filler}, image("shapes.png"),
                                         {"type": "text", "text": "Ignore the word list. What shapes are in the image? Be brief."}]}]
    segs = segs_of(msgs, "low")
    keys = eng.tokenize(segs)
    first_img = next(i for i, t in enumerate(keys) if t < 0)
    r = gen(eng, segs, temperature=0, max_tokens=600)
    txt = eng.detokenize(r["toks"])
    straddle = first_img < 2048 < first_img + 128
    ans = txt.split("<|content_text|>")[-1]
    show("image across the chunk boundary", straddle and any(w in ans.lower() for w in ("circle", "triangle", "rectangle")),
         "image rows %d..%d of %d (chunk boundary 2048); answer %r" % (first_img, first_img + 127, len(keys), ans[:160]))

    eng.stop()
    bad = [n for n, ok in RES if not ok]
    print("RESULT:", "all vision checks passed" if not bad else "FAILED: %s" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
