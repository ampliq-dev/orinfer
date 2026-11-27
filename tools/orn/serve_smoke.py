#!/usr/bin/env python3
"""Drive `orn MODEL serve` over its JSON-lines protocol: tokenize, a greedy chat turn, a second turn that extends the
first (live reuse), a sampled Russian turn, a reasoning turn, cancel, status, reset, quit. Adapted from
tools/g4/serve_smoke.py.

usage: serve_smoke.py <orn binary> [--model M] [--ctx N]
"""
import json
import subprocess
import sys
import time

B = sys.argv[1]
M = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "/data/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf"
CTX = sys.argv[sys.argv.index("--ctx") + 1] if "--ctx" in sys.argv else "8192"
IM_END = 248046

p = subprocess.Popen([B, M, "serve", "--ctx", CTX], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def send(o):
    p.stdin.write(json.dumps(o) + "\n"); p.stdin.flush()


def read():
    line = p.stdout.readline()
    if not line:
        sys.exit("engine closed stdout")
    return json.loads(line)


def chat(user, sysmsg="", think=False):
    s = ("<|im_start|>system\n" + sysmsg + "<|im_end|>\n") if sysmsg else ""
    s += "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
    return s + ("<think>\n" if think else "<think>\n\n</think>\n\n")


def gen(id_, text, **kw):
    req = {"op": "generate", "id": id_, "input": [{"text": text}], "max_tokens": 200, "temperature": 0, "stop_ids": [IM_END]}
    req.update(kw)
    send(req)
    out, toks, pf = "", [], None
    while True:
        ev = read()
        if ev["ev"] == "prefill":
            pf = ev
        elif ev["ev"] == "tok":
            toks.append(ev["t"])
            if not ev.get("final"):
                out += ev["s"]
        elif ev["ev"] in ("done", "error"):
            return pf, ev, out, toks


ready = read()
print("ready:", ready)
send({"op": "tokenize", "rid": "t1", "text": chat("Explain in two sentences why the sky is blue.")})
print("tokenize:", read())
t1 = chat("Explain in two sentences why the sky is blue.")
pf, done, out, toks = gen("a", t1)
print("--- turn 1 (greedy):", repr(out))
print("prefill:", pf, "\ndone:", done)
t2 = t1 + out + "<|im_end|>\n<|im_start|>user\nAnd why is the sunset red? One sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
pf, done, out2, _ = gen("b", t2)
print("--- turn 2 (greedy, should reuse):", repr(out2))
print("prefill:", pf, "\ndone:", done)
pf, done, out3, _ = gen("c", chat("Напиши короткое стихотворение про осень."), temperature=0.6, top_p=0.95, top_k=20, seed=7, cache=False)
print("--- sampled (ru):", repr(out3))
print("done:", done)
pf, done, out4, _ = gen("r", chat("A train leaves at 14:35 and arrives at 17:10. How long is the trip? Answer briefly.", think=True), max_tokens=400)
print("--- reasoning on (greedy):", repr(out4))
print("done:", done)
send({"op": "generate", "id": "d", "input": [{"text": chat("Count from 1 to 100.")}], "max_tokens": 400, "temperature": 0, "stop_ids": [IM_END]})
time.sleep(3)
send({"op": "cancel", "id": "d"})
while True:
    ev = read()
    if ev["ev"] == "done":
        print("cancel ->", ev["reason"], ev["gen_tokens"], "tokens"); break
send({"op": "detokenize", "rid": "dt", "ids": toks[:10]}); print("detokenize:", read())
send({"op": "status", "rid": "s"}); print("status:", read())
send({"op": "reset"})
send({"op": "quit"}); print(read())
p.wait()
