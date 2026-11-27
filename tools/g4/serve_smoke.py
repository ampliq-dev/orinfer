#!/usr/bin/env python3
"""Drive `g4 MODEL serve` over its JSON-lines protocol: tokenize, a greedy chat turn, a second turn that extends the
first (live reuse), a sampled turn, cancel, status, reset, quit.

usage: serve_smoke.py <g4 binary> [--model M] [--ctx N]
"""
import json
import subprocess
import sys
import time

B = sys.argv[1]
M = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "/data/models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf"
CTX = sys.argv[sys.argv.index("--ctx") + 1] if "--ctx" in sys.argv else "8192"

p = subprocess.Popen([B, M, "serve", "--ctx", CTX], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def send(o):
    p.stdin.write(json.dumps(o) + "\n"); p.stdin.flush()


def read():
    line = p.stdout.readline()
    if not line:
        sys.exit("engine closed stdout")
    return json.loads(line)


def chat(user, sysmsg="", think=False):
    s = "system<|role_sep|>\n" + sysmsg + "<|message_sep|>\n\n" + "user<|role_sep|>\n" + user + "<|message_sep|>\n\n"
    return s + ("assistant<|role_sep|>\n<think>" if think else "assistant<|role_sep|>\n<think></think>\n\n")


def gen(id_, text, **kw):
    req = {"op": "generate", "id": id_, "input": [{"text": text}], "max_tokens": 200, "temperature": 0, "stop_ids": [128001]}
    req.update(kw)
    send(req)
    out, toks = "", []
    while True:
        ev = read()
        if ev["ev"] == "prefill":
            pf = ev
        elif ev["ev"] == "tok":
            toks.append(ev["t"])
            if not ev.get("final"):
                out += ev["s"]
        elif ev["ev"] in ("done", "error"):
            return pf if ev["ev"] == "done" else None, ev, out, toks


ready = read()
print("ready:", ready)
send({"op": "tokenize", "rid": "t1", "text": chat("Explain in two sentences why the sky is blue.")})
print("tokenize:", read())
t1 = chat("Explain in two sentences why the sky is blue.")
pf, done, out, toks = gen("a", t1)
print("--- turn 1 (greedy):", repr(out))
print("prefill:", pf, "\ndone:", done)
# turn 2 extends turn 1 exactly: prompt + answer + separator + next user turn
t2 = t1 + out + "<|message_sep|>\n\n" + "user<|role_sep|>\nAnd why is the sunset red? One sentence.<|message_sep|>\n\nassistant<|role_sep|>\n<think></think>\n\n"
pf, done, out2, _ = gen("b", t2)
print("--- turn 2 (greedy, should reuse):", repr(out2))
print("prefill:", pf, "\ndone:", done)
pf, done, out3, _ = gen("c", chat("Напиши короткое стихотворение про осень."), temperature=0.7, top_p=0.95, top_k=40, seed=7, cache=False)
print("--- sampled (ru):", repr(out3))
print("done:", done)
# cancel during a generation
send({"op": "generate", "id": "d", "input": [{"text": chat("Count from 1 to 100.")}], "max_tokens": 400, "temperature": 0, "stop_ids": [128001]})
time.sleep(3)
send({"op": "cancel", "id": "d"})
while True:
    ev = read()
    if ev["ev"] == "done":
        print("cancel ->", ev["reason"], ev["gen_tokens"], "tokens"); break
send({"op": "status", "rid": "s"}); print("status:", read())
send({"op": "reset"})
send({"op": "quit"}); print(read())
p.wait()
