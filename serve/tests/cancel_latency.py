#!/usr/bin/env python3
"""Cancel latency at the engine protocol level: time from the cancel op to the done event, and tokens after it.
    gpu-run model venv/python serve/tests/cancel_latency.py BIN [spec_mode]"""
import os, sys, time, uuid
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from engine import EngineProcess  # noqa: E402
import chat  # noqa: E402

b = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else None
eng = EngineProcess([b, "/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf", "serve", "--ctx", "8192"], log_path="/tmp/cancel_latency.log")
eng.start()
assert eng.wait_ready(300)
tmpl = chat.ChatTemplate("/data/models/inkling2-mini-orig/chat_template.jinja")
ids = eng.tokenize([{"text": tmpl.render([{"role": "user", "content": "Write a very long essay about the history of mathematics."}], reasoning_effort="high")}])
for rep in range(4):
    gid = uuid.uuid4().hex[:8]
    kw = dict(input=[{"ids": ids}], temperature=0, max_tokens=2000, cache=False)
    if mode:
        kw["speculation"] = mode
    q = eng.generate(gid, kw)
    n = after = 0
    tc = None
    while True:
        ev = q.get(timeout=600)
        if ev["ev"] == "tok":
            n += 1
            if tc is not None:
                after += 1
            if n == 60 + 10 * rep:
                tc = time.time()
                eng.cancel(gid)
        elif ev["ev"] == "done":
            print("cancel -> done %.1f ms, %d tokens after the cancel, reason %s, total %d" % ((time.time() - tc) * 1000, after, ev["reason"], n), flush=True)
            break
    eng.release(gid)
eng.stop()
