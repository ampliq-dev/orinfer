#!/usr/bin/env python3
"""Time to first token on turns 2+ of a growing chat: prefix reuse vs a cold prefill (real engine).

    /data/locks/gpu-run bench /data/venv/bin/python serve/tests/bench_ttft.py [--turns 6] [--chunk-tokens 700]

Each user turn carries ~700 tokens of document text plus a question; the assistant's answer (greedy,
effort "low", <= 400 tokens) goes back into the history without its reasoning, the way most clients send it.
For every turn the same prompt is timed twice: as the chat would run it (reusing the previous turn's prompt
checkpoint) and cold (cache=false). TTFT is measured in the client: request sent -> first token event.
"""
import argparse
import os
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import chat  # noqa: E402
from engine import EngineProcess  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
MODEL = "/data/models/Inkling-2-Mini-AD-Q4_K.gguf"
TEMPLATE = "/data/models/inkling2-mini-orig/chat_template.jinja"
TEXT = "/data/orinfer-ref/text.txt"


def gen(eng, ids, **kw):
    gid = uuid.uuid4().hex[:8]
    t0 = time.time()
    q = eng.generate(gid, dict(input=[{"ids": ids}], **kw))
    ttft, pre, text = None, None, []
    while True:
        ev = q.get(timeout=900)
        if ev["ev"] == "tok":
            if ttft is None:
                ttft = time.time() - t0
            text.append((ev["s"], ev.get("sp", False), ev.get("final", False)))
        elif ev["ev"] == "prefill":
            pre = ev
        elif ev["ev"] in ("done", "error", "dead"):
            done = ev
            break
    eng.release(gid)
    if done["ev"] != "done":
        raise RuntimeError(done)
    p = chat.OutputParser()
    for s, sp, fin in text:
        p.feed_event({"s": s, "sp": sp, "final": fin})
    p.finish()
    return ttft, pre, done, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--chunk-tokens", type=int, default=700)
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "orinfer"))
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, ".scratch"), exist_ok=True)
    eng = EngineProcess([a.bin, MODEL, "serve", "--ctx", "32768"], log_path=os.path.join(ROOT, ".scratch", "bench_ttft.log"))
    eng.start()
    assert eng.wait_ready(300), "engine did not start"
    tmpl = chat.ChatTemplate(TEMPLATE)
    words = open(TEXT, encoding="utf-8", errors="replace").read().split() if os.path.exists(TEXT) else ("lorem ipsum dolor sit amet " * 20000).split()
    per = int(a.chunk_tokens * 0.72)  # ~0.72 words per token on English prose
    msgs = [{"role": "system", "content": "You are a careful reading assistant. Answer in one or two sentences."}]
    rows = []
    for k in range(a.turns):
        doc = " ".join(words[k * per:(k + 1) * per])
        msgs.append({"role": "user", "content": "Here is part %d of a document:\n\n%s\n\nWhat is the main point of this part?" % (k + 1, doc)})
        ids = eng.tokenize([{"text": tmpl.render(msgs, reasoning_effort="low")}])
        ttft_w, pre_w, done_w, parsed = gen(eng, ids, temperature=0, max_tokens=400)
        ttft_c, pre_c, _, _ = gen(eng, ids, temperature=0, max_tokens=1, cache=False, checkpoint=False)
        rows.append((k + 1, len(ids), pre_w["reused"], pre_w["source"], len(ids) - pre_w["reused"], ttft_w, ttft_c, done_w["decode_tps"]))
        print("turn %d: prompt %5d tokens, reused %5d (%s), prefilled %4d | TTFT reused %6.0f ms, cold %6.0f ms (x%.1f) | decode %.1f t/s"
              % (k + 1, len(ids), pre_w["reused"], pre_w["source"], len(ids) - pre_w["reused"], ttft_w * 1000, ttft_c * 1000, ttft_c / ttft_w,
                 done_w["decode_tps"]), flush=True)
        msgs.append({"role": "assistant", "content": parsed.content.strip() or "(no answer)"})
    eng.stop()
    print("\n| turn | prompt tokens | reused | prefilled | TTFT reused | TTFT cold | speed-up |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %d | %d | %d (%s) | %d | %.0f ms | %.0f ms | %.1fx |" % (r[0], r[1], r[2], r[3], r[4], r[5] * 1000, r[6] * 1000, r[6] / r[5]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
