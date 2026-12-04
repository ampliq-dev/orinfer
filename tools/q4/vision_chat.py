#!/usr/bin/env python3
"""One chat request with an image (base64 data URL) to an OpenAI-compatible server (the q4 server or llama-server
--mmproj): greedy, thinking off (chat_template_kwargs reasoning_effort "off" + enable_thinking false). Prints the answer, the
usage and the server's timings as one JSON line.
usage: vision_chat.py BASE_URL IMAGE "QUESTION" [MAX_TOKENS] [--text-first] [--spec=off|auto] (q4 server field)"""
import base64
import json
import mimetypes
import sys
import time
import urllib.request

args = [a for a in sys.argv[1:] if not a.startswith("--")]
base, img, q = args[0], args[1], args[2]
maxt = int(args[3]) if len(args) > 3 else 300
mt = mimetypes.guess_type(img)[0] or "image/png"
url = "data:%s;base64,%s" % (mt, base64.b64encode(open(img, "rb").read()).decode())
parts = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": q}]
if "--text-first" in sys.argv:
    parts.reverse()
body = {"model": "qwen4", "messages": [{"role": "user", "content": parts}], "temperature": 0, "max_tokens": maxt,
        "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}, "stream": False}
for a in sys.argv:
    if a.startswith("--spec="):
        body["speculation"] = a[7:]
req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
r = json.load(urllib.request.urlopen(req, timeout=600))
dt = time.time() - t0
m = r["choices"][0]["message"]
print(json.dumps({"image": img, "wall_s": round(dt, 3), "content": m.get("content"), "reasoning": m.get("reasoning_content"),
                  "finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage"), "timings": r.get("timings")},
                 ensure_ascii=False))
