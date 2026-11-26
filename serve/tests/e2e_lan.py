#!/usr/bin/env python3
"""Live end-to-end checks of the orinfer server over the LAN (stdlib only).
usage: e2e_lan.py BASE_URL IMGDIR"""
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

H = sys.argv[1].rstrip("/")
IMG = sys.argv[2]
RESULTS = []


def post(path, body, stream=False, timeout=600):
    data = json.dumps(body).encode()
    req = urllib.request.Request(H + path, data=data, headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    t0 = time.time()
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "null"), time.time() - t0, None
    if not stream:
        return r.status, json.loads(r.read().decode()), time.time() - t0, None
    first, events = None, []
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: "):
            continue
        d = line[6:]
        if d == "[DONE]":
            break
        j = json.loads(d)
        ch = (j.get("choices") or [{}])[0] if j.get("choices") else {}
        dl = ch.get("delta") or {}
        if first is None and (dl.get("content") or dl.get("reasoning_content")):
            first = time.time() - t0
        events.append(j)
    return r.status, events, time.time() - t0, first


def durl(path, mt):
    with open(path, "rb") as f:
        return "data:%s;base64,%s" % (mt, base64.b64encode(f.read()).decode())


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def png(w, h, header_only=False):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    if header_only:  # what a size probe reads: stb_image scans to the first IDAT, so give it a stub one
        return out + chunk(b"IDAT", zlib.compress(b"\x00" * 64)) + chunk(b"IEND", b"")
    row = bytes((x * 5) & 255 for x in range(w))
    raw = b"".join(b"\x00" + row for _ in range(h))
    return out + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def check(name, ok, detail):
    RESULTS.append((name, bool(ok)))
    print("[%s] %s: %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def tm(b):
    t = b.get("timings", {})
    keys = ("prompt_n", "cache_n", "cache_source", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_per_second", "ttft_ms",
            "images", "image_tokens", "images_encoded", "images_cached", "images_in_reused_prefix", "encode_ms")
    return {k: t[k] for k in keys if k in t}


# 1. text, non-stream
st, b, dt, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "What is the capital of France? One word."}],
                                             "reasoning_effort": "low", "max_tokens": 300, "temperature": 0})
check("text completion", st == 200 and "paris" in (b["choices"][0]["message"]["content"] or "").lower(),
      "%r | usage %s | %s | wall %.2f s" % (b["choices"][0]["message"]["content"], b["usage"], tm(b), dt))

# 2. streaming
st, ev, dt, first = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Write a haiku about the Jetson."}],
                                                  "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "low",
                                                  "max_tokens": 2000, "temperature": 0.8, "seed": 7}, stream=True)
txt = "".join((e["choices"][0]["delta"].get("content") or "") for e in ev if e.get("choices"))
usage = [e["usage"] for e in ev if e.get("usage")]
tims = [e["timings"] for e in ev if e.get("timings")]
check("streaming", st == 200 and len(txt) > 10 and usage,
      "client TTFT %.3f s, %d chunks | usage %s | timings %s | %r" % (first or -1, len(ev), usage[-1] if usage else None,
                                                                      {k: tims[-1].get(k) for k in ("ttft_ms", "predicted_per_second")} if tims else None, txt[:120]))

# 3. image through OpenAI
st, b, dt, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": durl(IMG + "/shapes.png", "image/png")}},
    {"type": "text", "text": "List the shapes and any text you see in this image. Be brief."}]}],
    "reasoning_effort": "low", "max_tokens": 600, "temperature": 0})
ans = b["choices"][0]["message"]["content"] if st == 200 else b
check("image via OpenAI (shapes.png 640x320)", st == 200 and b["usage"]["prompt_tokens_details"].get("image_tokens") == 128,
      "%r | usage %s | %s | wall %.2f s" % (ans, b.get("usage"), tm(b) if st == 200 else "", dt))

# 4. image through Anthropic
st, b, dt, _ = post("/v1/messages", {"model": "inkling-2-mini", "max_tokens": 600, "reasoning_effort": "low", "temperature": 0,
                                     "messages": [{"role": "user", "content": [
                                         {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64(IMG + "/test-1.jpeg")}},
                                         {"type": "text", "text": "Describe this photo in one sentence."}]}]})
ans = [c.get("text") for c in b.get("content", []) if c.get("type") == "text"] if st == 200 else b
check("image via Anthropic (test-1.jpeg 640x488)", st == 200 and b.get("timings", {}).get("image_tokens") == 208,
      "%r | usage %s | %s | wall %.2f s" % (ans, b.get("usage"), tm(b) if st == 200 else "", dt))

# 5. two-turn chat, image in turn one
img_part = {"type": "image_url", "image_url": {"url": durl(IMG + "/chart.png", "image/png")}}
msgs = [{"role": "user", "content": [img_part, {"type": "text", "text": "Which fruit sold the most? Answer briefly."}]}]
st, b1, dt1, _ = post("/v1/chat/completions", {"messages": msgs, "reasoning_effort": "low", "max_tokens": 800, "temperature": 0})
a1 = b1["choices"][0]["message"]["content"]
check("chat turn 1 (chart.png)", st == 200, "%r | usage %s | %s | wall %.2f s" % (a1, b1["usage"], tm(b1), dt1))
msgs += [{"role": "assistant", "content": a1}, {"role": "user", "content": "And which sold the least?"}]
st, b2, dt2, _ = post("/v1/chat/completions", {"messages": msgs, "reasoning_effort": "low", "max_tokens": 800, "temperature": 0})
t2 = b2.get("timings", {})
check("chat turn 2 reuses the image prefix (no encode)",
      st == 200 and t2.get("images_encoded") == 0 and t2.get("cache_n", 0) >= b1["usage"]["prompt_tokens"] and t2.get("images_in_reused_prefix") == 1,
      "%r | usage %s | %s | wall %.2f s (turn 1 TTFT %s ms -> turn 2 TTFT %s ms)" % (
          b2["choices"][0]["message"]["content"], b2["usage"], tm(b2), dt2, b1["timings"]["ttft_ms"], t2.get("ttft_ms")))
# same conversation, different effort: the prefix cannot be reused, the embeddings come from the cache
st, b3, dt3, _ = post("/v1/chat/completions", {"messages": msgs, "reasoning_effort": "minimal", "max_tokens": 800, "temperature": 0})
t3 = b3.get("timings", {})
check("same chat, changed effort: cold prefill, image from the embedding cache",
      st == 200 and t3.get("images_cached") == 1 and t3.get("images_encoded") == 0 and t3.get("cache_n") == 0,
      "%s | wall %.2f s" % (tm(b3), dt3))

# 6. oversized images
st, b, dt, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(10000, 8000, True)).decode()}},
    {"type": "text", "text": "hi"}]}], "max_tokens": 50})
check("oversized image (10000x8000 px header) -> 400", st == 400, "%s %s" % (st, b))
st, b, dt, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": durl(IMG + "/earth.jpg", "image/jpeg")}},
    {"type": "text", "text": "What is this? One sentence."}]}], "reasoning_effort": "low", "max_tokens": 400, "temperature": 0})
check("large photo (3000x3002 JPEG, 6.5 MB) accepted, capped at 4096 tokens",
      st == 200 and b["usage"]["prompt_tokens_details"].get("image_tokens", 0) <= 4096,
      "%r | %s | wall %.2f s" % (b["choices"][0]["message"]["content"] if st == 200 else b, tm(b) if st == 200 else "", dt))
big = base64.b64encode(png(2600, 2600)).decode()  # 65 x 65 = 4225 -> capped to 4096 tokens each
parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + big}} for _ in range(9)] + [{"type": "text", "text": "hi"}]
st, b, dt, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": parts}], "max_tokens": 50})
check("9 images x 4096 tokens > ctx 32768 -> 400 context_length_exceeded",
      st == 400 and b["error"]["code"] == "context_length_exceeded", "%s %s (%.2f s)" % (st, b["error"]["message"] if st == 400 else b, dt))

# 7. malformed base64
st, b, dt, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo***not-base64***"}}]}], "max_tokens": 50})
check("malformed base64 (OpenAI) -> 400", st == 400 and "base64" in b["error"]["message"], "%s %s" % (st, b))
st, b, dt, _ = post("/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": [
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "@@@@"}}]}]})
check("malformed base64 (Anthropic) -> 400", st == 400 and b.get("type") == "error", "%s %s" % (st, b))
st, b, dt, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"definitely not an image").decode()}}]}], "max_tokens": 50})
check("valid base64, not an image -> 400", st == 400 and "decode" in b["error"]["message"], "%s %s" % (st, b))

# 8. remote URL
st, b, dt, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "https://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png"}}]}],
    "max_tokens": 50})
check("remote URL (OpenAI) -> 400", st == 400 and b["error"]["code"] == "remote_image_url_disabled", "%s %s" % (st, b))
st, b, dt, _ = post("/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": [
    {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]}]})
check("remote URL (Anthropic) -> 400", st == 400 and "remote" in b["error"]["message"], "%s %s" % (st, b))

# still healthy, cache stats
with urllib.request.urlopen(H + "/status.json", timeout=10) as r:
    s = json.loads(r.read().decode())
check("server healthy afterwards", s["engine"]["loaded"], "weights %s, vision %s" % (s.get("weights"), s.get("vision")))
print("\n%d/%d passed" % (sum(ok for _, ok in RESULTS), len(RESULTS)))
