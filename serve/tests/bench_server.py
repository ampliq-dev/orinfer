#!/usr/bin/env python3
"""Server-path speed: decode tok/s and time to first token for short text and image requests (real engine).

    /data/locks/gpu-run bench /data/venv/bin/python serve/tests/bench_server.py [--weights ud|ad]

Starts server + engine on 127.0.0.1:18082 from serve/orinfer.json (logs to .scratch/), then sends streaming
requests over HTTP and measures TTFT in the client (request sent -> first streamed token) and decode speed
from the server's timings (predicted_per_second: generated tokens after the first / decode time). Every
request is cold for the prompt (distinct prompts; images first seen unless marked cached).
"""
import argparse
import base64
import http.client
import json
import os
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.dirname(HERE)
ROOT = os.path.dirname(SERVE)
sys.path.insert(0, SERVE)
import server  # noqa: E402

PORT = int(os.environ.get("ORINFER_TEST_PORT", "18082"))   # ORINFER_TEST_PORT: another port when the default is taken
IMG = "/data/orinfer-vision-ref/img"


def stream(body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(dict(body, stream=True, stream_options={"include_usage": True})).encode(),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    first, tim, usage = None, None, None
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        j = json.loads(line[6:])
        ch = j.get("choices") or []
        if first is None and ch and (ch[0]["delta"].get("content") or ch[0]["delta"].get("reasoning_content")):
            first = time.time() - t0
        tim = j.get("timings") or tim
        usage = j.get("usage") or usage
    c.close()
    if r.status != 200:
        raise RuntimeError(r.status)
    return {"ttft_s": first, "wall_s": time.time() - t0, "timings": tim, "usage": usage}


def durl(name):
    mt = "image/png" if name.endswith(".png") else "image/jpeg"
    return "data:%s;base64,%s" % (mt, base64.b64encode(open(os.path.join(IMG, name), "rb").read()).decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    a = ap.parse_args()
    scr = os.path.join(ROOT, ".scratch")
    os.makedirs(scr, exist_ok=True)
    cfg = server.load_config(os.path.join(SERVE, "orinfer.json"), {"host": "127.0.0.1", "port": PORT, "weights": a.weights})
    cfg["log"] = os.path.join(scr, "bench_server.log")
    cfg["engine_log"] = os.path.join(scr, "bench_engine.log")
    app = server.App(cfg)
    srv = server.make_server(app, "127.0.0.1", PORT)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    app.start()
    out = {"weights": cfg["weights"], "model": cfg["model"]}
    try:
        if not app.engine.wait_ready(300):
            raise SystemExit("engine did not start")
        G = {"temperature": 0, "reasoning_effort": "low"}
        stream(dict(G, messages=[{"role": "user", "content": "Warm-up: say OK."}], max_tokens=16))  # first-use graph captures etc.
        # short text: TTFT
        rows = []
        for q in ["What is the capital of France? One word.", "Name the largest planet. One word.", "What is 7 times 8? Just the number."]:
            rows.append(stream(dict(G, messages=[{"role": "user", "content": q}], max_tokens=200)))
        out["text_short"] = {"ttft_ms": [round(r["ttft_s"] * 1000, 1) for r in rows],
                             "prompt_tokens": [r["usage"]["prompt_tokens"] for r in rows]}
        # decode speed: long generations
        rows = []
        for q in ["Write a 600-word story about a lighthouse keeper.", "Explain in detail, at length, how a refrigerator works."]:
            rows.append(stream(dict(G, messages=[{"role": "user", "content": q}], max_tokens=512)))
        out["decode"] = {"tok_s": [r["timings"]["predicted_per_second"] for r in rows], "tokens": [r["timings"]["predicted_n"] for r in rows]}
        # images: first seen (encode) and with cached embeddings (new text -> cold prompt, embeddings from the cache)
        img_rows = {}
        for name in ["shapes.png", "terminal.png", "dl/The_Earth_seen_from_Apollo_17.jpg"]:
            u = durl(name)
            r1 = stream(dict(G, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}},
                                                                        {"type": "text", "text": "Describe this image in one sentence."}]}], max_tokens=300))
            r2 = stream(dict(G, messages=[{"role": "system", "content": "Be terse."},
                                          {"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}},
                                                                       {"type": "text", "text": "What is the main subject? Three words."}]}], max_tokens=300))
            img_rows[os.path.basename(name)] = {
                "image_tokens": r1["timings"].get("image_tokens"), "prompt_tokens": r1["usage"]["prompt_tokens"],
                "ttft_ms_encode": round(r1["ttft_s"] * 1000, 1), "encode_ms": r1["timings"].get("encode_ms"),
                "prefill_tok_s": r1["timings"]["prompt_per_second"], "decode_tok_s": r1["timings"]["predicted_per_second"],
                "ttft_ms_cached": round(r2["ttft_s"] * 1000, 1), "cached": r2["timings"].get("images_cached")}
        out["image"] = img_rows
        out["decode_median"] = statistics.median(out["decode"]["tok_s"])
    finally:
        app.shutdown()
        srv.shutdown()
        srv.server_close()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
