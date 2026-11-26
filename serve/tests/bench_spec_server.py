#!/usr/bin/env python3
"""Server-path speed with speculation off / auto (real engine, under the exclusive lock).

    /data/locks/gpu-run bench /data/venv/bin/python serve/tests/bench_spec_server.py --weights ud --part eval|ttft|depth

  eval   the spec branch's eval prompts (code / essay / facts, 256 tokens, cold prompts) x {off, auto} x
         {greedy, T=1 top-k 0 top-p 1 (seeds 1-3), server defaults T=1 top-k 40 top-p 0.95 (seeds 1-3)}, sent through
         /v1/completions as the exact token sequence `orinfer M seval` uses ("Thinking effort level: 0.0"; the chat
         template renders effort 0.0 as "0", a different prompt); --chat: through /v1/chat/completions instead
  ttft   time to first token of short requests (client side, streaming), off and auto, cold prompts
  depth  decode speed after a long document prompt (2k, 4k, 8k, 16k, 30k tokens), greedy 256 tokens, off then auto
         (auto restores the off run's prompt checkpoint: both decode from the same state); prefill speed of the off run
Decode speed is the server's predicted_per_second (fed tokens / decode time). Prints JSON; writes
.scratch/bench_spec_<weights>_<part>.json.
"""
import argparse
import glob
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

PORT = int(os.environ.get("ORINFER_TEST_PORT", "18083"))   # ORINFER_TEST_PORT: another port when the default is taken
PROMPTS = {"code": "Write a Python function that merges overlapping intervals, with a docstring and three unit tests.",
           "essay": "Write a short essay about the history of the printing press and its effect on science.",
           "facts": "List ten facts about the planet Mars, one per line."}


def stream(body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1800)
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


def stream_completion(body):
    """/v1/completions (raw prompt, no template), streaming; the same result shape as stream()"""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1800)
    t0 = time.time()
    c.request("POST", "/v1/completions", body=json.dumps(dict(body, stream=True, stream_options={"include_usage": True})).encode(),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    first, tim, usage = None, None, None
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        j = json.loads(line[6:])
        ch = j.get("choices") or []
        if first is None and ch and ch[0].get("text"):
            first = time.time() - t0
        tim = j.get("timings") or tim
        usage = j.get("usage") or usage
    c.close()
    if r.status != 200:
        raise RuntimeError(r.status)
    return {"ttft_s": first, "wall_s": time.time() - t0, "timings": tim, "usage": usage}


def row(r):
    t = r["timings"]
    s = t.get("speculation") or {}
    return {"tok_s": t["predicted_per_second"], "n": t["predicted_n"], "rounds": s.get("rounds", 0), "tok_round": round(s.get("tokens_per_round", 0), 2),
            "acc": round(s.get("accept_rate", 0), 3), "plain": s.get("plain_steps", 0), "wasted": s.get("wasted_drafts", 0),
            "prefill_tok_s": t["prompt_per_second"], "prompt_n": t["prompt_n"], "cache": t["cache_source"]}


def document(n_chars):
    parts = []
    for p in ["/data/orinfer-ref/text.txt"] + sorted(glob.glob("/data/llama.cpp/docs/**/*.md", recursive=True)):
        try:
            parts.append(open(p, encoding="utf-8", errors="replace").read())
        except OSError:
            pass
        if sum(len(x) for x in parts) > n_chars:
            break
    return "\n\n".join(parts)[:n_chars]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="ud")
    ap.add_argument("--part", default="eval", choices=["eval", "ttft", "depth"])
    ap.add_argument("--depths", default="2048,4096,8192,16384,30000")
    ap.add_argument("--engine", help="engine binary (default: the config's)")
    ap.add_argument("--chat", action="store_true", help="eval part: chat completions with reasoning_effort 0.0 instead of the seval prompt")
    ap.add_argument("--tasks", default="summary", help="depth part: summary (copies from the document: drafts work) and/or poem "
                    "(unrelated prose: drafts mostly fail)")
    ap.add_argument("--samples", default="greedy", help="depth part: greedy, t1 (temperature 1, top-k 0, seeds 1-3), hot (temperature 1.6)")
    a = ap.parse_args()
    scr = os.path.join(ROOT, ".scratch")
    os.makedirs(scr, exist_ok=True)
    cfg = server.load_config(os.path.join(SERVE, "orinfer.json"), {"host": "127.0.0.1", "port": PORT, "weights": a.weights, "engine": a.engine})
    cfg["log"] = os.path.join(scr, "bench_spec.log")
    cfg["engine_log"] = os.path.join(scr, "bench_spec_engine.log")
    app = server.App(cfg)
    srv = server.make_server(app, "127.0.0.1", PORT)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    t0 = time.time()
    app.start()
    out = {"weights": cfg["weights"], "part": a.part}
    try:
        if not app.engine.wait_ready(300):
            raise SystemExit("engine did not start")
        out["load_s_engine"] = app.engine.ready_info.get("load_s")
        out["load_s_wall"] = round(time.time() - t0, 1)
        out["speculation"] = app.engine.ready_info.get("speculation")
        out["load_mib"] = app.engine.ready_info.get("load_mib")
        out["spec_mib"] = app.engine.ready_info.get("spec_mib")
        stream({"messages": [{"role": "user", "content": "Warm-up: say OK."}], "max_tokens": 32, "temperature": 0, "reasoning_effort": "low"})
        if a.part == "eval":
            res = {}
            samp = {"greedy": [dict(temperature=0)],
                    "t1": [dict(temperature=1.0, top_k=0, top_p=1.0, seed=s) for s in (1, 2, 3)],
                    "default": [dict(temperature=1.0, top_k=40, top_p=0.95, seed=s) for s in (1, 2, 3)]}
            for pid, q in PROMPTS.items():
                for sname, kws in samp.items():
                    for mode in ("off", "auto"):
                        rows = []
                        for kw in kws:
                            if a.chat:
                                r = stream(dict(kw, messages=[{"role": "user", "content": q}], max_tokens=256, reasoning_effort=0.0,
                                                speculation=mode, cache_prompt=False))
                            else:  # fe::chat_turn(q, true, "", "0.0"), as seval
                                raw = ("<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|><|message_user|><|content_text|>"
                                       + q + "<|end_message|><|message_model|>")
                                r = stream_completion(dict(kw, prompt=raw, max_tokens=256, speculation=mode, cache_prompt=False))
                            rows.append(row(r))
                        key = "%s %s %s" % (pid, sname, mode)
                        res[key] = {"mean_tok_s": round(statistics.mean(x["tok_s"] for x in rows), 2), "runs": rows}
                        print(key, res[key]["mean_tok_s"], [(x["tok_s"], x["n"], x["tok_round"], x["plain"]) for x in rows], flush=True)
            out["eval"] = res
        elif a.part == "ttft":
            res = {}
            qs = ["What is the capital of France? One word.", "Name the largest planet. One word.", "What is 7 times 8? Just the number."]
            for mode in ("off", "auto", "off", "auto"):
                for q in qs:
                    r = stream({"messages": [{"role": "user", "content": q}], "max_tokens": 64, "temperature": 0, "reasoning_effort": "low",
                                "speculation": mode, "cache_prompt": False})
                    res.setdefault(mode, []).append({"client_ms": round(r["ttft_s"] * 1000, 1), "server_ms": r["timings"]["ttft_ms"],
                                                     "prompt_ms": r["timings"]["prompt_ms"], "prompt_n": r["timings"]["prompt_n"]})
            for mode in ("off", "auto"):
                res[mode + "_median_client_ms"] = statistics.median(x["client_ms"] for x in res[mode])
                res[mode + "_median_server_ms"] = statistics.median(x["server_ms"] for x in res[mode])
            out["ttft"] = res
            print(json.dumps(res), flush=True)
        else:
            res = {}
            doc = document(200000)
            for d in [int(x) for x in a.depths.split(",")]:
                lo, hi = 0, len(doc)
                ids = None
                while hi - lo > 200:  # characters for ~d prompt tokens
                    mid = (lo + hi) // 2
                    n = len(app.engine.tokenize([{"text": doc[:mid]}]))
                    if n < d - 60:
                        lo = mid
                    else:
                        hi = mid
                text = doc[:lo]
                asks = {"summary": "Summarize the document above in detail.",
                        "poem": "Ignore the document above. Write an original, whimsical poem about a lighthouse keeper and a seagull."}
                for task in a.tasks.split(","):
                    msgs = [{"role": "user", "content": text + "\n\n" + asks[task]}]
                    for smp in a.samples.split(","):
                        temp = {"greedy": 0.0, "t1": 1.0, "hot": 1.6}[smp]  # hot: drafts mostly rejected (the gate must stop drafting)
                        kws = [dict(temperature=0)] if smp == "greedy" else [dict(temperature=temp, top_k=0, top_p=1.0, seed=sd) for sd in (1, 2, 3)]
                        offs, autos = [], []
                        for kw in kws:  # off first (cold prefill or the previous request's checkpoint), then auto from the checkpoint
                            offs.append(stream(dict(kw, messages=msgs, max_tokens=256, reasoning_effort=0.0, speculation="off")))
                            autos.append(stream(dict(kw, messages=msgs, max_tokens=256, reasoning_effort=0.0, speculation="auto")))
                        key = "%d %s %s" % (d, task, smp)
                        to = statistics.mean(r["timings"]["predicted_per_second"] for r in offs)
                        ta = statistics.mean(r["timings"]["predicted_per_second"] for r in autos)
                        res[key] = {"prompt_tokens": offs[0]["usage"]["prompt_tokens"], "off": [row(r) for r in offs], "auto": [row(r) for r in autos],
                                    "off_tok_s": round(to, 2), "auto_tok_s": round(ta, 2), "speedup": round(ta / to, 4)}
                        print(key, "off %.2f auto %.2f speedup %.4f prefill %.1f tok/s (%d tokens, %s)" % (
                            to, ta, ta / to, offs[0]["timings"]["prompt_per_second"], offs[0]["timings"]["prompt_n"], offs[0]["timings"]["cache_source"]),
                            json.dumps([row(r) for r in autos]), flush=True)
            out["depth"] = res
    finally:
        app.shutdown()
        srv.shutdown()
        srv.server_close()
    with open(os.path.join(scr, "bench_spec_%s_%s.json" % (a.weights, a.part)), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("eval", "depth")}, indent=1))


if __name__ == "__main__":
    main()
