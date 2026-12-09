#!/usr/bin/env python3
"""HTTP concurrency check for the q4 server (`ORINFER_SLOTS=4`, engine `--agents 4`).

Starts the HTTP server from this worktree with a generated config, waits for /health, then:
  1. sends 4 /v1/chat/completions requests at once and reports each one's latency and completion,
  2. repeats one identical request alone and prints its text (compare with --agents 1 / the previous build),
  3. prints /props and /slots so the engine-side agent count is visible.
The server is stopped at the end. Usage:
  python3 http_conc_test.py --engine /mnt/ssd/orinfer-conc/build/q4/q4 --agents 4 --port 8133 --n 32
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"


def post(port, body, out, key):
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.loads(r.read())
        out[key] = {"t": time.time() - t0, "text": d["choices"][0]["message"]["content"], "usage": d.get("usage")}
    except Exception as e:  # noqa: BLE001
        out[key] = {"t": time.time() - t0, "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="/mnt/ssd/orinfer-conc/build/q4/q4")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--slots", type=int, default=0, help="ORINFER_SLOTS (default: same as --agents)")
    ap.add_argument("--port", type=int, default=8133)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--prompt", default="Write a short paragraph about the sea.")
    args = ap.parse_args()
    slots = args.slots or args.agents
    cfg = {"engine": args.engine, "weights": "qwen4",
           "models": {"qwen4": {"profile": "qwen4", "path": MODEL, "engine": args.engine, "engine_args": ["--ctx", str(args.ctx), "--agents", str(args.agents)]}},
           "speculation": "off", "host": "127.0.0.1", "port": args.port, "api_key": None,
           "log": "/tmp/q4conc_http.log", "engine_log": "/tmp/q4conc_engine.log", "max_queue": 16,
           "ready_timeout_s": 900, "restart_on_crash": False}
    cf = "/tmp/q4conc_%d.json" % args.port
    json.dump(cfg, open(cf, "w"), indent=2)
    env = dict(os.environ, ORINFER_SLOTS=str(slots), ORINFER_SERVE="/data/orinfer-gserve/serve")
    srv = subprocess.Popen([sys.executable, os.path.join(HERE, "run_server.py"), "--config", cf],
                           stdout=open("/tmp/q4conc_srv.out", "wb"), stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(1800):
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/health" % args.port, timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001
                pass
            if srv.poll() is not None:
                sys.exit("server exited: see /tmp/q4conc_srv.out")
            time.sleep(1)
        else:
            sys.exit("server not ready")
        print("server ready (agents %d, slots %d)" % (args.agents, slots))
        with urllib.request.urlopen("http://127.0.0.1:%d/props" % args.port, timeout=5) as r:
            pr = json.loads(r.read())
        print("props: speculation %s, model %s" % (pr.get("speculation"), pr.get("model")))
        body = {"model": "qwen4", "messages": [{"role": "user", "content": args.prompt}],
                "max_tokens": args.n, "temperature": 0, "stream": False,
                "chat_template_kwargs": {"reasoning_effort": "none"}}
        out = {}
        th = [threading.Thread(target=post, args=(args.port, body, out, "c%d" % k)) for k in range(args.streams)]
        t0 = time.time()
        for t in th:
            t.start()
        for t in th:
            t.join()
        wall = time.time() - t0
        ok = 0
        for k in range(args.streams):
            r = out["c%d" % k]
            if "error" in r:
                print("c%d: ERROR %s (%.1f s)" % (k, r["error"], r["t"]))
            else:
                ok += 1
                print("c%d: %.2f s, %s tokens, " % (k, r["t"], r["usage"]["completion_tokens"]) + repr(r["text"][:40]))
        print("%d/%d completed, wall %.2f s, %.2f tok/s aggregate" % (ok, args.streams, wall,
              sum(out["c%d" % k]["usage"]["completion_tokens"] for k in range(args.streams) if "error" not in out["c%d" % k]) / wall))
        # one identical request alone: its text is the reference to compare across builds / --agents 1
        out2 = {}
        post(args.port, body, out2, "one")
        print("single:", repr(out2["one"].get("text", out2["one"].get("error"))[:120]))
        with urllib.request.urlopen("http://127.0.0.1:%d/slots" % args.port, timeout=5) as r:
            print("slots:", r.read().decode()[:300])
    finally:
        srv.terminate()
        try:
            srv.wait(20)
        except subprocess.TimeoutExpired:
            srv.kill()


if __name__ == "__main__":
    main()
