#!/usr/bin/env python3
"""Concurrent-stream benchmark of `q4 serve` (the JSON-lines engine protocol), no HTTP in the loop.

One engine process, S generate requests of the same prompt family, each `--gen` tokens greedy:
  --agents N : sessions the engine is started with (1 = the serial single-sequence path; 2..4 = concurrent)
  --streams S: requests sent at once (concurrent) or one after another (--serial)
Reports per-request TTFT and total latency, aggregate tok/s over the window, and the engine process's VmHWM.

usage:
  python3 bench_conc.py --engine /mnt/ssd/orinfer-conc/build/q4/q4 --agents 4 --streams 4 --gen 200
  python3 bench_conc.py ... --streams 4 --serial          # serial baseline of the same build
  ... --batch 0                                           # concurrent, time-sliced, no batched decode
"""
import argparse
import json
import os
import subprocess
import sys
import time

MODEL = "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
PROMPTS = "/data/orinfer-qwen4-out/speed/prompts/ornith_1024.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="/mnt/ssd/orinfer-conc/build/q4/q4")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--agents", type=int, default=1)
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--prompt-tokens", type=int, default=200)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--pf-slice", type=int, default=128)
    ap.add_argument("--serial", action="store_true", help="send the requests one after another (baseline)")
    ap.add_argument("--spec", default="none", help="engine --spec mode: none | off | auto (MTP loaded for off/auto)")
    ap.add_argument("--vary", action="store_true", help="different prompt slice per stream")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--warmup", type=int, default=1, help="untimed pass first (PLE page cache, kernels)")
    args = ap.parse_args()

    ids = json.load(open(PROMPTS))
    if len(ids) < args.prompt_tokens:
        sys.exit("prompt file too short")
    prompts = []
    for k in range(args.streams):
        off = (k * 97) % max(1, len(ids) - args.prompt_tokens) if args.vary else 0
        prompts.append(ids[off:off + args.prompt_tokens])

    argv = [args.engine, "serve", "--model", args.model, "--ctx", str(args.ctx), "--agents", str(args.agents),
            "--batch", str(args.batch), "--pf-slice", str(args.pf_slice), "--spec", args.spec]
    log = open("/tmp/bench_conc_engine.log", "wb")
    t_start = time.time()
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0)
    t_ready = None
    events = []
    try:
        while True:
            line = p.stdout.readline()
            if not line:
                sys.exit("engine exited before ready (see /tmp/bench_conc_engine.log)")
            ev = json.loads(line)
            events.append(ev)
            if ev.get("ev") == "ready":
                t_ready = time.time()
                print("engine ready in %.1f s (ctx %d, agents %s, batch %s, pid %s)" %
                      (ev.get("load_s", 0), ev.get("ctx", 0), ev.get("agents"), ev.get("batch"), ev.get("pid")))
                break
            if time.time() - t_start > args.timeout:
                sys.exit("engine did not become ready")

        def send(k, t0, n):
            req = {"op": "generate", "id": "s%d" % k, "input": [{"ids": prompts[k]}],
                   "max_tokens": n, "ignore_eos": True, "temperature": 0, "seed": args.seed}
            p.stdin.write((json.dumps(req) + "\n").encode())
            p.stdin.flush()
            return t0

        def run_once(n, gens, tag):
            rec = {("s%d" % k): {"send": None, "first": None, "done": None, "gen": 0, "pf": 0.0, "dc": 0.0} for k in range(args.streams)}
            if args.serial:
                for k in range(args.streams):
                    rec["s%d" % k]["send"] = send(k, time.time(), n)
                    while rec["s%d" % k]["done"] is None:
                        line = p.stdout.readline()
                        if not line:
                            sys.exit("engine died")
                        ev = json.loads(line)
                        r = rec.get(ev.get("id"))
                        if ev.get("ev") == "tok" and r is not None and r["first"] is None:
                            r["first"] = time.time()
                        if ev.get("ev") == "done" and r is not None:
                            r["done"] = time.time()
                            r["gen"] = ev.get("gen_tokens", 0)
                            r["pf"] = ev.get("prefill_s", 0.0)
                            r["dc"] = ev.get("decode_s", 0.0)
            else:
                for k in range(args.streams):
                    rec["s%d" % k]["send"] = send(k, time.time(), n)
                left = set(rec)
                while left:
                    line = p.stdout.readline()
                    if not line:
                        sys.exit("engine died")
                    ev = json.loads(line)
                    i = ev.get("id")
                    if i in rec:
                        r = rec[i]
                        if ev.get("ev") == "tok" and r["first"] is None:
                            r["first"] = time.time()
                        if ev.get("ev") == "done":
                            r["done"] = time.time()
                            r["gen"] = ev.get("gen_tokens", 0)
                            r["pf"] = ev.get("prefill_s", 0.0)
                            r["dc"] = ev.get("decode_s", 0.0)
                            left.discard(i)
            if tag:
                print("warm-up %s: %s" % (tag, " ".join("%d" % rec[r]["gen"] for r in sorted(rec))))
            return rec

        for w in range(args.warmup):   # same prompts, 1 token: the PLE rows of the prompt end up in the page cache
            run_once(1, 1, "pass %d" % (w + 1))
        rec = run_once(args.gen, args.gen, None)
        # status: gpu free after the run, then peak memory of the process
        p.stdin.write((json.dumps({"op": "status", "rid": "x"}) + "\n").encode())
        p.stdin.flush()
        st = None
        while st is None:
            line = p.stdout.readline()
            if not line:
                break
            ev = json.loads(line)
            if ev.get("ev") == "status" and ev.get("rid") == "x":
                st = ev
        hwm = rss = 0
        try:
            for ln in open("/proc/%d/status" % p.pid):
                if ln.startswith("VmHWM:"):
                    hwm = int(ln.split()[1])
                elif ln.startswith("VmRSS:"):
                    rss = int(ln.split()[1])
        except OSError:
            pass
        rows = []
        for k in range(args.streams):
            r = rec["s%d" % k]
            rows.append((k, r["first"] - r["send"], r["done"] - r["send"], r["gen"], r["dc"]))
        rows.sort(key=lambda x: x[0])
        t_end = max(r["done"] for r in rec.values())
        t_begin = min(r["send"] for r in rec.values())
        wall = t_end - t_begin
        total = sum(r["gen"] for r in rec.values())
        print("%-4s %9s %9s %8s %8s %8s" % ("req", "ttft_s", "total_s", "gen", "dec_s", "dec_t/s"))
        for k, ttft, tot, gen, dc in rows:
            print("%-4d %9.3f %9.3f %8d %8.3f %8.1f" % (k, ttft, tot, gen, dc, max(gen - 1, 0) / max(dc, 1e-9)))
        print("window %.2f s, %d tokens, aggregate %.2f tok/s, mean ttft %.3f s, max total %.2f s" %
              (wall, total, total / wall, sum(r[1] for r in rows) / len(rows), max(r[2] for r in rows)))
        print("peak VmHWM %.2f GB (RSS %.2f GB)%s" % (hwm / 1e6, rss / 1e6,
              ", gpu free %.0f MiB" % st["gpu_free_mib"] if st else ""))
        p.stdin.write(b'{"op":"quit"}\n')
        p.stdin.flush()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
    finally:
        if p.poll() is None:
            p.kill()


if __name__ == "__main__":
    main()
