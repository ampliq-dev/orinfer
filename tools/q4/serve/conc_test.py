#!/usr/bin/env python3
"""Does concurrency change the tokens? Engine-level check (JSON-lines protocol, no HTTP).

One engine process per mode (--agents 4, --pf-slice 2048 so every prompt is one chunk in both passes):
  1. four requests sent at once (batched decode), their greedy token ids collected;
  2. the same four requests one after another (one session busy at a time);
  3. the same four again with --batch 0 (time-sliced single steps, no batched decode);
  4. the same four with --pf-batch 0 (prompt slices one session at a time, the old chunk path).
All three must give identical token ids per stream: concurrency changes *when* a step runs, not what it computes.

usage: python3 conc_test.py [--engine PATH] [--n 24] [--ctx 8192]
"""
import argparse
import json
import subprocess
import sys
import time

MODEL = "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
PROMPTS = "/data/orinfer-qwen4-out/speed/prompts/ornith_1024.json"


def wait_mem(gb):
    """a previous engine's 24 GB must really be back before the next model load (/data/locks/README.txt)"""
    avail = 0
    for _ in range(600):
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                avail = int(ln.split()[1]) / 1048576.0
        if avail >= gb:
            return
        time.sleep(1)
    sys.exit("only %.1f GB available before a model load" % avail)


class Eng:
    def __init__(self, engine, ctx, batch, agents=4, pf_batch=1):
        wait_mem(40)
        argv = [engine, "serve", "--model", MODEL, "--ctx", str(ctx), "--agents", str(agents),
                "--batch", str(batch), "--pf-slice", "2048", "--pf-batch", str(pf_batch)]
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open("/tmp/conc_test_engine.log", "ab"), bufsize=0)
        t0 = time.time()
        while True:
            line = self.p.stdout.readline()
            if not line:
                sys.exit("engine exited during load")
            ev = json.loads(line)
            if ev.get("ev") == "ready":
                print("ready: agents %s batch %s (%.1f s)" % (ev.get("agents"), ev.get("batch"), time.time() - t0), flush=True)
                break

    def send(self, k, ids, n):
        self.p.stdin.write((json.dumps({"op": "generate", "id": "r%d" % k, "input": [{"ids": ids}], "max_tokens": n,
                                        "ignore_eos": True, "temperature": 0}) + "\n").encode())
        self.p.stdin.flush()

    def run(self, prompts, n, concurrent):
        out = {k: [] for k in range(len(prompts))}
        left = set(out)
        if concurrent:
            for k in range(len(prompts)):
                self.send(k, prompts[k], n)
        while left:
            if not concurrent:
                self.send(min(left), prompts[min(left)], n)
            while True:
                line = self.p.stdout.readline()
                if not line:
                    sys.exit("engine died")
                ev = json.loads(line)
                if ev.get("ev") == "tok":
                    out[int(ev["id"][1])].append(ev["t"])
                elif ev.get("ev") == "done":
                    left.discard(int(ev["id"][1]))
                    if ev.get("reason") != "length":
                        print("  odd reason", ev["id"], ev.get("reason"), flush=True)
                    break
        return out

    def quit(self):
        try:
            self.p.stdin.write(b'{"op":"quit"}\n')
            self.p.stdin.flush()
            self.p.wait(20)
        except Exception:  # noqa: BLE001
            self.p.kill()
        wait_mem(40)   # reaped, but the 24 GB take a moment to come back before the next load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="/mnt/ssd/orinfer-conc/build/q4/q4")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--ctx", type=int, default=8192)
    args = ap.parse_args()
    ids = json.load(open(PROMPTS))
    prompts = [ids[(k * 97) % 7:][:200] for k in range(4)]
    res = {}
    for name, batch, concurrent, pfb in (("concurrent", 1, True, 1), ("serial", 1, False, 1),
                                         ("sliced", 0, True, 1), ("pf-serial", 1, True, 0)):
        e = Eng(args.engine, args.ctx, batch, pf_batch=pfb)
        res[name] = e.run(prompts, args.n, concurrent)
        e.quit()
        print("%-10s tokens %s" % (name, [len(res[name][k]) for k in range(4)]), flush=True)
    ok = True
    for k in range(4):
        for other in ("serial", "sliced", "pf-serial"):
            same = res["concurrent"][k] == res[other][k]
            ok &= same
            print("stream %d concurrent == %-8s %s" % (k, other, "yes" if same else "NO"), flush=True)
    print("stream0:", res["concurrent"][0][:8], "...", res["concurrent"][0][-4:], flush=True)
    print("RESULT:", "IDENTICAL" if ok else "DIFFERENT", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
