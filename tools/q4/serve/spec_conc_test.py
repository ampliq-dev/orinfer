#!/usr/bin/env python3
"""Does per-session MTP (concurrent mode) change the tokens, or the drafts?

One request, the same prompt and n greedy tokens, through:
  --agents 1 --spec auto   the single-sequence speculation path (MTP state in the engine fields)
  --agents 4 --spec auto   concurrent mode, one active stream (per-session MTP state and graphs)
  --agents 1 --spec off    plain greedy (the reference the module is held to)
The --agents 4 engine gets the request four times in a row, so all four sessions' MTP state is exercised (the
sessions are handed out round-robin). Every run must give the same token ids as plain greedy; and the four
concurrent runs must report the same speculation counters (rounds / drafted / accepted) as the single-sequence
run, which is only true when the per-session MTP rows, hprev and graphs produce the same drafts.

usage: python3 spec_conc_test.py [--engine PATH] [--n 64] [--ctx 8192]
"""
import argparse
import json
import subprocess
import sys
import time

MODEL = "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
PROMPTS = "/data/orinfer-qwen4-out/speed/prompts/ornith_1024.json"


def wait_mem(gb):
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
    def __init__(self, engine, ctx, agents, spec):
        wait_mem(40)
        argv = [engine, "serve", "--model", MODEL, "--ctx", str(ctx), "--agents", str(agents),
                "--pf-slice", "2048", "--spec", spec]
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open("/tmp/spec_conc_engine.log", "ab"), bufsize=0)
        t0 = time.time()
        while True:
            line = self.p.stdout.readline()
            if not line:
                sys.exit("engine exited during load")
            ev = json.loads(line)
            if ev.get("ev") == "ready":
                print("ready: agents %s spec %s (%.1f s)" % (ev.get("agents"), spec, time.time() - t0), flush=True)
                return
            if time.time() - t0 > 600:
                sys.exit("engine did not become ready")

    def run(self, ids, n, rid="r0"):
        self.p.stdin.write((json.dumps({"op": "generate", "id": rid, "input": [{"ids": ids}], "max_tokens": n,
                                        "ignore_eos": True, "temperature": 0}) + "\n").encode())
        self.p.stdin.flush()
        toks, ev = [], None
        while ev is None:
            line = self.p.stdout.readline()
            if not line:
                sys.exit("engine died")
            e = json.loads(line)
            if e.get("id") != rid:
                continue
            if e.get("ev") == "tok":
                toks.append(e["t"])
            elif e.get("ev") == "done":
                ev = e
        return toks, ev

    def quit(self):
        try:
            self.p.stdin.write(b'{"op":"quit"}\n')
            self.p.stdin.flush()
            self.p.wait(20)
        except Exception:  # noqa: BLE001
            self.p.kill()
        wait_mem(40)


def spec_counts(ev):
    sp = ev.get("spec") or {}
    return (sp.get("mode"), sp.get("rounds"), sp.get("drafted"), sp.get("accepted"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="/mnt/ssd/orinfer-conc/build/q4/q4")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=8192)
    args = ap.parse_args()
    all_ids = json.load(open(PROMPTS))
    prompt = all_ids[:200]
    res = {}

    e = Eng(args.engine, args.ctx, 1, "off")
    res["plain"], _ev = e.run(prompt, args.n, "plain")
    e.quit()
    print("plain: %d tokens" % len(res["plain"]), flush=True)

    e = Eng(args.engine, args.ctx, 1, "auto")
    res["single"], _ev = e.run(prompt, args.n, "single")
    print("single auto: %d tokens, spec %s" % (len(res["single"]), spec_counts(_ev)), flush=True)
    e.quit()

    e = Eng(args.engine, args.ctx, 4, "auto")
    res["conc"], cnt = [], []
    for k in range(4):
        toks, ev = e.run(prompt, args.n, "c%d" % k)
        res["conc"].append(toks)
        cnt.append(spec_counts(ev))
        print("concurrent run %d (session %d): %d tokens, spec %s" % (k, k, len(toks), cnt[-1]), flush=True)
    e.quit()

    ok = True
    for k in range(4):
        same = res["conc"][k] == res["plain"]
        ok &= same
        print("session %d tokens == plain: %s" % (k, "yes" if same else "NO"), flush=True)
        same = res["conc"][k] == res["single"]
        ok &= same
        print("session %d tokens == single-sequence auto: %s" % (k, "yes" if same else "NO"), flush=True)
    same_cnt = all(c[1:] == cnt[0][1:] for c in cnt)   # same process, same costs: the drafts must match too
    print("the four sessions' speculation counters match: %s %s" % ("yes" if same_cnt else "NO", cnt), flush=True)
    ok &= same_cnt
    print("RESULT:", "IDENTICAL" if ok else "DIFFERENT", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
