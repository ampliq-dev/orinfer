#!/usr/bin/env python3
"""Prefix-cache benchmark / hit-miss harness for `q4 serve` (engine protocol).

Starts one q4 serve process, talks the JSON-lines engine protocol, and measures:
  --mode bench : cold vs warm full-prompt prefix at the requested sizes and a shared 8k-prefix + different suffix,
                 with engine prefill_s, client TTFT to first token, prompt tok/s, first-token equality, cache MiB.
  --mode turns : a typical Pi/agent turn sequence (same system prompt + tools, new suffixes / sessions, a changed
                 system prefix) showing source (cold / prefix / live), reused tokens, prefill_s, cache stats.

Token prompts come from a little-endian int32 token corpus (--tokens) sliced by --slices "size:offset,..." and
--system-offset; prompts are built by concatenating slices. Run under the box's GPU lock wrapper, e.g.
  GPU_RUN_GB=32 /data/locks/gpu-run bench python3 bench/prefix_bench.py --mode bench ...
"""
import argparse
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time

DEF_ENGINE = "/mnt/ssd/orinfer-prefix/build/q4/q4"
DEF_MODEL = "/mnt/ssd/models/qwen4-swift-q4/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf"


def read_i32(path):
    b = open(path, "rb").read()
    return list(struct.unpack("<%di" % (len(b) // 4), b))


def proc_mem(pid):
    out = {}
    try:
        for line in open("/proc/%d/status" % pid):
            if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:")):
                k, v = line.split(":")
                out[k] = int(v.split()[0]) / 1024.0
    except OSError:
        pass
    return out


class Server:
    def __init__(self, args):
        cmd = [args.engine, "serve", "--model", args.model, "--ctx", str(args.ctx),
               "--prefix-memory-gib", str(args.prefix_memory_gib)]
        if args.spec:
            cmd += ["--spec", args.spec]
        if args.dh_lo:
            cmd += ["--dh-lo", args.dh_lo]
        if args.ple:
            cmd += ["--ple", args.ple]
        if args.extra:
            cmd += args.extra
        self.args = args
        self.err_path = args.stderr or "/tmp/prefix_bench.err"
        self.err = open(self.err_path, "w")
        t0 = time.time()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
                                  text=True, bufsize=1)
        self.q = queue.Queue()
        self.pid = None
        self.ready = None
        th = threading.Thread(target=self._reader, daemon=True)
        th.start()
        ev = self._next(1200)
        if ev.get("ev") != "ready":
            raise RuntimeError("expected ready, got %r; stderr tail: %s" % (ev, open(self.err_path).read()[-2000:]))
        self.ready = ev
        self.pid = ev.get("pid")
        self.load_s = time.time() - t0

    def _reader(self):
        for line in self.p.stdout:
            try:
                self.q.put(json.loads(line))
            except Exception as e:  # noqa
                self.q.put({"ev": "parse_error", "line": line, "err": repr(e)})
        self.q.put({"ev": "_eof"})

    def _next(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError("timeout waiting for engine event; stderr tail: %s" % open(self.err_path).read()[-2000:])

    def status(self):
        self.p.stdin.write(json.dumps({"op": "status", "rid": "st"}) + "\n")
        self.p.stdin.flush()
        while True:
            e = self._next(30)
            if e.get("ev") == "status":
                return e

    def gen(self, req_id, ids, max_tokens=1, cache=True, speculation=None, temperature=0.0):
        req = {"op": "generate", "id": req_id, "input": [{"ids": ids}], "max_tokens": max_tokens,
               "temperature": temperature, "cache": cache, "seed": 1}
        if speculation is not None:
            req["speculation"] = speculation
        t0 = time.time()
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        pre = done = None
        toks = []
        first_t = None
        while True:
            e = self._next(7200)
            ev = e.get("ev")
            if ev == "prefill":
                pre = e
            elif ev == "tok":
                if first_t is None:
                    first_t = time.time()
                toks.append(e.get("t"))
            elif ev == "done":
                done = e
                break
            elif ev == "error":
                raise RuntimeError("engine error: %r" % e)
        wall = time.time() - t0
        return {"pre": pre, "done": done, "toks": toks,
                "ttft_s": (first_t - t0) if first_t is not None else wall,
                "wall_s": wall, "mem": proc_mem(self.pid)}

    def quit(self):
        try:
            self.p.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def cache_mib(st):
    pc = st.get("prefix_cache") or {}
    return pc.get("mib", 0.0), pc.get("entries", 0), pc.get("evictions", 0), pc.get("hits", 0), pc.get("misses", 0)


def fmt_result(label, r, st, extra=""):
    pre, done = r["pre"], r["done"]
    pc = st.get("prefix_cache") or {}
    prompt_n = pre["prompt_tokens"]
    reused = pre["reused"]
    pf_s = r["wall_s"] if pre is None else r["pre"]["prefill_s"]
    # prefill_s from engine is restore + suffix prefill; client TTFT includes engine queuing/first token
    suffix = prompt_n - reused
    tps = (suffix / pf_s) if (pf_s and pf_s > 1e-9) else 0.0
    print("%-18s prompt=%6d reused=%6d src=%-6s prefilled=%6d prefill_s=%8.4f ttft_s=%8.4f suffix_tps=%8.1f "
          "cache=%7.1f MiB/%d ent evict=%d rss=%.1f hwm=%.1f %s"
          % (label, prompt_n, reused, pre["source"], suffix, pf_s, r["ttft_s"], tps,
             pc.get("mib", 0), pc.get("entries", 0), pc.get("evictions", 0),
             r["mem"].get("VmRSS", 0) / 1024.0, r["mem"].get("VmHWM", 0) / 1024.0, extra), flush=True)


def slices_arg(a):
    sl = {}
    for part in a.slices.split(","):
        size, off = part.split(":")
        sl[int(size)] = int(off)
    return sl


def mode_bench(a, srv, corpus):
    sl = slices_arg(a)
    ok = True
    for size in sorted(sl):
        off = sl[size]
        ids = corpus[off:off + size]
        if len(ids) != size:
            raise SystemExit("corpus too short for slice %d:%d" % (size, off))
        c = srv.gen("cold%d" % size, ids, max_tokens=a.max_tokens)
        st = srv.status()
        fmt_result("cold %d" % size, c, st)
        w = srv.gen("warm%d" % size, ids, max_tokens=a.max_tokens)
        st = srv.status()
        same = c["toks"] == w["toks"]
        ok &= same
        fmt_result("warm %d" % size, w, st, "tokens_same=%s" % same)
    # shared 8k system prefix + different suffixes (128 and 24k tokens -> 32768 total)
    sys_ids = corpus[a.system_offset:a.system_offset + a.system_len]
    if len(sys_ids) != a.system_len:
        raise SystemExit("corpus too short for system slice")
    suffix_a = corpus[2000:2000 + a.suffix_len]
    suffix_b = corpus[2400:2400 + a.suffix_len]
    A = sys_ids + suffix_a
    B = sys_ids + suffix_b
    c = srv.gen("sharedA", A, max_tokens=a.max_tokens)
    st = srv.status()
    fmt_result("shared sys+coldA", c, st)
    w = srv.gen("sharedB", B, max_tokens=a.max_tokens)
    st = srv.status()
    fmt_result("shared sys+B", w, st)
    coldB = srv.gen("sharedBCold", B, max_tokens=a.max_tokens, cache=False)
    st = srv.status()
    same = coldB["toks"] == w["toks"]
    ok &= same
    fmt_result("shared sys+B cold", coldB, st, "tokens_same=%s" % same)
    if a.long_suffix > 0:
        long_suffix = corpus[3000:3000 + a.long_suffix]
        L = sys_ids + long_suffix
        warmL = srv.gen("sharedLongWarm", L, max_tokens=a.max_tokens)
        st = srv.status()
        fmt_result("shared sys+24k warm", warmL, st)
        coldL = srv.gen("sharedLongCold", L, max_tokens=a.max_tokens, cache=False)
        st = srv.status()
        same = coldL["toks"] == warmL["toks"]
        ok &= same
        fmt_result("shared sys+24k cold", coldL, st, "tokens_same=%s" % same)
    print("bench: first tokens %s; ready load %.1fs" % ("IDENTICAL" if ok else "DIFFER", srv.load_s), flush=True)
    return ok


def mode_turns(a, srv, corpus):
    sys_ids = corpus[a.system_offset:a.system_offset + a.system_len]
    if len(sys_ids) != a.system_len:
        raise SystemExit("corpus too short for system slice")
    tail = corpus[1000:1400]
    msg_a = tail[:a.msg_len]
    msg_b = tail[100:a.msg_len + 100]
    msg_c = tail[200:a.msg_len + 200]
    # turn 1: new session A with the system prompt + a suffix -> cold, populates checkpoints
    pA = sys_ids + msg_a
    r = srv.gen("t1", pA, max_tokens=2)
    st = srv.status()
    fmt_result("t1 new session A", r, st)
    toksA = r["toks"]
    # turn 2: exact same prompt (regenerate) -> full prefix hit
    r = srv.gen("t2", pA, max_tokens=2)
    st = srv.status()
    same = r["toks"] == toksA
    fmt_result("t2 regenerate A", r, st, "tokens_same=%s" % same)
    # turn 3: new session B, same system prompt + different suffix -> 8k prefix hit
    pB = sys_ids + msg_b
    r = srv.gen("t3", pB, max_tokens=2)
    st = srv.status()
    fmt_result("t3 new session B", r, st)
    toksB = r["toks"]
    # turn 4: session B continues (previous generated tokens + new user text) -> live reuse
    pB2 = pB + toksB + msg_c
    r = srv.gen("t4", pB2, max_tokens=2)
    st = srv.status()
    fmt_result("t4 B follow-up", r, st)
    # turn 5: new session C with a changed system prompt at token 4000 -> partial match, LCP hint saved
    changed = sys_ids[:a.change_at]
    alt = [(x + 7919 * (i + 1) + 17) % 248320 for i, x in enumerate(sys_ids[a.change_at:])]
    sys_changed = changed + alt
    pC = sys_changed + msg_c
    r = srv.gen("t5", pC, max_tokens=2)
    st = srv.status()
    fmt_result("t5 changed sys C", r, st)
    toksC = r["toks"]
    # turn 6: another session D with the same changed system prompt -> LCP-hint checkpoint hit
    pD = sys_changed + msg_a
    r = srv.gen("t6", pD, max_tokens=2)
    st = srv.status()
    fmt_result("t6 changed sys D", r, st)
    # turn 7: session E back on the original system prompt -> hit at the original checkpoint
    pE = sys_ids + msg_c
    r = srv.gen("t7", pE, max_tokens=2)
    st = srv.status()
    fmt_result("t7 original sys E", r, st)
    print("turns: done; ready load %.1fs" % srv.load_s, flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=DEF_ENGINE)
    ap.add_argument("--model", default=DEF_MODEL)
    ap.add_argument("--ple", default="")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--spec", default="adaptive")
    ap.add_argument("--dh-lo", default="screen")
    ap.add_argument("--prefix-memory-gib", type=float, default=2.0)
    ap.add_argument("--max-tokens", type=int, default=1)
    ap.add_argument("--tokens", required=True, help="little-endian int32 token corpus")
    ap.add_argument("--slices", default="2048:0,8192:4096,32768:20000")
    ap.add_argument("--system-offset", type=int, default=52768)
    ap.add_argument("--system-len", type=int, default=8192)
    ap.add_argument("--suffix-len", type=int, default=128)
    ap.add_argument("--long-suffix", type=int, default=24576)
    ap.add_argument("--msg-len", type=int, default=128)
    ap.add_argument("--change-at", type=int, default=4000)
    ap.add_argument("--mode", choices=["bench", "turns", "both"], default="bench")
    ap.add_argument("--stderr", default="")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()
    corpus = read_i32(a.tokens)
    srv = Server(a)
    print("server ready pid %s load %.1fs ctx %d prefix_cache_mib %s" %
          (srv.pid, srv.load_s, srv.ready.get("ctx"), srv.ready.get("prefix_cache_mib")), flush=True)
    ok = True
    try:
        if a.mode in ("bench", "both"):
            ok &= mode_bench(a, srv, corpus)
        if a.mode == "turns":
            ok &= mode_turns(a, srv, corpus)
    finally:
        srv.quit()
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
