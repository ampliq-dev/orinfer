#!/usr/bin/env python3
"""Two-GPU Mistral 5 Nano runner (proof of concept).

prefix worker: Orin iGPU, layers [0, split)
suffix worker: RTX 3080 via dgpu-run, layers [split, 40), including its KV/GDN state

The workers and their AF_UNIX wire protocol live in engine/mistral5/m5.cu.
Only greedy decoding is implemented here; the baseline engine still owns MTP/speculation.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

MAGIC = 0x4D354547
OP_STEP = 1
OP_PREFILL = 2
OP_RESET = 3
OP_STEP_LOGITS = 4
OP_PREFILL_LOGITS = 5
OP_QUIT = 99
HC, E, VOCAB, NL = 3, 3072, 262144, 40
STREAM_FLOATS = HC * E


def wire_header(op: int, a: int, b: int, nfloats: int = 0) -> bytes:
    return struct.pack("<IIiiI", MAGIC, op, a, b, nfloats)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    parts: list[bytes] = []
    got = 0
    while got < n:
        chunk = sock.recv(min(n - got, 16 * 1024 * 1024))
        if not chunk:
            raise EOFError(f"socket closed after {got}/{n} bytes")
        parts.append(chunk)
        got += len(chunk)
    return b"".join(parts)


def recv_i32(sock: socket.socket) -> int:
    return struct.unpack("<i", recv_exact(sock, 4))[0]


class Worker:
    def __init__(self, name: str, proc: subprocess.Popen, sock: socket.socket,
                 log_path: Path) -> None:
        self.name = name
        self.proc = proc
        self.sock = sock
        self.log_path = log_path

    def reset(self) -> None:
        self.sock.sendall(wire_header(OP_RESET, 0, 0))
        ok = recv_i32(self.sock)
        if ok != 0:
            raise RuntimeError(f"{self.name}: reset returned {ok}")

    def close(self) -> None:
        try:
            if self.sock.fileno() >= 0:
                try:
                    self.sock.sendall(wire_header(OP_QUIT, 0, 0))
                except OSError:
                    pass
                self.sock.close()
        finally:
            if self.proc.poll() is None:
                try:
                    self.proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.terminate()

    def terminate(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait()


class Prefix(Worker):
    def step(self, tok: int, pos: int) -> bytes:
        self.sock.sendall(wire_header(OP_STEP, tok, pos, STREAM_FLOATS))
        data = recv_exact(self.sock, STREAM_FLOATS * 4)
        return data

    def prefill(self, tokens: list[int], base: int) -> bytes:
        t = len(tokens)
        self.sock.sendall(wire_header(OP_PREFILL, t, base, t * STREAM_FLOATS))
        self.sock.sendall(struct.pack(f"<{t}i", *tokens))
        return recv_exact(self.sock, t * STREAM_FLOATS * 4)


class Suffix(Worker):
    def step(self, tok: int, pos: int, streams: bytes, want_logits: bool = False):
        op = OP_STEP_LOGITS if want_logits else OP_STEP
        self.sock.sendall(wire_header(op, tok, pos, STREAM_FLOATS))
        self.sock.sendall(streams)
        arg = recv_i32(self.sock)
        if not want_logits:
            return arg
        import numpy as np
        logits = np.frombuffer(recv_exact(self.sock, VOCAB * 4), dtype="<f4").copy()
        return arg, logits

    def prefill(self, streams: bytes, t: int, base: int, want_logits: bool = False):
        nf = t * STREAM_FLOATS
        if len(streams) != nf * 4:
            raise ValueError(f"expected {nf * 4} stream bytes, got {len(streams)}")
        op = OP_PREFILL_LOGITS if want_logits else OP_PREFILL
        self.sock.sendall(wire_header(op, t, base, nf))
        self.sock.sendall(streams)
        arg = recv_i32(self.sock)
        if not want_logits:
            return arg
        import numpy as np
        logits = np.frombuffer(recv_exact(self.sock, VOCAB * 4), dtype="<f4").copy()
        return arg, logits


def read_ids(path: str) -> list[int]:
    import numpy as np
    a = np.fromfile(path, dtype="<i4")
    if a.size == 0:
        raise SystemExit(f"empty token file: {path}")
    return [int(x) for x in a]


def tail(path: Path, lines: int = 30) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


def wait_socket(proc: subprocess.Popen, path: Path, name: str, log: Path,
                timeout_s: float) -> socket.socket:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited rc={proc.returncode}\n{tail(log)}")
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(str(path))
            return s
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            s.close()
            time.sleep(0.1)
    raise TimeoutError(f"{name} not ready after {timeout_s:.0f}s\n{tail(log)}")


def launch(args, log_dir: Path) -> tuple[Prefix, Suffix]:
    binary = Path(args.binary).resolve()
    if not binary.is_file():
        raise SystemExit(f"missing worker binary: {binary}")
    dgpu_run = Path(args.dgpu_run)
    if not dgpu_run.is_file():
        raise SystemExit(f"missing dgpu-run helper: {dgpu_run}")

    suffix_sock = Path(f"/tmp/m5egpu-{os.getpid()}-suffix.sock")
    prefix_sock = Path(f"/tmp/m5egpu-{os.getpid()}-prefix.sock")
    for p in (suffix_sock, prefix_sock):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    prefix_mask = (1 << args.split) - 1
    suffix_mask = ((1 << NL) - 1) & ~prefix_mask
    common = [str(binary), "--model", args.model]
    if args.patch:
        common += ["--patch", args.patch]
    common += ["--ctx", str(args.ctx), "--egpu-split", str(args.split)]
    stdbuf = shutil.which("stdbuf") or "stdbuf"

    suffix_cmd = [
        str(dgpu_run), stdbuf, "-oL", "-eL", *common,
        "--egpu-worker", "suffix", "--egpu-socket", str(suffix_sock),
        "--egpu-pf-cap", str(args.suffix_pf_cap), "--layers", hex(suffix_mask),
    ]
    prefix_cmd = [
        stdbuf, "-oL", "-eL", *common,
        "--egpu-worker", "prefix", "--egpu-socket", str(prefix_sock),
        "--egpu-pf-cap", str(args.prefix_pf_cap), "--layers", hex(prefix_mask),
    ]
    suffix_log = log_dir / "suffix-rtx3080.log"
    prefix_log = log_dir / "prefix-orin.log"
    fs = open(suffix_log, "w")
    fp = open(prefix_log, "w")
    print(f"[egpu] starting prefix [0,{args.split}) on Orin and suffix [{args.split},{NL}) on RTX 3080", flush=True)
    # dGPU loads first; the two model loads then run concurrently.
    ps = subprocess.Popen(suffix_cmd, stdout=fs, stderr=subprocess.STDOUT,
                          stdin=subprocess.DEVNULL, start_new_session=True)
    pp = subprocess.Popen(prefix_cmd, stdout=fp, stderr=subprocess.STDOUT,
                          stdin=subprocess.DEVNULL, start_new_session=True)
    fs.close()
    fp.close()
    prefix: Prefix | None = None
    suffix: Suffix | None = None
    try:
        ss = wait_socket(ps, suffix_sock, "suffix/RTX3080", suffix_log, args.load_timeout)
        suffix = Suffix("suffix", ps, ss, suffix_log)
        print("[egpu] RTX 3080 suffix ready", flush=True)
        psock = wait_socket(pp, prefix_sock, "prefix/Orin", prefix_log, args.load_timeout)
        prefix = Prefix("prefix", pp, psock, prefix_log)
        print("[egpu] Orin prefix ready", flush=True)
        return prefix, suffix
    except Exception:
        if suffix:
            suffix.terminate()
        elif ps.poll() is None:
            try:
                os.killpg(ps.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        if prefix:
            prefix.terminate()
        elif pp.poll() is None:
            try:
                os.killpg(pp.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for p in (suffix_sock, prefix_sock):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        raise


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default=str(repo / "build/nc/nc"))
    ap.add_argument("--model", default="/mnt/ssd/models/m5_nano.m5pk")
    ap.add_argument("--patch", default="/home/orin/m5_nano_q6sel.patch")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--split", type=int, default=33, help="first suffix/RTX layer (0..39)")
    ap.add_argument("--dgpu-run", default="/usr/local/sbin/dgpu-run")
    ap.add_argument("--tokens", help="little-endian int32 token file")
    ap.add_argument("--tokens-csv", help="comma-separated token ids instead of --tokens")
    ap.add_argument("--gen", type=int, default=0, help="greedy tokens to generate")
    ap.add_argument("--bench", type=int, default=0, help="synthetic decode benchmark tokens")
    ap.add_argument("--depth", type=int, default=1027, help="initial position for --bench")
    ap.add_argument("--prefix-pf-cap", type=int, default=2048)
    ap.add_argument("--suffix-pf-cap", type=int, default=1024)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--log-dir")
    ap.add_argument("--logits-out", help="raw float32 logits of the final prompt token")
    ap.add_argument("--json-out", help="write timing data as JSON")
    ap.add_argument("--load-timeout", type=float, default=300)
    args = ap.parse_args()
    if not (0 < args.split < NL):
        ap.error(f"--split must be in 1..{NL - 1}")
    if args.gen <= 0 and args.bench <= 0:
        ap.error("choose --gen N or --bench N")
    if args.tokens and args.tokens_csv:
        ap.error("use one of --tokens and --tokens-csv")
    if args.tokens:
        prompt = read_ids(args.tokens)
    elif args.tokens_csv:
        prompt = [int(x) for x in args.tokens_csv.split(",") if x.strip()]
    else:
        ap.error("--tokens or --tokens-csv is required")
    if args.gen > 0 and len(prompt) > args.ctx:
        ap.error("prompt longer than --ctx")
    if args.bench and args.depth + args.bench + 2 >= args.ctx:
        ap.error("--depth + --bench must fit --ctx")
    log_dir = Path(args.log_dir or (repo / "logs" / time.strftime("run-%Y%m%d-%H%M%S")))
    log_dir.mkdir(parents=True, exist_ok=True)

    prefix = suffix = None
    rc = 0
    try:
        prefix, suffix = launch(args, log_dir)
        if args.gen > 0:
            # Token-by-token here means chunked prompt prefill across the two workers.
            chunk = args.prefill_chunk
            if chunk > args.prefix_pf_cap or chunk > args.suffix_pf_cap:
                ap.error("--prefill-chunk exceeds a worker's pf cap")
            t0 = time.perf_counter()
            pending = -1
            for base in range(0, len(prompt), chunk):
                part = prompt[base:base + chunk]
                streams = prefix.prefill(part, base)
                want_logits = bool(args.logits_out) and base + len(part) == len(prompt)
                if want_logits:
                    pending, logits = suffix.prefill(streams, len(part), base, True)
                    logits.tofile(args.logits_out)
                else:
                    pending = suffix.prefill(streams, len(part), base, False)
            t1 = time.perf_counter()
            out = [pending]
            decode_ms: list[float] = []
            for j in range(1, args.gen):
                t = time.perf_counter()
                pos = len(prompt) + j - 1
                streams = prefix.step(out[-1], pos)
                out.append(suffix.step(out[-1], pos, streams))
                decode_ms.append((time.perf_counter() - t) * 1000.0)
            t2 = time.perf_counter()
            print("tokens:", *out)
            print(f"prefill: {len(prompt)} tokens in {(t1 - t0) * 1000:.1f} ms "
                  f"({len(prompt) / max(t1 - t0, 1e-9):.2f} tok/s)")
            if decode_ms:
                avg = sum(decode_ms) / len(decode_ms)
                print(f"decode: {len(decode_ms)} tokens in {(t2 - t1) * 1000:.2f} ms -> "
                      f"{1000.0 / avg:.2f} tok/s ({avg:.3f} ms/token wall; "
                      f"median {pct(decode_ms, .5):.3f}, p95 {pct(decode_ms, .95):.3f})")
            result = {"mode": "gen", "tokens": out, "prompt_tokens": len(prompt),
                      "prefill_ms": (t1 - t0) * 1000.0, "decode_ms": decode_ms}
        else:
            n = args.bench
            tok = prompt[0]
            prefix.reset()
            suffix.reset()
            # Mirrors orinfer-m5 --bench: one warm-up token at --depth is outside the interval.
            streams = prefix.step(tok, args.depth)
            pending = suffix.step(tok, args.depth, streams)
            prefix_ms: list[float] = []
            suffix_ms: list[float] = []
            t0 = time.perf_counter()
            for i in range(n):
                pos = args.depth + 1 + i
                a = time.perf_counter()
                streams = prefix.step(tok, pos)
                b = time.perf_counter()
                pending = suffix.step(tok, pos, streams)
                c = time.perf_counter()
                prefix_ms.append((b - a) * 1000.0)
                suffix_ms.append((c - b) * 1000.0)
            total_ms = (time.perf_counter() - t0) * 1000.0
            avg = total_ms / n
            print(f"decode: {n} tokens in {total_ms:.2f} ms -> {1000.0 / avg:.2f} tok/s "
                  f"({avg:.3f} ms/token wall)")
            print(f"stage wall means: prefix(Orin+IPC)={sum(prefix_ms)/n:.3f} ms, "
                  f"suffix(RTX+IPC)={sum(suffix_ms)/n:.3f} ms; last argmax={pending}")
            result = {"mode": "bench", "tokens": n, "depth": args.depth,
                      "total_ms": total_ms, "ms_per_token": avg, "tok_s": 1000.0 / avg,
                      "prefix_ms": prefix_ms, "suffix_ms": suffix_ms,
                      "prefix_mean_ms": sum(prefix_ms) / n,
                      "suffix_mean_ms": sum(suffix_ms) / n,
                      "split": args.split}
        result.update({"split": args.split, "prefix_layers": [0, args.split],
                       "suffix_layers": [args.split, NL], "ctx": args.ctx,
                       "model": args.model, "patch": args.patch,
                       "log_dir": str(log_dir)})
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(result, indent=2) + "\n")
        print(f"[egpu] worker logs: {log_dir}")
    except Exception as e:
        print(f"[egpu] ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        print(f"[egpu] logs: {log_dir}", file=sys.stderr)
        rc = 1
    finally:
        if prefix:
            prefix.close()
        if suffix:
            suffix.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
