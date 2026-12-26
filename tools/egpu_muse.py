#!/usr/bin/env python3
"""Experimental two-worker Muse Glimmer 1.5 30B runner.

prefix: Orin iGPU, layers [0,split), token embeddings.
suffix: RTX 3080 via dgpu-run, layers [split,52) + output head.

Only the float32 residual activation x [T, E] crosses AF_UNIX. The prefix owns
the KV caches of its layers, the suffix owns its layers' KV caches. Plain greedy,
target model only (no DFlash2 drafter, no sampling, no server).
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

MAGIC = 0x4D475045
OP_STEP = 1
OP_PREFILL = 2
OP_RESET = 3
OP_QUIT = 99
E, NL, VOCAB = 6656, 52, 202048
TMAX_PF = 512
FLOATS_PER_ROW = E


def header(op: int, a: int = 0, b: int = 0, nfloats: int = 0) -> bytes:
    return struct.pack("<IIiiI", MAGIC, op, a, b, nfloats)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    out: list[bytes] = []
    got = 0
    while got < n:
        chunk = sock.recv(min(n - got, 32 * 1024 * 1024))
        if not chunk:
            raise EOFError(f"socket closed after {got}/{n} bytes")
        out.append(chunk)
        got += len(chunk)
    return b"".join(out)


def recv_i32(sock: socket.socket) -> int:
    return struct.unpack("<i", recv_exact(sock, 4))[0]


class Worker:
    def __init__(self, name: str, proc: subprocess.Popen, sock: socket.socket, log: Path):
        self.name, self.proc, self.sock, self.log = name, proc, sock, log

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

    def reset(self) -> None:
        self.sock.sendall(header(OP_RESET))
        if recv_i32(self.sock) != 0:
            raise RuntimeError(f"{self.name}: reset failed")

    def close(self) -> None:
        try:
            if self.sock.fileno() >= 0:
                try:
                    self.sock.sendall(header(OP_QUIT))
                except OSError:
                    pass
                self.sock.close()
        finally:
            if self.proc.poll() is None:
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.terminate()


class Prefix(Worker):
    def step(self, tok: int, pos: int) -> bytes:
        self.sock.sendall(header(OP_STEP, tok, pos, FLOATS_PER_ROW))
        return recv_exact(self.sock, FLOATS_PER_ROW * 4)

    def prefill(self, tokens: list[int], base: int) -> bytes:
        t = len(tokens)
        self.sock.sendall(header(OP_PREFILL, t, base, t * FLOATS_PER_ROW))
        self.sock.sendall(struct.pack(f"<{t}i", *tokens))
        return recv_exact(self.sock, t * FLOATS_PER_ROW * 4)


class Suffix(Worker):
    def step(self, tok: int, pos: int, x: bytes) -> int:
        if len(x) != FLOATS_PER_ROW * 4:
            raise ValueError("bad x size")
        self.sock.sendall(header(OP_STEP, tok, pos, FLOATS_PER_ROW))
        self.sock.sendall(x)
        return recv_i32(self.sock)

    def prefill(self, x: bytes, t: int, base: int) -> int:
        if len(x) != t * FLOATS_PER_ROW * 4:
            raise ValueError("bad x prefill size")
        self.sock.sendall(header(OP_PREFILL, t, base, t * FLOATS_PER_ROW))
        self.sock.sendall(x)
        return recv_i32(self.sock)


def tail(path: Path, n: int = 30) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log)"


def wait_socket(proc: subprocess.Popen, path: Path, name: str, log: Path, timeout: float) -> socket.socket:
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited rc={proc.returncode}\n{tail(log)}")
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(str(path))
            return s
        except OSError:
            s.close()
            time.sleep(0.1)
    raise TimeoutError(f"{name} not ready after {timeout}s\n{tail(log)}")


def launch(args, log_dir: Path) -> tuple[Prefix, Suffix]:
    binary = Path(args.binary).resolve()
    dgpu = Path(args.dgpu_run)
    if not binary.is_file():
        raise SystemExit(f"missing Muse worker binary: {binary}")
    if not dgpu.is_file():
        raise SystemExit(f"missing dgpu-run helper: {dgpu}")
    ss = Path(f"/tmp/musegpu-{os.getpid()}-suffix.sock")
    ps = Path(f"/tmp/musegpu-{os.getpid()}-prefix.sock")
    for p in (ss, ps):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    stdbuf = shutil.which("stdbuf") or "stdbuf"
    common = [str(binary), "egpu-worker", "--model", args.model, "--ctx", str(args.ctx),
              "--egpu-split", str(args.split)]
    suffix_cmd = [str(dgpu), stdbuf, "-oL", "-eL", *common, "--egpu-role", "suffix", "--egpu-socket", str(ss)]
    prefix_cmd = [stdbuf, "-oL", "-eL", *common, "--egpu-role", "prefix", "--egpu-socket", str(ps)]
    sl, pl = log_dir / "suffix-rtx3080.log", log_dir / "prefix-orin.log"
    fs, fp = open(sl, "w"), open(pl, "w")
    print(f"[muse-egpu] starting: Orin layers [0,{args.split}), RTX 3080 layers [{args.split},{NL}) + head", flush=True)
    proc_s = subprocess.Popen(suffix_cmd, stdout=fs, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    proc_p = subprocess.Popen(prefix_cmd, stdout=fp, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    fs.close()
    fp.close()
    suffix = prefix = None
    try:
        suffix = Suffix("suffix", proc_s, wait_socket(proc_s, ss, "suffix/RTX3080", sl, args.load_timeout), sl)
        print("[muse-egpu] RTX 3080 suffix ready", flush=True)
        prefix = Prefix("prefix", proc_p, wait_socket(proc_p, ps, "prefix/Orin", pl, args.load_timeout), pl)
        print("[muse-egpu] Orin prefix ready", flush=True)
        return prefix, suffix
    except Exception:
        for w, proc in ((suffix, proc_s), (prefix, proc_p)):
            if w:
                w.terminate()
            elif proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        raise


def tokenize(binary: str, model: str, text: str) -> list[int]:
    p = subprocess.run([binary, "tokenize", "--model", model, "--prompt", text],
                       check=True, text=True, capture_output=True)
    ids = [int(x) for x in p.stdout.strip().split()]
    if not ids:
        raise RuntimeError("tokenizer returned no ids")
    return ids


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default=str(repo / "build/muse/muse"))
    ap.add_argument("--model", default="/mnt/ssd/models/muse/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--split", type=int, default=28, help="first suffix/RTX layer (0..51)")
    ap.add_argument("--dgpu-run", default="/usr/local/sbin/dgpu-run")
    ap.add_argument("--tokens", help="little-endian int32 token ids")
    ap.add_argument("--prompt", help="UTF-8 text; tokenized by `muse tokenize`")
    ap.add_argument("--gen", type=int, default=32, help="greedy tokens to emit, including first from prefill")
    ap.add_argument("--prefill-chunk", type=int, default=TMAX_PF)
    ap.add_argument("--log-dir")
    ap.add_argument("--json-out")
    ap.add_argument("--load-timeout", type=float, default=240)
    args = ap.parse_args()
    if not (0 < args.split < NL):
        ap.error(f"--split must be in 1..{NL-1}")
    if args.gen <= 0:
        ap.error("--gen must be positive")
    if args.ctx > 4096:
        print("[muse-egpu] note: only ctx <= 4096 was validated", file=sys.stderr)
    binary = str(Path(args.binary).resolve())
    if args.tokens:
        import numpy as np
        prompt = [int(x) for x in np.fromfile(args.tokens, dtype="<i4")]
    elif args.prompt is not None:
        prompt = tokenize(binary, args.model, args.prompt)
    else:
        ap.error("--tokens or --prompt is required")
    if len(prompt) + args.gen + 2 > args.ctx:
        ap.error("prompt + --gen does not fit --ctx")
    if not (1 <= args.prefill_chunk <= TMAX_PF):
        ap.error(f"--prefill-chunk must be in 1..{TMAX_PF}")
    log_dir = Path(args.log_dir or (repo / "logs" / time.strftime("muse-egpu-%Y%m%d-%H%M%S")))
    log_dir.mkdir(parents=True, exist_ok=True)
    prefix = suffix = None
    rc = 0
    try:
        prefix, suffix = launch(args, log_dir)
        t_pf = time.perf_counter()
        pending = -1
        for base in range(0, len(prompt), args.prefill_chunk):
            part = prompt[base:base + args.prefill_chunk]
            x = prefix.prefill(part, base)
            pending = suffix.prefill(x, len(part), base)
        t_ready = time.perf_counter()
        out = [pending]
        step_ms: list[float] = []
        prefix_ms: list[float] = []
        suffix_ms: list[float] = []
        for j in range(1, args.gen):
            pos = len(prompt) + j - 1
            t0 = time.perf_counter()
            x = prefix.step(out[-1], pos)
            t1 = time.perf_counter()
            nt = suffix.step(out[-1], pos, x)
            t2 = time.perf_counter()
            prefix_ms.append((t1 - t0) * 1000.0)
            suffix_ms.append((t2 - t1) * 1000.0)
            step_ms.append((t2 - t0) * 1000.0)
            out.append(nt)
        t_done = time.perf_counter()
        print("tokens:", *out)
        print(f"prompt_tokens={len(prompt)} (token ids: {' '.join(str(x) for x in prompt)})")
        print(f"prefill+first: {len(prompt)} prompt tokens in {(t_ready-t_pf)*1000:.1f} ms "
              f"({len(prompt)/(t_ready-t_pf):.2f} tok/s), first={pending}")
        if step_ms:
            total = (t_done - t_ready) * 1000.0
            avg = sum(step_ms) / len(step_ms)
            print(f"decode: {len(out)} emitted in {total:.1f} ms = {len(out)*1000.0/total:.2f} tok/s "
                  f"(CLI-equivalent); {len(step_ms)} measured steps, {avg:.3f} ms/step = {1000.0/avg:.2f} steps/s")
            print(f"stage wall means: prefix(Orin+IPC)={sum(prefix_ms)/len(prefix_ms):.3f} ms, "
                  f"suffix(RTX+IPC)={sum(suffix_ms)/len(suffix_ms):.3f} ms")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({
                "mode": "gen", "prompt_tokens": prompt, "tokens": out, "split": args.split,
                "ctx": args.ctx, "prefill_ms": (t_ready-t_pf)*1000.0,
                "decode_ms_total": (t_done-t_ready)*1000.0 if step_ms else 0.0,
                "decode_step_ms": step_ms, "prefix_ms": prefix_ms, "suffix_ms": suffix_ms,
                "prefix_mean_ms": sum(prefix_ms)/len(prefix_ms) if step_ms else None,
                "suffix_mean_ms": sum(suffix_ms)/len(suffix_ms) if step_ms else None,
                "model": args.model, "log_dir": str(log_dir),
                "prefix_layers": [0,args.split], "suffix_layers": [args.split,NL],
            }, indent=2) + "\n")
        print(f"[muse-egpu] logs: {log_dir}")
    except Exception as e:
        print(f"[muse-egpu] ERROR {type(e).__name__}: {e}", file=sys.stderr)
        rc = 1
    finally:
        if prefix:
            prefix.close()
        if suffix:
            suffix.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
