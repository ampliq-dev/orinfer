#!/usr/bin/env python3
"""Hash of every GGUF tensor dequantized by gguf-py (the FP64 reference's dequantizer; it promotes these f32
values exactly), in the format `orn deqcheck` prints, for a bit-exact comparison with the engine's arena.

  H = sum_n (bits(v_n) ^ 0xA5A5A5A5) * ((n * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) | 1)  mod 2^64,
  n = row * ne0 + k (GGUF element order), v_n = float32 value.

F8_E4M3 tensors of the native FP8 file: v = e4m3(code) * weight_scale_blk[row] (float32 product, one rounding).

usage: deq_hash.py <model.gguf> <out.txt> [--procs N] [--skip-mtp]   (resumable: results go to <out.txt>.part)
Memory: < 1 GB per process (row chunks of 4M values).
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", "/data/deps/gguf-py"))
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

M1 = np.uint64(0x9E3779B97F4A7C15)
M2 = np.uint64(0x632BE59BD9B4E019)
X = np.uint64(0xA5A5A5A5)
PATH = None
READER = None
BYNAME = None
E4M3 = np.zeros(256, np.float32)
for _i in range(256):
    _s = -1.0 if _i & 0x80 else 1.0
    _e, _m = (_i >> 3) & 0xF, _i & 7
    E4M3[_i] = np.nan if (_i & 0x7F) == 0x7F else _s * (_m / 512.0 if _e == 0 else (1 + _m / 8.0) * 2.0 ** (_e - 7))


def init(path):
    global READER, BYNAME
    READER = GGUFReader(path)
    BYNAME = {t.name: t for t in READER.tensors}


def tensor_hash(idx):
    t = READER.tensors[idx]
    data = t.data
    K = int(t.shape[0])
    if t.tensor_type.name == "F32":
        flat = np.asarray(data, dtype=np.float32).reshape(-1)
        rows_total = flat.size // K
        get = lambda a, b: flat[a * K:b * K]
    elif t.tensor_type.name == "F8_E4M3":
        d2 = np.asarray(data).reshape(-1, K)
        sc = np.asarray(BYNAME[t.name[:-len(".weight")] + ".weight_scale_blk"].data, np.float32).reshape(-1)
        rows_total = d2.shape[0]
        get = lambda a, b: (E4M3[d2[a:b]] * sc[a:b, None]).reshape(-1)
    else:
        d2 = data.reshape(-1, data.shape[-1]) if data.ndim > 2 else data
        rows_total = d2.shape[0]
        get = lambda a, b: dequantize(d2[a:b], t.tensor_type).astype(np.float32).reshape(-1)
    h = np.uint64(0)
    step = max(1, (1 << 22) // K)
    with np.errstate(over="ignore"):
        for a in range(0, rows_total, step):
            b = min(rows_total, a + step)
            v = np.ascontiguousarray(get(a, b)).view(np.uint32).astype(np.uint64)
            n = np.arange(a * K, b * K, dtype=np.uint64)
            h = h + np.sum((v ^ X) * ((n * M1 + M2) | np.uint64(1)), dtype=np.uint64)
    return t.name, int(h)


def main():
    global PATH
    PATH = sys.argv[1]
    out = sys.argv[2]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 4
    r = GGUFReader(PATH)
    done = set()
    if os.path.exists(out + ".part"):  # resume
        done = {ln.split()[0] for ln in open(out + ".part") if ln.strip()}
    idx = [i for i, t in enumerate(r.tensors) if t.name not in done and
           not ("--skip-mtp" in sys.argv and t.name.startswith("blk.40."))]
    # big tensors first for a balanced pool
    idx.sort(key=lambda i: -int(r.tensors[i].n_bytes))
    del r
    t0 = time.time()
    with Pool(procs, initializer=init, initargs=(PATH,)) as p, open(out + ".part", "a") as part:
        for k, (name, h) in enumerate(p.imap_unordered(tensor_hash, idx, chunksize=1)):
            part.write(f"{name} {h:016x}\n"); part.flush()
            if k % 50 == 0:
                print(f"{k}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    lines = sorted(ln for ln in open(out + ".part") if ln.strip())
    with open(out, "w") as f:
        f.writelines(lines)
    print("done", len(lines), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
