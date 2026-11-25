#!/usr/bin/env python3
"""Per-visit comparison of l_out (or another per-slot tensor) between two dumps.

usage: cmp_visits.py <A> <B> [--tensor l_out] [--call C] [--rows r0:r1]
A/B are directories holding either lldump files (<tensor>-<slot>.c<call>.f32, from llama.cpp) or
flat files (<tensor>-<slot>.f64 / .f32, from inkling2_ref.py or orinfer), each [T, 2304] row-major.
Prints per visit (in execution order) the relative RMS error of B against A and the worst-row cosine.
"""
import sys
from pathlib import Path

import numpy as np

E = 2304


def slot_order():
    order = list(range(6)) + list(range(6, 18)) + list(range(24, 36)) + list(range(36, 48)) + list(range(18, 24))
    return order


def load(d: Path, tensor, slot, call):
    for name, dt in ((f"{tensor}-{slot}.c{call}.f32", np.float32), (f"{tensor}-{slot}.f64", np.float64),
                     (f"{tensor}-{slot}.f32", np.float32)):
        p = d / name
        if p.exists():
            v = np.fromfile(p, dtype=dt).astype(np.float64)
            return v.reshape(-1, E) if v.size % E == 0 and tensor in ("l_out", "ffn_out", "ffn_inp", "attn_out") else v.reshape(1, -1)
    return None


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    tensor = sys.argv[sys.argv.index("--tensor") + 1] if "--tensor" in sys.argv else "l_out"
    call = int(sys.argv[sys.argv.index("--call") + 1]) if "--call" in sys.argv else 0
    rows = None
    if "--rows" in sys.argv:
        r = sys.argv[sys.argv.index("--rows") + 1].split(":"); rows = slice(int(r[0]), int(r[1]))
    worst = 0.0
    for v, s in enumerate(slot_order()):
        x, y = load(a, tensor, s, call), load(b, tensor, s, call)
        if x is None or y is None:
            continue
        n = min(len(x), len(y)); x, y = x[:n], y[:n]
        if rows is not None:
            x, y = x[rows], y[rows]
        rel = np.sqrt(((x - y) ** 2).sum() / (x ** 2).sum())
        cos = ((x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))).min()
        worst = max(worst, rel)
        print(f"visit {v:2d} slot {s:2d}  relRMS {rel:.3e}  min-cos {cos:.6f}  |x| {np.sqrt((x**2).mean()):.3f}")
    print(f"max relRMS {worst:.3e}")


if __name__ == "__main__":
    main()
