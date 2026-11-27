#!/usr/bin/env python3
"""Compare logits files row by row ([rows][248320] f32): byte identity, KLD(a || b), top-1 agreement, and the first
row where the argmax differs (with a's top-2 gap there).

usage: cmp_tail.py A B [label]
"""
import sys

import numpy as np

V = 248320
a = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, V)
b = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, V)
lab = sys.argv[3] if len(sys.argv) > 3 else f"{sys.argv[1]} vs {sys.argv[2]}"
n = min(len(a), len(b))
same = a[:n].tobytes() == b[:n].tobytes()
kl = np.zeros(n); top = np.zeros(n, bool); first = None
for i in range(n):
    x = a[i].astype(np.float64); y = b[i].astype(np.float64)
    px = x - x.max(); px -= np.log(np.exp(px).sum())
    py = y - y.max(); py -= np.log(np.exp(py).sum())
    kl[i] = (np.exp(px) * (px - py)).sum()
    top[i] = x.argmax() == y.argmax()
    if not top[i] and first is None:
        s = np.sort(np.exp(px))[::-1]
        first = (i, s[0] - s[1])
msg = f"{lab}: rows {n}, bytes {'IDENTICAL' if same else 'differ'}, KLD mean {kl.mean():.3e} max {kl.max():.3e}, top-1 {int(top.sum())}/{n}"
if first:
    msg += f", first argmax difference at row {first[0]} (top-2 prob gap of A {first[1]:.4f})"
print(msg)
