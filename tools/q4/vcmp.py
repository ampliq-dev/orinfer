#!/usr/bin/env python3
"""Compare image-embedding dumps [rows][2048] (engine `q4 vision --out` vs llama.cpp `vref --encode-only`, f32; or
tools/q4/vision_ref.py, f64 with --f64-b), per image: relative RMS error, per-row cosine (min / median) and per-row
relative error (max / median).  usage: vcmp.py A B [ROWS1,ROWS2,...] [--f64-b]   (B is the reference)"""
import sys
import numpy as np

args = [x for x in sys.argv[1:] if not x.startswith("--")]
a = np.fromfile(args[0], dtype=np.float32).astype(np.float64).reshape(-1, 2048)
b = np.fromfile(args[1], dtype=np.float64 if "--f64-b" in sys.argv else np.float32).astype(np.float64).reshape(-1, 2048)
rows = [int(x) for x in args[2].split(",")] if len(args) > 2 else [len(b)]
if a.shape != b.shape or sum(rows) != len(b):
    sys.exit(f"shape {a.shape} vs {b.shape}, rows {sum(rows)}")
r0 = 0
for i, n in enumerate(rows):
    x, y = a[r0:r0 + n], b[r0:r0 + n]
    rel = np.sqrt(((x - y) ** 2).sum() / (y ** 2).sum())
    cos = (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))
    rr = np.sqrt(((x - y) ** 2).sum(1) / (y ** 2).sum(1))
    print(f"image {i}: rows {n:5d} | rel RMS {rel * 100:.3f}% | row cos min {cos.min():.6f} median {np.median(cos):.6f}"
          f" | row rel err max {rr.max() * 100:.2f}% median {np.median(rr) * 100:.2f}% (worst rows {np.argsort(rr)[-3:][::-1].tolist()})")
    r0 += n
