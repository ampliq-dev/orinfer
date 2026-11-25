#!/usr/bin/env python3
"""Compare two image-embedding files [rows][2304] (f32, or f64 with --f64-b): relative RMS error, worst row
cosine, max abs. usage: cmp_emb.py A B [--f64-b]"""
import sys
import numpy as np

a = np.fromfile(sys.argv[1], dtype=np.float32).astype(np.float64).reshape(-1, 2304)
b = np.fromfile(sys.argv[2], dtype=np.float64 if "--f64-b" in sys.argv else np.float32).astype(np.float64).reshape(-1, 2304)
if a.shape != b.shape:
    sys.exit(f"shape {a.shape} vs {b.shape}")
rel = np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum())
cos = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
print(f"rows {len(a)} | rel RMS {rel * 100:.2f}% | worst row cos {cos.min():.6f} | max|diff| {np.abs(a - b).max():.3g}")
