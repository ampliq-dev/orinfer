#!/usr/bin/env python3
"""Compare two logits matrices [n, V] (f32 files or dump dirs): rel RMS, max abs, KLD(a||b), top-1 agreement.
usage: cmp_logits.py A B [--rows a0:a1 b0:b1]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from ref_nll import load_logits, V

def get(p):
    p = Path(p)
    return load_logits(p) if p.is_dir() else np.fromfile(p, dtype=np.float32).reshape(-1, V)

def stats(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    rel = np.sqrt(((a - b) ** 2).sum(1) / (a ** 2).sum(1))
    def lsm(x):
        m = x.max(1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
    la, lb = lsm(a), lsm(b)
    kld = (np.exp(la) * (la - lb)).sum(1)
    top = (a.argmax(1) == b.argmax(1)).mean()
    return f"rows={len(a)} relRMS mean={rel.mean():.3e} max={rel.max():.3e} maxabs={np.abs(a-b).max():.3e} KLD mean={kld.mean():.3e} max={kld.max():.3e} top1={top*100:.2f}%"

if __name__ == "__main__":
    a, b = get(sys.argv[1]), get(sys.argv[2])
    if "--rows" in sys.argv:
        i = sys.argv.index("--rows"); ra = [int(x) for x in sys.argv[i+1].split(":")]; rb = [int(x) for x in sys.argv[i+2].split(":")]
        a, b = a[ra[0]:ra[1]], b[rb[0]:rb[1]]
    n = min(len(a), len(b)); print(stats(a[:n], b[:n]))
