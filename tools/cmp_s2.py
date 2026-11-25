#!/usr/bin/env python3
"""Free-running logits check against a llama.cpp dump: KLD(llama||engine), top-1, mean NLL.
usage: cmp_s2.py <dumpdir> <engine_logits.f32> [n_rows]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent / "ref"))
from ref_nll import load_logits, nll, V  # noqa: E402

d = Path(sys.argv[1])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1100
toks = np.fromfile(d / "tokens.i32", dtype=np.int32)
ref = load_logits(d)[:n]
eng = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, V)[:n]
n = min(len(ref), len(eng))
kl, top = [], 0
for i in range(0, n, 100):
    a = ref[i:i + 100].astype(np.float64); b = eng[i:i + 100].astype(np.float64)
    la = a - a.max(1, keepdims=True); la -= np.log(np.exp(la).sum(1, keepdims=True))
    lb = b - b.max(1, keepdims=True); lb -= np.log(np.exp(lb).sum(1, keepdims=True))
    kl += list((np.exp(la) * (la - lb)).sum(1)); top += (a.argmax(1) == b.argmax(1)).sum()
kl = np.array(kl)
nr, ne = nll(ref[:n], toks), nll(eng[:n], toks)
print(f"rows {n}: KLD mean {kl.mean():.3e} p99 {np.quantile(kl, 0.99):.3e} max {kl.max():.3e} top1 {top / n * 100:.2f}%  "
      f"NLL llama {nr.mean():.6f} engine {ne.mean():.6f} rel {(ne.mean() - nr.mean()) / nr.mean() * 100:+.3f}%")
