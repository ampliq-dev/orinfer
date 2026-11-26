#!/usr/bin/env python3
"""Engine vs llama.cpp (vref) on one mixed prompt: greedy agreement and logits along the reference's tokens.
usage: cmp_gen.py REFDIR ENG_TXT ENG_LOGITS
  REFDIR      vref output (seq.i32, gen.i32, logits_gen.f32)
  ENG_TXT     stdout of `orinfer run --tokens REFDIR/seq.i32 --emb REFDIR/emb.f32 --prefill C --gen G --logits L`
  ENG_LOGITS  L: prompt rows, then one row per decode step
The engine decodes its own greedy tokens, so logits rows are comparable up to the first divergence."""
import sys
import numpy as np

V = 200058
ref_dir, eng_txt, eng_lg = sys.argv[1:4]
seq = np.fromfile(ref_dir + "/seq.i32", dtype=np.int32)
ref = np.fromfile(ref_dir + "/gen.i32", dtype=np.int32)
rl = np.fromfile(ref_dir + "/logits_gen.f32", dtype=np.float32).reshape(-1, V)
eng = [int(l.split(":")[1]) for l in open(eng_txt) if l.startswith("gen ")]
el = np.fromfile(eng_lg, dtype=np.float32).reshape(-1, V)[len(seq) - 1:]
n = min(len(ref), len(eng))
div = next((i for i in range(n) if ref[i] != eng[i]), n)
m = min(div + 1, len(rl), len(el))  # rows up to and including the first divergent step share a history
a, b = rl[:m].astype(np.float64), el[:m].astype(np.float64)
lsm = lambda x: x - x.max(1, keepdims=True) - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True))
la, lb = lsm(a), lsm(b)
kld = (np.exp(la) * (la - lb)).sum(1)
rel = np.sqrt(((a - b) ** 2).sum(1) / (a ** 2).sum(1))
out = f"prompt {len(seq)} pos ({(seq < 0).sum()} image) | greedy identical {div}/{n}"
if div < n:
    i = div
    top2 = np.argsort(-la[i])[:2]
    out += f" | first divergence at {i}: ref {ref[i]} (lp {la[i][ref[i]]:.3f}) vs eng {eng[i]} (ref lp {la[i][eng[i]]:.3f}; eng lps {lb[i][ref[i]]:.3f} / {lb[i][eng[i]]:.3f})"
out += f" | logits over {m} rows: KLD mean {kld.mean():.2e} max {kld.max():.2e}, relRMS mean {rel.mean():.2e}, top1 {(a.argmax(1) == b.argmax(1)).mean() * 100:.1f}%"
print(out)
