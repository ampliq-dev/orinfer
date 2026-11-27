# KLD(ref || engine), top-1, NLL of the next token by row range, memory-mapped in blocks.
# usage: logits_rows.py ENGINE_LOGITS TOKENS REF_LOGITS [REF_LOGITS2 ...] -- split at 2048
import sys
import numpy as np
V = 128256
eng, tok, refs = sys.argv[1], sys.argv[2], sys.argv[3:]
e = np.memmap(eng, dtype=np.float32, mode="r").reshape(-1, V)
rs = [np.memmap(r, dtype=np.float32, mode="r").reshape(-1, V) for r in refs]
tk = np.fromfile(tok, dtype=np.int32)
T = min(len(e), sum(len(r) for r in rs))
def lsm(x):
    m = x.max(-1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))
kl = np.zeros(T); t1 = np.zeros(T, bool); nr = np.zeros(T); ne = np.zeros(T)
off = 0
for r in rs:
    for b in range(0, len(r), 128):
        n = min(128, len(r) - b, T - off - b)
        if n <= 0: break
        pr = lsm(r[b:b + n].astype(np.float64)); pe = lsm(e[off + b:off + b + n].astype(np.float64))
        kl[off + b:off + b + n] = (np.exp(pr) * (pr - pe)).sum(-1)
        t1[off + b:off + b + n] = pr.argmax(-1) == pe.argmax(-1)
        idx = np.arange(off + b, off + b + n)
        ok = idx + 1 < len(tk)
        nr[idx[ok]] = -pr[ok.nonzero()[0], tk[idx[ok] + 1]]; ne[idx[ok]] = -pe[ok.nonzero()[0], tk[idx[ok] + 1]]
    off += len(r)
for name, sl in (("all", slice(0, T - 1)), ("rows < 2048", slice(0, min(2048, T - 1))), ("rows >= 2048", slice(2048, T - 1))):
    if sl.stop <= sl.start: continue
    print(f"{name:13s}: n {sl.stop - sl.start}, KLD mean {kl[sl].mean():.3e} (max {kl[sl].max():.2e}), top-1 {100 * t1[sl].mean():.2f} %, "
          f"NLL ref {nr[sl].mean():.4f} engine {ne[sl].mean():.4f} ({100 * (ne[sl].mean() - nr[sl].mean()) / nr[sl].mean():+.2f} %)")
