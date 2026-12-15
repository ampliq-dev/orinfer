#!/usr/bin/env python3
"""KLD of compressed-KV logits against the F16-KV logits (same docs/ref as the B1 gate)."""
import sys, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "/mnt/ssd/models/qwen4-swift-b1/kld"
tmp = sys.argv[2] if len(sys.argv) > 2 else "/tmp"
docs = ["README", "DESIGN", "CODE"]
def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))
refs, base, tops = {}, {}, {}
kinds = ["f16", "fp8", "i8", "q4", "q3", "q2"]
for doc in docs:
    R = np.load(f"{D}/ref_{doc}/logits.npy").astype(np.float64)
    lr = lsm(R)
    refs[doc] = (R, lr)
    for k in kinds:
        p = f"{tmp}/kvq_{k}_{doc}.f32"
        x = np.fromfile(p, np.float32).reshape(-1, R.shape[1]).astype(np.float64)[: R.shape[0]]
        lx = lsm(x)
        kl = np.zeros(x.shape[0])
        for t in range(x.shape[0]):
            idx = np.argsort(-lx[t])[:64]
            kl[t] = float(sum(np.exp(lr[t, i]) * (lr[t, i] - lx[t, i]) for i in idx))
        if k == "f16":
            # paired against itself: use reference KL; compressed added KL is (KL(comp) - KL(f16))
            base[doc] = kl
        tops[(k, doc)] = (int((x.argmax(1) == R.argmax(1)).sum()), x.shape[0], kl)
    # top1 agreement vs f16
for k in kinds:
    allkl = np.concatenate([tops[(k, d)][2] for d in docs])
    top = sum(tops[(k, d)][0] for d in docs); n = sum(tops[(k, d)][1] for d in docs)
    per = " ".join(f"{d} {tops[(k,d)][2].mean():.5f}" for d in docs)
    line = f"{k:4s} KL(ref||kv) mean {allkl.mean():.5f} med {np.median(allkl):.5f} max {allkl.max():.5f} | per-doc {per} | top1-vs-ref {top}/{n}"
    if k != "f16":
        dlt = np.concatenate([tops[(k, d)][2] - base[d] for d in docs])
        line += f" | added vs f16 mean {dlt.mean():+.5f} med {np.median(dlt):+.5f} max {dlt.max():+.5f}"
    print(line)
# top1 agreement compressed vs f16
for k in kinds[1:]:
    agree = 0; n = 0; maxd = 0.0
    for d in docs:
        a = np.fromfile(f"{D}/base_{d}.f32", np.float32).reshape(-1, 248320)[:32]
        b = np.fromfile(f"{tmp}/kvq_{k}_{d}.f32", np.float32).reshape(-1, 248320)[:32]
        agree += int((a.argmax(1) == b.argmax(1)).sum()); n += a.shape[0]
        maxd = max(maxd, float(np.abs(a - b).max()))
    print(f"{k:4s} top1-vs-f16 {agree}/{n} max|dlogit| {maxd:.3f}")
