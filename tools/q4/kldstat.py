#!/usr/bin/env python3
"""KLD statistics of engine logits against the FP64 reference, and of one engine file against another.

usage: kldstat.py REF.npy ENGINE.f32 [OTHER.f32]
REF.npy: qwen4_ref.py logits ([T][VOCAB] f32/f64); ENGINE f32 rows.
KL(ref || x) is summed over the top-64 of x with the reference distribution (the same truncation as klcmp.py),
so the numbers are directly comparable with klcmp. OTHER adds KL(x_other || x_engine) and the top-1 agreement.
"""
import sys
import numpy as np

R = np.load(sys.argv[1]).astype(np.float64)


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def rows(p):
    return np.fromfile(p, np.float32).reshape(-1, R.shape[1]).astype(np.float64)[: R.shape[0]]


lr = lsm(R)
top = R.argmax(1)
E = rows(sys.argv[2])


def stats(x, name):
    lx = lsm(x)
    agree, kl = 0, []
    for t in range(R.shape[0]):
        idx = np.argsort(-lx[t])[:64]
        agree += int(idx[0]) == int(top[t])
        kl.append(float(sum(np.exp(lr[t, i]) * (lr[t, i] - lx[t, i]) for i in idx)))
    kl = np.array(kl)
    print("%-6s top1 %2d/%2d  KL(top64) mean %.5f med %.5f max %.5f" % (name, agree, R.shape[0], kl.mean(), np.median(kl), kl.max()))
    return kl


stats(E, "engine")
if len(sys.argv) > 3:
    O = rows(sys.argv[3])
    lo = lsm(O)
    agree, kl = 0, []
    for t in range(R.shape[0]):
        idx = np.argsort(-lo[t])[:64]
        agree += int(np.argmax(O[t])) == int(np.argmax(E[t]))
        kl.append(float(sum(np.exp(lo[t, i]) * (lo[t, i] - lsm(E)[t, i]) for i in idx)))
    print("%-6s top1 %2d/%2d  KL(other||engine) mean %.5f med %.5f max %.5f" % ("vs-oth", agree, R.shape[0], np.mean(kl), np.median(kl), np.max(kl)))
