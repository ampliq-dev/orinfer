#!/usr/bin/env python3
"""Paired KLD gate: per-row KL(ref || file) on three documents, base file vs a re-encoded variant.

usage: kldgate.py <kld-dir>   (expects ref_<DOC>/logits.npy, base_<DOC>.f32, <TAG>_<DOC>.f32, ...)
Documents: README DESIGN CODE. The KL is over the top-64 logits of the file being scored (klcmp truncation); the
paired difference per row removes the engine's activation error from the weight-change error. Prints per-document
and pooled mean / median / max of the difference, and top-1 agreement with the reference.
"""
import glob
import os
import sys

import numpy as np

D = sys.argv[1]
docs = [d for d in ("README", "DESIGN", "CODE") if os.path.exists(f"{D}/ref_{d}/logits.npy")]
tags = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(f"{D}/*_*.f32")})
print("docs", docs, "tags", tags)


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


scores = {}
tops = {}
for doc in docs:
    R = np.load(f"{D}/ref_{doc}/logits.npy").astype(np.float64)
    lr = lsm(R)
    ref_top = R.argmax(1)
    for tg in tags:
        p = f"{D}/{tg}_{doc}.f32"
        if not os.path.exists(p):
            continue
        x = np.fromfile(p, np.float32).reshape(-1, R.shape[1]).astype(np.float64)[: R.shape[0]]
        lx = lsm(x)
        kl = []
        for t in range(R.shape[0]):
            idx = np.argsort(-lx[t])[:64]
            kl.append(float(sum(np.exp(lr[t, i]) * (lr[t, i] - lx[t, i]) for i in idx)))
        scores[(tg, doc)] = np.array(kl)
        tops[(tg, doc)] = int((x.argmax(1) == ref_top).sum())
for tg in tags:
    tot = np.concatenate([scores[(tg, d)] for d in docs]) if all((tg, d) in scores for d in docs) else None
    per = " ".join(f"{d} {scores[(tg, d)].mean():.5f}" for d in docs if (tg, d) in scores)
    top = sum(tops[(tg, d)] for d in docs if (tg, d) in scores)
    n = sum(scores[(tg, d)].size for d in docs if (tg, d) in scores)
    if tot is not None:
        print(f"{tg:5s} KL mean {tot.mean():.5f} med {np.median(tot):.5f} max {tot.max():.5f} | per-doc {per} | top1 {top}/{n}")
base = "base" if "base" in tags else (tags[0] if tags else None)
if base and all((base, d) in scores for d in docs):
    b = np.concatenate([scores[(base, d)] for d in docs])
    for tg in tags[1:]:
        if not all((tg, d) in scores for d in docs):
            continue
        o = np.concatenate([scores[(tg, d)] for d in docs])
        dlt = o - b
        print(f"added {tg}-{base}: mean {dlt.mean():+.5f} med {np.median(dlt):+.5f} max {dlt.max():+.5f} "
              f"(rows {len(dlt)}, worst at doc {docs[int(np.argmax(dlt)) // (len(dlt) // len(docs))]})")
