#!/usr/bin/env python3
"""Compare two `orn score` outputs on the same token lists (weight-quality measurement).
usage: score_cmp.py DIR_A DIR_B [--names A B] [--block 256]
Per category and overall, for each file: tokens, mean NLL (nats), perplexity, top-1 hit rate; then the paired
per-token difference d = NLL_A - NLL_B (positive: B predicts the actual text better) with two standard errors:
naive (tokens independent) and batch means over consecutive blocks of --block tokens (tokens of a document are
correlated; the block SE is the one to quote). Also the paired top-1 table (both / only A / only B / neither)."""
import argparse, math, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--names", nargs=2, default=["A", "B"])
ap.add_argument("--block", type=int, default=256)
o = ap.parse_args()
cats = sorted(f[:-3] for f in os.listdir(o.a) if f.endswith(".lp"))

def load(d, c):
    return np.fromfile(f"{d}/{c}.lp", np.float32).astype(np.float64), np.fromfile(f"{d}/{c}.hit", np.uint8).astype(bool)

def se_blocks(x, b):
    n = len(x) // b
    if n < 2: return float("nan")
    m = x[: n * b].reshape(n, b).mean(1)
    return m.std(ddof=1) / math.sqrt(n)

rows = []
allA, allB = [], []
for c in cats + ["all"]:
    if c == "all":
        la, ha = np.concatenate([x[0] for x in allA]), np.concatenate([x[1] for x in allA])
        lb, hb = np.concatenate([x[0] for x in allB]), np.concatenate([x[1] for x in allB])
    else:
        la, ha = load(o.a, c); lb, hb = load(o.b, c)
        if len(la) != len(lb): raise SystemExit(f"{c}: {len(la)} vs {len(lb)} tokens: not the same lists")
        allA.append((la, ha)); allB.append((lb, hb))
    d = (-la) - (-lb)
    n = len(d)
    print(f"{c:10s} n={n:7d} | {o.names[0]}: NLL {-la.mean():.5f} PPL {math.exp(-la.mean()):8.4f} top-1 {ha.mean():.4f} | "
          f"{o.names[1]}: NLL {-lb.mean():.5f} PPL {math.exp(-lb.mean()):8.4f} top-1 {hb.mean():.4f}")
    print(f"{'':10s} NLL {o.names[0]} - {o.names[1]} = {d.mean():+.5f}  SE naive {d.std(ddof=1)/math.sqrt(n):.5f}  "
          f"SE blocks of {o.block} {se_blocks(d, o.block):.5f}  | top-1 both {np.mean(ha & hb):.4f} only {o.names[0]} "
          f"{np.mean(ha & ~hb):.4f} only {o.names[1]} {np.mean(~ha & hb):.4f} neither {np.mean(~ha & ~hb):.4f}")
