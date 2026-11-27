#!/usr/bin/env python3
"""Per-layer rel. RMS between dump directories over row ranges (g4pf study dumps, FP64 reference dumps).

usage: study_cmp.py --pair NAME=A:B [--pair ...] --rows a:b[,c:d...] [--names l_out,attn_out,ffn_out] [--dim 2560]
Each pair compares directory A against directory B (B is the denominator), per layer and per row range.
Prints one table per name: rows = layers, columns = pair x row range; then the per-row profile of l_out rel error
of the last layer (blocks of 100 rows) for each pair.
"""
import os
import sys

import numpy as np

NL = 32


def load(d, name, dim):
    for ext, dt in ((".f64", np.float64), (".f32", np.float32)):
        p = os.path.join(d, name + ext)
        if os.path.exists(p):
            return np.fromfile(p, dtype=dt).reshape(-1, dim)
    return None


def rel(a, r):
    a = a.astype(np.float64); r = r.astype(np.float64)
    return float(np.sqrt(((a - r) ** 2).sum() / max((r * r).sum(), 1e-300)))


def main():
    av = sys.argv
    pairs = [x.split("=", 1) for i, x in enumerate(av) if i > 0 and av[i - 1] == "--pair"]
    pairs = [(n, ab.split(":")[0], ab.split(":")[1]) for n, ab in pairs]
    rows = [tuple(int(v) for v in x.split(":")) for x in av[av.index("--rows") + 1].split(",")]
    names = av[av.index("--names") + 1].split(",") if "--names" in av else ["l_out", "attn_out", "ffn_out"]
    dim = int(av[av.index("--dim") + 1]) if "--dim" in av else 2560
    cols = [(pn, a, b, r) for pn, a, b in pairs for r in rows]
    for nm in names:
        print(f"== {nm}: rel RMS per layer")
        print("layer " + " ".join(f"{pn + ' ' + str(r[0]) + ':' + str(r[1]):>22}" for pn, a, b, r in cols))
        worst = [0.0] * len(cols)
        for il in range(NL):
            out = []
            cache = {}
            for k, (pn, a, b, r) in enumerate(cols):
                key = (a, b)
                if key not in cache:
                    cache[key] = (load(a, f"{nm}-{il}", dim), load(b, f"{nm}-{il}", dim))
                x, y = cache[key]
                if x is None or y is None or len(x) < r[1] or len(y) < r[1]:
                    out.append(f"{'-':>22}")
                    continue
                e = rel(x[r[0]:r[1]], y[r[0]:r[1]])
                worst[k] = max(worst[k], e)
                out.append(f"{e:22.3e}")
            print(f"{il:5d} " + " ".join(out))
        print("worst " + " ".join(f"{w:22.3e}" for w in worst))
    il = NL - 1
    for pn, a, b in pairs:
        x, y = load(a, f"l_out-{il}", dim), load(b, f"l_out-{il}", dim)
        if x is None or y is None:
            continue
        t = min(len(x), len(y))
        blk = [rel(x[i:min(t, i + 100)], y[i:min(t, i + 100)]) for i in range(0, t, 100)]
        print(f"{pn}: l_out-{il} rel RMS by blocks of 100 rows: " + " ".join(f"{v:.2e}" for v in blk))


if __name__ == "__main__":
    main()
