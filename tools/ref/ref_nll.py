#!/usr/bin/env python3
"""Teacher-forced NLL of a reference dump (lldump) or of a candidate logits file.

usage: ref_nll.py <dumpdir> [--logits FILE] [--start K]

Reads <dumpdir>/tokens.i32 and the logits (default: the dump's result_output.c*.f32, concatenated
over calls), and prints the mean NLL of tokens[i+1] given logits row i for i >= start, plus the
argmax per row as <dumpdir>/argmax.i32 (or next to --logits).
"""
import json
import sys
from pathlib import Path

import numpy as np

V = 200058


def load_logits(d: Path):
    rows = []
    for line in open(d / "index.jsonl"):
        e = json.loads(line)
        if e["name"] == "result_output":
            rows.append((e["call"], e["ne"][1]))
    rows.sort()
    parts = [np.fromfile(d / f"result_output.c{c}.f32", dtype=np.float32).reshape(n, V) for c, n in rows]
    return np.concatenate(parts, axis=0)


def nll(logits, toks, start=0):
    out = []
    for i in range(start, min(len(logits), len(toks) - 1)):
        row = logits[i].astype(np.float64)
        m = row.max()
        lse = m + np.log(np.exp(row - m).sum())
        out.append(lse - row[toks[i + 1]])
    return np.array(out)


def main():
    d = Path(sys.argv[1])
    toks = np.fromfile(d / "tokens.i32", dtype=np.int32)
    start = int(sys.argv[sys.argv.index("--start") + 1]) if "--start" in sys.argv else 0
    if "--logits" in sys.argv:
        f = Path(sys.argv[sys.argv.index("--logits") + 1])
        lg = np.fromfile(f, dtype=np.float32).reshape(-1, V)
        am_path = f.with_suffix(".argmax.i32")
    else:
        lg = load_logits(d)
        am_path = d / "argmax.i32"
    n = nll(lg, toks, start)
    lg.argmax(axis=1).astype(np.int32).tofile(am_path)
    print(f"rows={len(lg)} scored={len(n)} mean_nll={n.mean():.6f} ppl={np.exp(n.mean()):.4f}")


if __name__ == "__main__":
    main()
