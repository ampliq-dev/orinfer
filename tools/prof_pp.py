#!/usr/bin/env python3
"""Prefill budget by kernel from an nsys sqlite of `orinfer bench --pp`: the last prefill call is the
kernels after the last-but-one k_argmax up to the last one. usage: prof_pp.py <sqlite> [n_tokens]"""
import re
import sqlite3
import sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1])
ntok = int(sys.argv[2]) if len(sys.argv) > 2 else 0
names = dict(db.execute("select id, value from StringIds"))
rows = db.execute("select start, end, demangledName, gridX, gridY from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
ends = [i for i, r in enumerate(rows) if "k_argmax" in names[r[2]]]
sel = rows[ends[-2] + 1:ends[-1] + 1]
wall = sel[-1][1] - sel[0][0]
busy = sum(r[1] - r[0] for r in sel)
agg = defaultdict(lambda: [0, 0])
for r in sel:
    n = names[r[2]].split("(")[0].replace("void ", "").replace("ink::", "").replace("pf::", "")
    n = re.sub(r"\(int\)", "", n)
    if "k_gemm" in n:  # split GEMMs by grid (which weights)
        n += f" grid {r[3]}x{r[4]}"
    agg[n][0] += r[1] - r[0]
    agg[n][1] += 1
print(f"wall {wall / 1e6:.1f} ms, busy {busy / 1e6:.1f} ms, {len(sel)} kernels" + (f", {ntok / (wall / 1e9):.0f} tok/s" if ntok else ""))
for k, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:28]:
    print(f"{k[:72]:72s} {t / 1e6:9.2f} ms {100 * t / busy:5.1f}% {c:6d} x {t / c / 1e3:9.1f} us")
