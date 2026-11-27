#!/usr/bin/env python3
"""Per-token kernel budget of an orinfer nsys capture (run with --cuda-graph-trace=node).

usage: prof_budget.py <report.sqlite> <n_tokens_to_use> [--bytes]
Takes the last N tokens (a token ends at a k_argmax kernel), groups kernels by (name, grid) and prints
per-token time, count and mean duration, plus the GPU-busy vs wall split.
"""
import sqlite3
import sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1])
N = int(sys.argv[2])
names = dict(db.execute("select id, value from StringIds"))
rows = db.execute("select start, end, demangledName, gridX, gridY, gridZ, blockX from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
marker = sys.argv[sys.argv.index("--marker") + 1] if "--marker" in sys.argv else "k_argmax"
ends = [i for i, r in enumerate(rows) if marker in names[r[2]]]
if len(ends) < N + 1:
    sys.exit(f"only {len(ends)} tokens in capture")
lo, hi = ends[-N - 1] + 1, ends[-1] + 1
sel = rows[lo:hi]
wall = sel[-1][1] - sel[0][0]
busy = sum(r[1] - r[0] for r in sel)


def short(n):
    n = n.split("(")[0]
    for pre in ("void ", "ink::", "mv::", "orn::dec::", "orn::gdn::", "orn::att::", "orn::"):
        n = n.replace(pre, "")
    return n[:60]


agg = defaultdict(lambda: [0, 0])
for r in sel:
    k = (short(names[r[2]]), f"{r[3]}x{r[4]}x{r[5]}/{r[6]}")
    agg[k][0] += r[1] - r[0]
    agg[k][1] += 1
print(f"tokens {N}: wall {wall / N / 1e6:.3f} ms/token, GPU busy {busy / N / 1e6:.3f} ms, gaps {(wall - busy) / N / 1e6:.3f} ms, "
      f"{len(sel) / N:.0f} kernels/token")
print(f"{'kernel':60s} {'grid/block':>18s} {'ms/tok':>8s} {'n/tok':>6s} {'us each':>8s}")
for k, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0]):
    print(f"{k[0]:60s} {k[1]:>18s} {t / N / 1e6:8.3f} {c / N:6.1f} {t / c / 1e3:8.2f}")
