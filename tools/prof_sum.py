#!/usr/bin/env python3
"""Kernel totals of an nsys sqlite (whole capture), grouped by (name, grid); divide by --div."""
import sqlite3, sys
from collections import defaultdict
db = sqlite3.connect(sys.argv[1]); div = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
names = dict(db.execute("select id, value from StringIds"))
agg = defaultdict(lambda: [0, 0])
for s, e, n, gx, gy, gz, bx in db.execute("select start, end, demangledName, gridX, gridY, gridZ, blockX from CUPTI_ACTIVITY_KIND_KERNEL"):
    nm = names[n].split("(")[0].replace("void ", "")
    for pre in ("ink::", "mv::"): nm = nm.replace(pre, "")
    if nm.startswith("pf::"): continue
    agg[(nm[:110], f"{gx}x{gy}x{gz}/{bx}")][0] += e - s; agg[(nm[:58], f"{gx}x{gy}x{gz}/{bx}")][1] += 1
tot = sum(v[0] for v in agg.values())
print(f"total (non-prefill) {tot/div/1e6:.3f} ms per unit")
for k, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:45]:
    print(f"{k[0]:110s} {k[1]:>16s} {t/div/1e6:8.3f} ms {c/div:6.1f} n {t/c/1e3:8.2f} us")
