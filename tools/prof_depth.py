#!/usr/bin/env python3
"""Per-phase kernel budget of an `orinfer M dprof` nsys capture (sqlite export).
usage: prof_depth.py X.sqlite CALLS DEPTH1,DEPTH2,... [TOP]
Phases are delimited by pairs of k_mark kernels (gridX = code: 1 plain, 10+R verify R, 20 draft). Prints, per depth and
phase, the GPU time per call (kernel time summed, ms) and the top kernels by time per call."""
import sqlite3, sys
from collections import defaultdict
db = sqlite3.connect(sys.argv[1]); calls = float(sys.argv[2]); depths = sys.argv[3].split(","); top = int(sys.argv[4]) if len(sys.argv) > 4 else 12
names = dict(db.execute("select id, value from StringIds"))
ks = []
for s, e, n, gx, gy, gz, bx in db.execute("select start, end, demangledName, gridX, gridY, gridZ, blockX from CUPTI_ACTIVITY_KIND_KERNEL order by start"):
    nm = names[n].split("(")[0].replace("void ", "")
    for pre in ("ink::", "mv::", "(anonymous namespace)::"): nm = nm.replace(pre, "")
    ks.append((s, e, nm, f"{gx}x{gy}x{gz}/{bx}", gx))
marks = [i for i, k in enumerate(ks) if k[2].endswith("k_mark")]
phases = []
for a, b in zip(marks[0::2], marks[1::2]):
    assert ks[a][4] == ks[b][4], "unpaired marks"
    phases.append((ks[a][4], ks[a + 1:b]))
label = {1: "plain"}; label.update({10 + r: f"verify {r}" for r in range(1, 9)}); label[20] = "draft+inject"
di = -1; seen = set()
for code, kk in phases:
    if code == 1: di += 1; seen = set()
    agg = defaultdict(lambda: [0, 0])
    for s, e, nm, g, _ in kk:
        agg[(nm[:90], g)][0] += e - s; agg[(nm[:90], g)][1] += 1
    tot = sum(v[0] for v in agg.values()) / calls / 1e6
    span = (kk[-1][1] - kk[0][0]) / calls / 1e6 if kk else 0
    print(f"== depth {depths[di] if di < len(depths) else di}  {label.get(code, code)}: kernel time {tot:.3f} ms/call (first..last span {span:.3f} ms/call)")
    for (nm, g), (t, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:top]:
        print(f"   {nm:90s} {g:>16s} {t / calls / 1e6:8.3f} ms {c / calls:6.1f} n {t / c / 1e3:8.2f} us")
