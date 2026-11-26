#!/usr/bin/env python3
"""Prefill kernel budget by class from an nsys sqlite of `orinfer bench --pp N --chunk N --reps 1`
(last prefill call = kernels after the last-but-one k_argmax up to the last one).
usage: pp_budget.py <sqlite> <T> [--kernels]"""
import re, sqlite3, sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1]); T = int(sys.argv[2])
names = dict(db.execute("select id, value from StringIds"))
rows = db.execute("select start, end, demangledName, gridX, gridY, gridZ from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
ends = [i for i, r in enumerate(rows) if "k_argmax" in names[r[2]]]
sel = rows[ends[-2] + 1:ends[-1] + 1]
wall = sel[-1][1] - sel[0][0]; busy = sum(r[1] - r[0] for r in sel)
ceil = lambda a, b: (a + b - 1) // b

def cls(n, gx, gy):
    m = re.search(r"k_gemm(?:_fd)?<(?:\(int\))?(\d+), (?:\(int\))?(\d+)", n) or re.search(r"k_gemm(?:_fd)?ILi(\d+)ELi(\d+)E", n)
    if m:
        K = int(m.group(2))
        if K == 2304:
            if gy == 18 and gx >= T * 8 // 128 + 128: return "gemm experts gate_up"
            if gy == 18 and gx > (T + 15) // 16: return "gemm experts gate_up"
            if gy > 1000: return "gemm head"
            return "gemm dense attn-in (concat)"
        if K == 1152: return "gemm experts down"
        if K == 3072: return "gemm dense o-proj"
        return "gemm ctrl"
    for k, c in (("k_pf_attn", "attention"), ("k_rows", "head (rows)"), ("k_q8rows", "head (rows)"), ("k_skinny", "head (rows)")):
        if k in n: return c
    return "glue " + re.sub(r"^(void )?(ink::)?(pf::)?", "", n.split("(")[0].split("<")[0])

agg = defaultdict(lambda: [0, 0]); kag = defaultdict(lambda: [0, 0])
for s, e, n, gx, gy, gz in sel:
    nm = names[n]; c = cls(nm, gx, gy)
    agg[c][0] += e - s; agg[c][1] += 1
    kag[(re.sub(r"^void ", "", nm.split("(")[0])[:50], f"{gx}x{gy}")][0] += e - s
    kag[(re.sub(r"^void ", "", nm.split("(")[0])[:50], f"{gx}x{gy}")][1] += 1
print(f"T={T}: wall {wall/1e6:.1f} ms ({T/(wall/1e9):.0f} tok/s), busy {busy/1e6:.1f} ms, {len(sel)} kernels")
glue = sum(v[0] for k, v in agg.items() if k.startswith("glue"))
for k, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0]):
    print(f"  {k:36s} {t/1e6:8.2f} ms {100*t/busy:5.1f}% {c:5d} x {t/c/1e3:8.1f} us")
print(f"  {'(all glue)':36s} {glue/1e6:8.2f} ms {100*glue/busy:5.1f}%")
if "--kernels" in sys.argv:
    for k, (t, c) in sorted(kag.items(), key=lambda x: -x[1][0])[:40]:
        print(f"    {k[0]:50s} {k[1]:>10s} {t/1e6:8.2f} ms {c:5d} x {t/c/1e3:8.1f} us")
