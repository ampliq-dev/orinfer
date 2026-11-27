#!/usr/bin/env python3
"""Per-class kernel budget of a g4pf nsys profile (sqlite export).
Each kernel is assigned to the innermost NVTX range (g4_prefill.cuh Rg) that encloses the CPU-side launch call of the
kernel (matched by correlation id). usage: pf_prof.py PROFILE.sqlite [--skip-first N_RANGES]
Prints ms per class summed over the whole profile, and per (class, kernel) with --kernels."""
import sqlite3, sys, bisect, collections
db = sqlite3.connect(sys.argv[1])
cur = db.cursor()
def strings():
    try:
        return dict(cur.execute("select id, value from StringIds"))
    except Exception:
        return {}
S = strings()
nv = cur.execute("select start, end, coalesce(text, '') , textId from NVTX_EVENTS where end is not null and eventType = 59").fetchall()
nv = [(a, b, t if t else S.get(tid, '?')) for a, b, t, tid in nv]
nv.sort()
rt = dict(cur.execute("select correlationId, start from CUPTI_ACTIVITY_KIND_RUNTIME"))
ks = cur.execute("select correlationId, start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
cls = collections.defaultdict(float); per = collections.defaultdict(float); cnt = collections.Counter()
timed = [(a, b) for a, b, t in nv if t == 'timed']
nv = [x for x in nv if x[2] != 'timed']
starts = [a for a, b, t in nv]
def in_timed(c):
    return not timed or any(a <= c <= b for a, b in timed)
tot = 0.0; t0 = None; t1 = None
for cid, a, b, nm in ks:
    c = rt.get(cid)
    if c is None or not in_timed(c): continue
    lab = 'other'
    if c is not None:
        i = bisect.bisect_right(starts, c) - 1
        best = None
        # innermost enclosing range: scan back a little
        j = i
        while j >= 0 and j > i - 64:
            sa, sb, st = nv[j]
            if sa <= c <= sb and (best is None or sa >= best[0]):
                best = (sa, st)
            j -= 1
        if best: lab = best[1]
    d = (b - a) / 1e6
    cls[lab] += d; tot += d
    per[(lab, S.get(nm, str(nm)))] += d; cnt[lab] += 1
    t0 = a if t0 is None else min(t0, a); t1 = b if t1 is None else max(t1, b)
print(f"kernel time {tot:.1f} ms, GPU span {(t1 - t0) / 1e6:.1f} ms")
for k, v in sorted(cls.items(), key=lambda x: -x[1]):
    print(f"  {k:16s} {v:9.2f} ms  {100 * v / tot:5.1f} %  ({cnt[k]} kernels)")
if '--kernels' in sys.argv:
    for (k, n), v in sorted(per.items(), key=lambda x: -x[1])[:40]:
        print(f"    {k:16s} {v:9.2f} ms  {n[:90]}")
