#!/usr/bin/env python3
"""Timeline of the kernels (and memcpys) from the N-th occurrence of a start kernel to the next end kernel."""
import sqlite3, sys
db = sqlite3.connect(sys.argv[1]); start_k, end_k, nth = sys.argv[2], sys.argv[3], int(sys.argv[4])
names = dict(db.execute("select id, value from StringIds"))
ev = [(s, e, names[n].split("(")[0].replace("void ", "")[:70], f"{gx}x{gy}") for s, e, n, gx, gy in db.execute("select start, end, demangledName, gridX, gridY from CUPTI_ACTIVITY_KIND_KERNEL")]
try:
    ev += [(s, e, f"memcpy kind {k} {b} B", "") for s, e, k, b in db.execute("select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY")]
except Exception: pass
ev.sort()
idx = [i for i, x in enumerate(ev) if start_k in x[2]]
i0 = idx[nth]; i1 = next(i for i in range(i0 + 1, len(ev)) if end_k in ev[i][2])
t0 = ev[i0][0]; prev = t0; busy = 0
for s, e, n, g in ev[i0:i1 + 1]:
    print(f"{(s - t0)/1e3:9.1f} +gap {(s - prev)/1e3:7.1f}  {(e - s)/1e3:8.1f} us  {n} {g}"); prev = e; busy += e - s
print(f"span {(ev[i1][1] - t0)/1e3:.1f} us, busy {busy/1e3:.1f} us")
