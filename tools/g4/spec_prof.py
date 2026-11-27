#!/usr/bin/env python3
"""per-kernel time of an nsys sqlite export: name, count, total ms, mean us; plus span and busy time"""
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
rows = db.execute("""SELECT s.value, COUNT(*), SUM(k.end - k.start), MIN(k.start), MAX(k.end) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                     JOIN StringIds s ON k.shortName = s.id GROUP BY s.value ORDER BY SUM(k.end - k.start) DESC""").fetchall()
tot = sum(r[2] for r in rows)
span = db.execute("SELECT MAX(end) - MIN(start) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
print(f"kernels busy {tot/1e6:.1f} ms over a span of {span/1e6:.1f} ms")
for name, n, t, a, b in rows[:40]:
    print(f"{t/1e6:9.2f} ms  {n:7d}  {t/n/1e3:8.1f} us  {name[:90]}")
