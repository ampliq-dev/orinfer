#!/usr/bin/env python3
"""Markdown table of a bench_client.py result: decode tok/s per task, temperature and speculation mode (first run), the
harmonic total per temperature (equal tokens per task), and the mismatch count. usage: bench_table.py bench.json"""
import json, sys
d = json.load(open(sys.argv[1]))
rows = [r for r in d["rows"] if r["rep"] == 0]
temps = sorted({r["temp"] for r in rows}); tasks = list(dict.fromkeys(r["task"] for r in rows))
g = {(r["task"], r["temp"], r["speculation"]): r["tok_s"] for r in rows}
print("| task | " + " | ".join(f"T={t} off / auto" for t in temps) + " |"); print("|---" * (len(temps) + 1) + "|")
for k in tasks:
    print(f"| {k} | " + " | ".join(f"{g[(k, t, 'off')]:.1f} / {g[(k, t, 'auto')]:.1f}" for t in temps) + " |")
cells = []
for t in temps:
    hm = lambda m: len(tasks) / sum(1 / g[(k, t, m)] for k in tasks)
    cells.append(f"{hm('off'):.1f} / {hm('auto'):.1f} ({hm('auto') / hm('off'):.2f}x)")
print("| all | " + " | ".join(cells) + " |")
print(f"\nmismatches (greedy off != auto, or same-seed auto runs differ): {d['mismatches']}")
