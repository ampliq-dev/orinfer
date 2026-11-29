#!/bin/bash
# Decode timing (3 runs, tg128, depth 0) + nsys budget, one exclusive hold:
#   bash tools/orn/job_bench.sh
cd /data/orinfer-orn
bash tools/orn/bench_var.sh 128 "" "" ""
bash tools/orn/prof_dec.sh d0
cat /data/orinfer-orn-out/prof/d0.budget.txt | head -40
