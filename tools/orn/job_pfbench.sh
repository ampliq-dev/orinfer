#!/bin/bash
# Chunked prefill timings (exclusive):  GPU_RUN_GB=24 /data/locks/gpu-run bench bash tools/orn/job_pfbench.sh [engine flags]
# pp256 / pp1024 / pp2048 at depth 0, pp512 at 8,192 and 32,768 (fast depth), text tokens (p3k cycled).
cd /data/orinfer-orn
[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" = 2201600 ] || sudo jetson_clocks
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq
build/orn/orn bench --pp 256,1024,2048,512@8192,512@32768 --max-ctx 33300 --tokens /data/orinfer-orn-out/pf/p3k.i32 --reps 3 "$@" 2>&1 | grep -E "pp|mem"
