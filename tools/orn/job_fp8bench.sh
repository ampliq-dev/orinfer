#!/bin/bash
# Decode + chunked prefill timings on one model load (exclusive):
#   GPU_RUN_GB=<GB> /data/locks/gpu-run bench bash tools/orn/job_fp8bench.sh MODEL.gguf
# tg128 at depth 0 (3 runs in one process: the first after the graph warm-up), then pp256 / 1024 / 2048 at depth 0 and
# pp512 at 8,192 / 32,768 (fast depth).
cd /data/orinfer-orn
M=$1; shift
[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" = 2201600 ] || sudo jetson_clocks
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq
build/orn/orn bench --model $M --tg 128 --pp 256,1024,2048,512@8192,512@32768 --max-ctx 33300 --tokens /data/orinfer-orn-out/pf/p3k.i32 --reps 3 "$@" 2>&1 | grep -E "tg|pp|mem|graph|loaded"
