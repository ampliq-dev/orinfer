#!/bin/bash
# Several decode timings in one exclusive hold (each line: one process, tg N at the given depth):
#   GPU_RUN_GB=24 /data/locks/gpu-run bench tools/orn/bench_var.sh N "args1" "args2" ...
# G = binary (default build/orn/orn). Keep the total under ~5 minutes (about 20 s per process at depth 0).
set -u
N=$1; shift
if [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" != "2201600" ]; then sudo jetson_clocks; fi
echo "scaling_min_freq $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)"
G=${G:-/data/orinfer-orn/build/orn/orn}
for v in "$@"; do echo "-- $v"; $G bench --tg $N $v 2>&1 | grep -E "^tg|graph:"; done
