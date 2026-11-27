#!/bin/bash
# Decode timing under an exclusive hold:  GPU_RUN_GB=26 /data/locks/gpu-run bench tools/g4/bench.sh [N] [extra g4 args]
set -u
N=${1:-128}; shift || true
if [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" != "2201600" ]; then sudo jetson_clocks; fi
echo "scaling_min_freq $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)"
G=${G:-/data/orinfer-g4a/build/g4/g4}
for i in 1 2 3; do $G bench --tg $N "$@" 2>&1 | grep -E "tg|graph"; done
