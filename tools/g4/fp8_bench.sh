#!/bin/bash
# fp8.cuh standalone kernel benchmark (run under: GPU_RUN_GB=3 /data/locks/gpu-run bench tools/g4/fp8_bench.sh [filter])
cd /data/orinfer-g4a
f=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)
if [ "$f" != 2201600 ]; then sudo jetson_clocks; fi
echo "scaling_min_freq $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)"
build/g4/fp8test bench "$@"
