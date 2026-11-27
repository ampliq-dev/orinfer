#!/bin/bash
# Exclusive decode timing at depth 8192, both attention kernels:  GPU_RUN_GB=24 gpu-run bench bash tools/orn/job_depth_bench.sh
cd /data/orinfer-orn
if [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" != "2201600" ]; then sudo jetson_clocks; fi
build/orn/orn bench --depth 8192 --tg 64 --both-att 2>&1 | grep -E "^tg"
