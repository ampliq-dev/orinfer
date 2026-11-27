#!/bin/bash
# draft-entry timing (MTP block + globals only). Run under: GPU_RUN_GB=3 /data/locks/gpu-run bench bash tools/orn/job_mtpbench.sh [MODEL]
cd /data/orinfer-orns
[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" = 2201600 ] || sudo jetson_clocks
M=${1:-/data/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf}
for d in 0 8192; do build/orn/orn mtpbench --model $M --depth $d --reps 200 2>&1 | grep -E "draft entry|graph|mem"; done
