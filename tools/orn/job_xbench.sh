#!/bin/bash
# multi-row expert path at unit level: xbench on recorded routing. Run under
#   GPU_RUN_GB=6 /data/locks/gpu-run bench bash tools/orn/job_xbench.sh LAYERS [MODEL]
cd /data/orinfer-orns
[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" = 2201600 ] || sudo jetson_clocks
D=/data/orinfer-orns-out/routes
M=${2:-/data/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf}
R=$(ls $D/*.routes.i32 | tr "\n" "," | sed "s/,$//")
build/orn/orn xbench --model $M --layers $1 --routes $R --windows 48 --stride 5 2>&1 | grep -v "^load\|tensors\|^arena\|^formats"
