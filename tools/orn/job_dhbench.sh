#!/bin/bash
# draft head cost per candidate (mtpbench, MTP block + globals only). Under: GPU_RUN_GB=6 gpu-run bench bash tools/orn/job_dhbench.sh MODEL
cd /data/orinfer-orns
[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" = 2201600 ] || sudo jetson_clocks
M=$1; R=/data/orinfer-orns-out/vocab/soft_rank.i32
for c in "full $((248320))" "q8 248320" "q5 248320" "q4 248320" "q8 65536" "q4 65536" "q4 32768"; do set -- $c
  build/orn/orn mtpbench --model $M --depth 0 --reps 200 --dh $1 --dh-n $2 --dh-rank $R 2>&1 | grep -E "draft entry \(chained"; done
