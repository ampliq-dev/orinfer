#!/bin/bash
# nsys per-kernel decode budget:  GPU_RUN_GB=25 /data/locks/gpu-run bench tools/orn/prof_dec.sh TAG [orn bench args]
if [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" != "2201600" ]; then sudo jetson_clocks; fi
T=$1; shift
P=/data/orinfer-orn-out/prof/$T; mkdir -p /data/orinfer-orn-out/prof
nsys profile -f true --cuda-graph-trace=node -o $P ${G:-/data/orinfer-orn/build/orn/orn} bench --tg 32 "$@" > $P.log 2>&1
nsys export -f true --type sqlite -o $P.sqlite $P.nsys-rep > /dev/null 2>&1
python3 /data/orinfer-orn/tools/orn/prof_budget.py $P.sqlite 16 > $P.budget.txt 2>&1
rm -f $P.nsys-rep
