#!/bin/bash
# nsys per-kernel decode budget (copied from tools/prof_dec.sh):  GPU_RUN_GB=27 gpu-run bench tools/g4/prof_dec.sh TAG [g4 args]
if [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" != "2201600" ]; then sudo jetson_clocks; fi
T=$1; shift
P=/data/orinfer-g4a-out/prof/$T; mkdir -p /data/orinfer-g4a-out/prof
nsys profile -f true --cuda-graph-trace=node -o $P ${G:-/data/orinfer-g4a/build/g4/g4} bench --tg 32 "$@" > $P.log 2>&1
nsys export -f true --type sqlite -o $P.sqlite $P.nsys-rep > /dev/null 2>&1
python3 /data/orinfer-g4a/tools/g4/prof_budget.py $P.sqlite 16 > $P.budget.txt 2>&1
rm -f $P.nsys-rep
