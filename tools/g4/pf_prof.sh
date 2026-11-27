#!/bin/bash
# nsys budget of one chunk: GPU_RUN_GB=27 gpu-run bench bash tools/g4/pf_prof.sh TAG [g4pf bench args, e.g. --pp 2048 --text F]
# (one warm-up chunk is not profiled out: use --warm 0 --reps 1 so the profile holds exactly one chunk)
set -u
cd /data/orinfer-g4p
if [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" != "2201600" ]; then sudo jetson_clocks; fi
T=$1; shift
P=/data/orinfer-g4p-out/prof/$T; mkdir -p /data/orinfer-g4p-out/prof
nsys profile -f true --trace=cuda,nvtx --sample=none --cpuctxsw=none -o $P ${G4PF:-build/g4/g4pf} bench "$@" > $P.log 2>&1
nsys export -f true --type sqlite -o $P.sqlite $P.nsys-rep > /dev/null 2>&1
python3 tools/g4/pf_prof.py $P.sqlite --kernels > $P.budget.txt 2>&1
rm -f $P.nsys-rep
cat $P.log | grep -E "^pp|depth"; cat $P.budget.txt
