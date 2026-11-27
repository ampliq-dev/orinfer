#!/bin/bash
# Gate cost tables: vbench (plain step, verify + commit for R = 1..4) and mtpbench (draft entry, head q4:65536) at the
# table's depths. Under: GPU_RUN_GB=<model> /data/locks/gpu-run bench bash tools/orn/job_costs.sh MODEL TAG [vbench args]
cd /data/orinfer-orns
[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" = 2201600 ] || sudo jetson_clocks
M=$1; T=$2; shift 2
O=/data/orinfer-orns-out/costs; mkdir -p $O
build/orn/orn vbench --model $M --tokens /data/orinfer-orns-out/vocab/gen.i32 --depths 0,2048,8192,30000 --reps 10 "$@" 2>&1 | grep -E "plain step|verify R" > $O/$T.vbench.log
/data/locks/wait-free || exit 1
for d in 0 2048 8192 30000; do
  build/orn/orn mtpbench --model $M --depth $d --reps 100 --dh q4 --dh-n 65536 --dh-rank /data/orinfer-orns-out/vocab/soft_rank.i32 2>&1 | grep "chained"
done > $O/$T.mtpbench.log
