#!/bin/bash
# Decode timings at depth 0 / 8k / 30k with both attention kernels, in two exclusive holds of < 5 minutes:
#   GPU_RUN_GB=24 /data/locks/gpu-run bench bash tools/orn/job_depth2.sh A     (depth 0 x3, 8k real fill vs fast)
#   GPU_RUN_GB=24 /data/locks/gpu-run bench bash tools/orn/job_depth2.sh B     (30k fast, kernel switch in one process)
# --fast-depth sets the position without running the prompt (same kernel work per token; see orn.cu cmd_bench).
cd /data/orinfer-orn
if [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" != "2201600" ]; then sudo jetson_clocks; fi
echo "scaling_min_freq $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)"
G=${G:-build/orn/orn}
# between model loads: wait until the previous process's memory is back (locks/README.txt UPDATE 6); stop if not
run() { /data/locks/wait-free 44 || { echo "wait-free 44 failed: stopping"; exit 1; }
        echo "-- $*"; $G bench "$@" 2>&1 | grep -E "^tg|CUDA|rror"; }
case "$1" in
A)
    run --tg 128 --att 2; run --tg 128 --att 2; run --tg 128 --att 1
    run --depth 8192 --tg 64 --att 2
    run --depth 8192 --tg 64 --att 2 --fast-depth
    ;;
B)
    run --depth 30000 --tg 64 --att 2 --fast-depth
    run --depth 30000 --tg 64 --att 1 --fast-depth
    run --depth 8192 --tg 64 --att 1 --fast-depth
    run --depth 8192 --tg 64 --att 2 --fast-depth --both-att
    run --depth 8192 --tg 64 --att 1 --fast-depth --both-att
    ;;
esac
