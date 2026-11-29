#!/bin/bash
# Optional shared-machine hook: set GPU_RUN to a wrapper that takes (mode, command...) and serialises
# model loads (GPU_RUN_GB is passed through for wrappers that use it); empty = run the command directly.
GR_WRAP=${GPU_RUN:-}
gr() { _gr_mode=$1; shift; if [ -n "$GR_WRAP" ]; then "$GR_WRAP" "$_gr_mode" "$@"; else "$@"; fi; }
cd /data/orinfer-orns
O=/data/orinfer-orns-out; D=$O/routes
M=/data/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf
N=/data/models/ornith-1.5-35b-a3b-fp8-gguf/Ornith-1.5-35B-A3B-FP8-native.gguf
F=$D/code_t0_en_code.routes.i32,$D/prose_t0_ru_essay.routes.i32,$D/json_t0_en_json.routes.i32
GPU_RUN_GB=6 gr bench bash -c "[ \$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) = 2201600 ] || sudo jetson_clocks; for p in all gu dn; do echo == part \$p; build/orn/orn xbench --model $M --layers 32-39 --routes $F --windows 40 --stride 6 --part \$p 2>&1 | grep R=; done" > $O/xbench3.log 2>&1
bash tools/orn/vocab_rank.sh > $O/vocab_rank.log 2>&1
GPU_RUN_GB=24 gr model build/orn/orn vtest --model $M --tokens $O/vocab/gen.i32 --depths 0,40,700,5000 --widths 1,2,3,4 > $O/vtest1.log 2>&1
GPU_RUN_GB=5 gr build build/orn/orn bf16test --model $N > $O/bf16test.log 2>&1
touch $O/chain3.done
