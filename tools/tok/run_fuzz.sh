#!/bin/bash
# run_fuzz.sh — one fuzzing run, logged; under gpu-run mem:
#   GPU_RUN_GB=1 /data/locks/gpu-run mem tools/tok/run_fuzz.sh <name> <gguf> <ll|g4> <seed> <seconds>
# Log: $R/<name>.fuzz<seed>.log, mismatch dumps in $R/<name>.mm/, done-file $R/<name>.fuzz<seed>.done
ulimit -c 0; export CUDA_VISIBLE_DEVICES=
B=${B:-/data/orinfer-tok-out/build}; R=${R:-/data/orinfer-tok-out/results}; C=${CORPUS:-/data/orinfer-tok-out/corpus/corpus.bin}
mkdir -p "$R/$1.mm"; rm -f "$R/$1.fuzz$4.done"
$B/tokcheck_$3 "$2" fuzz "$4" "$5" "$R/$1.mm" "$C" > "$R/$1.fuzz$4.log" 2>&1; echo "rc=$?" >> "$R/$1.fuzz$4.log"; touch "$R/$1.fuzz$4.done"
