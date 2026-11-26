#!/bin/bash
# quick prefill timings (run under: /data/locks/gpu-run bench tools/pp_quick.sh {ad|ud} [binary] [sizes] [extra bench args])
cd "$(dirname "$0")/.."
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
B=${2:-./build/orinfer}
for n in ${3:-39 256 1024 2048}; do $B $M bench --pp $n --chunk $n --reps 3 $4 2>&1 | grep -E "^pp|rror"; done
