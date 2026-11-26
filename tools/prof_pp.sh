#!/bin/bash
# nsys prefill budgets (run under: /data/locks/gpu-run bench tools/prof_pp.sh {ad|ud} tag [rand|text] [sizes] [binary])
# one nsys capture per chunk size (bench --pp N --chunk N --reps 1); tools/pp_budget.py reads the last prefill call
cd "$(dirname "$0")/.."
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
D=/data/orinfer-prefill-ref/prof; mkdir -p $D
SRC=${3:-rand}; SIZES=${4:-"39 256 1024 2048"}; B=${5:-./build/orinfer}
TX=""; [ "$SRC" = "text" ] && TX="--text /data/orinfer-prefill-ref/text.i32"
for n in $SIZES; do
    P=$D/$2_${1}_${SRC}_$n
    nsys profile -f true --cuda-graph-trace=node -o $P $B $M bench --pp $n --chunk $n --reps 1 $TX > $P.log 2>&1
done
