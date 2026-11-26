#!/bin/bash
# nsys decode kernel budget for one file (run under: /data/locks/gpu-run bench tools/prof_dec.sh {ad|ud} tag [binary])
cd "$(dirname "$0")/.."   # the repo this script belongs to
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
P=/data/orinfer-scratch-ref/prof/$2; B=${3:-./build/orinfer}
nsys profile -f true --cuda-graph-trace=node -o $P $B $M bench --tg 32 --reps 1 > $P.log 2>&1
nsys export -f true --type sqlite -o $P.sqlite $P.nsys-rep > /dev/null 2>&1
python3 tools/prof_budget.py $P.sqlite 16 > $P.budget.txt 2>&1
