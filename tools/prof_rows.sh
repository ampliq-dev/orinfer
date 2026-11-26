#!/bin/bash
# nsys budget of few-row calls (run under: /data/locks/gpu-run bench tools/prof_rows.sh {ad|ud} R tag [binary] [extra bench args])
cd "$(dirname "$0")/.."   # the repo this script belongs to
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
R=$2; P=/data/orinfer-main-ref/prof/$3; B=${4:-./build/orinfer}; shift 4
nsys profile -f true --cuda-graph-trace=node -o $P $B $M bench --rows $R --calls 8 "$@" > $P.log 2>&1
nsys export -f true --type sqlite -o $P.sqlite $P.nsys-rep > /dev/null 2>&1
python3 tools/prof_budget.py $P.sqlite 4 --marker ${MARKER:-k_advance} > $P.budget.txt 2>&1
