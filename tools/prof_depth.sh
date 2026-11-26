#!/bin/bash
# nsys budget of a plain step, verify calls and the draft graph at depth (fill_depth beyond 4096 positions)
#   /data/locks/gpu-run bench tools/prof_depth.sh {ad|ud} DEPTHS tag [binary]     e.g. ud 32768,131072 base
# output: /data/orinfer-deep-ref/prof/<tag>.{log,budget.txt}
cd "$(dirname "$0")/.."   # the repo this script belongs to
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
D=$2; P=/data/orinfer-deep-ref/prof/$3; B=${4:-./build/orinfer}; C=${CALLS:-6}
mkdir -p "$(dirname $P)"
nsys profile -f true --cuda-graph-trace=node -o $P $B $M dprof --depths $D --calls $C --rows ${ROWS:-2,3,4} --text /data/orinfer-ref/s3/tokens.i32 > $P.log 2>&1
nsys export -f true --type sqlite -o $P.sqlite $P.nsys-rep > /dev/null 2>&1
python3 tools/prof_depth.py $P.sqlite $C $D ${TOP:-12} > $P.budget.txt 2>&1
rm -f $P.nsys-rep
