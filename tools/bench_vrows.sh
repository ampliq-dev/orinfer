#!/bin/bash
# verify-row costs for one file, under ONE exclusive hold: /data/locks/gpu-run bench tools/bench_vrows.sh {ad|ud} [binary]
cd /data/orinfer-spec
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
B=${2:-./build/orinfer}
$B $M bench --vrows ${ROWS:-1,2,3,4,5,8} 2>&1 | grep vrows
$B $M bench --vrows ${ROWS:-1,2,3,4,5,8} --text /data/orinfer-ref/s3/tokens.i32 2>&1 | grep vrows
$B $M bench --tg 128 --reps 2 2>&1 | grep "tg128"
