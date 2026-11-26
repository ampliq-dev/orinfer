#!/bin/bash
# vtest (verify rows bit-identical to decode steps) on both files at shallow and deep positions, under a model slot:
#   /data/locks/gpu-run model tools/vtest_deep.sh [binary] > log
cd "$(dirname "$0")/.."
B=${1:-./build/orinfer}; T=/data/orinfer-ref/s3/tokens.i32
for F in UD-IQ4_XS AD-Q4_K; do
  M=/data/models/Inkling-2-Mini-$F.gguf
  for a in "300" "1300 --text $T" "${DEEP1:-40000} --text $T" ${DEEP2:+"$DEEP2 --text $T"}; do
    set -- $a
    echo "== $F depth $1 ${3:+text}"
    tools/guard.sh $(( $1 / 30000 + 3 )) >/dev/null || { echo "skipped (memory)"; continue; }
    $B $M vtest --depth $a --n ${N:-96} 2>&1 | tail -2
  done
done
