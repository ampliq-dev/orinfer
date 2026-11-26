#!/bin/bash
# verify-row costs (real text tokens, depth 256) for both files under ONE exclusive hold:
#   /data/locks/gpu-run bench tools/bench_vrows.sh [binary]      ROWS=1,2,3,4,5,8 RANDOM_IDS=1 for random ids too
cd "$(dirname "$0")/.."   # the repo this script belongs to
B=${1:-./build/orinfer}
for F in UD-IQ4_XS AD-Q4_K; do
  M=/data/models/Inkling-2-Mini-$F.gguf
  echo "== $F"
  $B $M bench --vrows ${ROWS:-1,2,3,4,5,8} --text /data/orinfer-ref/s3/tokens.i32 2>&1 | grep vrows | awk "NR%2==0"
  [ -n "$RANDOM_IDS" ] && $B $M bench --vrows ${ROWS:-1,2,3,4,5,8} 2>&1 | grep vrows | awk "NR%2==0"
done
