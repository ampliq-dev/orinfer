#!/bin/bash
# Leg-2 evaluation of ninfer-all (iamwavecut/ninfer-all, built in /data/ninfer-all-orin) on the Orin.
# usage: eval_ninfer_all.sh <step> [build-dir]   steps: correct | bench | profile
set -e
STEP=$1
B=${2:-/data/ninfer-all-orin/build-sm86}
ART=/data/ninfer-art/Inkling-2-Mini-AD-Q4_K.ninfer
REF=/data/orinfer-ref
OUT=/data/prof/ninfer-all
mkdir -p $OUT
KV="--kv-dtype bf16"   # F16 keys/values, as llama.cpp (the default would be MXFP8)

case $STEP in
correct)
  for s in s2 s5; do
    n=$(python3 -c "import os;print(os.path.getsize('$REF/$s/tokens.i32')//4)")
    rm -f $OUT/$s.logprobs.f32; rm -rf $OUT/ppl-$s
    greedy=""; [ $s = s2 ] && greedy="1100:8"
    NINFER_PPL_TOKENS=$REF/$s/tokens.i32 NINFER_PPL_DUMP=$OUT/$s.logprobs.f32 NINFER_PPL_GREEDY=$greedy \
      $B/apps/ninfer-perplexity $ART --text $REF/text.txt --context $n --stride $((n-1)) $KV \
      --output $OUT/ppl-$s 2>&1 | grep -E "GREEDY|mean|error|Error|nll" | tail -5
    python3 -I -B /data/orinfer/tools/ref/cmp_token_nll.py $REF/$s $OUT/$s.logprobs.f32
  done
  python3 -I -B -c "import numpy as np; t=np.fromfile('$REF/s3/tokens.i32',dtype=np.int32); print('llama.cpp greedy', t[1100:].tolist())"
  ;;
bench)
  $B/bench/ninfer_bench --weights $ART --corpus $REF/text.ids $KV --max-ctx 9000 \
    -p 256,2048 -n 128 -r 3 --warmup 1 2>&1 | tail -25
  $B/bench/ninfer_bench --weights $ART --corpus $REF/text.ids $KV --max-ctx 9000 \
    -p 8192,8448 -n 0 -r 2 --warmup 1 2>&1 | tail -12
  $B/bench/ninfer_bench --weights $ART --corpus $REF/text.ids $KV --max-ctx 9000 \
    -pg 8192,128 -r 2 --warmup 1 2>&1 | tail -8
  ;;
profile)
  cd $OUT
  /usr/local/cuda/bin/nsys profile -o dec_ninfer -f true -t cuda,nvtx --cuda-graph-trace=node -s none --cpuctxsw=none \
    $B/bench/ninfer_bench --weights $ART --corpus $REF/text.ids $KV --max-ctx 4096 -p 256 -n 32 -r 1 --warmup 0 2>&1 | tail -6
  /usr/local/cuda/bin/nsys export -t sqlite -f true -o dec_ninfer.sqlite dec_ninfer.nsys-rep >/dev/null 2>&1
  python3 -I -B /data/orinfer/tools/llref/nsys_budget.py dec_ninfer.sqlite --graph 200 --skip 3 --names --raw-names > dec_ninfer.budget.txt
  head -45 dec_ninfer.budget.txt
  ;;
esac
