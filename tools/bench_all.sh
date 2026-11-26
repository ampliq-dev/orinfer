#!/bin/bash
# Batched timings for one weights file; run the whole script under ONE exclusive hold:
#   /data/locks/gpu-run bench tools/bench_all.sh {ad|ud} {dec|pp|rows} [binary]
# dec: tg128 at depth 0 and 8192;  pp: pp39/256/1024/2048 and pp256 @ 8192;  rows: few-row calls of 1/2/4/8 rows.
cd "$(dirname "$0")/.."   # the repo this script belongs to
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
B=${3:-./build/orinfer}
run() { echo "== $*"; $B $M bench "$@" 2>&1 | grep -vE "loaded layer|^arena|kv cache|prefill scratch|^warmup"; }
case "$2" in
    dec) run --tg 128; run --tg 128 --depth 8192 --reps 2 ;;
    pp) run --pp 39 --chunk 39; run --pp 256 --chunk 256; run --pp 1024 --chunk 1024; run --pp 2048 --chunk 2048; run --pp 256 --chunk 256 --depth 8192 ;;
    rows) for r in 1 2 4 8; do run --rows $r; done ;;
esac
