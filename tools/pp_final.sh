#!/bin/bash
# Optional shared-machine hook: set GPU_RUN to a wrapper that takes (mode, command...) and serialises
# model loads (GPU_RUN_GB is passed through for wrappers that use it); empty = run the command directly.
GR_WRAP=${GPU_RUN:-}
gr() { _gr_mode=$1; shift; if [ -n "$GR_WRAP" ]; then "$GR_WRAP" "$_gr_mode" "$@"; else "$@"; fi; }
# before/after prefill table for one file: random ids (bench_all pp sizes) and real text, one hold per binary
#   tools/pp_final.sh {ud|ad} BINARY TAG   -> /data/orinfer-prefill-ref/final_TAG_FILE.log
cd "$(dirname "$0")/.."
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
B=$2; L=/data/orinfer-prefill-ref/final_$3_$1.log; TX="--text /data/orinfer-prefill-ref/text.i32"
gr bench bash -c "
for src in rand text; do X=''; [ \$src = text ] && X='$TX'
  for n in 39 256 1024 2048; do $B $M bench --pp \$n --chunk \$n --reps 3 \$X 2>&1 | grep -E '^pp' | sed \"s/^/[\$src] /\"; done
  $B $M bench --pp 256 --chunk 256 --depth 8192 --reps 2 \$X 2>&1 | grep -E '^pp' | sed \"s/^/[\$src] /\"
done" > $L 2>&1
cat $L
