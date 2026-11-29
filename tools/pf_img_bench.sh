#!/bin/bash
# Optional shared-machine hook: set GPU_RUN to a wrapper that takes (mode, command...) and serialises
# model loads (GPU_RUN_GB is passed through for wrappers that use it); empty = run the command directly.
GR_WRAP=${GPU_RUN:-}
gr() { _gr_mode=$1; shift; if [ -n "$GR_WRAP" ]; then "$GR_WRAP" "$_gr_mode" "$@"; else "$@"; fi; }
# image-row chunks vs text chunks of the same length (one hold):  tools/pf_img_bench.sh {ud|ad}
cd "$(dirname "$0")/.."
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
V=/data/orinfer-main-ref/vision/$1/verify; TX="--text /data/orinfer-prefill-ref/text.i32"
gr bench bash -c "
for c in two terminal earth; do D=$V/\$c; n=\$((\$(stat -c %s \$D/seq.i32) / 4)); ch=\$((n < 2048 ? n : 2048))
  echo \"== \$c (\$n positions)\"
  ./build/orinfer $M bench --pp \$n --chunk \$ch --reps 2 --seq \$D/seq.i32 --emb \$D/emb.f32 2>&1 | grep -E '^pp' | tail -1 | sed 's/^/image: /'
  ./build/orinfer $M bench --pp \$n --chunk \$ch --reps 2 $TX 2>&1 | grep -E '^pp' | tail -1 | sed 's/^/text:  /'
done"
