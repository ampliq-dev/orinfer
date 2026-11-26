#!/bin/bash
# image-row chunks vs text chunks of the same length (one gpu-run bench hold):  tools/pf_img_bench.sh {ud|ad}
cd "$(dirname "$0")/.."
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
V=/data/orinfer-main-ref/vision/$1/verify; TX="--text /data/orinfer-prefill-ref/text.i32"
/data/locks/gpu-run bench bash -c "
for c in two terminal earth; do D=$V/\$c; n=\$((\$(stat -c %s \$D/seq.i32) / 4)); ch=\$((n < 2048 ? n : 2048))
  echo \"== \$c (\$n positions)\"
  ./build/orinfer $M bench --pp \$n --chunk \$ch --reps 2 --seq \$D/seq.i32 --emb \$D/emb.f32 2>&1 | grep -E '^pp' | tail -1 | sed 's/^/image: /'
  ./build/orinfer $M bench --pp \$n --chunk \$ch --reps 2 $TX 2>&1 | grep -E '^pp' | tail -1 | sed 's/^/text:  /'
done"
