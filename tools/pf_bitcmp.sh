#!/bin/bash
# bit-identity of the chunk path between two binaries (logits of every row):
#   tools/pf_bitcmp.sh {ud|ad} BASE_BIN NEW_BIN    (loads the model 4 times; runs under gpu-run model)
# S1 13 tokens forced routing in one chunk; S2 first 700 tokens in chunks of 300 (300, 300, 100); 50 tokens in one chunk
cd "$(dirname "$0")/.."
if [ "$1" = ud ]; then M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf; R=/data/orinfer-scratch-ref/ud; else M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf; R=/data/orinfer-ref; fi
O=/data/orinfer-prefill-ref/bitcmp/$1; mkdir -p $O
G="/data/locks/gpu-run model"
for b in base new; do
    B=$2; [ $b = new ] && B=$3
    $G $B $M run --tokens $R/s1/tokens.i32 --force $R/s1 --prefill 16 --logits $O/s1_$b.f32 > /dev/null 2>&1
    $G $B $M run --tokens $R/s2/tokens.i32 --n 700 --prefill 300 --logits $O/s2_$b.f32 > /dev/null 2>&1
done
for t in s1 s2; do
    if cmp -s $O/${t}_base.f32 $O/${t}_new.f32; then echo "$1 $t: bit-identical ($(stat -c %s $O/${t}_new.f32) bytes)"
    else python3 -c "
import numpy as np, sys
a=np.fromfile('$O/${t}_base.f32',dtype=np.float32); b=np.fromfile('$O/${t}_new.f32',dtype=np.float32)
print('$1 $t: DIFFERENT, sizes', a.size, b.size, 'max abs diff', np.abs(a[:min(a.size,b.size)]-b[:min(a.size,b.size)]).max() if a.size and b.size else 'n/a')"; fi
done
rm -f $O/*.f32
