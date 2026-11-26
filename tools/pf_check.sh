#!/bin/bash
# chunk-path correctness on one weights file (run on the Jetson from the repo root; model runs take gpu-run model slots):
#   FILE=ad|ud tools/pf_check.sh [s1|s2|s5|vision ...]   (default: all)
# s1: S1 forced routing in one chunk, per-visit vs llama.cpp and FP64, logits vs llama.cpp
# s2: 1,100 tokens in chunks of 512 vs llama.cpp; s5: 3,000 tokens in chunks of 512 vs llama.cpp
# vision: the five vision cases' hook runs (engine on llama.cpp's image embeddings, prefill 2048) compared bit for bit
#         with main's hook logits in /data/orinfer-main-ref/vision/$FILE/verify, and greedy vs llama.cpp
cd "$(dirname "$0")/.."
FILE=${FILE:-ad}
if [ "$FILE" = ud ]; then M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf; R=/data/orinfer-scratch-ref/ud
else M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf; R=/data/orinfer-ref; fi
O=${O:-/data/orinfer-prefill-ref/check/$FILE}; mkdir -p $O
B=${BIN:-./build/orinfer}; G="/data/locks/gpu-run model"
WHAT=${*:-s1 s2 s5 vision}
for w in $WHAT; do case $w in
s1) $G $B $M run --tokens $R/s1/tokens.i32 --force $R/s1 --prefill 16 --dump $O/s1pf --logits $O/s1pf/logits.f32 > $O/s1pf.log 2>&1
    echo "$FILE S1 forced chunk, vs llama.cpp: $(python3 tools/ref/cmp_visits.py $R/s1 $O/s1pf | tail -1)"
    echo "$FILE S1 forced chunk, vs FP64:      $(python3 tools/ref/cmp_visits.py $R/ref64_s1_forced $O/s1pf | tail -1)"
    echo "$FILE S1 forced chunk logits:        $(python3 tools/ref/cmp_logits.py $R/s1 $O/s1pf/logits.f32)" ;;
s2) $G $B $M run --tokens $R/s3/tokens.i32 --n 1100 --gen 8 --prefill 512 --logits $O/s2pf.f32 > $O/s2pf.log 2>&1
    echo "$FILE S2 chunks of 512: $(python3 tools/cmp_s2.py $R/s2 $O/s2pf.f32 1100) | greedy $(grep '^gen' $O/s2pf.log | awk '{print $3}' | tr '\n' ' ')"
    echo "   llama.cpp greedy: $(python3 -c "import numpy as np; print(np.fromfile('$R/s3/tokens.i32',dtype=np.int32)[1100:].tolist())")"
    rm -f $O/s2pf.f32 ;;
s5) $G $B $M run --tokens $R/s5/tokens.i32 --n 3000 --prefill 512 --logits $O/s5pf.f32 > $O/s5pf.log 2>&1
    echo "$FILE S5 chunks of 512: $(python3 tools/cmp_s2.py $R/s5 $O/s5pf.f32 3000)"; rm -f $O/s5pf.f32 ;;
vision) V=/data/orinfer-main-ref/vision/$FILE/verify
    for c in shapes photo terminal two earth; do
        D=$V/$c; [ -f $D/hook_logits.f32 ] || { echo "$c: no reference"; continue; }
        $G $B $M run --tokens $D/seq.i32 --emb $D/emb.f32 --prefill 2048 --gen 64 --logits $O/hook_$c.f32 > $O/hook_$c.txt 2>&1
        if cmp -s $O/hook_$c.f32 $D/hook_logits.f32; then same="bit-identical to main"; else same="DIFFERENT from main"; fi
        echo "$FILE vision $c: hook logits $same; vs llama.cpp: $(python3 tools/vision/cmp_gen.py $D $O/hook_$c.txt $O/hook_$c.f32)"
        rm -f $O/hook_$c.f32
    done ;;
esac; done
