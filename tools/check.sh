#!/bin/bash
# correctness regression: S1 forced-routing per-visit vs llama.cpp and FP64; S2 free-running logits; S3 greedy.
# run on the Jetson from the repo root. Model-loading runs go through the shared-machine wrapper (gpu-run model).
#   tools/check.sh [quick]            AD-Q4_K file, references in /data/orinfer-ref
#   FILE=ud tools/check.sh [quick]    UD-IQ4_XS file (NVFP4 experts), references in /data/orinfer-scratch-ref/ud
#   O=DIR overrides the output directory (default /data/orinfer-main-ref/{ad,ud}); BIN= the binary
set -e
if [ "$FILE" = "ud" ]; then
    M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf; R=/data/orinfer-scratch-ref/ud; O=${O:-/data/orinfer-main-ref/ud}
else
    M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf; R=/data/orinfer-ref; O=${O:-/data/orinfer-main-ref/ad}
fi
mkdir -p $O
L="/data/locks/gpu-run model"
$L ${BIN:-./build/orinfer} $M run --tokens $R/s1/tokens.i32 --force $R/s1 --dump $O/s1f --logits $O/s1f/logits.f32 ${EXTRA} | grep -E "tokens in"
echo "S1 forced, engine vs llama.cpp:  $(python3 tools/ref/cmp_visits.py $R/s1 $O/s1f | tail -1)"
echo "S1 forced, engine vs FP64:       $(python3 tools/ref/cmp_visits.py $R/ref64_s1_forced $O/s1f | tail -1)"
echo "S1 forced logits vs llama.cpp:   $(python3 tools/ref/cmp_logits.py $R/s1 $O/s1f/logits.f32)"
[ "$1" = "quick" ] && exit 0
$L ${BIN:-./build/orinfer} $M run --tokens $R/s3/tokens.i32 --n 1100 --gen 8 --logits $O/s2_logits.f32 ${EXTRA} | grep -E "gen|tokens in" | tr '\n' ' '; echo
echo "llama.cpp greedy: $(python3 -c "import numpy as np; print(np.fromfile('$R/s3/tokens.i32',dtype=np.int32)[1100:].tolist())")"
echo "S2 free-running: $(python3 tools/cmp_s2.py $R/s2 $O/s2_logits.f32 1100)"
