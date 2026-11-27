#!/bin/bash
# Stage 3, 400 tokens of English prose (the llama.cpp README, = the first 400 rows of llama.cpp's s2 dump) against
# the FP64 reference (ref400, rope f64): routing forced to FP64's, free, and forced with f32 output projections.
# Run under: GPU_RUN_GB=24 /data/locks/gpu-run model bash tools/orn/job_400.sh [engine flags]  (outputs: t400_<flags>)
set -u
cd /data/orinfer-orn
B=build/orn/orn
X="$*"; SUF=${TAG:-$(echo "$X" | tr -d " -")}   # TAG: output suffix (e.g. for --model PATH)
O=/data/orinfer-orn-out/t400${SUF:+_$SUF}
R=${REF:-/data/orinfer-orn-out/ref400}   # REF: FP64 reference on other weights
TK=/data/orinfer-orn-out/text400.i32
mkdir -p $O
echo "== forced to FP64"; $B run $X --tokens $TK --force $R --dump $O/fp_forced --logits $O/fp_forced.logits 2>&1 | grep -E "tokens in|forced|mem"
echo "== free"; $B run $X --tokens $TK --logits $O/free.logits --dump $O/free 2>&1 | grep -E "tokens in"
echo "== forced to FP64, f32 output projections"; $B run $X --out-f32 --tokens $TK --force $R --logits $O/fp_forced_f32.logits 2>&1 | grep -E "tokens in"
echo "== free, f32 output projections"; $B run $X --out-f32 --tokens $TK --logits $O/free_f32.logits 2>&1 | grep -E "tokens in"
echo "== determinism: graph x2, eager"; $B run $X --tokens $TK --logits $O/g1.logits 2>&1 | grep -E "graph:|tokens in"
$B run $X --tokens $TK --logits $O/g2.logits 2>&1 | grep -E "tokens in"
$B run $X --eager --tokens $TK --logits $O/e.logits 2>&1 | grep -E "tokens in"
echo done
