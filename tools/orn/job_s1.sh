#!/bin/bash
# Stage 3, short sequence: dequantization hashes of the whole arena, the 23-token s1 prompt with routing forced to the
# FP64 reference's and to llama.cpp's (decode-step dumps), free-running, and determinism (graph x2, eager).
# Run under: GPU_RUN_GB=24 /data/locks/gpu-run model bash tools/orn/job_s1.sh
set -u
cd /data/orinfer-orn
B=build/orn/orn
O=/data/orinfer-orn-out/s1
R=/data/orinfer-ornith-ref/ref64/s1
L=/data/orinfer-ornith-ref/dumps/s1step
TK=/data/orinfer-ornith-ref/dumps/s1.i32
mkdir -p $O
echo "== deqcheck"; $B deqcheck --out /data/orinfer-orn-out/deq_engine.txt 2>&1 | grep -E "arena|loaded|formats"
echo "== s1 forced to FP64"; $B run --tokens $TK --force $R --dump $O/fp_forced --logits $O/fp_forced.logits 2>&1 | grep -E "tokens in|forced|pred|mem"
echo "== s1 free"; $B run --tokens $TK --dump $O/free --logits $O/free.logits 2>&1 | grep -E "tokens in|pred"
echo "== s1 forced to llama.cpp step"; $B run --tokens $TK --force $L --dump $O/ll_forced --logits $O/ll_forced.logits 2>&1 | grep -E "tokens in|forced|pred"
echo "== determinism: graph x2, eager"; $B run --tokens $TK --logits $O/g1.logits 2>&1 | grep -E "graph:|tokens in"
$B run --tokens $TK --logits $O/g2.logits 2>&1 | grep -E "tokens in"
$B run --tokens $TK --eager --logits $O/e.logits 2>&1 | grep -E "tokens in|mem"
echo "== s1 forced to FP64, f32 output projections"; $B run --out-f32 --tokens $TK --force $R --logits $O/fp_forced_f32.logits 2>&1 | grep -E "tokens in"
echo done
