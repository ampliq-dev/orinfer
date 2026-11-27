#!/bin/bash
# Full-model verification with both real attention blocks. Run under: GPU_RUN_GB=26 gpu-run model bash <this>
set -u
G=/data/orinfer-g4a/build/g4/g4_full
O=/data/orinfer-g4a-out/full
U=/data/orinfer-gref-out/unit/s1
R140=/data/orinfer-gref-out/s1
L=/data/orinfer-giga-ref
mkdir -p $O
echo "== deqcheck"; /data/orinfer-g4a/build/g4/g4 deqcheck --out /data/orinfer-g4a-out/deq/g4_hash2.txt 2>&1 | grep -E "arena|loaded"
echo "== FP64 s1 forced (rope f64)"; $G run --rope f64 --tokens $U/tokens.i32 --force $U --dump $O/s1_forced --logits $O/s1_forced.logits 2>&1 | grep -E "tokens in|forced|pred"
echo "== FP64 s1 free"; $G run --rope f64 --tokens $U/tokens.i32 --dump $O/s1_free --logits $O/s1_free.logits 2>&1 | grep -E "tokens in|pred"
echo "== determinism (graph x2, eager)"; $G run --rope f64 --tokens $U/tokens.i32 --logits $O/s1_g1.logits 2>&1 | grep -E "graph:|tokens in"
$G run --rope f64 --tokens $U/tokens.i32 --logits $O/s1_g2.logits 2>&1 | grep -E "tokens in"
$G run --rope f64 --tokens $U/tokens.i32 --eager --logits $O/s1_e.logits 2>&1 | grep -E "tokens in"
echo "== FP64 s140 forced"; $G run --rope f64 --tokens $R140/../tok/s1.i32 --force $R140 --dump $O/s140_forced --logits $O/s140_forced.logits 2>&1 | grep -E "tokens in|forced"
echo "== FP64 s140 free"; $G run --rope f64 --tokens $R140/../tok/s1.i32 --logits $O/s140_free.logits 2>&1 | grep -E "tokens in"
echo "== llama s1 forced (rope ggml32)"; $G run --rope ggml32 --tokens $L/s1/tokens.i32 --force $L/s1 --dump $O/ll_s1_forced --logits $O/ll_s1_forced.logits 2>&1 | grep -E "tokens in|forced"
echo "== llama s2 free (ggml32)"; $G run --rope ggml32 --tokens $L/s2/tokens.i32 --logits $O/ll_s2_free.logits --pred $O/ll_s2_free.pred 2>&1 | grep -E "tokens in"
echo "== llama s2 forced (ggml32)"; $G run --rope ggml32 --tokens $L/s2/tokens.i32 --force $L/s2 --logits $O/ll_s2_forced.logits 2>&1 | grep -E "tokens in|forced"
echo "== llama s2 free (hf32 default)"; $G run --tokens $L/s2/tokens.i32 --logits $O/ll_s2_hf32.logits 2>&1 | grep -E "tokens in"
echo "== s3 greedy continuation (ggml32)"; $G run --rope ggml32 --tokens $L/s2/tokens.i32 --gen 16 --pred $O/s3_pred.i32 2>&1 | grep -E "tokens in|greedy"
echo "== gen en"; $G gen -p "Explain in two sentences why the sky is blue." -n 120 2>&1 | grep -v "^arena\|^loaded\|^formats\|^state\|^graph"
echo "== gen ru"; $G gen -p "Почему небо голубое? Ответь в двух предложениях." -n 120 2>&1 | grep -v "^arena\|^loaded\|^formats\|^state\|^graph"
echo "== gen sampled"; $G gen -p "Write a haiku about the sea." --temp 0.8 --top-p 0.95 --seed 3 -n 60 2>&1 | grep -v "^arena\|^loaded\|^formats\|^state\|^graph"
echo done
