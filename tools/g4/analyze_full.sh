#!/bin/bash
# Comparisons for the outputs of job_full.sh (CPU only, a few GB: run under gpu-run mem)
set -u
P=/data/venv/bin/python3; C=/data/orinfer-g4a/tools/g4/cmp_dump.py
O=/data/orinfer-g4a-out/full; U=/data/orinfer-gref-out/unit/s1; R=/data/orinfer-gref-out/s1; L=/data/orinfer-giga-ref
GG="--gguf /data/models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf"
cd $O
echo "== hashes: $(diff ../deq/ref_hash.txt ../deq/g4_hash2.txt | grep -c '^<') of $(wc -l < ../deq/ref_hash.txt) tensors differ"
echo "== FP64 s1 forced (routing + selection forced, rope f64)"; $P $C s1_forced $U --logits $U/logits.f32 s1_forced.logits | tail -6
echo "== FP64 s1 free"; $P $C s1_free $U --names l_out --logits $U/logits.f32 s1_free.logits $GG | tail -6
cmp s1_g1.logits s1_g2.logits && echo "determinism: two graph runs bit-identical"
cmp s1_g1.logits s1_e.logits && echo "eager = graph bit-identical"
echo "== FP64 s140 forced"; $P $C s140_forced $R --names attn_block,attn_out,l_out --logits $R/logits.f32 s140_forced.logits | tail -5
echo "== FP64 s140 free"; $P $C s140_forced $R --names none --logits $R/logits.f32 s140_free.logits | tail -1
echo "== llama s1 forced (ggml32)"; $P $C ll_s1_forced $L/s1 --names attn_norm,attn_out,attn_residual,ffn_norm,ffn_out,l_out --logits $L/s1/result_output.c0.f32 ll_s1_forced.logits | tail -6
echo "== llama s2 free (ggml32)"; $P $C ll_s1_forced $L/s2 --names none --logits $L/s2/result_output.c0.f32 ll_s2_free.logits --tokens $L/s2/tokens.i32 | tail -2
echo "== llama s2 forced (ggml32)"; $P $C ll_s1_forced $L/s2 --names none --logits $L/s2/result_output.c0.f32 ll_s2_forced.logits --tokens $L/s2/tokens.i32 | tail -2
echo "== llama s2 free (hf32)"; $P $C ll_s1_forced $L/s2 --names none --logits $L/s2/result_output.c0.f32 ll_s2_hf32.logits --tokens $L/s2/tokens.i32 | tail -2
echo "== s3 greedy"; $P - <<'EOF'
import numpy as np
L = "/data/orinfer-giga-ref"
t = np.fromfile(L + "/s3/tokens.i32", dtype=np.int32)
p = np.fromfile("/data/orinfer-g4a-out/full/s3_pred.i32", dtype=np.int32)
ref = t[1100:1116]; eng = p[1099:1115]
print("llama.cpp:", ref.tolist()); print("engine:   ", eng.tolist())
same = 0
for a, b in zip(ref, eng):
    if a != b: break
    same += 1
print(f"identical prefix {same}/{len(ref)}")
EOF
