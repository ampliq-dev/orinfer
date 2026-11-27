#!/bin/bash
# Analysis of an FP8-class bring-up hold (job_pf.sh with tools/orn/pf_fp8.txt), CPU:
#   R1=<FP64 s1 dir> R4=<FP64 400 dir> GPU_RUN_GB=4 /data/locks/gpu-run mem bash tools/orn/analyze_fp8.sh OUTDIR GGUF_HASHES
cd /data/orinfer-orn
P="/data/venv/bin/python -I"
C=tools/orn/cmp_dump.py; X=tools/orn/cmp_tail.py
O=$1; G=$2
S1=/data/orinfer-ornith-ref/dumps/s1.i32; T4=/data/orinfer-orn-out/text400.i32
echo "== dequantization hashes: engine arena vs gguf-py (trunk + globals; MTP block not loaded by the engine)"
echo "tensors: engine $(wc -l < $O/deq_engine.txt), gguf-py $(wc -l < $G); engine tensors missing in gguf-py list: $(join -v1 <(sort $O/deq_engine.txt | cut -d' ' -f1) <(sort $G | cut -d' ' -f1) | wc -l); differing: $(join <(sort $O/deq_engine.txt) <(sort $G) | awk '$2 != $3' | wc -l)"
join <(sort $O/deq_engine.txt) <(sort $G) | awk '$2 != $3' | head
echo; echo "== token path, routing forced to FP64, vs FP64 (s1)"
$P $C $O/s1_fp $R1 --logits $R1/logits.f32 $O/s1_fp.logits --tokens $S1
echo; echo "== token path free vs FP64 (s1)"
$P $C $O/s1_free $R1 --names l_out --logits $R1/logits.f32 $O/s1_free.logits --tokens $S1
echo; echo "== determinism"
cmp $O/g1.logits $O/g2.logits && echo "graph run 1 == graph run 2 (bit-identical logits)"
cmp $O/g1.logits $O/e.logits && echo "graph == eager (bit-identical logits)"
cmp $O/e.logits $O/s1_free.logits && echo "eager == eager with dumps (bit-identical logits)"
cmp $O/g1.logits $O/g_serial.logits && echo "FFN down slots + sum == slots in sequence (bit-identical logits)"
echo; echo "== chunk path, one chunk, forced, vs FP64 (s1)"
$P $C $O/s1_pf_fp $R1 --names l_out --logits $R1/logits.f32 $O/s1_pf_fp.logits --tokens $S1
cmp $O/s1_pf_fp.logits $O/s1_pf_fp_5711.logits && echo "chunk path s1: one chunk == chunks 5,7,11 (all-row logits)"
if [ -f $R4/logits.f32 ]; then
  echo; echo "== 400 tokens, token path, forced, vs FP64"
  $P $C $O/t400_fp $R4 --names l_out --logits $R4/logits.f32 $O/t400_fp.logits --tokens $T4
  echo; echo "== 400 tokens, chunk path, forced, vs FP64"
  $P $C $O/t400_pf_fp $R4 --names l_out --logits $R4/logits.f32 $O/t400_pf_fp.logits --tokens $T4
fi
echo; echo "== 400 free: chunk vs token path"
$P $X $O/t400_tok.logits $O/t400_free.logits "400 all-row logits, token (A) vs chunk (B)"
$P $X $O/t400_tok.tail $O/t400_free.tail "400 tail (last prompt row + 32 greedy), token (A) vs chunk (B)"
cmp $O/t400_free.tail $O/t400_free_3735.tail && echo "chunk path 400: one chunk == chunks 37,35 (tail logits)"
echo; echo "== greedy continuations / generations"
grep -E "greedy continuation|^\[stop\]|^\[length\]" $O/job.log
