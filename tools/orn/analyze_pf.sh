#!/bin/bash
# Analysis of job_pf.sh (CPU):  GPU_RUN_GB=4 /data/locks/gpu-run mem bash tools/orn/analyze_pf.sh [OUTDIR] > OUTDIR/analyze.txt
cd /data/orinfer-orn
P="/data/venv/bin/python -I"
C=tools/orn/cmp_dump.py; X=tools/orn/cmp_tail.py
O=${1:-/data/orinfer-orn-out/pf}
R1=${R1:-/data/orinfer-ornith-ref/ref64/s1}; R4=${R4:-/data/orinfer-orn-out/ref400}
S1=/data/orinfer-ornith-ref/dumps/s1.i32; T4=/data/orinfer-orn-out/text400.i32
echo "== s1, chunk path (one chunk of 23), routing forced to FP64, vs FP64"
$P $C $O/s1_fp $R1 --logits $R1/logits.f32 $O/s1_fp.logits --tokens $S1
echo; echo "== 400 tokens, chunk path (one chunk), routing forced to FP64, vs FP64"
$P $C $O/t400_fp $R4 --names l_out --logits $R4/logits.f32 $O/t400_fp.logits --tokens $T4
echo; echo "== split independence (all-row logits, byte for byte)"
cmp $O/s1_fp.logits $O/s1_fp_5711.logits && echo "s1: one chunk == chunks 5,7,11"
cmp $O/t400_fp.logits $O/t400_fp_3735.logits && echo "400: one chunk == chunks 37,35,..."
cmp $O/t400_fp.logits $O/t400_fp_1.logits && echo "400: one chunk == 400 chunks of 1"
cmp $O/t400_free.tail $O/t400_free_1397.tail && echo "400 free: tail logits (last prompt row + 32 greedy steps) one chunk == chunks 13,97,..."
for s in 301 733 37 1001; do cmp $O/p3k_2048.tail $O/p3k_$s.tail && echo "3,577: tail logits chunks 2048 == chunks $s..."; done
echo; echo "== chunk path vs token path (free running)"
$P $X $O/t400_tok.logits $O/t400_free.logits "400 all-row logits, token path (A) vs chunk path (B)"
$P $X $O/t400_tok.tail $O/t400_free.tail "400 tail (last prompt row + greedy steps), token (A) vs chunk (B)"
$P $X $O/p3k_tok.tail $O/p3k_2048.tail "3,577 tail, token (A) vs chunk (B)"
echo; echo "== greedy continuations"
grep -A0 "greedy continuation" $O/job1.log
