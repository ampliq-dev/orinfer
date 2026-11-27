#!/bin/bash
# Analysis of job_s1.sh (CPU only, small):  bash tools/orn/analyze_s1.sh > /data/orinfer-orn-out/s1/analyze.txt
cd /data/orinfer-orn
P="/data/venv/bin/python -I"
C=tools/orn/cmp_dump.py
O=${1:-/data/orinfer-orn-out/s1}   # optional: output directory of a flagged job
R=${REF:-/data/orinfer-ornith-ref/ref64/s1}
L=/data/orinfer-ornith-ref/dumps/s1step
LF=/data/orinfer-ornith-ref/cmp/s1_forced_step
TK=/data/orinfer-ornith-ref/dumps/s1.i32
D=/data/orinfer-orn-out
echo "== dequantization hashes: engine arena vs gguf-py"
echo "tensors: engine $(wc -l < $D/deq_engine.txt), gguf-py $(wc -l < $D/deq_gguf.txt); differing lines: $(diff <(sort $D/deq_engine.txt) <(sort $D/deq_gguf.txt) | grep -c '^[<>]')"
echo; echo "== engine, routing forced to FP64's, vs FP64 (rope f64)"
$P $C $O/fp_forced $R --logits $R/logits.f32 $O/fp_forced.logits --tokens $TK
echo; echo "== engine free vs FP64"
$P $C $O/free $R --names l_out --logits $R/logits.f32 $O/free.logits --tokens $TK
echo; echo "== engine, routing forced to llama.cpp's (decode steps), vs llama.cpp decode steps"
$P $C $O/ll_forced $L --llama --logits $L $O/ll_forced.logits --tokens $TK
echo; echo "== llama.cpp's own figures on the same rows"
$P $C logits $R/logits.f32 $L --tokens $TK --label "llama.cpp decode steps (free) vs FP64 (free)"
[ -f $LF/logits.f32 ] && $P $C logits $L $LF/logits.f32 --tokens $TK --label "FP64 forced to llama.cpp routing vs llama.cpp decode steps"
echo; echo "== f32 output projections, forced to FP64, vs FP64"
$P $C logits $R/logits.f32 $O/fp_forced_f32.logits --tokens $TK --label "engine --out-f32, forced"
echo; echo "== determinism"
cmp $O/g1.logits $O/g2.logits && echo "graph run 1 == graph run 2 (bit-identical logits)"
cmp $O/g1.logits $O/e.logits && echo "graph == eager (bit-identical logits)"
cmp $O/e.logits $O/free.logits && echo "eager (no dumps) == eager with dumps (bit-identical logits)"
