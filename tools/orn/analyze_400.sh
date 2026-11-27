#!/bin/bash
# Analysis of job_400.sh (CPU, < 4 GB):  bash tools/orn/analyze_400.sh > /data/orinfer-orn-out/t400/analyze.txt
cd /data/orinfer-orn
P="/data/venv/bin/python -I"
C=tools/orn/cmp_dump.py
O=${1:-/data/orinfer-orn-out/t400}   # optional: output directory of a flagged job
R=${REF:-/data/orinfer-orn-out/ref400}
L=/data/orinfer-ornith-ref/dumps/s2
TK=/data/orinfer-orn-out/text400.i32
echo "tokens: text400 = first 400 of llama.cpp's s2 tokens: $($P -c "
import numpy as np
a=np.fromfile('$TK',dtype=np.int32); b=np.fromfile('$L/tokens.i32',dtype=np.int32)
print(bool((a==b[:len(a)]).all()), len(a), len(b))")"
echo; echo "== engine, routing forced to FP64's, vs FP64 (rope f64): per layer l_out, router, logits"
$P $C $O/fp_forced $R --names l_out --logits $R/logits.f32 $O/fp_forced.logits --tokens $TK
echo; echo "== engine free vs FP64"
$P $C $O/free $R --names l_out --logits $R/logits.f32 $O/free.logits --tokens $TK
echo; echo "== llama.cpp (s2, one 1100-token prompt call, rows 0..399) vs FP64"
$P $C logits $R/logits.f32 $L --T 400 --tokens $TK --label "llama.cpp s2 rows vs FP64"
$P $C $L $R --llama --names l_out --T 400 | tail -4
echo; echo "== engine free vs llama.cpp s2 rows"
$P $C logits $L $O/free.logits --T 400 --tokens $TK --label "engine free vs llama.cpp s2"
echo; echo "== f32 output projections"
$P $C logits $R/logits.f32 $O/fp_forced_f32.logits --tokens $TK --label "engine --out-f32, forced, vs FP64"
$P $C logits $R/logits.f32 $O/free_f32.logits --tokens $TK --label "engine --out-f32, free, vs FP64"
echo; echo "== determinism"
[ -f $O/g1.logits ] && cmp $O/g1.logits $O/g2.logits && echo "graph run 1 == graph run 2 (bit-identical logits)"
[ -f $O/g1.logits ] && cmp $O/g1.logits $O/e.logits && echo "graph == eager (bit-identical logits)"
[ -f $O/e.logits ] && cmp $O/e.logits $O/free.logits && echo "eager == eager with dumps (bit-identical logits)"
