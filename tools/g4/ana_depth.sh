#!/bin/bash
# Analysis of job_depth.sh (CPU only): GPU_RUN_GB=14 /data/locks/gpu-run mem bash tools/g4/ana_depth.sh
P=/data/venv/bin/python3; C=/data/orinfer-g4a/tools/g4/cmp_dump.py; O=/data/orinfer-g4a-out; F=$O/full; D=$O/depth
U=/data/orinfer-gref-out/unit/s1; R=/data/orinfer-gref-out/s2_512; T=/data/orinfer-giga-ref/s2/tokens.i32; L=/data/orinfer-giga-ref
cd $F
for n in q8 f32r16 x16r64; do echo "== S1 forced vs FP64: $n"; $P $C s1_forced $U --names none --logits $U/logits.f32 s1_$n.logits --tokens $U/tokens.i32 | tail -2; done
for f in s512_forced s512f32_forced s512_f32r16_forced s512_x16r64_forced s512_free s512f32_free s512_f32r16_free s512_x16r64_free; do
  echo "== 512 vs FP64: $f"; $P $C s512_forced $R --names none --logits $R/logits.f32 $f.logits --tokens $T --T 512 | tail -2; done
echo "== S5 selections vs llama.cpp (rows >= 2048, free-running)"; $P /data/orinfer-g4a/tools/g4/sel_cmp.py $D/s5 $L/s5
echo "== S5 router vs llama.cpp (free)"; $P $C $D/s5 $L/s5 --names none | grep -A2 router
echo "== S5 logits vs llama.cpp (free)"; $P /data/orinfer-g4a/tools/g4/logits_rows.py $D/s5_free.logits $L/s5/tokens.i32 $L/s5/result_output.c0.f32 $L/s5/result_output.c1.f32
