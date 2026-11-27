#!/bin/bash
# 4-bit regression: forced FP64 logits (S1 140), free decode logits (S1 140), greedy gen en / ru (chunk prompt path,
# device greedy). Usage (from the repo root): GPU_RUN_GB=26 gpu-run model bash tools/g4/reg4.sh BIN OUTDIR [MODEL]
set -u
B=$1; O=$2; M=${3:-/data/models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf}
mkdir -p $O
R=/data/orinfer-gref-out/s1; T=/data/orinfer-gref-out/tok/s1.i32
$B run --model $M --rope f64 --tokens $T --force $R --logits $O/s140_forced.logits > $O/run_forced.log 2>&1
$B run --model $M --tokens $T --logits $O/s140_free.logits > $O/run_free.log 2>&1
$B gen --model $M -p "Why is the sky blue? Answer in two sentences." -n 48 > $O/gen_en.txt 2> $O/gen_en.log
$B gen --model $M -p "Почему небо голубое? Ответь в двух предложениях." -n 48 > $O/gen_ru.txt 2> $O/gen_ru.log
cd $O && sha256sum s140_forced.logits s140_free.logits gen_en.txt gen_ru.txt > sums.txt; cat sums.txt; cat gen_en.txt gen_ru.txt
