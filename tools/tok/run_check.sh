#!/bin/bash
# run_check.sh — the differential checks for one model, logged; meant to run under gpu-run mem:
#   GPU_RUN_GB=3 /data/locks/gpu-run mem tools/tok/run_check.sh <name> <gguf> <ll|g4> [fuzz-seconds] [seed]
# Writes $OUTDIR/<name>.{vocab,corpus,specials,fuzz}.log and mismatch dumps under $OUTDIR/<name>.mm/; touches
# $OUTDIR/<name>.done at the end.
set -u
ulimit -c 0
export CUDA_VISIBLE_DEVICES=
name=$1; gguf=$2; tree=$3; fz=${4:-0}; seed=${5:-1}
B=${B:-/data/orinfer-tok-out/build}
OUTDIR=${OUTDIR:-/data/orinfer-tok-out/results}
CORPUS=${CORPUS:-/data/orinfer-tok-out/corpus/corpus.bin}
mkdir -p "$OUTDIR/$name.mm"
rm -f "$OUTDIR/$name.done"
T=$B/tokcheck_$tree
$T "$gguf" vocab > "$OUTDIR/$name.vocab.log" 2>&1; echo "vocab rc=$?" >> "$OUTDIR/$name.vocab.log"
$T "$gguf" corpus "$CORPUS" "$OUTDIR/$name.mm" > "$OUTDIR/$name.corpus.log" 2>&1; echo "corpus rc=$?" >> "$OUTDIR/$name.corpus.log"
$T "$gguf" specials "$OUTDIR/$name.mm" > "$OUTDIR/$name.specials.log" 2>&1; echo "specials rc=$?" >> "$OUTDIR/$name.specials.log"
if [ "$fz" != 0 ]; then
    $T "$gguf" fuzz "$seed" "$fz" "$OUTDIR/$name.mm" "$CORPUS" > "$OUTDIR/$name.fuzz.log" 2>&1; echo "fuzz rc=$?" >> "$OUTDIR/$name.fuzz.log"
fi
touch "$OUTDIR/$name.done"
