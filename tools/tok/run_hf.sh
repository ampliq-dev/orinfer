#!/bin/bash
# run_hf.sh — llama.cpp (native dump; "inkpub" = native with publisher_split, shown in the "llama.cpp" column) vs the publisher's tokenizer.json (and tiktoken for Inkling) on the corpus.
#   GPU_RUN_GB=2 /data/locks/gpu-run mem tools/tok/run_hf.sh
set -u
B=${B:-/data/orinfer-tok-out/build}
R=${R:-/data/orinfer-tok-out/results}
C=${CORPUS:-/data/orinfer-tok-out/corpus/corpus.bin}
PY=/data/venv/bin/python
cd "$(dirname "$0")/../.."
rm -f "$R/hf.done"
if [ $# -ge 3 ]; then  # one model: run_hf.sh <name> <gguf> <tokenizer.json> [--tiktoken FILE]
    name=$1; gguf=$2; json=$3; shift 3
    $B/tokdemo "$gguf" dump "$C" "$R/$name.11.ids" 1 1
    $B/tokdemo "$gguf" dump "$C" "$R/$name.00.ids" 0 0
    $PY -B -I tools/tok/hf_compare.py --json "$json" --records "$C" --ids11 "$R/$name.11.ids" --ids00 "$R/$name.00.ids" "$@" \
        --report "$R/$name.hf.txt" > "$R/$name.hf.log" 2>&1
    echo "rc=$?" >> "$R/$name.hf.log"
    touch "$R/$name.hf.done"
    exit 0
fi
M=/data/models
for m in "ink $M/Inkling-2-Mini-AD-Q4_K.gguf $M/inkling2-mini-orig/tokenizer.json --tiktoken $M/inkling2-mini-orig/tiktoken/tokenizer.model" \
         "giga $M/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf $M/gigachat4-fp8/tokenizer.json"; do
    set -- $m
    name=$1; gguf=$2; json=$3; shift 3
    $B/tokdemo "$gguf" dump "$C" "$R/$name.11.ids" 1 1
    $B/tokdemo "$gguf" dump "$C" "$R/$name.00.ids" 0 0
    $PY -B -I tools/tok/hf_compare.py --json "$json" --records "$C" --ids11 "$R/$name.11.ids" --ids00 "$R/$name.00.ids" "$@" \
        --report "$R/$name.hf.txt" > "$R/$name.hf.log" 2>&1
    echo "rc=$?" >> "$R/$name.hf.log"
done
# Inkling with LoadOptions::publisher_split (cased o200k splitter) against the same references
gguf=$M/Inkling-2-Mini-AD-Q4_K.gguf
OTOK_PUBLISHER_SPLIT=1 $B/tokdemo "$gguf" dump "$C" "$R/inkpub.11.ids" 1 1
OTOK_PUBLISHER_SPLIT=1 $B/tokdemo "$gguf" dump "$C" "$R/inkpub.00.ids" 0 0
$PY -B -I tools/tok/hf_compare.py --json $M/inkling2-mini-orig/tokenizer.json --records "$C" --ids11 "$R/inkpub.11.ids" \
    --ids00 "$R/inkpub.00.ids" --tiktoken $M/inkling2-mini-orig/tiktoken/tokenizer.model --report "$R/inkpub.hf.txt" > "$R/inkpub.hf.log" 2>&1
touch "$R/hf.done"
