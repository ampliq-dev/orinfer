#!/bin/bash
# Stage-2 correctness (real selection beyond 2,048 positions). Run under: GPU_RUN_GB=28 gpu-run model bash <this> [what]
set -u
cd /data/orinfer-g4p
G=${G4PF:-build/g4/g4pf}
L=/data/orinfer-giga-ref
W=${1:-all}
if [ $W = all -o $W = vs ]; then
echo "== S5 (3000 tokens) decode path vs chunk path, chunks of 2048 + 952, greedy 16"
$G vs --tokens $L/s5/tokens.i32 --chunk 2048 --gen 16 --nolall 2>&1 | grep -v "^arena\|^loaded\|^formats"
echo "== S5 decode vs chunk, chunks of 1000 (all-row logits)"
$G vs --tokens $L/s5/tokens.i32 --chunk 1000 2>&1 | grep -v "^arena\|^loaded\|^formats"
fi
if [ $W = all -o $W = vsf ]; then
echo "== S5 decode vs chunk with routing forced from the llama.cpp S5 dump, chunks of 1000"
$G vs --tokens $L/s5/tokens.i32 --force $L/s5 --chunk 1000 2>&1 | grep -v "^arena\|^loaded\|^formats"
fi
if [ $W = all -o $W = chunks ]; then
echo "== chunk-size independence at depth, S5 3000 tokens: 2048 / 300 / 1000"
$G chunks --tokens $L/s5/tokens.i32 --sizes 2048,300,1000 2>&1 | grep -v "^arena\|^loaded\|^formats"
fi
echo done
