#!/bin/bash
# Stage-1 correctness of the chunk path (shallow contexts). Run under: GPU_RUN_GB=28 gpu-run model bash <this> [what]
set -u
cd /data/orinfer-g4p
G=${G4PF:-build/g4/g4pf}
O=/data/orinfer-g4p-out/s1
U=/data/orinfer-gref-out/unit/s1
R140=/data/orinfer-gref-out/s1
L=/data/orinfer-giga-ref
mkdir -p $O
W=${1:-all}
if [ $W = all -o $W = vs ]; then
echo "== S2 (1100 tokens) decode path vs chunk path, chunks of 550, greedy 16 (hf32)"
$G vs --tokens $L/s2/tokens.i32 --chunk 550 --gen 16 --out $O/s2_550 2>&1 | grep -v "^arena\|^loaded\|^formats"
fi
if [ $W = all -o $W = vsf ]; then
echo "== S2 decode vs chunk with routing forced from the llama.cpp S2 dump (both paths), chunks of 550"
$G vs --tokens $L/s2/tokens.i32 --force $L/s2 --chunk 550 2>&1 | grep -v "^arena\|^loaded\|^formats"
fi
if [ $W = all -o $W = fp64 ]; then
echo "== FP64 unit s1 forced (rope f64), one chunk of 24: all-row logits + dumps"
$G run --rope f64 --tokens $U/tokens.i32 --force $U --chunk 24 --logits $O/s1_forced.logits --dump $O/s1_forced 2>&1 | tail -2
echo "== FP64 s140 forced (rope f64), one chunk"
$G run --rope f64 --tokens $R140/../tok/s1.i32 --force $R140 --chunk 140 --logits $O/s140_forced.logits 2>&1 | tail -1
fi
if [ $W = all -o $W = chunks ]; then
echo "== chunk-size independence, S2 1100 tokens: 1100 / 300 / 550 / 1"
$G chunks --tokens $L/s2/tokens.i32 --sizes 1100,300,550,1 2>&1 | grep -v "^arena\|^loaded\|^formats"
fi
if [ $W = all -o $W = gdnab ]; then
echo "== GDN chunk kernels vs gdn_enqueue_rows (S2 1100 tokens, chunks of 550)"
$G gdnab --tokens $L/s2/tokens.i32 --chunk 550 2>&1 | grep -v "^arena\|^loaded\|^formats"
fi
echo done
