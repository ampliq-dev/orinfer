#!/bin/bash
# Regression after a speed change: FP64 forced logits, S2 forced vs decode, chunk-size identity (S5, crosses 2048).
# Run under: GPU_RUN_GB=26 gpu-run model bash <this>
set -u
cd /data/orinfer-g4p
G=${G4PF:-build/g4/g4pf}
O=/data/orinfer-g4p-out/quick; mkdir -p $O
U=/data/orinfer-gref-out/unit/s1; R140=/data/orinfer-gref-out/s1; L=/data/orinfer-giga-ref
$G run --rope f64 --tokens $R140/../tok/s1.i32 --force $R140 --chunk 140 --logits $O/s140_forced.logits 2>&1 | tail -1
$G run --rope f64 --tokens $U/tokens.i32 --force $U --chunk 24 --logits $O/s1_forced.logits --dump $O/s1_forced 2>&1 | tail -1
echo "== S2 forced vs decode, chunks of 550"
$G vs --tokens $L/s2/tokens.i32 --force $L/s2 --chunk 550 2>&1 | grep -E "^all positions|^last row|^chunk vs"
echo "== chunk-size independence S5: 2048 / 300 / 1000"
$G chunks --tokens $L/s5/tokens.i32 --sizes 2048,300,1000 2>&1 | grep -E "^chunks"
echo done
