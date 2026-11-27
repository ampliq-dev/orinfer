#!/bin/bash
# Chunk-split identity with odd / prime chunk lengths and odd starting positions, at depth 0 and beyond 2,048, plus
# FP64 (routing forced) for an aligned and a misaligned split. Run under: GPU_RUN_GB=26 gpu-run model bash <this> [OLD]
#   OLD = a second binary (e.g. the b37ca51 build) to reproduce the alignment defect first.
set -u
cd /data/orinfer-g4p
G=${G4PF:-build/g4/g4pf}
OLD=${1:-}
O=/data/orinfer-g4p-out/split; mkdir -p $O
R140=/data/orinfer-gref-out/s1; L=/data/orinfer-giga-ref
F="grep -E ^chunks"
if [ -n "$OLD" ]; then
  echo "== OLD ($OLD): FP64 s140 forced, one chunk vs first 37 then chunks of 35"
  $OLD run --rope f64 --tokens $R140/../tok/s1.i32 --force $R140 --chunk 140 --logits $O/old_140_one.logits 2>&1 | tail -1
  $OLD run --rope f64 --tokens $R140/../tok/s1.i32 --force $R140 --first 37 --chunk 35 --logits $O/old_140_mis.logits 2>&1 | tail -1
  echo "== OLD: S2 splits"
  $OLD chunks --tokens $L/s2/tokens.i32 --sizes 1100,35,301,733,1,37/301 2>&1 | $F
fi
echo "== NEW ($G): unit (row invariance of the multi-token kernels)"
$G unit 2>&1 | tail -1
echo "== NEW: FP64 s140 forced, one chunk vs first 37 then chunks of 35"
$G run --rope f64 --tokens $R140/../tok/s1.i32 --force $R140 --chunk 140 --logits $O/new_140_one.logits 2>&1 | tail -1
$G run --rope f64 --tokens $R140/../tok/s1.i32 --force $R140 --first 37 --chunk 35 --logits $O/new_140_mis.logits 2>&1 | tail -1
echo "== NEW: S2 (1,100 tokens, depth 0) splits: one chunk vs 35, 301, 733, 1, 37+301s, 4, 13+97s"
$G chunks --tokens $L/s2/tokens.i32 --sizes 1100,35,301,733,1,37/301,4,13/97 2>&1 | $F
echo "== NEW: S5 (3,000 tokens, crosses 2,048) splits: 2048+952 vs 35, 301, 733, 1001+1000s, 2047+301s, 37/2048"
$G chunks --tokens $L/s5/tokens.i32 --sizes 2048,35,301,733,1001/1000,2047/301,37/2048 2>&1 | $F
echo done
