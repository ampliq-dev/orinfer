#!/bin/bash
# Prompt checkpoints through Session: restored runs vs fresh runs (bit-identical). Run under:
#   GPU_RUN_GB=26 /data/locks/gpu-run model bash tools/g4/job_ck.sh
set -u
cd /data/orinfer-g4a
G=${G4:-build/g4/g4_full}
R=/data/orinfer-giga-ref
echo "== S2 1100 tokens: A = 733, D = 550 + tail, interval checkpoints every 256"
$G ckcheck --tokens $R/s2/tokens.i32 --a 733 --d 550 --ckpt-every 256 --gen 24 "$@" 2>&1 | grep -v "^arena\|^loaded\|^formats\|^graph"
echo "== S5 3000 tokens (positions beyond 2048 by the token path): A = 2400, D = 1500 + tail, every 512"
$G ckcheck --tokens $R/s5/tokens.i32 --a 2400 --d 1500 --ckpt-every 512 --gen 24 "$@" 2>&1 | grep -v "^arena\|^loaded\|^formats\|^graph"
echo done
