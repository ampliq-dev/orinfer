#!/bin/bash
# Chunk-split independence and restored-vs-cold identity with any chunk start (alignment 1).
# Run under: GPU_RUN_GB=26 /data/locks/gpu-run model bash tools/g4/job_split.sh BINARY
set -u
cd /data/orinfer-g4a
G=$(readlink -f ${1:-build/g4/g4_full}); R=/data/orinfer-giga-ref
echo "== split checks (S2 1,100 and S5 3,000 tokens): boundaries every S positions vs every 2048"
$G pfcheck --tokens $R/s2/tokens.i32,$R/s5/tokens.i32 --splits 1,35,301,733,1001,2047 --ctx 4096 2>&1 | grep -E "^==|chunks every|summary"
echo "== restored vs cold, odd restore points"
$G ckcheck --tokens $R/s2/tokens.i32 --a 733 --d 551 --ckpt-every 257 --gen 24 2>&1 | grep -E "^prompt|reused|identical|S rel|summary|device"
$G ckcheck --tokens $R/s5/tokens.i32 --a 2401 --d 1503 --ckpt-every 513 --gen 24 2>&1 | grep -E "^prompt|reused|identical|S rel|summary|device"
echo done
