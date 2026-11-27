#!/bin/bash
# 4-bit regression of a new binary G against the logits of the previous one (s1 prompt, graph mode), per attention
# kernel:  G=build/orn-dev/orn GPU_RUN_GB=24 gpu-run model bash tools/orn/job_regress.sh
cd /data/orinfer-orn
G=${G:-build/orn/orn}; O=/data/orinfer-orn-out/regress; mkdir -p $O
TK=/data/orinfer-ornith-ref/dumps/s1.i32
for v in 1 2; do
  $G run --att $v --tokens $TK --logits $O/att$v.logits 2>&1 | grep -E "tokens in|formats"
done
cmp $O/att1.logits /data/orinfer-orn-out/s1/g1.logits && echo "att 1: new binary == previous binary (bit-identical logits)"
cmp $O/att2.logits /data/orinfer-orn-out/s1_att2/g1.logits && echo "att 2: new binary == previous binary (bit-identical logits)"
echo done
