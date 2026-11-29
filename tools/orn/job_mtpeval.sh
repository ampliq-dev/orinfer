#!/bin/bash
# Offline MTP acceptance (orn mtpeval) on the task prompts. Run under
#   bash tools/orn/job_mtpeval.sh TAG [mtpeval options]
set -u
cd /data/orinfer-orns
T=$1; shift
O=/data/orinfer-orns-out/mtpeval
mkdir -p $O
build/orn/orn mtpeval --prompts tools/orn/spec_prompts.txt --out $O/$T.jsonl "$@" 2>&1 | grep -v "^load\|tensors\|^arena\|^formats" | tee $O/$T.log
