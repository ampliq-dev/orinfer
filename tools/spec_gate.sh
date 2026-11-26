#!/bin/bash
# gate A/B under ONE exclusive hold: /data/locks/gpu-run bench tools/spec_gate.sh {ud|ad} "ENV1;ENV2;..." [configs] [modes]
cd "$(dirname "$0")/.."   # the repo this script belongs to
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
IFS=";" read -ra SETS <<< "$2"
for S in "${SETS[@]}"; do
  env $S ./build/orinfer $M seval --prompts code,essay,facts --modes ${4:-greedy} --configs ${3:-off,auto} --n 256 --tag "[$S]" 2>&1 | grep -E "greedy|t1 " | grep -v identity
done
