#!/bin/bash
# The speculative-decoding table, one weights file and sampling mode per exclusive hold:
#   /data/locks/gpu-run bench tools/spec_bench.sh {ud|ad} {greedy|t1} [configs]
# ninfer-all eval prompts (orinfer/tools/ninfer_all/spec_eval.sh), 256 new tokens, effort 0.0 (= ninfer-all CLI default).
cd /data/orinfer-spec
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
./build/orinfer $M seval --prompts code,essay,facts --modes $2 --configs ${3:-off,1,2,3,auto} --n 256 --tag $1 2>&1 | grep -E "calibration| $2 |identity"
