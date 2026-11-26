#!/bin/bash
# gate cost table of one weights file at the CM_DEPTH columns (real prefill up to 32,768, fill_depth beyond):
#   /data/locks/gpu-run bench tools/scal_deep.sh {ud|ad} [binary]  -> /data/orinfer-deep-ref/scal_<file>.txt
cd "$(dirname "$0")/.."
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
B=${2:-./build/orinfer}
tools/guard.sh 24 timing || exit 3
$B $M scal --text /data/orinfer-ref/s3/tokens.i32 --fill 32768 > /data/orinfer-deep-ref/scal_$1.txt 2>&1
grep -A20 "// depths" /data/orinfer-deep-ref/scal_$1.txt
