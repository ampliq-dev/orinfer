#!/bin/bash
# gate cost table of one weights file at the CM_DEPTH columns (real prefill up to 32,768, fill_depth beyond):
#   /data/locks/gpu-run bench tools/scal_deep.sh {ud|ad} [binary]  -> $OUT/scal_<file>$TAG.txt (OUT default /data/orinfer-deep-ref)
#   DEPTHS=d1,d2,... (default: all CM_DEPTH columns, i.e. a 131,072-position context), SCAL_ARGS="--drafter2 none" etc.
cd "$(dirname "$0")/.."
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
B=${2:-./build/orinfer}
ALONE=1 tools/guard.sh ${NEED:-23} timing || exit 3
export WD_STOP=/tmp/wd_stop_scal_$$; tools/watchdog.sh $(readlink -f $B) 3600 & WD=$!
$B $M scal --text /data/orinfer-ref/s3/tokens.i32 --fill 32768 ${SCAL_ARGS} ${DEPTHS:+--depths $DEPTHS} > ${OUT:=/data/orinfer-deep-ref}/scal_$1${TAG}.txt 2>&1
touch $WD_STOP; wait $WD
grep -A20 "// depths" $OUT/scal_$1${TAG}.txt
