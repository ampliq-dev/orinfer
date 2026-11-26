#!/bin/bash
# speculative vs plain decode speed at one depth through the server (serve/tests/bench_deep.py), one exclusive hold:
#   /data/locks/gpu-run bench tools/deep_e2e.sh {ud|ad} TOKENS TAG [extra bench_deep args]   (logs: $OUT, default /data/orinfer-deep-ref)
# memory: model ~16 GB + 52 KB per context position (engine 32 KB + DFlash2 drafter 20 KB; DSpark as drafter: 12 KB) + ~2 GB
cd "$(dirname "$0")/.."
W=$1; D=$2; TAG=$3; shift 3
NEED=$(( 18 + (D + 2048) * 52 / 1000000 ))
ALONE=1 tools/guard.sh $NEED timing || exit 3
export WD_STOP=/tmp/wd_stop_deep_e2e_$$; tools/watchdog.sh $PWD/build/orinfer 3600 & WD=$!
/data/venv/bin/python serve/tests/bench_deep.py --weights $W --tokens $D --engine $PWD/build/orinfer --out ${OUT:=/data/orinfer-deep-ref}/e2e_$TAG.json "$@" 2>&1 | grep -v "^\s*$" | tee $OUT/e2e_$TAG.log
touch $WD_STOP; wait $WD
echo "service requests during the run:"; awk -v t0="$(date -d "-$SECONDS sec" "+%Y-%m-%d %H:%M:%S")" '$1" "$2 >= t0' /data/orinfer-main/logs/server.log | grep -c " ok " || true
