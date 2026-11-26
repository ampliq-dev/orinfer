#!/bin/bash
# prefill sweep, one process per (env setting, token source): run under ONE gpu-run bench per call
#   tools/pp_sweep.sh {ud|ad} "SIZES" "ENV1;ENV2;..." [binary]     e.g.  tools/pp_sweep.sh ud 39,256 "ORINFER_PF_BNX=16;ORINFER_PF_BNX=32"
cd "$(dirname "$0")/.."
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
B=${4:-./build/orinfer}
IFS=';' read -ra CFG <<< "${3:-NONE=1}"
for c in "${CFG[@]}"; do
    for src in rand text; do
        TX=""; [ $src = text ] && TX="--text /data/orinfer-prefill-ref/text.i32"
        env $c $B $M bench --pp $2 --reps ${REPS:-2} $TX 2>&1 | grep -E "^pp|rror" | sed "s/^/[$c $src] /"
    done
done
