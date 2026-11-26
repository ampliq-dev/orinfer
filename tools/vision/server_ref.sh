#!/bin/bash
# llama-server (--mmproj) reference run for the vision cases: start it under a model slot, send the prompts
# (server_cmp.py), shut it down. usage: [FILE=ad|ud] tools/vision/server_ref.sh [OUTDIR [case...]]
set -e
FILE=${FILE:-ad}  # ad = Inkling-2-Mini-AD-Q4_K.gguf, ud = Inkling-2-Mini-UD-IQ4_XS.gguf
[ "$FILE" = ud ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
OUT=${1:-/data/orinfer-main-ref/vision/$FILE/server}; shift || true
MP=/data/models/mmproj-Inkling-2-Mini-Q8_0.gguf
IMG=/data/orinfer-vision-ref/img; PORT=18093
mkdir -p $OUT
setsid nohup /data/locks/gpu-run model /data/llama.cpp/build/bin/llama-server -m $M --mmproj $MP -ngl 99 -fa on \
    -c 16384 -np 1 --host 127.0.0.1 --port $PORT > $OUT/server.log 2>&1 &
SP=$!
trap 'pkill -f "llama-server -m $M --mmproj $MP" || true' EXIT
until curl -sf http://127.0.0.1:$PORT/health > /dev/null; do kill -0 $SP || { tail $OUT/server.log; exit 1; }; sleep 2; done
python3 tools/vision/server_cmp.py $PORT $OUT $IMG "$@"
