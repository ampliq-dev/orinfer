#!/bin/bash
# Start the HTTP server with the g4 engine, run tools/g4/http_chat.py, stop it.
# Run under: GPU_RUN_GB=27 /data/locks/gpu-run model bash <this> [config]
set -u
CFG=${1:-/data/orinfer-g4a-out/serve/g4serve.json}
PORT=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[\"port\"])" $CFG)
LOG=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[\"log\"])" $CFG)
: > $LOG
python3 /data/orinfer-gserve/serve/server.py --config $CFG > $(dirname $LOG)/stdout.log 2>&1 &
SP=$!
for i in $(seq 1 300); do grep -q "ready" $LOG 2>/dev/null && curl -s -m 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 && break; sleep 1; done
sleep 1
EP=$(pgrep -P $SP | head -1); echo "server $SP engine ${EP:-?}"; [ -n "$EP" ] && grep -E "VmRSS|VmHWM" /proc/$EP/status
P=/data/orinfer-g4a-out/pf
python3 /data/orinfer-g4a/tools/g4/http_chat.py $PORT $P/long_ru.txt $P/long_en.txt
[ -n "$EP" ] && grep -E "VmRSS|VmHWM" /proc/$EP/status
kill $SP; sleep 3; kill -9 $SP 2>/dev/null; [ -n "$EP" ] && kill $EP 2>/dev/null; sleep 1; [ -n "$EP" ] && kill -9 $EP 2>/dev/null
grep -E "serve|session|prefill" $(dirname $LOG)/engine.log | tail -5
