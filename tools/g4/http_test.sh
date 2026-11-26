#!/bin/bash
# Start the orinfer HTTP server (branch gigachat4-serve) with the g4 engine, run a few OpenAI-style requests, stop it.
# Run under: GPU_RUN_GB=27 /data/locks/gpu-run model bash <this>
set -u
CFG=/data/orinfer-g4a-out/serve/g4serve.json
PORT=8091
avail() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
A0=$(avail)
python3 /data/orinfer-gserve/serve/server.py --config $CFG > /data/orinfer-g4a-out/serve/stdout.log 2>&1 &
SP=$!
for i in $(seq 1 300); do
  curl -s -m 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 && grep -q '"ready"\|ready' /data/orinfer-g4a-out/serve/server.log 2>/dev/null && break
  sleep 1
done
sleep 2
A1=$(avail)
EP=$(pgrep -P $SP | head -1)
echo "server pid $SP, engine pid ${EP:-?}; MemAvailable drop after load: $((A0 - A1)) MiB"
[ -n "$EP" ] && grep -E "VmRSS|VmHWM" /proc/$EP/status
req() {
  curl -s -m 300 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$1"
  echo
}
echo "== en"; req '{"model":"gigachat4","messages":[{"role":"user","content":"Explain in two sentences why the sky is blue."}],"max_tokens":200,"temperature":0}'
echo "== ru"; req '{"model":"gigachat4","messages":[{"role":"user","content":"Почему небо голубое? Ответь в двух предложениях."}],"max_tokens":200,"temperature":0}'
echo "== reasoning on, stream"; curl -s -N -m 300 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gigachat4","messages":[{"role":"user","content":"What is 17*23? Answer with the number."}],"max_tokens":300,"temperature":0,"stream":true,"chat_template_kwargs":{"enable_thinking":true}}' | tail -5
echo
echo "== multi-turn (reuse)"; req '{"model":"gigachat4","messages":[{"role":"user","content":"Name a prime number above 100."},{"role":"assistant","content":"101"},{"role":"user","content":"And the next one?"}],"max_tokens":50,"temperature":0}'
echo "== status"; curl -s -m 10 http://127.0.0.1:$PORT/status.json | head -c 1500; echo
A2=$(avail)
echo "MemAvailable drop at the end: $((A0 - A2)) MiB"
kill $SP; sleep 3; kill -9 $SP 2>/dev/null; [ -n "$EP" ] && kill $EP 2>/dev/null
tail -20 /data/orinfer-g4a-out/serve/engine.log
