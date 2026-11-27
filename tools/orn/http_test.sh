#!/bin/bash
# Start the orinfer HTTP server (branch gigachat4-serve, unchanged) with the ornith profile and the orn engine, run
# a few OpenAI-style requests (en / ru, reasoning on and off, streaming, multi-turn, a tool call), stop it.
# Run under: GPU_RUN_GB=25 /data/locks/gpu-run model bash tools/orn/http_test.sh [CONFIG.json]
# CONFIG: the development config (port 8094) by default, or a bundle's ornserve.json (its run_server.py is used).
# Never on a port another run is using (8092 is the comparison run's).
set -u
CFG=${1:-/data/orinfer-orn/tools/orn/serve/ornserve.json}
PORT=$(/data/venv/bin/python -I -c "import json,sys; print(json.load(open(sys.argv[1]))['port'])" $CFG)
RS=$(dirname $CFG)/run_server.py; [ -f $RS ] || RS=$(dirname $CFG)/serve/run_server.py
curl -s -m 2 http://127.0.0.1:$PORT/status.json > /dev/null && { echo "port $PORT is in use: refusing"; exit 1; }
mkdir -p /data/orinfer-orn-out/serve
avail() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
A0=$(avail)
/data/venv/bin/python $RS --config $CFG > /data/orinfer-orn-out/serve/stdout.log 2>&1 &
SP=$!
for i in $(seq 1 300); do
  curl -s -m 2 http://127.0.0.1:$PORT/status.json 2>/dev/null | grep -q '"ready"' && break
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
echo "== en, reasoning off"; req '{"model":"ornith","messages":[{"role":"user","content":"Explain in two sentences why the sky is blue."}],"max_tokens":200,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
echo "== en, reasoning off, again right away (regenerate: end-of-prompt checkpoint)"; req '{"model":"ornith","messages":[{"role":"user","content":"Explain in two sentences why the sky is blue."}],"max_tokens":200,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
echo "== ru, reasoning off"; req '{"model":"ornith","messages":[{"role":"system","content":"Ты полезный ассистент."},{"role":"user","content":"Назови три крупнейших реки России и кратко опиши каждую."}],"max_tokens":400,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
echo "== en, reasoning on (default)"; req '{"model":"ornith","messages":[{"role":"user","content":"A train leaves at 14:35 and arrives at 17:10. How long is the trip? Answer briefly."}],"max_tokens":800,"temperature":0}'
echo "== reasoning on, stream"; curl -s -N -m 300 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"ornith","messages":[{"role":"user","content":"What is 17*23? Answer with the number."}],"max_tokens":400,"temperature":0,"stream":true}' | tail -4
echo
echo "== multi-turn"; req '{"model":"ornith","messages":[{"role":"user","content":"My name is Anna. Remember it."},{"role":"assistant","content":"Nice to meet you, Anna! I will remember your name."},{"role":"user","content":"What is my name?"}],"max_tokens":60,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
echo "== tool call"; req '{"model":"ornith","messages":[{"role":"user","content":"What is the weather in Paris right now?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}],"max_tokens":300,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
echo "== sampled (model card defaults)"; req '{"model":"ornith","messages":[{"role":"user","content":"Write a haiku about the sea."}],"max_tokens":100,"seed":3,"chat_template_kwargs":{"enable_thinking":false}}'
echo "== image (must be refused cleanly)"; req '{"model":"ornith","messages":[{"role":"user","content":[{"type":"text","text":"What is in this image?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}}]}],"max_tokens":20}'
echo "== after the image request, still serving"; req '{"model":"ornith","messages":[{"role":"user","content":"Say OK."}],"max_tokens":10,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
echo "== tool result turn"; req '{"model":"ornith","messages":[{"role":"user","content":"What is the weather in Paris right now?"},{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"{\"temp_c\":14,\"sky\":\"cloudy\"}"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"max_tokens":200,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
echo "== 8,969-token needle prompt (chunk path)"
/data/venv/bin/python -I -c "import json,sys; print(json.dumps({'model':'ornith','messages':[{'role':'user','content':open(sys.argv[1]).read()}],'max_tokens':200,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}))" /data/orinfer-orn-out/pf/p9k.txt > /tmp/orn_needle_req.json
curl -s -m 600 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d @/tmp/orn_needle_req.json; echo
rm -f /tmp/orn_needle_req.json
echo "== status"; curl -s -m 10 http://127.0.0.1:$PORT/status.json | head -c 1500; echo
A2=$(avail)
echo "MemAvailable drop at the end: $((A0 - A2)) MiB"
kill $SP; sleep 3; kill -9 $SP 2>/dev/null; [ -n "$EP" ] && kill $EP 2>/dev/null
for i in $(seq 1 60); do [ -n "$EP" ] && kill -0 $EP 2>/dev/null || break; sleep 1; done; [ -n "$EP" ] && kill -0 $EP 2>/dev/null && echo "WARNING: engine still running after 60 s"
EL=$(/data/venv/bin/python -I -c "import json,sys; print(json.load(open(sys.argv[1]))['engine_log'])" $CFG)
tail -20 $EL
