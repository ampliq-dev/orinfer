#!/bin/bash
# One model-slot job: S5 selections with routing forced, a 30k-token
# prompt with 400 generated tokens through gen, cancel during a long prefill through HTTP (port 8093).
# Run under: GPU_RUN_GB=27 /data/locks/gpu-run model bash tools/g4/job_depth.sh BINARY
set -u
cd /data/orinfer-g4a
G=$(readlink -f ${1:-build/g4/g4_full})
O=/data/orinfer-g4a-out; D=$O/depth; F=$O/full; mkdir -p $D
R=/data/orinfer-gref-out/s2_512; T=/data/orinfer-giga-ref/s2/tokens.i32; U=/data/orinfer-gref-out/unit/s1; L=/data/orinfer-giga-ref
echo "== S5 3000 tokens, decode path, routing forced from llama.cpp S5: selections (eager)"
$G run --tokens $L/s5/tokens.i32 --max-ctx 4096 --force $L/s5 --dump $D/s5f --dump-names sel 2>&1 | grep -E "tokens in|dumps|forced"
echo "== 30,030-token prompt + 400 tokens (gen, reasoning on)"
$G gen --prompt-file $O/pf/long_big.txt --think -n 400 --ctx 32768 > $D/gen30k.txt 2> $D/gen30k.err
grep -E "prompt|tok/s|VmHWM" $D/gen30k.err | tail -4; head -c 1500 $D/gen30k.txt; echo
echo "== cancel during a long prefill (HTTP, port 8093)"
CFG=$O/serve/g4serve_8093.json
python3 - $CFG $G <<'PY'
import json, sys
c = json.load(open("/data/orinfer-g4a-out/serve/g4serve.json"))
c["engine"] = c["models"]["gigachat4"]["engine"] = sys.argv[2]; c["port"] = 8093
c["log"] = "/data/orinfer-g4a-out/serve/t8093_server.log"; c["engine_log"] = "/data/orinfer-g4a-out/serve/t8093_engine.log"
json.dump(c, open(sys.argv[1], "w"), indent=1)
PY
LOG=$O/serve/t8093_server.log; : > $LOG
if ss -ltn | grep -q ":8093 "; then echo "port 8093 busy"; else
python3 /data/orinfer-gserve/serve/server.py --config $CFG > $O/serve/t8093_stdout.log 2>&1 &
SP=$!
for i in $(seq 1 300); do grep -q ready $LOG 2>/dev/null && curl -s -m 2 http://127.0.0.1:8093/v1/models > /dev/null 2>&1 && break; sleep 1; done
EP=$(pgrep -P $SP | head -1); echo "server $SP engine $EP"
python3 tools/g4/http_cancel.py 8093 $O/pf/long_big.txt $D/gen30k.txt
grep -E "VmRSS|VmHWM" /proc/$EP/status
kill $SP; sleep 3; kill -9 $SP 2>/dev/null; kill $EP 2>/dev/null; sleep 1; kill -9 $EP 2>/dev/null
grep -iE "cancel|session" $O/serve/t8093_engine.log | tail -3
fi
echo done
