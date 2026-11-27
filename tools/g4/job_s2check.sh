#!/bin/bash
# Prompt path with the chunk path at any depth (prefill stage 2), full pipeline and HTTP.
# Run under: GPU_RUN_GB=27 /data/locks/gpu-run model bash tools/g4/job_s2check.sh BINARY
set -u
cd /data/orinfer-g4a
G=${1:-build/g4/g4_full}
R=/data/orinfer-giga-ref; C=$R/chat; P=/data/orinfer-g4a-out/pf
F="grep -v ^arena\|^loaded\|^formats\|^graph"
echo "== pfcheck: token path vs chunk path (graded sequences, chat prompts)"
$G pfcheck --tokens $R/s2/tokens.i32,$R/s5/tokens.i32 --chat $C/en_reason.prompt.txt,$C/ru_noreason.prompt.txt,$C/tool_call.prompt.txt --gen 32 --split 700 --show --ctx 4096 2>&1 | $F
$G pfcheck --chat-user $P/long_en.txt,$P/long_3k.txt --think --gen 48 --split 700 --show --ctx 4096 2>&1 | $F
echo "== ckcheck at depth"
$G ckcheck --tokens $R/s5/tokens.i32 --a 2400 --d 1500 --ckpt-every 512 --gen 24 2>&1 | $F
$G ckcheck --tokens $R/s2/tokens.i32 --a 733 --d 550 --ckpt-every 256 --gen 24 2>&1 | $F
echo "== HTTP"
CFG=/data/orinfer-g4a-out/serve/g4serve_test.json
python3 - "$CFG" "$(readlink -f $G)" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["engine"] = c["models"]["gigachat4"]["engine"] = sys.argv[2]; json.dump(c, open(sys.argv[1], "w"), indent=1)
PY
LOG=/data/orinfer-g4a-out/serve/server.log; : > $LOG
python3 /data/orinfer-gserve/serve/server.py --config $CFG > /data/orinfer-g4a-out/serve/stdout.log 2>&1 &
SP=$!
for i in $(seq 1 300); do grep -q "ready" $LOG 2>/dev/null && curl -s -m 2 http://127.0.0.1:8093/v1/models > /dev/null 2>&1 && break; sleep 1; done
EP=$(pgrep -P $SP | head -1); echo "server $SP engine ${EP:-?}"; grep -E "VmRSS" /proc/$EP/status
python3 tools/g4/http_chat.py 8093
python3 tools/g4/http_long.py 8093 $P/long_3k.txt:think:1500 $P/long_big.txt:think:2000 $P/long_big.txt:nothink:400
grep -E "VmRSS|VmHWM" /proc/$EP/status
kill $SP; sleep 3; kill -9 $SP 2>/dev/null; kill $EP 2>/dev/null; sleep 1; kill -9 $EP 2>/dev/null
echo done
