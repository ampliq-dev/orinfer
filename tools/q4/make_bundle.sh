#!/bin/bash
# Freeze a Qwen4 server bundle: engine binary (branch qwen4, built), a copy of the HTTP server (branch gigachat4-serve)
# with the qwen4 profile, the draft head's rank file and the config (port 8105, speculation "auto", per request "off";
# vision on: the mmproj next to the model, images as base64 data URLs in the chat endpoints).
#   usage (from /data/orinfer-qwen4): bash tools/q4/make_bundle.sh [PORT [TAG]]
# Start: python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json
set -eu
cd /data/orinfer-qwen4
PORT=${1:-8105}; TAG=${2:-q4}
MODEL=/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
MMPROJ=/data/models/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-BF16.gguf
REV=$(git rev-parse --short HEAD)
[ -z "$(git status --short --untracked-files=no -- engine/qwen4 tools/q4)" ] || { echo "engine/qwen4 or tools/q4 not clean: commit first"; exit 1; }
[ build/q4/q4 -nt engine/qwen4/q4.cu ] || { echo "build/q4/q4 older than q4.cu: build first"; exit 1; }
GS=/data/orinfer-gserve
B=/data/orinfer-qwen4-out/bundles/$REV-$TAG
[ -e $B ] && { echo "$B exists"; exit 1; }
mkdir -p $B
cp build/q4/q4 $B/q4
cp /data/orinfer-qwen4-out/soft_rank.i32 $B/soft_rank.i32
rsync -a --exclude __pycache__ --exclude tests $GS/serve/ $B/serve/
cp tools/q4/serve/qwen4.py tools/q4/serve/Qwen4.jinja tools/q4/serve/run_server.py tools/q4/serve/q4concurrent.py $B/serve/
echo "qwen4 $REV" > $B/engine.rev
echo "gigachat4-serve $(git -C $GS rev-parse --short HEAD)" > $B/gserve.rev
python3 - "$B" "$PORT" "$MODEL" "$MMPROJ" <<'PY'
import json, sys
b, port, model, mmproj = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
c = json.load(open("/data/orinfer-qwen4/tools/q4/serve/q4serve.json"))
c["_doc"] = f"Qwen4-35B-A3B bundle {b} (speculation auto|off per request): python3 {b}/serve/run_server.py --config {b}/q4serve.json"
c["engine"] = f"{b}/q4"
for m in c["models"].values():
    m["engine"] = f"{b}/q4"; m["path"] = model; m["speculation"] = "auto"; m["mmproj"] = mmproj
    m["engine_args"] = ["--ctx", "32768", "--dh-rank", f"{b}/soft_rank.i32"]
c["speculation"] = "auto"
c["port"] = port
c["log"] = f"{b}/server.log"; c["engine_log"] = f"{b}/engine.log"
json.dump(c, open(f"{b}/q4serve.json", "w"), indent=2)
PY
echo "$B"
