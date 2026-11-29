#!/bin/bash
# Optional shared-machine hook: set GPU_RUN to a wrapper that takes (mode, command...) and serialises
# model loads (GPU_RUN_GB is passed through for wrappers that use it); empty = run the command directly.
GR_WRAP=${GPU_RUN:-}
gr() { _gr_mode=$1; shift; if [ -n "$GR_WRAP" ]; then "$GR_WRAP" "$_gr_mode" "$@"; else "$@"; fi; }
# Freeze a bundle for the comparison run: engine binary, a copy of the HTTP server (branch gigachat4-serve) with the
# ornith profile added, config, README.
#   usage (from /data/orinfer-orn): bash tools/orn/make_bundle.sh PORT MODEL.gguf TAG GB NOTES.txt
#   PORT: server port; MODEL: GGUF path; TAG: bundle directory suffix (bundles/<rev>-<TAG>); GB: memory to declare to
#   NOTES.txt: the README's paragraph on this file (accuracy, speed, memory).
set -eu
cd /data/orinfer-orn
PORT=$1; MODEL=$2; TAG=$3; GB=$4; NOTES=$5
REV=$(git rev-parse --short HEAD)
[ -z "$(git status --short --untracked-files=no)" ] || { echo "worktree not clean: commit first"; exit 1; }
GS=/data/orinfer-gserve
B=/data/orinfer-orn-out/bundles/$REV-$TAG
[ -e $B ] && { echo "$B exists"; exit 1; }
mkdir -p $B
cp build/orn/orn $B/orn
rsync -a --exclude __pycache__ --exclude tests $GS/serve/ $B/serve/
cp tools/orn/serve/ornith.py tools/orn/serve/Ornith-1.5.jinja tools/orn/serve/run_server.py $B/serve/
echo "ornith-decode $REV" > $B/engine.rev
echo "gigachat4-serve $(git -C $GS rev-parse --short HEAD)" > $B/gserve.rev
/data/venv/bin/python -I - "$B" "$PORT" "$MODEL" <<'PY'
import json, sys
b, port, model = sys.argv[1], int(sys.argv[2]), sys.argv[3]
c = json.load(open("/data/orinfer-orn/tools/orn/serve/ornserve.json"))
c["_doc"] = f"Ornith-1.5 bundle {b}: python3 {b}/serve/run_server.py --config {b}/ornserve.json"
c["engine"] = f"{b}/orn"
for m in c["models"].values():
    m["engine"] = f"{b}/orn"; m["path"] = model
c["port"] = port
c["log"] = f"{b}/server.log"; c["engine_log"] = f"{b}/engine.log"
json.dump(c, open(f"{b}/ornserve.json", "w"), indent=2)
PY
cat > $B/README.txt <<EOT
Ornith-1.5-35B-A3B bundle: engine ornith-decode $REV, HTTP server $(cat $B/gserve.rev) (frozen copies here)
Weights: $MODEL
Port $PORT, ctx 32768.

Start (declare $GB GB):
  GPU_RUN_GB=$GB gr model python3 $B/serve/run_server.py --config $B/ornserve.json
  (server.py options pass through, e.g. --host 127.0.0.1)

run_server.py registers the "ornith" profile (serve/ornith.py) in profiles.PROFILES and runs the unchanged
server.py. Profile: publisher's chat template (serve/Ornith-1.5.jinja), reasoning switch
chat_template_kwargs.enable_thinking (default on; reasoning_effort "none" = off), Qwen3-XML tool calls
(<tool_call><function=..><parameter=..>), stop id 248046 (<|im_end|>), text only (image parts get a 400),
sampling defaults temperature 0.6, top_p 0.95, top_k 20 (model card).

$(cat $NOTES)

Numbers and verification: /data/orinfer-orn/engine/ornith/STATUS.md (at $REV: git -C /data/orinfer-orn show $REV:engine/ornith/STATUS.md)
EOT
echo "bundle $B"; ls $B
