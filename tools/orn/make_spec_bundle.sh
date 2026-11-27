#!/bin/bash
# Freeze a speculative-decoding bundle: engine binary (ornith-spec), a copy of the HTTP server (branch gigachat4-serve)
# with the ornith profile, the draft head's rank file, config (speculation "auto"), the task prompts and bench_client.py.
#   usage (from /data/orinfer-orns): bash tools/orn/make_spec_bundle.sh PORT MODEL.gguf TAG GB
set -eu
cd /data/orinfer-orns
PORT=$1; MODEL=$2; TAG=$3; GB=$4
REV=$(git rev-parse --short HEAD)
[ -z "$(git status --short --untracked-files=no)" ] || { echo "worktree not clean: commit first"; exit 1; }
GS=/data/orinfer-gserve
B=/data/orinfer-orns-out/bundles/$REV-$TAG
[ -e $B ] && { echo "$B exists"; exit 1; }
mkdir -p $B/prompts
cp build/orn/orn $B/orn
cp /data/orinfer-orns-out/vocab/soft_rank.i32 $B/soft_rank.i32
rsync -a --exclude __pycache__ --exclude tests $GS/serve/ $B/serve/
cp tools/orn/serve/ornith.py tools/orn/serve/Ornith-1.5.jinja tools/orn/serve/run_server.py $B/serve/
cp tools/orn/bench_client.py $B/bench_client.py
python3 - "$B/prompts" <<'PY'
import sys
out, name, buf = sys.argv[1], None, []
def flush():
    if name: open(f"{out}/{name}.txt", "w").write("".join(buf).strip() + "\n")
for line in open("tools/orn/spec_prompts.txt", encoding="utf-8"):
    if line.startswith("=== "): flush(); name = line[4:].split()[0]; buf = []
    else: buf.append(line)
flush()
PY
echo "ornith-spec $REV" > $B/engine.rev
echo "gigachat4-serve $(git -C $GS rev-parse --short HEAD)" > $B/gserve.rev
python3 - "$B" "$PORT" "$MODEL" <<'PY'
import json, sys
b, port, model = sys.argv[1], int(sys.argv[2]), sys.argv[3]
c = json.load(open("/data/orinfer-orns/tools/orn/serve/ornserve.json"))
c["_doc"] = f"Ornith-1.5 bundle {b} (speculation auto|off per request): python3 {b}/serve/run_server.py --config {b}/ornserve.json"
c["engine"] = f"{b}/orn"
for m in c["models"].values():
    m["engine"] = f"{b}/orn"; m["path"] = model; m["speculation"] = "auto"
    m["engine_args"] = ["--ctx", "32768", "--dh-rank", f"{b}/soft_rank.i32"]
c["speculation"] = "auto"
c["port"] = port
c["log"] = f"{b}/server.log"; c["engine_log"] = f"{b}/engine.log"
json.dump(c, open(f"{b}/ornserve.json", "w"), indent=2)
PY
echo "$B"
