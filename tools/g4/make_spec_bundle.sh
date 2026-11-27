#!/bin/bash
# New speculative bundle from the committed worktree: make_spec_bundle.sh PORT MODEL TAG  (build/g4/g4_full must be
# built from HEAD). Server, client and config layout are taken from the previous bundle FROM (default 006cc9f-q4).
set -eu
cd /data/orinfer-g4s
PORT=$1; MODEL=$2; TAG=$3; FROM=${4:-/data/orinfer-g4s-out/bundles/006cc9f-q4}
REV=$(git rev-parse --short HEAD)
[ -z "$(git status --short --untracked-files=no)" ] || { echo "worktree not clean: commit first"; exit 1; }
B=/data/orinfer-g4s-out/bundles/$REV-$TAG
[ -e $B ] && { echo "$B exists"; exit 1; }
mkdir -p $B/prompts
cp build/g4/g4_full $B/g4_full
rsync -a --exclude __pycache__ --exclude tests $FROM/serve/ $B/serve/
cp $FROM/bench_client.py $FROM/gserve.rev $B/
for t in en_code en_json en_prose ru_prose ru_code; do cp /data/orinfer-g4s-out/prompts/$t.txt $B/prompts/; done
echo "g4-spec $REV" > $B/engine.rev
python3 - "$B" "$PORT" "$MODEL" "$FROM" <<"PY"
import json, sys
b, port, model, frm = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
s = open(frm + "/g4serve.json").read().replace(frm, b)
c = json.loads(s)
c["_doc"] = "GigaChat4 bundle (%s), speculation auto|off per request: engine and server frozen here" % model.split("/")[-1]
for m in c["models"].values():
    for k in ("path", "model"):
        if k in m: m[k] = model
c["port"] = port
json.dump(c, open(b + "/g4serve.json", "w"), indent=1)
PY
echo $B
