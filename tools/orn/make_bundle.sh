#!/bin/bash
# Freeze a bundle for the comparison run: engine binary, a copy of the HTTP server (branch gigachat4-serve) with the
# ornith profile added, config, README.  usage: bash tools/orn/make_bundle.sh   (from /data/orinfer-orn)
set -eu
cd /data/orinfer-orn
REV=$(git rev-parse --short HEAD)
GS=/data/orinfer-gserve
B=/data/orinfer-orn-out/bundles/$REV
rm -rf $B; mkdir -p $B
cp build/orn/orn $B/orn
rsync -a --exclude __pycache__ --exclude tests $GS/serve/ $B/serve/
cp tools/orn/serve/ornith.py tools/orn/serve/Ornith-1.5.jinja tools/orn/serve/run_server.py $B/serve/
echo "ornith-decode $REV" > $B/engine.rev
echo "gigachat4-serve $(git -C $GS rev-parse --short HEAD)" > $B/gserve.rev
sed -e "s#/data/orinfer-orn/build/orn/orn#$B/orn#g" -e "s#/data/orinfer-orn-out/serve/#$B/#g" \
    -e "s#python3 /data/orinfer-orn/tools/orn/serve/run_server.py --config /data/orinfer-orn/tools/orn/serve/ornserve.json#python3 $B/serve/run_server.py --config $B/ornserve.json#" \
    tools/orn/serve/ornserve.json > $B/ornserve.json
cat > $B/README.txt <<EOT
Ornith-1.5-35B-A3B bundle: engine ornith-decode $REV, HTTP server $(cat $B/gserve.rev) (frozen copies here)

Start (port 8092, ctx 32768; declare 24 GB: engine VmHWM measured 21.6 GB at ctx 4096, KV adds 20 KB per position
-> ~22.3 GB at ctx 32768):
  GPU_RUN_GB=24 /data/locks/gpu-run model python3 $B/serve/run_server.py --config $B/ornserve.json
  (server.py options pass through, e.g. --host 127.0.0.1 --port 8092)

run_server.py registers the "ornith" profile (serve/ornith.py) in profiles.PROFILES and runs the unchanged
server.py. Profile: publisher's chat template (serve/Ornith-1.5.jinja), reasoning switch
chat_template_kwargs.enable_thinking (default on; reasoning_effort "none" = off), Qwen3-XML tool calls
(<tool_call><function=..><parameter=..>), stop id 248046 (<|im_end|>), text only (image parts get a 400),
sampling defaults temperature 0.6, top_p 0.95, top_k 20 (model card).

Engine: prompts are fed token by token through the decode graph (~38 tok/s; no chunked prefill yet), so keep
prompts short. Decode 71 tok/s at depth 0 (benchmark), llama.cpp 46.35. No prompt checkpoints: prompt reuse is
exact extension of the live state only.
Numbers: /data/orinfer-orn/engine/ornith/STATUS.md
EOT
echo "bundle $B"; ls $B
