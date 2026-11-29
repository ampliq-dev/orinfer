#!/bin/bash
# Optional shared-machine hook: set GPU_RUN to a wrapper that takes (mode, command...) and serialises
# model loads (GPU_RUN_GB is passed through for wrappers that use it); empty = run the command directly.
GR_WRAP=${GPU_RUN:-}
gr() { _gr_mode=$1; shift; if [ -n "$GR_WRAP" ]; then "$GR_WRAP" "$_gr_mode" "$@"; else "$@"; fi; }
# new GigaChat4 bundles from HEAD: build, then per file a check-mode run of the GPU sampler on model logits, the
# first-draft catch-up at a 30k prompt, the HTTP bench and the README
set -u
cd /data/orinfer-g4s
BB=/data/orinfer-g4s-out/bundles; OLD=bf5d282
LONG=/data/orinfer-g4s-out/prompts/long_cat.txt
GPU_RUN_GB=3 gr build make -f engine/gigachat4/Makefile -j6 all full > $BB/build.log 2>&1 || exit 1
REV=$(git rev-parse --short HEAD)
run() {   # TAG MODEL GB PORT
  TAG=$1; M=$2; GB=$3; PORT=$4; B=$BB/$REV-$TAG
  [ -e $B ] || bash tools/g4/make_spec_bundle.sh $PORT $M $TAG $BB/$OLD-$TAG > /dev/null || return 1
  ENG="$B/g4_full $M serve --ctx 32768 --spec auto"
  /data/locks/wait-free > /dev/null || return 1
  ORINFER_GSAMPLE_CHECK=1 GPU_RUN_GB=$GB gr model python3 tools/sdist.py $B/gcheck.json --prompts "Write a short poem about autumn leaves." --temps 1.0 --seeds 30 --len 24 --k 3 --extra '{"presence_penalty":0.4,"frequency_penalty":0.2,"top_p":0.95}' -- $ENG > $B/gcheck.log 2>&1
  /data/locks/wait-free > /dev/null || return 1
  GPU_RUN_GB=$GB gr bench python3 tools/catchup.py $B/catchup.json $LONG 30000 -- $ENG > $B/catchup.log 2>&1
  /data/locks/wait-free > /dev/null || return 1
  GPU_RUN_GB=$GB gr bench bash $BB/run_bench_g4.sh $B $PORT
  python3 $BB/readme_g4.py $B $BB/$OLD-$TAG $REV
}
run q4 /data/models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf 28 8101 || { echo fail-q4 > $BB/bundle_job.done; exit 1; }
run fp8 /data/models/gigachat4-fp8-gguf/GigaChat4-37B-A4B-FP8-native.gguf 44 8102 || { echo fail-fp8 > $BB/bundle_job.done; exit 1; }
echo done > $BB/bundle_job.done
