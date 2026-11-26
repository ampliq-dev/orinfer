#!/bin/bash
# The existing plain generation path (orinfer gen, CPU sampler) on the eval prompts, 256 tokens, for the "plain" column:
#   /data/locks/gpu-run bench tools/spec_plain_gen.sh {ud|ad}
cd "$(dirname "$0")/.."   # the repo this script belongs to
[ "$1" = "ud" ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
for p in "Write a Python function that merges overlapping intervals, with a docstring and three unit tests." "Write a short essay about the history of the printing press and its effect on science." "List ten facts about the planet Mars, one per line."; do
  for t in 0 1; do
    printf "%s temp %s: " "${p:0:20}" $t
    ./build/orinfer $M gen -p "$p" --effort 0.0 --n 256 --ctx 4096 --temp $t --top-k 0 --top-p 1 --seed 1 2>&1 >/dev/null | grep -o "decode.*"
  done
done
