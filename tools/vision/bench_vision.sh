#!/bin/bash
# Timings for the vision work, each under the exclusive lock (gpu-run bench). Run from the repo root.
#   tools/vision/bench_vision.sh [BASE_BINARY]   (BASE_BINARY: the pre-vision build, for the text A/B)
M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf; I=/data/orinfer-vision-ref/img; B="/data/locks/gpu-run bench"
BASE=${1:-}
echo "== encode (warm reps; first = cold)"
for img in shapes.png test-1.jpeg terminal.png dl/The_Earth_seen_from_Apollo_17.jpg; do
    for enc in native mtmd; do $B ./build/orinfer $M encode --image $I/$img --reps 3 --vision-encoder $enc | tail -1; done
done
$B ./build/orinfer $M encode --image $I/dl/The_Earth_seen_from_Apollo_17.jpg --reps 3 --image-max-tokens 1024 | tail -1
echo "== language-model prefill of the image prompts (gen --n 1; native encoder)"
for img in shapes.png test-1.jpeg terminal.png dl/The_Earth_seen_from_Apollo_17.jpg; do
    $B ./build/orinfer $M gen --image $I/$img -p "Describe this image." --n 1 2>&1 >/dev/null | grep -E '^\[(image|prefill)' | tr '\n' ' '; echo
done
echo "== text only"
for bin in ./build/orinfer $BASE; do
    echo "-- $bin"
    $B $bin $M bench --tg 128 | grep -v warmup | tail -2
    for pp in 256 1024 2048; do $B $bin $M bench --pp $pp | grep -v warmup | tail -2; done
done
