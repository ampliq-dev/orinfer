#!/bin/bash
# Timings for the vision work. Takes no lock itself: run each part as ONE exclusive batch, from the repo root:
#   /data/locks/gpu-run bench tools/vision/bench_vision.sh vision         (~4 min)
#   /data/locks/gpu-run bench tools/vision/bench_vision.sh text [BASE]    (BASE: pre-vision build, A/B)
FILE=${FILE:-ad}  # ad = Inkling-2-Mini-AD-Q4_K.gguf, ud = Inkling-2-Mini-UD-IQ4_XS.gguf
[ "$FILE" = ud ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
I=/data/orinfer-vision-ref/img
if [ "$1" = vision ]; then
    echo "== encode (3 reps; first = cold)"
    for img in shapes.png test-1.jpeg terminal.png dl/The_Earth_seen_from_Apollo_17.jpg; do
        for enc in native mtmd; do ./build/orinfer $M encode --image $I/$img --reps 3 --vision-encoder $enc | tail -1; done
    done
    ./build/orinfer $M encode --image $I/dl/The_Earth_seen_from_Apollo_17.jpg --reps 3 --image-max-tokens 1024 | tail -1
    echo "== language-model prefill of the image prompts (gen --n 1; native encoder, cold)"
    for img in shapes.png terminal.png dl/The_Earth_seen_from_Apollo_17.jpg; do
        ./build/orinfer $M gen --image $I/$img -p "Describe this image." --n 1 2>&1 >/dev/null | grep -E '^\[(image|prefill)' | tr '\n' ' '; echo
    done
fi
if [ "$1" = text ]; then
    for bin in ./build/orinfer $2; do
        echo "-- $bin"
        $bin $M bench --tg 128 | grep -v warmup | tail -2
        for pp in 256 2048; do $bin $M bench --pp $pp --reps 2 | grep -v warmup | tail -2; done
    done
fi
