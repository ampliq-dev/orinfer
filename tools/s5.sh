#!/bin/bash
# Optional shared-machine hook: set GPU_RUN to a wrapper that takes (mode, command...) and serialises
# model loads (GPU_RUN_GB is passed through for wrappers that use it); empty = run the command directly.
GR_WRAP=${GPU_RUN:-}
gr() { _gr_mode=$1; shift; if [ -n "$GR_WRAP" ]; then "$GR_WRAP" "$_gr_mode" "$@"; else "$@"; fi; }
# S5: 3,000 tokens free-running, decode path and chunk path (chunks of 512), vs llama.cpp logits (KLD, NLL, top-1).
# The scratch track ran this by hand every leg; same commands. Run on the Jetson from the repo root:
#   [FILE=ad|ud] [KEEP=1] tools/s5.sh       (outputs 2 x 2.4 GB in /data/orinfer-main-ref/s5_$FILE, removed unless KEEP=1)
FILE=${FILE:-ad}
if [ "$FILE" = ud ]; then M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf; R=/data/orinfer-scratch-ref/ud; else M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf; R=/data/orinfer-ref; fi
O=/data/orinfer-main-ref/s5_$FILE; mkdir -p $O
B=${BIN:-./build/orinfer}
gr model bash -c "$B $M run --tokens $R/s5/tokens.i32 --n 3000 --logits $O/dec.f32 > $O/dec.log 2>&1; $B $M run --tokens $R/s5/tokens.i32 --n 3000 --prefill 512 --logits $O/pf.f32 > $O/pf.log 2>&1"
echo "$FILE S5 decode:     $(python3 tools/cmp_s2.py $R/s5 $O/dec.f32 3000)"
echo "$FILE S5 prefill512: $(python3 tools/cmp_s2.py $R/s5 $O/pf.f32 3000)"
[ -n "$KEEP" ] || rm -f $O/dec.f32 $O/pf.f32
