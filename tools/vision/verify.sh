#!/bin/bash
# Vision verification against llama.cpp for one case (run on the Jetson from the repo root):
#   [FILE=ad|ud] [ENC=native|mtmd] [SKIP_REF=1] [OUT=DIR] tools/vision/verify.sh NAME NGEN "QUESTION" IMG [IMG...]
# 1. vref (llama.cpp + libmtmd): image embeddings, the mixed prompt, greedy continuation + logits;
# 2. engine on vref's embeddings (the embedding-input hook alone): greedy + logits vs 1.;
# 3. engine end to end with encoder ENC (default native): prompt layout and embeddings vs 1., greedy vs 1.
# SKIP_REF=1 reuses 1. and 2. from an earlier run. Every model-loading run goes through gpu-run model.
set -e
NAME=$1; NGEN=$2; Q=$3; shift 3
ENC=${ENC:-native}
FILE=${FILE:-ad}  # ad = Inkling-2-Mini-AD-Q4_K.gguf, ud = Inkling-2-Mini-UD-IQ4_XS.gguf
[ "$FILE" = ud ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
MP=/data/models/mmproj-Inkling-2-Mini-Q8_0.gguf
OUT=${OUT:-/data/orinfer-main-ref/vision/$FILE/verify}; D=$OUT/$NAME; X=$D/e2e_$ENC; mkdir -p $D $X
G="/data/locks/gpu-run model"
P="<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
IA=(); for i in "$@"; do P+="<|message_user|><__media__><|end_message|>"; IA+=(--image "$i"); done
P+="<|message_user|><|content_text|>$Q<|end_message|><|message_model|>"
printf "%s" "$P" > $D/prompt.txt
if [ -z "$SKIP_REF" ]; then
    $G tools/vref/vref $M $MP $D --prompt-file $D/prompt.txt "${IA[@]}" --gen $NGEN > $D/vref.log 2>&1
    $G ./build/orinfer $M run --tokens $D/seq.i32 --emb $D/emb.f32 --prefill 2048 --gen $NGEN --logits $D/hook_logits.f32 > $D/hook.txt 2>&1
fi
$G ./build/orinfer $M gen "${IA[@]}" -p "$Q" --n $NGEN --ids --vision-encoder $ENC --dump-seq $X > $X/out.txt 2> $X/err.txt
echo "== $NAME ($ENC): $(grep -h '^\[image' $X/err.txt | tr '\n' ' ')"
echo "hook: $(python3 tools/vision/cmp_gen.py $D $D/hook.txt $D/hook_logits.f32)"
python3 - "$D" "$X" <<'EOF'
import sys, numpy as np
d, x = sys.argv[1], sys.argv[2]
a = np.fromfile(d + "/seq.i32", dtype=np.int32); b = np.fromfile(x + "/turn0.seq.i32", dtype=np.int32)
ea = np.fromfile(d + "/emb.f32", dtype=np.float32).astype(np.float64); eb = np.fromfile(x + "/turn0.emb.f32", dtype=np.float32).astype(np.float64)
ids = [int(t) for t in open(x + "/out.txt").read().split("[ids]")[1].split()]
ref = np.fromfile(d + "/gen.i32", dtype=np.int32).tolist()
n = min(len(ids), len(ref)); div = next((i for i in range(n) if ids[i] != ref[i]), n)
same = len(a) == len(b) and bool((a == b).all())
emb = (f"rel RMS {np.sqrt(((ea - eb) ** 2).sum() / (ea ** 2).sum()) * 100:.2f}%" if ea.size == eb.size else f"size {ea.size} vs {eb.size}")
print(f"e2e: prompt layout identical {same} ({len(b)} pos, {(b < 0).sum()} image) | embeddings vs llama.cpp {emb} | greedy identical {div}/{n}")
EOF
