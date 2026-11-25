#!/bin/bash
# Vision verification against llama.cpp for one case (run on the Jetson from the repo root):
#   tools/vision/verify.sh NAME NGEN "QUESTION" IMG [IMG...]
# 1. vref (llama.cpp + libmtmd): image embeddings, the mixed prompt, greedy continuation + logits;
# 2. engine on vref's embeddings (the embedding-input hook alone): greedy + logits vs 1.;
# 3. engine end to end (its own libmtmd encode and chat format): prompt and embeddings vs 1., greedy vs 1.
# Every model-loading run goes through gpu-run model. Output under $OUT/NAME.
set -e
NAME=$1; NGEN=$2; Q=$3; shift 3
M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf; MP=/data/models/mmproj-Inkling-2-Mini-Q8_0.gguf
OUT=${OUT:-/data/orinfer-vision-ref/verify}; D=$OUT/$NAME; mkdir -p $D
G="/data/locks/gpu-run model"
P="<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
IA=(); for i in "$@"; do P+="<|message_user|><__media__><|end_message|>"; IA+=(--image "$i"); done
P+="<|message_user|><|content_text|>$Q<|end_message|><|message_model|>"
printf "%s" "$P" > $D/prompt.txt
$G tools/vref/vref $M $MP $D --prompt-file $D/prompt.txt "${IA[@]}" --gen $NGEN > $D/vref.log 2>&1
$G ./build/orinfer $M run --tokens $D/seq.i32 --emb $D/emb.f32 --prefill 2048 --gen $NGEN --logits $D/hook_logits.f32 > $D/hook.txt 2>&1
$G ./build/orinfer $M gen "${IA[@]}" -p "$Q" --n $NGEN --ids --dump-seq $D > $D/e2e.txt 2> $D/e2e.err
echo "== $NAME: $(grep -h '^\[image' $D/e2e.err | tr '\n' ' ')"
echo "hook: $(python3 tools/vision/cmp_gen.py $D $D/hook.txt $D/hook_logits.f32)"
python3 - "$D" <<'EOF'
import sys, numpy as np
d = sys.argv[1]
a = np.fromfile(d + "/seq.i32", dtype=np.int32); b = np.fromfile(d + "/turn0.seq.i32", dtype=np.int32)
ea = np.fromfile(d + "/emb.f32", dtype=np.float32); eb = np.fromfile(d + "/turn0.emb.f32", dtype=np.float32)
ids = [int(x) for x in open(d + "/e2e.txt").read().split("[ids]")[1].split()]
ref = np.fromfile(d + "/gen.i32", dtype=np.int32).tolist()
n = min(len(ids), len(ref)); div = next((i for i in range(n) if ids[i] != ref[i]), n)
same = len(a) == len(b) and bool((a == b).all())
emb = (f"max|diff| {np.abs(ea - eb).max():.3g}" if ea.size == eb.size else f"size {ea.size} vs {eb.size}")
print(f"e2e: prompt identical {same} ({len(b)} pos, {(b < 0).sum()} image) | embeddings vs vref {emb} | greedy identical {div}/{n}")
EOF
