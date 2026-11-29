#!/bin/bash
# Optional shared-machine hook: set GPU_RUN to a wrapper that takes (mode, command...) and serialises
# model loads (GPU_RUN_GB is passed through for wrappers that use it); empty = run the command directly.
GR_WRAP=${GPU_RUN:-}
gr() { _gr_mode=$1; shift; if [ -n "$GR_WRAP" ]; then "$GR_WRAP" "$_gr_mode" "$@"; else "$@"; fi; }
# Image-then-follow-up chat through `orinfer chat`, compared per turn with llama-server's greedy ids
# (server_cmp.py case "chat"; the server's prompt stops before <|message_model|>, which it then generates,
# so its ids are compared from the second one on). usage: [FILE=ad|ud] [ENC=native|mtmd] tools/vision/chat_case.sh [SERVERDIR]
set -e
FILE=${FILE:-ad}  # ad = Inkling-2-Mini-AD-Q4_K.gguf, ud = Inkling-2-Mini-UD-IQ4_XS.gguf
[ "$FILE" = ud ] && M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf || M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
S=${1:-/data/orinfer-main-ref/vision/$FILE/server}; ENC=${ENC:-native}
IMG=/data/orinfer-vision-ref/img
D=/data/orinfer-main-ref/vision/$FILE/chat_$ENC; mkdir -p $D
printf "/image %s\nWhich fruit sold the most? Answer briefly.\nAnd which sold the least?\n\n" $IMG/chart.png |
    gr model ./build/orinfer $M chat --effort 0.2 --n 1500 --ids --vision-encoder $ENC --dump-seq $D > $D/out.txt 2> $D/err.txt
grep -h '^\[image\|^\[prefill' $D/err.txt
python3 - $S/chat.ids $D <<'EOF'
import sys, numpy as np
srv = [[int(t) for t in l.split()] for l in open(sys.argv[1])]
eng = [[int(t) for t in l.split("[ids]")[1].split()] for l in open(sys.argv[2] + "/out.txt") if "[ids]" in l]
for i, (s, e) in enumerate(zip(srv, eng)):
    s = s[1:] if s and s[0] == 200001 else s
    n = min(len(s), len(e)); div = next((k for k in range(n) if s[k] != e[k]), n)
    print(f"turn {i}: server {len(s)} tokens, engine {len(e)} | identical prefix {div}" + (" (whole answer)" if div == n == len(s) == len(e) else ""))
seqs = [np.fromfile(f"{sys.argv[2]}/turn{i}.seq.i32", dtype=np.int32) for i in range(len(eng))]
fed0 = eng[0][:-1] if eng[0] else []
print(f"engine context before turn 1's answer: {len(seqs[0]) + len(fed0) + len(seqs[1])} positions (server prompt_tokens + 1 for its missing <|message_model|>)")
EOF
