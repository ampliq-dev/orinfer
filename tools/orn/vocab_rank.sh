#!/bin/bash
# Token-frequency ranking for the draft-head vocabulary subset: model-generated Russian / English / code text
# (corpus_gen.txt from `orn runs --script tools/orn/corpus_gen.txt`) + local English docs and source code, tokenized with
# this model's tokenizer (orn tok, no weights). Output: vocab_rank.i32 (ids, most frequent first, then the rest by id)
# and coverage of the eval generations (mtpeval/t0both.jsonl, held out) by the top N.
set -u
cd /data/orinfer-orns
O=/data/orinfer-orns-out/vocab; mkdir -p $O
grep -v "^== run\|^graph:\|^state:\|^mtp" /data/orinfer-orns-out/corpus_gen.txt > $O/gen.txt
find /data/llama.cpp/docs /data/llama.cpp/tools -name "*.md" | sort | xargs cat | head -c 1500000 > $O/docs.txt
find /data/llama.cpp/src /data/llama.cpp/common -name "*.cpp" | sort | xargs cat | head -c 1000000 > $O/cpp.txt
find /data/llama.cpp/gguf-py /data/llama.cpp/tools /usr/lib/python3.12/json /usr/lib/python3.12/asyncio -name "*.py" | sort | xargs cat | head -c 800000 > $O/py.txt
find /data/llama.cpp/tools/server/webui/src -name "*.ts" -o -name "*.svelte" 2>/dev/null | sort | xargs cat 2>/dev/null | head -c 400000 > $O/ts.txt || true
for f in gen docs cpp py ts; do [ -s $O/$f.txt ] || continue; build/orn/orn tok --file $O/$f.txt --out $O/$f.i32 > /dev/null; ls -la $O/$f.txt $O/$f.i32; done
python3 - <<'PY'
import numpy as np, json
O="/data/orinfer-orns-out/vocab"; V=248320
cnt=np.zeros(V,np.float64)
w={"gen":20.0,"docs":1.0,"cpp":1.0,"py":1.0,"ts":1.0}   # generated text (the only Russian source) weighted up
for k,wt in w.items():
    try: t=np.fromfile(f"{O}/{k}.i32",dtype=np.int32)
    except FileNotFoundError: continue
    print(k, len(t), "tokens"); np.add.at(cnt, t, wt)
order=np.lexsort((np.arange(V), -cnt))
np.asarray(order,dtype=np.int32).tofile(f"{O}/vocab_rank.i32")
print("distinct tokens seen", int((cnt>0).sum()))
rank=np.empty(V,np.int64); rank[order]=np.arange(V)
rows=[json.loads(l) for l in open("/data/orinfer-orns-out/mtpeval/t0both.jsonl")][:8]
gen=np.concatenate([np.array(r["tokens"][r["T0"]:]) for r in rows])
for N in (8192,16384,24576,32768,49152,65536,98304):
    print(f"top {N:6d}: held-out eval generations covered {np.mean(rank[gen]<N):.4f}; id order {np.mean(gen<N):.4f}")
PY
