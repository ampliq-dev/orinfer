# Indexer selections of the engine (decode path, `run --dump-names sel`) vs llama.cpp (indexer_top_k dumps) for the
# rows with a real selection (position >= 2048). usage: sel_cmp.py ENGINE_DIR LLAMA_DIR [first_real_pos]
import os, sys
import numpy as np
eng, ref = sys.argv[1], sys.argv[2]
P0 = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
K = 2048
def ref_rows(il):
    rows = []
    c = 0
    while os.path.exists(f"{ref}/indexer_top_k-{il}.c{c}.i32"):
        a = np.fromfile(f"{ref}/indexer_top_k-{il}.c{c}.i32", dtype=np.int32)
        n_call = int(open(f"{ref}/calls.txt").read().split()[c])
        a = a.reshape(n_call, -1)
        rows.extend(list(a))
        c += 1
    return rows
allov = []
print(f"{'layer':>5} {'rows':>5} {'mean overlap':>12} {'min':>7} {'rows < 99%':>10}")
for il in range(3, 32, 4):
    e = np.fromfile(f"{eng}/sel-{il}.i32", dtype=np.int32).reshape(-1, K)
    r = ref_rows(il)
    T = min(len(e), len(r))
    ov = []
    for t in range(P0, T):
        a = set(e[t][e[t] >= 0].tolist()); b = set(int(x) for x in r[t] if x >= 0)
        ov.append(len(a & b) / max(len(b), 1))
    ov = np.array(ov); allov.append(ov)
    print(f"{il:5d} {len(ov):5d} {ov.mean() * 100:11.3f}% {ov.min() * 100:6.2f}% {(ov < 0.99).sum():10d}")
a = np.concatenate(allov)
print(f"all (token, layer): {len(a)}, mean overlap {a.mean() * 100:.3f} %, median {np.median(a) * 100:.3f} %, "
      f"share of (token, layer) with overlap >= 99 %: {(a >= 0.99).mean() * 100:.2f} %, min {a.min() * 100:.2f} %")
