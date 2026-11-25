import sys, re, collections
sys.path.insert(0, "/data/llama.cpp/gguf-py")
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
rows = []
for t in r.tensors:
    rows.append((t.name, t.tensor_type.name, [int(x) for x in t.shape], int(t.n_bytes)))
pat = collections.OrderedDict()
for n, ty, sh, nb in rows:
    m = re.match(r"blk\.(\d+)\.(.*)", n)
    key = m.group(2) if m else n
    lay = int(m.group(1)) if m else -1
    d = pat.setdefault((key, ty), {"shape": sh, "bytes": 0, "layers": []})
    d["bytes"] += nb; d["layers"].append(lay)
for (k, ty), d in pat.items():
    L = d["layers"]
    ls = "all" if L == [-1] else (f"{min(L)}-{max(L)} (n={len(L)})" if len(L) > 1 else str(L))
    print(f"{k:32s} {ty:6s} {str(d['shape']):24s} {d['bytes']/2**20:10.2f} MiB  layers {ls}")
print("total", sum(x[3] for x in rows)/2**30, "GiB")
