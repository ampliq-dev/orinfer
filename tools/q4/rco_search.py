#!/usr/bin/env python3
"""rco_search.py — byte/time allocation of Qwen4-35B-A3B per-tensor-group formats under a bytes/token budget.

Weights: the GGUF tensor directory of an existing file (chosen formats) or an rco-allocation text file's types
applied to that directory's shapes. Per-token bytes: every tensor once except routed experts (TOPK/NEXP) and
the embedding (one row). Time: measured per-format cost ps/weight (DRAM- or lookup-bound), glue added.

The KLD term is a *ranking* weight, not a measurement: pass --kld to load measured per-group KLD deltas
(a JSON {group: delta}); without it the built-in per-format weights order the conversions. The gate is the
engine run (tools/q4/klcmp.py vs the FP64 logits) on the candidate the search proposes.

usage: rco_search.py --model FILE [--alloc FILE] [--budget GB] [--kld kld.json]
"""
import argparse, collections, json, re, struct, sys

E, FF, NEXP, TOPK, VOCAB, NL = 2048, 512, 256, 8, 248320, 40
# bytes per weight and measured ps per weight (see STATUS-iq.md B1); ps = max(bpw*5.65, floor)
FORMATS = {
    'Q8_0':   (34/32, 6.0),
    'Q6_K':   (210/256, 4.6),
    'Q5_K':   (176/256, 3.9),
    'Q4_K':   (144/256, 3.25),
    'IQ4_XS': (136/256, 3.0),
    'NVFP4':  (36/64, 3.2),
    'IQ3_XXS':(98/256, 3.2),
    'IQ2_XXS':(66/256, 2.9),
    'IQ1_M':  (56/256, 2.9),
    'BF16':   (2, 11.3), 'F32': (2, 11.3),   # F32 matrices are stored BF16 by the loader
}
# ranking weights: quality cost relative to Q8_0 (higher = more KLD), used when no measured KLD file is given
KLDW = {'Q8_0':0.0, 'Q6_K':0.25, 'Q5_K':0.6, 'Q4_K':1.2, 'IQ4_XS':1.3, 'NVFP4':1.5, 'IQ3_XXS':2.5, 'IQ2_XXS':5.0, 'IQ1_M':9.0, 'BF16':0.0, 'F32':0.0}
CAND = ['Q8_0','Q6_K','Q5_K','Q4_K','IQ4_XS','NVFP4']

def gguf_dir(path):
    f = open(path, 'rb'); f.read(4)
    ver, = struct.unpack('<I', f.read(4)); assert ver == 3
    nt, nkv = struct.unpack('<QQ', f.read(16))
    def s():
        n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode()
    def skip(t):
        sz = {0:1,1:1,7:1,2:2,3:2,4:4,5:4,6:4,10:8,11:8,12:8}
        if t == 8: s(); return
        if t == 9:
            et, n = struct.unpack('<IQ', f.read(12))
            if et == 8:
                for _ in range(n): s()
            else: f.read(n*sz[et])
            return
        f.read(sz[t])
    for _ in range(nkv):
        s(); t, = struct.unpack('<I', f.read(4)); skip(t)
    out = {}
    for _ in range(nt):
        name = s(); nd, = struct.unpack('<I', f.read(4))
        ne = struct.unpack('<%dQ' % nd, f.read(8*nd)); ty, = struct.unpack('<I', f.read(4)); f.read(8)
        out[name] = (ty, ne)
    return out

TN = {0:'F32',1:'F16',6:'Q5_0',8:'Q8_0',12:'Q4_K',13:'Q5_K',14:'Q6_K',20:'IQ4_NL',23:'IQ4_XS',30:'BF16',40:'NVFP4',43:'F8_E4M3'}
def read_alloc(path):
    a = {}
    for line in open(path):
        m = re.match(r'^([\w.]+): (\w+)$', line.strip())
        if m: a[m.group(1)] = m.group(2)
    return a

def group_of(n):
    if n.startswith('blk.40.'): return None            # MTP: only on the speculative path
    if n.startswith('per_layer'): return None          # PLE table, mmapped, not per token
    if n.endswith('_exps.weight'): return 'experts gate/up' if ('gate_exps' in n or 'up_exps' in n) else 'experts down'
    if '_shexp' in n: return 'shared expert'
    if 'hc_' in n or n.startswith('output_hc'): return 'hyper-connections'
    if n == 'output.weight': return 'head'
    if n == 'token_embd.weight': return 'embedding row'
    if 'gate_inp' in n: return 'router'
    if 'indexer' in n: return 'indexer'
    if n.startswith('ple_'): return 'ple'
    return 'mixer projections'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--alloc')
    ap.add_argument('--budget', type=float, default=0, help='bytes/token budget in GB (0: no search, just report)')
    ap.add_argument('--kld')
    ap.add_argument('--min-gain', type=float, default=0.0, help='min MB saved per conversion')
    a = ap.parse_args()
    dirs = gguf_dir(a.model)
    types = read_alloc(a.alloc) if a.alloc else {}
    if a.kld:
        KLDW.update(json.load(open(a.kld)))
    # per group: weights, current bytes, current type bytes by type
    G = collections.defaultdict(lambda: {'w': 0.0, 'b': 0.0, 'types': collections.Counter(), 'ms': 0.0})
    for n, (fty, ne) in dirs.items():
        g = group_of(n); ty = types.get(n) or TN.get(fty)
        if g is None or ty is None: continue
        vec = (len(ne) < 2) or (ne[0] < 8) or any(k in n for k in ('norm', 'conv', 'bias', 'ssm_a', '.dt.'))
        w = 1.0
        for d in ne: w *= d
        if n.endswith('_exps.weight'): w *= TOPK / NEXP
        if n == 'token_embd.weight': w = ne[0]
        if ty in ('F32', 'BF16') and not vec:
            ty = 'BF16'
        if ty not in FORMATS: continue
        b = w * FORMATS[ty][0]; ps = FORMATS[ty][1]
        key = (g + ' [vec]') if vec else (g + ' ' + ty)
        e = G[key]; e['w'] += w; e['b'] += b; e['types'][ty] += w; e['ms'] += w * ps * 1e-9
    base_b = sum(e['b'] for e in G.values()); base_ms = sum(e['ms'] for e in G.values())
    glue = 4.0
    print('group                  G weights   MB/token   ms   current formats')
    for g, e in sorted(G.items(), key=lambda kv: -kv[1]['b']):
        print('%-26s %6.3f   %8.1f  %5.2f   %s' % (g, e['w']/1e9, e['b']/1e6, e['ms'], dict(e['types'])))
    print('%-22s %6.3f   %8.1f  %5.2f   (+%.1f ms glue)' % ('TOTAL', sum(e['w'] for e in G.values())/1e9, base_b/1e6, base_ms, glue))
    print('baseline: %.0f MB/token, %.1f ms = %.1f t/s plain' % (base_b/1e6, base_ms+glue, 1000/(base_ms+glue)))
    if not a.budget: return
    # greedy: cheapest KLD per byte saved, one step per group (its cheapest allowed candidate), then repeat
    cur = {g: dict(e) for g, e in G.items()}
    budget = a.budget*1e9
    print('\nsearch to %.2f GB:' % a.budget)
    while True:
        tot = sum(e['b'] for e in cur.values())
        if tot <= budget: break
        best = None
        for g, e in cur.items():
            if g.endswith('[vec]') or '[vec]' in g: continue
            if len(e['types']) != 1: continue          # only groups with one current format
            t0 = next(iter(e['types'])); b0 = FORMATS[t0][0]
            for t in CAND:
                if FORMATS[t][0] >= b0*0.99: continue
                if b0 >= 1.99: continue                # BF16/F32: router/indexer/PLE, kept exact
                gain = e['w']*(b0-FORMATS[t][0])
                cost = max(0.01, KLDW.get(t,1)-KLDW.get(t0,0)) + 0.001
                ratio = gain/cost
                if gain < a.min_gain*1e6: continue
                if best is None or ratio > best[0]: best = (ratio, g, t0, t, gain)
        if not best:
            print('  no further single-format group; stop'); break
        _, g, t0, t, gain = best
        e = cur[g]; e['b'] -= gain; e['ms'] -= e['w']*(FORMATS[t0][1]-FORMATS[t][1])*1e-9
        e['types'] = collections.Counter({t: e['w']})
        print('  %-26s %-6s -> %-6s  -%6.1f MB  %6.1f ms total' % (g, t0, t, gain/1e6, sum(x['ms'] for x in cur.values())+glue))
    tot = sum(e['b'] for e in cur.values()); ms = sum(e['ms'] for e in cur.values())+glue
    print('result: %.0f MB/token, %.1f ms = %.1f t/s plain' % (tot/1e6, ms, 1000/ms))
    for g, e in sorted(cur.items(), key=lambda kv: -kv[1]['b']):
        print('  %-26s %8.1f MB  %s' % (g, e['b']/1e6, dict(e['types'])))
if __name__ == '__main__': main()
