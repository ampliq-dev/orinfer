#!/usr/bin/env python3
# Screened-head study (CPU, numpy): how many head rows a rigorous screen leaves for exact recomputation.
#   python3 head_screen_study.py MODEL.gguf HOUT.f32 [ROWS]
# HOUT.f32: head inputs [N][2560] f32 (g4pf dreg --hout). For each screen copy of the head (int8 / int4 with absmax
# scales per row group, optionally the m largest-|x| input columns kept exact), every row gets the bound
# B_r = ||W_r - Wq_r||_2 * ||x_R||_2 (Cauchy-Schwarz; R = the columns not kept exact) on |raw_r - screen_r|; with the
# softcap 30 tanh(./30) (1-Lipschitz, monotone) the candidates for the K largest logits are the rows whose upper bound
# reaches the K-th largest lower bound. Prints the candidate counts (mean / p50 / p90 / max over the rows of HOUT).
import struct, sys
import numpy as np

def gguf_tensor(path, want):
    f = open(path, 'rb')
    def rd(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
    assert f.read(4) == b'GGUF'
    ver, = rd('I'); nt, nkv = rd('QQ')
    def rstr(): n, = rd('Q'); return f.read(n).decode('utf-8', 'replace')
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    align = 32
    def rval(t):
        if t == 8: return rstr()
        if t == 9:
            it, n = rd('IQ')
            return [rval(it) for _ in range(n)]
        b = f.read(sizes[t])
        return int.from_bytes(b, 'little', signed=t in (1, 3, 5, 11)) if t not in (6, 12) else struct.unpack('<f' if t == 6 else '<d', b)[0]
    for _ in range(nkv):
        k = rstr(); t, = rd('I'); v = rval(t)
        if k == 'general.alignment': align = v
    infos = {}
    for _ in range(nt):
        name = rstr(); nd, = rd('I'); dims = rd('Q' * nd); t, = rd('I'); off, = rd('Q')
        infos[name] = (dims, t, off)
    base = (f.tell() + align - 1) // align * align
    dims, t, off = infos[want]
    assert t == 30, 'expected BF16 (type 30), got %d' % t
    n = int(np.prod(dims))
    a = np.memmap(path, dtype=np.uint16, mode='r', offset=base + off, shape=(n,))
    return dims, a

def bf16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)

def quant(W, bits, grp):
    qmax = 2 ** (bits - 1) - 1
    R, K = W.shape
    Wg = W.reshape(R, K // grp, grp)
    s = np.abs(Wg).max(axis=2, keepdims=True) / qmax
    s[s == 0] = 1
    q = np.clip(np.rint(Wg / s), -qmax, qmax)
    return (q * s).reshape(R, K).astype(np.float32)

def main():
    model, hout = sys.argv[1], sys.argv[2]
    nrows = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    dims, a = gguf_tensor(model, 'output.weight')
    K, V = dims[0], dims[1]
    W = bf16_to_f32(np.asarray(a)).reshape(V, K)
    X = np.fromfile(hout, dtype=np.float32).reshape(-1, K)
    idx = np.linspace(0, len(X) - 1, min(nrows, len(X))).astype(int)
    X = X[idx]
    print('head %d x %d, %d head inputs; |x| mean %.2f, |W_r| mean %.4f' % (V, K, len(X), np.linalg.norm(X, axis=1).mean(), np.linalg.norm(W, axis=1).mean()))
    raw = X @ W.T                                         # [N][V] f32 (screen statistics only)
    cap = lambda v: 30.0 * np.tanh(v / 30.0)
    z = cap(raw)
    top = np.sort(z, axis=1)[:, ::-1]
    print('logit top1 mean %.2f, top1-top2 mean %.3f, top1-top1024 mean %.2f' % (top[:, 0].mean(), (top[:, 0] - top[:, 1]).mean(), (top[:, 0] - top[:, 1023]).mean()))
    xa = np.abs(X).mean(axis=0)
    order = np.argsort(-xa)
    for m in (0, 16, 64):
        O = order[:m]
        Rm = np.ones(K, bool); Rm[O] = False
        xr = np.linalg.norm(X[:, Rm], axis=1)
        print('exact columns m=%d: ||x_R|| / ||x|| mean %.3f' % (m, (xr / np.linalg.norm(X, axis=1)).mean()))
        for bits, grp in ((8, 128), (8, 2560), (6, 64), (5, 64), (4, 32), (4, 128)):
            Wq = quant(W, bits, grp)
            if m: Wq[:, O] = W[:, O]
            dn = np.empty(V, np.float32)
            for r0 in range(0, V, 8192):
                D = (W[r0:r0 + 8192] - Wq[r0:r0 + 8192])[:, Rm].astype(np.float64)
                dn[r0:r0 + 8192] = np.sqrt((D * D).sum(axis=1)) * (1 + 1e-6)
            s = X @ Wq.T
            B = dn[None, :] * xr[:, None] + 1e-4
            lo, hi = cap(s - B), cap(s + B)
            res = []
            for Kc in (1, 40, 1024):
                T = -np.partition(-lo, Kc - 1, axis=1)[:, Kc - 1]
                n = (hi >= T[:, None]).sum(axis=1)
                ok = all(set(np.argsort(-z[i])[:Kc]) <= set(np.nonzero(hi[i] >= T[i])[0]) for i in range(min(8, len(X))))
                res.append('K=%d: mean %.0f p50 %.0f p90 %.0f max %d%s' % (Kc, n.mean(), np.median(n), np.percentile(n, 90), n.max(), '' if ok else ' (MISSING!)'))
            bpw = bits + 32.0 / grp
            print('  int%d g%-4d (%.2f bit/w, %.0f MB): rel err %.4f | %s' % (bits, grp, bpw, V * K * bpw / 8e6, (dn / np.linalg.norm(W, axis=1)).mean(), ' | '.join(res)))
            sys.stdout.flush()

main()
