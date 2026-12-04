# Screened-head feasibility for the Q6_K head (study, CPU): exact logits of real head inputs against screens with
# rigorous elementwise bounds; prints the candidates per row for K = 1 / 40 / 1024.
# Input: the q8_1 head activations of `q4 run --headin FILE` (2304 bytes per token). Usage: hs_study.py FILE [every-nth]
import sys, numpy as np
sys.path.insert(0, "/data/llama.cpp/gguf-py")
import gguf
r = gguf.GGUFReader("/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
t = [t for t in r.tensors if t.name == "output.weight"][0]
raw = np.asarray(t.data).reshape(-1)          # bytes
V, E = 248320, 2048
blk = raw.reshape(V, E // 256, 210)
act = np.fromfile(sys.argv[1], dtype=np.int8).reshape(-1, 2304)
P = act[::int(sys.argv[2])] if len(sys.argv) > 2 else act
qs = P[:, :2048].astype(np.float64)
ds = P[:, 2048:].copy().view(np.float16).reshape(len(P), 64, 2)[:, :, 0].astype(np.float64)
X = qs * np.repeat(ds, 32, axis=1)              # [P, 2048]
Xa = np.abs(X).reshape(len(P), 128, 16).sum(2)  # [P, 128] L1 per 16-group
print("positions", len(P))
def decode(b):   # b [n, 8, 210] -> q int8 [n, 2048], sc int8 [n, 128], d f64 [n, 8]
    n = b.shape[0]
    ql = b[:, :, :128].astype(np.int16); qh = b[:, :, 128:192].astype(np.int16)
    sc = b[:, :, 192:208].view(np.int8).reshape(n, 128)
    d = b[:, :, 208:210].copy().view(np.float16).reshape(n, 8).astype(np.float64)
    q = np.empty((n, 8, 256), np.int16)
    for h in range(2):
        L = ql[:, :, 64 * h: 64 * h + 64]; H = qh[:, :, 32 * h: 32 * h + 32]
        o = 128 * h
        q[:, :, o + 0: o + 32] = ((L[:, :, :32] & 15) | (((H >> 0) & 3) << 4)) - 32
        q[:, :, o + 32: o + 64] = ((L[:, :, 32:] & 15) | (((H >> 2) & 3) << 4)) - 32
        q[:, :, o + 64: o + 96] = ((L[:, :, :32] >> 4) | (((H >> 4) & 3) << 4)) - 32
        q[:, :, o + 96: o + 128] = ((L[:, :, 32:] >> 4) | (((H >> 6) & 3) << 4)) - 32
    return q.reshape(n, 2048), sc, d
Ks = [1, 40, 1024]
names = ["hi4 (|dq|<=1.5)", "hi5 (|dq|<=0.5)", "int4 g16 requant", "hi4 Cauchy-Schwarz"]
Z = []; S = {n: [] for n in names}; B = {n: [] for n in names}
CH = 4096
xn2 = np.sqrt((X ** 2).sum(1))
for r0 in range(0, V, CH):
    q, sc, d = decode(blk[r0:r0 + CH])
    n = q.shape[0]
    g = (np.repeat(d, 16, axis=1) * sc)          # [n, 128] scale per 16-group
    gw = np.repeat(g, 16, axis=1)                # [n, 2048]
    W = gw * q
    Z.append(W @ X.T)
    q4 = (q >> 2) * 4 + 1.5; W4 = gw * q4
    S[names[0]].append(W4 @ X.T); B[names[0]].append(1.5 * np.abs(g) @ Xa.T)
    q5 = (q >> 1) * 2 + 0.5
    S[names[1]].append((gw * q5) @ X.T); B[names[1]].append(0.5 * np.abs(g) @ Xa.T)
    Wg = W.reshape(n, 128, 16); s = np.abs(Wg).max(2) / 7; s[s == 0] = 1
    Wr = (np.round(Wg / s[:, :, None]) * s[:, :, None]).reshape(n, 2048)
    S[names[2]].append(Wr @ X.T); B[names[2]].append((s / 2) @ Xa.T)
    S[names[3]].append(S[names[0]][-1]); B[names[3]].append(np.sqrt(((W - W4) ** 2).sum(1))[:, None] * xn2[None, :])
Z = np.concatenate(Z)
print("logit spread: median over positions of (max - median logit) %.2f, of std %.2f" % (np.median(Z.max(0) - np.median(Z, 0)), np.median(Z.std(0))))
for n in names:
    s = np.concatenate(S[n]); b = np.concatenate(B[n])
    assert np.all(np.abs(s - Z) <= b * (1 + 1e-9) + 1e-9), n
    lo, hi = s - b, s + b
    out = []
    for K in Ks:
        T = -np.partition(-lo, K - 1, axis=0)[K - 1]
        c = (hi >= T[None, :]).sum(0)
        out.append("K=%d mean %.0f max %d" % (K, c.mean(), c.max()))
    print("%-22s bound median %.3f | %s" % (n, np.median(b), " | ".join(out)))
