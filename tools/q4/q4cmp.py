#!/usr/bin/env python3
"""Compare engine dumps (q4 run --dump DIR: NAME-IL.f32 / .i32, rows = positions) with the FP64 reference dumps
(qwen4_ref.py: NAME-IL.npy). usage: q4cmp.py ENGDIR REFDIR [--rows a:b]"""
import sys, os, re, numpy as np
eng, ref = sys.argv[1], sys.argv[2]
r0, r1 = 0, None
if "--rows" in sys.argv:
    a, b = sys.argv[sys.argv.index("--rows") + 1].split(":"); r0, r1 = int(a), int(b) if b else None
MAP = {"l_in": "l_in", "ple_out": "ple_out", "attn_in": "mix_in", "attn_out": "mix_out", "ffn_in": "ffn_in",
       "ffn_out": "ffn_out", "topk": "router_topk", "topk_w": "router_w", "result_norm": "result_norm"}
def key(f):
    m = re.match(r"(.+?)-(\d+)\.(f32|i32)$", f)
    return (m.group(1), int(m.group(2)), m.group(3)) if m else (f.rsplit(".", 1)[0], -1, f.rsplit(".", 1)[1])
rows = []
for f in os.listdir(eng):
    n, il, ty = key(f)
    if n not in MAP: continue
    rf = os.path.join(ref, MAP[n] + (f"-{il:02d}" if il >= 0 else "") + ".npy")
    if not os.path.exists(rf): continue
    R = np.load(rf); T = R.shape[0]; R = R.reshape(T, -1)
    A = np.fromfile(os.path.join(eng, f), np.int32 if ty == "i32" else np.float32)
    if n == "topk_w":
        A = np.sort(A.reshape(-1, 9)[:T, :8], 1); R = np.sort(R, 1)
    elif n == "l_in" and il == 1:
        continue   # engine dumps l_in-1 after the PLE (= ref ple_out-01)
    else:
        A = A.reshape(-1, R.shape[1])[:T]
    A, R = A[r0:r1], R[r0:r1]
    if ty == "i32":
        agree = np.mean([len(set(a) & set(r)) / len(r) for a, r in zip(A, R)])
        rows.append((il, n, "set-agree %.4f" % agree))
    else:
        R = R.astype(np.float64); A = A.astype(np.float64)
        rel = np.linalg.norm(A - R, axis=1) / np.maximum(np.linalg.norm(R, axis=1), 1e-30)
        cos = (A * R).sum(1) / np.maximum(np.linalg.norm(A, axis=1) * np.linalg.norm(R, axis=1), 1e-30)
        rows.append((il, n, "rel med %.2e max %.2e  cos min %.6f" % (np.median(rel), rel.max(), cos.min())))
for il, n, s in sorted(rows): print("%3d %-10s %s" % (il, n, s))
lf = os.path.join(eng, "logits.f32")
