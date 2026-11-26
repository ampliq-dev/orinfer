#!/usr/bin/env python3
"""Compare a `g4 run --dump` directory (f32/i32) with a reference dump directory (FP64 reference: .f64, or
llama.cpp g4dump: .f32), layer by layer.

usage: cmp_dump.py <engine_dir> <ref_dir> [--T n] [--names l_out,attn_residual,...] [--logits ref_logits.f32 eng_logits.f32]
Prints rel. RMS = ||a - r|| / ||r|| over all tokens per (name, layer), the worst layer per name, router top-8
agreement and logits KLD / top-1 if both logits are given.
"""
import os
import sys

import numpy as np

E, V, NL = 2560, 128256, 32


def load(d, name, dim, T=None):
    for ext, dt in ((".f64", np.float64), (".f32", np.float32), (".i32", np.int32)):
        p = os.path.join(d, name + ext)
        if os.path.exists(p):
            a = np.fromfile(p, dtype=dt)
            a = a.reshape(-1, dim) if dim else a.reshape(a.size // (T or 1), -1)
            return a[:T] if T else a
        # llama.cpp g4dump: <name>.c<call>.<ext>, rows of all calls concatenated
        if os.path.exists(os.path.join(d, name + ".c0" + ext)):
            parts, c = [], 0
            while os.path.exists(os.path.join(d, f"{name}.c{c}{ext}")):
                parts.append(np.fromfile(os.path.join(d, f"{name}.c{c}{ext}"), dtype=dt))
                c += 1
            a = np.concatenate(parts)
            a = a.reshape(-1, dim) if dim else a.reshape(a.size // (T or 1), -1)
            return a[:T] if T else a
    return None


def rel(a, r):
    a = a.astype(np.float64); r = r.astype(np.float64)
    return float(np.sqrt(((a - r) ** 2).sum() / max((r * r).sum(), 1e-300)))


def main():
    eng, ref = sys.argv[1], sys.argv[2]
    T = int(sys.argv[sys.argv.index("--T") + 1]) if "--T" in sys.argv else None
    names = (sys.argv[sys.argv.index("--names") + 1].split(",") if "--names" in sys.argv else
             ["attn_norm", "attn_block", "attn_out", "attn_residual", "ffn_norm", "ffn_out", "l_out"])
    refname = {"attn_block": None}  # filled per layer kind below
    print(f"{'layer':>5} " + " ".join(f"{n:>13}" for n in names))
    worst = {n: (0.0, -1) for n in names}
    for il in range(NL):
        row = []
        mla = il % 4 == 3
        for n in names:
            rn = ("mla_gated" if mla else "lin_gated") if n == "attn_block" else n
            dim = 4096 if n == "attn_block" else E
            a = load(eng, f"{n}-{il}", dim, T)
            r = load(ref, f"{rn}-{il}", dim, T)
            if a is None or r is None:
                row.append(f"{'-':>13}")
                continue
            t = min(len(a), len(r))
            e = rel(a[:t], r[:t])
            if e > worst[n][0]:
                worst[n] = (e, il)
            row.append(f"{e:13.3e}")
        print(f"{il:5d} " + " ".join(row))
    print("worst: " + ", ".join(f"{n} {w[0]:.3e} (layer {w[1]})" for n, w in worst.items()))
    # router agreement; with --gguf, the gap between the 8th and 9th choice value (sigmoid(logit) + bias) of the
    # reference at every mismatching (token, layer)
    bias = {}
    if "--gguf" in sys.argv:
        sys.path.insert(0, "/data/deps/gguf-py")
        from gguf import GGUFReader
        rd = GGUFReader(sys.argv[sys.argv.index("--gguf") + 1])
        for tt in rd.tensors:
            if tt.name.endswith("exp_probs_b.bias"):
                bias[int(tt.name.split(".")[1])] = np.asarray(tt.data, dtype=np.float64).reshape(-1)
    eq = tot = eq15 = tot15 = 0
    gaps = []
    for il in range(1, NL):
        a = load(eng, f"topk-{il}", 8, T)
        r = load(ref, f"topk-{il}", 8, T)
        if r is None:
            r = load(ref, f"ffn_moe_topk-{il}", 8, T)
        if a is None or r is None:
            continue
        rl = load(ref, f"router_logits-{il}", 192, T)
        if rl is None:
            rl = load(ref, f"ffn_moe_logits-{il}", 192, T)
        t = min(len(a), len(r))
        for i in range(t):
            same = set(a[i].tolist()) == set(r[i].tolist())
            eq += same; tot += 1
            if il <= 5:
                eq15 += same; tot15 += 1
            if not same and rl is not None and il in bias:
                ch = 1 / (1 + np.exp(-rl[i].astype(np.float64))) + bias[il]
                srt = np.sort(ch)[::-1]
                gaps.append((il, i, float(srt[7] - srt[8])))
    if tot:
        print(f"router top-8 sets equal: {eq}/{tot} = {100.0 * eq / tot:.2f} %; layers 1-5: {eq15}/{tot15} = "
              f"{100.0 * eq15 / max(tot15, 1):.2f} %")
        if gaps:
            g = np.array([x[2] for x in gaps])
            g15 = np.array([x[2] for x in gaps if x[0] <= 5])
            if len(g15):
                print(f"  layers 1-5 mismatches with gap < 2e-3: {(g15 < 2e-3).sum()}/{len(g15)}, max gap {g15.max():.2e}")
            print(f"  mismatches with the reference's 8th-9th gap < 2e-3: {(g < 2e-3).sum()}/{len(g)}; largest gaps: "
                  + ", ".join(f"L{x[0]} t{x[1]} {x[2]:.2e}" for x in sorted(gaps, key=lambda x: -x[2])[:5]))
    for n in ("result_norm",):
        a = load(eng, n, E, T); r = load(ref, n, E, T)
        if a is not None and r is not None:
            t = min(len(a), len(r))
            print(f"{n}: rel RMS {rel(a[:t], r[:t]):.3e}")
    if "--logits" in sys.argv:
        i = sys.argv.index("--logits")
        lr = np.fromfile(sys.argv[i + 1], dtype=np.float32).reshape(-1, V)
        le = np.fromfile(sys.argv[i + 2], dtype=np.float32).reshape(-1, V)
        t = min(len(lr), len(le), T or 1 << 30)
        lr = lr[:t].astype(np.float64); le = le[:t].astype(np.float64)
        def lsm(x):
            m = x.max(-1, keepdims=True)
            return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))
        pr, pe = lsm(lr), lsm(le)
        kld = (np.exp(pr) * (pr - pe)).sum(-1)
        top1 = (lr.argmax(-1) == le.argmax(-1)).mean()
        print(f"logits: T {t}, mean KLD(ref || engine) {kld.mean():.3e} (max {kld.max():.3e}), top-1 {100 * top1:.2f} %, "
              f"rel RMS {rel(le, lr):.3e}")
        if "--tokens" in sys.argv:
            tk = np.fromfile(sys.argv[sys.argv.index("--tokens") + 1], dtype=np.int32)
            n = min(t, len(tk) - 1)
            idx = np.arange(n)
            nr = -pr[idx, tk[1:n + 1]].mean(); ne = -pe[idx, tk[1:n + 1]].mean()
            print(f"NLL of the next token: reference {nr:.4f}, engine {ne:.4f}, difference {100 * (ne - nr) / nr:+.2f} %")


if __name__ == "__main__":
    main()
