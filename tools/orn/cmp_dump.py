#!/usr/bin/env python3
"""Compare an `orn run --dump` directory (f32/i32) with a reference dump directory, layer by layer: the FP64
reference (tools/ref/ornith_ref.py, .f64) or llama.cpp's orndump (<name>.c<call>.f32, rows of all calls
concatenated; names mapped with --llama). Adapted from tools/g4/cmp_dump.py.

usage: cmp_dump.py <engine_dir> <ref_dir> [--llama] [--T n] [--t0 k] [--names a,b,...]
                   [--logits REF ENG] [--tokens F.i32]
REF logits: a [T][V] f32 file, or a llama.cpp dump directory (result_output.c*.f32 concatenated).
Prints rel. RMS = ||a - r|| / ||r|| over the tokens per (name, layer), the worst layer per name, router top-8
agreement (with the reference's 8th/9th logit gap at the mismatches when its router logits are present), and
logits KLD / top-1 / next-token NLL.
"""
import os
import sys

import numpy as np

E, V, NL = 2048, 248320, 40
FULL = {il for il in range(NL) if il % 4 == 3}


def load(d, name, dim, T=None):
    for ext, dt in ((".f64", np.float64), (".f32", np.float32), (".i32", np.int32)):
        p = os.path.join(d, name + ext)
        a = None
        if os.path.exists(p):
            a = np.fromfile(p, dtype=dt)
        elif os.path.exists(os.path.join(d, name + ".c0" + ext)):
            parts, c = [], 0
            while os.path.exists(os.path.join(d, f"{name}.c{c}{ext}")):
                parts.append(np.fromfile(os.path.join(d, f"{name}.c{c}{ext}"), dtype=dt))
                c += 1
            a = np.concatenate(parts)
        if a is not None:
            a = a.reshape(-1, dim)
            return a[:T] if T else a
    return None


def rel(a, r):
    a = a.astype(np.float64); r = r.astype(np.float64)
    return float(np.sqrt(((a - r) ** 2).sum() / max((r * r).sum(), 1e-300)))


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def load_logits(p, T):
    if os.path.isdir(p):
        a = load(p, "result_output", V, T)
    else:
        a = np.fromfile(p, dtype=np.float32).reshape(-1, V)
    return a[:T] if T else a


def logits_cmp(ref, eng, T, tokens=None, label="logits"):
    lr = load_logits(ref, T); le = load_logits(eng, T)
    t = min(len(lr), len(le))
    out = []
    kl = np.zeros(t); top = np.zeros(t, dtype=bool); nr = ne = 0.0
    tk = np.fromfile(tokens, dtype=np.int32) if tokens else None
    for a in range(0, t, 64):
        b = min(t, a + 64)
        r = lr[a:b].astype(np.float64); e = le[a:b].astype(np.float64)
        pr, pe = lsm(r), lsm(e)
        kl[a:b] = (np.exp(pr) * (pr - pe)).sum(-1)
        top[a:b] = r.argmax(-1) == e.argmax(-1)
        if tk is not None:
            for i in range(a, b):
                if i + 1 < len(tk):
                    nr += -pr[i - a, tk[i + 1]]; ne += -pe[i - a, tk[i + 1]]
    s = (f"{label}: T {t}, mean KLD(ref || engine) {kl.mean():.3e} (max {kl.max():.3e}), top-1 {100 * top.mean():.2f} %"
         f" ({int(top.sum())}/{t})")
    if tk is not None:
        n = min(t, len(tk) - 1)
        s += f", next-token NLL ref {nr / n:.4f} engine {ne / n:.4f} ({100 * (ne - nr) / nr:+.2f} %)"
    print(s)
    return kl, top


def main():
    T = int(sys.argv[sys.argv.index("--T") + 1]) if "--T" in sys.argv else None
    if sys.argv[1] == "logits":   # cmp_dump.py logits REF ENG [--T n] [--tokens F] [--label L]
        tok = sys.argv[sys.argv.index("--tokens") + 1] if "--tokens" in sys.argv else None
        lab = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "logits"
        logits_cmp(sys.argv[2], sys.argv[3], T, tok, lab)
        return
    eng, ref = sys.argv[1], sys.argv[2]
    llama = "--llama" in sys.argv
    names = (sys.argv[sys.argv.index("--names") + 1].split(",") if "--names" in sys.argv else
             ["attn_norm", "mixer", "attn_out", "attn_residual", "ffn_norm", "ffn_out", "l_out"])
    if llama:
        names = [n for n in names if n != "mixer"]
    print(f"{'layer':>5} " + " ".join(f"{n:>13}" for n in names))
    worst = {n: (0.0, -1) for n in names}
    for il in range(NL):
        row = []
        att = il in FULL
        for n in names:
            en, rn, dim = n, n, E
            if n == "mixer":
                en = rn = "att_gated" if att else "lin_gated"; dim = 4096
            if llama:
                rn = {"attn_out": "attn_output" if att else "linear_attn_out", "ffn_norm": "attn_post_norm"}.get(n, n)
            a = load(eng, f"{en}-{il}", dim, T)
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
    eq = tot = eq15 = tot15 = 0
    gaps = []
    for il in range(NL):
        a = load(eng, f"topk-{il}", 8, T)
        r = load(ref, f"topk-{il}", 8, T)
        if r is None:
            r = load(ref, f"ffn_moe_topk-{il}", 8, T)
        if a is None or r is None:
            continue
        rl = load(ref, f"router_logits-{il}", 256, T)
        t = min(len(a), len(r))
        for i in range(t):
            same = set(a[i].tolist()) == set(r[i].tolist())
            eq += same; tot += 1
            if 1 <= il <= 5:
                eq15 += same; tot15 += 1
            if not same and rl is not None:
                srt = np.sort(rl[i].astype(np.float64))[::-1]
                gaps.append((il, i, float(srt[7] - srt[8])))
    if tot:
        print(f"router top-8 sets equal: {eq}/{tot} = {100.0 * eq / tot:.2f} %; layers 1-5: {eq15}/{tot15} = "
              f"{100.0 * eq15 / max(tot15, 1):.2f} %")
        if gaps:
            g = np.array([x[2] for x in gaps])
            print(f"  mismatches: {len(g)}; reference 8th-9th logit gap < 1e-2: {(g < 1e-2).sum()}; largest gaps: "
                  + ", ".join(f"L{x[0]} t{x[1]} {x[2]:.2e}" for x in sorted(gaps, key=lambda x: -x[2])[:5]))
    a = load(eng, "result_norm", E, T); r = load(ref, "result_norm", E, T)
    if a is not None and r is not None:
        t = min(len(a), len(r))
        print(f"result_norm: rel RMS {rel(a[:t], r[:t]):.3e}")
    if "--logits" in sys.argv:
        i = sys.argv.index("--logits")
        tok = sys.argv[sys.argv.index("--tokens") + 1] if "--tokens" in sys.argv else None
        logits_cmp(sys.argv[i + 1], sys.argv[i + 2], T, tok)


if __name__ == "__main__":
    main()
