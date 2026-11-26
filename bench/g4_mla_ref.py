#!/usr/bin/env python3
"""Inputs and FP64 reference data for bench/g4_mla_test.cu (GigaChat4 sparse MLA block).

Uses the reference implementation tools/ref/gigachat4_ref.py of branch gigachat4-ref (env G4REF, default
/data/orinfer-gref/tools/ref) for weights (gguf-py dequantization, FP64) and primitives.

  proj <gguf> <dumpdir> <outdir> [--layers 3,7,...]
      For every MLA layer: the block input proj-<L>.f32 [T][6400] = the first concatenated projection of the
      reference's attn_norm-<L>.f64 (q_a | kv_a | gate | indexer k | indexer w, FP64 matvec, rounded to f32),
      and mla_q_abs-<L>.f64 [T][32][512] = q_nope_h k_b[h]^T from the reference's mla_q_nope (the absorbed query
      the kernels compute; the reference itself runs the per-head form).
  deep <gguf> <layer> <n> <outdir> [--mode iid|real] [--dumps DIR] [--R 8] [--seed S]
      Synthetic cache of n positions + R query rows at positions n .. n+R-1. Cache rows are computed with the
      layer's real weights from synthetic attention inputs x (iid: GatedNorm(attn_norm) of N(0,1) vectors;
      real: rows of the reference's attn_norm dump of the layer + 25 % noise); query rows are rows of the dump.
      Writes kv16 [n+R][576] f16, ik16 [n+R][128] f16 (FP64 values rounded once), proj.f32 [R][6400], and the FP64
      reference for each query row (spec formulas, per-head attention): ref_scores.f64 [R][n+R] (-inf beyond the
      row's position), ref_sel.i32 [R][2048] (ascending positions), ref_gated.f64 [R][4096].
"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("G4REF", "/data/orinfer-gref/tools/ref"))
import gigachat4_ref as G  # noqa: E402


def layer_w(w, L):
    b = f"blk.{L}."
    return b, {k: w.get(b + k + ".weight") for k in
               ("attn_q_a", "attn_kv_a_mqa", "attn_gate", "indexer.attn_k", "indexer.proj")}


def projection(w, L, x):
    b, m = layer_w(w, L)
    return np.concatenate([x @ m["attn_q_a"].T, x @ m["attn_kv_a_mqa"].T, x @ m["attn_gate"].T,
                           x @ m["indexer.attn_k"].T, x @ m["indexer.proj"].T], axis=1)


def cmd_proj(a):
    w = G.W(a.model)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    for L in [int(s) for s in a.layers.split(",")]:
        x = np.fromfile(Path(a.dumpdir) / f"attn_norm-{L}.f64").reshape(-1, G.E)
        T = x.shape[0]
        p = projection(w, L, x)
        assert p.shape[1] == 6400
        p.astype(np.float32).tofile(out / f"proj-{L}.f32")
        qn = np.fromfile(Path(a.dumpdir) / f"mla_q_nope-{L}.f64").reshape(T, G.NH, G.DN)
        wkb = w.get(f"blk.{L}.attn_k_b.weight")          # [32, 512, 128]: wkb[h][c][d]
        np.einsum("thd,hcd->thc", qn, wkb).tofile(out / f"mla_q_abs-{L}.f64")
        print(f"layer {L}: T {T}", flush=True)
        w.drop()


def cmd_deep(a):
    w = G.W(a.model)
    L, n, R = a.layer, a.n, a.R
    b = f"blk.{L}."
    rng = np.random.default_rng(a.seed)
    Wkva = w.get(b + "attn_kv_a_mqa.weight"); Wik = w.get(b + "indexer.attn_k.weight")
    ikn = w.get(b + "indexer.k_norm.weight").reshape(-1)
    dump = np.fromfile(Path(a.dumps) / f"attn_norm-{L}.f64").reshape(-1, G.E)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    N = n + R
    kv16 = np.zeros((N, 576), np.float16)
    ik16 = np.zeros((N, 128), np.float16)
    C = np.zeros((N, 512)); KR = np.zeros((N, 64)); IK = np.zeros((N, 128))
    sd = dump.std(0)

    def rows_x(p0, p1):
        if p0 >= n:                                   # query rows: real rows of the dump
            return dump[a.q0 + p0 - n:a.q0 + p1 - n]
        m = p1 - p0
        if a.mode == "iid":
            return G.gnorm(w, rng.standard_normal((m, G.E)), b + "attn_norm")
        idx = rng.integers(0, dump.shape[0], m)
        return dump[idx] + 0.25 * sd * rng.standard_normal((m, G.E))

    ch = 4096
    for p0 in list(range(0, n, ch)) + [n]:
        p1 = min(p0 + ch, n) if p0 < n else N
        x = rows_x(p0, p1)
        pos = np.arange(p0, p1)[:, None]
        kv = x @ Wkva.T
        c = G.gnorm(w, kv[:, :512], b + "attn_kv_a_norm") * G.ALPHA_KV
        kr = G.rope_interleaved(kv[:, 512:], pos)
        ik = G.rope_neox_partial(G.rms(x @ Wik.T, ikn), pos)
        C[p0:p1], KR[p0:p1], IK[p0:p1] = c, kr, ik
        print(f"cache rows {p1}/{N}", flush=True)
    kv16[:, :512] = C.astype(np.float16); kv16[:, 512:] = KR.astype(np.float16); ik16[:] = IK.astype(np.float16)
    kv16.tofile(out / "kv16.bin"); ik16.tofile(out / "ik16.bin")
    xq = dump[a.q0:a.q0 + R]
    projection(w, L, xq).astype(np.float32).tofile(out / "proj.f32")
    # FP64 reference for each query row (spec §6, §6.2; the same formulas as gigachat4_ref.mla_layer)
    Wqa = w.get(b + "attn_q_a.weight"); Wqb = w.get(b + "attn_q_b.weight"); Wiqb = w.get(b + "indexer.attn_q_b.weight")
    Wg = w.get(b + "attn_gate.weight"); Wiw = w.get(b + "indexer.proj.weight")
    wkb = w.get(b + "attn_k_b.weight"); wvb = w.get(b + "attn_v_b.weight")
    scores = np.full((R, N), -np.inf); sels = np.full((R, 2048), -1, np.int32); gated = np.zeros((R, 4096))
    for r in range(R):
        p = n + r
        x = xq[r]
        qr = G.gnorm(w, (x @ Wqa.T)[None], b + "attn_q_a_norm")[0] * G.ALPHA_Q
        q = (qr @ Wqb.T).reshape(G.NH, G.DN + G.DR)
        qn, qp = q[:, :G.DN], G.rope_interleaved(q[:, G.DN:], p)
        iq = G.rope_neox_partial((qr @ Wiqb.T).reshape(G.NIH, G.DIH), p)
        iw = (x @ Wiw.T) / math.sqrt(G.NIH * G.DIH)
        sc = (np.maximum(iq @ IK[:p + 1].T, 0.0) * iw[:, None]).sum(0)
        scores[r, :p + 1] = sc
        sel = G.select_topk(sc, 2048)
        sels[r, :len(sel)] = sel
        kn = np.einsum("sc,hcd->shd", C[sel], wkb); vv = np.einsum("sc,hdc->shd", C[sel], wvb)
        lg = (np.einsum("hd,shd->hs", qn, kn) + qp @ KR[sel].T) * G.ATTN_SCALE
        lg -= lg.max(-1, keepdims=True)
        pr = np.exp(lg); pr /= pr.sum(-1, keepdims=True)
        o = np.einsum("hs,shd->hd", pr, vv).reshape(-1)
        gated[r] = o * G.sigmoid(x @ Wg.T)
        print(f"query row {r} (pos {p}) done", flush=True)
    scores.tofile(out / "ref_scores.f64"); sels.tofile(out / "ref_sel.i32"); gated.tofile(out / "ref_gated.f64")
    (out / "meta.txt").write_text(f"{L} {n} {R}\n")


def cmd_fromunit(a):
    """Convert a reference sparse-case dump (gigachat4_ref.py sparse-case) into the deep-case format."""
    w = G.W(a.model)
    L, d = a.layer, Path(a.dumpdir)
    rd = lambda nm, *sh: np.fromfile(d / f"{nm}-{L}.f64").reshape(*sh)
    c = rd("sc_cache_c", -1, 512); kr = rd("sc_cache_krope", -1, 64); ik = rd("sc_cache_ik", -1, 128)
    n = c.shape[0]
    xq = rd("sc_x_q", -1, G.E); R = xq.shape[0]
    rows = rd("mla_cache_row", R, 576); ikq = rd("idx_k", R, 128)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    kv16 = np.concatenate([np.concatenate([c, kr], 1), rows]).astype(np.float16)
    np.concatenate([ik, ikq]).astype(np.float16).tofile(out / "ik16.bin"); kv16.tofile(out / "kv16.bin")
    projection(w, L, xq).astype(np.float32).tofile(out / "proj.f32")
    rd("idx_score", R, n + R).tofile(out / "ref_scores.f64")
    np.fromfile(d / f"sel-{L}.i32", dtype=np.int32).tofile(out / "ref_sel.i32")
    rd("mla_gated", R, 4096).tofile(out / "ref_gated.f64")
    (out / "meta.txt").write_text(f"{L} {n} {R}\n")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("proj"); p.add_argument("model"); p.add_argument("dumpdir"); p.add_argument("outdir")
    p.add_argument("--layers", default=",".join(str(l) for l in G.FULL))
    d = sp.add_parser("deep"); d.add_argument("model"); d.add_argument("layer", type=int); d.add_argument("n", type=int)
    d.add_argument("outdir"); d.add_argument("--mode", default="iid", choices=["iid", "real"])
    d.add_argument("--dumps", default="/data/orinfer-gref-out/s1"); d.add_argument("--R", type=int, default=8)
    d.add_argument("--q0", type=int, default=100); d.add_argument("--seed", type=int, default=1)
    u = sp.add_parser("fromunit"); u.add_argument("model"); u.add_argument("layer", type=int); u.add_argument("dumpdir")
    u.add_argument("outdir")
    a = ap.parse_args()
    {"proj": cmd_proj, "deep": cmd_deep, "fromunit": cmd_fromunit}[a.cmd](a)


if __name__ == "__main__":
    main()
