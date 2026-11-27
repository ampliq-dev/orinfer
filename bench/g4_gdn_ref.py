#!/usr/bin/env python3
"""Reference data for bench/g4_gdn_test.cu (the GigaChat4 Gated DeltaNet block, gdn.cuh).

The reference is the spec's FP64 implementation itself: gigachat4_ref.gdn_layer (orinfer-gref,
tools/ref/gigachat4_ref.py), called with a weights object whose projection matrices are column selectors
of the block input. The input "x" handed to gdn_layer is then the concatenated projection output
[qkv 8192 | z 4096 | beta logits 32 | alpha 32] (iface.h GDN_PROJ) and the "ssm_out" selector is the identity,
so gdn_layer returns exactly the vector the engine block outputs (the gated, normed o, before ssm_out).
Conv taps, ssm_a, dt_bias, ssm_norm are the real tensors of the layer (dequantized by gguf-py as the
reference does). The inputs are rounded to f32 first (what the engine block receives) and promoted back to
f64, so a comparison measures the kernel's arithmetic only.

  g4_gdn_ref.py unit  <s1 dumpdir> <outdir>   every GDN layer: proj rows rebuilt from the reference run's own
                                              dumps (lin_qkv, lin_z; beta/alpha logits = attn_norm x W^T),
                                              reference outputs, state and conv rows at checkpoints
  g4_gdn_ref.py drift <s1 dumpdir> <outdir> <case> <layer> <N>
                                              N synthetic steps; case "real": iid Gaussian rows with the
                                              per-channel mean/std of the layer's real rows; case "slow":
                                              same, with decays forced to exp(g), g in [-0.01, -0.0005], and
                                              beta logits ~ N(3, 0.5) (long memory, the worst case for drift)
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("GREF", "/data/orinfer-gref/tools/ref"))
import gigachat4_ref as R  # noqa: E402

MODEL = os.environ.get("G4_MODEL", "/data/models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf")
GDN_LAYERS = [il for il in range(32) if il not in R.FULL]
P_QKV, P_Z, P_B, P_A, P_N = 0, 8192, 12288, 12320, 12352


class Sel:
    """x @ Sel.T == x[:, lo:hi] (numpy defers to __rmatmul__ because __array_ufunc__ is None)."""
    __array_ufunc__ = None

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    @property
    def T(self):
        return self

    def __rmatmul__(self, x):
        return x[:, self.lo:self.hi]


class FW:
    def __init__(self, w, il):
        self.w, self.b = w, f"blk.{il}."
        self.sel = {"attn_qkv.weight": Sel(P_QKV, P_Z), "attn_gate.weight": Sel(P_Z, P_B),
                    "ssm_beta.weight": Sel(P_B, P_A), "ssm_alpha.weight": Sel(P_A, P_N),
                    "ssm_out.weight": Sel(0, 4096)}

    def get(self, n):
        k = n[len(self.b):]
        return self.sel[k] if k in self.sel else self.w.get(n)


class NoDump:
    level = "min"   # gdn_layer keeps no per-token snapshots at this level

    def __call__(self, *a, **k):
        pass


nodump = NoDump()


def small_weights(w, il):
    b = f"blk.{il}."
    conv = w.get(b + "ssm_conv1d.weight").reshape(8192, 4)
    a = w.get(b + "ssm_a").reshape(-1)
    dtb = w.get(b + "ssm_dt.bias").reshape(-1)
    nrm = w.get(b + "ssm_norm.weight").reshape(-1)
    return np.concatenate([conv.reshape(-1), a, dtb, nrm]).astype(np.float32)


def run_ref(w, il, proj64):
    """token by token through gdn_layer; returns o [T,4096] and the final state"""
    fw = FW(w, il)
    st = R.GDNState()
    o = np.zeros((proj64.shape[0], 4096))
    for t in range(proj64.shape[0]):
        o[t] = R.gdn_layer(fw, f"blk.{il}.", proj64[t:t + 1], st, nodump, il)[0]
    return o, st


def build_proj(w, d, il):
    T = np.fromfile(d / f"lin_beta-{il}.f64").size // 32
    qkv = np.fromfile(d / f"lin_qkv-{il}.f64").reshape(T, 8192)
    z = np.fromfile(d / f"lin_z-{il}.f64").reshape(T, 4096)
    xn = np.fromfile(d / f"attn_norm-{il}.f64").reshape(T, 2560)
    b = xn @ w.get(f"blk.{il}.ssm_beta.weight").T
    a = xn @ w.get(f"blk.{il}.ssm_alpha.weight").T
    return np.concatenate([qkv, z, b, a], axis=1)


def cmd_unit(d, out):
    d, out = Path(d), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    w = R.W(MODEL)
    T = np.fromfile(d / "lin_beta-0.f64").size // 32
    ckpts = list(range(T)) if T <= 32 else sorted(set([0, 1, 2, 9, 69, T - 1]))
    np.array(ckpts, dtype=np.int32).tofile(out / "ckpts.i32")
    for il in GDN_LAYERS:
        proj = build_proj(w, d, il)
        # sanity: the selector call on the unrounded rows reproduces the reference run's own dump
        o64, st64 = run_ref(w, il, proj)
        gated = np.fromfile(d / f"lin_gated-{il}.f64").reshape(T, 4096)
        if (d / f"lin_ssm_states-{il}.f64").exists():   # unit set: snapshots [T+1] (before / after every token)
            s_dump = np.fromfile(d / f"lin_ssm_states-{il}.f64").reshape(T + 1, 32, 128, 128)[T]
        else:
            s_dump = np.fromfile(d / f"lin_ssm_state-{il}.f64").reshape(32, 128, 128)
        e_sel = np.abs(o64 - gated).max() / np.abs(gated).max()
        e_st = np.abs(st64.S - s_dump).max() / np.abs(s_dump).max()
        p32 = proj.astype(np.float32)
        p32.tofile(out / f"proj-{il}.f32")
        small_weights(w, il).tofile(out / f"w-{il}.f32")
        fw = FW(w, il)
        st = R.GDNState()
        x = p32.astype(np.float64)
        o = np.zeros((T, 4096))
        for t in range(T):
            o[t] = R.gdn_layer(fw, f"blk.{il}.", x[t:t + 1], st, nodump, il)[0]
            if t in ckpts:
                st.S.tofile(out / f"ref_S-{il}-t{t}.f64")
                st.conv.tofile(out / f"ref_conv-{il}-t{t}.f64")
        o.tofile(out / f"ref_o-{il}.f64")
        e_in = np.sqrt(((o - gated) ** 2).sum() / (gated ** 2).sum())
        print(f"layer {il:2d}: T={T} selector-vs-dump max rel {e_sel:.1e} (state {e_st:.1e}); "
              f"f32-rounded inputs change o by relRMS {e_in:.2e}; |S| max {np.abs(st.S).max():.3f}; "
              f"g range [{(R.softplus(x[:, P_A:P_N] + w.get(f'blk.{il}.ssm_dt.bias').reshape(-1)) * w.get(f'blk.{il}.ssm_a').reshape(-1)).min():.3f}, "
              f"{(R.softplus(x[:, P_A:P_N] + w.get(f'blk.{il}.ssm_dt.bias').reshape(-1)) * w.get(f'blk.{il}.ssm_a').reshape(-1)).max():.4f}]",
              flush=True)
        w.drop()


def cmd_drift(d, out, case, il, N):
    d, out = Path(d), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    w = R.W(MODEL)
    real = build_proj(w, d, il)
    mu, sd = real.mean(0), real.std(0) + 1e-6
    rng = np.random.default_rng(1234 + il)
    proj = mu + sd * rng.standard_normal((N, P_N))
    if case == "slow":
        a = w.get(f"blk.{il}.ssm_a").reshape(-1)
        dtb = w.get(f"blk.{il}.ssm_dt.bias").reshape(-1)
        g = rng.uniform(-0.01, -0.0005, size=(N, 32))
        sp = g / a                                    # softplus(alpha + dtb) = g / a  (> 0)
        proj[:, P_A:P_N] = np.log(np.expm1(sp)) - dtb
        proj[:, P_B:P_A] = rng.normal(3.0, 0.5, size=(N, 32))
    p32 = proj.astype(np.float32)
    pre = out / f"drift-{case}-"
    p32.tofile(str(pre) + "proj.f32")
    small_weights(w, il).tofile(str(pre) + "w.f32")
    ckpts = [c for c in [0, 9, 99, 255, 511, 1023, 2047, 3071, 4095, 8191] if c < N]
    if ckpts[-1] != N - 1:
        ckpts.append(N - 1)
    np.array(ckpts, dtype=np.int32).tofile(str(pre) + "ckpts.i32")
    fw = FW(w, il)
    st = R.GDNState()
    x = p32.astype(np.float64)
    o = np.zeros((N, 4096))
    for t in range(N):
        o[t] = R.gdn_layer(fw, f"blk.{il}.", x[t:t + 1], st, nodump, il)[0]
        if t in ckpts:
            st.S.tofile(str(pre) + f"ref_S-t{t}.f64")
    o.tofile(str(pre) + "ref_o.f64")
    print(f"drift {case} layer {il}: N={N}, |S| max at end {np.abs(st.S).max():.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "unit":
        cmd_unit(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "drift":
        cmd_drift(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
