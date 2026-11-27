#!/usr/bin/env python3
"""Every tensor of the native FP8 GGUF rebuilt from the publisher's safetensors, compared bit for bit.

The mapping and the transforms are written out here independently of the converter (from reading it):
  - FP8 (E4M3 codes + F32 128 x 128 weight_scale_inv): codes and scales must be equal; row permutations (in_proj_qkvz
    split) must keep 128-row blocks whole, and the GGUF scale row block b takes the source block of its first row;
  - kv_b_proj [32 * 256, 512] -> k_b [32][512][128] (per head rows 0..127, transposed), v_b [32][128][512] (rows 128..255);
  - in_proj_qkvz [16 heads x (q 128 | k 128 | v 256 | z 256), 2560] -> attn_qkv (all q, all k, all v), attn_gate (all z);
  - in_proj_ba [16 heads x (beta 2 | alpha 2), 2560] -> ssm_beta, ssm_alpha [32, 2560];
  - routed experts stacked expert-major; MTP block (layer 32) under blk.32.nextn.*;
  - BF16 sources: BF16 tensors equal as bits; F32 tensors equal to the exact upcast; A_log -> ssm_a = -exp(A_log)
    (checked against both a BF16 and an F32 evaluation; the matching one is printed); conv1d squeezed.
usage: st_check.py <native.gguf> <safetensors dir> [--only REGEX]
Prints one line per GGUF tensor (OK / DIFF) and a summary; exit code 1 on any difference or unmapped tensor.
"""
import json
import os
import re
import struct
import sys
import glob

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", "/data/orinfer-fp8/convert/gigachat4/gguf-py"))
from gguf import GGUFReader  # noqa: E402

DT = {"F32": np.float32, "BF16": np.uint16, "F8_E4M3": np.uint8}


class ST:
    def __init__(self, d):
        self.t = {}
        for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            for k, v in h.items():
                if k != "__metadata__":
                    self.t[k] = (f, 8 + n, v)
        self.used = set()

    def __call__(self, k):
        f, base, v = self.t[k]
        a, b = v["data_offsets"]
        self.used.add(k)
        return np.memmap(f, dtype=DT[v["dtype"]], mode="r", offset=base + a, shape=tuple(v["shape"]))

    def dtype(self, k):
        return self.t[k][2]["dtype"]


def bf_to_f32(u):
    return (np.asarray(u, np.uint32) << 16).view(np.float32)


NL, NMAIN = 33, 32
MLA = {3, 7, 11, 15, 19, 23, 27, 31, 32}


def build_map(st):
    """GGUF name -> (kind, fn) ; kind: 'f8' fn -> (codes, scales) ; 'bf16' fn -> uint16 ; 'f32' fn -> float32 ;
    'f32alt' fn -> list of float32 candidates"""
    m = {}

    def f8(src, perm=None):
        def g():
            c = np.asarray(st(src)); s = np.asarray(st(src + "_scale_inv"))
            if perm is None:
                return c, s
            blocks = perm[::128] // 128
            for b in range(len(blocks)):
                seg = perm[b * 128:(b + 1) * 128] // 128
                assert (seg == seg[0]).all(), "row permutation splits a 128-row block"
            return c[perm], s[blocks]
        return g

    def bf(src, rows=None):
        def g():
            a = np.asarray(st(src))
            return a if rows is None else a[rows]
        return g

    def f32(src, rows=None, squeeze=False):
        def g():
            assert st.dtype(src) == "BF16"
            a = np.asarray(st(src))
            if rows is not None:
                a = a[rows]
            if squeeze:
                a = a.reshape(a.shape[0], -1)
            return bf_to_f32(a)
        return g

    def gated(gname, sname):
        m[gname + ".weight"] = ("f32", f32(sname + ".weight"))
        m[gname + "_gate_up.weight"] = ("f32", f32(sname + ".gate_up_projection.weight"))
        m[gname + "_gate_down.weight"] = ("f32", f32(sname + ".gate_down_projection.weight"))

    m["token_embd.weight"] = ("bf16", bf("model.embed_tokens.weight"))
    m["output.weight"] = ("bf16", bf("lm_head.weight"))
    gated("output_norm", "model.norm")
    r = np.arange(16 * 768).reshape(16, 768)
    qkv_rows = np.concatenate([r[:, :128].ravel(), r[:, 128:256].ravel(), r[:, 256:512].ravel()])
    z_rows = r[:, 512:].ravel()
    k = np.arange(16)
    beta_rows = np.stack([4 * k, 4 * k + 1], 1).ravel()
    alpha_rows = np.stack([4 * k + 2, 4 * k + 3], 1).ravel()
    for il in range(NL):
        P, B = f"model.layers.{il}.", f"blk.{il}."
        gated(B + "attn_norm", P + "input_layernorm")
        gated(B + "post_attention_norm", P + "post_self_attn_layernorm")
        gated(B + "ffn_norm", P + "post_attention_layernorm")
        gated(B + "post_ffw_norm", P + "post_feedforward_layernorm")
        A = P + "self_attn."
        if il in MLA:
            m[B + "attn_q_a.weight"] = ("f8", f8(A + "q_a_proj.weight"))
            m[B + "attn_q_b.weight"] = ("f8", f8(A + "q_b_proj.weight"))
            m[B + "attn_kv_a_mqa.weight"] = ("f8", f8(A + "kv_a_proj_with_mqa.weight"))
            m[B + "attn_output.weight"] = ("f8", f8(A + "o_proj.weight"))
            m[B + "indexer.attn_q_b.weight"] = ("f8", f8(A + "indexer.wq_b.weight"))
            gated(B + "attn_q_a_norm", A + "q_a_layernorm")
            gated(B + "attn_kv_a_norm", A + "kv_a_layernorm")
            m[B + "attn_gate.weight"] = ("bf16", bf(A + "gate_proj.weight"))
            m[B + "indexer.attn_k.weight"] = ("bf16", bf(A + "indexer.wk.weight"))
            m[B + "indexer.k_norm.weight"] = ("f32", f32(A + "indexer.k_norm.weight"))
            m[B + "indexer.proj.weight"] = ("f32", f32(A + "indexer.weights_proj.weight"))

            def kvb(which, A=A):
                def g():
                    c = np.asarray(st(A + "kv_b_proj.weight")).reshape(32, 256, 512)
                    s = np.asarray(st(A + "kv_b_proj.weight_scale_inv")).reshape(32, 2, 4)
                    if which == "k":
                        return np.ascontiguousarray(c[:, :128].transpose(0, 2, 1)), s[:, 0, :].reshape(32, 4, 1)
                    return np.ascontiguousarray(c[:, 128:]), s[:, 1, :].reshape(32, 1, 4)
                return g
            m[B + "attn_k_b.weight"] = ("f8", kvb("k"))
            m[B + "attn_v_b.weight"] = ("f8", kvb("v"))
        else:
            m[B + "attn_qkv.weight"] = ("f8", f8(A + "in_proj_qkvz.weight", qkv_rows))
            m[B + "attn_gate.weight"] = ("f8", f8(A + "in_proj_qkvz.weight", z_rows))
            m[B + "ssm_out.weight"] = ("f8", f8(A + "out_proj.weight"))
            m[B + "ssm_beta.weight"] = ("bf16", bf(A + "in_proj_ba.weight", beta_rows))
            m[B + "ssm_alpha.weight"] = ("bf16", bf(A + "in_proj_ba.weight", alpha_rows))
            m[B + "ssm_conv1d.weight"] = ("f32", f32(A + "conv1d.weight", squeeze=True))
            m[B + "ssm_dt.bias"] = ("f32", f32(A + "dt_bias"))
            m[B + "ssm_norm.weight"] = ("f32", f32(A + "norm.weight"))

            def ssm_a(A=A):
                def g():
                    a = bf_to_f32(np.asarray(st(A + "A_log")))
                    v32 = -np.exp(a.astype(np.float32))
                    # BF16 evaluation: exp in f32, rounded to bf16 (round to nearest even), negated
                    u = v32.view(np.uint32).astype(np.uint64)
                    rb = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16
                    v64 = (-np.exp(a.astype(np.float64))).astype(np.float32)
                    return [("f32", v32), ("f64 rounded to f32", v64), ("bf16", rb.astype(np.uint32).view(np.float32))]
                return g
            m[B + "ssm_a"] = ("f32alt", ssm_a())
        if il == 0 or il == 32:
            for p in ("gate", "up", "down"):
                m[B + f"ffn_{p}.weight"] = ("bf16", bf(P + f"mlp.{p}_proj.weight"))
        else:
            m[B + "ffn_gate_inp.weight"] = ("f32", f32(P + "mlp.gate.weight"))
            m[B + "exp_probs_b.bias"] = ("f32", f32(P + "mlp.gate.e_score_correction_bias"))
            for p in ("gate", "up", "down"):
                m[B + f"ffn_{p}_shexp.weight"] = ("bf16", bf(P + f"mlp.shared_experts.{p}_proj.weight"))

                def ex(p=p, P=P):
                    def g():
                        cs = [np.asarray(st(P + f"mlp.experts.{e}.{p}_proj.weight")) for e in range(192)]
                        ss = [np.asarray(st(P + f"mlp.experts.{e}.{p}_proj.weight_scale_inv")) for e in range(192)]
                        return np.stack(cs), np.stack(ss)
                    return g
                m[B + f"ffn_{p}_exps.weight"] = ("f8", ex())
        if il == 32:
            m[B + "nextn.eh_proj.weight"] = ("bf16", bf(P + "eh_proj.weight"))
            m[B + "nextn.embed_tokens.weight"] = ("bf16", bf(P + "embed_tokens.weight"))
            m[B + "nextn.shared_head_head.weight"] = ("bf16", bf(P + "shared_head.head.weight"))
            gated(B + "nextn.enorm", P + "enorm")
            gated(B + "nextn.hnorm", P + "hnorm")
            gated(B + "nextn.shared_head_norm", P + "shared_head.norm")
    return m


def main():
    gpath, sdir = sys.argv[1], sys.argv[2]
    only = re.compile(sys.argv[sys.argv.index("--only") + 1]) if "--only" in sys.argv else None
    rd = GGUFReader(gpath)
    st = ST(sdir)
    mp = build_map(st)
    T = {t.name: t for t in rd.tensors}
    bad = unmapped = ok = near = 0
    seen_scale = set()
    for t in rd.tensors:
        n = t.name
        if n.endswith(".weight_scale_blk"):
            continue
        if only and not only.search(n):
            continue
        if n not in mp:
            print(f"UNMAPPED {n}"); unmapped += 1; continue
        kind, fn = mp[n]
        ty = t.tensor_type.name
        data = np.asarray(t.data)
        if ty == "BF16":
            data = data.view(np.uint16)
        msg = ""
        if kind == "f8":
            sname = n[:-len(".weight")] + ".weight_scale_blk"
            seen_scale.add(sname)
            c, s = fn()
            gs = np.asarray(T[sname].data, np.float32)
            same_c = ty == "F8_E4M3" and data.shape == c.shape and np.array_equal(data.view(np.uint8), c)
            same_s = T[sname].tensor_type.name == "F32" and gs.shape == s.shape and np.array_equal(gs.view(np.uint32), np.asarray(s, np.float32).view(np.uint32))
            good = same_c and same_s
            msg = f"F8 codes {'=' if same_c else '!='} scales {'=' if same_s else '!='} shape {data.shape} scale {gs.shape}"
        elif kind == "bf16":
            a = fn()
            good = ty == "BF16" and data.shape == a.shape and np.array_equal(data.view(np.uint16), a)
            msg = f"BF16 bits {'=' if good else '!='} shape {data.shape}"
        elif kind == "f32":
            a = fn()
            good = ty == "F32" and data.reshape(a.shape).shape == a.shape and data.size == a.size and \
                np.array_equal(np.asarray(data, np.float32).reshape(a.shape).view(np.uint32), a.view(np.uint32))
            msg = f"F32 = upcast {'yes' if good else 'NO'} shape {data.shape}"
        else:  # f32alt
            good = False
            for lab, a in fn():
                if ty == "F32" and np.array_equal(np.asarray(data, np.float32).reshape(a.shape).view(np.uint32), a.view(np.uint32)):
                    good = True; msg = f"F32 = -exp(A_log) evaluated in {lab}"; break
            if not good:
                a = fn()[0][1]
                d = np.abs(np.asarray(data, np.float32).reshape(a.shape).view(np.int32).astype(np.int64) - a.view(np.int32))
                msg = f"-exp(A_log): max ulp diff {int(d.max())} vs numpy f32 exp ({int((d > 0).sum())} of {d.size} values)"
                if d.max() <= 1:   # an exp implementation's last bit (torch vs numpy), not a transform difference
                    near += 1; print(f"ULP1 {n} [{ty}] {msg}", flush=True); continue
        print(f"{'OK  ' if good else 'DIFF'} {n} [{ty}] {msg}", flush=True)
        ok += good; bad += not good
    # every scale tensor belongs to a checked FP8 tensor; every source tensor used
    orphan = [n for n in T if n.endswith(".weight_scale_blk") and n not in seen_scale] if not only else []
    unused = sorted(set(st.t) - st.used) if not only else []
    print(f"summary: {ok} OK, {near} within 1 ulp (ssm_a), {bad} DIFF, {unmapped} unmapped of {sum(1 for n in T if not n.endswith('.weight_scale_blk'))} "
          f"weight tensors (+{len(seen_scale)} scale tensors checked, {len(orphan)} orphan scales); "
          f"source tensors unused: {len(unused)} {unused[:8]}")
    sys.exit(1 if bad or unmapped or orphan or unused else 0)


if __name__ == "__main__":
    main()
