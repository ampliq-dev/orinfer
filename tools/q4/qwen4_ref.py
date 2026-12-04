#!/usr/bin/env python3
"""FP64 reference forward pass of GGUF arch "qwen4exp" (Qwen4-35B-A3B) on the quantized weights as stored.

Semantics follow llama.cpp (commit beb9d49): src/models/qwen4exp.cpp plus the helpers it calls; see REF.md next to
this file for the op-by-op spec with file:line references. Every weight is dequantized with gguf-py and promoted to
float64; all arithmetic is float64. Dumps are stored as float32 .npy (int32 for ids).

Execution: layer by layer over the whole sequence (causal, positions 0..T-1, recurrent state and KV start empty).
The recurrences (short convolutions, delta rule) run token by token; row-independent projections are batched.

usage:
  qwen4_ref.py <tokens.txt> <outdir> [--model SPLIT1.gguf] [--ple SPLIT2.gguf] [--mtp] [--layers N]
               [--logits-rows N] [--min-dump]
  tokens.txt: whitespace/comma separated token ids (llama-tokenize --ids output is accepted).

--mtp: after the trunk, run the MTP block (blk.40) the way llama.cpp's draft-mtp driver feeds it
  (common/speculative.cpp process(): each token k is paired with the trunk's h_nextn row k-1, the first token with a
  zero row): MTP row i (i = 0..T-1) gets token tok[i] at position i and h = H[i-1] (H[-1] = 0), where H is the trunk's
  final hc-wide residual [T, 4*2048] (before the head mixer). Row T is the first real draft step: token = greedy
  argmax of the trunk logits at row T-1, h = H[T-1], position T. MTP logits row i predicts token i+1 (row T predicts
  the token after the greedy next token). The MTP block has its own KV/indexer cache over rows 0..T.
"""
import argparse
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", "/data/llama.cpp/gguf-py"))

MODEL_DIR = os.environ.get("QWEN4_DIR", "/data/models/qwen4-35b-a3b")
DEF_SPLIT1 = MODEL_DIR + "/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
DEF_SPLIT2 = MODEL_DIR + "/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"


# ---------------------------------------------------------------- primitives
def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(0.0, x)


def softmax(x):
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(-1, keepdims=True)


class HP:
    """hyperparameters, read from the GGUF metadata (load_arch_hparams, qwen4exp.cpp:26-172)."""

    def __init__(self, m):
        a = m["general.architecture"]
        assert a == "qwen4exp", a
        g = lambda k, d=None: m.get(f"{a}.{k}", d)
        self.E = g("embedding_length")
        self.NL_ALL = g("block_count")
        self.NNEXTN = g("nextn_predict_layers", 0)
        self.NL = self.NL_ALL - self.NNEXTN
        self.NH = g("attention.head_count")
        self.NKV = g("attention.head_count_kv")
        self.HD = g("attention.key_length")
        assert g("attention.value_length") == self.HD
        self.EPS = float(g("attention.layer_norm_rms_epsilon"))
        self.NROT = g("rope.dimension_count")
        self.ROPE_BASE = float(g("rope.freq_base"))
        self.SECTIONS = list(g("rope.dimension_sections"))
        self.NE = g("expert_count")
        self.TOPK = g("expert_used_count")
        self.NFF = g("expert_feed_forward_length")
        self.NFF_SH = g("expert_shared_feed_forward_length")
        self.EW_SCALE = float(g("expert_weights_scale", 0.0) or 0.0)
        self.ATT_SCALE = float(g("attention.scale", 0.0) or 0.0)
        self.KCONV = g("ssm.conv_kernel")
        self.DK = g("ssm.state_size")            # head_k_dim = head_v_dim
        self.NK = g("ssm.group_count")           # key heads
        self.NV = g("ssm.time_step_rank")        # value heads
        assert g("ssm.inner_size") == self.NV * self.DK
        rec = g("attention.recurrent_layers")
        if rec is None:
            fai = g("full_attention_interval", 4)
            rec = [(i < self.NL) and ((i + 1) % fai != 0) for i in range(self.NL_ALL)]
        self.RECR = [bool(x) for x in rec]
        self.HC = g("hyper_connection.count")
        self.HC_LR = g("hyper_connection.low_rank")
        self.IDX_NH = g("attention.indexer.head_count")
        self.IDX_D = g("attention.indexer.key_length")
        self.IDX_TOPK = g("attention.indexer.top_k")
        cr = g("attention.compress_ratios")
        self.CR = [int(x) for x in (cr if isinstance(cr, list) else [cr] * self.NL_ALL)]
        kp = sorted(set(r for r in self.CR if r > 0))
        assert len(kp) <= 1, kp
        self.KPOOL = kp[0] if kp else 0
        if self.KPOOL:
            assert self.KPOOL > 1 and self.IDX_TOPK % self.KPOOL == 0
        pl = g("ple.layers")
        self.PLE_LAYERS = [] if pl is None else ([pl] if not isinstance(pl, list) else list(pl))
        assert len(self.PLE_LAYERS) <= 1
        if self.PLE_LAYERS:
            self.PLE_NGRAM = g("ple.ngram_size")
            self.PLE_HPG = g("ple.heads_per_ngram")
            self.PLE_KCONV = g("ple.conv_kernel")
            self.PLE_EOS = g("ple.eos_token_id")
            self.PLE_IMG = g("ple.image_token_id", 0)
            self.PLE_HD = g("embedding_length_per_layer_input")
            self.PLE_NH = (self.PLE_NGRAM - 1) * self.PLE_HPG
            self.PLE_MULT = [int(x) for x in g("ple.layer_multipliers")]
            self.PLE_OFF = [int(x) for x in g("ple.head_offsets")]
            self.PLE_VOC = [int(x) for x in g("ple.head_vocab_sizes")]
            assert len(self.PLE_MULT) >= self.PLE_NGRAM and len(self.PLE_OFF) >= self.PLE_NH
            for i in self.PLE_LAYERS:
                assert self.RECR[i], "PLE layer must be a linear-attention layer"
        self.V = None  # set from token_embd

    def summary(self):
        d = {k: v for k, v in self.__dict__.items() if k.isupper() and k not in ("RECR", "CR")}
        d["attn_layers"] = [i for i in range(self.NL_ALL) if not self.RECR[i]]
        d["qsa_layers"] = [i for i in range(self.NL_ALL) if self.CR[i] > 0]
        return d


# ---------------------------------------------------------------- weights
def read_meta(r):
    meta = {}
    for f in r.fields.values():
        try:
            if len(f.types) and f.types[0].name == "STRING" and len(f.data) == 1:
                v = bytes(f.parts[f.data[0]]).decode("utf-8", "replace")
            elif f.name in ("tokenizer.ggml.tokens",):
                v = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
            elif f.name.startswith("tokenizer.ggml.") and len(f.data) > 1000:
                v = None
            else:
                v = [f.parts[i].tolist() for i in f.data]
                v = [x[0] if isinstance(x, list) and len(x) == 1 else x for x in v]
                if len(v) == 1 and not (len(f.types) and f.types[0].name == "ARRAY"):
                    v = v[0]
                elif len(v) == 1 and len(f.types) and f.types[0].name == "ARRAY":
                    v = [v[0]]
        except Exception:
            v = None
        meta[f.name] = v
    return meta


class W:
    """tensors of all split files; dequantized float64, cached until drop()."""

    def __init__(self, paths):
        from gguf import GGUFReader
        from gguf.quants import dequantize
        self._deq = dequantize
        self.readers = [GGUFReader(p) for p in paths]
        self.t = {}
        for r in self.readers:
            for t in r.tensors:
                self.t[t.name] = t
        self.meta = read_meta(self.readers[0])
        self.cache = {}

    def has(self, n):
        return n in self.t

    def deq(self, data, ttype):
        return self._deq(np.asarray(data), ttype).astype(np.float64)

    def get(self, n):
        if n not in self.cache:
            t = self.t[n]
            self.cache[n] = self.deq(t.data, t.tensor_type)
        return self.cache[n]

    def vec(self, n):
        return self.get(n).reshape(-1)

    def rows(self, n, idx):
        t = self.t[n]
        return self.deq(t.data[np.asarray(idx)], t.tensor_type)

    def expert(self, n, e):
        t = self.t[n]
        return self.deq(t.data[e], t.tensor_type)

    def ne(self, n):
        return [int(x) for x in self.t[n].shape]

    def drop(self):
        self.cache.clear()
        import mmap
        for r in self.readers:
            try:
                r.data._mmap.madvise(mmap.MADV_DONTNEED)
            except Exception:
                pass


# ---------------------------------------------------------------- dumper
class Dumper:
    def __init__(self, outdir, minimal=False, prefix=""):
        self.d = Path(outdir)
        self.d.mkdir(parents=True, exist_ok=True)
        self.minimal = minimal
        self.prefix = prefix
        self.acc = [0]
        self.only = None

    def __call__(self, name, arr, il=None, dtype=np.float32, essential=False):
        if self.minimal and not essential:
            return
        if self.only is not None and self.prefix + name not in self.only:
            return
        fn = f"{self.prefix}{name}" + (f"-{il:02d}" if il is not None else "") + ".npy"
        a = np.ascontiguousarray(arr, dtype=dtype)
        np.save(self.d / fn, a)
        self.acc[0] += a.nbytes

    @property
    def nbytes(self):
        return self.acc[0]

    def sub(self, prefix):
        s = Dumper.__new__(Dumper)
        s.d, s.minimal, s.prefix, s.acc, s.only = self.d, self.minimal, self.prefix + prefix, self.acc, self.only
        return s


# ---------------------------------------------------------------- model
class Model:
    def __init__(self, w, hp):
        self.w, self.hp = w, hp
        E = hp.E
        self.EPS = hp.EPS
        # IMROPE angle table: frequency i (0..NROT/2-1) uses base^(-2i/NROT) (ops.cpp:6503); with text positions
        # (p, p, p, 0) every section reads p (ops.cpp:6387-6396, sections [11,11,10,0] never select the 4th).
        self.inv_freq = hp.ROPE_BASE ** (-np.arange(0, hp.NROT, 2, dtype=np.float64) / hp.NROT)
        self.rope_axis = self._imrope_axis()
        assert self.w.ne("token_embd.weight")[0] == E
        hp.V = self.w.ne("token_embd.weight")[1]
        self.out_name = "output.weight" if w.has("output.weight") else "token_embd.weight"

    # -- helpers
    def rms(self, x, wt=None):
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + self.EPS)
        return y * wt if wt is not None else y

    def l2n(self, x):
        # build_gdn_l2_norm (models.h:14): rms_norm(x, eps/n) / sqrt(n) == x / sqrt(sum x^2 + eps)
        return x / np.sqrt((x * x).sum(-1, keepdims=True) + self.EPS)

    def mm(self, n, x):
        return x @ self.w.get(n).T

    def gamma_hc(self, n):
        """[n_embd, hc] gamma stored flat -> numpy [hc, E] (row s = stream s)."""
        return self.w.vec(n).reshape(self.hp.HC, self.hp.E)

    def _imrope_axis(self):
        sec = self.hp.SECTIONS
        ax = np.zeros(self.hp.NROT // 2, dtype=np.int64)
        sect_dims = sum(sec)
        for i in range(self.hp.NROT // 2):
            s = i % sect_dims
            if s % 3 == 1 and s < 3 * sec[1]:
                ax[i] = 1
            elif s % 3 == 2 and s < 3 * sec[2]:
                ax[i] = 2
            elif s % 3 == 0 and s < 3 * sec[0]:
                ax[i] = 0
            else:
                ax[i] = 3
        return ax

    def rope(self, x, pos):
        """x [..., T, H, D] with pos [T] (text: all 4 M-RoPE components = p, except the 4th = 0 which no section
        reads). NEOX-style pairs (i, i + NROT/2) on dims 0..NROT-1, dims >= NROT pass through."""
        pos = np.asarray(pos, dtype=np.float64)
        p4 = np.stack([pos, pos, pos, np.zeros_like(pos)], -1)       # [T, 4]
        ang = p4[:, self.rope_axis] * self.inv_freq[None, :]         # [T, NROT/2]
        c = np.cos(ang)[:, None, :]
        s = np.sin(ang)[:, None, :]
        h = self.hp.NROT // 2
        out = x.copy()
        a, b = x[..., 0:h], x[..., h:2 * h]
        out[..., 0:h] = a * c - b * s
        out[..., h:2 * h] = a * s + b * c
        return out

    # -- hyper-connections (build_hc_mix / build_hc_combine, qwen4exp.cpp:352-450)
    def hc_mix(self, x, n_norm, n_down, n_up, n_inject=None, n_down_inject=None):
        hp = self.hp
        T = x.shape[0]
        xn = self.rms(x) * self.gamma_hc(n_norm)[None]                # [T, hc, E]
        flat = xn.reshape(T, hp.HC * hp.E)
        inject = None
        if n_down_inject is not None and self.w.has(n_down_inject):
            li = self.mm(n_down_inject, flat) / hp.HC
            n_lo = li.shape[1] - hp.HC
            lo, inject = li[:, :n_lo], li[:, n_lo:]
        else:
            lo = self.mm(n_down, flat) / hp.HC
            if n_inject is not None:
                inject = self.mm(n_inject, flat) / hp.HC
        gate = self.mm(n_up, silu(lo))                                # [T, hc*E]
        gated = flat * sigmoid(gate)
        mixed = gated.reshape(T, hp.HC, hp.E).mean(1)
        return mixed, inject

    @staticmethod
    def hc_combine(res, block_out, inject):
        return res + (2.0 * sigmoid(inject))[:, :, None] * block_out[:, None, :]

    # -- PLE (build_inp_ple / set_input / build_ple, qwen4exp.cpp:1266-1513)
    def ple_rows(self, toks):
        hp = self.hp
        M = (1 << 64) - 1
        T = len(toks)
        n_prev = hp.PLE_NGRAM - 1
        idx = np.zeros((T, hp.PLE_NH), dtype=np.int64)
        for i in range(T):
            ctx = [int(toks[i])]
            cut = False
            for s in range(1, hp.PLE_NGRAM):
                t = int(toks[i - s]) if (i - s >= 0 and not cut) else -1
                cut = cut or t < 0 or t == hp.PLE_EOS
                ctx.append(hp.PLE_EOS if cut else t)
            for n in range(2, hp.PLE_NGRAM + 1):
                mixed = (ctx[0] * hp.PLE_MULT[0]) & M
                for j in range(1, n):
                    mixed ^= (ctx[j] * hp.PLE_MULT[j]) & M
                base = (n - 2) * hp.PLE_HPG
                for gq in range(hp.PLE_HPG):
                    h = base + gq
                    idx[i, h] = mixed % hp.PLE_VOC[h] + hp.PLE_OFF[h]
        return idx

    def ple(self, il, toks, hidden, dump):
        hp, w = self.hp, self.w
        T = hidden.shape[0]
        E, HC = hp.E, hp.HC
        b = f"blk.{il}."
        idx = self.ple_rows(toks)
        emb = w.rows("per_layer_token_embd.weight", idx.reshape(-1)).reshape(T, hp.PLE_NH * hp.PLE_HD)
        if w.has("per_layer_token_embd.scale"):
            emb = emb * float(w.vec("per_layer_token_embd.scale")[0])
        key = self.mm(b + "ple_key.weight", emb).reshape(T, HC, E)
        value = self.mm(b + "ple_value.weight", emb)                  # [T, E]
        key = self.rms(key) * self.gamma_hc(b + "ple_norm_key.weight")[None]
        query = self.rms(hidden) * self.gamma_hc(b + "ple_norm_query.weight")[None]
        s = (key * query).sum(-1) / math.sqrt(E)                      # [T, hc]
        mag = np.sqrt(np.clip(np.abs(s), 1e-6, None))
        gate = sigmoid(np.sign(s) * mag)
        gated = value[:, None, :] * gate[:, :, None]                  # [T, hc, E]
        normalized = (self.rms(gated) * self.gamma_hc(b + "ple_norm_conv.weight")[None]).reshape(T, HC * E)
        cw = w.get(b + "ple_conv1d.weight")                           # [hc*E, K]
        K, dil = hp.PLE_KCONV, hp.PLE_NGRAM
        conv = np.zeros_like(normalized)
        for k in range(K):
            sh = (K - 1 - k) * dil                                    # tap k reads sh positions back
            if sh == 0:
                conv += normalized * cw[:, k][None]
            elif sh < T:
                conv[sh:] += normalized[:-sh] * cw[:, k][None]
        conv = silu(conv).reshape(T, HC, E)
        out = hidden + (gated + conv)
        dump("ple_rows", idx, il, dtype=np.int32)
        dump("ple_gate", gate, il)
        dump("ple_gated_value", gated, il)
        dump("ple_conv_out", conv, il)
        dump("ple_out", out, il, essential=True)
        return out

    # -- Gated DeltaNet (build_layer_attn_linear, qwen4exp.cpp:1087-1217)
    def gdn(self, il, x, dump):
        hp, w = self.hp, self.w
        T = x.shape[0]
        b = f"blk.{il}."
        NK, NV, DK = hp.NK, hp.NV, hp.DK
        n_qkv = 2 * NK * DK + NV * DK
        if w.has(b + "attn_qkv_gate.weight"):
            qkvz = self.mm(b + "attn_qkv_gate.weight", x)
            qkv, z = qkvz[:, :n_qkv], qkvz[:, n_qkv:]
        else:
            qkv, z = self.mm(b + "attn_qkv.weight", x), self.mm(b + "attn_gate.weight", x)
        if w.has(b + "ssm_beta_alpha.weight"):
            ba = self.mm(b + "ssm_beta_alpha.weight", x)
            beta_raw, alpha = ba[:, :NV], ba[:, NV:2 * NV]
        else:
            beta_raw, alpha = self.mm(b + "ssm_beta.weight", x), self.mm(b + "ssm_alpha.weight", x)
        beta = sigmoid(beta_raw)
        g = softplus(alpha + w.vec(b + "ssm_dt.bias")) * w.vec(b + "ssm_a")   # ssm_a = -exp(A_log)
        cw = w.get(b + "ssm_conv1d.weight")                           # [C, K], column K-1 multiplies the newest row
        K = hp.KCONV
        pad = np.concatenate([np.zeros((K - 1, n_qkv)), qkv], 0)
        conv = np.zeros_like(qkv)
        for k in range(K):
            conv += pad[k:k + T] * cw[:, k][None]
        conv = silu(conv)
        q = self.l2n(conv[:, :NK * DK].reshape(T, NK, DK))
        k_ = self.l2n(conv[:, NK * DK:2 * NK * DK].reshape(T, NK, DK))
        v = conv[:, 2 * NK * DK:].reshape(T, NV, DK)
        kh = np.arange(NV) % NK                                       # ops.cpp:11354 iq1 = iv1 % neq1
        S = np.zeros((NV, DK, DK))                                    # S[h][i_k][j_v]
        core = np.zeros((T, NV, DK))
        scale = 1.0 / math.sqrt(DK)
        for t in range(T):
            qt, kt = q[t][kh], k_[t][kh]
            S = S * np.exp(g[t])[:, None, None]
            kv = np.einsum("hij,hi->hj", S, kt)
            delta = (v[t] - kv) * beta[t][:, None]
            S = S + kt[:, :, None] * delta[:, None, :]
            core[t] = np.einsum("hij,hi->hj", S, qt) * scale
        o = self.rms(core, w.vec(b + "ssm_norm.weight")) * sigmoid(z.reshape(T, NV, DK))
        out = self.mm(b + "ssm_out.weight", o.reshape(T, NV * DK))
        dump("gdn_core", core.reshape(T, -1), il)
        return out

    # -- QSA indexer (build_qsa_sel, qwen4exp.cpp:813-948; inputs llama-memory-hybrid-idx.cpp:750-1003)
    def qsa_select(self, il, x, pos, dump):
        hp, w = self.hp, self.w
        T = x.shape[0]
        b = f"blk.{il}."
        kp = hp.KPOOL
        D = hp.IDX_D
        n_pool = T // kp                                              # complete blocks, in sequence order
        k_raw = self.mm(b + "indexer.k_proj.weight", x)              # [T, D], cached raw (no norm, no rope)
        pooled = k_raw[:n_pool * kp].reshape(n_pool, kp, D).mean(1)
        pooled = self.rms(pooled, w.vec(b + "indexer.k_norm.weight"))
        pooled = self.rope(pooled[:, None, :], pos[0:n_pool * kp:kp])[:, 0]   # first member's position
        q = self.mm(b + "indexer.q_proj.weight", x).reshape(T, hp.IDX_NH, D)
        q = self.rms(q, w.vec(b + "indexer.q_norm.weight"))
        q = self.rope(q, pos)
        dots = np.einsum("thd,jd->thj", q, pooled)
        score = np.maximum(dots, 0.0).sum(1) / math.sqrt(D)          # [T, n_pool]
        nvis = (np.arange(T) + 1) // kp                               # visible blocks per token
        vis = np.arange(n_pool)[None, :] < nvis[:, None]
        score = np.where(vis, score, -np.inf)
        n_top_cap = hp.IDX_TOPK // kp
        allowed = np.zeros((T, T), dtype=bool)
        pool_keep = np.zeros((T, n_pool), dtype=bool)
        sel_pools = np.full((T, min(n_pool, n_top_cap)), -1, dtype=np.int32)
        active = False
        for t in range(T):
            nv = int(nvis[t])
            if nv > n_top_cap:
                active = True
                order = np.lexsort((np.arange(nv), -score[t, :nv]))[:n_top_cap]   # ties: lower block first
                picked = np.sort(order)
            else:
                picked = np.arange(nv)
            sel_pools[t, :len(picked)] = picked
            pool_keep[t, picked] = True
            n_tail = (t + 1) % kp
            allowed[t, t - n_tail + 1:t + 1] = True
        allowed[:, :n_pool * kp] |= np.repeat(pool_keep, kp, axis=1)
        assert not (allowed & ~np.tril(np.ones((T, T), dtype=bool))).any()
        dump("idx_k_raw", k_raw, il)
        dump("idx_pooled_k", pooled, il)
        dump("idx_q", q.reshape(T, -1), il)
        dump("idx_score", score, il, essential=True)
        dump("idx_sel_pools", sel_pools, il, dtype=np.int32, essential=True)
        return allowed, active

    # -- gated full attention (build_layer_attn, qwen4exp.cpp:1010-1085)
    def attn(self, il, x, pos, kv, dump):
        """kv: dict holding this layer's cache rows (k, v, x) appended for this call (single call per sequence)."""
        hp, w = self.hp, self.w
        T = x.shape[0]
        b = f"blk.{il}."
        NH, NKV, HD = hp.NH, hp.NKV, hp.HD
        qsa = hp.KPOOL > 0 and hp.CR[il] > 0
        if qsa:
            allowed, active = self.qsa_select(il, x, pos, dump)
        else:
            allowed, active = np.tril(np.ones((T, T), dtype=bool)), False
        if w.has(b + "attn_q.weight"):
            qg = self.mm(b + "attn_q.weight", x)
            kr = self.mm(b + "attn_k.weight", x)
            vr = self.mm(b + "attn_v.weight", x)
        else:
            qkv = self.mm(b + "attn_qkv.weight", x)
            nq = NH * HD * 2
            qg, kr, vr = qkv[:, :nq], qkv[:, nq:nq + NKV * HD], qkv[:, nq + NKV * HD:]
        qg = qg.reshape(T, NH, 2 * HD)
        q = self.rms(qg[..., :HD], w.vec(b + "attn_q_norm.weight"))
        gate = qg[..., HD:].reshape(T, NH * HD)
        k = self.rms(kr.reshape(T, NKV, HD), w.vec(b + "attn_k_norm.weight"))
        v = vr.reshape(T, NKV, HD)
        q = self.rope(q, pos)
        k = self.rope(k, pos)
        scale = hp.ATT_SCALE if hp.ATT_SCALE != 0.0 else 1.0 / math.sqrt(HD)
        out = np.zeros((T, NH, HD))
        grp = NH // NKV
        for h in range(NH):
            kvh = h // grp
            lg = (q[:, h] @ k[:, kvh].T) * scale
            lg = np.where(allowed, lg, -np.inf)
            out[:, h] = softmax(lg) @ v[:, kvh]
        pre = out.reshape(T, NH * HD)
        att = pre * sigmoid(gate)
        y = self.mm(b + "attn_output.weight", att)
        dump("attn_pregate", pre, il)
        return y, active

    # -- MoE (build_layer_ffn, qwen4exp.cpp:1219-1264; build_moe_ffn llama-graph.cpp:2362-2700)
    def ffn(self, il, x, dump):
        hp, w = self.hp, self.w
        T = x.shape[0]
        b = f"blk.{il}."
        logits = self.mm(b + "ffn_gate_inp.weight", x)               # [T, NE]
        probs = softmax(logits)
        topk = np.zeros((T, hp.TOPK), dtype=np.int64)
        wts = np.zeros((T, hp.TOPK))
        for t in range(T):
            ids = np.lexsort((np.arange(hp.NE), -probs[t]))[:hp.TOPK]
            ws = probs[t, ids]
            topk[t] = ids
            wts[t] = ws / max(ws.sum(), 6.103515625e-5)
        if hp.EW_SCALE not in (0.0, 1.0):
            wts = wts * hp.EW_SCALE
        merged = w.has(b + "ffn_gate_up_exps.weight")
        out = np.zeros_like(x)
        for e in np.unique(topk):
            rows, slots = np.nonzero(topk == e)
            xe = x[rows]
            if merged:
                gu = xe @ w.expert(b + "ffn_gate_up_exps.weight", int(e)).T
                gg, uu = gu[:, :hp.NFF], gu[:, hp.NFF:]
            else:
                gg = xe @ w.expert(b + "ffn_gate_exps.weight", int(e)).T
                uu = xe @ w.expert(b + "ffn_up_exps.weight", int(e)).T
            ye = (silu(gg) * uu) @ w.expert(b + "ffn_down_exps.weight", int(e)).T
            out[rows] += wts[rows, slots][:, None] * ye
        if w.has(b + "ffn_up_shexp.weight"):
            sh = self.mm(b + "ffn_down_shexp.weight",
                         silu(self.mm(b + "ffn_gate_shexp.weight", x)) * self.mm(b + "ffn_up_shexp.weight", x))
            shg = sigmoid(x @ w.vec(b + "ffn_gate_inp_shexp.weight"))
            out = out + sh * shg[:, None]
        dump("router_topk", topk, il, dtype=np.int32, essential=True)
        dump("router_w", wts, il, essential=True)
        return out

    # -- one block
    def block(self, il, res, pos, toks, dump, kv=None):
        b = f"blk.{il}."
        hp = self.hp
        dump("l_in", res, il, essential=True)
        if il in hp.PLE_LAYERS:
            res = self.ple(il, toks, res, dump)
        cur, inj = self.hc_mix(res, b + "hc_attn_norm.weight", b + "hc_attn_down.weight", b + "hc_attn_up.weight",
                               b + "hc_attn_inject.weight", b + "hc_attn_down_inject.weight")
        dump("mix_in", cur, il, essential=True)
        dump("attn_inject", inj, il)
        active = False
        if hp.RECR[il]:
            out = self.gdn(il, cur, dump)
        else:
            out, active = self.attn(il, cur, pos, kv, dump)
        dump("mix_out", out, il, essential=True)
        res = self.hc_combine(res, out, inj)
        dump("l_mid", res, il)
        cur, inj = self.hc_mix(res, b + "hc_ffn_norm.weight", b + "hc_ffn_down.weight", b + "hc_ffn_up.weight",
                               b + "hc_ffn_inject.weight", b + "hc_ffn_down_inject.weight")
        dump("ffn_in", cur, il, essential=True)
        dump("ffn_inject", inj, il)
        out = self.ffn(il, cur, dump)
        dump("ffn_out", out, il, essential=True)
        res = self.hc_combine(res, out, inj)
        return res, active

    def head(self, res, prefix=""):
        mixed, _ = self.hc_mix(res, prefix + "hc_head_norm.weight" if prefix else "output_hc_norm.weight",
                               prefix + "hc_head_down.weight" if prefix else "output_hc_down.weight",
                               prefix + "hc_head_up.weight" if prefix else "output_hc_up.weight")
        return mixed

    def lm_head(self, x):
        t = self.w.t[self.out_name]
        V = self.hp.V
        logits = np.zeros((x.shape[0], V), dtype=np.float64)
        for r0 in range(0, V, 16384):
            r1 = min(V, r0 + 16384)
            logits[:, r0:r1] = x @ self.w.deq(t.data[r0:r1], t.tensor_type).T
        return logits

    def logits_stats(self, x, rows, rb=512):
        """logits in row blocks of rb (memory): returns (last `rows` rows or all, top5 ids, top5 values, lse)."""
        T = x.shape[0]
        r0 = 0 if rows is None or rows >= T else T - rows
        keep, top_i, top_v, lse = [], [], [], []
        for a in range(0, T, rb):
            lg = self.lm_head(x[a:a + rb])
            tp = np.argpartition(-lg, 5, axis=1)[:, :5]
            tp = np.take_along_axis(tp, np.argsort(-np.take_along_axis(lg, tp, 1), axis=1), 1)
            top_i.append(tp)
            top_v.append(np.take_along_axis(lg, tp, 1))
            mx = lg.max(1, keepdims=True)
            lse.append(mx[:, 0] + np.log(np.exp(lg - mx).sum(1)))
            lo = max(r0, a)
            if lo < a + lg.shape[0]:
                keep.append(lg[lo - a:].astype(np.float32))
        return np.concatenate(keep), np.concatenate(top_i), np.concatenate(top_v), np.concatenate(lse)

    def embed(self, toks):
        return self.w.rows("token_embd.weight", np.asarray(toks))


# ---------------------------------------------------------------- vocab decode (GPT-2 byte level BPE)
def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b_ in range(256):
        if b_ not in bs:
            bs.append(b_)
            cs.append(256 + n)
            n += 1
    return {chr(c): b_ for b_, c in zip(bs, cs)}


def detok(vocab, ids):
    bd = byte_decoder()
    out = bytearray()
    for i in ids:
        s = vocab[int(i)]
        if all(ch in bd for ch in s):
            out += bytes(bd[ch] for ch in s)
        else:
            out += s.encode()
    return out.decode("utf-8", "replace")


def rss_gb():
    with open("/proc/self/statm") as f:
        v = f.read().split()
    return int(v[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30


def peak_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def save_logits(dump, name, stats):
    keep, ti, tv, lse = stats
    dump(name, keep, essential=True)
    dump(name + "_top5", ti, dtype=np.int32, essential=True)
    dump(name + "_top5_val", tv, essential=True)
    dump(name + "_lse", lse, essential=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokens")
    ap.add_argument("outdir")
    ap.add_argument("--model", default=DEF_SPLIT1)
    ap.add_argument("--ple", default=DEF_SPLIT2)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--logits-rows", type=int, default=None, help="store only the last N logits rows (top5/lse "
                    "are stored for all rows)")
    ap.add_argument("--min-dump", action="store_true", help="essential dumps only")
    ap.add_argument("--only", default=None, help="comma list of dump base names (without -LL), e.g. "
                    "mix_in,router_topk,idx_sel_pools,logits")
    a = ap.parse_args()

    t0 = time.time()
    toks = np.array([int(x) for x in re.split(r"[\s,\[\]]+", Path(a.tokens).read_text()) if x], dtype=np.int64)
    T = len(toks)
    w = W([a.model] + ([a.ple] if a.ple and os.path.exists(a.ple) else []))
    hp = HP(w.meta)
    m = Model(w, hp)
    print("hparams:", hp.summary(), flush=True)
    vocab = w.meta.get("tokenizer.ggml.tokens")
    dump = Dumper(a.outdir, a.min_dump)
    if a.only:
        base = a.only.split(",")
        dump.only = set(base + [b_ + sfx for b_ in base if b_ in ("logits", "mtp_logits")
                                for sfx in ("_top5", "_top5_val", "_lse")])
    np.save(Path(a.outdir) / "tokens.npy", toks.astype(np.int32))
    pos = np.arange(T)

    x = m.embed(toks)
    dump("embd", x, essential=True)
    res = np.repeat(x[:, None, :], hp.HC, axis=1)                    # hc identical copies (qwen4exp.cpp:491-494)
    nl = hp.NL if a.layers is None else min(hp.NL, a.layers)
    qsa_active = {}
    for il in range(nl):
        res, act = m.block(il, res, pos, toks, dump)
        if not hp.RECR[il]:
            qsa_active[il] = act
        w.drop()
        print(f"layer {il:2d} {'GDN' if hp.RECR[il] else 'ATT'} |res| {np.sqrt((res * res).mean()):.4f} "
              f"{time.time() - t0:.0f}s rss {rss_gb():.2f} GB peak {peak_gb():.2f} GB", flush=True)
    dump("l_out_final", res, essential=True)
    print("QSA top-k selection active (any token):", qsa_active, flush=True)
    if nl < hp.NL:
        print("stopped after", nl, "layers")
        return
    H = res.reshape(T, -1)                                            # t_h_nextn
    hn = m.head(res)
    dump("result_norm", hn, essential=True)
    st = m.logits_stats(hn, a.logits_rows)
    save_logits(dump, "logits", st)
    w.drop()
    greedy = st[1][:, 0]
    print(f"logits done {time.time() - t0:.0f}s", flush=True)
    if vocab:
        print("prompt   :", repr(detok(vocab, toks)))
        print("greedy next token:", int(greedy[-1]), repr(detok(vocab, [greedy[-1]])))
        print("per-position greedy (teacher forced):", repr(detok(vocab, greedy)))
        print("top-1 == next prompt token at", int((greedy[:-1] == toks[1:]).sum()), "of", T - 1, "positions")

    if a.mtp and hp.NNEXTN:
        il = hp.NL
        b = f"blk.{il}."
        md = dump.sub("mtp_")
        mt = np.concatenate([toks, [greedy[-1]]])                     # rows 0..T
        mh = np.concatenate([np.zeros((1, H.shape[1])), H], 0)        # row i gets H[i-1], row 0 zero
        mpos = np.arange(T + 1)
        e = m.embed(mt)
        en = m.rms(e, w.vec(b + "nextn.enorm.weight"))
        hnm = m.rms(mh.reshape(T + 1, hp.HC, hp.E)) * m.gamma_hc(b + "nextn.hnorm.weight")[None]
        cat = np.concatenate([np.repeat(en[:, None, :], hp.HC, 1), hnm], -1)   # [T+1, hc, 2E], embedding half first
        r = cat @ w.get(b + "nextn.eh_proj.weight").T                 # [T+1, hc, E]
        md("in_tokens", mt, dtype=np.int32, essential=True)
        md("eh_proj", r)
        r, act = m.block(il, r, mpos, mt, md)
        md("h_nextn", r, essential=True)
        mhn = m.head(r, prefix=b + "nextn.")
        md("result_norm", mhn, essential=True)
        mst = m.logits_stats(mhn, a.logits_rows)
        save_logits(md, "logits", mst)
        mg = mst[1][:, 0]
        print("MTP: QSA selection active:", act)
        if vocab:
            print("MTP draft after greedy next:", int(mg[-1]), repr(detok(vocab, [mg[-1]])))
            # row i predicts token i+1 of the prompt (i+1 <= T-1)
            print("MTP row i top-1 == tok[i+1]:", int((mg[:T - 1] == toks[1:]).sum()), "of", T - 1,
                  "; == trunk greedy at row i:", int((mg[:T] == greedy).sum()), "of", T)
        w.drop()

    print(f"done {T} tokens {time.time() - t0:.0f}s peak RSS {peak_gb():.2f} GB dump {dump.nbytes / 2**20:.0f} MiB",
          flush=True)


if __name__ == "__main__":
    main()
