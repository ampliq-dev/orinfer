#!/usr/bin/env python3
"""FP64 reference forward of Inkling-2-Mini (inkling2_loop) over the GGUF's exactly dequantized blocks.

The numerical arbiter of DESIGN §8.2: slow, one prompt call from an empty state, no KV cache reuse.
Semantics follow llama.cpp beb9d49 src/models/inkling2.cpp and inkling2-loop.cpp (read, not run).

usage: inkling2_ref.py <model.gguf> <tokens.i32> <n_tokens> <outdir>
writes <outdir>/l_out-<slot>.f64 ([T, 2304]) per visit, result_norm.f64, logits.f32 ([T, 200058]).
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/data/deps/gguf-py")
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

N_EMBD, N_HEAD, N_KV, HD = 2304, 24, 8, 128
N_REL, EXTENT, N_SWA, N_CONV = 16, 1024, 1024, 4
EPS = 1e-6
QK_CLIP, REL_CLIP = 22.627416610717773, 8.0
LOG_FLOOR, LOG_ALPHA = 8192, 0.10000000149011612
SITU_B, SITU_LB, W_SCALE = 4.0, 25.0, 8.0
SOFTCAP, V_UNPAD = 30.0, 200058
N_PHYS, CORE0, CORE1, PASSES, BLOCK = 24, 6, 18, 3, 6
SWA = [True, True, True, True, True, False] * 4
C_TOT = 2 * N_KV * HD + 2 * N_EMBD  # conv history channels: K | V | attn-out | ffn-out


class W:
    def __init__(self, path):
        self.r = GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}
        self.cache = {}

    def get(self, name):
        if name not in self.cache:
            t = self.t[name]
            self.cache[name] = dequantize(t.data, t.tensor_type).astype(np.float32)
        return self.cache[name]

    def has(self, name):
        return name in self.t

    def rows(self, name, idx):
        t = self.t[name]
        return dequantize(t.data[idx], t.tensor_type).astype(np.float64)

    def expert(self, name, e):
        key = (name, e)
        if key not in self.cache:
            t = self.t[name]
            wt = dequantize(t.data[e], t.tensor_type).astype(np.float32)
            sname = name[:-len(".weight")] + ".scale"  # per-expert scale (NVFP4 experts), applied to the weight
            if sname in self.t:
                wt = wt * np.float32(np.asarray(self.t[sname].data, dtype=np.float32).reshape(-1)[e])
            self.cache[key] = wt
        return self.cache[key]


def rms(x, w=None):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return y * w if w is not None else y


def clip(x, scale, t):
    if scale is not None:
        x = x * scale
    n = np.sqrt((x * x).sum(-1, keepdims=True))
    return x / np.maximum(n, t) * t


def mm(wmat, x):  # wmat (out, in) f32, x (T, in) f64
    return x @ wmat.astype(np.float64).T


def mix(blocks, cur, query):
    """depth attention: states [b..., cur] normalized, queries (n_q, E) -> (n_q, T, E)"""
    states = np.stack([rms(b) for b in blocks] + [rms(cur)], axis=0)  # (S, T, E)
    q = query.astype(np.float64)
    if q.ndim == 1:
        q = q[None]
    sc = np.einsum("ste,qe->qts", states, q) / np.sqrt(N_EMBD)
    sc -= sc.max(-1, keepdims=True)
    p = np.exp(sc)
    p /= p.sum(-1, keepdims=True)
    return np.einsum("qts,ste->qte", p, states)


class Model:
    def __init__(self, w):
        self.w = w
        self.hist = {}  # slot -> (3, C_TOT) zeros at start

    def convolve(self, slot, cur, weight, dyn, off):
        T, C = cur.shape
        h = self.hist.setdefault(slot, np.zeros((N_CONV - 1, C_TOT)))
        x = np.concatenate([h[:, off:off + C], cur], axis=0)  # (3+T, C)
        wc = weight.astype(np.float64)  # (C, 4)
        out = np.zeros_like(cur)
        for k in range(N_CONV):
            out += x[k:k + T] * wc[:, k]
        if dyn is not None:
            nh = dyn.shape[1] // N_CONV
            d = dyn.reshape(T, nh, N_CONV)
            for lag in range(N_CONV):
                win = x[N_CONV - 1 - lag:N_CONV - 1 - lag + T].reshape(T, nh, C // nh)
                out += (win * d[:, :, lag:lag + 1]).reshape(T, C)
        h[:, off:off + C] = x[-(N_CONV - 1):]
        return (cur + out) / np.sqrt((2 if dyn is not None else 1) * N_CONV + 1)

    def control(self, cur, msg, il, c):
        w = self.w
        g = np.concatenate([rms(cur), rms(msg)], axis=-1)
        names = ["q", "k", "v", "ffn"]
        g = mm(w.get(f"blk.{il}.loop_{names[c]}_ctrl_down.weight"), g)
        gain = np.tanh(mm(w.get(f"blk.{il}.loop_{names[c]}_ctrl_gain.weight"), g))
        forget = np.tanh(mm(w.get(f"blk.{il}.loop_{names[c]}_ctrl_forget.weight"), g))
        return cur - forget * cur + gain * msg

    def layer(self, slot, il, ip, cur, blocks, pos, tau, messages=None):
        w = self.w
        T = cur.shape[0]
        b = f"blk.{il}."
        swa = SWA[il]
        inpSA = cur
        inputs = [cur, cur, cur]
        if w.has(b + "attn_res_query.weight"):
            mixed = mix(blocks, cur, w.get(b + "attn_res_query.weight"))
            inputs = [mixed[0 if swa else j] for j in range(3)]
        if messages is not None:
            inputs = [self.control(inputs[j], messages[j], il, j) for j in range(3)]
        if swa:
            inputs = [rms(x, w.get(b + "attn_norm.weight")) for x in inputs]
        else:
            inputs = [rms(inputs[0], w.get(b + "attn_q_inp_norm.weight")),
                      rms(inputs[1], w.get(b + "attn_k_inp_norm.weight")),
                      rms(inputs[2], w.get(b + "attn_v_inp_norm.weight"))]
        Q = mm(w.get(b + "attn_q.weight"), inputs[0])
        Kp = mm(w.get(b + "attn_k.weight"), inputs[1])
        Vp = mm(w.get(b + "attn_v.weight"), inputs[2])
        dk = None if swa else mm(w.get(b + "attn_k_conv_proj.weight"), inputs[1])
        dv = None if swa else mm(w.get(b + "attn_v_conv_proj.weight"), inputs[2])
        K = self.convolve(slot, Kp, w.get(b + "attn_k_conv.weight"), dk, 0)
        V = self.convolve(slot, Vp, w.get(b + "attn_v_conv.weight"), dv, N_KV * HD)
        R = mm(w.get(b + "attn_rel.weight"), inputs[0])
        Q = clip(Q.reshape(T, N_HEAD, HD), w.get(b + "attn_q_clip.weight"), QK_CLIP)
        K = clip(K.reshape(T, N_KV, HD), None, QK_CLIP)
        V = rms(V.reshape(T, N_KV, HD))
        R = clip(R.reshape(T, N_HEAD, N_REL), w.get(b + "attn_rel_clip.weight"), REL_CLIP)
        if not swa:
            Q = Q * tau[:, None, None]
            R = R * tau[:, None, None]
        if os.environ.get("REF_QKV"):
            for nm, arr in (("Qcur", Q), ("Kcur", K), ("Vcur", V), ("Rcur", R)):
                arr.tofile(Path(os.environ["REF_QKV"]) / f"{nm}-{slot}.f64")
        sinks = mm(w.get(b + "attn_sink_proj.weight"), inputs[0])  # (T, H)
        table = np.concatenate([w.get(b + "attn_rel_bias.weight").astype(np.float64),
                                np.zeros((1, N_REL))], axis=0)  # (EXTENT+1, 16)
        tab = np.einsum("dr,thr->thd", table, R) - sinks[:, :, None]  # (T, H, EXTENT+1)
        dist = pos[:, None] - pos[None, :]  # (Tq, Tk)
        idx = np.where((dist >= 0) & (dist < EXTENT), dist, EXTENT)
        masked = dist < 0
        if swa:
            masked |= dist >= N_SWA
        out = np.zeros((T, N_HEAD, HD))
        for h in range(N_HEAD):
            kh = h // (N_HEAD // N_KV)
            s = (Q[:, h] @ K[:, kh].T) / np.sqrt(HD)
            s = s + np.take_along_axis(tab[:, h, :], idx, axis=1)
            s = np.where(masked, -np.inf, s)
            m = np.maximum(s.max(-1, keepdims=True), 0.0)  # zero sink logit
            p = np.exp(s - m)
            den = p.sum(-1, keepdims=True) + np.exp(-m)
            out[:, h] = (p / den) @ V[:, kh]
        att = out.reshape(T, N_HEAD * HD)
        att = att / (1 + np.exp(-mm(w.get(b + "attn_gate.weight"), inputs[0])))
        att = self.convolve(slot, mm(w.get(b + "attn_output.weight"), att), w.get(b + "attn_post_conv.weight"),
                            None, 2 * N_KV * HD)
        if ip % BLOCK == 0:
            blocks.append(inpSA)
            cur = att
        else:
            cur = inpSA + att
        ffn_inp = cur
        x = mix(blocks, cur, w.get(b + "ffn_res_query.weight"))[0]
        if messages is not None:
            x = self.control(x, messages[3], il, 3)
        x = rms(x, w.get(b + "ffn_norm.weight"))
        logits = mm(w.get(b + "ffn_gate_inp.weight"), x)
        probs = 1 / (1 + np.exp(-logits))
        sel = probs + w.get(b + "exp_probs_b.bias").astype(np.float64)
        moe = np.zeros_like(x)
        topk = np.zeros((T, 8), dtype=np.int32)
        forced = None
        if os.environ.get("REF_FORCE_TOPK"):  # teacher-forced routing from an lldump directory
            forced = np.fromfile(Path(os.environ["REF_FORCE_TOPK"]) / f"ffn_moe_topk-{slot}.c0.i32",
                                 dtype=np.int32).reshape(-1, 8)
        for t in range(T):
            e_ids = np.argsort(-sel[t], kind="stable")[:8] if forced is None else forced[t]
            topk[t] = e_ids
            wts = probs[t, e_ids]
            wts = wts / (wts.sum() + 1e-20) * W_SCALE
            for e, we in zip(e_ids, wts):
                gu = w.expert(b + "ffn_gate_up_exps.weight", e).astype(np.float64) @ x[t]
                g, u = gu[:1152], gu[1152:]
                a = SITU_B * np.tanh(g / SITU_B) / (1 + np.exp(-g)) * SITU_LB * np.tanh(u / SITU_LB)
                moe[t] += we * (w.expert(b + "ffn_down_exps.weight", e).astype(np.float64) @ a)
        y = self.convolve(slot, moe, w.get(b + "ffn_post_conv.weight"), None, 2 * N_KV * HD + N_EMBD)
        return ffn_inp + y, topk


def main():
    path, tok_path, n, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
    outdir.mkdir(parents=True, exist_ok=True)
    toks = np.fromfile(tok_path, dtype=np.int32)[:n]
    w = W(path)
    m = Model(w)
    T = len(toks)
    pos = np.arange(T)
    tau = 1 + LOG_ALPHA * np.log(np.maximum(1.0, (pos + 1.0) / LOG_FLOOR))
    cur = rms(w.rows("token_embd.weight", toks), w.get("token_embd_norm.weight"))
    blocks = []

    def visit(slot, il, ip, cur, blocks, messages=None):
        out, topk = m.layer(slot, il, ip, cur, blocks, pos, tau, messages)
        out.astype(np.float64).tofile(outdir / f"l_out-{slot}.f64")
        topk.tofile(outdir / f"topk-{slot}.i32")
        print(f"slot {slot:2d} (phys {il:2d}) done", flush=True)
        visit.n += 1
        if visit.n >= int(os.environ.get("REF_STOP", "999")):
            sys.exit(0)
        return out
    visit.n = 0

    for il in range(CORE0):
        cur = visit(il, il, il, cur, blocks)
    prelude, prelude_blocks = cur, list(blocks)
    for p in range(PASSES):
        msgs = None
        if p > 0:
            bank = blocks[len(prelude_blocks) + 1:]
            bank_out = cur
            cur, blocks = prelude, list(prelude_blocks)
        for ip in range(CORE0, CORE1):
            slot = ip if p == 0 else N_PHYS + (p - 1) * (CORE1 - CORE0) + (ip - CORE0)
            msgs = None
            if p > 0:
                mq = w.get(f"blk.{ip}.loop_msg_query.weight")
                msgs = list(mix(bank, bank_out, mq))
            cur = visit(slot, ip, ip, cur, blocks, msgs)
    for il in range(CORE1, N_PHYS):
        cur = visit(il, il, il, cur, blocks)
    x = rms(mix(blocks, cur, w.get("output_res_query.weight"))[0], w.get("output_norm.weight"))
    x.tofile(outdir / "result_norm.f64")
    t = w.t["output.weight"]
    logits = np.zeros((T, V_UNPAD), dtype=np.float32)
    for r0 in range(0, V_UNPAD, 16384):
        r1 = min(V_UNPAD, r0 + 16384)
        wr = dequantize(t.data[r0:r1], t.tensor_type).astype(np.float64)
        logits[:, r0:r1] = (SOFTCAP * np.tanh((x @ wr.T) / SOFTCAP)).astype(np.float32)
    logits.tofile(outdir / "logits.f32")
    print("done", T, "tokens")


if __name__ == "__main__":
    main()
