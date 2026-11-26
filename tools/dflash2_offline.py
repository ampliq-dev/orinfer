#!/usr/bin/env python3
"""Offline acceptance of the DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2) against the model's greedy continuation.

Inputs: `orinfer M slog --feat` logs (prompt + greedy continuation, the DSpark drafts of every position, and the
target features the drafters read: inputs of visits 5, 23, 41 and the final norm, as computed by the engine). The
DFlash2 forward follows the reference implementation (z-lab/dflash, dflash/model.py: DFlash2DraftModel, greedy
CandidateSelector path) in float32 on the CPU, with the target's input embedding (incl. Inkling's embedding norm)
and output head from the original checkpoint, candidates limited to the 200,058 real tokens (as the publisher's SGLang patch). For every position the
7-token DFlash2 draft is compared with the logged continuation; the DSpark drafts of the same positions give the
comparison. Prints acceptance per draft position (conditional and cumulative) and tokens per round at fixed draft
lengths k = 1..7, per prompt and overall, and writes the drafts (for tools/spec_sim.py) to <slog>.df2.

  python3 tools/dflash2_offline.py LOG1.slog [LOG2.slog ...] [--every 1] [--threads 12]
"""
import argparse, json, math, os, struct, sys, time
import numpy as np
import torch
import torch.nn.functional as F

DRAFT = "/data/models/incoai-Inkling-2-Mini-DFlash2"
TARGET = "/data/models/inkling2-mini-orig"
NV = 200058


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def st_tensor(path, name, hdr=None):
    hdr, off = hdr or st_header(path)
    m = hdr[name]
    a, b = m["data_offsets"]
    with open(path, "rb") as f:
        f.seek(off + a)
        raw = f.read(b - a)
    assert m["dtype"] == "BF16", (name, m["dtype"])
    x = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return torch.from_numpy(x.view(np.float32).reshape(m["shape"]).copy())


def target_tensor(name):
    path = os.path.join(TARGET, json.load(open(os.path.join(TARGET, "model.safetensors.index.json")))["weight_map"][name])
    return st_tensor(path, name)


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, pos, theta=10000.0):  # x [..., L, hd], pos [L]
    hd = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    ang = pos.double()[:, None] * inv[None, :]
    emb = torch.cat([ang, ang], -1)
    cos, sin = emb.cos().float(), emb.sin().float()
    x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def gconv(h, dyn, base, gs=16):  # h [L, E], dyn [L, kernel, groups], base [kernel, E]
    L, E = h.shape
    G = E // gs
    blocks = h.view(L, G, gs)
    out = torch.zeros_like(blocks)
    for off in range(base.shape[0]):
        vals = blocks if off == 0 else F.pad(blocks[:-off], (0, 0, 0, 0, off, 0))
        out = out + base[off].view(1, G, gs) * vals + dyn[:, off].view(L, G, 1) * vals
    return out.view(L, E)


class DFlash2:
    def __init__(self):
        cfg = json.load(open(os.path.join(DRAFT, "config.json")))
        self.cfg = cfg
        dc = cfg["dflash_config"]
        p = os.path.join(DRAFT, "model.safetensors")
        hdr = st_header(p)
        W = lambda n: st_tensor(p, n, hdr)
        self.nl, self.H, self.KV, self.hd = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.block, self.mask_id, self.topk = dc["block_size"], dc["mask_token_id"], dc["selector_top_k"]
        self.ks, self.gs = dc["conv_kernel_size"], dc["conv_group_size"]
        self.window = cfg["sliding_window"]
        self.theta = cfg["rope_parameters"]["rope_theta"]
        self.fc = W("fc.weight"); self.hnorm = W("hidden_norm.weight"); self.norm = W("norm.weight")
        self.L = []
        for i in range(self.nl):
            q = lambda n: W("layers.%d.%s" % (i, n))
            self.L.append({k: q(n) for k, n in [
                ("in", "input_layernorm.weight"), ("post", "post_attention_layernorm.weight"),
                ("q", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"), ("v", "self_attn.v_proj.weight"),
                ("o", "self_attn.o_proj.weight"), ("qn", "self_attn.q_norm.weight"), ("kn", "self_attn.k_norm.weight"),
                ("g", "mlp.gate_proj.weight"), ("u", "mlp.up_proj.weight"), ("d", "mlp.down_proj.weight"),
                ("acb", "attention_conv.base_kernel"), ("acp", "attention_conv.kernel_projection.weight"),
                ("mcb", "mlp_conv.base_kernel"), ("mcp", "mlp_conv.kernel_projection.weight")]})
        self.sel_h = W("candidate_selector.hidden_projection.weight")
        self.sel_prev = W("candidate_selector.predecessor_codebook")[:NV]
        self.sel_next = W("candidate_selector.successor_codebook")[:NV]
        # the target's input embedding and output head (Inkling: model.llm.embed / model.llm.unembed). Inkling's input
        # embedding includes its RMS norm (model.llm.embed_norm): with the raw rows the drafts are garbage (0 accepted,
        # measured; this is also what llama.cpp beb9d49's DFlash path feeds, see STATUS.md), with the norm they match.
        self.embed = target_tensor("model.llm.embed.weight")[:NV]
        if not os.environ.get("DF2_RAW_EMBED"):
            self.embed = rms(self.embed, target_tensor("model.llm.embed_norm.weight"))
        self.head = target_tensor("model.llm.unembed.weight")[:NV]

    def context(self, feat):  # feat [P, 4, E] -> per layer (k, v) of every context position
        P = feat.shape[0]
        if os.environ.get("DF2_ZERO_CTX"): feat = torch.zeros_like(feat)
        if os.environ.get("DF2_TAPS"):   # debug: tap order permutation, e.g. 3,0,1,2
            feat = feat[:, [int(x) for x in os.environ["DF2_TAPS"].split(",")]]
        ctx = rms(feat.reshape(P, -1) @ self.fc.T, self.hnorm)
        pos = torch.arange(P)
        kv = []
        for l in self.L:
            k = (ctx @ l["k"].T).view(P, self.KV, self.hd)
            k = rms(k, l["kn"]).transpose(0, 1)          # [KV, P, hd]
            k = rope(k, pos, self.theta)
            v = (ctx @ l["v"].T).view(P, self.KV, self.hd).transpose(0, 1)
            kv.append((k, v))
        return kv

    def conv_split(self, h, proj):
        G = h.shape[-1] // self.gs
        return (h @ proj.T).view(h.shape[0], 2, self.ks, G)

    def draft(self, kv, a, tok):
        """drafts for the block anchored at position a (pending token tok); context = positions [0, a)"""
        B = self.block
        ids = torch.tensor([tok] + [self.mask_id] * (B - 1))
        x = self.embed[ids].clone()
        pos = torch.arange(a, a + B)
        lo = max(0, a + B - 1 - self.window + 1)        # keys within the window of every query (non-causal, |dq| < W)
        for l, (kc, vc) in zip(self.L, kv):
            r = x
            h = rms(x, l["in"])
            dyn = self.conv_split(h, l["acp"])
            if not os.environ.get("DF2_NOCONV"): h = gconv(h, dyn[:, 0], l["acb"][0], self.gs)
            q = rms((h @ l["q"].T).view(B, self.H, self.hd), l["qn"]).transpose(0, 1)
            k = rms((h @ l["k"].T).view(B, self.KV, self.hd), l["kn"]).transpose(0, 1)
            v = (h @ l["v"].T).view(B, self.KV, self.hd).transpose(0, 1)
            q, k = rope(q, pos, self.theta), rope(k, pos, self.theta)
            K = torch.cat([kc[:, lo:a], k], 1); V = torch.cat([vc[:, lo:a], v], 1)
            rep = self.H // self.KV
            K = K.repeat_interleave(rep, 0); V = V.repeat_interleave(rep, 0)
            att = torch.softmax((q @ K.transpose(1, 2)) / math.sqrt(self.hd), -1) @ V   # [H, B, hd]
            o = att.transpose(0, 1).reshape(B, -1) @ l["o"].T
            o = gconv(o, dyn[:, 1], l["acb"][1], self.gs)
            x = r + o
            r = x
            h = rms(x, l["post"])
            dyn = self.conv_split(h, l["mcp"])
            h = gconv(h, dyn[:, 0], l["mcb"][0], self.gs)
            h = (F.silu(h @ l["g"].T) * (h @ l["u"].T)) @ l["d"].T
            h = gconv(h, dyn[:, 1], l["mcb"][1], self.gs)
            x = r + h
        hid = rms(x, self.norm)[1:]
        logits = hid @ self.head.T                       # raw (the selector applies the softcap after its correction)
        unary, cand = torch.topk(logits, self.topk, -1)
        hp = hid @ self.sel_h.T
        pred, path, conf, top1 = tok, [], [], []
        for i in range(B - 1):
            sc = unary[i] + (self.sel_prev[pred] * hp[i]) @ self.sel_next[cand[i]].T
            sc = 30.0 * torch.tanh(sc / 30.0)
            j = int(torch.argmax(sc))
            pr = torch.softmax(sc, -1)
            pred = int(cand[i, j]); path.append(pred); conf.append(float(pr[j])); top1.append(int(cand[i, 0]))
        return path, conf, top1


def read_slog(path):
    prompt, steps = [], []
    for line in open(path):
        f = line.split()
        if f and f[0] == "P": prompt = [int(x) for x in f[2:]]
        elif f and f[0] == "S": steps.append((int(f[1]), int(f[2]), [int(x) for x in f[3:10]]))
    return prompt, steps


def acc_stats(drafts, gen):
    """drafts = [(g, 7 tokens drafted at generated index g)]; conditional acceptance per position, tokens/round at k"""
    n = len(gen)
    hit = np.zeros(7); tried = np.zeros(7); runs = []
    for g, d in drafts:
        a = 0
        while a < 7 and g + 1 + a < n and d[a] == gen[g + 1 + a]: a += 1
        if g + 1 >= n: continue
        runs.append(a)
        for j in range(7):
            if g + 1 + j >= n: break
            tried[j] += 1
            if j < a: hit[j] += 1
            if j >= a: break
    runs = np.array(runs)
    cond = hit / np.maximum(tried, 1)
    tpr = [1 + np.minimum(runs, k).mean() for k in range(1, 8)]
    return cond, tpr, len(runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slogs", nargs="+")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    m = DFlash2()
    tot = {"DSpark": [], "DFlash2": []}
    for sp in a.slogs:
        prompt, steps = read_slog(sp)
        P = len(prompt) + len(steps)
        feat = torch.from_numpy(np.fromfile(sp[:-5] + ".feat", dtype=np.float32))
        npos = feat.numel() // (4 * 2304)
        feat = feat.view(npos, 4, 2304)
        kv = m.context(feat)
        gen = [s[1] for s in steps]
        ds, df = [], []
        t0 = time.time()
        out = open(sp + ".df2", "w")
        for g in range(0, len(steps), a.every):
            pos, tok, d = steps[g]
            if pos > npos: break
            path, conf, top1 = m.draft(kv, pos, tok)
            ds.append((g, d)); df.append((g, path))
            out.write("D %d %s %s\n" % (pos, " ".join(map(str, path)), " ".join("%.4f" % c for c in conf)))
        out.close()
        for name, dr in (("DSpark", ds), ("DFlash2", df)):
            cond, tpr, nr = acc_stats(dr, gen)
            tot[name].append((cond, tpr, nr))
            print("%-30s %-8s cond acc per pos %s | tok/round k=1..7 %s  (%d positions, %.0f s)" % (
                os.path.basename(sp), name, " ".join("%.2f" % x for x in cond), " ".join("%.2f" % x for x in tpr), nr, time.time() - t0), flush=True)
    for name in tot:
        w = np.array([x[2] for x in tot[name]], dtype=float)
        cond = sum(x[0] * x[2] for x in tot[name]) / w.sum()
        tpr = sum(np.array(x[1]) * x[2] for x in tot[name]) / w.sum()
        print("%-30s %-8s cond acc per pos %s | tok/round k=1..7 %s" % ("ALL (position-weighted)", name, " ".join("%.2f" % x for x in cond), " ".join("%.2f" % x for x in tpr)))


if __name__ == "__main__":
    main()
