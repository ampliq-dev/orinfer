#!/usr/bin/env python3
"""Every tensor the engine loads from an FP8-derived Ornith GGUF, checked against the publisher's FP8 checkpoint
(ornith-ai/Ornith-1.5-35B-A3B-FP8, safetensors).

The publisher's value of an FP8 weight is e4m3(code) * bf16(weight_scale[row]) with one f32 rounding (numpy float32
multiply = IEEE round to nearest, as the engine's __fmul_rn); BF16 tensors are their bf16 values. Each GGUF tensor is
rebuilt from the safetensors with the converter's rearrangements (docs/ornith-spec.md, tools/ref/ornith_convcheck.py
on branch ornith): value heads grouped -> tiled (in_proj_qkv v rows, in_proj_z, in_proj_a/b, dt_bias, A_log, conv1d v
channels, out_proj columns), RMSNorm weights stored as 1 + w (not the GDN gated norm), ssm_a = -exp(A_log), experts
stacked expert-major, shared_expert_gate [1, E] -> [E].

  hash   DIR ENGINE_DEQ OUT     expected hash of every tensor listed in ENGINE_DEQ (`orn deqcheck` output, same hash
                                formula) -> OUT, then the comparison: equal / different / not mapped.
                                For 1 + w and -exp(A_log) the converter's precision is not known a priori: every
                                candidate rounding is hashed and the matching one is named.
  stats  DIR GGUF OUT           per mapped tensor, GGUF values (gguf-py dequantization; F8_E4M3 * weight_scale_blk for
                                the native file) against the publisher's: rel. RMS, max |d|, count of differing values.
                                For the native file this is an independent exactness check of the file; for
                                llama.cpp's Q8_0 file it is the requantization error.
  options: --procs N (default 4), --only REGEX

Memory: chunks of 4M values per process (< 1 GB each). Run under gpu-run mem.
"""
import glob
import json
import os
import re
import struct
import sys
import time
from multiprocessing import Pool

import numpy as np

E, NK, NV, D = 2048, 16, 32, 128
R = NV // NK
NEXP, FF = 256, 512
M1 = np.uint64(0x9E3779B97F4A7C15)
M2 = np.uint64(0x632BE59BD9B4E019)
X = np.uint64(0xA5A5A5A5)
DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "F8_E4M3": np.uint8, "U8": np.uint8}

_E4M3 = np.zeros(256, np.float32)
for _i in range(256):
    _s = -1.0 if _i & 0x80 else 1.0
    _e, _m = (_i >> 3) & 0xF, _i & 7
    _E4M3[_i] = np.nan if (_i & 0x7F) == 0x7F else _s * (_m / 512.0 if _e == 0 else (1 + _m / 8.0) * 2.0 ** (_e - 7))


def bf16(u16):
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)


def bf16_round(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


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

    def has(self, k):
        return k in self.t

    def raw(self, k):
        f, base, v = self.t[k]
        a, _ = v["data_offsets"]
        return np.memmap(f, dtype=DT[v["dtype"]], mode="r", offset=base + a, shape=tuple(v["shape"]))

    def dtype(self, k):
        return self.t[k][2]["dtype"]

    def f32(self, k):
        """publisher's f32 values of one tensor (FP8: code * per-row scale, one f32 rounding)"""
        dt = self.dtype(k)
        a = self.raw(k)
        if dt == "F8_E4M3":
            s = bf16(self.raw(k + "_scale")).reshape(-1, 1) if self.dtype(k + "_scale") == "BF16" else \
                np.asarray(self.raw(k + "_scale"), np.float32).reshape(-1, 1)
            return _E4M3[np.asarray(a)] * s
        if dt == "BF16":
            return bf16(a)
        return np.asarray(a, np.float32)


def tiled(x, axis, hd):
    x = np.moveaxis(x, axis, 0)
    s = x.shape
    y = x.reshape(NK, R, hd, *s[1:]).swapaxes(0, 1).reshape(s)
    return np.moveaxis(y, 0, axis)


# ------------------------------------------------------------------------------------------------ mapping
# map(gguf name) -> list of candidates; a candidate = (label, [chunk producers]) where a chunk producer returns the
# next f32 piece of the tensor in GGUF element order (row-major [rows][K]).
def mapping(st, name):
    m = re.match(r"blk\.(\d+)\.(.+)$", name)
    if m:
        il, rest = int(m.group(1)), m.group(2)
        if il == 40:
            pre = "mtp.layers.0."
        else:
            pre = f"model.language_model.layers.{il}."
    else:
        rest, pre = name, None
    one = lambda f: [("", [f])]
    plus1 = lambda hf: [("1+w (f32 add)", [lambda: np.float32(1) + st.f32(hf)]),
                        ("bf16(1+w)", [lambda: bf16_round(np.float32(1) + st.f32(hf))])]

    if pre is None:
        tbl = {"token_embd.weight": "model.language_model.embed_tokens.weight", "output.weight": "lm_head.weight"}
        if rest in tbl:
            return one(lambda: st.f32(tbl[rest]))
        if rest == "output_norm.weight":
            return plus1("model.language_model.norm.weight")
        return None
    # MTP extras
    if rest.startswith("nextn."):
        n = rest[6:]
        if n == "eh_proj.weight":
            return one(lambda: st.f32("mtp.fc.weight"))
        nm = {"enorm.weight": "mtp.pre_fc_norm_embedding.weight", "hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
              "shared_head_norm.weight": "mtp.norm.weight"}
        return plus1(nm[n]) if n in nm else None
    # expert banks (and their per-row scales)
    mexp = re.match(r"ffn_(gate|up|down)_exps\.(weight|weight_scale_blk)$", rest)
    if mexp:
        p, kind = mexp.group(1), mexp.group(2)
        hf = [pre + f"mlp.experts.{e}.{p}_proj.weight" for e in range(NEXP)]
        if not st.has(hf[0]):
            return None
        if kind == "weight":
            return [("", [lambda h=h: st.f32(h) for h in hf])]
        return [("", [lambda h=h: bf16(st.raw(h + "_scale")).reshape(-1) for h in hf])]
    simple = {"ffn_gate_shexp": "mlp.shared_expert.gate_proj", "ffn_up_shexp": "mlp.shared_expert.up_proj",
              "ffn_down_shexp": "mlp.shared_expert.down_proj", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
              "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "ffn_gate_inp": "mlp.gate"}
    ms = re.match(r"(\w+)\.(weight|weight_scale_blk)$", rest)
    if ms and ms.group(1) in simple:
        hf = pre + simple[ms.group(1)] + ".weight"
        if ms.group(2) == "weight":
            return one(lambda: st.f32(hf))
        return one(lambda: bf16(st.raw(hf + "_scale")).reshape(-1))
    if rest == "ffn_gate_inp_shexp.weight":
        return one(lambda: st.f32(pre + "mlp.shared_expert_gate.weight").reshape(-1))
    norms = {"attn_norm.weight": "input_layernorm.weight", "post_attention_norm.weight": "post_attention_layernorm.weight",
             "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight"}
    if rest in norms:
        return plus1(pre + norms[rest])
    la = pre + "linear_attn."
    if rest == "ssm_norm.weight":
        return one(lambda: st.f32(la + "norm.weight"))
    if rest == "ssm_dt.bias":
        return one(lambda: tiled(st.f32(la + "dt_bias"), 0, 1))
    if rest == "ssm_a":
        def a_f32():
            return tiled(-np.exp(st.f32(la + "A_log")), 0, 1).astype(np.float32)

        def a_f64():
            return tiled(-np.exp(st.f32(la + "A_log").astype(np.float64)), 0, 1).astype(np.float32)
        return [("-exp f32", [a_f32]), ("-exp f64->f32", [a_f64]), ("bf16(-exp)", [lambda: bf16_round(a_f32())])]
    if rest == "ssm_alpha.weight":
        return one(lambda: tiled(st.f32(la + "in_proj_a.weight"), 0, 1))
    if rest == "ssm_beta.weight":
        return one(lambda: tiled(st.f32(la + "in_proj_b.weight"), 0, 1))
    if rest == "attn_gate.weight":
        return one(lambda: tiled(st.f32(la + "in_proj_z.weight"), 0, D))
    if rest == "attn_qkv.weight":
        def qkv():
            w = st.f32(la + "in_proj_qkv.weight").copy()
            w[4096:] = tiled(w[4096:], 0, D)
            return w
        return one(qkv)
    if rest == "ssm_out.weight":
        return one(lambda: tiled(st.f32(la + "out_proj.weight"), 1, D))
    if rest == "ssm_conv1d.weight":
        def cv():
            w = st.f32(la + "conv1d.weight").reshape(8192, 4).copy()
            w[4096:] = tiled(w[4096:], 0, D)
            return w
        return one(cv)
    return None


def hash_chunks(chunks):
    h = np.uint64(0)
    n0 = 0
    with np.errstate(over="ignore"):
        for f in chunks:
            a = np.ascontiguousarray(f(), dtype=np.float32).reshape(-1)
            for s in range(0, a.size, 1 << 22):
                v = a[s:s + (1 << 22)].view(np.uint32).astype(np.uint64)
                n = np.arange(n0 + s, n0 + s + v.size, dtype=np.uint64)
                h = h + np.sum((v ^ X) * ((n * M1 + M2) | np.uint64(1)), dtype=np.uint64)
            n0 += a.size
    return int(h)


ST_DIR = None
_ST = None
_GG = None


def _init(d, gg):
    global _ST, _GG
    _ST = ST(d)
    if gg:
        sys.path.insert(0, os.environ.get("GGUF_PY", "/data/deps/gguf-py"))
        from gguf import GGUFReader
        r = GGUFReader(gg)
        _GG = {t.name: t for t in r.tensors}


def job_hash(item):
    name, want = item
    cands = mapping(_ST, name)
    if cands is None:
        return name, want, None, "not mapped"
    got = []
    for label, chunks in cands:
        try:
            h = hash_chunks(chunks)
        except KeyError as e:
            return name, want, None, f"missing {e}"
        if h == want:
            return name, want, h, label or "exact"
        got.append(f"{label}:{h:016x}")
    return name, want, None, "DIFFERENT " + " ".join(got)


def gguf_values(t):
    """f32 values of a GGUF tensor in element order, chunk by chunk (FP8 native: codes * per-row scale)"""
    from gguf.quants import dequantize
    K = int(t.shape[0])
    if t.tensor_type.name == "F8_E4M3":
        sc = np.asarray(_GG[t.name.replace(".weight", ".weight_scale_blk")].data, np.float32).reshape(-1)
        codes = np.asarray(t.data).reshape(-1, K)
        for a in range(0, codes.shape[0], max(1, (1 << 22) // K)):
            b = min(codes.shape[0], a + max(1, (1 << 22) // K))
            yield _E4M3[codes[a:b]] * sc[a:b, None]
        return
    if t.tensor_type.name in ("F32", "F16"):
        yield np.asarray(t.data, np.float32).reshape(-1)
        return
    d = t.data
    d2 = d.reshape(-1, d.shape[-1]) if d.ndim > 2 else d
    step = max(1, (1 << 22) // K)
    for a in range(0, d2.shape[0], step):
        yield dequantize(d2[a:a + step], t.tensor_type).astype(np.float32).reshape(-1)


def job_stats(name):
    cands = mapping(_ST, name)
    if cands is None:
        return name, None
    t = _GG[name]
    label, chunks = cands[0]
    ref_it = (np.ascontiguousarray(f(), dtype=np.float32).reshape(-1) for f in chunks)
    se = sr = 0.0
    mx = 0.0
    ndiff = n = 0
    buf = np.zeros(0, np.float32)
    for g in gguf_values(t):
        while buf.size < g.size:
            buf = np.concatenate([buf, next(ref_it)])
        r, buf = buf[:g.size], buf[g.size:]
        dd = g.astype(np.float64) - r
        se += float((dd * dd).sum()); sr += float((r.astype(np.float64) ** 2).sum())
        mx = max(mx, float(np.abs(dd).max()) if dd.size else 0.0)
        ndiff += int((g.view(np.uint32) != r.view(np.uint32)).sum()); n += g.size
    return name, (t.tensor_type.name, n, (se / sr) ** 0.5 if sr > 0 else 0.0, mx, ndiff, label)


def main():
    mode, d = sys.argv[1], sys.argv[2]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 4
    only = re.compile(sys.argv[sys.argv.index("--only") + 1]) if "--only" in sys.argv else None
    t0 = time.time()
    if mode == "hash":
        deq, out = sys.argv[3], sys.argv[4]
        items = []
        for ln in open(deq):
            p = ln.split()
            if len(p) == 2 and (only is None or only.search(p[0])):
                items.append((p[0], int(p[1], 16)))
        # expert banks first (largest)
        items.sort(key=lambda it: (0 if "_exps." in it[0] else 1, it[0]))
        res = []
        with Pool(procs, initializer=_init, initargs=(d, None)) as pool:
            for k, r in enumerate(pool.imap_unordered(job_hash, items, chunksize=1)):
                res.append(r)
                if k % 50 == 0:
                    print(f"{k}/{len(items)} {time.time() - t0:.0f}s", flush=True)
        res.sort()
        neq = sum(1 for r in res if r[2] is not None)
        labels = {}
        with open(out, "w") as f:
            for name, want, got, note in res:
                f.write(f"{name} {want:016x} {'equal' if got is not None else 'NO'} {note}\n")
                if got is not None:
                    labels[note] = labels.get(note, 0) + 1
        print(f"tensors: {len(res)}; equal to the publisher's values: {neq}; not equal or not mapped: {len(res) - neq}")
        print("matches by rule:", ", ".join(f"{k} {v}" for k, v in sorted(labels.items())))
        for name, want, got, note in res:
            if got is None:
                print("  ", name, note)
    elif mode == "stats":
        gg, out = sys.argv[3], sys.argv[4]
        _init(d, gg)
        names = [n for n in _GG if (only is None or only.search(n)) and mapping(_ST, n) is not None and
                 not n.endswith("weight_scale_blk")]
        names.sort(key=lambda n: (0 if "_exps." in n else 1, n))
        res = []
        with Pool(procs, initializer=_init, initargs=(d, gg)) as pool:
            for k, r in enumerate(pool.imap_unordered(job_stats, names, chunksize=1)):
                res.append(r)
                if k % 50 == 0:
                    print(f"{k}/{len(names)} {time.time() - t0:.0f}s", flush=True)
        res.sort()
        with open(out, "w") as f:
            f.write(f"{'tensor':44s} {'type':8s} {'values':>11s} {'relRMS':>10s} {'max|d|':>10s} {'differing':>11s}\n")
            for name, s in res:
                if s is None:
                    f.write(f"{name:44s} not mapped\n"); continue
                f.write(f"{name:44s} {s[0]:8s} {s[1]:11d} {s[2]:10.3e} {s[3]:10.3e} {s[4]:11d} {s[5]}\n")
        by = {}
        for name, s in res:
            if s is None:
                continue
            k = s[0]
            b = by.setdefault(k, [0, 0, 0.0, 0.0])
            b[0] += 1; b[1] += s[4]; b[2] = max(b[2], s[2]); b[3] = max(b[3], s[3])
        for k, b in sorted(by.items()):
            print(f"{k:8s} tensors {b[0]:4d}  differing values {b[1]:12d}  worst relRMS {b[2]:.3e}  worst max|d| {b[3]:.3e}")
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
