#!/usr/bin/env python3
"""Decode weight bytes read per token by orinfer for a GGUF file, from the tensor types and the engine's
device layout (planes keep each format's bit width; F32 controller weights are held as BF16; the F32 router
stays F32). 48 layer visits (layers 6..17 three times), 8 of 128 experts per visit, the whole head per token.

usage: bytes_per_token.py <model.gguf>
"""
import re
import sys
from collections import defaultdict

sys.path.insert(0, "/data/llama.cpp/gguf-py")
from gguf import GGUFReader  # noqa: E402

BITS = {"Q8_0": 8.5, "Q4_K": 4.5, "Q5_0": 5.5, "NVFP4": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "IQ4_XS": 4.25,
        "IQ4_NL": 4.5, "BF16": 16, "F32": 32}
VISITS = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
LOOPED = {l: 2 for l in range(6, 18)}  # passes with controllers per looped layer
CAT = ("attn_q", "attn_gate", "attn_rel", "attn_sink_proj", "attn_k", "attn_v", "attn_k_conv_proj", "attn_v_conv_proj")

r = GGUFReader(sys.argv[1])
t = {x.name: x for x in r.tensors}


def nbytes(name, rows=None, dev_f32_as_bf16=False):
    x = t[name]
    ty = x.tensor_type.name
    n = int(x.n_elements) if rows is None else int(x.shape[0]) * rows
    b = BITS[ty]
    if ty == "F32" and dev_f32_as_bf16:
        b = 16
    return n * b / 8, ty


per = defaultdict(float)
types = defaultdict(set)
for il in VISITS:
    for c in CAT:
        n = f"blk.{il}.{c}.weight"
        if n in t:
            b, ty = nbytes(n); per["attention in (cat)"] += b; types["attention in (cat)"].add(ty)
    b, ty = nbytes(f"blk.{il}.attn_output.weight"); per["attention out"] += b; types["attention out"].add(ty)
    b, ty = nbytes(f"blk.{il}.ffn_gate_inp.weight"); per["router (F32)"] += b
    for nm, key in (("ffn_gate_up_exps", "experts gate_up"), ("ffn_down_exps", "experts down")):
        x = t[f"blk.{il}.{nm}.weight"]
        b = int(x.n_elements) / 128 * 8 * BITS[x.tensor_type.name] / 8
        per[f"{key} {x.tensor_type.name}"] += b
for il, npass in LOOPED.items():
    for c in ("q", "k", "v", "ffn"):
        for part in ("down", "gain", "forget"):
            b, ty = nbytes(f"blk.{il}.loop_{c}_ctrl_{part}.weight", dev_f32_as_bf16=True)
            per[f"controllers ({'BF16' if ty == 'F32' else ty})"] += b * npass
b, ty = nbytes("output.weight", rows=200064); per[f"head {ty}"] += b
tot = sum(per.values())
for k, v in sorted(per.items(), key=lambda kv: -kv[1]):
    extra = (" [" + ",".join(sorted(types[k])) + "]") if types[k] else ""
    print(f"{k:28s} {v / 1e6:9.1f} MB{extra}")
print(f"{'total':28s} {tot / 1e6:9.1f} MB per token")
