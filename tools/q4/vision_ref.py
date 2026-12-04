#!/usr/bin/env python3
"""FP64 numpy reference of the Qwen4 vision tower (mmproj qwen3vl_merger), the graph of llama.cpp
tools/mtmd/models/qwen3vl.cpp: input = the preprocessed RGB the engine dumps (Q4_VISION_DUMP_RGB=F.ppm q4 vision ...).
usage: vision_ref.py MMPROJ.gguf IMAGE.ppm OUT.f64   (writes [rows][2048] float64)
       env GGUF_PY = directory of llama.cpp's gguf-py (default /data/ref-qwen4-llama/gguf-py)"""
import os
import sys
import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", "/data/ref-qwen4-llama/gguf-py"))
import gguf  # noqa: E402

r = gguf.GGUFReader(sys.argv[1])
T = {t.name: t for t in r.tensors}


def W(name):
    t = T[name]
    a = np.array(t.data)
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        a = (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float64).reshape([int(x) for x in reversed(t.shape)])


def read_ppm(p):
    b = open(p, "rb").read()
    parts = b.split(maxsplit=4)
    w, h = int(parts[1]), int(parts[2])
    return np.frombuffer(parts[4][-w * h * 3:], dtype=np.uint8).reshape(h, w, 3)


img = read_ppm(sys.argv[2])
H, Wd = img.shape[:2]
P, HID, NH, HD = 16, 1152, 16, 72
gw, gh = Wd // P, H // P
cw = gw // 2
x = (img.astype(np.float32) / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5)
x = x.astype(np.float64)
# patches in the merger order (yy, xx, dy, dx); features (c, ky, kx)
order = [(2 * yy + dy, 2 * xx + dx) for yy in range(gh // 2) for xx in range(cw) for dy in range(2) for dx in range(2)]
py = np.array([o[0] for o in order]); px = np.array([o[1] for o in order])
pat = np.stack([x[y * P:(y + 1) * P, xx * P:(xx + 1) * P, :].transpose(2, 0, 1).reshape(-1) for y, xx in order])
wp = (W("v.patch_embd.weight") + W("v.patch_embd.weight.1")).reshape(HID, -1)
h = pat @ wp.T + W("v.patch_embd.bias")
# learned positions, bilinear align corners 48 -> (gw, gh)
pos = W("v.position_embd.weight").reshape(48, 48, HID)   # [y][x][c]


def coords(n, dst):
    s = (dst - 1) / 47 if dst > 1 else dst / 48
    f = n / s
    i0 = np.clip(np.floor(f).astype(int), 0, 47); i1 = np.clip(np.floor(f).astype(int) + 1, 0, 47)
    d = np.clip(f - i0, 0, 1)
    return i0, i1, d


x0, x1, dx = coords(px.astype(np.float64), gw)
y0, y1, dy = coords(py.astype(np.float64), gh)
pe = (pos[y0, x0] * ((1 - dx) * (1 - dy))[:, None] + pos[y0, x1] * (dx * (1 - dy))[:, None]
      + pos[y1, x0] * ((1 - dx) * dy)[:, None] + pos[y1, x1] * (dx * dy)[:, None])
h = h + pe


def ln(v, w, b, eps=1e-6):
    m = v.mean(-1, keepdims=True)
    s = ((v - m) ** 2).mean(-1, keepdims=True)
    return (v - m) / np.sqrt(s + eps) * w + b


def gelu(v):
    return 0.5 * v * (1 + np.tanh(0.7978845608028654 * v * (1 + 0.044715 * v * v)))


j = np.arange(36)
inv = 10000.0 ** (-2.0 * np.where(j < 18, j, j - 18) / 36.0)
ang = np.where(j < 18, py[:, None], px[:, None]) * inv[None, :]
cs, sn = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]


def rope(v):   # [n][16][72], pairs (j, j + 36)
    a, b = v[..., :36], v[..., 36:]
    return np.concatenate([a * cs - b * sn, a * sn + b * cs], -1)


n = h.shape[0]
for il in range(27):
    p = f"v.blk.{il}."
    c = ln(h, W(p + "ln1.weight"), W(p + "ln1.bias"))
    qkv = c @ W(p + "attn_qkv.weight").T + W(p + "attn_qkv.bias")
    q, k, v = [qkv[:, i * HID:(i + 1) * HID].reshape(n, NH, HD) for i in range(3)]
    q, k = rope(q), rope(k)
    o = np.empty((n, NH, HD))
    for hh in range(NH):
        s = q[:, hh] @ k[:, hh].T / np.sqrt(HD)
        s = np.exp(s - s.max(1, keepdims=True))
        o[:, hh] = (s / s.sum(1, keepdims=True)) @ v[:, hh]
    h = h + o.reshape(n, HID) @ W(p + "attn_out.weight").T + W(p + "attn_out.bias")
    c = ln(h, W(p + "ln2.weight"), W(p + "ln2.bias"))
    h = h + gelu(c @ W(p + "ffn_up.weight").T + W(p + "ffn_up.bias")) @ W(p + "ffn_down.weight").T + W(p + "ffn_down.bias")
    print(f"layer {il}: max |h| {np.abs(h).max():.1f}, max |mlp hidden| n/a", file=sys.stderr) if il in (0, 13, 26) else None
h = ln(h, W("v.post_ln.weight"), W("v.post_ln.bias"))
m = h.reshape(n // 4, 4 * HID)
m = gelu(m @ W("mm.0.weight").T + W("mm.0.bias")) @ W("mm.2.weight").T + W("mm.2.bias")
m.astype(np.float64).tofile(sys.argv[3])
print(f"{m.shape[0]} rows written", file=sys.stderr)
