#!/usr/bin/env python3
"""FP64 reference (/data/orinfer-gref/tools/ref/gigachat4_ref.py, unchanged) on the native FP8 GGUF.

Adds an F8_E4M3 reader to its weight class: w = e4m3(code) * S[r // 128, c // 128] with S = <base>.weight_scale_blk,
both exact in FP64 (a 4-bit significand times an F32 scale). Every other tensor goes through the reference's own
gguf-py path. Same command line as gigachat4_ref.py. gguf-py: the FP8 worker's copy (knows type 43), read-only.
"""
import os
import sys

os.environ.setdefault("GGUF_PY", "/data/orinfer-fp8/convert/gigachat4/gguf-py")
sys.path.insert(0, "/data/orinfer-gref/tools/ref")
import numpy as np  # noqa: E402
import gigachat4_ref as R  # noqa: E402


def _e4m3_lut():
    lut = np.zeros(256, np.float64)
    for c in range(256):
        e, m = (c >> 3) & 15, c & 7
        v = m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        lut[c] = -v if c & 0x80 else v
    lut[0x7F] = lut[0xFF] = np.nan
    return lut


LUT = _e4m3_lut()


def _dense(codes, scale):
    """codes [R, K] uint8, scale [ceil(R/128), K/128] -> FP64 [R, K]"""
    s = np.repeat(np.repeat(np.asarray(scale, np.float64), 128, axis=0)[: codes.shape[0]], 128, axis=1)[:, : codes.shape[1]]
    return LUT[np.asarray(codes)] * s


def _is_f8(self, n):
    return self.t[n].tensor_type.name == "F8_E4M3"


def _scale(self, n):
    return np.asarray(self.t[n[: -len(".weight")] + ".weight_scale_blk"].data, np.float32)


_get, _rows, _expert = R.W.get, R.W.rows, R.W.expert


def get(self, n):
    if n in self.cache or not _is_f8(self, n):
        return _get(self, n)
    codes = np.asarray(self.t[n].data)
    sc = _scale(self, n)
    if codes.ndim == 2:
        out = _dense(codes, sc)
    else:
        out = np.stack([_dense(codes[e], sc[e]) for e in range(codes.shape[0])])
    self.cache[n] = out
    return out


def rows(self, n, idx):
    if not _is_f8(self, n):
        return _rows(self, n, idx)
    idx = np.asarray(idx)
    codes = np.asarray(self.t[n].data)[idx]
    sc = _scale(self, n)[idx // 128]
    return LUT[codes] * np.repeat(sc.astype(np.float64), 128, axis=1)[:, : codes.shape[1]]


def expert(self, n, e):
    if not _is_f8(self, n):
        return _expert(self, n, e)
    return _dense(np.asarray(self.t[n].data)[e], _scale(self, n)[e])


R.W.get, R.W.rows, R.W.expert = get, rows, expert

if __name__ == "__main__":
    R.main()
