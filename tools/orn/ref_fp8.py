#!/usr/bin/env python3
"""The FP64 reference (tools/ref/ornith_ref.py on branch ornith, imported unchanged from ORNITH_REF_DIR) on the native
FP8 GGUF: F8_E4M3 tensors are dequantized as e4m3(code) * weight_scale_blk[row] with one f32 rounding (the publisher's
values and the engine's), then promoted to float64 like every other weight. All other types go through gguf-py as in
the reference. llama.cpp's Q8_0 file needs no wrapper (ornith_ref.py reads it directly).

usage: same as ornith_ref.py:  ref_fp8.py run MODEL.gguf TOKENS.i32 N OUTDIR [--force-topk DIR] [--rope f64] ...
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("ORNITH_REF_DIR", "/data/orinfer-ornith/tools/ref"))
import ornith_ref as R  # noqa: E402

_E4M3 = np.zeros(256, np.float32)
for _i in range(256):
    _s = -1.0 if _i & 0x80 else 1.0
    _e, _m = (_i >> 3) & 0xF, _i & 7
    _E4M3[_i] = np.nan if (_i & 0x7F) == 0x7F else _s * (_m / 512.0 if _e == 0 else (1 + _m / 8.0) * 2.0 ** (_e - 7))


class W8(R.W):
    def _is_f8(self, n):
        return self.t[n].tensor_type.name == "F8_E4M3"

    def _scale(self, n):
        sn = n[:-len(".weight")] + ".weight_scale_blk"
        return np.asarray(self.t[sn].data, np.float32)

    @staticmethod
    def _deq8(codes, scale):
        v = _E4M3[np.asarray(codes)] * scale.reshape(*codes.shape[:-1], 1)   # float32 product: one rounding
        if np.isnan(v).any():
            raise SystemExit("E4M3 NaN code in the file")
        return v.astype(np.float64)

    def get(self, n):
        if not self._is_f8(n):
            return super().get(n)
        if n not in self.cache:
            self.cache[n] = self._deq8(self.t[n].data, self._scale(n))
        return self.cache[n]

    def rows(self, n, idx):
        if not self._is_f8(n):
            return super().rows(n, idx)
        idx = np.asarray(idx)
        return self._deq8(self.t[n].data[idx], self._scale(n).reshape(self.t[n].data.shape[0], -1)[idx])

    def expert(self, n, e):
        if not self._is_f8(n):
            return super().expert(n, e)
        return self._deq8(self.t[n].data[e], self._scale(n).reshape(self.t[n].data.shape[0], -1)[e])


R.W = W8

if __name__ == "__main__":
    R.main()
