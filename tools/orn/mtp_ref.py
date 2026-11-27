#!/usr/bin/env python3
"""FP64 MTP block alone (ornith_ref.mtp_block, unchanged) on given trunk states: the reference for `orn mtpcheck` on
weights for which no full FP64 MTP run exists (the native FP8 file through ref_fp8's dequantization).

usage: mtp_ref.py MODEL.gguf TOKENS.i32 HIN.f64 OUTDIR [--zero-row]
  entries as in mtpcheck: zero row (0, x_0) at 0, then (H_t, x_{t+1}) at position t + 1; outputs (zero-row entry dropped):
  mtp_h_normed.f64, mtp_h_prenorm.f64, mtp_logits.f32, mtp_topk-40.i32 (all entries)
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_fp8  # noqa: E402,F401  (installs the FP8-aware weight reader)
R = ref_fp8.R

model, tokf, hinf, out = sys.argv[1:5]
zr = "--zero-row" in sys.argv
w = R.W(model)
toks = np.fromfile(tokf, dtype=np.int32)
H = np.fromfile(hinf, dtype=np.float64).reshape(-1, R.E)
T = len(toks)
Path(out).mkdir(parents=True, exist_ok=True)
dump = R.Dumper(out, "min")
st = R.KVState()
if zr:
    hin = np.concatenate([np.zeros((1, R.E)), H[:T - 1]])
    hn, hp = R.mtp_block(w, hin, toks, R.p3(np.arange(T)), st, dump, "mtp")
    hn, hp = hn[1:], hp[1:]
else:
    hn, hp = R.mtp_block(w, H[:T - 1], toks[1:], R.p3(np.arange(1, T)), st, dump, "mtp")
lg = R.lm_head(w, hn)
hn.astype(np.float64).tofile(Path(out) / "mtp_h_normed.f64")
hp.astype(np.float64).tofile(Path(out) / "mtp_h_prenorm.f64")
lg.astype(np.float32).tofile(Path(out) / "mtp_logits.f32")
print("done", T, "tokens; argmax", np.argmax(lg, -1).tolist(), f"peak {R.peak_gb():.2f} GB")
