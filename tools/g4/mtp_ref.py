#!/usr/bin/env python3
"""FP64 MTP head (gigachat4_ref.mtp_block, unchanged) on a reference run's own trunk hidden states, for any GGUF the
reference reads (the native FP8 file through ref_fp8's F8_E4M3 reader). Writes what `g4 mtpcheck --fp64` reads:
mtp_logits.f32 (rows for q = 1..T-1), mtp_l_out-32.f64 / mtp_h_normed.f64 (with the zero row first when --zero-row),
and copies of result_norm.f64 / logits.f32 from the trunk run.

  mtp_ref.py MODEL TOKENS.i32 TRUNK_DIR OUTDIR [--n N] [--zero-row]
"""
import argparse
import os
import shutil
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import ref_fp8  # noqa: E402  (patches the reference's weight class; harmless for other files)

R = ref_fp8.R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("tokens"); ap.add_argument("trunk"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=0); ap.add_argument("--zero-row", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    w = R.W(a.model)
    toks = np.fromfile(a.tokens, dtype=np.int32)
    hn = np.fromfile(os.path.join(a.trunk, "result_norm.f64")).reshape(-1, R.E)
    T = min(len(toks), hn.shape[0], a.n or 1 << 30)
    toks, hn = toks[:T], hn[:T]
    pos = np.arange(T)
    st = R.MLAState()
    args = types.SimpleNamespace(index_topk=R.INDEX_TOPK)
    dump = R.Dumper(a.out, "min")
    if a.zero_row:
        h_out, h_pre = R.mtp_block(w, np.concatenate([np.zeros((1, R.E)), hn[:-1]]), toks, pos, st, R.NullDumper(), args, "mtp")
    else:
        h_out, h_pre = R.mtp_block(w, hn[:-1], toks[1:], pos[1:], st, R.NullDumper(), args, "mtp")
    dump("mtp_h_normed", None, h_out, minimal=True)
    dump("mtp_l_out", 32, h_pre, minimal=True)
    rows = h_out[1:] if a.zero_row else h_out
    lg = R.lm_head(w, rows, R.mtp_head_name(w))
    dump("mtp_logits", None, lg, minimal=True, dtype=np.float32)
    for f in ("result_norm.f64", "logits.f32"):
        shutil.copy(os.path.join(a.trunk, f), os.path.join(a.out, f))
    print(f"MTP FP64: {T} tokens, {lg.shape[0]} rows, zero_row {a.zero_row}; peak RSS {R.peak_gb():.2f} GB", flush=True)


if __name__ == "__main__":
    main()
