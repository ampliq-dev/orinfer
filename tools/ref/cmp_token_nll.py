#!/usr/bin/env python3
"""Per-token NLL agreement between a reference dump (llama.cpp logits) and a candidate's per-target
log-probabilities (e.g. ninfer-perplexity with NINFER_PPL_DUMP, first window, first_target=1).

usage: cmp_token_nll.py <dumpdir> <logprobs.f32> [--n N]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ref_nll import load_logits, nll  # noqa: E402


def main():
    d = Path(sys.argv[1])
    cand = -np.fromfile(sys.argv[2], dtype=np.float32).astype(np.float64)
    toks = np.fromfile(d / "tokens.i32", dtype=np.int32)
    ref = nll(load_logits(d), toks)
    n = min(len(ref), len(cand))
    if "--n" in sys.argv:
        n = min(n, int(sys.argv[sys.argv.index("--n") + 1]))
    r, c = ref[:n], cand[:n]
    dlt = c - r
    print(f"tokens={n} ref_mean_nll={r.mean():.6f} cand_mean_nll={c.mean():.6f} "
          f"rel_diff={(c.mean() - r.mean()) / r.mean() * 100:+.3f}% |dNLL| mean={np.abs(dlt).mean():.4f} "
          f"p99={np.quantile(np.abs(dlt), 0.99):.4f} max={np.abs(dlt).max():.4f} corr={np.corrcoef(r, c)[0, 1]:.5f}")


if __name__ == "__main__":
    main()
