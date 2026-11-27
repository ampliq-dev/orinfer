#!/usr/bin/env python3
"""FP64 reference (tools/g4/ref_fp8.py: FP8-aware gigachat4_ref.py) that writes only the dumps named in G4REF_KEEP.

G4REF_KEEP=l_out,attn_out,... (comma list of dump names without the layer suffix); "minimal" dumps (result_norm,
logits) are always written. Use with --dump all. Same command line as gigachat4_ref.py. Purpose: long prompts, where
--dump all writes ~0.13 GB per token.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_fp8  # noqa: E402,F401  (installs the F8_E4M3 reader; harmless on files without FP8 tensors)

R = ref_fp8.R
KEEP = {x for x in os.environ.get("G4REF_KEEP", "l_out").split(",") if x}
_call = R.Dumper.__call__


def call(self, name, il, arr, minimal=False, dtype=None):
    if not minimal and name not in KEEP:
        return
    if dtype is None:
        return _call(self, name, il, arr, minimal)
    return _call(self, name, il, arr, minimal, dtype)


R.Dumper.__call__ = call

if __name__ == "__main__":
    R.main()
