#!/usr/bin/env python3
"""Per-kernel-group time budget of a q4 decode capture: time vs the weight bytes the group reads.

Answers "how fast does each weight-reading kernel stream, and how much of the step is not streaming".

usage:  nsys profile -f true --cuda-graph-trace=node -t cuda -s none --cpuctxsw=none -o P \
            build/q4/q4 bench --model <gguf> --tg 128 --depth 1024
        nsys export -f true --type sqlite -o P.sqlite P.nsys-rep
        tools/q4/prof_budget.py P.sqlite <gguf> [-n 128] [--ceil 178]

`-n` takes the last N tokens of the capture (a token ends at k_argmax). Bytes come from the model's own
tensor table, so the effective GB/s is against what the kernel should read, not a guess. The tensor -> kernel
mapping follows q4_model.cu's planner and layer_rows(): 40 layer visits (layers 0..39; attention at il % 4 == 3),
8 of 256 experts per visit, the whole head, the PLE key/value matvec at layer 1.
"""
import sqlite3, sys, collections
sys.path.insert(0, "/data/llama.cpp/gguf-py")
from gguf import GGUFReader

db_path, model = sys.argv[1], sys.argv[2]
N = int(sys.argv[sys.argv.index("-n") + 1]) if "-n" in sys.argv else 128
CEIL = float(sys.argv[sys.argv.index("--ceil") + 1]) if "--ceil" in sys.argv else 178.0
NL, TOPK, NEXP = 40, 8, 256
attn = lambda il: il % 4 == 3

T = {x.name: x for x in GGUFReader(model).tensors}

def nb(name, half=False):
    b = int(T[name].n_bytes)
    return b // 2 if half else b      # F32 tensors the device holds as BF16 (routers, controllers)

g = collections.defaultdict(float)
for il in range(NL):
    p = f"blk.{il}."
    if attn(il):
        g["k_mv_seg (attn)"] += sum(nb(p + s) for s in ("attn_q.weight", "attn_k.weight", "attn_v.weight"))
        g["k_out_comb"] += nb(p + "attn_output.weight")
        g["k_mv_bf16 idx"] += nb(p + "indexer.q_proj.weight") + nb(p + "indexer.k_proj.weight")
    else:
        g["k_mv_seg (gdn)"] += nb(p + "attn_qkv_gate.weight") + nb(p + "ssm_beta_alpha.weight")
        g["k_out_comb"] += nb(p + "ssm_out.weight")
        g["k_gdn"] += 2 * (32 * 128 * 128 * 4 + 4 * 8192 * 4)      # state read + write, conv ring
    g["k_ffn_gu1"] += (nb(p + "ffn_gate_exps.weight") + nb(p + "ffn_up_exps.weight")) * TOPK // NEXP \
                    + nb(p + "ffn_gate_shexp.weight") + nb(p + "ffn_up_shexp.weight")
    g["k_ffn_dn"] += nb(p + "ffn_down_exps.weight") * TOPK // NEXP + nb(p + "ffn_down_shexp.weight")
    g["k_router"] += nb(p + "ffn_gate_inp.weight", half=True)
    for s in ("hc_attn_up", "hc_attn_down_inject", "hc_ffn_up", "hc_ffn_down_inject"):
        g["k_hc_fused"] += nb(f"{p}{s}.weight")
    if il == 1:
        g["k_mv_bf16 ple"] += nb("blk.1.ple_key.weight") + nb("blk.1.ple_value.weight")
for s in ("output_hc_down", "output_hc_up"):
    g["k_hc_fused"] += nb(f"{s}.weight")
g["k_head_r"] = nb("output.weight")
g["k_ple_emb"] = 16 * 128 * 0.5625         # 16 IQ4_NL rows of 128
g["k_embed"] = 2048 * 0.5625               # one token_embd row

db = sqlite3.connect(db_path)
names = dict(db.execute("select id, value from StringIds"))
rows = db.execute("select start, end, demangledName, gridX from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
ends = [i for i, x in enumerate(rows) if "k_argmax" in names[x[2]]]
if len(ends) < N + 1:
    sys.exit(f"only {len(ends)} tokens in the capture")
sel = rows[ends[-N - 1] + 1:ends[-1] + 1]
wall = (sel[-1][1] - sel[0][0]) / 1e6 / N
busy = sum(x[1] - x[0] for x in sel) / 1e6 / N

def group(nm, gx):
    n = nm.split("(")[0]
    for pre in ("void ", "qw::dec::", "qw::gdn::", "qw::att::", "qw::qsa::", "qw::<unnamed>::", "qw::"):
        n = n.replace(pre, "")
    if n.startswith("k_mv_seg"):  return "k_mv_seg (attn)" if gx < 1400 else "k_mv_seg (gdn)"
    if n.startswith("k_mv_bf16"): return "k_mv_bf16 ple" if gx > 500 else "k_mv_bf16 idx"
    for k in ("k_ffn_gu1", "k_ffn_dn", "k_hc_fused", "k_out_comb", "k_router", "k_gdn", "k_head_r",
              "k_ple_emb", "k_ple_mix", "k_embed", "k_argmax"):
        if n.startswith(k): return k
    if n.startswith(("k_idx_pre", "k_sc_tok", "k_sel_tok", "k_att_pre", "k_att3", "k_att_merge")):
        return "attention glue"
    return "other: " + n

agg = collections.defaultdict(lambda: [0.0, 0])
for x in sel:
    a = agg[group(names[x[2]], x[3])]
    a[0] += (x[1] - x[0]) / 1e6 / N
    a[1] += 1

tot_b = sum(v for k, v in g.items() if k != "k_gdn")
print(f"tokens {N}: wall {wall:.3f} ms/token, busy {busy:.3f} ms, gaps {wall - busy:.3f} ms, "
      f"{len(sel) / N:.0f} kernels/token, {tot_b / 1e6:.1f} MB of weights/token "
      f"-> {tot_b / 1e6 / CEIL:.3f} ms at {CEIL:.0f} GB/s")
print(f"{'group':22s} {'kern/tok':>8s} {'ms/tok':>8s} {'MB/tok':>8s} {'GB/s':>7s} {'@ceil':>7s} {'over':>7s}")
for k, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0]):
    b = g.get(k, 0.0) / 1e6
    print(f"{k:22s} {c / N:8.1f} {t:8.3f} {b:8.1f} {(b / t if t else 0):7.1f} {b / CEIL:7.3f} {t - b / CEIL:+7.3f}")
print(f"{'all kernels':22s} {len(sel) / N:8.1f} {busy:8.3f} {tot_b / 1e6:8.1f} {tot_b / 1e6 / busy:7.1f} "
      f"{tot_b / 1e6 / CEIL:7.3f} {busy - tot_b / 1e6 / CEIL:+7.3f}")
