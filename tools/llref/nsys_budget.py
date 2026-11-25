#!/usr/bin/env python3
"""Per-call GPU time budget from an nsys sqlite export of llbench.

usage: nsys_budget.py <file.sqlite> <nvtx-prefix> [--skip K] [--names]
       nsys_budget.py <file.sqlite> --graph <min_kernels> [--skip K] [--names]
         (one "call" = one cudaGraphLaunch whose graph has >= min_kernels kernels; for engines
          without NVTX ranges, e.g. ninfer-all's decode graph)

For every NVTX range whose text starts with <nvtx-prefix> (after skipping the first K), collects the
kernels that start inside the range and reports: kernel count, summed kernel time, GPU busy time
(union of kernel intervals), idle gaps, wall time, and time by category. Categories are derived from
the demangled kernel name (ggml-cuda kernel templates carry the ggml_type as an integer).
"""
import re
import sqlite3
import sys
from collections import defaultdict

GGML_TYPE = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 12: "q4_K", 13: "q5_K", 14: "q6_K", 30: "bf16"}


def category(name, grid):
    n = name
    if "--raw-names" in sys.argv:
        base = re.sub(r"<.*", "", re.sub(r"\(.*", "", n)).replace("void ", "").strip()
        return base.split("::")[-1][:52]
    t = [int(x) for x in re.findall(r"\(ggml_type\)(\d+)", n)]
    ty = GGML_TYPE.get(t[0], str(t[0])) if t else ""
    is_id = "has_ids=true" in n.replace(" ", "") or "_id" in n.split("<")[0] or "ids" in n.split("(")[0]
    if re.search(r"mul_mat_vec_q|mul_mat_q\b|mul_mat_q<|mmq|mul_mat_vec_f|mul_mat_f|quantize_mmq|quantize_q8_1|mul_mat_vec\b|gemv|gemm|cutlass|ampere_|sm80_xmma|cublas", n, re.I):
        if "quantize" in n:
            return "matmul: activation quantize (q8_1)"
        if ty in ("q4_K", "q5_0"):
            return f"matmul: experts ({ty})"
        if ty == "q8_0":
            return "matmul: q8_0 (attn proj / head / loop ctrl)"
        if ty in ("f32", "f16", "bf16") or "mul_mat_vec_f" in n or "mul_mat_f" in n:
            return f"matmul: float ({ty or 'f'}) (router / depth-mix / rel table / attn)"
        return f"matmul: other ({ty})"
    if "flash_attn" in n:
        return "attention: flash-attn"
    if re.search(r"soft_max", n):
        return "softmax (depth-mix / attn)"
    if re.search(r"topk|top_k|argsort", n):
        return "moe: router top-k"
    if re.search(r"get_rows|set_rows|cpy|concat|cont|dup|copy|transpose|permute|pad|repeat", n, re.I):
        return "data movement (get_rows/cpy/concat/pad)"
    if re.search(r"rms_norm|norm_f32|l2_norm|group_norm", n):
        return "norms (rms/l2)"
    if re.search(r"ssm_conv", n):
        return "short-conv"
    if re.search(r"k_bin_bcast|binbcast|add|mul|sub|div|scale|unary|tanh|sigmoid|silu|gelu|clamp|log|fill|sqr|op_", n, re.I):
        return "elementwise (bin/unary/scale)"
    if "--raw-names" in sys.argv or "ninfer" in n:
        base = re.sub(r"<.*", "", re.sub(r"\(.*", "", n)).replace("void ", "").strip()
        return "k: " + base.split("::")[-1][:48]
    return "other"


def main():
    path, prefix = sys.argv[1], sys.argv[2]
    skip = 2
    if "--skip" in sys.argv:
        skip = int(sys.argv[sys.argv.index("--skip") + 1])
    show_names = "--names" in sys.argv
    c = sqlite3.connect(path)
    s = dict(c.execute("select id, value from StringIds"))
    ranges = []
    for start, end, text, textid in c.execute("select start, end, text, textId from NVTX_EVENTS where end is not null order by start"):
        txt = text if text is not None else s.get(textid, "")
        if txt and txt.startswith(prefix):
            ranges.append((start, end, txt))
    kern = list(c.execute("select start, end, demangledName, gridX, gridY, gridZ, correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start"))
    if prefix == "--graph":
        min_k = int(sys.argv[3])
        launches = {cid: (a, b) for a, b, n, cid in c.execute(
            "select start, end, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME") if "GraphLaunch" in s.get(n, "")}
        groups = defaultdict(list)
        for k in kern:
            if k[6] in launches:
                groups[k[6]].append(k)
        ranges = []
        for cid, ks in sorted(groups.items(), key=lambda kv: kv[1][0][0]):
            if len(ks) >= min_k:
                ranges.append((launches[cid][0], max(k[1] for k in ks), f"graph {cid}"))
    ranges = ranges[skip:]
    if not ranges:
        print("no ranges"); return
    kern = [k[:6] for k in kern]
    kern = [(a, b, s.get(n, str(n)), (gx, gy, gz)) for a, b, n, gx, gy, gz in kern]
    # host-side: runtime API calls inside the range
    rt = list(c.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start"))
    rt = [(a, b, s.get(n, str(n))) for a, b, n in rt]

    tot = defaultdict(float); cnt = defaultdict(int); names = defaultdict(lambda: [0, 0.0])
    agg = defaultdict(float)
    rt_agg = defaultdict(lambda: [0, 0.0])
    ki = 0
    for (r0, r1, txt) in ranges:
        ks = [k for k in kern if r0 <= k[0] <= r1]
        if not ks:
            continue
        busy = 0; cur_s, cur_e = ks[0][0], ks[0][1]
        for a, b, _, _ in ks[1:]:
            if a > cur_e:
                busy += cur_e - cur_s; cur_s, cur_e = a, b
            else:
                cur_e = max(cur_e, b)
        busy += cur_e - cur_s
        ksum = sum(b - a for a, b, _, _ in ks)
        agg["wall"] += r1 - r0
        agg["first_kernel_delay"] += ks[0][0] - r0
        agg["gpu_span"] += ks[-1][1] - ks[0][0]
        agg["busy"] += busy
        agg["ksum"] += ksum
        agg["nk"] += len(ks)
        agg["n"] += 1
        for a, b, n, g in ks:
            cat = category(n, g)
            tot[cat] += b - a; cnt[cat] += 1
            short = re.sub(r"\(.*", "", n)[:150]
            names[(cat, short)][0] += 1; names[(cat, short)][1] += b - a
        for a, b, n in rt:
            if r0 <= a <= r1:
                rt_agg[n][0] += 1; rt_agg[n][1] += b - a
    N = agg["n"]
    print(f"ranges={N} prefix='{prefix}'")
    print(f"wall/call        {agg['wall']/N/1e6:9.3f} ms")
    print(f"launch->1st kern {agg['first_kernel_delay']/N/1e6:9.3f} ms")
    print(f"GPU span         {agg['gpu_span']/N/1e6:9.3f} ms")
    print(f"GPU busy (union) {agg['busy']/N/1e6:9.3f} ms")
    print(f"sum kernel time  {agg['ksum']/N/1e6:9.3f} ms")
    print(f"idle in span     {(agg['gpu_span']-agg['busy'])/N/1e6:9.3f} ms")
    print(f"kernels/call     {agg['nk']/N:9.1f}")
    print("\ncategory                                              ms/call   share   kernels/call  us/kernel")
    for cat in sorted(tot, key=lambda k: -tot[k]):
        print(f"{cat:52s} {tot[cat]/N/1e6:9.3f} {100*tot[cat]/agg['ksum']:6.1f}% {cnt[cat]/N:10.1f} {tot[cat]/cnt[cat]/1e3:9.2f}")
    print("\nhost runtime API per call (count, ms):")
    for n in sorted(rt_agg, key=lambda k: -rt_agg[k][1])[:12]:
        print(f"  {n:45s} {rt_agg[n][0]/N:8.1f} {rt_agg[n][1]/N/1e6:9.3f}")
    if show_names:
        print("\ntop kernels:")
        for (cat, nm), (k, t) in sorted(names.items(), key=lambda kv: -kv[1][1])[:45]:
            print(f"  {t/N/1e6:8.3f} ms {k/N:7.1f}x  {t/k/1e3:8.2f} us  [{cat[:22]}] {nm}")


if __name__ == "__main__":
    main()
