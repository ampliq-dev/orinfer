# llama.cpp profile of Inkling-2-Mini on Orin (leg 1, 2026-11-25)

**Setup**
- llama.cpp `beb9d49` (unmodified, `/data/llama.cpp/build/bin`), model `Inkling-2-Mini-AD-Q4_K.gguf`.
- MAXN + jetson_clocks, FA on, F16 KV, `swa_full=false`, full offload.
- Harness: `tools/llref/llbench` (links libllama, NVTX range per `llama_decode`). Random token ids.
- Profiler: nsys 2025.6.3 `--cuda-graph-trace=node`. The node trace inflates decode by ~5%: 46.4 vs
  44.3 ms. Graph-level traces give the true wall time.
- Raw reports: `/data/prof/*.nsys-rep`, `*.sqlite`, `*.budget.txt`. A copy of the budgets is in
  `profile/llama-beb9d49/`. Reproduce with `tools/llref/profile_all.sh`.
- Everything below is measured unless marked *inferred*.

## Throughput (no profiler)

| Test | llbench | llama-bench (earlier, llama.md) |
|---|---|---|
| decode T=1 @ d256 | 44.0 ms (22.7 tok/s) | 22.9 tok/s |
| decode T=2 / 4 / 8 per call | 64.3 / 87.5 / 133.9 ms | — |
| pp256 / pp512 / pp1024 / pp2048 (one ubatch) | 298 / 272 / 238 / 169 tok/s | 299 / — / 237 / 169 |
| pp256 @ d8192 | 125.5 tok/s (55.9 with `swa_full=true`) | 129.5 |

llama-bench `pp1..pp8` numbers (16.6–56 tok/s) are not steady state: each test re-captures
graphs. Use llbench.

## Bytes per token (decode), from the GGUF tensor table

| Part | MiB/token | Share |
|---|---|---|
| Q8_0 projections (q, gate, o 7.17 MiB each; k, v 2.39; rel 0.90; sink 0.06) × 48 visits | 1,307.8 | 35.8% |
| Router F32 (1.125 MiB) × 48 | 54.0 | 1.5% |
| Loop controllers Q8_0 (2.39 MiB) × 24 looped visits | 57.4 | 1.6% |
| Head Q8_0 (201,024 × 2304) | 469.3 | 12.9% |
| Experts: 8 × (gate_up Q4_K 2.848 + down Q5_0 1.740 MiB) × 48 | 1,761.7 | 48.3% |
| **Total** | **3,650 MiB = 3.83 GB** | |

The brief's estimate (~3.5 GiB, ~51% Q8_0) is **confirmed**: 3.57 GiB, 50.3% Q8_0. The
llama.md/AGENTS.md figure of 3.42 GB is low.

## Decode T=1 time budget (node trace, per token)

- Wall 46.5 ms; GPU busy 43.4 ms; gaps inside the GPU span 2.1 ms.
- At graph level: wall 44.3, GPU 43.8, 21 graph launches, 0.1 ms gaps.
- 6,264 kernels.

| Category | ms | Kernels | Notes |
|---|---|---|---|
| Expert matvec Q4_K (gate_up) | 8.54 | 48 | 178 µs each, 23.9 MB → 134 GB/s |
| Expert matvec Q5_0 (down) | 5.62 | 48 | 117 µs, 14.6 MB → 125 GB/s |
| Q8_0 matvecs, of which: | 14.45 | 641 | |
| · q + gate (3072 rows) | 4.59 | 96 | 47.8 µs, 157 GB/s |
| · o-proj (2304 rows) + ctrl gain/forget | 3.91 | 240 | |
| · head (201,024 rows) | 2.83 | 1 | 174 GB/s |
| · k, v (1024 rows) | 1.78 | 96 | 18.6 µs, 135 GB/s |
| · ctrl down (64 rows) / rel (384) / sink (24) / conv-proj (32) | 1.35 | 208 | 45–106 GB/s, latency-bound |
| Data movement (concat, cpy, transpose, pad, get_rows, set_rows) | 4.41 | 1,223 | depth-mix stacks + rel-bias gather |
| Elementwise (add/mul/sub/scale/tanh/sigmoid…) | 3.69 | 2,110 | ~1.75 µs each |
| f32 matvec (router, depth-mix) + cuBLAS sgemm/gemv | 2.09 | ~360 | |
| Norms (rms, l2) | 1.24 | 544 | |
| q8_1 activation quantize | 1.22 | 737 | |
| Flash attention (vec) + combine | 1.00 | 96 | |
| Short conv, softmax, top-k, moe reduce, other | 1.3 | ~560 | |

**Summary:** weight-streaming matmuls take 28.6 ms for 3.77 GB (132 GB/s average); everything else
is 14.9 ms in ~5,500 small kernels.

## Decode batch scaling (node trace, per call)

| T | ms/call | experts Q4_K+Q5_0 | Q8_0 | FA | data mov. | kernels |
|---|---|---|---|---|---|---|
| 1 | 46.5 | 14.2 | 14.5 | 1.0 (vec) | 4.4 | 6,264 |
| 2 | 67.6 | 23.3 | 16.6 | 6.2 (mma f16) | 9.4 | 6,480 |
| 4 | 91.3 | 41.2 | 18.2 | 6.2 | 11.6 | 6,480 |
| 8 | 138.2 | 77.5 | 18.5 | 6.2 | 16.0 | 6,480 |

At T ≥ 2:
- the FA kernel switches from `flash_attn_ext_vec` (18.7 µs) to `flash_attn_ext_f16` (129 µs);
- the depth mix adds `concat_non_cont` (3.7 ms);
- the experts switch to `mul_mat_vec_q_moe` and grow with the union of selected experts.

## Prefill time budget (node trace, per ubatch)

| Category | pp256 (873 ms) | pp2048 (12,421 ms) | pp256 @ d8192 (2,038 ms) |
|---|---|---|---|
| **Rel-bias/mask path:** `k_get_rows_float_vec` | 79 | **5,032** | **821** |
| · `cpy` permute-cont, cast to F16 mask, transposes, add bias+mask, sub sinks (approx.; transposes partly depth-mix) | ~130 | ~2,950 | ~400 |
| Data movement total | 214 (24.7%) | 7,692 (62.3%) | 1,217 (60.8%) |
| Elementwise total | 124 | 1,297 | 170 |
| Expert MMQ Q4_K + Q5_0 | 308 | 1,206 | 299 |
| cuBLAS tf32/sgemm (rel table, depth mix) | 92 | 721 | 92 |
| Flash attention (f16 mma, per-head mask, no tile skipping) | 14 | 613 | 103 |
| Q8_0 MMQ projections | 55 | 358 | 56 |
| Norms, q8_1 quantize, conv, other | ~50 | ~410 | ~55 |
| Kernels/call | 7,072 | 6,624 | 7,024 |

- Expert MMQ: 6.1 GFLOP/token *(inferred)*. That is 5.1 TFLOP/s at pp256, where the 28 GB of
  expert weights a ubatch reads stream at ~92 GB/s, and 10.4 TFLOP/s at pp2048.
- Host side: graph launch/instantiate takes 11–22 `cudaGraphInstantiate` per prefill call. At
  d8192 the graphs were not used (6,944 `cudaLaunchKernel`). GPU gaps are ≤ 16 ms per call, so
  the host is not the limiter.

## Answers

1. **Why is decode slow?**
   - 3.83 GB/token streamed at 132 GB/s (28.6 ms) plus 14.9 ms of ~5,500 tiny glue kernels.
   - The GPU is never idle; the host is not involved (0.1 ms gaps).
   - Expert matvecs stream as well as the dense ones (130 vs 133 GB/s). "Sparse expert access
     loses half the bandwidth" is refuted.
   - Disabling graphs costs 26% because the CPU would then have to issue 6,264 launches per token.
2. **Why is prefill slow, and why does it degrade with T and depth?**
   - The relative-position bias is materialized as `[n_kv, T, 24]` F32 by a `get_rows` gather,
     then permuted, added to the mask and cast to an F16 per-head mask, at every one of 48 visits.
   - That is O(T · n_kv): 62% of pp2048 and 61% of pp256 @ d8192.
   - The per-head mask also disables FA's masked-tile skipping.
   - Expert MMQ itself runs at 5–10 TFLOP/s.
3. **Speculative decoding:** a 2-token verify costs 1.46× a decode step.
   - About 9 ms of that is the expert union (unavoidable in any engine, absent expert overlap).
   - About 9 ms is llama.cpp slow paths: FA mma kernel, `concat_non_cont`.
   - With 68% acceptance, at most ~1.15× is available even in an ideal engine *(inferred)*. Real
     text expert overlap is unmeasured.
