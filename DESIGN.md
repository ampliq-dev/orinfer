# orinfer — design (v1)

A C++/CUDA inference engine for exactly one model, **Inkling-2-Mini** (`inkling2_loop`), on exactly
one machine, **Jetson AGX Orin 64 GB** (sm_87, 16 SMs, unified LPDDR5, measured 177 GB/s read).
Behavioural reference: llama.cpp `beb9d49` at `/data/llama.cpp` on
`/data/models/Inkling-2-Mini-AD-Q4_K.gguf` (sha256 `2bfc233e…`, = `AtomicChat/Inkling-2-Mini-GGUF`).

Tags used below: **[M]** measured on this box (leg 1, files under `/data/prof/`),
**[R]** read from source, **[I]** inferred / estimated, not yet measured.

---

## 0. What the profile says (the facts the design rests on)

Full tables are in `PROFILE.md`. The short version:

**Decode (1 token, depth 256): 44.0 ms/token [M].**
- 21 CUDA graph launches per token. The GPU is busy 98.7% of the wall time, with 0.1 ms of gaps
  (graph-level trace) [M]. The host is **not** the bottleneck: the pinned CPU core is spinning in
  `cudaStreamSynchronize`.
- 6,264 kernels per token. The "10,755 nodes" figure counts views and no-ops [M].
- Weight-streaming matmuls take 28.6 ms for 3.77 GB, an average of 132 GB/s [M]:
  - experts 14.2 ms for 1.85 GB at 130 GB/s;
  - Q8_0 projections, head and controllers 14.5 ms for 1.92 GB at 133 GB/s;
  - the 469 MiB head alone runs at 174 GB/s, and q/gate at 157 GB/s.
- **Experts do not lose half the bandwidth.** They stream at the same rate as the dense Q8_0
  matmuls [M]. The explanation in AGENTS.md/llama.md is refuted, and so is its 3.42 GB/token
  figure: the true figure is 3.83 GB = 3.57 GiB/token.
- The remaining ~15 ms is about 5,500 non-matmul kernels at 1.5–4 µs each: copies, concats,
  elementwise ops, norms, q8_1 quantization, small f32 matvecs and cuBLAS sgemm [M]. This is GPU
  execution time of tiny kernels inside graphs, not launch gaps.
- The ~18 ms overhead estimate in the brief is about right in size [M]; the mechanism is
  on-GPU per-kernel cost, not host launches.

**Decode batch scaling [M]** (per `llama_decode` call, depth 256, random tokens):

| tokens/call | ms/call | ms/token |
|---|---|---|
| 1 | 44.0 | 44.0 |
| 2 | 64.3 | 32.2 |
| 4 | 87.5 | 21.9 |
| 8 | 133.9 | 16.7 |

Going from 1 to 2 tokens adds +19 ms:
- +9 ms expert bytes, since the union grows from 8 to about 15.5 experts per visit;
- +5.3 ms because flash attention switches from the `vec` kernel (18.7 µs) to the `f16` MMA kernel
  (129 µs) whenever there is more than one query row;
- +3.7 ms of `concat_non_cont` from the depth-mix `ggml_repeat`;
- +2 ms in the Q8_0 matvecs.

**Prefill (one ubatch) [M]:**
- pp256 = 291–298 tok/s, pp2048 = 162–169 tok/s, pp256 @ d8192 = 125.5 tok/s.
- At pp2048, **62% of GPU time is "data movement" of the relative-position bias path**:
  - `k_get_rows_float_vec` alone takes 5.03 s of 12.4 s (105 ms per layer visit). It gathers
    T × n_kv rows of 24 floats each;
  - `cpy` permute-cont, the F32 add of bias + mask, the cast to an F16 per-head mask, and the
    transposes add another ~2.5–2.9 s.
- At pp256 @ d8192, 61% of GPU time is the same path (the gather alone takes 821 of 2,038 ms).
- That path materializes an `[n_kv, T, n_head]` tensor several times per layer visit. Its cost is
  O(T · n_kv · H) and the gather kernel is inefficient, so **prefill gets slower as the batch (or
  the depth) grows**.
- Expert matmuls (MMQ) take 1.2 s at pp2048 (10.4 TFLOP/s), and 308 ms at pp256 (5.1 TFLOP/s,
  streaming the 28 GB of expert weights a ubatch reads at ~92 GB/s).
- FlashAttention with a per-head mask cannot skip masked tiles (`scan_mask` needs `mask->ne[2]==1`
  [R]): 613 ms at pp2048.
- **Caution:** the llama.h default `swa_full=true` makes the SWA layers attend over every cell.
  pp256 @ d8192 then drops to 55.9 tok/s [M], against 129.5 with llama-bench's `swa_full=false`.
  Any harness linking libllama must set `swa_full=false`.

---

## 1. Weights

### 1.1 Source

The original checkpoint, `thinkingmachines/Inkling-2-Mini`, is **not BF16**:
- it is a ModelOpt export: routed experts NVFP4 (E2M1 + E4M3 scale per 16, plus a per-tensor amax)
  in 20 layers and MXFP8 in 4; everything else BF16 [R `hf_quant_config.json`];
- the safetensors file is 19.53 GB;
- the experts were trained or calibrated with NVFP4 activation fake-quant
  (`required_activation_quantization`) [R].

The AtomicChat GGUF on disk was made from it through a BF16 upcast. It re-quantizes the experts to
Q4_K (gate_up) and Q5_0 (down) and the BF16 projections to Q8_0. KLD vs BF16 is 0.008 per the
model card.

**Download status:** the Hugging Face repo answers **HTTP 403 "This model is not available in your
region"** to this Jetson. The local x86 box can fetch it, and an exact mirror exists
(`unsloth/Inkling-2-Mini`, identical file sizes). Neither route was used: it would be working
around a publisher's access restriction, so the decision is left to the user.

### 1.2 v1 decision: the GGUF's blocks, re-tiled, no re-quantization

v1 converts from the local GGUF. It keeps every quantized value bit-exact (Q4_K, Q5_0 and Q8_0
codes and scales) and only re-tiles the bytes for the kernels. Reasons:
1. **Parity.** The correctness reference is llama.cpp on this same file. Identical weights make the
   per-visit comparison tight, so any difference is a kernel bug, not quantization noise.
2. **The format is not the bottleneck** [M]. llama.cpp's own Q8_0 matvec already reaches
   157–174 GB/s on the big tensors, and Q4_K expert matvecs 134 GB/s. The lost time is the ~15 ms
   of glue and the poor efficiency of the small matvecs, not super-block decoding cost.
3. **No blocker.** It works today and does not depend on the region-blocked download.

ninfer-all, an Apache-2.0 fork that runs Inkling-2 on desktop GPUs, made the same choice: "the
weights stay the GGUF's blocks" [R `ref/ninfer-all/docs/inkling2.md`].

### 1.3 v2 options (each one a measured, opt-in experiment, gated on KLD)

| Lever | Bytes/token saved | Precondition |
|---|---|---|
| Dense Q8_0 → 6-bit grouped (q6_g64_fp16-like, 6.25 bpw) | ~0.50 GB (−13%) | re-quantize from Q8_0 (double rounding) or from BF16 if the originals are obtained |
| Dense Q8_0 → 5-bit grouped | ~0.67 GB (−17%) | as above; KLD check |
| Head Q8_0 → Q6 grouped (unpadded 200,058 rows only) | ~0.12 GB (−3%) | KLD check |
| Experts from the original NVFP4 (down 5.5 → 4.5 bpw) | ~0.13 GB (−3.5%) | original download; also *improves* fidelity (exact release weights) |

NVFP4 on sm_87 needs no FP4 hardware:
- E2M1 × 2 gives integers in {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}, exact in int8 and fp16;
- E4M3 scales are exact in fp16;
- decode is a 16-entry LUT; prefill can use `mma.m16n8k16` (int8 or f16) with the per-16 scale
  applied per k-step [I].

### 1.4 Container

A single file, `inkling2-mini.orin`:
- a 4 KiB header: magic, version, JSON directory of `{name, shape, format, layout, offset, bytes}`
  plus model hyperparameters;
- 4 KiB-aligned payload, every tensor 256 B-aligned;
- loaded once with `pread` (O_DIRECT) into a single `cudaMalloc` arena. This is unified memory, so
  there is no host copy kept; 15.4 GiB.

The design follows ninfer's `.ninfer` v3 (header + JSON directory + aligned payload, no runtime
repack) [R], without its multi-file and sharding machinery.

The converter is Python (`tools/convert.py`). It uses `gguf-py` from the llama.cpp tree read-only
and numpy only, so no torch is needed. It writes:
- **Experts:** per layer, one bank `[128][rows][K]`.
  - The gate_up bank keeps the GGUF's interleaving (rows 0–1151 gate, 1152–2303 up [R
    build_moe_ffn]).
  - Super-blocks are re-tiled so one warp reads contiguous 16 B per lane over a row tile
    ("row-split", as ninfer), with scales in a separate plane.
- **Dense projections that share an input are concatenated** into one matrix per layer, so one
  launch reads them:
  - rows Q(3072) | gate(3072) | K(1024) | V(1024) | rel(384) | sink(24) | kconv(32) | vconv(32),
    giving 8,632 × 2304 Q8_0 (rows padded to a multiple of 16; kconv/vconv only in layers
    5/11/17/23);
  - in looped passes Q, K and V take different inputs (controller outputs), so the kernel takes
    one input pointer per row segment.
- **Loop controllers:** the 4 `down` (4608→64) of a layer as one 256 × 4608 matrix, and the 8
  gain/forget (64→2304) as one 18,432 × 64 matrix. Two launches per looped visit instead of 12.
- **Small F32 tensors** (router 128 × 2304, depth-mix queries, rel tables, conv taps, norms, clip
  scales, `exp_probs_b`) are copied as F32.
- `token_embd` stays Q8_0. Rows are gathered and dequantized on the GPU.

---

## 2. Memory layout (unified LPDDR5, one arena)

| Region | Size | Notes |
|---|---|---|
| Weights | 15.38 GiB | one `cudaMalloc`; read-only |
| KV, full-attention visits (8 visits: 5, 11×3, 17×3, 23) | 32 KiB/token in F16 | K and V `[pos][8 heads][128]` per visit; 256 MiB at 8k, 1 GiB at 32k |
| KV, SWA rings (40 visits × 1024 positions × 8 × 128 × 2 × F16) | 160 MiB fixed | ring indexed by `pos mod 1024` |
| Short-conv history (48 visits × 3 taps × (2·1024 + 2·2304) channels × F32) | 3.8 MiB | per sequence |
| Depth-mix block stack | ≤ 9 blocks × 2304 × F32 × T | per call; mixes read normalized blocks |
| Activations / scratch | ~64 MiB at T=2048 | sized for the largest prefill chunk |
| Logits | 200,058 × F32 per output row | only the unpadded vocabulary is computed |

F16 KV matches llama.cpp, for parity. MXFP8 (what the release trained with, 16.5 KiB/token per
ninfer-all [R]) is a v2 option.

`cudaMalloc` on Orin returns physically contiguous-enough device memory. Pinned/managed memory is
not used for weights, since the GPU's coherent path is faster for streaming [I; to verify with
`bw_bench`].

---

## 3. Decode path (T = 1)

### 3.1 Per layer visit (prelude, coda and pass 0 of the core)

| # | Kernel | Reads | Fuses |
|---|---|---|---|
| 1 | `attn_in` | block stack + cur | depth-mix (scores over ≤8 normalized states, softmax, weighted sum) for the attention query; RMSNorm(s); writes the input vector(s), plus a q8_1 copy if the matvec wants it |
| 2 | `proj_qkvg` | 19.9 MB Q8_0 | one matvec over the concatenated Q/gate/K/V/rel/sink/conv-proj rows |
| 3 | `attn_epilogue` | — | Q clip and τ scale; K short-conv (+ dynamic taps), clip, KV write; V short-conv, RMSNorm, KV write; R clip and τ; rel table projection (16 × 1025) − sink; conv-history update |
| 4 | `attention` | KV | split-K decode attention with the relative bias computed in-kernel from (R·table)[distance], zero sink, softmax; 8 KV heads × 3 query heads |
| 5 | `attn_combine` | — | split reduction, sigmoid(gate) ⊙ out, q8_1 of the result |
| 6 | `proj_o` | 7.5 MB | o-proj matvec; epilogue: post short-conv + residual (or start a new block) |
| 7 | `ffn_in` | block stack | depth-mix for the FFN; RMSNorm; router matvec (128 × 2304 F32, 1.2 MB); sigmoid, +bias, top-8, normalize, ×8 |
| 8 | `expert_gate_up` | 8 × 2.85 MiB | gate_up matvec for the 8 selected experts; SiTU epilogue (β·tanh(g/β)·σ(g) · λ·tanh(u/λ)) × router weight → down input |
| 9 | `expert_down` | 8 × 1.74 MiB | down matvec for the 8 experts with a fixed-order sum over experts; epilogue: post short-conv + residual |

**Looped passes 1–2** add `ctrl_down` (256 × 4608 matvec over the 4 concatenated
`[norm(cur); norm(msg)]` inputs) and `ctrl_apply` (gain/forget 18,432 × 64, tanh, mix). The
message depth-mix folds into kernel 1.

**Per token:** 48 × 9 + 24 × 2 + embed + final mix/norm + head + softcap/argmax ≈ **485 kernels**,
against 6,264 [I count from the plan above].

The router (kernel 7) needs only the post-mix vector. With CUDA graphs, kernels 7→8→9 are a strict
chain, as are 1→…→6. The only overlap is between visits, which are serial. So the design aims at
few kernels and at each matvec hitting its bandwidth, not at concurrency.

### 3.2 Matvec kernels (the 90% of decode time)

- **Row-split, warp-per-row-group, split-K across warps in a block** (ninfer
  `token_swiglu`/`q4_ksplit` style [R]).
- **Activation as int8 q8_1** (as llama.cpp, `dp4a`) or as f16 with fp32 FMAs. Both are cheap at
  T=1, where the kernel is memory-bound. q8_1 gives parity with llama.cpp in `--parity` mode; the
  default is to be decided in leg 2 by measurement.
- **Grid sized to saturate 16 SMs** with ≥ 8–16 resident warps/SM. For a 2.4 MB matrix that is
  the difference between 135 and 165 GB/s [M: llama.cpp's k/v matvec at 135 vs its head at 174].
- **Expert kernels:** one launch over the 8 selected experts (grid = experts × row tiles). The
  expert ids are read on the device, so the graph stays static.
- **Target efficiency:** ≥ 160 GB/s on every matvec of ≥ 7 MB, ≥ 140 GB/s on the expert launches,
  and the small ones latency-bound at ≤ 6 µs.

### 3.3 Budget and expected decode speed

v1 weights (GGUF blocks), per token:

| Item | Bytes | at 160–165 GB/s |
|---|---|---|
| 48 × proj_qkvg (19.9 MB) + proj_o (7.5 MB) | 1.32 GB | 8.1 ms |
| 48 × experts (8 × 4.59 MiB) | 1.85 GB | 11.5 ms (at 160) |
| Router F32 + controllers + misc | 0.12 GB | 0.8 ms |
| Head (unpadded, 200,058 rows Q8_0) | 0.49 GB | 3.0 ms |
| **Streaming total** | **3.78 GB** | **≈ 23.4 ms** |
| ~485 kernels: latency of the non-streaming ones (~300 × 3–5 µs) plus attention at short context | — | ≈ 2–3 ms |

**Expected v1 decode: ≈ 26 ms/token → 37–40 tok/s at short context** (vs 22.7 now, 1.7×) [I].
It rests on two things:
- (a) streaming at ~160 GB/s, which llama.cpp's head/q/gate matvecs already show is reachable [M];
- (b) collapsing ~5,500 glue kernels into ~300 fused ones.

The ceiling with these bytes at 177 GB/s is 21.4 ms (47 tok/s).

With the v2 6-bit dense layers and NVFP4 experts, bytes drop to ~3.15 GB, giving ≈ 21–22 ms →
**45–48 tok/s** [I].

At depth 8192 the full-attention visits add KV reads of 8 × 8192 × 4 KiB = 268 MB/token, about
1.6 ms → ~36 tok/s [I]. llama.cpp measures 20.2.

### 3.4 Batched decode (T = 2..16, for speculative verify / multi-sequence later)

The same kernels with T columns:
- weights are read once and applied to T activations (matvec → skinny GEMM via `mma.m16n8k16`
  with weights as the M operand, as ninfer's `q4_ksplit_mma` [R]);
- experts become the union of the selected experts, grouped by expert on the device.

**Unavoidable cost:** the expert union grows with T. With independent tokens it is 8 → 15.5 →
29 → 52 experts at T = 1, 2, 4, 8 [M on random tokens; real-text overlap is unmeasured]. A
2-token verify therefore reads ≈ 1.45× the bytes of one decode step in *any* engine [I]. That is
why DSpark speculation cannot win much here: at 68% acceptance a step yields 1.68 tokens for
≥ 1.45× the cost, so ≤ 1.16× even with a free drafter.

**Speculative decoding is out of scope for v1.** Before reconsidering it, measure the expert
overlap of adjacent tokens on real text.

## 3.5 As built on the scratch track (leg 3) — where measurement changed the design

Tags as above: [M] measured, [I] inferred.

- **Streaming rate settled [M]** (`build/mvbench`, the engine's own kernels, graph mode, distinct buffers,
  so no L2 reuse): Q8_0 7.5 MB 165–171 GB/s, concatenated 21 MB 172, head 176, 2.5 MB 150, 1.25 MB 97–128;
  Q4_K 8 experts 161; Q5_0 8 experts 160; plain read of the same bytes 169–178. In the engine: concat 170,
  o-proj 166, gate_up 155–158, down 161, head 174 GB/s. The ≥160 GB/s premise of §3.3 holds.
- **Container [changed]:** no `.orin` file and no converter. The engine reads the GGUF directly (O_DIRECT,
  ~7 s for 16.5 GB) and re-lays it out on the GPU into one arena. Only the arena stays resident.
- **Layout [changed]:** concat row order is by activation: q | gate | rel | sink (input 0), k | kconv (input 1),
  v | vconv (input 2), 8,600 / 8,664 rows. Q4_K keeps its 144 B blocks split into a qs plane and a 16 B meta
  plane. Expert gate/up rows are interleaved [g0 g1 u0 u1 …] so one warp's 4 rows give 2 SiTU outputs.
  Controller gain/forget rows are interleaved. The head computes only 200,064 rows.
- **Kernels per token [M]:** 482 on the critical path + 48 L2-prefetch kernels on a side branch
  (vs ≈485 planned). Per non-loop visit: glue_a, concat matvec, attention (projection epilogue + split-K +
  merge + gate + q8_1, in one kernel), o-proj, glue_c, router (+top-k in its last block), gate_up (+SiTU +
  q8_1), down. Loop visits add ctrl_down ×2 and ctrl gain/forget ×2 (the latter also do the norms).
- **The glue is costlier than planned [M]:** single-block glue kernels take 9–19 µs, not 3–5. A phase timer
  (`-DGLUE_PROF`) shows they are latency- and issue-bound on one SM (depth-mix 6–8 µs, finish-FFN 4–5 µs).
  Non-streaming critical-path time is ≈4.2 ms/token against the 2–3 ms planned.
- **What did not help [M]:** prefetching the next weight matrix into L2 during a glue kernel shortens that
  matvec (concat 124→115 µs, o-proj 45→36) but slows the latency-bound glue by the same amount: net zero.
  Prefetching the router weights does not help either. What did help, a little: `L2::evict_first` on weight
  streams plus prefetching the next visit's small glue inputs (conv state, norms, queries, rel table) during
  the expert stream.
- **Short-conv state** is a ring of 4 inputs per slot (entry pos & 3), not a shifted window. Then blocks that
  only read (attention splits 1..15) never race with the one block that writes.
- **Result [M]:** 26.95 ms/token = 37.1 tok/s at tg128, depth 0 (§3.3 predicted ≈26 ms, 37–40 tok/s).

---

## 4. Prefill path

### 4.1 Structure per layer visit (chunk of T tokens, T ≤ 2048)

1. depth-mix + norms (row-parallel);
2. **dense projections as GEMM**: concatenated QKVG… weights (8,632 × 2304) × T;
3. epilogue: clips, short-conv over the chunk with history, KV write, rel table;
4. **attention with in-kernel relative bias**: flash-attention-style tiles. The bias for a
   (query i, key j) pair is `R_i · table[:, min(i−j, extent−1)] − sink_i`, computed from the
   16-wide R row and a 16 × 1025 table held in shared memory. Nothing of size T × n_kv is ever
   written. Masked tiles (causal, window) are skipped;
5. gate ⊙, o-proj GEMM + post-conv + residual;
6. depth-mix, norm, router GEMM (128 × 2304 F32 → TF32/F16 MMA), top-8 per token;
7. **grouped expert GEMMs** (see below), SiTU in the gate_up epilogue, a deterministic per-token
   reduction in the down epilogue, then post-conv + residual.

### 4.2 Grouping tokens per expert

A device-side count → scan → index, as ninfer's `grouping.cu` [R]:
- per-expert offsets plus a job list of (expert, token-tile);
- the gate_up kernel gathers token rows on load (no materialized permutation, `cp.async` with
  zero-fill for tile tails);
- the down kernel scatters into per-(token, slot) partials, and a fixed-order reduction adds the 8
  partials per token, so the result is deterministic.

At T = 2048 there are on average 128 tokens per expert per visit. At T = 256 there are 16.

### 4.3 GEMM route on 16 Ampere SMs

**Main route: int8 tensor cores** (`mma.sync.m16n8k32.s8`, s32 accumulate):
- Q4_K/Q5_0/Q8_0 codes expand to int8 in shared memory, with scales applied per 32-group in the
  epilogue of each k-group (fp32);
- activations are quantized per token per 32-group to int8 (q8_1-like). This is exactly the
  arithmetic llama.cpp's MMQ does [R], so parity is preserved;
- tiles of 128 (weight rows) × 64–128 (tokens), `cp.async` double/triple buffering, `ldmatrix`.

**Why int8 and not fp16 MMA:**
- int8 MMA has 2× the fp16 rate on Ampere [I, spec];
- the inputs are already int codes;
- the ninfer-3090 fork found its int8 kernels "never compute-bound", limited by weight streaming
  per token tile [R `ninfer-3090/docs/performance.md:357-359`]. On Orin the balance point is
  similar: ~42 int8 TOPS dense [I] vs 177 GB/s, about 240 ops/byte.

**Weight-streaming bound per ubatch:** all 48 visits' expert banks are about 28 GB, i.e. ≥ 165 ms
per chunk at 170 GB/s, whatever T. At T = 256 that alone caps prefill at ~1,500 tok/s. At
T = 2048 it is negligible and compute dominates.

**Compute:** 8.7 GFLOP/token [I; matches the brief]. At a realistic 12–15 TOP/s on the grouped
int8 GEMMs (llama.cpp's MMQ already does 14.7 TFLOP/s on the dense 27B here [M, llama.md]) that is
≈ 0.6–0.7 ms/token.

cuBLAS is not used for the quantized weights (it would need a dequantized copy). It may be used
for the small F32/F16 pieces (router, rel tables) if a custom kernel is not better.

### 4.4 Expected prefill

At depth 0, pp512–pp2048 should reach **≈ 900–1,300 tok/s, flat or rising with T** (vs 272 →
169 now). The quadratic bias path disappears, attention FLOPs are small at ≤ 2k, and the
expert GEMMs run at ~12 TOP/s [I].

pp256 ≈ 700–900 tok/s, bound by streaming 28 GB of experts per chunk [I].

At depth 8192 each full visit attends over 8k keys: 8 visits × 4·24·128·8192 FLOP/token ≈
0.8 GFLOP/token more, plus the SWA visits. Expect **≈ 600–800 tok/s** [I], against 129.5 for
llama.cpp.

Chunking: prefill runs in chunks of 512–2048 tokens. The chunk size will be chosen by measurement,
which should now pick the largest that fits.

---

## 5. State

| State | Per visit | Lifetime | Update |
|---|---|---|---|
| Full-attention KV | K, V `[pos][8][128]` F16 | sequence | appended at the call's positions |
| SWA KV | ring of 1024 × `[8][128]` × 2 | sequence | written at `pos % 1024`; attention reads `[pos−1023, pos]` |
| Conv history | last 3 inputs of K, V, attn-out, ffn-out (`n_sconv_channels` = 6656 F32) | sequence | shifted by the epilogues |
| Depth-mix blocks | normalized block states of the current token(s) | one call | per-call scratch, nothing carried across tokens |
| Loop bank | previous pass's blocks and output, for the messages | one call | per-call scratch |

Every visit has its own KV and conv state, including the three passes of the core: 48 slots
[R `inkling2-loop.cpp`]. ninfer-all's shared-loop-KV modes change the model (+0.7–2.2% NLL) [R],
so they are not used.

Rollback, needed for speculative decoding later: per-visit conv histories are tiny (80 KB), so a
checkpoint is a 3.8 MB copy. KV rollback is a length reset, and the SWA ring needs the
overwritten slots saved (≤ T × 4 KiB per visit).

---

## 6. CUDA Graphs

- **Decode:** one graph per (T bucket ∈ {1, 2, 4, 8, 16}) × (context bucket). The topology is fixed
  and every dynamic value lives in device memory:
  - position, sequence length, SWA ring base;
  - for the attention, the number of KV splits for the context bucket (2k/8k/32k/128k).

  The graph is captured once at startup per bucket and replayed: ~485 nodes, one launch per token.
  The sampled token is written on the device. The host reads it with a single 4-byte async copy
  plus an event, which is then the only sync per token.
- **Prefill:** eager launches. Each chunk is ~600 kernels of ≥ 50 µs, so launch cost is < 1%
  [I]. ninfer does the same [R].
- Bucket selection on the host costs O(1). There is no graph rebuild during generation, unlike
  llama.cpp, which re-instantiates graphs whenever shapes change (11–22 instantiations per prefill
  call [M]).

---

## 7. What is reused from llama.cpp, and scope

**Reused, linked from `/data/llama.cpp/build/bin`, unmodified:**
- `libllama` for **tokenization and the chat template** only: `llama_tokenize`,
  `llama_token_to_piece`, `llama_chat_apply_template`. The vocab-only model load
  (`vocab_only=true`) avoids touching the weights;
- `gguf-py` for the converter;
- `llbench` + `nsys_budget.py` (in `tools/llref/`) and an eval-callback dumper for reference
  tensors.

ninfer / ninfer-all (Apache-2.0) are reference reading for kernel techniques. Code may be ported
with attribution.

**v1 scope:**
- one sequence;
- prompt in, greedy / temperature / top-p sampling, streaming tokens out;
- a CLI (`orinfer -p ... -n ...`) plus a bench mode (`orinfer-bench`: pp N, tg N, depth D).

**Out of scope for v1:** vision (mmproj), server/HTTP, speculative decoding (DSpark/MTP), multiple
sequences, MXFP8 KV, long-context (>32k) attention kernels, the original-NVFP4 path.

---

## 8. Correctness plan

### 8.1 Reference dumps (done in leg 2)

`tools/llref/lldump` (libllama, `cb_eval`) wrote `/data/orinfer-ref/s{1..5}/`: per call and per cache
slot `l_out`, `ffn_inp`, `ffn_out`, `attn_out` (40 of 48 slots are observable), router `ffn_moe_topk` and
`ffn_moe_weights_scaled`, `result_norm`, logits for every token (`result_output`), `tokens.i32`, `calls.txt`;
S1 also Q/K/V/R per slot. Cache slot → visit: slot<18 → visit=slot; slot 24..47 → visit 18..41;
slot 18..23 → visit 42..47.

| Seq | Tokens | Calls | Use |
|---|---|---|---|
| S1 | 13 (chat-formatted question) | 1 | Q/K/V/R per slot; FP64 arbiter |
| S2 | 1,100 of `text.txt` (llama.cpp README + docs/build.md) | 1 | prefill, crosses the 1,024 window |
| S3 | S2 + 8 greedy tokens | 1 + 8 × 1 | single-token decode |
| S4 | the same 1,108 tokens | 1,100 + 8 | batched decode (verify-like) |
| S5 | 3,000 of `text.txt` | 2 × 1,500 | chunk boundary, depth |

`text.ids` is the whole text (16,397 tokens) as a token-id corpus for benches. The vocab adds no BOS.

### 8.2 Numerical arbiter (done in leg 2)

`tools/ref/inkling2_ref.py` is an FP64 numpy forward over the exactly dequantized GGUF blocks (one
prompt call; ~6 min for S1 on the Orin's CPU). Env `REF_FORCE_TOPK=<dump dir>` replays llama.cpp's
expert choices, `REF_QKV=<dir>` writes Q/K/V/R, `REF_STOP=n` stops after n visits.

Measured on S1 [M]:
- Q/K/V/R at slots 0–5 match llama.cpp to 0.2–0.9% relative RMS (llama.cpp's q8_1 activations).
- **Free-running, the two diverge through router flips:** the top-8 sets differ for 1–7 of 13 tokens at
  most visits from visit 4 on (the router's scores have near-ties), and per-visit `l_out` drifts to
  3–8% relative RMS, with single rows at cos 0.83. Logits: KLD mean 5.5e-2, top-1 12/13, NLL 4.437 vs
  llama.cpp's 4.446.
- **With llama.cpp's routing replayed**, every visit stays within 0.6–2.1% relative RMS (cos ≥ 0.9994)
  and the logits within KLD mean 4.7e-4 (max 1.8e-3), top-1 13/13. This validates the reference's
  semantics (and llama.cpp's) end to end.
- **llama.cpp against itself** [M]: the same 1,100 tokens as one 1,100-token ubatch or inside a
  1,500-token ubatch give logits KLD mean 1.46e-3 (max 8.1e-2), top-1 99.27%. Single-token decode vs one
  8-token call (S3 vs S4): KLD mean 7.8e-5, top-1 8/8. Batch shape alone moves llama.cpp by more than the
  1e-3 KLD the first version of this plan asked for.

### 8.3 Tolerances (revised in leg 2)

Because routing is discontinuous, per-visit hidden-state tolerances only make sense with routing forced.
The engine therefore gets a debug switch that reads the expert ids from a dump instead of its router.

| Check | Mode | Threshold |
|---|---|---|
| Per-visit `l_out`, S1 and S2[:64] | routing forced from the llama.cpp dump | rel. RMS ≤ 2.5e-2 vs llama.cpp at every visit (llama.cpp vs FP64 reaches 2.1e-2), and ≤ that vs the FP64 arbiter |
| Router | free-running, S2 | top-8 sets equal on ≥ 90% of (token, visit) pairs at visits 0–4 (before divergence compounds); every mismatch a near-tie (8th/9th selection score within 2e-3) |
| Final logits | free-running, S2 and S5, teacher-forced tokens | mean KLD(llama.cpp ‖ engine) ≤ 3e-3 (2× llama.cpp's own batch-shape noise), top-1 ≥ 98.5% |
| Mean NLL | free-running, S2, S5 | within ±0.5% of llama.cpp's (S2 1.248225, S5 1.112237) |
| Greedy continuation | S3 | the 8 greedy tokens equal llama.cpp's, or the first difference is at a near-tie (logprob gap < 0.05) |
| Batched == single | engine vs itself | S4-style batch vs single-token decode: KLD ≤ 1e-4, top-1 equal |
| Determinism | engine vs itself | two runs bit-identical |

Unit tests per kernel compare against a CPU FP64 implementation at the model's shapes: depth-mix,
controllers, clip, short-conv, rel bias, SiTU, routing.

---

## 9. Leg plan

1. **Leg 2:**
   - `lldump` + reference dumps;
   - converter + container + loader;
   - FP64 numpy reference;
   - `bw_bench`-style matvec microbench for Q8_0/Q4_K/Q5_0 row-split kernels, to check that
     ≥ 160 GB/s is reachable before building on it.
2. **Leg 3:** the decode path (eager first, then graph capture) to parity; tg bench.
3. **Leg 4:** the prefill path (grouped int8 MMA, bias-in-kernel attention) to parity; pp bench.
4. **Leg 5:** CLI, sampling, chat template; the v2 bit-width experiments with KLD gates.
