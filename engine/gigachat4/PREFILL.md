# GigaChat4 chunk path (prefill)

Branch `g4-prefill` (worktree `/data/orinfer-g4p`, off `g4-decode` d7b95fb). Outputs: `/data/orinfer-g4p-out/`.
Tags: **[M]** measured on this box, **[I]** inferred.

## Interface (agreed with the module owner)

`void g4_prefill(Engine& e, const int* d_toks, int T, bool want_logits, cudaStream_t s)` in
`engine/gigachat4/g4_prefill.cuh`, included by `g4.cu` after `Engine` (needs `G4_GDN_REAL` and `G4_MLA_REAL`).

- `d_toks`: T token ids on the device for positions `*e.s.pos … *e.s.pos + T − 1`; returns with `*e.s.pos += T`.
- T ≤ 2,048 (`pf4::PF_TMAX`) and T ≤ `e.max_ctx − pos`; the caller splits longer prompts.
- One host synchronisation at entry (reads the position: rows beyond 2,048 positions need the selection kernels).
- Leaves exactly the state the decode loop needs: `e.gst[il].S`, `.conv`; `e.mst[il].kv`, `.ik` rows of the chunk;
  last-row logits in `e.s.logits` if `want_logits` (computed by the decode head kernels from the last residual row).
- Scratch: own buffers allocated on the first call (per `max_ctx`), see "Memory"; of `e.s` it writes `x`, `partA`,
  `actE`, `hout`, `logits`.
- Forced routing (`e.s.forced`, by absolute position) is honoured as in the decode path.

## Accepted inputs and refusals (for the integrator)

`bool g4_prefill_handles(const Engine& e, int pos0, int T)` says whether a chunk is accepted. Accepted:
- 1 ≤ T ≤ 2,048 (`pf4::PF_TMAX`), pos0 ≥ 0, pos0 + T ≤ `e.max_ctx`;
- any depth: rows with ≤ 2,048 positions attend to every earlier position (stage 1), deeper rows to their indexer
  selection (stage 2, verified on S5 below). `G4PF_NODEEP=1` / `pf4::allow_deep() = false` restricts acceptance
  to pos0 + T ≤ 2,048 (51b24c4 had this restriction as its default).
- Anything else: `g4_prefill` prints the reason and calls `exit(1)` before launching any kernel (T ≤ 0 returns
  without doing anything). It never leaves partially written state for a refused chunk.

What the integrator must do:
1. Build `g4.cu` with `-DG4_GDN_REAL -DG4_MLA_REAL` and `#include "g4_prefill.cuh"` after `struct Engine`
   (it also includes `g4_pf_gemm.cuh`, `g4_pf_mla.cuh`, `g4_pf_gdn.cuh` and the header-only `<nvtx3/nvToolsExt.h>`).
2. Capture the decode graphs before the first prefill (as `Engine` does at start-up): `capture_one`'s warm-up
   ends with `reset()`, which would wipe a prefilled state.
3. Do not call it inside a stream capture the first time: the first call per `max_ctx` allocates its scratch
   (`cudaMalloc`, ~773 MB at `PF_TMAX` 2,048 plus ≈ 0.25 MB per 1,000 positions of `max_ctx` for the selection
   scores) and sets kernel attributes. It synchronises the stream once at entry to read the position.
4. Prompt of N tokens from position P: chunks of ≤ 2,048 while `g4_prefill_handles` holds, `want_logits` only on
   the last chunk; the logits of the last prompt row are then in `e.s.logits` (decode head kernels), `*e.s.pos`
   = P + N, and decode steps continue from there (checked: greedy 16/16 identical to the token path). No extra
   decode step for the last position is needed. Fall back to the token path for chunks it refuses.
5. `e.s.forced` (forced routing by absolute position) is honoured; forced selections (`sel_all`) are not.

## Files

| File | What |
|---|---|
| `g4_prefill.cuh` | entry point, buffers, GatedNorm / embedding / router / top-8 / grouping kernels, the layer loop |
| `g4_pf_gemm.cuh` | f16 tensor-core GEMMs: copy of the Inkling chunk GEMM cores (`k_gemm`, `k_gemm_fd`) with GigaChat4 epilogues (f32 rows, fused gate/up clamped SwiGLU, softcapped head) |
| `g4_pf_mla.cuh` | MLA over a chunk: glue (decode arithmetic, f16 q latent), per-query attention over the causal range or the selection list, v_b + gate output stage |
| `g4_pf_gdn.cuh` | GDN over a chunk: parallel row records, sequential scan with gdn.cuh `gdn_core()`, parallel output stage |
| `tools/g4/g4pf.cu`, `Makefile.pf` | test / bench binary (`vs`, `chunks`, `gdnab`, `run`, `bench`) |
| `tools/g4/pf_job_*.sh` | the jobs whose numbers are quoted here |

Build: `GPU_RUN_GB=4 gpu-run build make -f tools/g4/Makefile.pf -j2` → `build/g4/g4pf`.

## Design

(see the header comments of each file; summary below, numbers in the next sections)

Per layer, T rows:
1. GatedNorm of the residual rows (one 320-thread block per token, 8 consecutive elements per thread) → f16 rows.
2. Concatenated projection: one f16 GEMM per segment (Q4_K or Q6_K weights dequantized to f16 tiles, f32 accumulate).
3. GDN layers: `g4_pf_gdn.cuh` (or `gdn.cuh gdn_enqueue_rows` with `G4PF_GDN_ROWS=1`).
   MLA layers: `g4_pf_mla.cuh`.
4. Output projection GEMM, then one kernel: post-norm, residual add, next pre-norm (f16 + f32 rows for the router).
5. FFN. Layer 0: gate|up GEMM with the clamped SwiGLU in the epilogue, down GEMM. MoE layers: router (bf16 weights,
   f32 activations, sigmoid), top-8 with bias, device grouping by expert (Inkling's `k_pf_group`), grouped gate|up
   GEMM (SwiGLU epilogue), shared-expert gate|up GEMM, grouped down GEMM, shared down GEMM; the slot-order combine
   (the decode order: routed slots 0..7 weighted, then the shared slot with weight 1) is fused into the next
   post-norm kernel.

Chunk-size independence by construction: every per-row computation (GEMM rows: one accumulator chain per output in
fixed k order; norms; router; attention over the row's own key list in fixed absolute order; the GDN scan) depends
only on the row's inputs, never on the chunk boundaries or the other rows of a tile.

## Status

- Stage 1 (contexts up to 2,048 positions, every earlier position attended): **correct** (numbers below).
- Stage 2 (real selection beyond 2,048 positions): **correct** on S5 (3,000 tokens; numbers below).
- Speed: see "Speed" (depth 0 beats llama.cpp at every length; deep chunks are bound by the selection scan and
  the per-query attention gather).

## Correctness, stage 1 [M]

Jobs: `tools/g4/pf_job_s1.sh` (log `/data/orinfer-g4p-out/j2.log`), FP64 comparison with `tools/g4/cmp_dump.py`.

| Check | Result | Bar |
|---|---|---|
| FP64 unit s1 (24 tokens), routing forced, rope f64, one chunk: per-layer rel. RMS | worst attn_out 9.7e-4 (L31), l_out ≤ 7.4e-4 | (decode path: ≤ 2.5e-2) |
| same, all-row logits vs FP64 | KLD 1.30e-6 (max 2.0e-5), top-1 24/24, rel. RMS 3.8e-4 | ≤ 1e-3 rel: **met** |
| FP64 s140 (140 tokens), routing forced, one chunk: logits | KLD 1.19e-6 (max 2.3e-5), top-1 140/140 | decode path on the same: KLD 4.0e-4, top-1 98.57 % |
| S2 (1,100 tokens, hf32), chunks of 550 vs the decode path, free-running: all-row logits | KLD mean 3.66e-2, median 6.4e-5, p90 2.0e-2, p99 0.29, max 11.1; top-1 97.64 % (26 mismatches, 12 of them at a decode top-2 gap < 0.02) | ≤ 3e-3: **not met**, see below |
| same, routing forced from the llama.cpp S2 dump in both paths | KLD mean 4.79e-3 (one position, t = 896, contributes 3.8e-3 of it), median 4.7e-6, p99 2.1e-2; top-1 99.18 % | |
| last-row logits (decode head kernels on both), free / forced | KLD 1.2e-5 / 4.1e-7, top-1 equal | **met** |
| greedy continuation, 16 tokens after S2 | 16/16 identical | **met** |
| GDN state / conv ring after S2 vs decode path, free / forced | S rel 5.2e-2 / 1.6e-2; ring rel 3.4e-2 / 1.1e-2 | "bit-identical": **not attainable** with tensor-core projections, see below |
| MLA caches after S2 vs decode path, free / forced | kv rel 8.6e-2 / 2.3e-2, ik 6.2e-2 / 1.7e-2 | |
| chunk-size independence, S2: one chunk of 1,100 vs chunks of 300, 550 and 1 | S, conv, kv, ik, last logits: **0 bytes differ** in every case | bit-identical state: **met**; caches and logits also bit-identical |
| GDN chunk kernels (`g4_pf_gdn.cuh`) vs `gdn_enqueue_rows` on the same chunk | S, conv, caches, all 141M all-row logits: 0 differ | bit-identical |

## Chunk-split defect in b37ca51 (results identical only for chunks starting at multiples of 4) — fixed

Found by the integrator: at b37ca51, splits with boundaries every 64, 36 or 4 positions gave identical bytes, but
splits every 35, 301 or 733 positions changed the recurrent state by 0.6–1.4 % and the logits by 0.5–2.6 %. The
chunk-size tests here had used 300, 550, 1,000, 2,048 + 952 and 1 (all but 1 multiples of 4).

Cause [M, `g4pf unit`, model-free]: the GatedNorm kernel of the speed round (`k_gn_post_pre<MOE, 4>`, 4 tokens per
block) gave a token different bytes depending on its index inside the block: shifts of 1, 2, 3, 5, 6, 7 rows changed
about a third of the output elements, shifts of 4 none (both the plain and the MoE variant). The per-token code is
unrolled 4×, and expressions with two products in one sum (`s += a*b + c*d` in the gate dot) were contracted
into FMAs differently in the copies. The router (8-token tiles) and the two attention kernels were row-invariant.
Fix: every floating-point operation in the GatedNorm kernels and in the router's dot is now an explicit
round-to-nearest intrinsic (`__fmaf_rn`, `__fmul_rn`, `__fadd_rn`, `__fdiv_rn`), so no copy can be contracted
differently. After the fix `g4pf unit` reports every shift 0..7 identical for all four kernels.

Standing regression for any change (`tools/g4/pf_job_split.sh`, one model slot; `g4pf unit` needs no model):
- `g4pf unit`: row invariance of the multi-token kernels (GatedNorm plain and MoE, router, attention pairs at both
  parities against one query per block);
- S2 (1,100 tokens, depth 0): one chunk vs chunks of 35, 301, 733, 1, 4, 37 then 301s, 13 then 97s;
- S5 (3,000 tokens, crosses 2,048): 2,048 + 952 vs chunks of 35, 301, 733, 1,001 then 1,000s, 2,047 then 301s,
  37 then 2,048 (odd starting positions on both sides of 2,048);
- FP64 s140, routing forced: one chunk vs a first chunk of 37 followed by chunks of 35.

Results [M, `/data/orinfer-g4p-out/js.log`]:

| | b37ca51 (defect) | f2d8f16 (fix) |
|---|---|---|
| S2, one chunk vs chunks of 35 / 301 / 733 / 1 / 37 | S rel 1.4e-2 / 8.5e-3 / 5.8e-3 / 2.0e-2 / 1.5e-2; last logits rel 2.6e-2 / 2.5e-2 / 5.1e-3 / 8.3e-3 / 1.0e-2 | — |
| S2, one chunk vs 35, 301, 733, 1, 37 + 301s, 4, 13 + 97s | | **0 bytes differ** (S, conv, kv, ik, last logits), every split |
| S5, 2048 + 952 vs 35, 301, 733, 1001 + 1000s, 2047 + 301s, 37 + 2048s | | **0 bytes differ**, every split |
| FP64 s140 forced, one chunk / first 37 then 35s: logits KLD | 1.52e-6 / 1.23e-6 (top-1 140/140 both) | 9.7e-7, the two runs bit-identical |

Misaligned chunks at b37ca51 were different, not worse: against FP64 the misaligned split was as close as the aligned
one (KLD 1.23e-6 vs 1.52e-6). The difference was compiler-chosen rounding inside the norm, which the free-running
model amplifies into 0.5–2.6 % logit differences, as any other last-bit change does.

## Correctness, stage 2 (selection beyond 2,048 positions) [M]

Job: `tools/g4/pf_job_s2.sh` (log `/data/orinfer-g4p-out/j4.log`). S5 = 3,000 tokens of text (llama.cpp set).

| Check | Result |
|---|---|
| S5 vs decode path, chunks of 1000, free: all-row logits | KLD mean 1.68e-2, median 2.0e-4, top-1 97.67 %; per 100-position block after position 2,048: 2.0e-3 … 6.2e-3 (no rise where selection starts; the large blocks are at 800–1000, as on S2) |
| same, routing forced from the llama.cpp S5 dump | KLD mean 1.19e-3 (≤ 3e-3: **met**), median 2.0e-5, top-1 99.17 %; blocks after 2,048: 1.3e-4 … 5.5e-4 |
| last-row logits, free / forced | KLD 1.1e-3 / 5.9e-4, top-1 equal |
| greedy 16 after S5 (chunks 2048 + 952) | 13/16 identical; first difference at step 13 where the decode path's top-2 gap is 0.095 (the owner's engine vs llama.cpp diverged at a gap of 0.10 on S3) |
| chunk-size independence at depth: 2048 + 952 vs chunks of 300 vs chunks of 1000 | S, conv, kv, ik, last logits: **0 bytes differ** |

The selection itself is the decode block's kernels (`k_idx_scan`, `k_topk_a/b/c`) run over groups of 64 rows: a
row's scores, threshold and list are exactly those of the one-row decode call for the same query and caches
(mla.cuh's verify-row tests).

How to read the decode-path comparison:
- The chunk path is ~300× closer to the FP64 reference than the decode path (KLD 1.2e-6 vs 4.0e-4 on 140 forced
  tokens). Its projections take f16 activations and f16-rounded dequantized weights with f32 accumulation; the
  decode path quantizes every activation to q8_1 (~0.5–1 % per projection). The decode-vs-chunk differences are
  therefore almost entirely the decode path's q8_1 error.
- Free-running, that difference is amplified by routing flips (192 experts, top-8, near-ties) exactly as between
  llama.cpp and itself on this sequence (owner's STATUS: KLD 3.29e-2, max 11.3, top-1 97.0 %). The design's bar
  allows 2 × that noise (6.6e-2): met under that reading. With routing forced the mean is 4.8e-3, dominated by one
  position; the median is 4.7e-6.
- The GDN *block* is bit-identical between the chunk path and T decode steps for the same projection rows (the
  `gdnab` check above, and gdn.cuh's own `replay` tests). Whole-pipeline state cannot be bit-identical to the decode
  path, because the decode path's projections are q8_1 dp4a matvecs and the chunk path's are f16 tensor-core GEMMs;
  making them equal would need int8 tensor-core GEMMs that replay mv.cuh's per-lane float epilogue and butterfly
  order exactly (possible in principle, not attempted).

## Speed [M]

Exclusive `gpu-run bench` (`tools/g4/pf_bench.sh`), jetson_clocks, eager launches (no CUDA graphs), one chunk of
N tokens after D positions (D filled untimed), median of 2–3 runs. Text = `text.i32` (15,120 tokens of
`orinfer-giga-ref/text.txt`, repeated for the depth fills); random = uniform ids 1000..120000.

| | pp39 | pp256 | pp1024 | pp2048 |
|---|---|---|---|---|
| llama.cpp (coordinator's numbers) | — | 628 | 731 | 711 |
| 51b24c4 (stage 1), random | 243 | 704 | 1036 | 1095 |
| 51b24c4, text | 251 | 684 | 1018 | 1085 |
| b37ca51 / f2d8f16, text | 258 | 753 | 1182 | 1279 |
| + expert tail jobs (uncommitted until regressed), text | | 757 | 1203 | 1288 |

At depth (b37ca51; the split fix does not change speed):

| | pp256 | pp2048 |
|---|---|---|
| depth 8,192, random / text | 597 / 562 | 908 / 907 |
| depth 32,768, random / text | 487 / 470 | 679 / 680 |
| depth fill 0 → 32,768 in chunks of 2,048 | | 836 tok/s average |

Tile policy sweep at pp256 / pp2048, text (b37ca51): experts 32-token tiles everywhere 752 / 1127; 16 everywhere
656 / 859; no fragment-direct GEMM 753 / 1280 (no change); dense 32-token tiles 686 / 1101. The defaults (dense 16
below 64 tokens else 64; experts 16 / 32 / 64 by length) stay. Expert tail jobs (an expert's remainder of ≤ 32 pairs
in a 32-token launch instead of a mostly empty 64-token job): +0.6 % at 2048, +1.8 % at 1024.

### Budget (nsys, `tools/g4/pf_prof.sh`, kernels assigned to NVTX ranges; ms per chunk, text)

| class | pp256 d0 | pp2048 d0 | pp2048 d8192 |
|---|---|---|---|
| wall | 342 | 1611 | 2276 |
| GEMM experts gate|up (SwiGLU epilogue) | 141 | 366 | 364 |
| GEMM experts down | 78 | 229 | 227 |
| GEMM projections (GDN qkv|z|b|a, MLA q_a|kv_a|gate|ik|iw) | 34 | 266 | 270 |
| GEMM output projections | 12 | 93 | 93 |
| GEMM shared expert, layer-0 FFN | 10 | 72 | 73 |
| GEMM MLA q_b|iq_b, k_b (absorption), v_b | 10 | 79 | 79 |
| GDN (records 40, scan 110, output 16 at 2048) | 22 | 168 | 168 |
| GatedNorms (incl. the MoE combine) | 18 | 121 | 121 |
| router + top-8 + grouping | 7 | 63 | 62 |
| MLA glue (glue1, query ropes) | 4 | 35 | 35 |
| MLA attention | 3 | 116 | 384 |
| MLA selection (indexer scan 291 + top-k) | — | — | 390 |
| head (1 row) | 1.5 | 1.5 | 1.5 |

What limits it now:
- Depth 0, long chunks: the GEMMs are 65 % (1.06 s of 1.61 s at 2048), at 4.4–6.8 T MAC/s (9–14 TFLOP/s), the
  same range as the Inkling chunk GEMMs they are copied from (bound by the f16 tile dequant and the L1/shared
  pipe). The GDN scan is gdn_core-bound (≈ 2.2 µs per row per layer; bit-identity to the decode block fixes its
  arithmetic); 16-row record tiles changed nothing (1601 vs 1603 ms).
- The MoE combine in the norm kernel reads 8 f32 expert rows per token (168 MB per layer at 2048): about 3 ms of the
  ~4 ms per MoE norm kernel is that DRAM traffic.
- Short chunks (pp39–256): the expert GEMMs (64 % at 256) stream nearly every expert of every layer; floor ≈ 22.7 GB
  / 160 GB/s ≈ 142 ms at 256 tokens, measured 342 ms.
- Depth: per chunk of 2048 at depth 8192, selection (+390 ms: the decode block's indexer scan over groups of 64
  rows, ≈ 8 TFLOP/s) and the per-query attention over 2,048 gathered keys (+268 ms: one query per block, 157 KB of
  shared memory → 1 block per SM, every row gathers its own 2,048 latent rows) are the whole difference to depth 0.

Next steps, in order of expected gain:
1. Deep attention with two queries per block over the union of their list tiles (per-row key maps into one shared
   tile, so each row's arithmetic stays exactly k_pf_attn's and chunk-split identity holds); halves the gather.
2. A dedicated indexer-score GEMM for chunks ([T·64 heads × 128] × [128 × n], ReLU·iw and head sum in the
   epilogue) instead of the decode scan's per-row A-fragment reloads.
3. f16 expert-down rows (halves the combine traffic; costs ~3e-4 relative per expert output).
4. CUDA graphs per chunk length (launch overhead is small: < 1 % at ≥ 256 tokens).
