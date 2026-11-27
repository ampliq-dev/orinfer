# Sparse MLA + lightning indexer + top-k: decode block

Files:

- `engine/gigachat4/mla.cuh`: kernels, scratch layout, `mla_enqueue`, `mla_enqueue_rows`.
- `bench/g4_mla_test.cu`: tile test, unit test, deep-cache test, top-k test, verify-row test, benchmarks.
- `bench/g4_mla_ref.py`: builds the block inputs and the FP64 reference data. It uses
  `tools/ref/gigachat4_ref.py` from branch `gigachat4-ref`.

Contract: `engine/gigachat4/iface.h` on branch `g4-decode`, merged unchanged at d5f5108 (FP64 `rope_freq`).

Tags: **[M]** measured on the Orin (MAXN, `jetson_clocks`, exclusive `gpu-run bench` for timings); **[I]** inferred.

## Interface as delivered

- `size_t g4::mla_scratch_bytes(int max_ctx)` sizes scratch for up to `MLA_RMAX` = 8 rows (verify).
  - Size: ≈ 10.4 MB + 32 B per context position, i.e. 14.6 MB at 128k.
  - `mla_scratch_bytes_rows(max_ctx, R)` gives the size for R rows.
  - Scratch is opaque and shared by all MLA layers. It need not be zeroed: the first kernel of each call
    clears the histograms and tickets that call uses.
- `void g4::mla_enqueue(w, st, io, stream)`: one token, exactly as in iface.h.
- `void g4::mla_enqueue_rows(w, st, io, R, stream)`: R ≤ 8 consecutive rows at positions `*pos .. *pos+R-1`.
  - Buffers: `proj` is [R][6400], `out_q8` is [R][4608], `out_f32` is [R][4096] (or null), and
    `force_sel`/`sel_out` are [R][2048] (or null).
  - Every row's results are bit-identical to the one-row call at its position (see "Verify rows" below).
  - The owner still has to put a multi-row IO struct into iface.h.
- `sel_out`: the attended positions in ascending order, padded with −1.
- `force_sel`: used in the order given; −1 entries anywhere are skipped.
- Weight formats are checked at enqueue: `qb_cat` Q4_K, `k_b` Q5_0, `v_b` Q4_K (the GGUF's), with the
  GatedNorm gates in bf16 as iface.h fixes.
- Launch shapes depend only on R. The position is read from device memory, and there are no host
  synchronisations, so the block can be captured in a graph. The bench captures the 8 layers as one graph
  [M].
- Switches, process-wide (host-side `int&` accessors):
  - `mla::mla_rope_mode()`: 0 = hf32 (default), 1 = f64, 2 = ggml32. See "RoPE convention".
  - `mla::mla_scan_threshold()`: tests set it to 0 so that rows below 2,048 positions are scored too.

## Kernels: 9 launches per layer

| # | kernel | grid | what it does | what it reads |
|---|---|---|---|---|
| 1 | `k_mla_glue1` | 17 × R | q_a GatedNorm × α_q → q8_1; kv GatedNorm × α_kv → cache c (f16); k_rope (interleaved rope) → cache; indexer key rms·w + NEOX rope → ik cache; iw/√8192; rope cos/sin table; clears the call state | proj; gate weights (bf16), 0.26 MB |
| 2 | `k_mla_qb` | 896 × 256 threads | q_b ‖ iq_b, 14,336 × 1,536 Q4_K, dp4a against q8_1 (mv.cuh tiles); weights read once for all rows | 12.39 MB |
| 3 | `k_mla_glue2` | 136 × R | q_abs_h = k_b[h]·q_nope_h (Q5_0 dequantized exactly, f32 activation, fixed order); rope of q_rope (interleaved) and of iq (NEOX); scale 0.1308608 folded in; f16 query rows [q_abs ‖ q_rope] (576) and f16 iq | k_b, 1.44 MB |
| 4 | `k_idx_scan` | 48 (R=1) / 32 persistent blocks × 128 threads | `mma.m16n8k16` f16→f32: 64 heads × 128 dims × 64-key tiles (cp.async ring of 3); ReLU·iw; head sum in fixed order; pass-1 histogram (top 11 bits of the score key) | n × 256 B of keys; writes n × 4 B |
| 5 | `k_topk_a` | 16 × R | radix pass 2 (bits 20..10) inside the bin that holds the 2048th score | n × 4 B (L2) |
| 6 | `k_topk_b` | 16 × R | pass 3 (bits 9..0) → exact threshold key T and the number of ties at T to take (lowest positions first); the last block computes per-block output offsets | n × 4 B |
| 7 | `k_topk_c` | 16 × R | ascending list of the 2,048 positions (block scans); or 0..n−1 for n ≤ 2048; or the forced list | n × 4 B |
| 8 | `k_mla_attn` | R × 16 splits × 256 threads | gathers its 128 selected [c ‖ k_rope] rows (cp.async, 3 stages of 32 rows); S = QKᵀ and O = PV on mma (f16 in, f32 accumulate); f32 online softmax; writes a partial (m, l, O[32][512]) | ≤ 2048 × 1152 B |
| 9 | `k_mla_out` | 32 heads × R | merges the 16 splits in fixed order; v_b[h] (Q4_K dequantized exactly, f32 activation); × σ(gate); f32 + q8_1 output | v_b 1.18 MB; partials 1 MB (L2) |

- For n = pos+1 ≤ 2048, kernels 4–6 return immediately: every position is attended, which is the spec's
  min(2048, n) rule.
- The design put the merge, v_b and the gate into the last attention block. They are a separate kernel here:
  a single block merging 1 MB of partials was the slowest choice measured.
- Score key: the IEEE bits are flipped so that a larger score gives a larger unsigned key, and −0 is mapped
  to +0. Ties therefore follow the spec (−0 = +0, lower position first), also when more than 2,048 scores tie
  at the threshold.

### Precision choices

| Item | Precision | Why |
|---|---|---|
| kv / indexer caches | f16 (as fixed by iface.h) | parity with an f16 cache; rounding is 2^-11, about 2e-4 relative RMS [M] |
| q latent into q_b ‖ iq_b | q8_1 (engine convention, dp4a) | the 12.4 MB matvec must stream; gives ~0.5 % on q, iq and q_abs [M] |
| q_nope → q_abs (k_b), latent → v_b | f32 activations, weights dequantized exactly (exact float codes, no I2F) | free: these are compute-bound, not byte-bound |
| attention Q, indexer iq | f16 (scale folded in before rounding) | mma operands |
| scores, softmax, accumulators | f32 (P rounded to f16 for the PV mma; l sums the rounded P) | design §2.4 |
| rope cos/sin | see "RoPE convention" | |

### RoPE convention: one switch, `mla::mla_rope_mode()`

- **0 = hf32, the default: the publisher's code.**
  - Frequencies are f32. Angle = `float32(float32(p) · f32)`. cos/sin are f32, then rounded to BF16.
  - The publisher's f32 frequencies are *not* the f32 rounding of the FP64 ones. They come from f32
    arithmetic on the config constants, and 13 of 32 differ from f32(FP64) by 1–2 ulp [M]. So they cannot
    be derived from `MlaW::rope_freq` (FP64).
  - They are therefore the fixed table `HF32_FREQ` in mla.cuh. It holds the bit patterns of
    `gigachat4_ref.INV_FREQ32`: the reference's float32 emulation of transformers' `_compute_yarn_parameters`
    with θ 1e5, factor 32, original 32,768, β 32/1, ramp 14..24. It is exact if numpy's float32 `**` equals
    torch's; that is not verified against torch itself.
- **1 = f64.**
  - Uses `MlaW::rope_freq` (FP64) with an FP64 angle, reduced mod 2π in FP64 (error ~1e-11 rad at 1M
    positions). Then f32 `sincosf` of the reduced angle.
  - This matches the FP64 reference's default to f32 rounding. FP64 `sincos` was ~20 µs per call on this
    GPU, hence the reduction.
- **2 = ggml32** (llama.cpp CUDA).
  - `extrap = f32(p)·powf(powf(1e5, −2/64), i)`; YaRN blend on the f32 angles; `cosf`/`sinf` × mscale.
  - Not bit-exact to ggml's recurrence: CUDA `powf` is used in place of ggml's host `powf`. Not tested
    against llama.cpp.
- The table is computed once per call (32 entries) in `k_mla_glue1` and shared by the k_rope, q_rope and iq
  rotations.

## Correctness

### Unit sequences: every MLA layer, every token, decode steps (R = 1), each stage against the FP64 reference [M]

The sequences:

- `unit/s1`: 24 tokens, the reference's published unit dumps.
- `s1`: 140 tokens, an earlier full-model reference run.

Inputs: the block input proj is the reference's `attn_norm` times the dequantized first-projection weights
(FP64, rounded to f32).

The table gives relative RMS error over all tokens (max abs error / max |ref| is in the logs). Values are
ranges over the 8 layers. Rope mode is f64 here, to match the dumps.

| Stage | unit/s1 (24 tok) | s1 (140 tok) | Bar | Basis of the bar |
|---|---|---|---|---|
| cache c (f16) | 2.03–2.11e-4 | 2.04–2.08e-4 | 1e-3 | f16 rounding (2^-11 relative, ≈2e-4 RMS) |
| cache k_rope | 1.94–2.29e-4 | 2.03–2.09e-4 | 1e-3 | same |
| cache ik | 2.04–2.15e-4 | 2.03–2.11e-4 | 1e-3 | same |
| iw | 3.8–4.1e-8 | 3.9–4.0e-8 | 1e-5 | f32 |
| q_nope | 2.3e-3–7.7e-3 | 9.8e-4–5.8e-3 | 1.5e-2 | q8_1 of the q latent (~0.5 %) |
| q_abs (f16, /scale) | 7.6e-4–7.9e-3 | 4.0e-4–6.0e-3 | 1.5e-2 | same, plus f16 |
| q_rope | 2.4e-3–3.3e-3 | 9.3e-4–3.5e-3 | 1.5e-2 | same |
| iq (f16) | 3.3e-3–4.2e-3 | 3.0e-3–5.5e-3 | 1.5e-2 | same |
| indexer scores | 0.94e-3–2.4e-3 | 1.4e-3–3.2e-3 | 2e-2 | iq error, averaged over 64 heads |
| output f32 (o·σ(gate)) | 0.9e-3–3.2e-3 | 1.3e-3–2.8e-3 | 2e-2 | |
| output q8_1 | 4.9e-3–8.8e-3 | 5.1e-3–9.6e-3 | 2.5e-2 | plus the output's own q8_1 |
| selection | identical (all) | identical (all) | exact | n ≤ 2048 |

- With the default hf32 rope against the f64 dumps, k_rope moves to 2.7–6.6e-4 and ik to 2.3–6.2e-4. The rest is
  unchanged. This is the BF16 rounding of cos/sin (`unit_u1_hf32.log`) [M].
- The q-side error (0.5 %) is the q8_1 activation of the q latent. llama.cpp quantizes the same activation,
  and the reference's mixer agrees with llama.cpp to 0.8–2 % [reference STATUS].

### Selection on deep synthetic caches [M]

Cases:

- Five cases from `g4_mla_ref.py deep` (cache rows from the layer's real weights; iid = GatedNorm of Gaussian
  rows, real = rows of the reference's attn_norm + 25 % noise; 8 query rows each):
  - L3 at 4,096 and 16,384, iid.
  - L19 at 16,384, real.
  - L3 at 65,536, iid.
  - L31 at 65,536, real.
- The reference's own `unit/sparse-L3`: 3,000 positions, 2 rows.

Rope mode f64, to match the cases.

For each of the 42 rows:

1. **Kernel exactness.** The kernel's own f16 iq, f32 iw and f16 keys were rescored on the CPU in FP64. The
   GPU scores agree to ≤ 5.5e-7 of max|s|. The CPU-FP64 selection from the same inputs equals the GPU
   selection in **42/42 rows**: f32 accumulation flipped nothing. The GPU top-k equals the spec rule applied
   to its own scores in **42/42**.
2. **Against the FP64 reference** (FP64 cache and query, no f16 or q8_1):
   - 0–11 of 2,048 positions differ per row (≤ 0.54 %): median 3, total 172 of 86,016 (0.2 %).
   - Every differing position has a reference score within 0.06 %–2.4 % of the threshold |thr| (per-row
     maximum). That is the band of the score error itself: the 99.9th percentile of |s_gpu − s_ref|/|thr|
     is 0.24 %–5.5 % in the same rows, and each row's largest gap is at most 1.05× that percentile.
   - So all disagreements are near-ties at the precision chosen (the q8_1 q latent dominates).
3. **How much the output moves.** Rerunning the block with the reference's selection forced:
   - The output changes by 0–4.3e-3 relative RMS on the synthetic caches.
   - It changes by 2.0e-2 and 2.9e-2 on `sparse-L3`, whose standard-normal queries spread attention unusually
     flat.
   - Against the reference, the forced-selection outputs are at 0.5e-3–3.5e-3 (3.2e-3 and 2.3e-3 on
     sparse-L3).

Logs: `/data/orinfer-g4c-out/deep_*.out`.

### Deterministic top-k [M] (`g4_mla_test topk`)

- Sizes: n ∈ {1, 100, 2047, 2048, 2049, 3000, 4096, 10000, 65536, 65537, 131072, 262144}.
- Five score distributions:
  - Gaussian.
  - Quarter-step ties (massive ties at the threshold).
  - All ±0.
  - Few negative levels.
  - Values 1 ulp apart.
- In every case, the output equals the spec rule (stable order by score, lower position first on ties,
  −0 = +0; ascending, −1 padded) exactly.
- 20 runs give memcmp-identical lists.
- The same kernels serve every size; there is no separate path above 64k.
- Integer histogram atomics are order-independent. Every float reduction in the block has a fixed order.

## Tile independence of `mma.sync` (`g4_mla_test tile`) [M]

What was tested:

- `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` and the `.bf16.bf16` variant: f32 accumulate, C
  supplied. These are the shapes and types this block uses: f16 everywhere, bf16 for completeness.
- 4.19M random tiles per value distribution, on this GPU (Orin, sm_87, L4T R39.2.1 driver, CUDA 13.2).
- Distributions:
  - Normal values.
  - Wide exponents 2^-24..2^15, including subnormals.
  - The same with C = 0.
  - Adversarial: the replaced rows/columns hold ±65504, subnormals, zeros, ±inf or NaN.
- For each tile:
  - All other rows of A and C replaced: D row i must be unchanged.
  - All other columns of B and C replaced: D column j must be unchanged.
  - Rows permuted and columns permuted: D must come out permuted.

Result: **0 mismatches** in 33.5M row, 67M column and 537M permuted-element comparisons per case. An output
element depends only on its own A row, B column and C element, and not on its position in the tile.

What it does **not** establish:

- It is an empirical result on this GPU and driver, not a guarantee from the PTX ISA.
- Other shapes (m16n8k8, int8 m16n8k32, which is exact integer arithmetic anyway), other accumulate types
  (f16 accumulate) and `wgmma` were not tested.
- **K order matters.** Permuting the 16 k positions inside one mma changes 23–39 % of the outputs (the
  summation inside the instruction is fixed but not associative). Bit-identity therefore needs the same K
  order and the same k-tile boundaries in every path. This block keeps them fixed:
  - the scan uses absolute 64-key tiles and dims 0..127 in fixed k-steps;
  - QK uses 36 k-steps in 4 accumulators summed in fixed order;
  - PV uses keys in selection order.

What this block relies on:

- The scan tile beyond a row's own position holds other rows' keys (verify) or zero-filled rows (decode).
  Their columns must not affect the row's valid columns, which is the column result.
- Rows never share an m-tile (64 indexer heads = 4 tiles, 32 attention heads = 2 tiles), so the row result is
  not needed by this block.

## Verify rows [M]

`mla_enqueue_rows` with R rows: each row's

- out_q8, out_f32,
- selection list,
- scores (when n > 2048),
- and the cache rows it writes

are **memcmp-identical** to the R one-row calls at the same positions. Each row r sees the cache rows written
by rows < r in the same call. This was tested for:

- R = 2..8 on random caches at depths 40, 1,300, 2,044 (rows cross the 2,048 selection boundary inside the
  call), 3,000 and 65,536. Before each R-row call the rows it must write are overwritten with garbage.
- R = 2, 4, 8 on all six deep cases.

How the identity holds:

- glue1, glue2, attention and out run per row.
- The q_b matvec loads each weight tile once and runs the same `tile_dot` for every row.
- The scan shares each key tile in shared memory. Every row's warp runs the same instruction sequence on the
  same fragments; only the A fragments differ, and they are loaded per tile instead of once.
- Cost: compute for the extra rows, not extra key bytes (see the R = 8 timings).

## Speed [M]

8 layers per token (real weights of layers 3, 7, …, 31, 15.15 MB read per layer), synthetic random caches
(positions uniform over the cache; real selections cluster, which is kinder to the gather), R = 1, one CUDA
graph of 8 calls, median of 50 (20 at 128k).

Whole block, graph of 8 calls (`bench3.log`), and kernel durations from nsys (`--cuda-graph-trace=node`, median,
µs per layer, `kern.log`):

| depth | ms / token (8 layers) | Δ vs depth 0 | qb | glue1 + glue2 + out | scan | top-k a+b+c | attn | kernel sum / layer |
|---|---|---|---|---|---|---|---|---|
| 0 | **1.111** | — | 71.5 | 11.9 + 11.7 + 17.2 | 1.3 (exits) | 3.8 (exit) | 8.7 | 126 µs |
| 2,048 | **1.459** | +0.35 | 71.5 | 12.2 + 11.7 + 18.3 | 9.3 | 16.2 | 28.2 | 168 µs |
| 8,192 | **1.578** | +0.47 | | | | | | |
| 32,768 | **1.945** | +0.83 | 72.4 | 12.5 + 12.4 + 18.4 | 61.5 | 21.9 | 36.3 | 235 µs |
| 131,072 | **3.438** | +2.33 | 72.8 | 12.6 + 12.3 + 18.5 | 212.7 | 34.7 | 58.4 | 422 µs |

Bytes and bandwidth per layer:

- qb: 12.39 MB in 71.5 µs = 173 GB/s.
- scan: n × 256 B of keys. 8.39 MB in 61.5 µs = 136 GB/s at 32k; 33.55 MB in 212.7 µs = 158 GB/s at 128k.
- top-k: 3 reads of n × 4 B, mostly from L2.
- attention: 2,048 × 1,152 B = 2.36 MB. That is 84 GB/s at 2k (contiguous rows) and 40 GB/s at 128k
  (random rows).
- k_b + v_b: 2.62 MB.

The gap between the graph time and 8 × the kernel sum is ~13 µs per layer of launch gaps.

Against the design's §3 estimates (scan + scores + top-k, on top of the ≤ 2,048-row attention):

- 32k: scan 0.49 + top-k 0.18 = **0.67 ms** measured, vs 0.6–0.8 estimated.
- 128k: scan 1.70 + top-k 0.28 = **1.98 ms** measured, vs ≈ 3.3 (the "+3 ms"). Add +0.24 ms for the slower
  random gather in attention.

Verify rows, R = 8 in one call (`bench3_r8.log`, graph of 8 calls, ms per call for all 8 rows):

| depth | 0 | 2,048 | 32,768 | 131,072 |
|---|---|---|---|---|
| ms | 3.33 | 5.68 | 9.32 | 20.43 |
| vs 8 × one row | 0.37 | 0.49 | 0.60 | 0.74 |

The rows share weight and key loads but not compute:

- qb (dp4a per row): 223 µs.
- the scan's mma + A-fragment reloads per row: 1.75 ms at 128k, ≈ 10 TFLOP/s, the same tensor throughput as
  R = 1, where it hides behind the key stream.
- the attention gathers per row: 181–219 µs.

Making verify cheap is separate work. Two ways in:

- Share each ldmatrix'd key fragment across 2–4 rows per warp in the scan.
- int8 mma for q_b ‖ iq_b, which is exact integer arithmetic and so bit-identical by construction.

Bit-identity holds as measured above.

How to read it:

- Weight floor: 8 × 15.15 MB = 121 MB = 0.68 ms at 177 GB/s. qb streams at 157–160 GB/s.
- At shallow depth the 8 calls take **1.11 ms**, not "well under 1 ms".
  - ~0.62 ms of that is the q_b ‖ iq_b matvec (12.4 MB per layer, at bandwidth).
  - ~0.09 ms is k_b + v_b.
  - The rest is glue, launches and gaps.
  - The context-independent part cannot go below ~0.7 ms without fewer weight bytes.
- **Depth terms** (ms per token over depth 0):
  - +0.35 ms at 2k, +0.47 at 8k, +0.83 at 32k, +2.33 at 128k.
  - Design estimate: +0.6–0.8 at 32k, +3 at 128k. So 32k is at the top of the estimate and 128k is 22 %
    below it.
  - The scan streams keys at 123 GB/s at 32k and 153 GB/s at 128k. The tensor-core work is hidden behind
    the key stream: 16 kFLOP per key, ≈ 10 TFLOP/s at 128k.
  - Top-k is 38–47 µs per layer at 128k (event-timed, including launch). Attention gather of 2,048 random
    rows out of 151 MB costs 64 µs per layer at 128k vs 32 µs at 2k: the rows are scattered (TLB/DRAM
    pages), not more bytes.
- **1M positions [I]** (extrapolated, not run):
  - Scan: 268 MB per layer → ≈ 1.75 ms per layer at 153 GB/s → 14 ms per token.
  - Top-k: 4 MB of scores per layer, no longer L2-resident → ≈ 0.1 ms per layer → 0.8 ms.
  - Attention gather: ~0.6 ms.
  - Fixed part: 1.1 ms.
  - **≈ 16–17 ms per token for the 8 layers**, vs the design's +25 ms. The scan is pure key bandwidth;
    halving it needs 8-bit indexer keys (q8_0: 136 B per position) with int8 mma, which moves selections
    against the f16 reference.

### Memory per context position [M: sizes from the layout]

| | per position | 32k | 128k | 1M (1,048,576) |
|---|---|---|---|---|
| 8 layers: kv 1,152 B + ik 256 B | 11,264 B | 0.37 GB | 1.48 GB | **11.81 GB** (11.0 GiB) |
| + the MTP layer's own caches (1,408 B) | 12,672 B | 0.42 GB | 1.66 GB | **13.29 GB** (12.4 GiB) |
| + block scratch (scores, R_max = 8) | 32 B, shared by all layers | 1 MB | 4.2 MB | 33.5 MB |

At 1M: 13.3 GB of caches + 23.3 GB of weights ≈ 37 GB. That is possible on this box only with nothing else
loaded.

## Not checked

- Comparison with llama.cpp. There are no dumps beyond 2,048 positions yet, and the ggml32 rope mode is not
  tested against llama.cpp.
- The hf32 table against torch's own float32 `pow`: it matches the reference's numpy emulation only.
- Real long sequences: the deep cases are synthetic, and their query rows are real tokens over synthetic
  caches.
- The MTP layer: same block, not run.
- Forced selection with −1 entries in the middle of the list: implemented (masked keys, empty splits are
  skipped), but only exercised with ascending, −1-padded lists.
- More than 262,144 positions (top-k tested to 262,144, the bench to 131,072).
- Performance with the rest of the token around it: L2 state and launch gaps inside the full graph.
- The design's alternative of putting the GatedNorm partials into the projection epilogue. Here glue1
  computes both GatedNorms itself from the raw proj (9 µs per layer).
