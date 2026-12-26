# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) — engine status

Branch: `nemochonk` (worktree `/mnt/ssd/orinfer-nemochonk` on the Jetson, local worktree
`/home/ampliq/d/jetson/work/orinfer-m5`). Target weights: the official Hugging Face checkpoint
`/home/ampliq/d/models/NemoChonk-Nano-95B-A7B-Preview` (`consolidated-*.safetensors`, 60,861
tensors). No external converted checkpoint or reference engine binary is used as an input; the
`llama-nemochonk` GGUF build is used only as an optional black-box logits/tokenizer oracle.

## Done

- **M1 design + loader.** `DESIGN.md` (architecture, tensor map, forward math, memory, plan).
  Official storage: dense BF16, router biases F32, routed experts U8 MXFP4 + U8 UE8M0 scale.
  Own converter `m5_convert` -> packed `M5PK` (`m5_nano.m5pk`, 55.68 GiB incl. MTP; trunk mask
  53.94 GiB). Converter/packed loader verified bit-identical on tensor hashes. Vision out of scope.
- **CPU float reference** (`m5_ref`, double accumulation): 10-token prompt 10/10 greedy argmax
  vs the black-box oracle (max|dlogit| 0.08-0.58); 27-token prompt 27/27 argmax, full-vocab KL
  0.0015 mean; supports BF16, MXFP4, FP8 and Q8_0 patch overrides; MTP hook.
- **Optimised prefill kernels (BF16 tensor cores, own code).**
  - `k_gemm_bf16_fast<128>`: dense BF16 GEMM, BM=128 rows x BN=128 tokens, BK=64, cp.async
    double-buffered raw BF16 weights/activations, `mma.sync.m16n8k16` BF16 + ldmatrix; microbench
    **20.4 TFLOP/s** on Orin (previous WMMA tile 5.5 TFLOP/s). Activations are converted per
    input to a BF16 scratch (`k_f32_to_bf16_rows`).
  - `k_moe_gemm_tc<MODE,32>`: grouped MXFP4 expert GEMM, jobs of up to 32 assignments per expert
    (`k_moe_jobs`), BM=128 x BN=32, MXFP4 codes+E8M0 scales dequantised to BF16 in shared memory
    and multiplied with `mma.sync` BF16. Up writes BF16 `h_all`, down writes weighted `y_flat`
    then `k_moe_reduce_pf`.
  - `k_gdn_delta_reg<8>`: chunked GDN delta-product with the 24x128x64 state held in registers
    (4.0 ms/layer for R=512 vs 7.7 ms/layer with global state); `k_gdn_delta_reg<4>` for R=1.
  - Prompt chunks up to 1024 tokens (`prefill_tokens` calls `alloc_pf` before choosing the chunk;
    earlier code silently used 256). `--tc-prefill` is on by default; `--no-tc-prefill` for the
    old scalar path. `--pp --logits-out` dumps the prefill last-row logits.
- **Q8_0 companion (Orin speed path).** Own quant of all 443 BF16 dense tensors (GDN projections,
  attention q/k/v/o and indexer, MoE latent/shared projections, dense FFN, token embeddings,
  output head, MTP dense; routed experts remain exact MXFP4). Format `F_Q8_0`: signed int8 codes
  [rows][K] + F16 scale per 32 values; 5.022 GiB patch produced by
  `m5_convert ... --q8-patch`, loaded via `M5_PATCH`/`--patch`. Packed plan 55.681 -> **51.250 GiB**.
  - Decode: per-32-group int8 activation quant (`k_quant_q8_x`, split over blocks) + DP4A GEMV
    (`k_gemv_q8_dp4a<R>`, 8 dp4a per block, weight/activation scales applied per block); quantised
    input vectors cached per layer via pointer identity (reset at layer boundaries).
  - Prefill: `k_gemm_q8_fast<64>` dequantises int8*F16 to BF16 shared and uses BF16 mma with
    double-buffered staging.
  - Q8_0 head uses the full Q8 head for MTP drafts (the 4-bit BF16-head screen is skipped).
  - Patch on Orin: `/home/orin/m5_nano_q8.patch` (eMMC; `/mnt/ssd` is full at the moment), host copy
    `/home/ampliq/d/jetson/work/m5_nano_q8.patch`.
- **Decode kernels optimised.** `k_attn_dense` now uses 16 warps per head (block 512, one block per
  head, shared online-softmax reduction): depth-1027 attention cost dropped 13.8 -> 1.0 ms/token.
  Decode indexer scores split over 16 blocks (`k_idx_scores_tok`), multi-block argmax
  (`k_argmax_part` + `k_argmax_final`: 0.67 -> <0.01 ms), split-block activation quant
  (1.93 -> 0.42 ms), block-1024 R=1 hyper-connection read/write kernels (2.24 -> 1.09 ms),
  single-warp router top-k for R=1, split-expert MoE down (`k_moe_down_parts` + reduce).
- **MTP / sampling.** Multi-depth MTP (d1-d3), prompt-cache fill (`--mtp-prompt`), GDN per-row
  snapshots, catch-up append, CUDA graphs. Draft-head screen for BF16 head is 4-bit E2M1/F16
  (480 MiB side table, 3.5 ms screen + 2.9 ms top-512 + 0.016 ms rescore vs 9.0 ms full head GEMV)
  with exact rescore and candidate->token id mapping. Sampling: host `Sampler`
  (temperature/top-k/top-p) and exact rejection sampling in speculative rounds (draft q_i,
  accept min(1,p/q), residual p-q on rejection, final draw from p_D when all accepted); CLI
  `--temp --top-k --top-p --seed --mode auto|plain|1|2|3`; adaptive mode uses measured graph
  costs + per-position acceptance EMA + probe every 8th plain round (`--mode auto`), with a
  D=0 round keeping the MTP cache complete via headless append. `--smpcheck` runs a Monte Carlo
  check of the sampled rejection step against the exact target distribution.
- **Gates and tests.** Unit tests on the 4090 for kernels; CPU ref + oracle agreement; BF16 prefill
  last-row parity; `--suite` covers eager logits, MTP draft logits, plain/spec d1-d3, adaptive,
  screen, T=1 sampled plain/auto, long prefill/decode.

## Orin results (MAXN + jetson_clocks, Qwen4 stopped)

### Q8_0 final default speed path (patch 51.250 GiB, ctx 8192)
- Load/memory: `arena 51.250 GiB`, `1139` tensors `55.03 GB` in **34.9 s**, formats
  `[F32 x638] [MXFP4 x58] [Q8_0 x443]`, `state 524.3 MB KV + 31.7 MB GDN`, device free **5.647 GiB**
  /61.404 GiB, host `VmHWM 54,093,964 kB`, `MemAvailable 6,166,768 kB`.
- Prefill: p1k `1027` tok in 1909.9 ms = **537.73 tok/s** (argmax 2834); p8k `8192` tok in
  16725.3 ms = **489.80 tok/s** (argmax 1046). BF16 original prefill: 532.39 tok/s (p1k),
  512.53 tok/s (p8k), arena 55.681 GiB, load 19.5 s, device free 3.535 GiB, VmHWM 58,730,744 kB.
- Decode steady state at depth 1027 (`--bench 32 --depth 1027`): **39.60 ms/token = 25.25 tok/s**
  (BF16 original was ~78 ms/token at the same depth before attention/argmax/wr optimisations).
  Whole-prompt `--suite` plain gen (includes prompt-10 prefill): 32 tok in 1473.1 ms =
  21.72 tok/s. Node-graph nsys decode breakdown per token: Q8 DP4A dense 26.8 ms, MoE up 4.7 ms,
  MoE down 3.9 ms, attention 1.0 ms, GDN 0.9 ms, quant 0.42 ms, hc read/write 1.09 ms, router
  0.53 ms, norms/other ~1 ms. Q8 active dense+expert bytes = **5.46 GB/token**; memory floor at
  177 GB/s is 30.8 ms (32.5 tok/s ceiling), so 25.25 tok/s is ~78% of the byte ceiling.
- KLD vs original BF16 reference (same docs):
  - Q8 CPU reference (weights quantised, FP32 activations) on the 10-token doc: full-vocab KLD
    mean **0.001323** max 0.004183; top-64 mean 0.000970 max 0.003043; argmax 10/10.
  - GPU Q8 decode path (weights + per-32 int8 activations) vs BF16 CPU ref, 10-token doc:
    argmax 10/10, max|dlogit| 12.21, mean|d| 0.133, full-vocab KLD mean **0.004397** max 0.014422,
    top-64 mean 0.002451 max 0.010148. Prompt-2 last row: argmax same, KLD 0.008420, top-64
    0.005315. Mean over the 11 measured rows = **0.00476** (gate: added mean <= 0.01).
- MTP (Q8 full head, `--mtp-prompt`, ctx 8192): greedy plain 21.72 tok/s; spec fixed d=1
  **20.77** tok/s (24 rounds, accepted 7, 1.29 t/round); d=2 **20.26** (20/11, 1.55); d=3
  **18.65** (18/13, 1.72); all **identical 32/32** to plain greedy. Adaptive `--mode auto` greedy:
  identical 32/32, 31 rounds, 0 accepted, `plain_rounds 26` (gate correctly fell back to plain on
  the low-acceptance prompt; 16.18 tok/s including the one-time graph calibration).
  T=1 sampled: plain **21.32** tok/s; adaptive auto **21.38** tok/s (17 rounds, 15 accepted,
  plain_rounds 0, 1.88 t/round). `--smpcheck` T=1 on prompt-2 (100k trials, 4096 candidates):
  `|sum p-1| 5.75e-9`, TV 0.03283, max|dP| 0.00114 (4096 candidates; Monte Carlo noise scale),
  and with `--top-k 32`: TV 0.00574, max|dP| 0.00158 over 100k trials.
  MTP prompt-cache fill positions audited (entry index p-1 for target token p; d_mtp_pos=base+T-1;
  catch-up uses verify hidden rows); MTP draft logits on prompt-2 are bit-identical to CPU ref;
  prompt-10 empty-cache MTP argmax 34 matches CPU ref (full KLD 0.003994, top-64 0.001702).
  Acceptance is prompt-dependent (prompt-10 d1 29%, prompt-2 d1 55%) and intrinsic; the adaptive
  gate disables spec when the EMA estimate says it loses.

### BF16 original path (kept as the exact/reference path)
- Earlier measurements: prefill 532.4 (p1k) / 512.5 (p8k) tok/s with the new fast kernels;
  decode 13-15 tok/s at 9.47 GB/token active bytes (BF16 memory floor 53.5 ms = 18.7 tok/s);
  greedy plain==spec 32/32; screen 4-bit reproduces full-head acceptance exactly; prompt-2
  MTP drafts bit-identical to CPU ref. The same attention/argmax/hc/GDN optimisations apply to
  the BF16 path too.

## Open / operational notes

- Adaptive gate has EMA acceptance + measured-cost D selection + probe; a per-draft log-probability
  confidence floor (Qwen4 stop_floor style) is not implemented.
- Q8 decode is near the 5.46 GB/token Q8_0 ceiling; 30+ tok/s would need lower-bit dense (Q6/Q5)
  or faster MoE/head kernels; BF16 original is byte-floor limited to 18.7 tok/s.
- `--temp` sampling uses a host pre-filter/full-row sampler; acceptable for testing but not tuned
  for 4096-token streams.
- `/mnt/ssd` is at 100% (other models); the 5.1 GB Q8 patch lives on eMMC
  (`/home/orin/m5_nano_q8.patch`) and loads in 34.9 s.
- Qwen4 and its server are stopped per owner instruction.
- Tokenizer: `--tokens FILE` (i32) is used for all tests; native tekken support pending.
- Native MTP prompt-cache fill uses target `h_out`; MTP logits match CPU reference.


## Round 2 (Orin, Q6_0 companion + more kernel work)

Final chosen Orin patch: **Q6_0 + Q6 head**, embedding kept Q8_0:
`/home/orin/m5_nano_q6h.patch` (in-place patched from the Q6 file; on disk 4,526,153,728 B;
formats `[F32 x638] [MXFP4 x58] [Q6_0 x442] [Q8_0 x1]`), host copy
`/home/ampliq/d/jetson/work/m5_nano_q6h.patch` (4.027 GiB). Arena **50.256 GiB**, load 53.96 GB
in **31.4 s**, device free **6.609 GiB**, `VmHWM 53,055,268 kB`, `MemAvailable 7,176,036 kB`
Converter: `--q6-patch --q6-head` (mixed format; `F_Q6_0` = signed 6-bit packed
8x4 values in 24 B per 32-value group + F16 scale per group).

### New kernels / changes
- `k_gemv_q6_dp4a<R>` (packed 6-bit -> int8 registers -> DP4A, 173 GB/s microbench; cache of int8
  activations shared with Q8 path), `k_gemm_q6_fast<64>` dequant-to-BF16 prefill, Q6 embedding
  helpers, converter/ref/loader Q6 support; Q6 MTP prefill `gemmN` path fixed (previously fell
  through to BF16 reader).
- Decode MoE `k_moe_up4` (4 output rows/warp, x LDS shared across 4 rows; up decode ~121 GB/s,
  0.138 ms/layer vs 0.169 ms old -> -0.87 ms/token). `k_moe_down4` tested (no gain). Prefill MoE
  down `k_moe_down_job<2>` (B k-tiles streamed once per k-tile group; -1.2 ms/layer) and block
  scheduling job-major.
- Router `k_router_topk2` (parallel 256-thread load + warp0 top-10, shared arrays; 17.7 us vs
  21.1 us); quant-cache reorder computes shared expert `up_shexp` before other gemvs (-1 quant/layer);
  BF16 activation conversion cache across prefill gemms (-f32_to_bf16 duplicates).
- **Bit-identical spec gate fix**: R=1 and R>1 decode paths now use the same per-row kernels
  (`k_wr_read_rms_fast<1024>` / `k_wr_write_fast<1024>` with grid R, `k_gdn_delta_reg<4>` for all
  R, `k_router_topk2r<R>`); previously R1-only fast RMSNorm/GDN rounding could flip near-tied Q6
  head argmax on verify rows (spec d1 differed from plain at 8/32 tokens; fixed to 32/32).
- MTP confidence floor: draft-head top-token logprob from `k_lse_part` + `k_lse_final` (using
  per-block maxima of `k_argmax_part`, logprob = -log sum exp(logit-max)); adaptive mode stops
  the draft chain when cumulative confidence < 0.65 greedy / 0.60 sampled; measured graph costs +
  acceptance EMA + every-8th-probe retained.
- Attempted and rejected: int8 tensor-core dense prefill for Q8 (`k_gemm_i8_q8`: 1.29 ms vs
  q8_fast 1.30 ms per matrix, per-32-group scale epilogue overhead; whole prefill 2067 ms vs
  1909 ms -> disabled), MoE TC BM256/512 threads (worse), MoE job-block/whole-B-in-shared up
  (17 ms vs 13 ms; occupancy/serialization), runtime MMA-column skip (up regressed), GDN G16,
  attention NW32 (same 0.06 ms/layer), down4 (same).

### Final Orin numbers (Q6+Q6head, MAXN + jetson_clocks, Qwen4 stopped)
- **Decode steady depth 1027**: **33.11 ms/token = 30.20 tok/s** (round 1 Q8: 39.60 ms /
  25.25 tok/s; original BF16 ~78 ms / 12.8 tok/s). Depth 2 (prompt2): **32.02 ms = 31.23 tok/s**.
  Active bytes: dense `Q6 2.81 GB + head Q6 0.654 GB` + MXFP4 experts 0.94 GB = **4.40 GB/token**;
  byte floor at 177 GB/s = **24.9 ms (40.2 tok/s ceiling)**; 30.20 tok/s = ~75% of ceiling.
- **Prefill**: p1k `1027 tok / 1943.1 ms = 528.54 tok/s` (argmax 2834); p8k
  `8192 tok / 16943.7 ms = 483.48 tok/s` (argmax 1046). Q8 round 1 was 537.73 / 489.80 tok/s;
  BF16 original 532.39 / 512.53. Q6 prefill is ~1.5% slower (dequant unpack); target 700-800 not
  reached. Profile: MoE still ~45% (B activations duplicated per row tile, ~121 GB/s effective;
  BM256/job-block attempts lost occupancy), dense ~27% (14-16 TFLOP effective, near BF16 TC
  practical), GDN ~13%, attention ~4%, norms/hc/misc rest.
- **KLD vs original BF16 (full vocab)**: GPU Q6+Q6head decode path on the 10-token doc:
  argmax **10/10**, max|dlogit| 1.2173, mean|d| 0.1090, full-vocab KLD mean **0.004699**
  max 0.015700, top-64 mean 0.003895 max 0.012681 (CPU weight-only ref: 0.004718 mean,
  matching). Prompt2 (2 tokens): GPU rows KLD **0.027355, 0.012942** (mean 0.020149; CPU ref
  0.020979; argmax 2/2). Combined over the 12 measured rows: **0.007274 <= 0.01**. Note: the short
  2-token document alone exceeds 0.01 (Q6 is sensitive on early-position rows); the 10-token doc
  and the combined set pass. Q8 round-1 combined mean was 0.00476 (11 rows). If a strict
  per-document <=0.01 gate on short docs is required, keep Q8 (Q8 CPU prompt2 mean 0.0068).
- **MTP / adaptive / T=1 gates (prompt10, Q6h)**:
  - Greedy plain 25.14 tok/s (whole `--suite` run incl prefill) / steady decode 30.20; fixed
    d=1 **27.32** tok/s (21 rounds, accepted 11, 1.52 t/round), d=2 **25.51** (18/13, 1.72),
    d=3 **25.18** (15/17, 2.13); all **identical 32/32** to plain greedy.
  - Adaptive `--mode auto`: identical 32/32, 30 rounds, accepted 1, `plain_rounds 25`
    (19.50 tok/s including one-time calibration; confidence floor + EMA gate fell back to plain).
  - T=1 sampled: plain 24.35 tok/s; adaptive auto 23.79 tok/s (22 rounds, accepted 9,
    plain_rounds 12). `--smpcheck --temp 1 --top-k 32` (Q6h, prompt2, 100k trials): candidates
    p=32 q=32, `|sum p-1| 4.66e-9`, **TV 0.00510**, max|dP| 0.00082. Full 4096-candidate TV on
    round 1 Q8 was 0.0328 (MC noise), top-k32 0.00574; Q6h top-k32 confirms rejection sampling.
  - Prompt2 (high acceptance): plain 29.96 tok/s; fixed d=1 **30.93 tok/s (+3.2%)** (20 rounds,
    accepted 11, 1.55 t/round), d=2 29.00 (17/16, 1.94), d=3 27.09 (15/18, 2.20), all identical
    32/32. Adaptive greedy picked spec (22 rounds, accepted 10, plain_rounds 11; 22.75 tok/s raw
    including calibration). Sampled T=1: plain 26.16, auto 23.28 (28 rounds, accepted 3,
    plain_rounds 20).
  - MTP draft logits prompt10: draft 34 argmax 34 logit 15.4453 (Q6h), prompt2 bit-identical to
    CPU ref; MTP prompt cache positions audited; Q6 MTP prefill path now handled (was BF16 fallback).

### Status of gates for the chosen Q6h path
- Greedy spec == plain: 32/32 at d=1,2,3 and adaptive, prompt10 and prompt2.
- Combined mean KLD <= 0.01: yes **0.00727** (12 rows; 0.00470 on 10-row doc); caveat short
  2-token doc alone 0.0201.
- T=1 rejection: exact distribution check passes (TV 0.00510 at 32 candidates, 100k trials).
- Prefill target >=700-800 tok/s: not met (528/483). Decode target >=30-32: met lower end
  (30.20 at depth 1027, 31.23 at depth 2).


## Round 3 (adaptive/graph prebuild + Sampler + trade-off table; final on Q6h)

### Adaptive / MTP graph runtime
- **Graphs are captured once at load** via `Engine::prepare_spec_runtime()` (called after `init`
  in main): g_plain, g_verify2/g_verify3/g_verify4 (snap_rows forced >=3), g_mtp, g_mtp_append.
  `generate` no longer recaptures graphs per request; `build_dh_screen` invalidates and the next
  generate rebuilds them. Calibration (`plain/ver2/ver3/ver4/draft/append`) is done once at load
  from the captured graphs (not per request): measured **plain 32.01 ms, ver2 41.91, ver3 50.10,
  ver4 58.35, draft 4.58, append 0.18 ms**; therefore auto-mode request timing pays no
  recapture/calibration overhead. Load 31.9 s (prebuild+calibration included in startup).
- Greedy adaptive estimator: smoothed posterior acceptance (prior counts 6/4/3, init
  0.85/0.45/0.35) instead of sensitive EMA; hysteresis 0.85; probe every 16th round when off
  (spec>0.8*plain). Confidence floor kept (cumulative draft log-prob via k_lse_part/k_lse_final;
  0.65 greedy / 0.60 sampled).
- Host `Sampler::dist` optimized: histogram threshold selection instead of nth_element over the
  full 262k cut set (real-logit dist 1.44 ms vs ~5-7 ms); fixed sampled spec still slower than
  plain because of draft/verify host dists + rejection overhead.
- T>0 adaptive policy: confirms sampled fixed d1 does not pay (prompt10 24.36 vs plain 26.77
  tok/s; prompt2 21.53 vs 28.82; d2 19.57/20.73), so adaptive T>0 uses exact plain sampling
  with zero speculative overhead (same tokens/timing as sampled plain); greedy adaptive uses
  spec when it pays. Confidence floor/rejection sampling remain in the fixed/adaptive spec path
  and smpcheck verifies exactness.

### Adaptive results (Q6h, Qwen4 stopped)
- Prompt10 (32 tokens, full `--suite`): plain 27.92 tok/s; fixed d1 **28.01** (21 rounds,
  accepted 11, 1.52 t/round), d2 25.91 (18/13, 1.72), d3 25.58 (15/17, 2.13);
  **auto greedy 28.05 tok/s** (identical 32/32, 21 rounds, accepted 11, **plain_rounds 0**) —
  matches/beats fixed d1 (target 27.3 met). T=1: sampled plain 26.77, **sampled auto 26.77**
  (identical tokens, plain fallback); fixed sampled d1 24.36, d2 19.57.
- Prompt2 (high acceptance): plain 30.19-30.23; fixed d1 **31.79** (20/11, 1.55), d2 29.0
  (17/16), d3 27.1 (15/18); **auto greedy 31.78 tok/s** (identical 32/32, 20 rounds, accepted 11,
  plain_rounds 0; target 30.9 met); T=1 sampled plain 28.82 / auto 28.85 (identical tokens),
  fixed sampled d1 21.53, d2 20.73.
- Low-acceptance check (random 10-token prompt): fixed d1 23.12 tok/s (accept 5/26), auto
  **24.56** (plain 25.31; 30 rounds, accepted 1, plain_rounds 18, Dhist [18,12,0,0]) — gate
  turns mostly plain and beats fixed d1 by 6%, but residual probes still take 12/30 rounds and
  auto is 3% below plain on this adversarial prompt (note for further threshold tuning).

### Q6 vs Q8 KLD / speed trade-off (prompt10 doc and prompt2 short doc)
| dense format | KLD doc10 (GPU full-vocab) | KLD doc2 (2 rows) | steady decode depth1027 | verdict |
|---|---|---|---|---|
| Q6 dense + Q6 head + Q8 embed (current) | mean 0.004699 (max 0.015700, top64 0.003895) | mean **0.020149** (rows 0.027355/0.012942); CPU 0.020979 | **30.22 tok/s** (33.09 ms); depth2 31.23 | doc2 >0.01; combined 12-row mean **0.00727** passes |
| Q6 dense + Q8 head + Q8 embed | CPU weight-only mean 0.003646; GPU mean 0.003739 (earlier) | CPU mean **0.020067** (rows 0.023683/0.016451); headQ6 contributes only ~0.0009 | 29.04 tok/s (34.44 ms, earlier Q6 suite) | does NOT fix doc2 (<0.01 not met); ~1.2 tok/s slower |
| Q8 dense (head+embed Q8) | CPU mean 0.001323; GPU mean 0.004397 (round1) | CPU mean **0.006801**; GPU last-row 0.008420 (round1) | 25.25 tok/s (round1; current code not re-benchmarked, ~26) | both docs <0.01; ~4-5 tok/s slower |
| BF16 original | 0 | 0 | ~12.8 tok/s | reference |

Conclusion: Q6 dense + Q8 head/embed does not bring the 2-token doc under 0.01 (CPU 0.0201),
so we kept Q6+Q6head (30.2 tok/s, combined mean 0.00727). If a strict per-document <=0.01 gate
on the 2-token doc is required, Q8 (doc2 0.0068) is the passing option at ~25-26 tok/s; owner
decision requested.

### Prefill round 3
- Final measured: p1k **528.90 tok/s** (1027 tok / 1941.8 ms), p8k **483.66 tok/s**
  (8192 tok / 16937.5 ms); argmax 2834/1046. BF16 activation cache/down job2/B-order retained.
- Microbench evidence on the remaining bottleneck: k_moe_gemm_tc `TEST=1` (skip MXFP4 dequant)
  saves only ~1.8 ms/layer (up) / 3.5 ms/layer (down) => even zero-cost dequant caps p1k at
  ~570 tok/s (<600); skipping B-loads saves up 3.4 / down 5.5 ms/layer but shared-B / job-block /
  BM256 variants lost occupancy/serialized and were slower (17 ms vs 13 ms up). Vectorized
  dequant/overlap would not reach 600 alone; accepted **~529 tok/s** and documented that the
  remaining barrier is MoE B-activation duplication + dequant/pipeline at ~121 GB/s.

### Final gates / runtime (round 3)
- Greedy spec==plain 32/32 at d1/d2/d3 and adaptive, prompt10 and prompt2.
- T=1 exactness: `--smpcheck --temp 1 --top-k 32` (Q6h, prompt2, 100k trials):
  `|sum p-1| 4.66e-9`, **TV 0.00510**, max|dP| 0.00082 (after Sampler histogram optimization).
- Sampled plain vs auto tokens/timing identical (26.77/26.77 prompt10; 28.82/28.85 prompt2).
- Load 31.9 s, arena 50.256 GiB, device free 6.64 GiB, VmHWM 53,055,268 kB, MemAvailable
  7,205,420 kB. Qwen4 stopped (inactive).


## Round 4 (selective Q8 mixed companion)

### Tensor-group sensitivity on the 2-token doc (CPU ref, base Q6h, upgrading one group to Q8_0)
Base doc2 KLD mean 0.020979. Drop = base - group KLD (positive is better). Added bytes are
Q8-Q6 active bytes/token (Q8 1.0625 B/weight vs Q6 0.8125 B/weight, delta 0.25 B/weight).

| group | tensors | added bytes/token | doc2 KLD mean | drop |
|---|---|---|---|---|
| GDN (all gdp_*) | 224 | 0.4931 GB | 0.011864 | 0.009115 |
| attention q/k/v/o | 32 | 0.0535 GB | 0.018533 | 0.002446 |
| indexer (idx_*) | 24 | 0.0040 GB | 0.020979 | 0.000000 |
| MoE dense (gate+latent down/up+shared) | 140 | 0.2202 GB | 0.012454 | 0.008525 |
| dense FFN | 8 | 0.0755 GB | 0.019047 | 0.001931 |
| output head | 1 | 0.2013 GB | 0.020067 | 0.000911 |
| embeddings | 1 | 0.0000 GB (already Q8) | 0.020979 | 0 |
| MTP dense | 13 | 0.0198 GB | 0.020979 | 0 (not used for prompt logits) |

Notable subgroups: GDN out projections alone (`gdp_out`, 32 tensors, 0.0377 GB) drop **0.007630**
(doc2 0.013349); GDN q/k/v/gate individually can worsen KLD (error cancellation, e.g. gdp_q alone
increases to 0.024410); MoE shared 0.001820/0.176 GB, MoE gate 0.001699/0.011 GB, MoE
latent 0.000426/0.033 GB.
Combinations: GDN+MoE 0.004923 (0.713 GB); **GDN-out+MoE 0.006785 (0.2579 GB)**;
attn+ffn+MoE+head without GDN 0.010699 (fails); GDN+attn+ffn 0.009537; GDN-out+MoE+head
0.005669 (0.459 GB, but decode would drop below 28).

### Chosen mixed companion
- **Q8_0 upgraded (172 tensors):** all 32 GDN `*.gdp_out.weight` + all 140 non-MTP MoE dense
  tensors (`*.ffn_gate_inp.weight`, `*.moe_down_proj.weight`, `*.moe_up_proj.weight`,
  `*.ffn_up_shexp.weight`, `*.ffn_down_shexp.weight`). Everything else stays Q6_0 except
  embedding (already Q8_0). Head stays Q6_0; attn/ffn/gdn q/k/v stay Q6_0.
- Added active bytes/token **0.25795 GB (246 MiB)**; patch formats `[Q6_0 x270] [Q8_0 x173]`.
- Final Orin patch: `/home/orin/m5_nano_q6sel.patch` (5,622,456,320 B; assembled in-place by
  appending delta Q8 planes for the 172 tensors and updating their directory entries; host base
  q6h + delta `/home/ampliq/d/jetson/work/m5_nano_q6sel_delta.patch` retained). Loader already
  supports per-tensor Q6_0/Q8_0 (mixed format); `m5_ref` gained `M5_PATCH2` + `M5_UPGRADE` group
  overlay for the sensitivity sweep.

### Final mixed-patch measurements (Orin, MAXN + jetson_clocks, Qwen4 stopped)
- Memory/load: arena **50.496 GiB** (1139 tensors), 54.22 GB loaded in **32.6 s**, formats
  `[F32 x638] [MXFP4 x58] [Q6_0 x270] [Q8_0 x173]`, device free **6.394 GiB**,
  `VmHWM 53,307,168 kB`, `MemAvailable 6,956,068 kB`.
- **Decode steady depth 1027: 34.93 ms/token = 28.63 tok/s** (Q6h was 33.09 ms / 30.22;
  +1.84 ms for +0.258 GB, effective ~140 GB/s). Depth 2 (prompt2): **33.46 ms = 29.88 tok/s**.
  Suite plain prompt10 (incl. prefill): 26.87 tok/s.
- **Prefill**: p1k **528.43 tok/s** (1027 / 1943.5 ms), p8k **485.76 tok/s**
  (8192 / 16864.3 ms); argmax 2834/1046.
- **KLD vs original BF16 (GPU full-vocab)**:
  - doc10: argmax **10/10**, max|d| 1.2436, mean|d| 0.0878, full-vocab KLD mean **0.003520**
    max 0.014706, top-64 mean 0.003192 max 0.014621 (CPU mixed ref mean 0.002241; Q6h GPU was
    0.004699).
  - doc2 (2 rows): GPU KLD **0.010641 / 0.005784, mean 0.008212** (CPU ref 0.006785;
    Q6h GPU was 0.020149). Hard gate <0.01 passes; soft target ≤0.008 is missed by 0.00021 on
    GPU (CPU is below 0.008). Adding Q8 head would bring CPU doc2 to 0.00567 / ~0.007 GPU but
    costs +0.201 GB and drops decode to ~27.5 tok/s, below the 28 tok/s floor.
  - Combined 12 rows GPU mean = (10*0.003520 + 0.008212)/12 = **0.003898** (≤0.008, ≤0.01).
- **Gates (mixed patch)**:
  - Greedy spec==plain 32/32 at d1/d2/d3 and adaptive on prompt10 and prompt2. Prompt10:
    plain 26.87; fixed d1 26.38 (22 rounds, accepted 10), d2 25.72, d3 25.47; auto greedy
    **26.43** (22/10, plain_rounds 0, identical 32/32). Prompt2: plain 28.89; fixed d1
    **31.08** (20/12), d2 30.85, d3 25.69; auto greedy **31.08** (20/12, plain_rounds 0,
    identical 32/32). (Lower absolute prompt10 tok/s than Q6h is the expected byte cost of
    selective Q8; auto matches fixed d1 in both.)
  - T=1: prompt10 sampled plain 25.83 / auto 25.84 (identical tokens); prompt2 plain 27.66 /
    auto 27.68 (identical tokens); fixed sampled d1 kept for distribution parity.
  - `--smpcheck --temp 1 --top-k 32` (mixed patch, prompt2, 100k trials): `|sum p-1| 2.79e-9`,
    **TV 0.00596**, max|dP| 0.00121.
- Low-acceptance residual loss unchanged from round 3 (random prompt auto 3% below plain due to
  learning/probe rounds); not changed in round 4 because tighter prior/off thresholds risked
  prompt10/prompt2 auto staying above fixed d1.


## Round 5 (decode glue/MoE + prefill chunk2048)

### Decode: what helped (mixed Q6sel patch)
- **MoE experts**: `k_moe_up4` now uses register-LUT shuffles (`__shfl_sync` over 16 E2M1 floats,
  active-lane mask for LD/32=24 lanes) + `__ldcs` streaming weight loads; `k_moe_down4` (4 rows
  per warp, shared h) + shfl + `__ldcs` replaces `k_moe_down_parts`. Microbench per layer on Orin:
  up 0.1356 -> **0.1217 ms (137.4 GB/s)**, down 0.1354 -> **0.1039 ms (160.8 GB/s)** (pure-memory
  pattern benchmark 166-167 GB/s). Down reaches the 160 GB/s target; up is MIO/LUT bound.
- **Fused HC stream kernels**: `k_wr_fused_a` (attn update + same-layer ffn floor read) and
  `k_wr_fused_b` (ffn/attn update + next-layer attn read + next MoE pre-experts read, or final
  out norm) replace wr_write + wr_read + copy_streams in decode; no per-layer streams roundtrip.
  `k_moe_reduce_rmsnorm` fuses reduce_parts+rmsnorm; router computes logsigmoid once per top-k.
  Greedy/sampled outputs are bit-identical to round 4 (same KLD to 6 decimals).
- **Steady decode depth 1027: 33.02 ms/token = 30.28 tok/s** (round4 34.93 / 28.63; +5.8%);
  depth 2 (prompt2) 33.46 -> ~32? (suite fixed/auto 32.0 tok/s incl prefill); active bytes
  4.658 GB/token -> read floor 26.3 ms (ceiling 38 tok/s). Per-token itemization (nsys):
  dense Q6/Q8 GEMVs ~22.3 ms (Q6 head included; ~167 GB/s of 177 ceiling), MoE experts
  up ~3.41 + down ~2.91 = **6.32 ms** (~149 GB/s avg; down 160.8), fused hc read/write ~0.80,
  quant ~0.46, router ~0.51, attention ~0.70, GDN ~0.90, norms ~0.30, idx ~0.13,
  reduce_rmsnorm ~0.16, rest ~1.2. Remaining headroom: up MoE LUT/LDS issue, quant fusion into
  fused wr (~0.2 ms), router/logsigmoid (~0.5 ms), dense 167 vs177 GB/s. Target 32-34 not reached;
  measured 30.3.
- Q6 GEMV/head remain at ~167 GB/s of 177 ceiling; head is Q6_0 (0.654 GB, ~3.9 ms) and no Q5_K
  format exists; Q5 head was not attempted (doc2 GPU KLD 0.00821 has little budget).

### Prefill: chunk 2048 (helped), other trials reverted
- `alloc_pf` PT=1024 -> **2048**, scored buffer cap 8M -> 16M floats, pinned token staging 2048,
  MoE job grids y up to 2048. Results (suite, warm): **p1k 549.41 tok/s** (1027/1869.3 ms, +3.9%
  vs 528.9; removes the 3-token tail chunk), **p8k 531.35 tok/s** (8192/15417.2 ms, +9.4% vs
  485.8; halves chunk count/weight reloads). Standalone `--pp` cold first call: 505.9 tok/s (GPU
  clock/context cold; suite numbers warm).
- Tried and reverted: `k_moe_up_job` (full B in shared, 1 block/job, 68 KB smem): suite p1k 512.7,
  p8k 471.5 (slower; occupancy 2 blocks/SM). `k_moe_down_job<3>` (RGRP3, gridx2): pp 493.5 vs
  comparable 500.4/505.9 (worse). Adaptive token-count MMA skip in k_moe_gemm_tc/down_job:
  branch/predication hurt (pp 500-505 vs warm suite 528+). All left out of final code.
- Remaining breakdown (p1k, nsys before chunk2048): MoE up 19.0% + down 15.8% (~35-40%),
  dense Q6/Q8 25%, GDN 11%, attention 3.6%, wr_write/read/conv/norms/etc rest. MoE dequant
  (1.8/3.5 ms/layer) + B-token duplication (up grid32/ down3 row-tile blocks) + MMA padding
  remain; reaching 650-750 needs the small-BM B-reuse + vectorized BF16 dequant redesign,
  not done this round. Accepted measured ceiling 549/531 with chunk2048.

### Final gates / KLD / state (round 5)
- Greedy spec==plain **32/32** at d1/d2/d3/auto on prompt10 and prompt2. Prompt10 warm:
  fixed d1 27.45, auto **27.48** (22/10, plain_rounds 0), d2/d3 unchanged gates; sampled
  plain 26.71 / auto 26.72 (identical tokens). Prompt2: plain 29.72, fixed d1 **32.01**,
  auto **32.02** (20/12, plain_rounds 0), sampled plain 28.44 / auto 28.46 (identical).
  (Prompt10 suite plain first call showed a cold 23.49 outlier; subsequent fixed/auto runs are
  27.45-27.48; investigate PF first-touch/cold clock if needed.)
- KLD vs BF16 unchanged bit-for-bit by the decode changes: **doc10 mean 0.003520** (max 0.014706,
  top64 0.003192, argmax 10/10); **doc2 rows 0.010641/0.005784, mean 0.008212**; combined
  12 rows 0.003898.
- `--smpcheck --temp 1 --top-k 32` (mixed patch, prompt2, 100k): `|sum p-1| 2.79e-9`,
  **TV 0.00596**, max|dP| 0.00121.
- Memory/load: arena 50.496 GiB, formats Q6_0 x270 / Q8_0 x173, loaded 54.22 GB in ~32.6 s,
  device free 6.535 GiB after arena, VmHWM 53,307,640 kB, MemAvailable 6,917,796 kB.
- Qwen4 stopped. Low-acceptance residual probe loss unchanged in round 5.


## Round 6 (max context, depth tables, README)

### Exact context memory
- KV + indexer per token: (8 attention layers + 1 MTP layer) x (K 256 + V 256 +
  indexer key 128) floats x 4 B = **23,040 B/token (22.5 KiB/token)**. At ctx 8192 this is
  188.7 MB. The old `state:` line printed 524.3 MB because of a 3x overcount; fixed in code.
- Fixed state: GDN 31.65 MB; MTP verify snapshots (3 rows) 94.96 MB; prefill buffers with
  PT=2048 = **1.480 GiB** without `--mtp-prompt` (1.650 GiB with `--mtp-prompt`); score buffer
  capped at 16M floats (64 MiB for ctx >= 8192); small logits/state ~10 MB.
  Q6sel arena = 50.496 GiB of 61.404 GiB total.
- Memory budget: max context **262,144 (256k)**, KV 6,039.8 MB; after state device free
  3.245 GiB, VmHWM 59,029,724 kB, MemAvailable 3,645,360 kB. Ceiling is about 310k tokens
  before the memguard 2.5 GB floor; 512k is impossible (KV alone 12.08 GB).
- Long prefill at 256k crosses the 2.5 GB memguard floor (32k prompt with
  `M5_PF_SCORED=512`: killed at MemAvailable 1,516,700 kB; default 64-token chunk reached
  ~1.8 GB). The verified **long-prefill** context is 192k (`--ctx 196608`): state KV
  4,529.8 MB, device free 4.689 GiB, VmHWM 57,550,092 kB, MemAvailable 5,170,680 kB;
  unique 32k prompt prefill **72,431.8 ms = 452.40 tok/s**, decode at depth 32k
  greedy **26.63 tok/s**, T=1 **25.27 tok/s**.
- 128k context (`--ctx 131584`): prefill 415,110.8 ms = 315.75 tok/s; decode at depth 128k
  greedy **17.59 tok/s** (56.84 ms/tok), T=1 **17.10 tok/s** (58.46 ms/tok); state KV
  3,031.7 MB, device free 6.085 GiB, VmHWM 56,086,032 kB, MemAvailable 6,634,660 kB.

### Decode depth tables (Q6sel, MTP off, tokens/round 1.00)
- Added `--post-prefill-gen N`: prefill a unique prompt once, back up GDN state, HC streams and
  logits, then measure greedy and T=1 (temp 1.0, top_p 0.95, top_k 20, seed 11) from the same
  prefill; 16 tokens timed. `M5_PF_SCORED` overrides the score-buffer row cap for long prefills.
- Prompts: unique pseudo-word text, tokenized with the model's tekken tokenizer through the
  black-box `llama-nemochonk` oracle (`/mnt/ssd/m5test/m5_u*.ids`); no repeated token pattern.
- Results:
  - 1k (ctx 4096): greedy 32.24, T=1 30.45 tok/s (prefill 552.26 tok/s)
  - 4k (ctx 4608): greedy 30.76, T=1 29.13 (prefill 565.90)
  - 8k (ctx 8448): greedy 30.04, T=1 28.29 (prefill 536.04)
  - 32k (ctx 32832): greedy 26.64, T=1 25.30 (prefill 472.78)
  - 128k (ctx 131584, pre-max standard): greedy 17.59, T=1 17.10 (prefill 315.75)
  - near-max long prefill (ctx 196608, 32k prompt): prefill 452.40, decode greedy 26.63, T=1 25.27
- README.md / README.ru.md updated: five MoE models, NemoChonk Performance block, decode tables,
  max-context budget and limits. Commit hash recorded in the final report.


## Round 7 (unsloth UD-Q4_K_XL GGUF + MTP)

### GGUF files and formats found
- unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF, UD-Q4_K_XL: shards
  `-00001-of-00002.gguf` (49,524,185,280 B = 46.12 GiB) and `-00002-of-00002.gguf`
  (3,858,659,584 B = 3.59 GiB), total **49.71 GiB**. There are **no Q4_K/Q5_K/Q6_K/BF16**
  tensors in the main file: 394 Q8_0 dense matrices (including token_embd and output),
  56 MXFP4 routed-expert matrices, 598 F32 tensors (562 vectors + 36 matrices:
  28 ffn_gate_inp and 8 indexer.proj).
- MTP `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3,530,492,736 B = 3.29 GiB):
  13 Q8_0 (11 used MTP tensors + output/token_embd duplicates), 14 F32 (12 vectors +
  gate/indexer matrices), 2 MXFP4.
- MTP `mtp/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (5,113,063,712 B = 4.76 GiB):
  13 BF16, 14 F32, 2 MXFP4.
- Therefore no new Q4_K/Q5_K/Q6_K GEMV/GEMM kernels were required: existing Q8_0, MXFP4
  and BF16 GEMV, prefill tensor-core and embedding/head paths cover all formats. The GGUF
  loader deinterleaves the GGUF block layouts into the engine planes.

### Loader implementation (engine/mistral5/m5_model.cu, m5.cu)
- Auto-detects the `GGUF` magic, parses metadata and split shards (siblings `-0000N-of-...`),
  and loads the main file plus a separate MTP file via `--mtp FILE` (M5_MTP env).
- Maps GGUF names to internal names: `hc_*`, `ssm_*`, `indexer.*`, `ffn_latent_*`,
  `ffn_*_exps`, `nextn.*`, `exp_probs_b.bias`, plus the GDN projections and the combined
  `ssm_conv1d.weight`.
- Q8_0 blocks (scale F16 + 32 int8, 34 B) are split into codes/scales planes; MXFP4 blocks
  (E8M0 scale + 16 packed bytes, 17 B) are split and nibble-transposed from GGUF
  (low nibbles values 0..15, high 16..31) to the engine layout (value pairs); F32/BF16
  vectors and F32 matrices (gate/indexer) are loaded or rounded to BF16.
- GGUF conversion transforms applied at load: HC read=sigmoid(logit) -> inverse sigmoid,
  write=2*sigmoid(logit) -> inverse 2*sigmoid, mix diagonal -> retention logit, ssm_a =
  -exp(A_log) -> A_log, and per-head/per-householder permutations for the GDN k/v/beta
  weight rows `[u][h][d] -> [h][u][d]` (the conv weights were already permuted the same
  way). Missing row permutations initially produced garbage; after the fix all sampled
  tensor checks match the original M5PK.
- MTP mapping: `blk.40.attn_*`, `blk.40.indexer.*`, `blk.40.nextn.*`,
  `blk.40.ffn_*`, `blk.40.exp_probs_b.bias`; the duplicate output/token_embd are ignored.
- Nothing was copied from llama.cpp; the loader and transforms are our own code.

### Verification on Orin (MAXN + jetson_clocks, Q4 + MTP Q8_0)
- Arena **51.290 GiB**, load **79.1-79.7 s**; formats `[F32 x638] [F32->BF16 x38]
  [MXFP4 x58] [Q8_0 x405]`. After arena device free 7.96-8.02 GiB.
- Greedy gates (prompt10): plain 21.46 tok/s; d1 23.06 (rounds 24, accepted 7, 1.29 t/round),
  d2 21.23 (1.48), d3 18.24 (1.55), auto 23.07 (1.29); all **identical 32/32** to plain.
  Prompt2: plain 26.41; d1 29.12 (1.55); d2 30.87 (2.13); d3 25.21 (2.20); auto 29.12;
  all identical 32/32.
- T=1 (temp 1.0, top_p 0.95, top_k 20, seed 11): prompt10 plain 24.06, auto 24.07
  (plain fallback), fixed d1 25.56, d2 24.79; prompt2 plain 25.59, auto 25.61, fixed d1
  27.32, d2 25.19. `--smpcheck --temp 1.0 --top-k 32 --top-p 0.95 --seed 11` (prompt2,
  100k trials): `|sum p-1| 1.68e-8`, TV **0.00466**, max|dP| 0.00100.
- Prefill depth runs (MTP off, unique prompts): 1k (ctx4096) **568.07 tok/s**, 8k
  (ctx8448) **551.37 tok/s**. Decode at depth 1k: greedy **28.24**, T=1 **26.92**; depth
  8k: **26.50 / 25.18**; depth 32k at ctx128k: **23.84 / 22.72**. (The ctx32768 suite
  prefills at 463.00/425.85 tok/s because its score-buffer chunk is smaller.)
- KLD vs original BF16 reference: doc10 argmax **10/10**, max|d| 1.2336, mean|d| 0.1150,
  mincos 0.997097, full-vocab KLD mean **0.005698** max 0.020417, top64 mean 0.004215
  max 0.012561; doc2 argmax **2/2**, max|d| 1.7455, mean|d| 0.2099, mincos 0.996185,
  full-vocab KLD mean **0.021747** max 0.024572, top64 mean 0.010768 max 0.012458;
  combined 12-row mean **0.00837**. Q6sel was 0.003520 (doc10) and 0.008212 (doc2).
  The doc2 gate (>0.01) is missed; the Q4 file is taken as requested.
- Max context (MTP, Q4): **128k = 131072 works** with a unique 32k prompt
  (`M5_PF_SCORED=1024`): KV 3,019.9 MB, device free 4.843 GiB, host VmHWM 56,906,928 kB,
  prefill 70,656.5 ms = **463.76 tok/s**, decode greedy 23.84 / T=1 22.72 tok/s.
  160k (163840) was killed by memguard at MemAvailable 2,386,840 kB; 192k (196608) at
  2,158,688 kB (and 1,044,040 kB with M5_PF_SCORED=1024). Max standard context is **128k**;
  the long-prefill ceiling is about 155-160k; 256k does not fit (KV 6.04 GB plus the
  51.29 GiB arena and 2.5 GB memguard floor).
- BF16 MTP: arena **51.358 GiB**, load 79.2 s, formats `[BF16 x11] [F32 x638]
  [F32->BF16 x38] [MXFP4 x58] [Q8_0 x394]`; prompt2 d1 greedy produces the same tokens
  as the Q8_0 MTP.

### Disk cleanup (reported for the owner)
- Removed `/mnt/ssd/torch-prefix` (52 GiB) and `/mnt/ssd/models/qwen4-swift-q4` (34 GiB).
- Kept `/mnt/ssd/models/m5_nano.m5pk` (original reference) and the Q6sel patch, and kept
  `/mnt/ssd/models/qwen4-b1`. The Q4/MTP files live in `/mnt/ssd/models/unsloth-q4/`
  (49.71 GiB + 3.29 GiB + 4.76 GiB). Qwen4 stays off; no extra processes.

## Round 8 (external RTX 3080, experimental two-worker split)

- Added `--egpu-worker prefix|suffix` to `nc`, layer-range forward/prefill, external
  HC-stream input, and an AF_UNIX protocol in `engine/mistral5/m5.cu`; `tools/egpu_run.py`
  orchestrates the two processes. Build is now a sm_87 + sm_86 fatbin. Normal single-GPU
  defaults are unchanged.
- Tested split 33: prefix Orin holds layers 0–32 (41.919 GiB arena, ~17.06 GiB free);
  suffix RTX 3080 holds layers 33–39 + output head (8.330 GiB arena, ~1.04 GiB free before
  prefill buffers). Suffix owns all weights, routed experts, KV/indexer cache and GDN
  state of those layers. This is a fixed block split, not a dynamic hot-expert cache.
- Decode benchmark (`--ctx 4096 --bench 32 --depth 1027`, Q6sel, MAXN/jetson_clocks):
  original single Orin 32.986 ms/token = 30.32 tok/s; hybrid 27.301 ms/token = 36.63 tok/s
  (+20.8% throughput, −17.2% latency). Stage wall means: prefix 24.615 ms, suffix 2.685 ms.
- Prompt 1024, chunk 1024, suffix pf cap 1024: prefill 1751.2 ms = 584.73 tok/s;
  decode 5 steps 136.89 ms = 36.53 tok/s. Baseline single Orin total for 6 tokens
  2005.4 ms vs hybrid prefill+decode 1888.09 ms.
- Greedy parity vs untouched baseline: prompt10 32/32 tokens identical; prompt1024
  6/6 identical. Modified `main` single-GPU default also reproduces baseline 32/32.
- Scope: plain greedy, single request, ctx 4096, no MTP/sampling/server. Runtime openrm +
  parked UVM nodes (`dgpu-run`) required; setup, raw logs and measurements are in the
  sibling experimental repository `orinfer-egpu`. Engine details: `EGPU.md`.
- Downloaded `ISTA-DASLab/...-IQ3_S.gguf` for reference (39,965,122,144 B, sha256
  39f1a2f2...76409 matches HF LFS OID); not used by this path: M5 loader does not implement
  its GSQ-RCO IQ formats.
