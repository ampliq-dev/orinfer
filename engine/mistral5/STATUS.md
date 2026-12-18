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

## Orin results (MAXN + jetson_clocks, Qwen4 stopped, voice running)

### Q8_0 final default speed path (patch 51.250 GiB, ctx 8192)
- Load/memory: `arena 51.250 GiB`, `1139` tensors `55.03 GB` in **34.9 s**, formats
  `[F32 x638] [MXFP4 x58] [Q8_0 x443]`, `state 524.3 MB KV + 31.7 MB GDN`, device free **5.647 GiB**
  /61.404 GiB, host `VmHWM 54,093,964 kB`, `MemAvailable 6,166,768 kB` (with voice running).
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
- Qwen4/Qwen4 server are stopped per owner instruction; voice server is up (`127.0.0.1:8765`,
  PID in `/mnt/ssd/voice/server_agx.pid`).
- Tokenizer: `--tokens FILE` (i32) is used for all tests; native tekken support pending.
- Native MTP prompt-cache fill uses target `h_out`; MTP logits match CPU reference.
