# GigaChat4 decode module — status

Branch `g4-decode` (worktree `/data/orinfer-g4a`, off `main` 5c1d93d). Outputs: `/data/orinfer-g4a-out/`.
Design: `/data/orinfer-gdesign/DESIGN-gigachat4.md` (legs G1, G2, G3). Spec: `/data/orinfer-gref/docs/gigachat4-spec.md`.
Tags: **[M]** measured on this box, **[I]** inferred.

## Files

| File | What |
|---|---|
| `iface.h` | contract with the attention blocks (`gdn.cuh`, branch `g4-gdn`; `mla.cuh`, branch `g4-mla`) |
| `g4_model.{h,cu}` | loader: GGUF -> one arena; dequantization hash check |
| `g4_kernels.cuh` | embedding, GatedNorm finish kernels, concatenated projection, output projection + norm partials, router, experts, head, argmax |
| `stub_attn.cuh` | attention stand-ins: inject the reference's block output (`lin_gated` / `mla_gated`) by position |
| `g4.cu` | program `g4` (`run`, `bench`, `gen`, `serve`, `tok`, `pfcheck`, `ckcheck`, `deqcheck`, `bytes`) |
| `g4_serve.cuh` | `Session` (prompt path: chunks / tokens, checkpoints, canonical prefix), `g4 gen`, `g4 serve` (JSON lines) |
| `g4_check.cuh` | `pfcheck` (token path vs chunk path through `Session`), `ckcheck` (restored vs fresh runs) |
| `g4_prefill.cuh`, `g4_pf_*.cuh`, `PREFILL.md` | chunk path, merged from branch `g4-prefill` (51b24c4); its own status in PREFILL.md |
| `g4test.cu` | per-sub-block unit tests against the FP64 reference unit dumps (one layer loaded) |
| `fxbench.cu`, `rdbench.cu` | FFN kernel variants (timing + bitwise check, synthetic banks); read-only DRAM bandwidth sweep |
| `fp8.cuh`, `fp8test.cu` | FP8 / BF16 kernels (step 1 of FP8 support) and their unit tests / benchmarks |
| `Makefile` | `make -f engine/gigachat4/Makefile [GDN=real] [MLA=real]` from the repo root -> `build/g4/` |
| `../../tools/g4/` | `deq_hash.py` (gguf-py side of the dequantization check), `cmp_dump.py` (dump comparison) |

## Where the work stands

- Done, measured:
  - Chunked prefill at any depth. The fixed chunk path (g4-prefill 43e350c) is merged; chunk starts are free again
    (`pf_align` 1).
  - Prompt checkpoints, and cancel / disconnect during a long prefill.
  - Native tokenizer.
  - Output projection from the f32 block output rounded to int16 (default `--out x16`).
  - Greedy decoding on the device for `gen` / `serve`.
  - Depth checks at 3,000 positions (S5) and a 30k-token prompt; see "Depth" below.
- Bundles:
  - cab354b: in use by the comparison run.
  - 6ea5494 (`/data/orinfer-g4a-out/bundles/6ea5494/`, README there). Smoke test through its own server on port
    8093: three-turn chat with checkpoint reuse, regenerate identical, en / ru answers, a 2,878-token prompt,
    VmHWM 24.07 GB. Its speeds (decode 29–49 tok/s, prompt 493 tok/s) were taken while the comparison run shared
    the GPU, so they are not comparable with the exclusive numbers above.
- Next:
  1. S6 (≥ 6,000 tokens) needs a llama.cpp dump; there is none yet. Run its g4dump tool read-only into
     `/data/orinfer-g4a-out`.
  2. Near-tie analysis of the remaining selection differences (needs the reference's indexer scores).
  3. Decode budget: routers (31 × 12.5 µs), GatedNorm finishes (129 × 6 µs), the head (1.5 ms).
  4. A GPU sampler for temperature > 0 (greedy already runs on the device).

## Decode speed work, 2026-11-27 evening (b4d3271, 84fc799, eb841ae) [M]

Tools: `build/g4/g4pf dreg` (one load: S1 140 forced + free + 256 greedy, s2 512 forced + free through the decode
graph, every logits row hashed; variants `MASK[:PF_KB[:POL[:HEAD_MODE]]]` compared row by row; `--tg N --tgreps K`
timing; `--noseq` timing only; `--hashdir DIR`; `--hout F` head inputs; `--score LIST --score-out DIR`). Job scripts in
`/data/orinfer-g4a-out/s1/` (`job.sh BIN TAG CORRECTNESS_VARIANTS TIMING_VARIANTS [fp8,q4]`, `job2.sh`); logs
`s1/v1.log` (options), `s1/v2.log` (screened head check + timing), `s1/v3.log` (options one by one, screened head on the
plain schedule), `s1/study.log` (head study). The row hashes of 6b0a248 (`s1/base/{fp8,q4}/opt0.hash`) are the
reference for the plain path (opt 0) of later builds.

- b4d3271: device synchronisation after the load and after the engine allocations (legacy-stream copies / memsets
  before work on the non-blocking stream).
- 84fc799, step 1 (overlap of fixed work with streaming): options SIDE (shared expert on a second captured stream),
  FIN2 (post + pre finish in one kernel, 20-block barrier), DNSUM (slot sum in the down kernel), PF (L2 prefetch of the
  next weight kernel's leading bytes on a third stream). All bit-identical (dreg: 0 rows differ, both files). None pays:
  FP8 plain 27.56 ms; SIDE +0.29, FIN2 +0.01, DNSUM +0.23, all three +0.40, with PF +1.2 to +2.4; Q4_K_M plain 16.13,
  SIDE+FIN2 +0.69, all + PF +1.0. Default off (`g4opt() = 0`); candidates for removal from g4.cu.
- eb841ae, step 2 (screened head, `head_screen.cuh`, proof in its header): int8 copy with a F32 scale per row and 128
  columns (343 MB extra, built on the device at the first `set_head_mode(1)`), bound |raw - screen| <= er_r ||x||,
  er_r = ||W_r - Wq_r|| + 1e-3 ||W_r||; candidates = rows whose upper bound reaches the K-th largest lower bound;
  exact recompute with the head kernel's block function on gathered rows; all other logits -inf. Head study (200 real
  head inputs, `tools/g4/head_screen_study.py`): int8 g128 is the only screen tight enough (int6 / int5 / int4 leave
  thousands to all rows). `g4pf hscheck` (908 rows): top-K identical in index and bits for K = 1 / 40 / 1024, greedy
  identical, host-sampler streams identical (temp 1 top-p 0.95; temp 0.5 top-k 40 min-p 0.05); candidates per row
  K=1 mean 2 (max 36), K=40 mean 238 (max 808), K=1024 mean 5,192 (max 8,965). Speed, FP8, plain schedule:
  27.56 -> **25.84 ms (38.70 tok/s)**, K = 1. Not yet used by gen / serve (head_mode defaults to 0).

Next (in this order):
1. Wire the screened head into `gen` / `serve` (g4_serve.cuh): before a decode loop `e.set_head_mode(1)` and
   `e.set_head_k(temp <= 0 ? 1 : (top_k > 0 && top_k < 1024 ? top_k : 1024))`. With bias / penalties the ranking must
   use the adjusted values: add the adjustment to lo / hi in `k_hs_screen`, or fall back to `set_head_mode(0)`.
   Requests for all-row logits (`run --logits`, scoring, logprobs) keep head_mode 0. Prompt-end checkpoints store
   logits: those must come from the full head (the chunk path's head is full; the token-path prompt uses the decode
   graph). Then `g4 gen` timing, the 4-bit regression (`reg4.sh`, add `wait-free` between its four loads first) and a
   bundle check on port 8097.
2. Step 3: output projections (79 us, 133 GB/s in the graph vs 65 us standalone): port the warp-per-tile stream of
   `engine/ornith/orn_f8k.cuh` (ornith-decode 678359c, `ws::stream`) to SC_BLK (per k-unit fresh accumulator,
   `__fmaf_rn(scale, cb, acc)` per chain as in `mv_block_f8`); check: `g4pf dreg --opts 0 --hashdir ...` hashes equal
   `s1/base`.
3. Remove the step-1 options from g4.cu unless a later use appears.
4. Perplexity (coordinator's request): `dreg ... --score LIST --score-out /data/orinfer-g4a-out/ppl/<file>
   --max-ctx 8200` on a benchmark hold of each file once `/data/orinfer-ppl-texts/` is complete (list lines
   `<category> <tokens.i32>`; tokenize with `build/g4/g4pf tok --file F --out F.i32`, chat with the model template);
   compare with `tools/g4/score_cmp.py DIR_Q4 DIR_FP8 --names Q4 FP8`.
5. Owner's steps 4-6 (GPU sampler, prefill at depth, bundles): not started.

## FP8 weights (publisher release `/data/models/gigachat4-fp8/`), started 2026-11-27

Source format [R, transformers `integrations/finegrained_fp8.py` 5.24.1 in `/data/deps/pyconv`]: E4M3FN codes,
F32 `weight_scale_inv` per 128 x 128 block, `w = code * scale_inv` (a multiplier). The publisher's model code has no
FP8 code. `activation_scheme dynamic` = per-token, per-128-group FP8 activations in the W8A8 serving kernels (H100).
On compute capability < 8.9 transformers does not quantize activations: it dequantizes the weights to BF16 at load
(`(q * s).to(bf16)`, a second rounding) and runs BF16 activations. Full-precision activations are therefore the
publisher's own path on this GPU class; the engine keeps the exact product (no BF16 rounding of the weights).

### Step 1: kernels, `fp8.cuh` (self-contained; copy it into other modules)

- Decode matvec for 1..8 tokens on the tensor cores (mma m16n8k16, f32 accumulate), F32 activations split inside the
  kernel into f16 hi + lo (FP8 weights) or bf16 hi + mid + lo (BF16 weights). Weights enter the mma exactly (E4M3 -> f16
  by a shift; the 2^8 goes into the scale). Scale schemes: 128 x 128 F32 blocks (GigaChat4), per-row BF16 or F32
  (Ornith), MXFP8 UE8M0 per 1 x 32 (Inkling L20-23, applied exactly in the decode), none.
- Block functions `mv_block_f8` / `mv_block_bf16` (RT tiles of 16 rows, per-tile matrix and row base, split-K over NW
  warps, fixed-order reduction) for fused epilogues; plain kernels `k_mv_f8` / `k_mv_bf16`.
- Chunk-GEMM tile dequantizers `f8x32_to_h` / `bf16x32_to_h`: f16(w * scale * 2^shift); `gemm_shift()` per tensor.
- Activations, decided by measurement: q8_1 was not implemented. The f32-activation kernel already streams at the
  memory limit (below), and q8_1 rounding is what limited the 4-bit file's accuracy (attn_out 6e-3 - 1.6e-2).

Accuracy, `fp8test acc` (log `/data/orinfer-g4a-out/fp8/acc1.log`): publisher tensors, x = N(0,1) with 1 % of
values x10, 4 tokens, rel. RMS vs FP64 of the same dequantized weights (max |err| / RMS(y) in brackets) [M]:

| Tensor (shape) | FP8 hi+lo (default) | FP8 f16 only | CUDA-core f32 FMA (comparison) |
|---|---|---|---|
| L0 in_proj_qkvz 12288 x 2560 | 1.43e-7 (2.1e-6) | 2.14e-4 (2.6e-3) | 1.05e-7 |
| L1 expert 0 down 2560 x 768 | 1.35e-7 (1.1e-6) | 2.10e-4 | 1.01e-7 |
| L1 expert 7 gate, L3 kv_a (576 rows, partial block), L3 o_proj, L4 out_proj, L3 q_b, wq_b, kv_b | 1.18e-7 - 1.45e-7 | 1.95e-4 - 2.19e-4 | 0.98e-7 - 1.15e-7 |
| per-row BF16 / MX / no-scale schemes (synthetic scales on qkvz, down) | 2.2e-7 - 6.3e-7 | ~2.1e-4 | - |

| BF16 tensor | hi+mid+lo (default) | hi+lo |
|---|---|---|
| lm_head 128256 x 2560 | 2.93e-7 (2.2e-6) | 2.12e-6 |
| shared expert down / gate, MLA gate_proj, dense down (K 8192), router | 2.2e-7 - 5.5e-7 | 2.4e-6 - 2.9e-6 |

- Token independence: NT = 4 (FP8) / NT = 2 (BF16) give rows bit-identical to NT = 1; RT = 2 equals RT = 1 bit for bit.
- GEMM tile dequant: every f16 equals the host's f16(f32(w) * f32(scale * 2^shift)) (0 mismatches on all FP8 tensors;
  shift 13 - 17, every product in the f16 normal range; max rel 4.18e-4 = f16 rounding). BF16: exact except 2 of 328 M
  head values (below the f16 normal range at shift 15).

Bandwidth, `tools/g4/fp8_bench.sh` (exclusive hold, jetson_clocks, rotating copies > L2, graph of 120 launches;
log `/data/orinfer-g4a-out/fp8/bench_65ddf14.log`) [M]:

| Shape | best config | us | GB/s | CUDA-core FP8 |
|---|---|---|---|---|
| FP8 12288 x 2560 (qkvz; 8 experts gate+up) | NW10, or NW5 RT2 | 181.7 | 173 | 145 |
| FP8 same, 4 tokens at once | NW5 NT4 | 187.3 | 168 | - |
| FP8 20480 x 768 (8 experts down) | NW6 | 91.0 | 173 | 138 |
| FP8 2560 x 4096 (out_proj / o_proj) | NW4 | 65.1 | 161 | 131 |
| FP8 14336 x 1536 (q_b + wq_b) | NW6 | 129.2 | 171 | - |
| FP8 8192 x 512 (kv_b) | NW4 | 26.6 | 158 | - |
| FP8 576 x 2560 / 1536 x 2560 alone (latency-bound; concatenated in the engine) | NW20 / NW10 | 13.1 / 27.8 | 112 / 142 | - |
| BF16 128256 x 2560 (head) | NW10 | 3663 | 179 | - |
| BF16 4096 x 2560 (MLA gate) / 16384 x 2560 (dense gate+up) / 2560 x 8192 (dense down) | NW20 / NW10 / NW16 | 131 / 484 / 260 | 160 / 173 / 162 | - |
| BF16 1536 x 2560 / 2560 x 768 (shared expert, alone) | NW20 / NW12 | 55.9 / 25.1 | 141 / 157 | - |

Head: BF16 is 0.66 GB per token, 3.66 ms at 179 GB/s (inferred: about 14 % of an FP8 token). It stays BF16: any
smaller encoding changes the logits. An exact alternative exists only for greedy decoding (screen with an FP8 copy plus
an error bound, recompute the candidate rows in BF16); not done.

### Step 2: native FP8 file in the decode path (in progress)

File: `/data/models/gigachat4-fp8-gguf/GigaChat4-37B-A4B-FP8-native.gguf` (40.10 GB; layout in
`/data/orinfer-fp8/FORMATS.md` section 5). Same tensor names as the 4-bit file.

Done (code):
- `engine/gguf.h`: type `F8_E4M3 = 43` (one byte per value).
- Loader (`g4_model.cu`): format per tensor from the file. `F_F8` (iface.h) = codes plane + F32 block-scale plane;
  `<base>.weight_scale_blk` goes into the scale plane of its tensor's view; FP8 tensors may share an allocation only
  at row offsets that are multiples of 128 (checked). BF16 and F8 sources are copied as they are; F32 gate tensors still
  become BF16 (exactness checked); Q8_0 is relayouted into codes + scales planes (for llama.cpp's file, not wired into
  the pipeline yet). `deq_chunk` knows F8 (code value; the scale tensor is hashed as F32) and Q8_0.
- Pipeline (`g4_fx.cuh`, selected when the head is BF16): BF16 embedding row; concatenated projection with FP8 and
  BF16 segments and f32 input (`s.xnf`); FP8 output projection from the f32 block output (`s.vf`) with partials; gate/up
  of the 8 routed FP8 experts and the BF16 shared expert (or the BF16 dense FFN), clipped SwiGLU, f32 down inputs;
  down in slot order with partials; BF16 head with softcap. Router, norms, GDN unchanged.
- MLA (`mla.cuh`): f32 copy of the q latent (`qa_f`, written in glue1 for every format); FP8 kernels for q_b | iq_b,
  the k_b absorption (64 rows per block) and merge + v_b + gate; glue2 then does only q_rope. The 4-bit kernels are
  unchanged.
- Chunk path: refuses FP8 / BF16 weights for now (`g4_prefill_handles` returns false), so prompts go through the
  token path.
- `tools/g4/ref_fp8.py`: the FP64 reference (unchanged, imported) with an F8_E4M3 reader (exact FP64 products).
- `tools/g4/reg4.sh`: 4-bit regression (forced FP64 logits S1 140, free decode logits S1 140, greedy en / ru);
  baseline from 1f0aa90's code in `/data/orinfer-g4a-out/reg4/base/sums.txt`.

Native file in the decode path, binary of 12e2d08 (`fp8/v1.sh`, log `/data/orinfer-g4a-out/fp8/v1.log`) [M]:

| Check | Result | Bar (DESIGN §8) | 4-bit file (same check) |
|---|---|---|---|
| `gen` en / ru, 48 tokens | coherent answers in both languages; VmHWM 38.78 GB (max_ctx 8192); arena 35.86 GiB | – | – |
| Per layer, routing + selection forced from FP64 (S1 140), rel. RMS | layers 0-2: 7.8e-8 - 1.3e-6; from layer 3 (first MLA) 1e-4: worst attn_out 3.7e-4 (L15), l_out <= 1.7e-4 | <= 2.5e-2: **met** (x70 margin) | worst 2.24e-2, l_out <= 1.72e-2 |
| Logits S1 140 forced vs FP64 | KLD 2.83e-8 (max 3.2e-7), top-1 100 %, rel RMS 1.1e-4 | KLD <= 1e-3, top-1 =: **met** | 2.5e-4, 99.29 % |
| Router, forced run | top-8 equal 4340/4340 | – | – |
| Logits S1 140 free vs FP64 | KLD 1.04e-4 (max 8.3e-3), top-1 139/140 = 99.29 % | KLD <= 3e-3, top-1 >= 98.5 %: **met** | 1.56e-3, 96.43 % (miss) |
| Router, free | layers 1-5: 700/700 = 100 %; all layers 98.87 % | >= 90 % at layers 1-5: **met** | – |
| Determinism | two graph runs, eager, eager with dumps: logits bit-identical | identical: **met** | met |

- The 1e-4 level from layer 3 on comes with the MLA block (layers 0-2 are at 1e-7). Inferred cause: the f16 stages
  of the MLA block (Q and the latent / indexer caches are f16; one f16 rounding is 2^-12 relative, rel. RMS ~1.4e-4).
  Not changed: the caches are f16 in llama.cpp too, and the bars pass by a wide margin.
- Free-running routing differences: 11 tokens. In each token the first differing layer is a reference near-tie
  where the engine's state has not yet diverged (t51 L13 gap 3.6e-5, t120 L13 1.2e-5, t133 L6 6.9e-6; router logit
  error there 2-4e-4, the same as in the forced run). Later tokens (t134-137) inherit the changed state through
  attention and differ with larger gaps. The one top-1 difference (t135: reference gap 0.065, engine 0.008) is
  downstream of those flips.
- Tensor checks (`tools/g4/st_check.py`: every GGUF tensor rebuilt from the publisher's safetensors with the
  converter's transforms written out independently; `g4 deqcheck` vs `tools/g4/deq_hash.py`): running.
  `deqcheck` loads 1,264 tensors; arena 37.286 GiB for 37.339 GiB of file tensors.
- Bytes read per decoded token (`g4 bytes`): 4,195.5 MB (GDN projections 1,017.8, experts gate+up 975.3, down 487.6,
  head 656.7, MLA projections 404.0, shared expert 365.7, dense FFN 125.8, MLA indexer 108.5, router 30.5,
  GatedNorm 23.6). At 170 GB/s that is a floor of 24.7 ms = 40.5 tok/s [I].

Tensor checks done [M]: `st_check.py` 1,012 tensors bit-identical + 24 `ssm_a` within 1 f32 ulp of numpy's exp (the
converter's torch exp; transform identical), 0 differences, 228 scale tensors, all 36,700 source tensors used
(`fp8/st_check.log`); arena vs gguf-py dequantization: 0 of 1,264 hashes differ (`fp8/deq_ref_hash.txt`).

Bundle 20e043a-fp8 (port 8096, token-by-token prompts): HTTP smoke passed, VmHWM 39.47 GB at ctx 32768 (README there).

### Step 4: chunk path on FP8 / BF16 weights [M] (`fp8/cv1.sh`, log `fp8/cv1.log`)

`g4_pf_gemm.cuh`: F_F8 / F_BF16 (and F_Q8_0) tile formats: f16(w * 2^shift) tiles (`f8x32_to_h` / `bf16x32_to_h`),
accumulators x 2^-shift before the epilogue; shift per tensor from its |w| range (`pfg::wshift`, computed once per
tensor at the first chunk). BF16 embedding rows (`k_embed_gn_bf`), BF16 head for the last row. `G4PF_FX_TOKEN=1` forces
the token path.

| Check | Result |
|---|---|
| `g4pf unit` (new: F8 / BF16 GEMM tiles at token tiles 16 / 32 / 64 and offsets 0 / 1 / 7) | 0 values differ; tile vs FP64 of exact weights x f16 activations: F8 2.2e-4 (f16 rounding of code x scale), BF16 4.0e-6 |
| S1 140, routing forced, chunk path vs FP64 | per layer worst attn_out 1.25e-3 (L15), l_out <= 8.4e-4 (bar 2.5e-2: met); logits KLD 8.6e-7, top-1 100 %, rel 5.0e-4 (bar <= 1e-3 rel: met) |
| one chunk of 140 vs 37 + chunks of 35 | logits byte-identical |
| S2 1,100: chunks 35 / 301 / 733 / 1 / 37+301s / 4 / 13+97s vs 1,100 | 0 values differ in S, conv, kv, ik, last logits (7 cases) |
| S5 3,000: 35 / 301 / 733 / 1001+1000s / 2047+301s / 37+2048s vs 2,048+952 | 0 values differ (6 cases) |
| pfcheck, 7 prompts (S2, S5, 3 chat, 2,506 / 2,878-token chats): chunk vs token path | greedy identical 7/7 (32-48 tokens); end logits KLD 1.6e-8 - 6.2e-3; chunks every 700 vs 2,048: 0 differ |
| ckcheck S2 (A 733) and S5 (A 2,401, odd restore point): 10 restored-vs-fresh cases | 0 values differ, greedy 24 identical in all 10; device = host greedy |

Prompt speed through `Session` (shared GPU, first chunk includes the shift scan): S5 3,000 tokens 1,157 tok/s, 2,878-token
chat 1,134 tok/s, S2 1,100 392 tok/s (first prompt of the process); token path 35 tok/s.

### State at the stop (2026-11-27, c6dc7bd + this STATUS)

Bundles:
- **c6dc7bd-fp8** (`/data/orinfer-g4a-out/bundles/c6dc7bd-fp8/`, port 8096, GPU_RUN_GB=43, ctx 32768): native FP8
  with the chunk path. Its binary gives logits byte-identical to the verified builds (decode = 12e2d08 binary, chunk =
  `fp8/cv1` build; `fp8/b2.log`). HTTP smoke passed: 2,878-token prompt at 646 tok/s (first prompt, includes the
  shift scan), decode 30.9 tok/s (shared GPU), VmHWM 39.49 GB. README.txt still needs writing (copy 20e043a-fp8's,
  drop the long-prompt limitation).
- 20e043a-fp8: same engine, token-by-token prompts (35 tok/s); superseded by c6dc7bd-fp8.
- 5ccdfea-q8 (port 8098): Q8_0 file; README and smoke passed (see the afternoon section below).

Not done / half-done:
- 4-bit regression of c6dc7bd (`reg4/c6`, run alone after the stop) [M]: forced FP64 logits, free logits, greedy en / ru:
  sha256 identical to `reg4/base/sums.txt`. g4-fp8 fast-forwarded into g4-decode (5ccdfea).
- FP64 512-token reference (`ref8/s2_512`): done; comparison in the afternoon section below.
- Q8_0 file (llama.cpp's FP8src-Q8_0), c6dc7bd [M]: loads (arena 39.40 GiB, VmHWM 41.01 GB), arena = gguf-py
  dequantization (0 of 1,036 hashes differ), decode graph x2 = eager bit-identical, bytes per token 4,370.6 MB.
  Against FP64 on the Q8_0 values (`ref8/q8_s1`, S1 140):

  | Check | Q8_0 file | bar | native FP8 (same check) |
  |---|---|---|---|
  | per layer, routing + selection forced | worst attn_block 4.2e-4 (L27), l_out <= 1.7e-4 | 2.5e-2: met | 3.7e-4 |
  | logits forced | KLD 3.0e-8, top-1 100 %, router 4340/4340 | 1e-3: met | 2.8e-8 |
  | logits free | KLD 3.3e-4 (max 1.5e-2), top-1 99.29 %, router L1-5 100 % (all 98.82 %) | 3e-3 / 98.5 %: met | 1.0e-4, 99.29 % |
  | chunk path forced | worst attn_out 1.26e-3, l_out <= 8.2e-4; logits KLD 6.4e-7, rel 3.2e-4 | 1e-3 rel: met | 5.0e-4 rel |

  Engine on the Q8_0 file vs engine on the native file, free decode S1 140: logits KLD 2.60e-3 (max 4.9e-2), top-1
  97.14 %, NLL +0.52 % against the text (FP64 vs FP64: KLD 2.80e-3, top-1 98.57 %, NLL +0.67 %): what requantizing
  FP8 -> Q8_0 costs.
  Prompt path on Q8_0 (`q8/q2.log`, 12:01-12:04) [M]: gen en / ru coherent (VmHWM 41.01 GB); S1 140 one chunk vs
  37 + 35s byte-identical; S2 chunks 35 / 301 / 733 / 37+301s / 13+97s vs 1,100: 0 values differ; pfcheck chunk vs
  token path: greedy identical 3 of 4 (S2 differs at step 28 of 32, token-path top-2 gap 0.13, not a near-tie; end
  logits KLD 4.0e-8 - 1.5e-5). The box reset during the following ckcheck; `q8/q3.sh` (ckcheck, then the HTTP smoke of
  bundle 5ccdfea-q8 on 8097, `wait-free` around the server) is queued. Bundle `bundles/5ccdfea-q8` (port 8098) is frozen
  (same binary as c6dc7bd) but has no README and no smoke result yet: not usable until q3 passes.
- Q8_0 decode kernel choice, measured (`build/g4/q8test`, `fp8/q8test1.log`): f32 activations on the tensor cores
  (`q8f.cuh`) rel 0.7-1.3e-7 vs FP64 at 133-154 GB/s; the q8_1 dp4a matvec rel 8.3e-3 - 1.2e-2 at 152-175 GB/s.
  Chosen: f32 activations (80,000x more accurate, ~13 % slower kernels).
- Requantization cost, FP64 on the native file vs FP64 on the Q8_0 file, S1 140 [M]: logits KLD 2.80e-3 (max 4.9e-2),
  top-1 98.57 %, NLL +0.67 %, l_out rel 7.7e-3 (L0) - 6.1e-2 (L31), routing sets equal 3,858 / 4,340.
- Step 6 (exclusive speed, three runs, nsys budget): done for the native file, see the afternoon section below. `g4pf bench --tg N --tgreps K` now runs the decode
  benchmark in the same process as the prefill benchmark (one model load); `/data/orinfer-g4a-out/bench6.sh MODEL TAG`
  = that process, `wait-free`, the nsys budget (GPU_RUN_GB 42 for FP8, 44 for Q8_0; one file per bench call; only after
  q3 is done, never two of my model jobs queued). Since the 12:04 reset: `wait-free` between any two model loads.



### Speed, FFN kernels, 512-token check (2026-11-27 afternoon) [M]

Bundle **5ccdfea-q8** (`bundles/5ccdfea-q8/`, port 8098, declare 44 GB, VmHWM 41.71 GB, ctx 32768): README and
smoke.log there. `q8/q3.sh` passed: restored vs cold 5/5 bit-identical (S2, A 733), HTTP smoke en / ru, three turns with
checkpoint reuse, regenerate identical, 2,878-token prompt at 711 tok/s. In use by the comparison run.

Speed under an exclusive hold, jetson_clocks, one process for prefill + decode (`bench6.sh` / `bench6b.sh`, logs
`b6/nat.log`, `b6/natb.log`, `st/h512.log`; nsys budgets `prof/b6_nat.budget.txt`, `prof/b6b_nat.budget.txt`):

| File | decode tg128 (3 runs) | prefill 256 / 1,024 / 2,048 | process peak |
|---|---|---|---|
| native FP8, before (c6dc7bd kernels) | 30.97 / 31.13 / 31.01 tok/s (32.2 ms) | 786 / 1,219 / 1,218 | 38.77 GB |
| native FP8, a5a4b77 | **36.29 / 36.28 / 36.29** (27.56 ms); again 36.29 / 36.30 / 36.29 | 812 / 1,238 / 1,314 (813 / 1,236 / 1,301) | 38.77 GB |
| Q4_K_M (for comparison) | 62.0 | 758 / 1,201 / 1,284 | 24 GB |
| llama.cpp, Q8_0 file | 22.81 | 582 / 734 / 706 | 39.5 GiB |

Q8_0 file in this engine: not benchmarked (dropped in priority; it uses the same new FFN kernels, fxbench below).

Cause of the gap, found with the nsys budget: the generic MoE kernels `k_ffn_gu_fx` / `k_ffn_dn_fx` carry all three
weight formats; gate/up compiled to 128 registers + a 224-byte stack frame (one resident 320-thread block per SM, 331 us
= 119 GB/s in the graph), and the down ran its nine slots one after another in each block (169 us = 116 GB/s). Fix
(a5a4b77): `k_ffn_gu_moe<RF>` (routed format fixed at compile time, launch bounds 2 blocks / SM, BF16 shared slot
first) and `k_ffn_dn_slots<RF>` + `k_ffn_dn_sum` (slots in parallel, then the same slot-order fmaf chain). Bit-identical:
fxbench (synthetic banks, FP8 and Q8_0) 0 values differ; in the model, logits after 128 greedy tokens 0 of 128,256
differ (`g4pf bench --tgab`). `G4_FFN_GENERIC=1` selects the old kernels. fxbench standalone: FP8 gate/up 299 -> 226 us,
down 132 -> 117 us; Q8_0 347 -> 260 us, 174 -> 135 us.

Native FP8 budget after (27.56 ms, 426 kernels, gaps 0.09 ms): gate/up 7.13 ms (230 us, 171 GB/s), GDN projections 4.61
(192 us, 166 GB/s), down 3.73 + sum 0.16 (120 us, 164 GB/s), BF16 head 3.69 (179 GB/s), output projections 2.53 (79 us,
133 GB/s; 65 us standalone), MLA projections 1.40 (157 GB/s), q_b 1.06 (165 GB/s), dense layer 0 0.54 + 0.28 (151-155
GB/s), GDN 0.77, GatedNorm finishes 0.74, routers 0.39, MLA small kernels ~0.55. Weights 4,195.5 MB per token at an
average 152 GB/s; fixed work (GDN, GatedNorm, routers, MLA glue / attention) ~2.6 ms, the same as in the 4-bit path.

Read ceiling (`build/g4/rdbench`, `engine/gigachat4/rdbench.cu`, log `st/rdb.log`): 500 read-only configurations (plain /
__ldg / nc + L1 no-allocate + evict-first / nc + L2::256B prefetch / cg loads; 1, 4, 8 independent 16-byte loads per
thread; 128-1024 threads; 1-16 blocks per SM; grid-interleaved or one contiguous range per block) all top out at
178.6-180.3 GB/s; cudaMemcpy D2D in the same run 188 GB/s of read + write traffic. A read-only stream does not reach
185 on this box. What is left in streaming: each weight kernel to ~178 GB/s, at most ~1-1.5 ms (output projections
0.65, down 0.3, GDN projections 0.3, gate/up 0.25, MLA projections 0.2) [I].

Native FP8 against FP64 on the first 512 tokens of s2 (`ref8/s2_512`, rope f64; `g4pf study`, logs `st/h512.log`,
`st/a512.log`; same build as the speed numbers):

| Run | KLD mean (max) | top-1 | NLL vs FP64 | Bar (DESIGN §8: ≤ 3e-3, ≥ 98.5 %, ±0.5 %) | Q4_K_M (x16) |
|---|---|---|---|---|---|
| routing + selection forced | 1.02e-7 (1.6e-5) | 100.00 % | +0.00 % | **met**; router 15,872 / 15,872; l_out ≤ 3.0e-4, attn_out ≤ 5.3e-4 | 3.20e-4 / 99.22 % / +0.07 % |
| free | 8.90e-4 (0.217) | 99.80 % | +0.10 % | **met** (all three); router 97.70 % (layers 1-5 100 %) | 1.26e-2 / 97.85 % / +1.56 % (missed) |

Chunk path on the same 512 tokens (free): l_out vs FP64 4.6e-4 (L0) - 5.0e-2 (L30), token path 6e-7 - 4.0e-2; chunk vs
token end state S 1.5e-2 - 3.6e-2, kv 3.2e-2 - 3.9e-2 (f16 GEMM inputs vs f32 matvec inputs; free-running divergence).

Open (dropped in priority, not investigated): Q8_0 file, chunk path vs token path greedy differs on S2 at step 28
(token-path gap 0.13). The code that only this file uses is the Q8_0 GEMM tile dequantizer (`w_store2<F_Q8_0>`), which
the chunk unit test (`g4pf unit`) does not cover; the native file gives 7 of 7 identical. Tools for it exist:
`g4pf study --plan st/q8.plan` (per-layer dumps of both paths, teacher-forced continuation) and `tools/g4/ref_keep.py`
for the FP64 reference on the Q8_0 values (1,100 tokens: ~1.5 h of CPU; the run was stopped at layer 22 to free memory).

Next (owner's priorities): (1) overlap of the fixed work with weight streaming, (2) screened head (FP8 / 8-bit copy with
a rigorous per-row bound, exact BF16 recompute of the candidates), (3) streaming kernels to ~178 GB/s (output projection
first), (4) Q4_K_M: routers, GatedNorm finishes, GPU sampler for temperature > 0, (5) prefill at 8k / 32k, (6) fresh
bundles.

## Speculative decoding (MTP drafter): parked for FP8 support, 2026-11-27

Stage 1 (the MTP head as a drafter) was started and is **not verified**. The work is in the stash named
`g4-mtp-wip: MTP drafter forward pass + mtpcheck/mtpeval, enqueue_layer refactor (stage 1, unverified)`. The stash
list is shared by every worktree of the repository, so find it by name (`git stash list`), not by index.

What the stash holds:
- `g4.cu`: the per-layer body of `enqueue_token` moved into `Engine::enqueue_layer(Scr&, il)`. `pre` and `post` take
  the scratch set, `--mtp` loads blk.32, and `Engine::load_mask` allows partial loads. Intended to leave the decode
  graph unchanged; this was **not checked** (no logits memcmp against the old binary).
- `g4_mtp.cuh`: `Mtp` (one MTP step on its own scratch set, graph capture, normed / prenorm chain switch),
  `g4 mtpcheck` (forward pass vs llama.cpp MTP dumps or the FP64 reference, MTP block + globals only, about 1 GB) and
  `g4 mtpeval` (offline draft-1/2/3 acceptance against the trunk's own continuation, greedy and sampled, both
  first-token conventions, step cost).

First measurements (`mtpcheck`, one-layer job) [M]:
- llama.cpp `s1` (24 rows, zero-hidden row 0): enorm/hnorm inputs identical to llama.cpp on rows 1..23 (rel 0), and
  eh_proj within 1e-4 to 1.7e-3 there. **Row 0 differs**: llama.cpp's enorm of row 0 is not the GatedNorm of BOS's
  `nextn.embed_tokens` row (rel 2.24, max |v| 0.15 vs 0.44, and no other token of the prompt matches either). That
  cache row reaches every later row through attention, so attn_out is 0.51 rel off and logits KLD 0.30 (top-1 23/24).
  Next: read how g4dump / `common/speculative.cpp` build row 0's embedding input.
- FP64 `s1` (139 rows, no zero row): eh_proj 9.1e-3, attn_out 0.25, logits KLD 7.6e-2, top-1 129/139. Cause of the
  attention error, found but not yet fixed: the harness placed row i at MTP position i, which leaves cache row 0
  unwritten (zeros) while the dense attention still reads it. Without the zero row the pair (h_{q-1}, x_q) must sit
  at position q-1, as SGLang does.

Not started: verify rows, the loop, the gate, the server. Resume from the stash after FP8.

## Merged chunk path c22018d (split fix 43e350c + expert tail jobs, 16-row scan tiles) [M]

`tools/g4/job_split.sh`, log `/data/orinfer-g4a-out/js.log`, alignment 1:

| Check | Result |
|---|---|
| S2 (1,100) and S5 (3,000): chunk boundaries every 1 / 35 / 301 / 733 / 1,001 / 2,047 vs every 2,048 | 0 values differ in S, conv, kv, ik, end logits (12 cases) |
| restored vs cold at odd restore points (S2: 733, 514; S5: 2,401, 1,026), five cases each | 0 values differ, greedy 24 identical in all 10 |
| device greedy vs host greedy (S2, S5) | identical tokens |

Not run by me on c22018d: FP64 comparison and depth beyond 3,000 with the chunk path, greedy on S3 (the prefill
author's open items).

## Depth beyond 2,048 positions [M]

S5 = 3,000 tokens of text.txt; the llama.cpp reference dumps it in 2 × 1,500 calls (`/data/orinfer-giga-ref/s5`).
Decode path, `run` (output projection q8_1 for these two runs).

| Check | Result | Bar (DESIGN §8) |
|---|---|---|
| Indexer selection, routing forced from llama.cpp, rows ≥ 2,048 (952 × 8 layers) | mean overlap 99.81 %; (token, layer) with ≥ 99 % overlap: 99.99 % (1 of 7,616 below: 98.68 %) | ≥ 99 % per (token, layer): **met** with routing forced; the near-tie condition is not checked (no reference scores) |
| Indexer selection, free-running | mean 99.45 %; ≥ 99 % on 84.6 % of (token, layer); layer 3: 99.88 %, layer 31: 99.16 % mean | **missed** free-running; the gap grows with depth in the stack, i.e. it follows the routing-flip divergence (forced: 99.99 %) |
| Logits S5 free vs llama.cpp, all rows | KLD 2.57e-2 (max 12.0), top-1 97.23 %, NLL −0.34 % | KLD ≤ 3e-3 or 2 × llama.cpp's own noise (6.6e-2 from S2): met by the noise reading; top-1 ≥ 98.5 %: **miss** (as on S2, where llama.cpp misses it against itself); NLL ±0.5 %: met |
| — rows ≥ 2,048 only | KLD 4.76e-3, top-1 97.58 %, NLL +0.21 % | no rise where real selection starts |
| 30,030-token prompt + 512 tokens, `gen` (device greedy, x16) | prompt 843 tok/s (35.6 s); decode at depth 30k 59.3 tok/s; VmHWM 23.6 GB; sensible reasoning about both documents | – |

Cancel during a long prefill through HTTP (`tools/g4/http_cancel.py`, port 8093) [M]: **PASS**.
- The client disconnected 6.2 s into a 30k-token prompt. The engine stopped at position 6,144, a chunk boundary,
  and stayed ready.
- The same prompt again reused those 6,144 positions (live: canonical, no end checkpoint was taken) and gave
  reasoning text identical to a cold `gen` run.
- A short question afterwards gave the same answer as before the cancel.

Decode speed, exclusive hold (`/data/orinfer-g4a-out/bench_dec.sh`) [M]:

| Path | tok/s |
|---|---|
| benchmark loop, x16 | 61.95 |
| benchmark loop, q8 | 62.80 |
| `gen` with device greedy (256 tokens) | 62.00 |
| `gen` with `--host-sampler` | 59.46 |

## Prompt path and prompt checkpoints [M]

`Session::prefill` (g4_serve.cuh) processes a prompt from the best start (live state or checkpoint), then:
- **chunk path** (`g4_prefill`, ≤ 2,048 rows per call) for every span `g4_prefill_handles()` accepts. Since stage 2
  of the chunk path (g4-prefill b37ca51, merged) that is any span at any depth. This includes short remainders after
  a restore. Chunks also end at multiples of `--ckpt-every`.
- **token path** (decode graph without head): only a fallback for what the chunk path refuses (nothing today).
  `--pf token` forces it everywhere; `--pf shallow` restores the stage-1 limit (chunks only up to 2,048 positions).

**Chunk-start alignment (history; alignment is 1 again since the merge of g4-prefill 43e350c).** Cause, found by the
prefill author: the 4-token GatedNorm kernel `k_gn_post_pre<MOE,4>` let the compiler contract multiply-adds into
FMAs differently in its four unrolled copies. Every floating-point operation there and in the router dot is now an
explicit round-to-nearest intrinsic (f2d8f16). Greedy text from builds with the fix can differ from bundle cab354b's
at near-ties (GatedNorm rounding changed in the last bit): do not mix results of the two in one table.
Stage 1 was byte-independent of where chunks start. Stage 2 (b37ca51) is byte-independent
only when chunks start at multiples of 4 [M]:
- `pfcheck --split S` on S2, boundaries every S positions vs every 2,048: S = 64 → 0 values differ; S = 35, 301,
  733 → S rel 5.8e-3 – 1.4e-2, logits rel 5e-3 – 2.6e-2.
- The earlier passing splits (300, 700, 1,000, 2,400) were all multiples of 4.
- Likely source (inferred, not located): the 4-token GatedNorm blocks or another 4-row tiling.

Until the fix, `Session` started every chunk at a multiple of `pf_align` = 4. The default is now 1; `G4_PF_ALIGN=N`
brings the old rule back for tests:
- a prompt's last piece starts at n − n mod 4;
- the end-of-prompt checkpoint is taken there, with logits only when n mod 4 = 0;
- live reuse needs an aligned position.

Reported to the coordinator.

With that rule, a prompt ends in the same state however the request arrived. Chunk-path and token-path rows of the same tokens differ, though (f16 GEMM vs q8_1 matvec inputs). So
`Session` keeps a **canonical prefix**: positions whose state equals what a cold run of the same tokens builds. A
generated token fed by the decode graph at a position the chunk path accepts ends the canonical prefix. Reuse
starts only from canonical positions:
- the live state, when the new prompt extends it and it is canonical (with the chunk path at every depth this
  happens only for a prompt that extends the previous prompt with nothing generated in between);
- otherwise the longest valid checkpoint that is a prefix of the prompt.

Greedy output therefore never depends on request history.

Checkpoints (server; `--ckpts N`, default 4, `--ckpt-every N`, default 1,024):
- Each one holds the GDN S and conv state of the 24 GDN layers (53.5 MB on the device) and its tokens.
- End-of-prompt checkpoints also hold the logits. They are taken after every processed prompt, before generation
  starts; the pool is LRU.
- Interval checkpoints are taken every `--ckpt-every` positions during a prompt (LRU pool of N). They serve prompts
  that share only a prefix, e.g. a system prompt or a document.
- MLA caches are positional, so a checkpoint is valid while the live tokens still start with its tokens; restoring
  rewinds the position.
- Protocol fields as in the Inkling server: `source` = cold | live | prompt_ckpt; `reused`, `prefilled`,
  `prefill_tps`; `status.checkpoints` lists them; `ready.prefill_chunk` = 2048. The HTTP server needs no change.
- Memory: 8 × 53.5 MB checkpoints plus 773 MB of chunk scratch, allocated at startup.

Checks (`tools/g4/job_pf.sh`, `tools/g4/job_ck.sh`; log `/data/orinfer-g4a-out/pf2.log`):

| Check | Result | Bar / note |
|---|---|---|
| chunk boundaries every 300 vs every 2,048, 15 prompts, full pipeline | S, conv, kv, ik, end logits: 0 values differ | bit-identical: **met** |
| state after chunk path vs token path (contract: "exactly as T decode steps") | S rel 1.8e-2 – 7.0e-2, kv rel 2.0e-2 – 8.6e-2 | **not met, not attainable**: f16 tensor-core GEMM inputs vs q8_1 matvec inputs (PREFILL.md); the scan itself is bit-identical given the same rows |
| end-of-prompt logits, chunk vs token, 15 prompts | KLD 3.4e-8 – 3.1e-2; median 1.1e-4; top-1 equal on 14 of 15 | the exception (s140, prose) has a token-path top-2 gap of 0.012; the chunk path is closer to FP64 (PREFILL.md: KLD 1.2e-6 vs 4.0e-4 forced) |
| greedy continuation, chunk vs token | identical on 13 of 15 prompts (32–48 tokens; en / ru chat, tool calls, multi-turn, S1, S2, 3 long prompts of 2,019–2,506 tokens); s140 differs at step 0 (gap 0.012), S5 at step 14 (gap 0.023) | first differences only at near-ties |
| restored vs fresh run (S2, A = 733, D = 550 + tail; S5, A = 2,400, D = 1,500 + tail): B after A + 24 generated, regenerate A, B after A's answer (B's checkpoint stale), D from an interval checkpoint, turn 2 = A + answer + new text | state, logits, 24 greedy tokens: 0 values differ in all 10 cases; sources prompt_ckpt (733 / 2,400 / 512 / 1,024) and live (2,423, beyond 2,048) | bit-identical: **met** |

The table above was measured with stage 1 (51b24c4). **With stage 2 merged (b37ca51) and the alignment rule**
(`tools/g4/job_s2check.sh`, log `s2c.log`; alignment checks `al.log`) [M]:

| Check | Result |
|---|---|
| pfcheck, 7 prompts (S2, S5 3,000, 3 chat prompts, 2,506- and 2,878-token chat prompts): every position by the chunk path | end logits KLD 1.0e-7 – 1.5e-3 vs the token path, top-1 equal 7/7; greedy identical 5/7 (S2 differs at step 9, top-2 gap 0.0020; S5 at step 13, gap 0.095) |
| chunk boundaries at multiples of 4 (4, 36, 700, 732) vs every 2,048 | 0 values differ |
| ckcheck, 15 restored-vs-fresh cases (S2 A = 733 / 1,001; S5 A = 2,401; restores at 732, 1,000, 2,400, 512, 1,024) | 0 values differ, greedy identical in all 15 |
| HTTP (`g4serve`, ctx 32768, binary before the alignment rule): three-turn chat, reasoning on | turn 2 reused 26 (prompt_ckpt), turn 3 reused 50 (prompt_ckpt); regenerate of turn 2 = same text; decode 60 tok/s |
| HTTP: 2,878-token prompt (reasoning on) | prompt 1,046 tok/s (2.75 s), 998 tokens at 59.2 tok/s, sensible answer |
| HTTP: 30,030-token prompt (two documents, reasoning on) | prompt 785 tok/s (38.2 s), 932 tokens at 57.7 tok/s; correct summary of both documents |
| HTTP: same 30k prompt, reasoning off | reused 30,030 from the prompt checkpoint, 2 tokens prefilled, TTFT 62 ms |
| engine RSS with ctx 32768, 8 checkpoints, chunk scratch | 24.07 GB (VmHWM) |

Prompt speed through `Session` with stage 1 (eager chunk path, graph token path, shared GPU, not exclusive):

| Prompt | token path | chunk path |
|---|---|---|
| 24 / 140 tokens | 68 / 67 tok/s | 161 / 445 tok/s |
| 1,100 (S2) | 67.5 tok/s | 986 tok/s |
| 2,019 / 2,039 (chat, ru / en) | 69 tok/s | 1,075 / 1,065 tok/s |
| 2,506 (chat, en: 2,048 chunked + 458 token by token) | 69 tok/s | 291 tok/s |
| 3,000 (S5: 2,048 + 952) | 69 tok/s | 189 tok/s |

Beyond 2,048 positions the prompt runs at decode speed (about 68 tok/s) until stage 2 of the chunk path lands.

## State

- G1 loader: done. Every GGUF tensor is placed (the full load fails on any unplaced tensor). Quantized blocks are moved
  into mv.cuh planes. F32 GatedNorm gates and the router are stored as BF16; all 629 F32 tensors except `ssm_a` are
  exactly bf16 [M]. Norm weights, conv taps, dt_bias, ssm_a and ssm_norm stay F32.
  Concatenated projections share one allocation per format run:
  - GDN: qkv | z | beta | alpha. That is 1 segment where qkv is Q4_K, 2 where it is Q6_K.
  - MLA: q_a | kv_a | gate | idx_k | idx_w (one segment), and q_b | idx_q_b (`qb_cat`).
- G2 pipeline outside attention: implemented. The unit tests below pass. The full-model runs are pending.
- Attention: GDN merged from `g4-gdn` (ba63b49) and built as `build/g4/g4_gdn`. MLA is stubbed until `g4-mla` lands.

### Unit tests (g4test, FP64 unit dumps `/data/orinfer-gref-out/unit/s1`, 24 tokens) [M]

Each stage is fed with the reference's own input. The numbers below are rel. RMS over the 24 tokens, for layers 0 (dense), 1, 3 (MLA) and 4.

| Stage | rel. RMS |
|---|---|
| embedding (Q4_K row) | 0 (bit-exact) |
| GatedNorm, pre (attn_norm, ffn_norm), post (+ residual) | 5e-8 – 1.8e-7 (f32) |
| concatenated projection (q8_1 activation) | 0.6e-3 – 4.7e-3 per piece |
| output projection ssm_out / attn_output | 6.0e-3 – 8.4e-3 |
| router logits / weights | 4.5e-8 / 9e-8; own top-8 = reference 24/24 on each tested layer |
| routed + shared experts (q8_1 activations twice) | 7.4e-3 – 9.0e-3 |
| dense FFN layer 0 (8192-wide q8_1 down input) | 1.29e-2 |
| output norm / head logits | 7.9e-8 / 1.2e-3; top-1 24/24; KLD 5.5e-5 |

### Whole model, both attention blocks real (`g4_full`, merged g4-gdn 660101c + g4-mla 87bcd73) [M]

Job: `tools/g4/job_full.sh`. Analysis: `tools/g4/analyze_full.sh`, output in `/data/orinfer-g4a-out/full/analyze.txt`.
DESIGN §8 bars are given in brackets.

| Check | Result | Bar |
|---|---|---|
| Dequantization, all 1036 tensors vs gguf-py | 0 hash differences | bit-identical: **met** |
| Per-layer, routing + selection forced, vs FP64 (S1, rope f64) | worst 1.97e-2 (attn_out L29); l_out ≤ 1.62e-2 | ≤ 2.5e-2: **met** |
| Per-layer, forced, vs FP64, 140 tokens | worst 2.23e-2 (attn_out L15); l_out ≤ 1.75e-2 | ≤ 2.5e-2: **met** |
| Per-layer, routing forced from llama.cpp, vs llama.cpp (S1, rope ggml32) | worst 2.44e-2 (attn_out L31); l_out ≤ 2.09e-2 | ≤ 2.5e-2: **met (narrowly)** |
| Logits S1 vs llama.cpp, forced | KLD 8.1e-4, top-1 24/24 | ≤ 1e-3, top-1 equal: **met** |
| Logits S1 vs FP64, forced | KLD 1.48e-3 (max 2.1e-2), top-1 24/24 | ≤ 1e-3 (if read against FP64): **miss**; GDN-real + MLA-stub gave 5.0e-4, so the extra comes with the MLA block's q8_1 / f16 stages |
| Logits S2 (1,100 tokens) vs llama.cpp, free | KLD 2.82e-2 (max 11.8), top-1 96.55 %, NLL −0.12 % | KLD ≤ 3e-3 or 2 × llama.cpp's own noise; top-1 ≥ 98.5 %; NLL ±0.5 % |
| — llama.cpp against itself (S2 vs S5 rows, batch shape; `check.txt`) | KLD 3.29e-2 (max 11.3), top-1 97.0 % | the noise floor: KLD bar → 6.6e-2, so KLD **met**; top-1 **miss**, but llama.cpp misses it against itself too |
| Logits S2 vs llama.cpp, routing forced | KLD 3.50e-3 (max 1.9), top-1 98.91 %, NLL −0.28 % | **met** with the noise-adjusted KLD bar; top-1 and NLL met |
| Logits S2, default rope hf32, free | KLD 2.62e-2, top-1 97.64 %, NLL −0.32 % | (informative) |
| Router, free, vs FP64 (S1) | 88.8 % overall, 91.7 % at layers 1–5; all 10 mismatches at 1–5 have gap < 8.8e-4 | ≥ 90 % at L1–5 with near-ties: **met** |
| Greedy S3 (16 tokens after S2) vs llama.cpp | 9 of 16 identical; at step 10 llama.cpp's top-2 gap is 0.103 (277 vs 3292) | 8/8, or first difference at a gap < 0.05: **miss** (first 8 are equal; the divergence is at a gap of 0.10). llama.cpp's own S3 vs S4 decode rows reach 15/16 |
| Determinism: two graph runs; eager vs graph | bit-identical, bit-identical | **met** |

**Against FP64 on 512 tokens of s2** (`/data/orinfer-gref-out/s2_512`, rope f64, q8_1 output projections). This
reference has no batch-shape noise of its own. Bars are DESIGN §8 "Logits": KLD ≤ 3e-3, top-1 ≥ 98.5 %, NLL ±0.5 %.

| Run | KLD mean (max) | top-1 | NLL vs FP64 | Verdict |
|---|---|---|---|---|
| engine, routing + selection forced to FP64's | 4.33e-4 (1.2e-2) | 98.83 % | +0.13 % | **met**; per-layer l_out worst 2.35e-2 (≤ 2.5e-2, met) |
| engine, free | 1.67e-2 (4.1) | 97.85 % | +2.29 % | **miss** (all three) |
| llama.cpp, free (its s2 rows 0..511) | 1.23e-2 (2.4) | 97.85 % | +1.91 % | llama.cpp misses the same bars against FP64 |

Free-running disagreement comes from expert-choice flips that build up along the sequence. The reference author
saw the same for llama.cpp vs FP64; with routing forced the engine is at 4e-4.

**Where the error comes from.** The FP64 reference uses exactly the engine's dequantized weights. The engine's
error is therefore almost entirely the q8_1 rounding of matvec inputs, plus the f16 MLA caches. The largest single
term is the q8_1 rounding of the attention output before `attn_output`. The unit test fed the exact FP64
`mla_gated`:
- attn_out rel. RMS 1.4–1.6e-2 at layers 11 and 15 (q8_1);
- 6e-3 at layer 3;
- 9.8e-3 for the GDN `ssm_out` (layer 14);
- with an f32 activation, 3–8e-7 on all of these.

So the stage is the output projection of this module, not the MLA block's internal q-latent rounding. The block
already writes `out_f32`; `k_mv_part_q4kf` uses it.

With f32-activation output projections (all 32 layers):

| Run | q8_1 output projection | f32 output projection |
|---|---|---|
| S1 forced vs FP64: KLD | 1.48e-3 (miss of ≤ 1e-3) | **3.47e-4 (met)**, top-1 24/24, NLL −0.10 % |
| S1 forced vs llama.cpp: KLD | 8.1e-4 | 7.1e-4 |
| 512 forced vs FP64: KLD / top-1 / NLL | 4.33e-4 / 98.83 % / +0.13 % | 3.97e-4 / 99.22 % / +0.04 % |
| 512 free vs FP64: KLD / top-1 / NLL | 1.67e-2 / 97.85 % / +2.29 % | 1.43e-2 / 98.44 % / +2.19 % (still misses) |
| S2 free vs llama.cpp: KLD / top-1 / NLL | 2.82e-2 / 96.55 % / −0.12 % | 2.75e-2 / 96.91 % / −0.15 % |
| decode speed | 62.8 tok/s | 57.1 tok/s (first kernel), 56.0 tok/s (second); about 1.6–1.9 ms per token |

**Default since this step: `--out x16`.** The attention block's f32 output is rounded to int16 per 16 values (own
absmax scale per group, inside the kernel), and the Q4_K nibbles are multiplied with dp2a. Kernel:
`k_mv_part_q4kf2<4096, 64, 1>`, streaming, x read once per block into registers, split-K over 8 warps.
Other choices: `--out f32` (the same kernel with f32 products, PRMT nibbles, 16 rows per block), `--out q8` (the
earlier default), `--out f32old` (the first f32 kernel). **The default change alters greedy text against q8 builds.**

Speed, tg128 under an exclusive hold, one run each [M]:

| Output projection | tok/s | ms/token | cost vs q8_1 |
|---|---|---|---|
| q8_1 (`--out q8`) | 62.83 | 15.917 | – |
| f32, first kernel (`--out f32old`) | 56.03 | 17.85 | +1.93 ms |
| f32, streaming (`--out f32`) | 61.16 | 16.350 | +0.43 ms (misses the 0.3 ms bar) |
| **int16 x, dp2a (`--out x16`, default)** | 62.05 | 16.117 | **+0.20 ms** |

Accuracy, layer unit test with the exact FP64 block output fed in (g4test, attn_out rel. RMS on layers 3 / 11 / 14 / 15) [M]:
- q8_1: 6.0e-3 / 1.42e-2 / 9.8e-3 / 1.56e-2;
- f32: 2.9e-7 / 6.4e-7 / 3.9e-7 / 7.6e-7;
- x16: 5.5e-5 / 1.27e-4 / 5.9e-5 / 9.3e-5.

Full model against FP64 (rope f64; `tools/g4/job_depth.sh` first version, analysis `tools/g4/ana_depth.sh`) [M].
Bars are from DESIGN §8.

| Run | q8_1 | f32 streaming | x16 (default) | Bar |
|---|---|---|---|---|
| S1 forced: KLD (max) / top-1 / NLL | 1.48e-3 (2.1e-2) / 24/24 / −0.20 % | 2.92e-4 (3.0e-3) / 24/24 / 0.00 % | 4.91e-4 (7.4e-3) / 24/24 / −0.34 % | KLD ≤ 1e-3: q8 **miss**, f32 and x16 **met** |
| 512 forced: KLD / top-1 / NLL | 4.33e-4 / 98.83 % / +0.13 % | 3.81e-4 / 99.41 % / −0.01 % | 3.20e-4 / 99.22 % / +0.07 % | ≤ 3e-3, ≥ 98.5 %, ±0.5 %: all **met** |
| 512 free: KLD / top-1 / NLL | 1.67e-2 / 97.85 % / +2.29 % | 1.37e-2 / 98.44 % / +1.24 % | 1.26e-2 / 97.85 % / +1.56 % | all three **missed** by every variant (routing flips; llama.cpp misses them too: 1.23e-2 / 97.85 % / +1.91 %) |

x16 is within the noise of f32 on these sets (forced KLD 3.2e-4 vs 3.8e-4; S1 4.9e-4 vs 2.9e-4, both under the bar)
and costs 0.20 ms instead of 0.43 ms, so it is the default. The first f32 kernel staged the whole 16 KB input in
shared memory in each of 320 blocks; that staging was its cost.

HTTP end to end [M] (`tools/g4/http_test.sh`):
- The server came up with `g4_full` at ctx 32768. Engine VmRSS was 23.0 GB, VmHWM 23.2 GB; the load took 14 s.
- en and ru chat completions were correct. Reasoning is on by default in the profile.
- Streaming worked with timings: prompt 69 tok/s, decode 60 tok/s. Multi-turn and `/status.json` worked.

Speed, both blocks real: **62.8 tok/s** (15.92 ms/token, tg128, 3 runs ±0.02 %). Exclusive hold, jetson_clocks,
387 kernels per token in one graph. llama.cpp on this box: 31.7 tok/s.

`g4_full gen` gives sane answers in English and Russian (sky-is-blue prompts) and a sampled haiku, stopping at
128001. Prompt through the decode path: 68 tok/s.

### Whole stack with both attention blocks stubbed (FP64 block outputs injected), vs the FP64 reference [M]

`tools/g4/job_stub_s1.sh`, outputs in `/data/orinfer-g4a-out/runs/`. In this mode the remaining error comes only
from the pipeline outside attention.

| Set | Mode | worst per-layer rel. RMS (any boundary) | logits KLD (mean / max) | top-1 |
|---|---|---|---|---|
| S1 unit (24 tok) | routing forced | 1.95e-2 (ffn_norm, layer 1); l_out <= 1.61e-2 | 7.7e-4 / 1.2e-2 | 24/24 |
| S1 unit | free | l_out 4.4e-2 (layer 30) | 1.40e-3 / 1.1e-2 | 24/24 |
| FP64 s1 (140 tok) | routing forced | ffn_out 2.24e-2 (layer 16); l_out <= 1.72e-2 | 2.5e-4 / 4.6e-3 | 99.29 % |
| FP64 s1 (140 tok) | free | l_out 5.6e-2 (layer 30) | 1.56e-3 / 5.0e-2 | 96.43 % |

Router, free-running, against FP64:
- S1: top-8 sets equal 90.6 % overall, 92.5 % at layers 1–5; all 9 mismatches at layers 1–5 have the 8th/9th gap
  below 2e-3 (largest 1.96e-3).
- 140 tokens: 89.7 % overall, 92.1 % at layers 1–5; 44 of 55 mismatches at layers 1–5 have a gap below 2e-3, the
  largest is 7.5e-3. These are cascades through earlier flips, with the injected attention taken from the FP64
  trajectory.

Determinism: two graph runs gave bit-identical logits. Eager and graph runs gave bit-identical logits.

Bug found by the GatedNorm test: the BF16 relayout worked in 32-value groups per row, so the `gate_down` tensors
(K = 16) were left empty. Relayout and hash now run over the flat values.

## How to run (from `/data/orinfer-g4a`)

Build: `GPU_RUN_GB=3 /data/locks/gpu-run build make -f engine/gigachat4/Makefile -j3 all gdn full`.

| Binary | Attention |
|---|---|
| `build/g4/g4` | both blocks stubbed |
| `build/g4/g4_gdn` | real GDN, MLA stubbed |
| `build/g4/g4_full` | both blocks real: **the one to use** |

Commands (the full model needs a slot: `GPU_RUN_GB=26 /data/locks/gpu-run model ...`):
- `g4_full gen -p "text" [--think] [--system S] [--raw] [-n N] [--temp T --top-k K --top-p P --min-p M --seed S] [--ctx C] [--rope hf32|f64|ggml32]`
  runs the chat template and streams the answer.
- `g4_full MODEL.gguf serve --ctx 32768` is the JSON-lines engine for the HTTP server. The ops are generate /
  tokenize / detokenize / status / reset / cancel / quit. `stop_ids` and EOG 2 end a turn. Prompt reuse: live state
  or checkpoints (above); cancel is honoured between prompt chunks. Options: `--ckpts N`, `--ckpt-every N`,
  `--pf token|chunk|deep` (also for `gen` and the checks).
- HTTP server: `python3 /data/orinfer-gserve/serve/server.py --config /data/orinfer-g4a-out/serve/g4serve.json`
  (port 8091).
- `g4_full pfcheck --tokens a.i32,... --chat a.txt,... [--chat-user f --think] [--gen G] [--split S]` and
  `g4_full ckcheck --tokens f.i32 --a NA --d ND [--ckpt-every N]`: prompt-path and checkpoint checks (g4_check.cuh).
- `g4_full run --tokens f.i32 [--n N] [--gen K] [--dump DIR] [--force DIR] [--ref DIR] [--logits F] [--pred F] [--eager] [--max-ctx C] [--rope ...]`
  is the verification driver.
- `g4_full bench --tg N` times decode (`tools/g4/bench.sh` under `gpu-run bench`). `tools/g4/prof_dec.sh` gives the
  nsys budget.
- `g4 deqcheck --out F` (with `tools/g4/deq_hash.py` on the gguf-py side), `g4 bytes`, and `g4 tok --text T [--chat]`
  need no weights.
- Unit tests, one layer, no model slot: `GPU_RUN_GB=3 gpu-run build build/g4/g4test layer --il N --ref /data/orinfer-gref-out/unit/s1`.

`run` and `bench` still feed every position through the decode graph (verification of the decode path).

## Notes for later legs

- Prefill (G4): the GDN author measured the T-row scan at 3.66 µs per row per layer. That is about 180 ms of GDN per
  2,048-token chunk; DESIGN §4.3 assumed about 15 ms. The author's estimate with the per-row inputs built in parallel
  first is 1.5–2 µs per row. Until then, prefill estimates in the design are optimistic by roughly 100–160 ms per
  2,048-token chunk.
- Verify (G5), contraction hazard (from the prefill fix): any hand-unrolled per-row code whose rows must match a
  single-row path can differ in the last bit when the compiler contracts multiply-adds into FMAs differently per
  unrolled copy. `k_mv_part_q4kf2` processes several rows per warp under `#pragma unroll 4` and finishes each row with
  plain `*`/`+` (dm, scales, mins). Decode always runs one token, so nothing differs today. A verify kernel over R rows
  must either use explicit `__fmaf_rn` / `__fmul_rn` / `__fadd_rn` there or be checked byte-for-byte against R decode steps.
- Verify (G5): `mla_enqueue_rows` takes R ≤ 8 rows laid out contiguously (proj [R][6400], out_q8 [R][4608], sel
  [R][2048]). `gdn_enqueue_spec` / `gdn_commit` use eager replay with a per-layer stash `GdnState::spec`
  (`gdn_spec_bytes(8)` = 660 KB). The pipeline's projection and scratch buffers must become [R][...] for verify.
- RoPE convention (from the reference author): the engine default follows the publisher (frequencies and angles in
  f32, cos/sin rounded to bf16, the reference's `--rope hf32`). `iface.h` carries FP64 frequencies and the MLA block
  derives its values from them. No RoPE runs in this module's kernels.

## Fit with `core::IModel` (branch `core`, a11f4e3)

Not ported yet. The engine object already has the pieces:
- load: `Engine::init`
- `reset`
- `pos` (`Session::fed.size()`)
- prefill: `Session::prefill` (chunks of ≤ 2,048 where `g4_prefill_handles` accepts, tokens elsewhere)
- logits on the device: `Scr::logits`, 128,256 floats, stride = vocab
- step: graph launch

Points that need care for a recurrent model:
1. `ModelInfo::positional_rewind` must be false. A state at P < pos() exists only in a checkpoint: GDN S + conv
   ring = 2.1 MB per layer, 50.3 MB for 24 layers, plus the logits for PROMPT checkpoints. DECODE checkpoints are the
   same size; there is no smaller variant as Inkling has (conv only).
2. `generate()` with EMIT_STOP_UNFED: the recurrent state must not have been advanced by the unfed token. The
   decode loop samples first and feeds only accepted tokens, so this holds by construction.
3. Speculative verify needs the GDN stash and commit (`gdn_enqueue_spec` / `gdn_commit`); a rejected tail cannot
   be dropped positionally.
4. `prefill()` with image rows (`emb`): none for this model (`emb_dim = 0`).

## Shared-header pieces copied into this module

- `k_relayout` and `Loader` (staging reader) from `engine/model.cu` (anonymous namespace there), reduced to the
  identity row map and the formats Q4_K, Q5_0, Q6_K, BF16<-F32. Marked in `g4_model.cu`.
- Glue helpers in the style of `engine/kernels.cuh` (warp reductions, q8_1 store, router top-k, argmax), rewritten
  for E = 2560 (the originals are hard-wired to Inkling's 2304 / GT = 768).
- Reused unchanged by include: `engine/gguf.h`, `engine/mv.cuh`, `engine/model.h` (WQ, formats, plane_bytes, CK).
