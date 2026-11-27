# Ornith-1.5 decode module — status

Branch `ornith-decode` (worktree `/data/orinfer-orn`, off `g4-decode` 941c8c2). Outputs: `/data/orinfer-orn-out/`.
Spec: `docs/ornith-spec.md`, design: `DESIGN-ornith.md`, FP64 reference `tools/ref/ornith_ref.py` — all on branch
`ornith` (worktree `/data/orinfer-ornith`). Template: the GigaChat4 module `engine/gigachat4/` (branch `g4-decode`).
Tags: **[M]** measured on this box, **[I]** inferred.

## Files

| File | What |
|---|---|
| `orn_cfg.h` | model constants; contracts of the two mixers (GdnW/GdnState/GdnIO as in `iface.h` of the GigaChat4 module; AttW/AttState/AttIO) |
| `orn_model.{h,cu}` | loader: GGUF -> one arena (relayout, staging reader, planner and dequantization hash copied from `g4_model.cu`; Ornith tensor map) |
| `gdn.cuh` | Gated DeltaNet block: copy of the GigaChat4 `gdn.cuh` with two changes (below) |
| `attn.cuh` | gated GQA attention, decode: q/k RMSNorm, partial NEOX RoPE (FP64 angles), f16 KV cache, split-K over positions, deterministic merge, sigmoid output gate |
| `orn_kernels.cuh` | embedding, RMSNorm finish, concatenated projection, output projection + residual, router (softmax top-8 + shared gate), experts, head, argmax |
| `orn.cu` | program `orn` (`run`, `bench`, `gen`, `serve`, `tok`, `deqcheck`, `bytes`) |
| `orn_serve.cuh` | session, `gen`, `serve` (JSON-lines protocol of the GigaChat4 binary) |
| `orn_front.{h,cpp}` | native tokenizer (`engine/tok`, branch `tokenizer` 10cc32e, copied in unchanged), chat prompt, host sampler |
| `orntest.cu` | per-sub-block unit tests against the FP64 unit dumps (one layer loaded) |
| `orn_tok.cpp` | host-only token tool |
| `Makefile` | `make -f engine/ornith/Makefile` from the repo root -> `build/orn/` |
| `../../tools/orn/` | `deq_hash.py` (gguf-py side of the hash check), `cmp_dump.py` (per-layer / router / logits comparison), job scripts, `bench.sh`, `prof_dec.sh` + `prof_budget.py`, `serve/` (HTTP server profile) |

## State

(filled below as stages are verified)

### 1. Loader [M]

- Every tensor the text model needs is placed (753 tensors; `deqcheck` loads all 41 blocks incl. the MTP block and
  fails on any unplaced tensor). Quantized blocks are moved into mv.cuh planes unchanged; the router (`ffn_gate_inp`,
  F32 in the file) is stored as BF16 after an exactness check of every value (the load refuses otherwise; it passes for
  all 41). Norms, conv taps, dt_bias, ssm_a, ssm_norm, the shared-expert gate vector
  stay F32.
- Concatenated projections (one matvec per layer and input): GDN qkv | z | beta | alpha (1 segment where qkv is Q4_K,
  2 where it is Q6_K); attention q+gate | k | v (1 segment where v is Q4_K, 2 where it is Q6_K).
- Bytes per decoded token (`orn bytes`, `/data/orinfer-orn-out/bytes.txt`): 1,933.7 MB with the BF16 router
  (1,975.7 MB with the router as F32, = DESIGN §1.1's 1,975.7 MB); GDN projections 626.8, head 417.2, experts
  gate+up 377.5, experts down 232.0, attention projections 155.0, shared experts 76.5, router 41.9, small GDN 6.2,
  norms 0.7. State: 129.8 MB per token (GDN S read + write, conv ring); KV 20,480 B per cached position.
- Dequantization hash check against gguf-py (`orn deqcheck` vs `tools/orn/deq_hash.py`): **all 753 tensors
  bit-identical** (0 differing hashes; arena 20.172 GiB for 20.212 GiB of file tensors). All 41 routers (incl. MTP) are
  exactly bf16.

### 2. Pipeline stage by stage on single layers (orntest vs FP64 unit dumps `ref64/s1`, 23 tokens, all 40 layers) [M]

Each stage is fed the reference's own input. Worst rel. RMS over the 40 layers (layer in brackets); bar from
DESIGN-ornith O2 where it gives one.

| Stage | GDN layers | attention layers |
|---|---|---|
| embedding (Q4_K row) | 0 (bit-exact) | |
| attn_norm / ffn_norm (RMSNorm, f32) | 7.6e-8 / 7.6e-8 | 7.3e-8 / 6.7e-8 |
| concatenated projection (q8_1 activation) | qkv 6.6e-3, z 4.8e-3, beta 2.5e-3, alpha 5.7e-3 | q 1.1e-2, gate 2.5e-3, k 1.4e-2, v 1.7e-2 (all layer 3) |
| mixer block, fed the reference projection, token by token, f32 out | **1.9e-7** (bar ≤ 1e-6: met) | 2.8e-4 (f16 K/V cache) |
| output projection, q8_1 activation | 1.9e-2 (33) | 1.3e-2 (23) |
| output projection, f32 activation (`k_mv_res_f32`) | 3.5e-7 | 2.7e-7 |
| router logits / top-8 weights / shared gate | 4.8e-8 / 1.7e-7 / 1.6e-7 | 4.9e-8 / 1.8e-7 / 1.3e-7 |
| own top-8 = reference top-8 | 920 / 920 tokens x layers | |
| routed + shared experts (q8_1 activations twice) | 1.2e-2 (25) | 1.2e-2 (23) |
| l_out, everything from the reference input | 5.4e-3 | 4.1e-3 |
| output norm / logits (head) | 5.9e-8 / 2.7e-3; top-1 23/23; KLD 5.0e-5 | |

The GDN block is the GigaChat4 kernel with exactly two changes (orn_cfg.h / gdn.cuh header):
1. key head of value head h is `h & 15` (the GGUF's tiled value-head order; GigaChat4 `h >> 1`), and therefore the
   block owning the ring entries of key head kh's q/k channels is block kh (h < 16), not block 2kh;
2. output gate `rms(o) * norm * SiLU(z)` (GigaChat4 `* sigmoid(z) * 2`).
Widths, state layout `[32][128][128]`, conv ring `[4][8192]`, projection layout (12,352), conv, norms, decay and the
q8_1 4,096-vector output are unchanged; the model width (2,048) only changes the projection's K and `ssm_out`'s rows,
which are outside the block. It could not be used unchanged with different constants (the pairing and the gate are
code, not constants), so it is copied with the arithmetic kept bit for bit.

The attention block (`attn.cuh`) is new: per-head q/k RMSNorm over 256, NEOX RoPE on dims 0..63 with angles formed in
FP64 from the integer position (exact to float rounding at any position; spec §6.1), K/V rows in an f16 cache,
query head h reads KV head h / 8, split-K over positions with a deterministic merge, sigmoid output gate. The rope
position is a separate device scalar (`rpos`, = cache index for text). Two kernel variants (`--att 1|2`): v1 (16
splits per KV head, one warp per query head, ticket merge) and v2 (64 splits, a warp computes all 8 query heads of
its KV head per position, separate merge kernel) for depth; both give identical errors in the unit test.


### 3. The whole token (one CUDA graph, 334 kernels) [M]

Jobs `tools/orn/job_s1.sh`, `job_400.sh`; analyses `analyze_s1.sh` -> `/data/orinfer-orn-out/s1/analyze.txt`,
`analyze_400.sh` -> `.../t400/analyze.txt`. Bars: DESIGN-ornith O2 (per-layer l_out <= 2.5e-2 forced, vs llama.cpp and
vs FP64; logits KLD <= 1e-3); free-running bars of DESIGN §8 (KLD <= 3e-3 or 2x llama.cpp's own noise, top-1 >= 98.5 %).
Engine VmHWM 21.6 GB (22.7 GB at 400 tokens with dumps).

| Check | Result | Bar |
|---|---|---|
| s1 (23 tok), routing forced to FP64, rope f64: per-layer l_out | worst 2.38e-2 (L37); attn_out/ffn_out boundaries up to 3.2e-2 (small vectors, relative to themselves) | <= 2.5e-2: **met (l_out)** |
| s1, forced to llama.cpp decode steps, vs llama.cpp | l_out worst 2.47e-2 (L37); layer 0 attn_out 4.6e-6 (same q8_1 arithmetic) | **met (narrowly)** |
| s1 logits vs FP64, forced | KLD 1.33e-3 (max 6.5e-3), top-1 22/23, NLL +0.31 % | <= 1e-3: **miss** |
| — same with `--out-f32` (f32-activation output projections) | KLD 1.02e-3, top-1 23/23, NLL +0.06 % | **miss (narrow)** |
| s1 logits vs llama.cpp steps, forced to its routing | KLD 1.84e-3, top-1 21/23 | (llama.cpp's own forced-vs-FP64: 2.9e-3) |
| s1 free vs FP64 | KLD 2.36e-2, top-1 21/23; router 85.2 % (L1-5 96.5 %), 66 of 136 mismatches at gap < 1e-2 | llama.cpp free vs FP64 on the same rows: KLD 3.65e-2, top-1 20/23 |
| 400 tok (text, = llama.cpp s2 rows 0..399), forced vs FP64: logits | **KLD 6.8e-4** (max 3.4e-2), top-1 99.50 %, NLL +0.39 % | <= 1e-3: **met** |
| — per-layer l_out | <= 2.5e-2 up to layer 29; 2.56e-2 (L30) ... 3.36e-2 (L32) from L30 on | <= 2.5e-2: **miss from layer 30 on** |
| — `--out-f32` | KLD 4.6e-4, top-1 99.25 %, NLL +0.29 % | |
| 400 tok free vs FP64 | KLD 1.20e-2 (max 0.48), top-1 97.50 %, NLL +0.71 %; router 61.4 % (L1-5 84.6 %) | llama.cpp on the same rows: KLD 1.15e-2, top-1 97.25 %, NLL -0.35 %: same band; top-1 >= 98.5 % missed by both |
| determinism: graph x2, graph vs eager, eager with/without dumps | bit-identical logits | **met** |

Error source [I]: the FP64 reference uses the engine's exact dequantized weights, so the error is the q8_1 rounding of
matvec inputs (projections, output projections, expert gate/up and down) plus the f16 KV cache; f32 output
projections remove about a third of the logits KLD. The per-layer misses start where the residual norm drops
(|h| 0.28 -> 0.11 at layer 31 on s1), which inflates relative errors. Accuracy work on q8_1 activations is deferred
until speed is in place.

### 4. gen [M] (`/data/orinfer-orn-out/job_gen.log`)

`orn gen -p TEXT [--think] [--system S] [-n N] [--temp T --top-k K --top-p P --min-p M --seed S] [--raw] [--ctx C]`.
The prompt is the publisher's template (reasoning off by default in `gen`, `--think` = the template's default
`<think>\n`); stop at any EOG id of the vocabulary (<|im_end|> 248046, <|endoftext|> 248044, ...).
English (sky, reasoning off): correct two sentences. Russian (sky, reasoning off): correct two sentences in Russian.
English, reasoning on (train 14:35 -> 17:10): reasoning, `</think>`, "2 hours and 35 minutes." (= llama.cpp's
recorded answer). Russian with system prompt, reasoning on: sane reasoning (cut at 512 tokens by a parser bug since
fixed: `--think -n 900` took "-n" as the flag's value; inherited from g4.cu). Sampled haiku: fine.

### 5. serve [M] (`tools/orn/serve_smoke.py`, same log)

JSON-lines protocol as the GigaChat4 binary: ready (model ornith, eog ids, add_bos false), tokenize (= llama.cpp's ids
for the s1 prompt), greedy turn, second turn reusing 75 live positions, sampled Russian turn, reasoning turn, cancel
(76 tokens), detokenize, status, reset, quit. One fault found and fixed: after `bye` the process did not exit (main
thread blocked in exit); it now calls `_exit(0)` after bye / EOF.
HTTP: `tools/orn/serve/` — `ornith.py` (profile: publisher's template copied as `Ornith-1.5.jinja`, enable_thinking
switch, Qwen3-XML tool calls, stop id 248046, model-card sampling defaults 0.6/0.95/20), `run_server.py` (registers the
profile, then runs the unchanged server.py), `ornserve.json` (port 8092), `check_render.py` (8/8 recorded text cases
render identically to llama-server's prompts). End-to-end HTTP test (`tools/orn/http_test.sh`, log `/data/orinfer-orn-out/http.log`) [M]: en / ru correct,
reasoning on -> `reasoning_content` + `content` ("2 hours and 35 minutes."), reasoning off, streaming, multi-turn
("Your name is Anna."), tool call (`get_weather {"city": "Paris"}`, finish_reason tool_calls) and the tool-result turn
("cloudy, 14°C"), image part -> 400 `unsupported_content` and the server keeps serving. Through the server: decode
~64 tok/s, prompt ~84 tok/s (token by token). Engine VmHWM 21.6 GB at ctx 32768.
Bundle for the comparison run: `/data/orinfer-orn-out/bundles/3ebb8f2/` (README there; `tools/orn/make_bundle.sh`).
What the server needs for a permanent integration: `profiles.get()` must import `ornith` (as it imports gigachat4).

### 6. Speed

llama.cpp baseline (ornith branch, `/data/orinfer-ornith-ref/bench/`): tg128 46.35 tok/s at depth 0, 44.46 at 8k,
39.42 at 32k. Engine [M] (`tools/orn/job_bench.sh` under `gpu-run bench`, log `/data/orinfer-orn-out/job_bench.log`): **tg128 at
depth 0: 70.06 / 71.18 / 71.20 tok/s (14.0–14.3 ms)** = 1.53x llama.cpp; design estimate 68–71 (DESIGN §1.3).
(gen/serve showed ~31 tok/s while another model process shared the GPU.)

nsys budget (`/data/orinfer-orn-out/prof/d0.budget.txt`, 16 tokens): wall 14.10 ms, GPU busy 14.09, gaps 0.007 ms,
334 kernels. GB/s from file bytes [I]:

| Kernel | ms/token | calls | µs each | GB/s |
|---|---|---|---|---|
| k_mv_seg, GDN projections | 2.856 | 30 | 95.2 | ~171 |
| k_ffn_gu (8 routed + shared) | 2.693 | 40 | 67.3 | ~158 |
| k_head (Q6_K 248,320 rows) | 2.338 | 1 | 2338 | ~178 |
| k_mv_res (output projections, q8_1) | 1.418 | 40 | 35.5 | ~133 |
| k_ffn_dn Q6_K / Q4_K | 1.231 / 0.898 | 20 / 20 | 61.5 / 44.9 | ~126 / ~118 |
| k_gdn | 0.955 | 30 | 31.8 | (state) |
| k_mv_seg, attention projections | 0.638 | 10 | 63.8 | ~172 |
| k_router | 0.557 | 40 | 13.9 | ~75 |
| k_norm | 0.225 | 81 | 2.8 | |
| k_att / k_att_pre | 0.201 / 0.059 | 10 / 10 | 20.1 / 5.9 | |
| k_argmax, k_embed | 0.022 | | | |

Candidates: expert down (2.1 ms at ~120 GB/s), output projections (1.4 ms at 133), router (0.56 ms at 75), k_att's
single-block merge (20 µs at tiny depth). Depth not measured yet (llama.cpp: 44.46 at 8k, 39.42 at 32k).

Depth [M] (`tools/orn/job_depth_bench.sh`, `job_depth.sh`; logs `/data/orinfer-orn-out/depthb.log`, `depth.log`):
- exclusive, tg64 at depth 8192, attention v1 (default): **52.10 tok/s (19.19 ms)**; llama.cpp 44.46. The v1
  kernel's KV read costs ~5 ms per token at 8k (19.2 - 14.1), i.e. ~33 GB/s on 168 MB: far from bandwidth, but
  already ahead of llama.cpp here.
- attention v2 (`--att 2`), exclusive (`/data/orinfer-orn-out/att.log`): depth 0 **71.31 tok/s** (v1 71.36, same
  run), depth 8192 **62.57 tok/s** (v1 52.10). At depth 30,000, non-exclusive (`depth.log`): v1 30.70, v2 48.68 tok/s
  (llama.cpp exclusive at 32k: 39.42). v2 is the kernel to use at depth; it is NOT the default yet because its
  full-model logits have not been compared (unit test: same error as v1). Next: rerun `job_s1.sh` with `--att 2`,
  check bit-identical determinism and the same FP64 numbers, then make v2 the default.
- `bench --both-att` (switching kernels in one process and recapturing) crashes with an illegal memory access on the
  second measurement in some orders (v2 -> v1 at 8k; v1 -> v2 at 8k printed nothing; v1 -> v2 at 30k worked). Only
  this bench switch is affected; separate processes per kernel are fine. Not investigated.
- needle test, 8,961-token prompt (README copies + "secret launch code 7341-ALPHA" in the middle): "The secret
  launch code mentioned in the document is **7341-ALPHA**. The document is mainly about how to build and install
  llama.cpp ... on different hardware backends" — correct.
- needle test at ~30k: the first prompt came out at 33,264 tokens (> ctx 32,768, refused); `job_needle30k.sh`
  (29,000-token target) was queued (`/data/orinfer-orn-out/n30.log`); result not read yet.

## Next (in the coordinator's order)

1. FP8 (`/data/orinfer-fp8/FORMATS.md`): loader chooses the format per tensor (E4M3 + per-row BF16 scale in the
   native GGUF; llama.cpp's `--fp8-as-q8` Q8_0 file via mv.cuh's FQ8), arena / ctx for ~37 GiB (declare ~40 GB),
   deq_hash.py and ornith_ref.py on the FP8 file; the FP8 / BF16 matvec header comes from the GigaChat4 module
   (do not write one). Expected bytes per token [I, from shapes]: GDN projections BF16 2.02 GB, head BF16 1.02 GB,
   routed experts FP8 1.01 GB, attention FP8 0.27 GB, shared FP8 0.13 GB, router 0.04 GB: ~4.5 GB + 0.13 GB state
   -> ~29–31 ms at 150–160 GB/s, ~32–35 tok/s.
2. Chunked prefill from `g4-prefill` (43e350c) + own GQA chunk attention (model: orinfer-main prefill.cuh), for both
   files; split independence byte for byte; vs llama.cpp 693 / 925 / 917.
3. Decode kernels: expert down (~120 GB/s), output projections (133), router (75); attention v2 default; prompt
   checkpoints; q8_1 accuracy items (per-layer misses from layer 30, s1 logits KLD 1.3e-3).
