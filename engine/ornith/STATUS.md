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


### 3. The whole token (one CUDA graph, 334 kernels with attention v1, 344 with v2) [M]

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
- exclusive, tg64 at depth 8192, attention v1 (then the default): **52.10 tok/s (19.19 ms)**; llama.cpp 44.46. The v1
  kernel's KV read costs ~5 ms per token at 8k (19.2 - 14.1), i.e. ~33 GB/s on 168 MB: far from bandwidth, but
  already ahead of llama.cpp here.
- attention v2 (`--att 2`), exclusive (`/data/orinfer-orn-out/att.log`): depth 0 **71.31 tok/s** (v1 71.36, same
  run), depth 8192 **62.57 tok/s** (v1 52.10). At depth 30,000, non-exclusive (`depth.log`): v1 30.70, v2 48.68 tok/s.
- `bench --both-att` crash: cause found [M by reading, fixed]. The bench sized the KV cache for depth + N + 16
  positions, and the second measurement (other kernel, same state) decodes N more tokens, writing K/V rows past the
  end of each layer's cache; whether that faulted depended on what lay behind the allocation. Now sized for
  depth + 2N + 16 (and --max-ctx below that is refused). Not a kernel-switch problem: capture/recapture is fine.
- needle test, 8,961-token prompt (README copies + "secret launch code 7341-ALPHA" in the middle): "The secret
  launch code mentioned in the document is **7341-ALPHA**. The document is mainly about how to build and install
  llama.cpp ... on different hardware backends" — correct.
- needle test, 29,022-token prompt (v1, `/data/orinfer-orn-out/n30.log`): "The secret launch code mentioned in the
  document is **7341-ALPHA**. The document is primarily a build guide for **llama.cpp** ... with various hardware
  backends (CPU, CUDA, Vulkan, Metal, etc.)" — correct (prompt 615 s token by token, decode 29.6 tok/s, GPU shared).

#### Attention v2 is the default (since 2decc14) [M]

FP64 comparison with `--att 2` (`job_s1.sh --att 2`, `job_400.sh --att 2`; analyses `/data/orinfer-orn-out/s1_att2/analyze.txt`,
`t400_att2/analyze.txt`), next to v1 (§3):

| Check | v2 | v1 | Bar |
|---|---|---|---|
| s1 forced vs FP64: l_out worst | 2.46e-2 (L37) | 2.38e-2 | <= 2.5e-2: met (both) |
| s1 forced vs llama.cpp steps: l_out worst | 2.47e-2 | 2.47e-2 | met (both, narrowly) |
| s1 forced vs FP64: logits KLD | **4.78e-3** (max 7.5e-2), top-1 23/23 | 1.33e-3 | <= 1e-3: miss (both) |
| s1 forced, `--out-f32` | KLD 9.3e-4, top-1 23/23 | 1.02e-3 | met (v2) / missed narrowly (v1) |
| 400 forced vs FP64: logits | **KLD 6.96e-4** (max 2.0e-2), top-1 99.00 %, NLL +0.45 % | 6.8e-4, 99.50 %, +0.39 % | <= 1e-3: met (both) |
| 400 forced: per-layer l_out | > 2.5e-2 from layer 27 (worst 3.44e-2, L32) | from layer 30 (3.36e-2) | miss (both) |
| 400 forced, `--out-f32` | KLD 4.0e-4 | 4.6e-4 | |
| 400 free vs FP64 | KLD 1.01e-2, top-1 **98.50 %**, NLL -0.50 % | 1.20e-2, 97.50 % | top-1 >= 98.5 %: met exactly (v2), missed (v1); llama.cpp 97.25 % |
| determinism (graph x2, graph vs eager, dumps on/off; s1 and 400) | bit-identical | bit-identical | met |

Why the s1 KLD and the late per-layer errors move [M]: the kernels themselves agree to rounding. Layer 3 (first
attention layer, identical inputs in both runs) of the 400-token run: v2 vs v1 attention output rel. 2.2e-7 per token
(max 3.7e-7). By layer 7 the inputs already differ by ~1e-2 rel.: q8_1 rounding of the activations turns 1e-7
differences into different rounding decisions, so which way the noise falls on a given row is chance. On 400 tokens
the logits KLD is the same (6.96e-4 vs 6.8e-4); the 23-token s1 mean is dominated by one row (max 7.5e-2). With f32
output projections (less q8_1 rounding) v2 is as good or better (s1 9.3e-4, 400 4.0e-4).

Speed, exclusive (`tools/orn/job_depth2.sh A|B`, logs `/data/orinfer-orn-out/depth2_A.log`, `depth2_B.log`):

| tg (exclusive) | v2 (default) | v1 | llama.cpp |
|---|---|---|---|
| depth 0, tg128 | **71.26 / 71.13 tok/s** (14.03 / 14.06 ms) | 71.40 | 46.35 |
| depth 8192, tg64, real fill | **62.63** (15.97 ms) | 52.55 (fast) | 44.46 |
| depth 8192, tg64, `--fast-depth` | 62.64 / 63.21 | 52.55 / 52.63 | |
| depth 30000, tg64, `--fast-depth` | **49.18** (20.33 ms) | 31.05 (32.20 ms) | 39.42 (at 32k) |

`--fast-depth` (position set without running the prompt) is validated by the 8k pair: 62.64 vs 62.63 with a real
8,192-token fill. `--both-att` (kernel switch and recapture in one process, after the cache-size fix): v2 -> v1 and
v1 -> v2 at 8k both run and give the same numbers as separate processes: the crash is fixed.
Since UPDATE 6 of locks/README.txt the job waits for memory (`wait-free 44`) between its model loads.

4-bit bundle with v2 (port 8093): `/data/orinfer-orn-out/bundles/93313b1-q4/` (README there). Its HTTP test
(`tools/orn/http_test.sh <bundle>/ornserve.json`, log `/data/orinfer-orn-out/http93.log`) was queued at the end of this
session: read that log before handing the bundle over.

4-bit regression of the FP8-capable binary (`tools/orn/job_regress.sh`, `/data/orinfer-orn-out/regress.log`) [M]: s1
logits bit-identical to the previous binary with `--att 1` and with `--att 2`.

## 7. FP8 files (in progress)

Formats: `/data/orinfer-fp8/FORMATS.md`. Two files will be loaded by the same binary:
- native (bit-exact): F8_E4M3 code bytes + `<base>.weight_scale_blk` F32 [1, rows] (KV `orinfer.fp8.block_rows` 1,
  `block_cols` 0) for routed experts, shared expert, attention q/k/v/o; BF16 elsewhere;
- llama.cpp's (`convert_hf_to_gguf.py --fp8-as-q8`): Q8_0 where the publisher has FP8, BF16 elsewhere.

Done (2decc14):
- Loader: format per tensor from the GGUF type: F8_E4M3 -> `F_F8` planes (codes [rows][K] as in the file, scale F32
  [rows]; NaN codes refused; scale tensors placed as F32 vectors and hashed by `deqcheck`), Q8_0 -> mv.cuh planes,
  BF16 copied, BF16 vectors widened to F32; KV check for per-row scales. `engine/gguf.h` knows type 43, `engine/model.h`
  `F_F8`. The 4-bit file loads and decodes bit-identically (above).
- Decode kernels for both files (`orn_f8k.cuh` on the shared `fp8.cuh`, copied unchanged from g4-decode 65ddf14):
  native file: f32 activations everywhere (norm f32 output -> BF16 / FP8 tensor-core matvecs with exact weights;
  embedding and head BF16; output projections with residual epilogue; fused gate+up of the 9 slots; down over the 9
  slots in slot order); llama.cpp file: Q8_0 attention / experts on mv.cuh's FQ8 with q8_1 activations (as llama.cpp's
  MMVQ), BF16 GDN projections / ssm_out / embedding / head through the f32 kernels. Warps per block untuned
  (NW 8, down 4). Not yet run: the files do not exist yet.
- Tools: `fp8_pubcheck.py hash` (every tensor `deqcheck` lists against the publisher's safetensors: FP8 = e4m3 * bf16
  scale with one f32 rounding, BF16 as is, with the converter's rearrangements; candidate roundings for 1 + w and
  -exp(A_log) named), `fp8_pubcheck.py stats` (GGUF values vs publisher: exact for the native file, requantization
  error for Q8_0), `deq_hash.py` (F8_E4M3 * scale), `ref_fp8.py` (the FP64 reference unchanged, FP8 tensors
  dequantized as above). Name mapping checked against the shards present so far (only not-yet-downloaded layers
  unmapped). Full checkpoint downloaded (sha256 all OK): all 753 tensor names map. Transform check on the 4-bit file's
  unquantized F32 tensors (`/data/orinfer-orn-out/pubcheck_q4f32.txt`) [M]: all norms equal 1 + w (f32 add), conv taps,
  dt_bias, routers, shared gates, ssm_norm exact; ssm_a (-exp(A_log), computed by the converter) 943/960 values exact,
  17 differ by 1 ulp (exp implementation): judge ssm_a with `stats` (1 ulp), not the hash.
- Job scripts: `job_s1.sh` / `job_400.sh` / analyses take `REF=<FP64 dir>` and `TAG=<suffix>` for the FP8 files.
- Memory [I]: native file trunk arena ~34 GiB (experts 32.2 GB FP8, GDN 2.0 GB, head + embedding 2.0 GB, attention
  0.27 GB, shared 0.13 GB) + KV 0.67 GB at ctx 32768 + 0.5 GB staging during load: declare 42 GB until measured.
  `deqcheck` also loads the MTP block (BF16 experts, ~1.6 GB more).

## Next (in the coordinator's order)

1. FP8, when the files exist: `deqcheck` + `fp8_pubcheck.py hash` (native) / `deq_hash.py` + `stats` (Q8_0); FP64
   reference on the native file (`ref_fp8.py run`, s1 and 400 tokens) and on the Q8_0 file (`ornith_ref.py`
   directly); `job_s1.sh` / `job_400.sh` with `--model`; gen / HTTP en + ru; decode timing, `orn bytes`, nsys budget,
   VmHWM; tune NW; bundles on 8097 (native) and 8099 (Q8_0). Expected bytes per token [I]: ~4.5 GB -> ~32–35 tok/s.
2. Chunked prefill from the GigaChat4 module (`g4_prefill.cuh` and `g4_pf_*.cuh` at g4-decode head) + own GQA chunk
   attention (model: orinfer-main prefill.cuh), for all three files; split independence byte for byte; vs llama.cpp
   693 / 925 / 917.
3. Prompt checkpoints; decode kernels: expert down (~120 GB/s), output projections (133), router (75); q8_1 accuracy
   items (per-layer misses from layer 27-30, s1 logits KLD).
