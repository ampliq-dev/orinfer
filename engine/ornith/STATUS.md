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
| `orn.cu` | program `orn` (`run`, `runs`, `bench`, `gen`, `serve`, `ckcheck`, `tok`, `deqcheck`, `bytes`) |
| `orn_serve.cuh` | session (prompt path: chunk path / token path, prompt checkpoints, canonical prefix), `gen`, `serve` (JSON-lines protocol of the GigaChat4 binary) |
| `orn_prefill.cuh` | chunk path (prefill): buffers, row norms, embedding, router / top-8 / grouping, layer loop (§8) |
| `orn_pf_gemm.cuh` | f16 tensor-core weight GEMMs, copy of the GigaChat4 `g4_pf_gemm.cuh` (Q4_K, Q6_K, Q8_0, BF16, FP8 per-row scale) |
| `orn_pf_gdn.cuh` | GDN over a chunk, copy of the GigaChat4 `g4_pf_gdn.cuh` with the two Ornith changes |
| `orn_pf_attn.cuh` | gated GQA attention over a chunk: q/k/v rows + tensor-core flash attention (new) |
| `orn_check.cuh` | `orn ckcheck`: restored-from-checkpoint runs vs fresh runs |
| `ornpf.cu` | chunk-path unit tests on single layers (`layer`, `lout`, `split`, `bench`) |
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

## 7. FP8 files

### 7a. Native FP8 file: running and verified [M]

`/data/models/ornith-1.5-35b-a3b-fp8-gguf/Ornith-1.5-35B-A3B-FP8-native.gguf` (38.58 GB). One model hold
(`job_pf.sh tools/orn/pf_fp8.txt /data/orinfer-orn-out/nat --model ... --max-ctx 16384`, log `nat/job.log`; analysis
`tools/orn/analyze_fp8.sh` -> `nat/analyze.txt`). FP64 reference on the file's values: `tools/orn/ref_fp8.py`
(`/data/orinfer-orn-out/refnat/s1`, `t400`, rope f64).

| Check | Result | Bar |
|---|---|---|
| dequantization hashes, engine arena vs gguf-py (`deq_hash.py`, E4M3 x row scale), trunk + globals | 1,013 tensors (incl. the scale tensors), **0 differ** | bit-identical: met |
| engine values vs the publisher's safetensors (`fp8_pubcheck.py hash`, `nat/pubhash.txt`) | 983 / 1,013 tensors hash-equal; the 30 others are the `ssm_a` vectors (-exp(A_log), computed by the converter): `stats` 76 of 960 values differ, rel. RMS <= 8.5e-8 (last-bit exp differences, as on the 4-bit file) | met (ssm_a to 1 ulp) |
| s1, token path, forced to FP64: per-layer | l_out worst 3.5e-4, ffn_out 1.1e-3, mixer 8.8e-4 | <= 2.5e-2: met (70x margin) |
| s1 logits, forced | **KLD 1.2e-7** (max 1.4e-6), top-1 23/23 | <= 1e-3: met (8,000x) |
| s1 free vs FP64 | KLD 7.8e-4 (max 1.7e-2), top-1 23/23, router 99.35 % (6 mismatches, largest reference gap 2.5e-2) | 4-bit: 1.0e-2 |
| 400 tokens, token path, forced: per-layer / logits | l_out worst 5.0e-4; **KLD 3.3e-8**, top-1 100 %, router 100 % | met (wide) |
| determinism: graph x2, graph vs eager, dumps on / off; FFN down slots + sum vs slots in sequence | bit-identical logits | met |
| chunk path (FP8 + BF16 tiles), s1 forced: l_out worst 1.36e-3, logits KLD 2.4e-6; 400 forced: l_out 1.38e-3, KLD 6.8e-7 | | met (the chunk path has f16 activations, the token path f32 here) |
| chunk split independence: s1 23 vs 5,7,11 (all-row logits); 400 one chunk vs 37,35 (tail logits); `ornpf split` layers 2 and 3 (400 rows) | byte-identical | met |
| greedy 32 after a 400-token prompt: chunk path vs token path | identical | met |
| checkpoints (`ckcheck`, 3,577 tokens, 5 cases) | state, logits, 16 greedy tokens bit-identical | met |
| gen en (sky), ru (rivers, system prompt), en reasoning on (train: 2 h 35 min), 8,969-token needle | correct, fluent; needle 7341-ALPHA | |
| memory | VmHWM 37.1 GB (ctx 16384, decode), 38.8 GB with the 400-row host logits buffer and checkpoints | |

Decode in this hold (shared GPU, not a timing): 26.3 tok/s; prompt 1,530 tok/s on 8,969 tokens. Bundle:
`/data/orinfer-orn-out/bundles/b7d0701-nat` (port 8097, declare 41 GB).
Chunk-path note: rows of routed experts whose BF16 scale is subnormal (dead rows, scale down to 1.8e-40) become 0 in the
f16 weight tiles (their values are below the f16 range anyway); the decode path multiplies the F32 scale in f32 and keeps
them.

### 7a'. Native FP8 speed [M]

Exclusive (`gpu-run bench`, jetson_clocks), `tools/orn/job_fp8bench.sh` (logs `nat/bench1.log`, `nat/bench2.log`),
nsys budget inside the token graph (`tools/orn/prof_dec.sh`, `/data/orinfer-orn-out/prof/nat_*.budget.txt`).
Bytes per token (`orn bytes`): 4,495 MB (4-bit file: 1,934 MB).

| | decode tg128 | pp256 | pp1024 | pp2048 | pp512 @ 8k | pp512 @ 32k (fast depth) |
|---|---|---|---|---|---|---|
| b7d0701 (bundle b7d0701-nat): gate/up 1 tile, down slots + sum | 27.04 tok/s (36.99 ms) | 989 | 1,492 | 1,648 | 1,086 | 919 |
| same binary, down slots in sequence | 29.69 (33.68 ms) | | | | | |
| 07fe7f3: gate/up 2 tiles per block, down in sequence | 31.73 tok/s (31.52 ms) | 990 | 1,491 | 1,650 | 1,086 | 919 |
| 678359c: warp-streaming gate/up, down, output projections (`ws/bench.log`) | **35.14 tok/s (28.46 ms)**; same process with `--f8-block` 31.72, back 35.00 | 989 | 1,489 | 1,658 | 1,085 | 918 |

07fe7f3's s1 logits are bit-identical to the verified b7d0701 binary (`nat/bench2.log`). The chunk path is as fast as
on the 4-bit file (weight tiles are dequantized to f16 either way).

nsys budget of b7d0701 with the down in sequence (34.1 ms/token, 344 kernels; GB/s from code bytes):

| kernel | ms/token | us each | GB/s |
|---|---|---|---|
| GDN projections, BF16 `k_mv_bf16` (12,352 x 2,048) | 8.93 | 298 | ~170 |
| expert gate/up `k_ffn_gu_f8` (9 slots) | 8.55 | 214 | ~88 (102 registers + 304-byte stack) |
| head, BF16 (248,320 x 2,048) | 5.70 | 5,698 | ~178 |
| output projections `k_out_w` (BF16 GDN / F8 attention) | 4.07 | 102 | ~143 |
| expert down `k_ffn_dn_f8` (9 slots in sequence) | 3.61 | 90 | ~104 |
| attention projections `k_mv_f8` | 1.21 | 121 | ~156 |
| k_gdn / router / norms / attention | 0.96 / 0.57 / 0.21 / 0.27 | | |

Kernel variants on synthetic banks of the real shapes (`ornpf f8bench`, build slot, not exclusive; bits vs the
current kernel): gate/up `k_ffn_gu_f8t<NW, tiles, min blocks>`: <8,1,1> 169 us, **<8,2,1> 153 us** (same bits, in use),
<8,2,2> 181, <4,2,2> 130 (different split-K: different bits), <16,*> 259-323; current 219. Down: in sequence 73 us;
slots + sum <4,1> 171, <4,2> 128, <4,4> 110 (same bits); <2,2> 83, <1,4> 77 (different bits). The GigaChat4 finding
(parallel slots faster) does not carry over at K = 512: a slot is 8 KB per block and the per-block overhead dominates.

Remaining gap [I]: gate/up (~153 us, ~123 GB/s) and down (~90 us) still stream well below ~170 GB/s; at 170 GB/s they and
the output projections would save ~3.5 ms (-> ~36 tok/s). The block function (fp8.cuh mv_block_f8) loads all of a
warp's weights, then computes, then reduces across warps through shared memory: no overlap of loads and math inside a
block, and few blocks per SM. Next: a pipelined variant (prefetch of the next k-units while the current ones are
multiplied) for gate/up and down, then the output projections.

#### Warp-streaming FP8 / BF16 kernels (678359c) [M]

`orn_f8k.cuh` namespace `ws` + `k_ffn_gu_ws`, `k_ffn_dn_ws`, `k_out_ws` (in use), `k_ffn_gu_ws2`, `k_mv_ws` (not in
use). Same arithmetic as `fp8.cuh`'s block functions, different layout: the block function splits K over NW warps
("chains": warp c takes k-units c, c + NW, ... ascending, one mma accumulator) and sums the chains through shared
memory in chain order. Here one warp computes all NW chains of a 16-row tile itself, chain after chain (one live
accumulator; each finished chain is folded into the row sums at once, in chain order: column 0 + 1 of the C fragment
on lane t4 = 0, BF16 also column 2 from lane t4 = 1 by a shuffle), so rows are bit-identical without a shared-memory
reduction or a `__syncthreads` per tile. Each warp runs its tiles as one stream of 128-byte k-units with D units in
flight across tile boundaries; the activation fragments (the same `split_h2` / `split_b2` calls) are built once per
block in shared memory while the first loads are in flight. `--f8-block` / `ORN_F8_BLOCK=1` selects the block kernels
(A/B, regression); `bench --ab-f8` times both in one process.

Standalone (`ornpf f8bench`, exclusive, synthetic banks of the real shapes, `ws_bench2.log`; read-only kernel in the
same run 171 GB/s), all variants checked bit-identical against the block kernels:

| kernel | block kernel | warp-streaming (in use) | registers / residency | other configurations |
|---|---|---|---|---|
| gate/up (18.9 MB) | `k_ffn_gu_f8t<8,2,1>` 153.8 us (198 regs + 384 B stack) | `k_ffn_gu_ws<6,2,1,3>` **110.6 us, 171 GB/s** | 96, 3 x 6 warps / SM | 18-24 warps / SM all 110.5-112.8; 12 warps / SM 196 |
| down (9.4 MB) | `k_ffn_dn_f8<4>` 70.6 | `k_ffn_dn_ws<8,1,1>` **58.8, 161** | 106, 1 x 8 | 58.8-64.9 over W 2-16, D 1-4 |
| out F8 (8.4 MB) | `k_out_w` 58.2 | `k_out_ws<F8,4,4,2>` **51.4, 163** | 158, 2 x 4 | 51.4-54.0 |
| out BF16 (16.8 MB) | `k_out_w` 113.8 | `k_out_ws<BF16,8,8,1>` **101.0, 166** | 210, 1 x 8 | 101-113 |
| GDN projections BF16 (50.6 MB), attention F8, head | `k_mv_bf16` / `k_mv_f8` | `k_mv_ws` (contiguous or interleaved tiles): 0-10 % slower than the block kernels (shared GPU) | | not used: the plain block kernels already reach 170-178 GB/s |

What mattered: resident warps per SM (in-flight bytes), not the prefetch depth; D = 4 with 8 chains fully unrolled
made ptxas hoist far more loads (up to 255 registers) without gain.

Verification (`ws/chk.log`, one load of the native file): s1 logits with the new kernels (graph and eager) and with
`--f8-block` are bit-identical to the verified binary (`nat/g1.logits`); 400-token token path all-row logits and the
32 generated tokens after it bit-identical (`nat/t400_tok.*`); chunk path + 32 generated tokens bit-identical
(`nat/t400_free.tail`). Rows of a multi-token call stay bit-identical to a one-token call: the block functions are
unchanged and the new kernels give the same bits as them.

nsys budget after (`prof/ws_nat.budget.txt`, 28.54 ms/token, 344 kernels, gaps 0.07 ms):

| kernel | before (ms/token) | after | us each | GB/s |
|---|---|---|---|---|
| GDN projections `k_mv_bf16` | 8.93 | 8.93 | 298 | 170 |
| head BF16 | 5.70 | 5.70 | 5,705 | 178 |
| expert gate/up | 8.55 | **4.46** | 111.6 | 169 |
| output projections BF16 (30) / F8 (10) | 4.07 | **3.16 / 0.57** | 105 / 57 | 159 / 148 |
| expert down | 3.61 | **2.44** | 60.9 | 154 |
| attention projections `k_mv_f8` | 1.21 | 1.20 | 120 | 157 |
| k_gdn / router / norms / attention | 0.96 / 0.57 / 0.21 / 0.27 | 0.96 / 0.55 / 0.22 / 0.27 | | |

Weights stream at ~166 GB/s on average now (4,495 MB in ~27 ms of weight kernels); what is left in streaming is
~1 ms (output projections and down to ~175 GB/s); the rest is the head (screen, item 4 of Next) and the fixed work.

### 7b. llama.cpp's Q8_0 file

Brought up only at unit level (owner's priority: native first): `ornpf layer` on layers 0 / 3 vs the FP64 unit dumps of
this file (`refq8/s1`): mixer fed the reference projection 8.6e-8 (GDN) / 2.4e-4 (attention), l_out 1.9e-4 / 1.5e-4;
`ornpf split` layers 2 / 3: byte-identical. gguf-py hashes `q8/deq_gguf.txt` (733 tensors); FP64 s1 reference
`refq8/s1`; its 400-token reference was stopped at layer 22 and the full-model hold was cancelled.

### 7c. Preparation (earlier)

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

## 8. Chunked prefill (orn_prefill.cuh) [M]

Entry `Engine::prefill(d_toks, T, want_logits)` (orn.cu): T <= 2,048 tokens at the current position, any depth
(`prefill_handles`: 1 <= T <= 2048, pos + T <= max_ctx); state as T decode steps leave it (GDN S + ring, KV rows),
logits of the last row through the decode head kernels, pos and rpos += T. Scratch 416 MB, allocated on the first call
(never inside a capture; `Session` allocates it at start). Per layer: row RMSNorm -> f16 rows -> concatenated
projection GEMMs (per segment, weight tiles dequantized to f16 from the file's format) -> GDN chunk kernels (records,
gdn_core scan, output with SiLU gate) | attention (q/k/v rows into Q and the cache; flash attention, block = 16 tokens
x the 8 query heads of one KV head, key tiles of 32 at absolute positions, f16 Q / P, f32 accumulate) -> output
projection GEMM -> residual + RMSNorm (one row per block, explicit rounding) -> router (bf16 x f32 rows, explicit fma
chain) + shared gate, top-8 softmax, grouping, grouped gate|up GEMM (SwiGLU), shared gate|up, grouped down, shared
down -> slot-order combine + residual + next norm. Everything the chunk path accepts goes through it (Session).

### Unit level (`ornpf`, one layer loaded, `build` slot)

FP64 unit dumps s1 (23 tokens), one chunk, routing forced (`ornpf layer`):

| Stage | layer 0 (GDN) | layer 1 (GDN) | layer 3 (attention) |
|---|---|---|---|
| projections (f16 GEMM) | qkv 1.1e-4, z 1.4e-4, beta 4.6e-5, alpha 1.0e-4 | 1.5e-4 / 1.5e-4 / 1.0e-4 / 1.7e-4 | q 2.1e-4, gate 7.7e-5, k 2.6e-4, v 2.7e-4 |
| mixer, own projection | 9.2e-5 | 3.1e-4 | 4.0e-4 |
| mixer, fed the reference projection | **1.1e-7** | **1.3e-7** | **2.3e-4** (decode kernel: 2.8e-4, f16 cache) |
| attn_out / attn_residual | 2.0e-4 / 1.7e-4 | 3.0e-4 / 1.2e-4 | 3.8e-4 / 1.1e-4 |
| ffn_norm / router logits / top-8 weights | 2.2e-4 / 9.0e-5 / 1.6e-4 | 1.8e-4 / 5.1e-5 / 1.4e-4 | 1.9e-4 / 7.8e-5 / 1.5e-4 |
| ffn_out / l_out | 3.7e-4 / 1.9e-4 | 3.5e-4 / 1.3e-4 | 4.0e-4 / 1.4e-4 |

(decode path, same test: projections 2.5e-3 – 1.7e-2, ffn_out 1.2e-2, l_out 4–5e-3: q8_1 activations.)
400-token reference (`ornpf lout`, l_in = FP64 l_out of the layer before): l_out 1.7e-4 (layer 7), 2.9e-4 (39),
1.4e-4 (30).

Split independence (`ornpf split`, free routing, l_out rows and the layer state byte for byte; splits: 1s, 1 + rest,
3s, 4s, 5,7,11 then 13s, 37 then 35s, 13 then 97s, 301s, 733s, rest - 1 + 1): **0 values / bytes differ in every case**
for layer 3 and 1 on s1 (23 rows), layers 7 and 2 on 400 rows at position 0, layer 7 on 1,500 rows at position 8,191
(fill 8,191), layer 3 on 700 rows at 32,767 (fill 32,767), layer 5 (GDN) on 1,100 rows at 3,001.

### Full model, 4-bit file (`tools/orn/job_pf.sh` + `pf_s1.txt`, `orn runs`, one load; analysis `analyze_pf.sh` -> `/data/orinfer-orn-out/pf/analyze.txt`)

| Check | Result | Bar |
|---|---|---|
| s1, one chunk, routing forced to FP64: per-layer | l_out worst 7.2e-4 (L37); mixer 8.4e-4, attn_out 8.9e-4 | <= 2.5e-2: **met** (token path 2.46e-2) |
| s1 logits vs FP64 (head of every row) | **KLD 5.1e-5** (max 1.6e-4), top-1 23/23, NLL -0.01 % | <= 1e-3: **met** (token path 4.8e-3) |
| 400 tokens, one chunk, forced: per-layer l_out | worst 1.13e-3 (L32) | <= 2.5e-2: **met** (token path missed from L27) |
| 400 logits vs FP64 | **KLD 1.65e-5** (max 3.6e-4), top-1 99.25 %, NLL -0.01 % | <= 1e-3: **met** (token path 7.0e-4) |
| split independence, all-row logits: s1 23 vs 5,7,11; 400 vs 37,35... vs 400 chunks of 1 | **byte-identical** | met |
| split independence, last prompt row + 32 greedy steps: 400 (one chunk vs 13,97...); 3,577 tokens (2048 + 1529 vs 301s, 733s, 37 + 2048s, 1001 + 1000s) | **byte-identical** | met |
| greedy continuation after the prompt, chunk vs token path: 400 tokens (32 steps), 3,577 tokens (32 steps) | **identical** | met |
| chunk vs token path, 400 free all-row logits | KLD 1.2e-2 (the token path's q8_1 noise; token path vs FP64 free: 1.0e-2) | |
| 8,969-token needle prompt (chat) through `gen` | "The secret launch code ... is **7341-ALPHA**. The document is mainly about how to build and configure llama.cpp ... with various hardware backends" — correct; prompt 5.94 s = 1,510 tok/s (shared GPU) | |
| memory | VmHWM 21.55 GB (ctx 4096, scratch 0.42 GB), 23.2 GB with the 400-row host logits buffer | |

Bug found on the way: `orn runs` captured the graph for a run while the position was still at the previous run's end,
so the capture's warm-up token read forced ids beyond their array (illegal address); `run_one` resets first now.

### Speed (exclusive, `tools/orn/job_pfbench.sh`, `orn bench --pp`, log `/data/orinfer-orn-out/pf/bench1.log`)

One chunk, eager launches, median of 3, text tokens (p3k cycled):

| | engine | llama.cpp | ratio |
|---|---|---|---|
| pp256 | **917.2 tok/s** (279 ms) | 693.3 | 1.32x |
| pp1024 | **1,459.4** (702 ms) | 925.5 | 1.58x |
| pp2048 | **1,633.8** (1,254 ms) | 916.6 | 1.78x |
| pp512 @ 8,192 (fast depth) | **1,064.5** (481 ms) | 859.9 | 1.24x |
| pp512 @ 32,768 (fast depth) | **903.3** (567 ms) | 738.2 | 1.22x |

Fast depth (position set, cache rows zero) does the same work as a real fill (attention reads all keys; no
data-dependent skipping); a real-fill timing is still to be run. Per-layer unit timings (`ornpf bench`, shared GPU):
GDN layer 8.2 / 18.7 / 33.0 ms at 256 / 1,024 / 2,048 rows, attention layer 7.3 / 15.9 / 28.2 ms; attention at 512 rows
14.3 ms at depth 8,192 and 26.5 ms at 32,768 (QK + PV ~16.8 TFLOP/s).

## 9. Prompt checkpoints (orn_serve.cuh, as in the GigaChat4 module) [M]

A prompt starts from the live state (exact extension, canonical) or the longest valid checkpoint that is a prefix of
it; the rest goes through the chunk path (chunks of <= 2,048, ending at multiples of `--ckpt-every`). Checkpoint = GDN S
+ ring of the 30 GDN layers (66.8 MB) + tokens (+ logits at prompt ends); the KV cache is positional, so a checkpoint
is valid while the live tokens start with its tokens; restore = copy back + pos / rpos. Canonical prefix: a token fed
by the decode graph ends it (chunk rows and token rows differ), so reuse never depends on request history. `serve`:
`--ckpts 4` (4 end-of-prompt + 4 interval), `--ckpt-every 1024`; `source` cold | live | prompt_ckpt in the protocol,
`status.checkpoints`, cancel polled between chunks. No chunk alignment (split independence above).

`orn ckcheck` on 3,577 tokens (A = 2,401, D = 1,500 + 40 other tokens; `job1a.log`): B after A + 24 generated (restored
2,401), A again (2,401), B again with its own checkpoint stale (2,401), D (interval checkpoint 1,024), turn 2 = A + its
answer + new tail vs cold (2,401): **state (S, ring, KV rows), logits and 16 greedy tokens bit-identical in all 5
cases**. VmHWM 22.5 GB with 8 checkpoints and the chunk scratch.

Load / stream ordering (900cd88): `load_model` ends with a device synchronisation (its vector copies are device-to-device `cudaMemcpy` that do not block the host), as do `Engine::init` (legacy-stream memsets), the chunk scratch and the checkpoint allocation; the engine stream is non-blocking. 4-bit s1 logits after the change: token path bit-identical to 2decc14, chunk path bit-identical to 54cd6bd.

## 10. Scoring (`orn score`) [M: smoke test only]

`orn score --list FILE --out DIR [--doc-max 8192]` (or `orn bench ... --score FILE --score-out DIR` on the bench's
load): per token the log-probability of the actual next token and whether it is the argmax, prompt rows through the
chunk path from a fresh context per document (chunks of 2,048, documents of at most 8,192 tokens), head applied to the
final rows with the chunk path's arithmetic (RMSNorm x out_norm -> f16 rows -> head GEMM over its weight tiles, f32
logits, 256 rows at a time), reduced on the GPU (`k_score`: first max = lowest id on ties, log-sum-exp in f32 per
thread, double across warps). Outputs `<cat>.lp` (float32), `<cat>.hit` (uint8), `summary.txt`;
`tools/orn/score_cmp.py A B` gives the paired difference with a naive and a 256-token batch-means standard error.
Smoke test on the native file (text400 + p3k, 3,975 tokens): NLL 1.327, top-1 72.4 %, 4.4 s.

## Next (in the coordinator's order)

1. Native FP8 decode: 35.1 tok/s at 678359c (warp-streaming kernels, above); fresh bundle (test port 8105). Left: overlap
   of the fixed work with weight streaming; screened BF16 head (5.7 ms, at ~178 GB/s, so only a screen can shorten
   it). The read ceiling is ~178-180 GB/s (rdbench sweep, /data/orinfer-g4a/tools/g4/).
2. 4-bit decode: expert down (k_ffn_dn, 9 slots per block in sequence, ~120 GB/s), output projections k_mv_res (133),
   router (75); GPU sampling in gen / serve (server ~59-64 tok/s vs 71 in the bench). Keep the 4-bit logits bit-identical.
3. Real-fill prefill timing at 8k / 32k on both files (`orn bench --pp 512@8192 --fill 2048`), decode at 8k / 30k on FP8.
4. Fresh bundles when numbers move (4-bit 8093, native 8097).
5. Q8_0 file: full-model hold only if it costs one hold (references: refq8/s1 done, t400 to rerun).
