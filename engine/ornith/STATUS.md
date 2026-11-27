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
  the 40 trunk routers; the MTP block's is checked by `deqcheck`). Norms, conv taps, dt_bias, ssm_a, ssm_norm, the shared-expert gate vector
  stay F32.
- Concatenated projections (one matvec per layer and input): GDN qkv | z | beta | alpha (1 segment where qkv is Q4_K,
  2 where it is Q6_K); attention q+gate | k | v (1 segment where v is Q4_K, 2 where it is Q6_K).
- Bytes per decoded token (`orn bytes`, `/data/orinfer-orn-out/bytes.txt`): 1,933.7 MB with the BF16 router
  (1,975.7 MB with the router as F32, = DESIGN §1.1's 1,975.7 MB); GDN projections 626.8, head 417.2, experts
  gate+up 377.5, experts down 232.0, attention projections 155.0, shared experts 76.5, router 41.9, small GDN 6.2,
  norms 0.7. State: 129.8 MB per token (GDN S read + write, conv ring); KV 20,480 B per cached position.
- Dequantization hash check against gguf-py: see stage 3 job (`job_s1.sh`).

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

### Where the work stopped (session ended by the usage limit)

Verified [M]: stage 1 except the hash check (loader works on all 40 trunk layers in the unit tests; bytes per token
above), stage 2 (all 40 layers + head, table above), the HTTP profile's prompt rendering (8/8 recorded text cases of
`/data/orinfer-ornith-ref/chat` render identically, `tools/orn/serve/check_render.py`).

NOT run yet (no full-model slot was admitted in ~2 h of queueing; the job was cancelled, nothing of this branch runs
on the box):
- stage 1 hash check: `orn deqcheck` vs `/data/orinfer-orn-out/deq_gguf.txt` (gguf-py side DONE, 753 tensors);
- stage 3: `GPU_RUN_GB=24 /data/locks/gpu-run model bash tools/orn/job_s1.sh`, then
  `bash tools/orn/analyze_s1.sh > /data/orinfer-orn-out/s1/analyze.txt` (deqcheck, s1 forced to FP64 / to
  llama.cpp steps, free, determinism, --out-f32); then `tools/orn/job_400.sh` + `analyze_400.sh` (FP64 reference on
  400 tokens is DONE: `/data/orinfer-orn-out/ref400`, rope f64, topk + l_out + logits);
- stage 4/5: `tools/orn/job_gen.sh` (gen en/ru, reasoning on/off, serve_smoke.py), then `tools/orn/http_test.sh`
  (server via `tools/orn/serve/run_server.py --config tools/orn/serve/ornserve.json`, port 8092);
- stage 6: `tools/orn/bench_var.sh 128 "" "" "" "--out-f32" "--att 2"` under `gpu-run bench`, `prof_dec.sh`;
  llama.cpp baseline already measured by the ornith branch: tg128 46.35 tok/s (`orinfer-ornith-ref/bench/d0_f16.md`).

`orn` binary has never run end to end: `run`/`gen`/`serve` are written (adapted from g4.cu / g4_serve.cuh) and
compile, but are unverified. `gen` takes `--think` for reasoning on (default off, as `g4 gen`); `serve` reports
`add_bos false` and the tokenizer's EOG ids. The HTTP server needs no change of its own: `run_server.py` registers the
`ornith` profile (`tools/orn/serve/ornith.py`: publisher's template, `enable_thinking` switch, Qwen3-XML tool calls,
stop id 248046) before running server.py; a permanent integration would add `import ornith` to `profiles.get()`.
