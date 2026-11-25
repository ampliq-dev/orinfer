# STATUS — orinfer-scratch (from-scratch track)

Updated 2026-11-26, leg 5 (front end done; NVFP4 file, few-row graphs and prefill tuning not started).
Branch `scratch`, local commits only.

## How to run it by hand

Build on the Jetson: `cd /data/orinfer-scratch && flock -s /data/locks/gpu.lock make -j6`.
`build/orinfer` links libllama from `/data/llama.cpp/build/bin` for the tokenizer only.

    M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
    # one prompt, chat-formatted, greedy, streamed; prefill/decode tok/s printed at the end (stderr)
    ./build/orinfer $M gen -p "Give three tips for writing clear technical documentation."
    # sampling
    ./build/orinfer $M gen -p "Write a haiku about Jetson." --temp 0.8 --top-k 40 --top-p 0.95 --seed 7
    # interactive chat (one line per turn, empty line quits; state carries over between turns)
    ./build/orinfer $M chat --effort 0.2
    # raw text (no chat format), prompt from a file, print generated token ids
    ./build/orinfer $M gen --raw --prompt-file prompt.txt --n 64 --ids

Options:
- `--n` max new tokens (default 1024);
- `--ctx` context (default 8192);
- `--effort` the template's "Thinking effort level" (default 0.9);
- `--system TEXT`.

The model always streams its reasoning (`<|content_thinking|>…`) first, then
`<|message_model|><|content_text|>answer`. That output is shown as produced.

Prompts are prefilled in chunks of min(length, 2048), the measured best. Short prompts (<100 tokens)
show low prefill tok/s because of ~0.2 s fixed overhead: about 1,060 eagerly launched kernels per chunk.

**Greedy agreement with llama.cpp** (same text, `gen --raw` vs `lldump decode:`, 64 tokens; `/data/orinfer-scratch-ref/greedy/`):

| Prompt | Identical tokens | First divergence |
|---|---|---|
| chat-formatted question | 31 of 64 | near-tie: llama.cpp log-probs −0.868 vs −0.898 |
| English prose | 64 of 64 | — |
| Python code | 64 of 64 | — |

DESIGN.md §3.5 covers the decode design as built; this file covers the prefill design as built (below).

## What exists

| Path | What |
|---|---|
| `engine/mv.cuh` | decode matvec core: Q8_0 / Q4_K / Q5_0 plane layouts, q8_1 activations, dp4a |
| `engine/gguf.h`, `engine/model.{h,cu}` | GGUF reader, loader into one arena (O_DIRECT, GPU re-layout, no re-quantization) |
| `engine/kernels.cuh` | decode (1 token) kernels |
| `engine/prefill.cuh` | chunk path: f16 tensor-core GEMMs over dequantized GGUF tiles (dense + grouped experts), tensor-core flash attention with in-kernel relative bias, per-token glue, chunk short-convs, router, grouping, combine; skinny matvec kernels for 1–8 rows |
| `engine/orinfer.cu` | engine, CUDA-graph decode, `prefill()` / `prefill_chunk()`, CLI |
| `tools/check.sh`, `tools/cmp_s2.py` | correctness regression (decode path); free-running logits check |
| `tools/prof_budget.py`, `tools/prof_pp.py` | decode / prefill kernel budgets from nsys sqlite |

CLI:
- `run --tokens f.i32 [--n N] [--prefill C] [--gen G] [--logits out] [--dump dir] [--force lldumpdir]`.
  With `--prefill C`, the prompt goes through the chunk path in chunks of C. Then G greedy decode steps.
  `--logits` writes all prompt rows, then the decode rows.
- `bench --tg 128 [--depth D]`, `bench --pp N --chunk C [--depth D]`, `bench --rows R [--depth 256]`.
  Add `--lock /data/locks/gpu.lock` to hold the lock shared while loading/filling and exclusive only
  while timing.
- `ORINFER_SIMT_ATTN=1` uses the earlier SIMT chunk attention, for A/B.

## Verified (measured)

### Correctness

Decode path (unchanged from leg 3, re-run this leg):
- S1 forced per visit ≤ 2.03e-2 vs llama.cpp;
- S2 KLD 1.73e-3, top-1 99.09 %, NLL +0.24 %;
- S3 greedy 8/8;
- S5 KLD 1.83e-3, NLL +0.21 %, **top-1 98.30 %**.

Chunk (prefill) path:

| Check | Result |
|---|---|
| S1 forced, per visit vs FP64 arbiter | max rel. RMS **5.5e-4** (llama.cpp 2.16e-2, decode path 1.28e-2): f16 activations instead of q8_1 |
| S1 forced, vs llama.cpp / vs the engine's own single-token path | 2.11e-2 / 1.29e-2 (that is the q8_1 noise of the other two) |
| S2, 1,100 tokens, chunks of 512 (boundaries at 512, 1024; crosses the 1,024 window) | KLD 1.25e-3, top-1 99.00 %, NLL +0.155 % |
| S2 chunk 512 vs chunk 1024 | identical to 5 digits (chunk-invariant) |
| S3: prefill 1,100, then 8 greedy decode steps | tokens = llama.cpp's 8/8; decode-row logits vs all-single-token run: KLD ≤ 1.2e-3 per row, top-1 8/8 |
| S5, 3,000 tokens, chunks of 1,024 (SIMT attention) | KLD 1.52e-3, NLL +0.188 %, top-1 98.57 % |
| S5, chunks of 512 (tensor-core attention, final) | KLD 1.49e-3, NLL +0.119 %, **top-1 98.47 %** |
| Few-row path: S2 fed as 8-row calls (all weight products through the skinny kernels) | KLD 1.41e-3, top-1 99.00 %, NLL +0.091 %, greedy 8/8 |

S5 top-1 sits in a 98.30–98.57 % band across paths. It is not loosened. All low-margin cases seen so far
are near-ties (leg 3 analysis).

### Speed

Exclusive lock, random token ids, MAXN + jetson_clocks.

**Prefill:**

| Test | orinfer-scratch | ninfer-all port | llama.cpp |
|---|---|---|---|
| pp256 (chunk 256) | **580 tok/s** | 404 | 298 |
| pp1024 (chunk 1024) | **877 tok/s** | — | 238 |
| pp2048 (chunk 2048) | **940 tok/s** | 633 | 169 |
| pp256 @ depth 8192 | **573–584 tok/s** | — | 125 |

Chunk-size sweep for pp2048 (before the tensor-core attention): chunk 2048 655, chunk 1024 618, chunk 512
552 tok/s. **The biggest chunk wins.** At chunk 2048 every visit streams the expert banks once for 2,048
tokens.

**Budget, pp2048** (nsys, `tools/prof_pp.py`, 2,207 ms):
- expert GEMMs 1,165 ms (53 %; 12.5 TFLOP in 1.17 s = 10.7 TFLOP/s on f16 tensor cores; compute/dequant-bound);
- dense projection GEMMs ~390 ms (~13 TFLOP/s);
- attention 161 ms (7 %; was 1,089 ms with the SIMT kernel);
- per-token glue (router, glue_a/c, ctrl, qkv, combine, group) ~470 ms (21 %).

**Budget, pp256** (446 ms):
- expert GEMMs 308 ms (69 %). The 28 GB of expert weights a chunk reads stream at only ~92 GB/s, so this
  is the bound: latency/dequant per block, one k-tile in flight;
- dense GEMMs ~55 ms;
- attention 10 ms;
- glue ~60 ms.

**Budget, pp256 @ depth 8192** (438 ms):
- attention 43.6 ms (was 10 ms at depth 0: 8 full-attention visits over 8,448 keys);
- expert GEMMs 269 ms vs 308 ms at depth 0. Their cost depends on the routing (job count) and the routing
  differs at depth;
- the two effects cancel, which is why the total is flat. Checked with nsys: not a missing-depth bug.

**Decode (unchanged):** tg128 37.0 tok/s (27.0 ms), tg128 @ depth 8192 33.7 tok/s.

**Few-row decode** (`bench --rows R --depth 256`, logits for every row; chunk machinery + skinny kernels,
eager launches):

| Rows | orinfer ms/call | llama.cpp ms/call |
|---|---|---|
| 1 | 56.6 (the graph-captured decode path does 27.0) | 44.0 |
| 2 | 73.2 | 64.3 |
| 3 | 91.1 | — |
| 4 | 108.9 | 87.5 |
| 8 | 180.4 (the tensor-core GEMM path did 124.1) | 133.9 |

**Not competitive yet.** The 1-row figure against the 27 ms graph decode suggests the ~1,000 eagerly
launched kernels per call dominate *(inferred, not profiled)*.

**Expert union on real text** (llama.cpp routing of S2, 1,100 tokens × 48 visits, offline):

| Consecutive rows | Experts/visit, mean (p90) | Independent random tokens |
|---|---|---|
| 1 | 8 | 8 |
| 2 | 12.9 (15) | 15.5 |
| 3 | 16.9 (21) | 22.5 |
| 4 | 20.3 (25) | 29.1 |
| 8 | 30.9 (39) | 51.6 |

## Prefill design as built (deviations from DESIGN §4)

- **f16 tensor cores, not int8.** Weight tiles (128 rows × 64 k) are dequantized from the GGUF blocks into
  shared memory (bit-exact codes, f16 products) and multiplied by f16 activations (`mma.m16n8k16`, f32
  accumulate). No per-32-block scale epilogue, and no q8_1 activation noise: 20× closer to FP64 than q8_1.
- **Experts:** a deterministic device grouping (thread per expert, token order) builds a job list of
  ≤ 64 pairs. The grouped GEMMs gather their rows. gate_up applies SiTU in the epilogue. down writes
  per-(token, slot) rows, which a combine kernel sums in fixed slot order.
- **Attention:** FA2-style on the tensor cores, block = (head, 64 queries).
  - The relative bias for each query tile × key tile is G = R · table[d]ᵀ over the 127 distances the pair
    spans: one more small MMA, with R and the table split hi+lo (3 MMAs, ~f32 precision). Each score then
    gathers G[i][i−j].
  - Sink logit, causal and window masks are in-kernel. Key tiles outside the query tile's window are skipped.
- **SWA KV ring is 3,072** (= window + max chunk), so a chunk never overwrites keys its own queries still need.
- **Short convs:** each token reads earlier chunk tokens from the raw-input buffers and older ones from
  the 4-entry ring. `k_ring` writes the last 3 positions after all readers of that part have run.
- **Glue:** per-token, one 768-thread block per token, reusing the decode helpers. The loop controllers
  run as GEMMs (K=4608, K=64) plus a per-token elementwise/norm kernel.
- Prefill launches are eager (about 1,060 kernels per chunk). The graph is only used for decode.

## Next

1. **Few-row decode:**
   - Capture the chunk path per row count in CUDA graphs, with the chunk position read from device memory.
   - Profile the skinny kernels: per-row f32 FMAs plus per-row f16 loads; try half2 math.
   - Target: below llama.cpp's 64 / 88 / 134 ms at 2 / 4 / 8 rows.
2. **Expert GEMM:**
   - A `cp.async` multi-stage pipeline for the raw weight bytes (more bytes in flight → pp256).
   - BN = 128 for chunk 2048, to halve dequant per FLOP.
   - Or an int8 MMA path on the raw codes (no dequant).
3. Per-token glue at pp2048 (~470 ms): merge router + group, batch the glue over tokens.
4. **NVFP4-expert GGUF** (`Inkling-2-Mini-UD-IQ4_XS.gguf`): not started. It needs NVFP4, Q5_K, IQ4_XS, IQ4_NL
   and Q6_K in both paths.
   - Whether llama.cpp beb9d49 contains PR #32704 is **not established**: `git log` has no commit
     mentioning 32704 or NVFP4, but the history may be shallow or squashed. Run a sanity generation or
     perplexity first.
