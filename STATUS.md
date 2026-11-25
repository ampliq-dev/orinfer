# STATUS — orinfer-scratch (from-scratch track)

Updated 2026-11-26, leg 5 (front end done; NVFP4 file, few-row graphs and prefill tuning not started).
Branch `scratch`, local commits only.

**Branch `vision` (worktree `/data/orinfer-vision`): image input added, see the next section.** Everything
below it is the scratch track's text-only status, unchanged except the build note.

## Vision (image input) — branch `vision`

Tags: **[M]** measured on this box, **[I]** inferred. Reference files: `/data/orinfer-vision-ref/`
(test images in `img/`, reference runs in `verify/`, `server/`, `chat_*`, FP64 rows in `nat/`).

### How to run

    M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
    # one image (or several: repeat --image; all go before the text, each its own message block)
    ./build/orinfer $M gen --image photo.jpg -p "Describe this image."
    ./build/orinfer $M gen --image a.png --image b.jpg -p "Compare these two images." --n 512
    # cap the image size (tokens); a full-size photo costs ~4,000 tokens otherwise
    ./build/orinfer $M gen --image big.jpg --image-max-tokens 1024 -p "What is in this photo?"
    # chat: --image attaches to the first turn; a line "/image PATH" attaches an image to the next turn
    ./build/orinfer $M chat --image chart.png
    # llama.cpp's own encoder instead of the native one (bit-identical embeddings to llama-server)
    ./build/orinfer $M gen --image photo.jpg -p "..." --vision-encoder mtmd
    # encoder only (no language model load): timing, token count, embeddings dump
    ./build/orinfer $M encode --image photo.jpg --reps 3 [--vision-encoder mtmd] [--out emb.f32]

Each image prints its cost on stderr: `[image F: 3000x3002 px -> 63x64 grid = 4032 tokens, encode 2048 ms]`.
`--mmproj F` overrides the vision weights (default: `mmproj-Inkling-2-Mini-Q8_0.gguf` next to the model).
Formats: whatever stb_image decodes (PNG, JPEG, BMP, GIF, TGA, PSD, HDR, PNM); alpha is dropped.

### What the model sees (= llama.cpp beb9d49 with `--mmproj`)

- **Preprocessing** (llama.cpp `mtmd_image_preprocessor_inkling2v`, ported to `engine/vision.cpp`): no resize
  unless the image padded to the 40-pixel grid exceeds the cap (default 4,096 tokens = 6,553,600 px); then
  `calc_size_preserved_ratio` (aspect kept, floor to the grid) and a Pillow-compatible bicubic downscale
  (transcribed from `img_tool::resize_pillow`). Then pad right/bottom with raw −1, `(x − 127.5) / 127.5`, 20-px
  patches. One image token per 40 × 40 px: 640 × 320 → 128 tokens, 1000 × 600 → 375, 3000 × 3002 → 4,032.
  [M] The engine's resized pixels give llama.cpp bit-identical embeddings (`nat/earth_rs.png`).
- **Cap:** `--image-max-tokens N` = llama-server's `--image-max-tokens N` (same policy). The C++ API also
  takes a per-call cap.
- **Chat format:** every content part is its own message block, as llama-server renders it (template +
  `inkling_split_media` in `common/parsers/inkling.cpp`; the publisher's template emits the same):
  `<|message_user|><|content_image|>[N embedding rows]<|end_message|>` per image, then
  `<|message_user|><|content_text|>TEXT<|end_message|>`, then `<|message_model|>`.
  llama-server leaves that last `<|message_model|>` out of the prompt and the model generates it as its
  first token, so its `prompt_tokens` is ours − 1 and its ids are ours shifted by one [M].
- **Embedding inputs in the language model:** image rows are used raw, **without** `token_embd_norm`
  (`src/models/inkling2.cpp`: "do not normalize raw embeddings input"); positions are consecutive, all
  per-visit KV / conv / loop state is the same as for tokens.

### Design

- **Hook (prefill.cuh, 6 lines):** in the chunk path a token id < 0 means "input embedding row −1−id of
  `Pre::emb`"; `k_pf_glue_a` loads that row instead of the Q8_0 token row + RMSNorm. Everything after the
  embedding is unchanged, so chunking, the few-row path and the decode path work as before.
  `Engine::prefill(..., d_emb)` sets it; `Engine::prefill_seq(mm::Seq)` uploads the rows and calls it.
  Decode never sees images (generated tokens are ids).
- **`engine/mm.h`:** `mm::Seq` = token ids + embedding rows (header-only, no dependencies).
- **`engine/vision.{h,cpp}`:** decode, preprocessing, cap, chat format with image parts, both encoders.
- **`engine/vision_enc.{h,cu}` (native encoder, default):** the inkling2v tower on the GPU from the mmproj
  GGUF: f16 tensor-core GEMMs over the exactly decoded Q8_0 blocks (the prefill GEMM's tiling, with fused
  bias / GELU / layer-scale-residual epilogues), LayerNorm, 2D RoPE, a flash attention for head size 64
  (cp.async double buffering, f32 online softmax), 2 × 2 merge, projector. ~330 MB of weights, scratch
  ~600 MB at 4,096 tokens, grown on first use.
- **mtmd encoder (`--vision-encoder mtmd`):** llama.cpp's libmtmd in-process (unmodified, linked from
  `/data/llama.cpp/build/bin`), handed the tokenizer's vocab-only model.

**Encoder choice (measured):** libmtmd was built first and gives bit-identical embeddings, but it is slow
on big images: 7.08 s for a 4,032-token photo against 4.4 s of language-model prefill for the same
positions. The native tower does it in ~2.0 s and is *more* accurate (below), so it is the default; libmtmd
stays as the exact-parity option.

### Verified against llama.cpp [M]

`tools/vref/vref` (links libllama + libmtmd) dumps llama.cpp's image embeddings, the mixed prompt, greedy
continuation and logits; `tools/vision/verify.sh` runs it, the engine on those embeddings (hook alone) and
the engine end to end; `tools/vision/server_ref.sh` runs llama-server `--mmproj` on the same requests;
`tools/vision/chat_case.sh` the two-turn chat. 64 greedy tokens per case, effort 0.9.

| Case | Image tokens | Prompt | Hook (llama.cpp embeddings): greedy, KLD | E2E mtmd | E2E native | llama-server vs engine (mtmd) |
|---|---|---|---|---|---|---|
| shapes + text, 640×320 PNG | 128 | 154 | 64/64, 4.8e-4 | 64/64 | 64/64 | 53/63 (server vs vref: 53) |
| photo, 640×488 JPEG | 208 | 234 | 64/64, 3.1e-3 | 64/64 | 60/64 | 63/63 |
| terminal screenshot, 1000×600 PNG | 375 | 406 | 64/64, 1.3e-3 | 64/64 | 7/64 | 7/63 (server vs vref: 7) |
| two images (photo + chart) | 316 | 343 | 64/64, 2.3e-3 | 64/64 | 64/64 | 63/63 |
| Earth, 3000×3002 JPEG (resized) | 4,032 | 4,057 | 24/64, 2.0e-3 | 24/64 | 11/64 | 24/63 (server vs vref: 48) |
| chat: chart, then a follow-up | 108 | 136, then 193 | — | both answers whole (47, 51 tokens) | both answers whole | = (context 193 = server 192 + 1) |

- "E2E mtmd" prompts and embeddings are bit-identical to vref's (max |diff| 0). Every divergence seen is a
  near-tie: Earth step 24 llama.cpp log-probs −0.785 / −0.867; terminal step 7 −0.623 / −0.769, where
  llama-server and vref (both llama.cpp, different batching) split the same way. Native Earth step 11:
  llama.cpp −0.898 / −1.174 (its text: "the famous Blue Marble image of Earth" — same content).
- Functional check (effort 0.2, 600 tokens, `demo/`): asked to quote the terminal's error, both encoders
  answer `identifier "tile_k" is undefined`, `engine/vision.cu`, line 212 — exact.
- Logits along the shared prefix (hook): KLD 4.8e-4 … 3.1e-3, top-1 100 % (96 % on Earth's 25 rows), the
  same band as the text path's parity.
- Server divergences vs vref come from llama-server's own numerics (it feeds the last prompt token
  separately), not from the prompt: `prompt_tokens` match (+1) in all cases.

**Native encoder accuracy** (`tools/vision/cmp_emb.py`; FP64 = ninfer-all's `tools/reference/inkling2_vision.py`
over the same mmproj, run read-only):

| Image (tokens) | native vs FP64 | llama.cpp vs FP64 | native vs llama.cpp |
|---|---|---|---|
| shapes (128) | 0.23 % (worst row cos 0.99997) | 3.85 % | 3.85 % |
| terminal (375) | 0.33 % | 4.79 % | 4.81 % |
| Earth at cap 256 (240) | 0.46 % | 5.21 % | 5.23 % |
| Earth at cap 1024 (992) | 0.57 % (cos 0.9992) | 5.59 % (cos 0.884) | 5.58 % |
| Earth (4,032) | — (FP64 too large) | — | 8.66 % |
| photo JPEG (208) | 3.45 %* | 3.95 %* | 3.50 % |

\* the FP64 script decodes JPEG with Pillow, the engine and llama.cpp with stb_image: different pixels.
llama.cpp's error is its q8_1 activation rounding (ninfer-all measured the same 2.7–5 % class). So the native
embeddings differ from llama-server's by 3–9 % relative RMS while being ~10× closer to the exact tower;
greedy text then departs from llama-server's sooner (table above), always at near-ties seen so far.

### Speed [M] (exclusive lock, MAXN)

`tools/vision/bench_vision.sh` (one `gpu-run bench` batch per part; logs `bench_vision.log`, `bench_text.log`).

**Encode** (3 reps, warm; GPU, synchronous, incl. upload/download):

| Image | Tokens | native | mtmd (llama.cpp) | language-model prefill of that prompt (native encode, `gen --n 1`) |
|---|---|---|---|---|
| shapes 640×320 | 128 | **33 ms** | 57 ms (first call 141) | 152 positions in 0.38 s (fixed ~0.2 s overhead dominates) |
| photo 640×488 | 208 | **51 ms** | 97 ms | — |
| terminal 1000×600 | 375 | **90 ms** | 173 ms | 399 positions in 0.65 s = 613 tok/s |
| Earth 3000×3002 | 4,032 | **2.04 s** | 7.08 s | 4,056 positions in 4.40 s = 921 tok/s |
| Earth, `--image-max-tokens 1024` | 992 | **0.28 s** | — | ~1.2 s [I, from pp1024 877 tok/s] |

So the native encoder costs 9–14 % of the language-model prefill for small images and 46 % for a full-size
photo (llama.cpp's would be 160 %). The ViT's full attention over 16,129 patches is quadratic, so the cap is
the lever for big images: 1,024 tokens cut encode 7× and prefill ~4×. Decode after an image is unchanged
(36.2 tok/s on the 600-token demo, 34.0 after the 4,056-position prompt, as for text at that depth).

**Text only, A/B against the pre-vision build (a9ff163) in the same session:**

| Test | vision branch | a9ff163 |
|---|---|---|
| tg128 | 36.97 tok/s | 36.96 tok/s |
| pp256 | 596.2 tok/s | 595.8 tok/s |
| pp2048 | 952.4 tok/s | 957.3 tok/s (−0.5 %, within run-to-run noise seen before) |

`tools/check.sh` (O=/data/orinfer-vision-ref/check): S1 forced 2.029e-2 vs llama.cpp / 1.282e-2 vs FP64,
S2 KLD 1.732e-3, top-1 99.09 %, NLL +0.244 %, S3 greedy 8/8 — identical to the numbers below. Chunk path
S2 (1,100 tokens, chunks of 512): KLD 1.251e-3, top-1 99.00 %, NLL +0.155 %, greedy 8/8 — identical.

### Missing / next

- No per-image cache: a server re-rendering history must keep `vis::Image` rows itself (or re-encode).
- The encoder is not CUDA-graph captured and not overlapped with prefill (encode, then prefill, serially).
  Overlapping the encode of image k+1 with the prefill of earlier positions is possible [I], not done.
- Native attention is a straightforward FA2 (64 × 64 tiles, 4 warps); not profiled for its share of the
  2.04 s. The FP64 check stops at 992 tokens (numpy memory); at 4,032 only the llama.cpp comparison exists.
- `--raw` does not take images; no WebP (stb_image has none; llama.cpp needs ffmpeg for it).
- `tools/check.sh` still calls bare `flock -s` internally (pre-existing; run it under `gpu-run model`).

### For the serve merge

The server can call these directly (all in the `orinfer` binary today; `Engine` is in `engine/orinfer.cu`):

    #include "vision.h"   // vis::, pulls in mm.h
    vis::Options o;  o.max_tokens = 0;               // 0 = 4096; o.backend = vis::Backend::MTMD for parity
    vis::init(mmproj_path, o);                         // once, after fe::init(model)
    vis::Image img; std::string err;
    vis::encode_bytes(data, n, img, &err, /*per-call cap*/ 0);   // "these image bytes -> img.rows positions"
    // img.rows, img.grid_x/grid_y, img.src_w/src_h, img.encode_ms, img.emb ([rows][2304] f32, host)
    vis::tokens_for_size(w, h, cap);                   // cost of an image without encoding it
    mm::Seq q;                                         // a mixed prompt
    vis::append_user_turn(q, {{"", &img}, {"What is this?", nullptr}}, first_turn, system, effort, prefix_tok);
    eng.prefill_seq(q, pos, std::min(q.size(), ink::PF_TMAX), nullptr);   // instead of eng.prefill(toks, ...)
    pos += q.size();  // then the decode loop exactly as for text (s.pred / step())

- `vis::Part{text, image}`: an OpenAI `content` array maps 1:1 (`image_url` → decode the data URL or fetch,
  then `encode_bytes`; `text` → text part), in the request's order.
- `prefix_tok`: the previous turn's end-of-generation token when continuing a conversation in place (what
  `chat` does), −1 otherwise. A server that re-renders the whole history each request can build one
  `mm::Seq` from the messages: system/effort first, then per message its blocks; image rows must be
  re-encoded or cached by the caller (embeddings are deterministic for the same bytes and cap).
- `mm::Seq` can also be built by hand: `add_tokens(ids)`, `add_embeddings(rows, n)`.
- Not thread-safe: one encode at a time, on the caller's thread; the encode is synchronous on its own stream.

## How to run it by hand

Build on the Jetson: `cd /data/orinfer-scratch && flock -s /data/locks/gpu.lock make -j6`.
`build/orinfer` links libllama from `/data/llama.cpp/build/bin` for the tokenizer only (branch `vision`: also
libmtmd, used only with `--vision-encoder mtmd`, and stb_image from `/data/llama.cpp/vendor/stb`).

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
