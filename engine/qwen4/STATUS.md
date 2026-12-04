# Qwen4-35B-A3B (qwen4exp) module — status

File: `/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` (unsloth UD-Q4_K_XL, two
splits; split 2 holds only the PLE table `per_layer_token_embd.weight`, 11.5 GB IQ4_NL).
Build: `make -f engine/qwen4/Makefile -j6` -> `build/q4/q4` (STB = llama.cpp vendor/stb, default /data/ref-qwen4-llama/vendor/stb).

## Done

- Loader (split 1 into the arena, 22.4 GiB; PLE table stays in the file, mmap + page cache, host gathers 16 rows per
  token into pinned memory read by the GPU), tokenizer (`qwen4` pre-tokenizer), chat front.
- Decode, one token per call, one CUDA graph per token: hyper-connections (hc norm / W_di / W_up mix, combine),
  PLE at layer 1, GDN (sigmoid gate), attention with the indexer cache (raw + pooled keys), MoE, hc head.
- QSA block selection (`q4_qsa.cuh`): dense while a position sees <= 512 complete blocks (up to position 2050), then
  per-head relu-sum block scores, radix k-th select, top 512 blocks + the open tail block; token and chunk paths.
- Chunk prefill (`q4_prefill.cuh`, tensor-core GEMMs, Q5_K tile, K = 8192 / 256 compiled), selection bitmaps per row.
- Verify rows (R = 1..4): weight-streaming kernels templated on R (tile loaded once, R dot products), GDN state
  snapshots, `commit(n)` restores the rejected tail; one graph per R.
- MTP (blk.40, Q5_K): draft rows chained through the MTP residual, catch-up rows for accepted positions, prompt rows
  through the chunk path. Draft head: Q6_K output rows of the 65,536 best-ranked tokens (`--dh-rank`, Ornith ranking,
  same vocabulary). Gate `q4_spec.h`: costs measured at start, EMA acceptance per chain position, D = argmax
  E[tokens] / time; every 8th plain step probes the draft head so the estimate keeps moving. Sampling lossless
  (point-mass drafts, accept with p(d), resample from the residual).

## Accuracy (24-token prompt, FP64 reference `tools/q4/qwen4_ref.py`)

| | top-1 vs FP64 | KL(top-64) median / max |
|---|---|---|
| engine decode | 22 / 24 | 0.010 / 0.12 |
| llama.cpp (same file) | 23 / 24 | 0.015 / 0.11 |

- Decode drift comes from the q8_1 activations of the matvecs. The W_up matvec of the hc mix (K = 256) had to
  take f32 activations: with q8_1 the mixed vector of layer 0 was off by 1 % (emulated exactly in numpy).
- Chunk prefill (f16 activations): residual within 1e-3 of FP64 up to layer 24; last-row argmax = reference.
- Compare tools: `tools/q4/q4cmp.py` (per-layer dumps), `tools/q4/klcmp.py` + `tools/q4/llprobs.py` (logits).

## llama.cpp reference (same file, `-ngl 99 -fa on -c 32768`, PLE on CPU, lazy mmap; greedy, 256 tokens)

| prompt | mode | pp t/s | tg t/s | acceptance |
|---|---|---|---|---|
| 1024 | plain | 663 | 31.4 | |
| 1024 | MTP n-max 1 | 645 | 43.1 | 78 % |
| 1024 | MTP n-max 2 | 641 | 39.9 | 51 % |
| 8192 | plain | 709 | 30.9 | |

llama.cpp MTP output is not identical to its plain output (diverges after 12 / 71 tokens).

## Engine speed (MAXN + jetson_clocks, exclusive GPU, `q4 bench` / `q4 spec`)

| | value |
|---|---|
| decode tg (graph 21.7-21.9 ms, 3.06 GB of weights per token) | 45.3-45.6 t/s |
| decode at depth 8192 | 42.5 t/s |
| prefill pp1024 / pp2048 / pp8192 | 1155 / 1251 / 1153 t/s |
| verify R = 2 / 3 / 4 (depth 1024) | 27.2 / 31.4 / 34.4 ms + commit 0.82 (1.29x / 1.47x / 1.61x a step; was 1.44x / 1.80x / 2.15x) |
| MTP draft (65,536-row head / full head), catch-up, GDN commit | 0.82 / 2.86, 0.46, 0.8-0.9 ms |
| PLE gather (page cache warm) | 0.06-0.25 ms per token |

Speculation after the cheaper verify rows (cf5839c, seed 7): prose T=0/0.7/1.0 auto 57.8/44.2/39.9 (plain 44.5/40.4/38.0),
code 61.6/60.7/54.3 (plain 44.7/43.9/39.9). Before (cb6f4f1): 1024-token prompt, 256 tokens (`spec --check`; greedy output byte-identical to plain):

| T | plain t/s | auto t/s | acceptance |
|---|---|---|---|
| 0 | 44.1 | 52.2 | 74.7 % (D = 1 every round) |
| 0.7 | 40.0-41.5 | 42.0-44.0 | 60-66 %, gate mixes plain and D = 1 |
| 1.0 | 37.8-38.5 | 37.6-38.2 | 24-44 %, gate stays plain |

Sampled decoding (ff3edd8): a device pre-filter (row max, histogram, candidates down to the bin of the k-th largest)
replaces the 1 MB per row host copy and scan; candidate lists byte-identical to the host sampler (Q4_SMP_CHECK=1).
prose T=0.7/1.0 plain 40.4/38.0 -> 43.3/43.3, auto 44.2/39.9 -> 47.9/45.4; code auto 60.7/54.3 -> 61.5/57.0.
Code prompt, greedy: plain 44.6, D = 1 full head 54.7 (92 %), 65,536-row head 57.3 (89 %), D = 2 53.2, D = 3 42.2.
The kernels between the big matvecs run below the bandwidth ceiling (hc and combine ~122-132 GB/s, experts ~138 GB/s,
nsys); graph gaps negligible.

## Accuracy at 2600 positions (FP64 reference, prompt `l2600`)

Token path, top-1 vs FP64: 1930 / 2051 rows (94.1 %) in the dense part, 538 / 549 (98.0 %) beyond position 2050 (QSA
rows); every miss is inside the reference top-5, mostly at margins < 0.2. Chunk path (2048 + 552), last row: KL
8.4e-5, same argmax. The 2600-token greedy continuation equals llama.cpp (16 / 16).

## Server (port 8105)

`q4 serve` (`q4_serve.cuh`): the JSON-lines engine protocol of the Ornith module (generate / tokenize / detokenize /
status / reset / cancel / quit), `--ctx N` (<= 262144), `--spec none|off|auto`, `--dh-rank F` (draft head, 65,536 rows).
Per request `speculation`: `off` = plain steps, `auto` = MTP rounds with the gate (prior restored per request); greedy
output identical in both. Sampling: temperature / top_k / top_p / seed (host sampler); min_p, penalties, logit_bias
ignored. A prompt that strictly extends the live sequence continues it, otherwise reset + chunk prefill (no checkpoints).
HTTP: the gigachat4-serve server with the `qwen4` profile (`tools/q4/serve/`: qwen4.py, Qwen4.jinja, run_server.py,
q4serve.json; reasoning efforts off / low / high / xhigh). Bundle: `bash tools/q4/make_bundle.sh` ->
`/data/orinfer-qwen4-out/bundles/<rev>-q4/`; start `python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json`
(model ~26-28 GB resident).

Speed (bundle 952c603-q4, ctx 32768, speed harness cells.py: token-id prompts, 256 tokens greedy, ignore_eos, stream):

| prompt | mode | ttft s | pp t/s | tg t/s |
|---|---|---|---|---|
| 1024 | off | 0.93-0.98 | 1046-1104 | 45.2-45.5 |
| 1024 | auto | 0.96 | 1070 | 52.3-52.4 (acceptance ~75 %) |
| 8192 | off | 7.57 | 1083 | 43.1 |
| 8192 | auto | 7.59 | 1081 | 47.1 (acceptance ~70 %) |

Checks over HTTP: English and Russian chat answers sensible; greedy auto == off (300 tokens, identical text); a client
disconnect cancels the generation (engine reason cancel, next request served).

## Long context (65,536 and 256,000 positions)

Context limit 262,144 positions (`qsa::MAX_SEL_CTX`). The QSA selection keeps the block scores of a row in shared memory
up to 32,768 blocks (131,072 positions) and the rest in a per-row global slot (`qsa::ovf()`, allocated only when
`max_ctx` needs it: 126 KB per chunk row at 257,024, 258 MB); the chunk path's block bitmaps are sized for 262,144.
Cache state grows ~28 KB per position (7.1 GB at 255,040). Up to 131,072 positions the arithmetic is unchanged.

Planted fact ("the access code for the blue vault is 7319-KESTREL" at position 19,490 / 76,490 of a 65,000 / 255,000
token prompt from the speed prompts, question at the end; `/data/orinfer-qwen4-out/depth`): greedy answer `7319-KESTREL`
at both lengths (engine `run --prefill 2048`); llama.cpp (same file, ignore_eos) gives the same 8 answer tokens at both lengths (it then continues instead of <|im_end|>).

Depth fixes (b601917, all outputs bit-identical: prompt + 32 decode logits at 8k and 65k equal to 1e7c3a1's):
block scores with a transposed butterfly (same pair sums as warp_sum, 9 instead of 40 shuffles per head for 8 blocks);
token-path scores over 64 CTAs (k_sc_tok) then one selecting CTA (k_sel_tok over the global scores); the chunk attention
loads only the 32-key tiles some row of its 16 needs (selected blocks or tail) and a warp skips tiles neither of its rows
needs (a fully masked tile leaves m, l, o exactly unchanged); the gate times the selection at 4k..256k at start
(`QSA selection per attention row`: 0.037 ms at 4k, 0.111 at 64k, 0.372 at 251k) and adds it per attention row.
Engine at 65k: graph 28.6 -> 23.2 ms, verify R=2 1.33x; prefill of a 65k prompt 95.3 -> 72.1 s.

Speed through the HTTP server (speed harness cells.py, Ornith speed prompts (same vocabulary), 256 tokens greedy, one run
per cell; orinfer bundle b601917, before: 1e7c3a1):

| prompt | ctx | engine | prefill t/s | decode off / plain | decode auto / MTP | peak GB |
|---|---|---|---|---|---|---|
| 1,024 | 32,768 | orinfer | 1028 | 45.2 | 58.6 (69 %) | 26.7 |
| 8,192 | 32,768 | orinfer | 1092 | 44.2 | 55.1 (65 %) | 28.8 |
| 65,536 | 66,560 | orinfer | 918 (was 696) | 42.9 (was 34.6) | 53.5 (63 %, 1.85 t/round; was 34.6) | 33.4 |
| 65,536 | 66,560 | llama.cpp | 660 | 27.7 | 36.9 (n-max 1, 73 %) | 45.6 (VmHWM incl. file pages) |
| 256,000 | 257,024 | orinfer | 677 (was 301) | 38.7 (was 21.1) | 49.7 (89 %, 1.93 t/round; was 21.5) | 38.8 |
| 256,000 | 257,024 | llama.cpp | 589 | 21.3 | 32.0 (n-max 1, 100 %) | 46.2 |

The 256k prompt repeats its source text after ~161k tokens (acceptance near 100 % for every drafter there).
Remaining at depth: the chunk attention still loads every 32-key tile that holds a selected block of any of its 16 rows
(selections are scattered, so most tiles at 65k); gathering only the selected blocks would cut that further but changes
the grouping of the online softmax (not bit-identical): not done.

## Vision (mmproj `mmproj-Qwen4-35B-A3B-BF16.gguf`, projector qwen3vl_merger)

- `q4_vision_enc.cu`: the tower on the GPU (BF16 weights converted to f16, ~0.9 GB): patch 16 (two kernels summed),
  learned 48 x 48 positions resized bilinearly (align corners), 27 ViT layers 1152 / 16 heads of 72 with 2D RoPE,
  tanh GELU, post LN, 2 x 2 merge, projector 4608 -> 4608 -> 2048. Tensor-core GEMMs, flash attention for head 72.
- `q4_vision.cpp`: stb_image decode, llama.cpp's size policy (aspect kept, 32-px grid, 8 .. 4096 tokens) and Pillow
  bicubic resize; `q4_mm.h`: mixed prompt with M-RoPE positions (image row (x, y) at (p0, p0 + y, p0 + x), text after
  the image at p0 + max(gx, gy)); the rope tables of attention / indexer / pooled keys read a per-position (t, h, w)
  table, so text-only output is unchanged (greedy 200 tokens byte-identical to 952c603). PLE hashes image rows as
  `<|image_pad|>`. llama.cpp differs for images over 512 tokens (rows at its ubatch boundaries get text n-gram
  predecessors); the engine is sequential.
- Server: `--mmproj F [--image-max-tokens N] [--image-cache-mb 512] [--image-max-mpix 50]`; image segments keyed by
  content hash, so live prefix reuse covers images; embeddings cached (LRU), an image is encoded only when needed.
  Profile `qwen4.py` flattens image parts like llama-server (`<|vision_start|>` image `<|vision_end|>`).
- CLI: `q4 vision --mmproj F --image A [--image B ..] --out emb.f32` (tower only), `q4 vgen --mmproj F --image A -p Q`.
- Encoder vs llama.cpp clip (`tools/vref --encode-only`, `tools/q4/vcmp.py`), 4 pictures: median row cosine
  0.99997-0.99999, median row rel err 0.4-0.9 %; outlier rows (tokens with large activations) up to rel err 19-29 %
  on synthetic pictures, 168 % on one row of the photo (rel RMS 7.9 %). Against an FP64 reference
  (`tools/q4/vision_ref.py`, 320 x 224 crop of the photo) both are off on the same rows: engine rel RMS 6.9 %
  (row cos min 0.968), llama.cpp 4.1 % (0.990); a 160 x 128 picture: engine vs llama.cpp 0.56 %, cos min 0.99993.
- Tower time (ms, engine / llama.cpp clip): 640x320 (200 tokens) 69 / ~103; 480x352 (165) 58 / ~86; 640x480 (300)
  102 / ~158; 992x608 (589) 218 / ~338. Token counts per image identical to llama-server (prompt_tokens equal).
- Answers over HTTP (greedy, thinking off) on shapes / chart / newspaper photo / terminal screenshot: same content as
  llama-server (shapes, colours and text; chart labels and values; the 1969 "MEN WALK ON MOON" front page; the quoted
  compiler error). Prompt time incl. encode 400-900 ms vs llama-server 660-1480 ms; decode 51-57 t/s (auto) vs 31.
  Second request with the same image: encode skipped (cache), spec off == auto text.

## Open

Vision: encoder outlier rows vs llama.cpp (f32 for the residual-sensitive parts untried); no video input.
Below-bandwidth small kernels (hc mix / combine) are the remaining decode headroom
(~10 %); draft head ranking from the context; GPU sampling (host sampler costs ~1-2 t/s at T > 0).
Open at depth: a gathered (not bit-identical) chunk attention. Not checked: thinking-effort behaviour.
