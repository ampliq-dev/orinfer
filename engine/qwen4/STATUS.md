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
| decode tg (graph 21.22-21.26 ms with the fused hc mix, 2fc8470; 89eaa14 21.39-21.44 same session; 3.06 GB of weights per token) | 47.0 t/s host loop (was 46.6) |
| decode at depth 8192 (graph 21.80 ms, 2fc8470; 89eaa14 21.93 same session) | 45.7 t/s host loop (was 45.1-45.4) |
| prefill pp1024 / pp2048 / pp8192 | 1155 / 1251 / 1153 t/s |
| verify R = 2 / 3 / 4 (depth 1024) | 26.4 / 30.2 / 33.0 ms + commit 0.83 (1.27x / 1.45x / 1.58x a step; cb6f4f1: 1.44x / 1.80x / 2.15x) |
| MTP draft (65,536-row head / full head), catch-up, GDN commit | 0.80 / 2.86, 0.44, 0.8-0.9 ms |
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

## Plain step (778adcd): cache policy of the weight side loads

Finding (`q4 bench --replay`, `Q4_REPLAY=<letters>` replays kernel sequences on the real weights; nsys): a weight
stream runs 5-12 us slower when the kernel before it left normal-priority lines in L2. The codes already streamed with
L1::no_allocate + L2::evict_first, but the side loads (Q8_0 / Q5_K / Q6_K / Q4_K scales, high bits, block metadata),
the hc up projection (int2 codes + scales via __ldg), the router rows and the attention KV / pooled-key reads were plain
__ldg. Replay: out_comb alone 56.7 us; after hc_mix 61-68 us; after the fix 56-58. Now all of them use `mv::ldg_side`
(evict-first with `MV_SIDE_EVICT_FIRST`, set in the qwen4 Makefile; other modules keep __ldg). Same values loaded,
so outputs are bit-identical (below). The remaining slowness of the GDN layers' out_comb (66-69 vs 56.5 us after an
attention layer) is the write-back of the 2 MB GDN state the kernel before it wrote: required traffic.

Per kernel group, nsys, depth 1024, ms per step (GB/s on the weight bytes) 917db4e -> 778adcd:

| group | MB / step | before | after |
|---|---|---|---|
| k_mv_seg (qkv_gate, q, k, v, beta/alpha; Q8_0) | 1007 | 5.808 (173) | 5.791 (174) |
| k_ffn_gu1 (8 experts + shared gate/up) | 500 | 3.204 (156) | 3.174 (158) |
| k_out_comb (ssm_out / attn_output + combine; + 60 MB GDN state write-back) | 357 | 2.781 (128) | 2.548 (140) |
| k_head_r (Q6_K) | 417 | 2.333 (179) | 2.331 (179) |
| k_ffn_dn (8 experts + shared down + combine) | 302 | 2.346 (129) | 2.134 (142) |
| k_hc_mix_f1 (81) | 180 | 1.467 (123) | 1.481 (122) |
| k_hc_di (81) | 183 | 1.271 (144) | 1.291 (142) |
| k_gdn (30; state 2 MB read + 2 MB write each) | 60 + 60 | 0.941 | 0.962 |
| k_router (BF16 rows) | 42 | 0.638 (66) | 0.552 (76) |
| k_mv_bf16 (indexer, PLE) | 68 | 0.413 | 0.414 |
| k_hc_norm (81) | - | 0.262 | 0.255 |
| attention (att3, merge, pre, QSA) | - | 0.44 | 0.46 |
| graph (event timing, no profiler) | 3060 | 21.85 | 21.37 |

Step 21.85 -> 21.37 ms (bench tg64 45.66 -> 46.71 t/s host loop); verify R = 2 / 3 / 4: 27.28 / 31.43 / 34.48 ->
26.41 / 30.24 / 32.98 ms (+ commit 0.83; 1.27x / 1.45x / 1.58x a step). Inside `spec` (calibration): plain 21.71 ->
21.2-21.3, verify 26.0 / 30.0 / 34.2 -> 25.1 / 28.8 / 32.5, draft 0.82 -> 0.80, catch-up 0.47 -> 0.44 ms. The gate's
costs are measured at start (`calibrate()`), so it picks the new costs up without a table change.

Server cells (bundle 778adcd-q4, speed harness cells.py, 256 tokens greedy, one run each; before: bundle b601917):

| prompt | ctx | prefill t/s | off | auto (acc.) | peak GB |
|---|---|---|---|---|---|
| 1,024 | 32,768 | 1010 | 45.2 -> 46.5 | 58.6 -> 59.9 | 26.7 |
| 8,192 | 32,768 | 1077 | 44.2 -> 45.3 | 55.1 -> 57.1 | 28.8 |
| 65,536 | 66,560 | 899 | 42.9 -> 43.7 | 53.5 -> 55.2 | 33.2 |

Bit identity against the 917db4e binary (`/data/orinfer-qwen4-out/scratch/chk/chk.sh`): logits of p24 + 40 decode rows
byte-identical; l1024 + 256 greedy predictions identical; code prompt plain sampled text identical at T = 0 / 0.7 / 1.0
(seed 5); vtest 27 PASS / 0 FAIL; device sampler 0 mismatches.

`spec -n 256 --seed 7` (one run each, same session), t/s 917db4e -> 778adcd:

| prompt | T | plain | auto |
|---|---|---|---|
| prose l1024 | 0 | 44.35 -> 45.42 | 57.75 -> 59.20 |
| prose | 0.7 | 43.46 -> 44.42 | 48.44 -> 52.64 |
| prose | 1.0 | 43.49 -> 44.44 | 45.67 -> 45.02 |
| code | 0 | 44.66 -> 45.52 | 61.96 -> 63.77 |
| code | 0.7 | 44.19 -> 45.15 | 61.15 -> 63.70 |
| code | 1.0 | 43.67 -> 44.60 | 59.45 -> 59.06 |

Sampled auto rows move with acceptance (different random draws once a round boundary shifts); prose T=1.0 / code T=1.0
are within run-to-run noise.

Tried, did not pay (all bit-identical, kernel micro-benchmarks `scratch/wip/kb2.cu`, `pf*.cu`):
- L2 prefetch of the next kernel's weights (prefetch.global.L2 / evict_last / ld.L2::256B, inside the previous kernel
  or on a side branch of the graph): +1 to +12 us per layer. The hc kernels are not DRAM-bound from L2 either: hc_mix
  from L2 11.4 us vs 17.8 cold, hc_di 14.4 vs 15.2.
- hc_mix with 2 / 4 / 8 warps per stream (fewer rows per warp): 18.0-29 us vs 17.8; hc_di with its activation in
  shared memory: 18.3 vs 17.9.
- hc norm folded into hc_di (every block quantizes the full 8192-vector itself): 37-108 us vs 17.9.
- TLB warm-up of the next matrix (one load per 64 KB): -1.5 us on a 68 us kernel; allocation granularity (cudaMalloc
  vs cuMemCreate in 2 MB .. 3 GB chunks) makes no difference for fresh-region streams.
- evict-first off for the codes (`MV_NO_EVICT_FIRST`): no change.
What was left after 778adcd: ~4 ms over the read ceiling, mostly per-kernel fixed cost (549 kernels; an empty graph
node costs 0.7-1.8 us, small weight kernels 3-5 us over their bytes) and the GDN state write-back. Next section.

## Plain step (2fc8470): the hc mix as one kernel

`k_hc_fused` (q4_kernels.cuh) replaces k_hc_norm + k_hc_di + k_hc_mix_f1 on the plain step (81 mixes: 40 attention
side, 40 FFN side, the head's): 64 blocks of 5 warps, all resident (4 per SM; occupancy checked at start, else the
three kernels), two grid barriers on 64-bit arrival counters (generation = counter / 64 read at entry). Phases:
norm slice of the block (k_hc_norm's block, same expressions) -> barrier 1 -> W_di rows (warps 0..3 one row each,
warp 4 of blocks 0..3 the inject rows) -> lo -> barrier 2 -> silu(lo) -> gate dots and mix. Warp 4 starts the W_up
tile (4 x 32 rows, 34 KB) by cp.async (L2 evict-first) once the block's W_di rows have arrived, in four commit groups of
8 rows per stream; warps 0..3 run k_hc_mix_f's gate arithmetic group by group as each part lands. Bit-identical
(chk.sh against the 89eaa14 binary: p24 logits + 40 rows, l1024 + 256 greedy, code plain sampled T 0 / 0.7 / 1.0,
vtest 27 / 0). `Q4_HCF=0` = the three kernels (A/B in one binary).

Kernels per step 549 -> 387. `q4 bench --tg 128 --verify`, same session, two runs each (89eaa14 -> 2fc8470):

| | before | after |
|---|---|---|
| graph, depth 1024 | 21.394-21.438 ms (46.55-46.64 t/s host loop) | 21.220-21.260 ms (46.96-47.05) |
| graph, depth 8192 | 21.925-21.936 ms (45.06-45.42) | 21.799-21.807 ms (45.66-45.67) |
| verify R = 2 / 3 / 4, depth 1024 | 26.68 / 30.28 / 32.90 ms | 26.66 / 30.30 / 32.94 ms (unchanged: three kernels) |
| verify R = 2 / 3 / 4, depth 8192 | 27.10 / 31.17 / 35.10 ms | 27.11 / 31.23 / 35.13 ms |

`spec -n 256 --seed 7` (spec/m10: one run each, same session), t/s 89eaa14 -> 2fc8470:

| prompt | T | plain | auto |
|---|---|---|---|
| prose l1024 | 0 | 45.04 -> 45.45 | 58.95 -> 59.12 |
| prose | 0.7 | 44.09 -> 44.51 | 52.14 -> 49.23 |
| prose | 1.0 | 44.27 -> 44.47 | 45.32 -> 45.60 |
| code | 0 | 45.53 -> 45.92 | 63.33 -> 63.86 |
| code | 0.7 | 44.94 -> 45.35 | 63.78 -> 64.96 |
| code | 1.0 | 44.49 -> 44.71 | 58.68 -> 59.13 |

Sampled auto rows move with acceptance (prose T = 0.7: 0.63 -> 0.56 at chain position 1, different draws once a round
boundary shifts); plain rows +0.2-0.4 t/s everywhere. The gate's measured plain cost: 21.2-21.3 -> 21.09-21.10 ms.

Server cells (bundle 2fc8470-q4, speed harness cells.py, 256 tokens greedy, one run each; before: 778adcd at 1k / 8k /
65k, b601917 at 256k):

| prompt | ctx | prefill t/s | off | auto | peak GB |
|---|---|---|---|---|---|
| 1,024 | 32,768 | 1005 | 46.5 -> 46.75 | 59.9 -> 59.80 | 26.6 |
| 8,192 | 32,768 | 1072 | 45.3 -> 45.68 | 57.1 -> 57.77 | 28.7 |
| 65,536 | 66,560 | 893 | 43.7 -> 44.03 | 55.2 -> 55.02 | 33.0 |
| 256,000 | 257,024 | 624 (677 before; prefill path unchanged) | 38.7 -> 39.72 | 49.7 -> 51.21 | 38.7 |

The 256k cell had not been re-run since b601917: its +1.0 / +1.5 t/s include the two plain-step rounds in between
(778adcd cache policy, this one). auto at 1k / 65k within run-to-run noise (one run each).

nsys (depth 1024): the 81 mixes 3.027 ms (norm 0.255 + di 1.291 + mix 1.481) -> 2.879 ms (35.5 us each, 4.5 MB of
W_di + W_up: ~127 GB/s). Phase clocks (`-DHCF_TRACE`, clock64 per block, head mix): norm + barrier 1 ~3.6 us, W_di
rows done ~17 us, W_up landed ~26-30 us, end ~34 us. The stream itself runs at the ceiling; what remains is the norm in
front (its loads must not queue behind a weight stream) and the gate dots of the last W_up group + the mix (~3 us).

Tried, did not pay (all bit-identical; same-session A/B):
- First version (all weights requested at entry, norm by every block meanwhile, one tile in registers): 42 us per mix vs
  37.6 for the three kernels (+0.35 ms per step): the norm's few loads queue behind 4.5 MB of weight requests (8-14 us).
  Norm loads issued before the W_di rows (W_di in flight during the norm): the norm takes 16 us; step ~0.07 ms slower
  than the version kept.
- W_di and W_up requested together: W_di completes only at the end of the stream, so the lo -> gate dependency is not
  resolved while W_up streams (break-even). Releasing W_up once W_di has arrived: the version kept.
- Gate dots one thread per row (the warp_sum tree evaluated by one thread, 32 leaves): 11.5 us of compute vs ~7 for
  the warp-per-stream form.
- The router folded in as a fourth phase (third barrier; router rows loaded by warps 0..3 after their W_di rows or
  after the gate dots; selection by the last block, k_router's code): 63 us vs 35.5 + 13.7 for fused hc + k_router,
  +0.3-0.4 ms per step (bit-identical; 347 kernels). Not kept.
- Verify rows (R = 2..4) through the fused kernel: +0.12 / +1.1 / +1.9 ms (the gate dots are R times the work and no
  longer hide behind the stream; R = 4 spills). Verify rows keep the three kernels (`Q4_HCF=3` enables it there).

What is left: ~4 ms over the 17.1 ms read ceiling, now 387 kernels. Per kernel group the fixed cost sits in out_comb
(GDN state write-back), the expert kernels (~140-158 GB/s), the router (13.7 us for 1 MB) and the attention layers' 7
small kernels; each further fusion needs a grid-wide dependency (partials, router logits) like this one.

## Screened Q6_K head (studied, not adopted)

`tools/q4/hs_study.py` on 68 real head inputs (prose, `q4 run --headin`), exact logits in FP64 against screens with
rigorous elementwise bounds |w - w~| <= e |d sc| per 16-group, bound = e sum_j |d sc_j| ||x_j||_1:

| screen (bytes / row vs Q6_K 1680) | bound median | K = 1 mean / max | K = 40 mean / max | K = 1024 mean / max |
|---|---|---|---|---|
| top 4 of the 6 bits + Q6_K scales (1168) | 6.8 | 16,743 / 204,263 | 188,267 / 247,670 | all rows |
| top 5 bits + scales (1424) | 2.3 | 36 / 301 | 1,326 / 4,514 | 29,855 / 88,627 |
| int4 g16 requantized (~1160) | 10.2 | 148,869 / all | all | all |
| top 4 bits, Cauchy-Schwarz | 8.1 | 65,084 / 231,951 | 237,707 / 248,268 | all |

Only the 5-bit screen is tight enough, and it reads 85 % of the head's bytes: at best ~0.3 ms (2.33 -> ~2.0 ms) for
greedy and top-k 40, nothing for the sampler's default list (K = 1024: ~30k rows recomputed), for a second 353 MB copy.
Not built. The draft head (65,536 rows) has the same structure: left alone.

## Accuracy at 2600 positions (FP64 reference, prompt `l2600`)

Token path, top-1 vs FP64: 1930 / 2051 rows (94.1 %) in the dense part, 538 / 549 (98.0 %) beyond position 2050 (QSA
rows); every miss is inside the reference top-5, mostly at margins < 0.2. Chunk path (2048 + 552), last row: KL
8.4e-5, same argmax. The 2600-token greedy continuation equals llama.cpp (16 / 16).

## Server (port 8105)

`q4 serve` (`q4_serve.cuh`): the JSON-lines engine protocol of the Ornith module (generate / tokenize / detokenize /
status / reset / cancel / quit), `--ctx N` (<= 262144), `--spec none|off|auto`, `--dh-rank F` (draft head, 65,536 rows).
Per request `speculation`: `off` = plain steps, `auto` = MTP rounds with the gate (prior restored per request); greedy
output identical in both. Sampling: temperature / top_k / top_p / seed (host sampler); min_p, penalties, logit_bias
ignored. A prompt that strictly extends the live sequence continues it, otherwise reset + chunk prefill; with
`--prefix-memory-gib G` (default 2.0 GiB) an in-process prefix cache (`q4_prefix.h`) restores the longest matching
prefix (block hashes every 256 tokens) and prefills only the suffix, with LRU eviction, multiple sessions and an
optional `--prefix-warm FILE`; `q4 prefixcheck` tests exactness. See STATUS-drafter-fp8.md section O.
HTTP: the gigachat4-serve server with the `qwen4` profile (`tools/q4/serve/`: qwen4.py, Qwen4.jinja, run_server.py,
q4serve.json; reasoning efforts off / low / high / xhigh). Bundle: `bash tools/q4/make_bundle.sh` ->
`/data/orinfer-qwen4-out/bundles/<rev>-q4/`; start `python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json`
(model ~26-28 GB resident).

Current cells: "Plain step (2fc8470)". Earlier speed (bundle 952c603-q4, ctx 32768, speed harness cells.py: token-id prompts, 256 tokens greedy, ignore_eos, stream):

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
Decode headroom (~4 ms of 21.2 over the read ceiling): fixed cost of the 387 kernels and the GDN state write-back,
see "Plain step (2fc8470)"; draft head ranking from the context.
Open at depth: a gathered (not bit-identical) chunk attention. Not checked: thinking-effort behaviour.
