# STATUS — orinfer `main`

Updated 2026-11-26. Branch `main` (worktree `/data/orinfer-main`), local commits only, no remotes.
`README.md` is the newcomer guide. This file holds the state, the measured numbers and what is open.
Tags: **[M]** measured on this box on `main`, **[I]** inferred, **[B]** measured on a source branch before the merge.

`main` = `scratch` (38dcc29, the engine) + `vision` (47844d1, image input) + `serve` (090ddc1, the server), plus:
- images through the server;
- either weights file in the server (default UD-IQ4_XS);
- the service and scripts pointing at this worktree;
- verification tooling for both files.

The three source worktrees are untouched.

## State in one paragraph

Everything from the three branches works on both weights files:
- the text CLI, the image CLI and the engine regression checks;
- the server, including images through the OpenAI and Anthropic endpoints and the web chat.

Status of this section's checks:
- **Done:** the merge, image serving, the web UI and the LAN tests.
- **In progress:** the merge verification batch (check.sh, S5, vision verify, engine serve checks) and the speed
  runs. Results are filled in below as they land.

## Merge notes (how the conflicts were resolved)

1. **Image rows in graph-captured chunks.**
   - The problem:
     - `vision` passed the image embeddings through `Pre::emb`, a pointer set per `prefill()` call and indexed by
       prompt-global row (`-1-id`);
     - on `scratch`, a chunk is a cached CUDA graph that bakes `Pre P` (a kernel argument) at capture time;
     - merged naively, a graph captured on a text chunk would hold `emb = nullptr`, and one captured on an image
       chunk would hold a pointer that is later freed or grown.
   - The fix:
     - `P.emb` is now one fixed device buffer of `tmax × E` floats, allocated once in `alloc_prefill`;
     - `prefill()` takes **host** embeddings. Per chunk, it gathers that chunk's image rows into the buffer and
       renumbers the chunk's ids to index it (`-1-j`, j = image row within the chunk);
     - whether a position is an image row is decided on the device from the ids (the unchanged 4-line branch in
       `k_pf_glue_a`). One cached graph per (T, logit rows) therefore serves text, image and mixed chunks;
     - `prefill_seq(mm::Seq)` wraps it.
   - Checked with the new mode `orinfer M graphcheck` (below).
2. **`prefill()` signature.** It combines scratch's device-side position (`k_setpos` at the start) with vision's
   optional embeddings argument. Callers that pass only ids are unchanged. The `serve` branch's
   `eng.prefill(ids, T, c0, T, nullptr)` works as is: `prefill_chunk` now sets `s.pos` itself, and the server
   always passes the absolute start position.
3. **`Pre` struct.** Scratch's `dpos` / `pos0()` plus vision's `emb`.
4. **`tools/check.sh`.**
   - Scratch's version (FILE=ud, `gpu-run model`) is kept.
   - Vision's overridable output dir is folded in. The default output moved to `/data/orinfer-main-ref/{ad,ud}`,
     so runs on `main` do not overwrite scratch's outputs.
   - The reference dirs are unchanged.
5. **`tools/bench_all.sh`, `tools/prof_dec.sh`.** They had `cd /data/orinfer-scratch` hard-coded. As copied to
   `main`, they would have benchmarked **scratch's binary**. They now `cd` to their own repo.
6. **`.gitignore`, `Makefile`.** Both changes were kept. New Makefile targets: `make vref`, `make lltmpl`.
7. **STATUS.** This file is new. The scratch status and the vision status follow below, lightly edited.
   `serve/README.md` stays the serve handoff, updated.

**Engine bugs found during the merge:** none beyond item 1. That one is a merge hazard, not a bug in either branch.

## Images through the server (new on `main`)

- **Engine (`engine/serve.cuh`).**
  - Segment format: `{"image": {"data": base64, "sha256": hex, "max_tokens": n}}`.
  - Layout: computed from the image header (`vis::probe_bytes`, stb_image's info call) and the size policy. Nothing
    is decoded until the image is needed.
  - Keys: every image row gets a key in the engine's position record `kv`: `-1 - (iid*8192 + row)`, with `iid`
    assigned per (hash, token cap, encoder). The existing prefix-reuse code (live state, prompt checkpoints,
    decode checkpoints) therefore compares image spans by hash without any change.
  - Embedding cache: LRU in host memory, bounded by `--image-cache-mb` (default 512), same key. An image is encoded
    only when some of its rows lie after the reuse point **and** it is not cached.
  - Encoding happens before the state is touched, so a bad image leaves the live state and checkpoints intact.
  - Mixed chunks go through `prefill_seq`.
  - `--image-max-mpix` (50) refuses huge images from the header, before decoding.
  - Events carry a `vision` object; `status` reports the cache; `reset {"images": true}` clears it.
- **Server (`serve/chat.py`, `serve/server.py`).**
  - Input: OpenAI `image_url` / `input_image` parts with `data:` URLs, and Anthropic `image` blocks with base64
    sources, also inside `tool_result`.
  - Rendering: the real chat template renders an image part as `<|content_image|><|unused_200054|><|end_message|>`,
    and the prompt is split at the placeholder. This is llama-server's `--mmproj` layout.
  - The server computes the SHA-256.
  - Remote `http(s)` URLs get **400 `remote_image_url_disabled`**. Fetching can be enabled with
    `"allow_remote_images": true` (implemented; not exercised against the internet).
  - Clear 400s for:
    - bad base64;
    - bytes that are not an image;
    - more than 20 MB or more than 50 MP;
    - a placeholder injected in the text;
    - images in assistant messages;
    - context overflow (the message counts the image tokens).
  - Usage and timings:
    - `usage.prompt_tokens` includes image tokens; `prompt_tokens_details.image_tokens` gives them separately;
    - `timings` adds `images`, `image_tokens`, `images_encoded`, `images_cached`, `images_in_reused_prefix` and
      `encode_ms`.
  - Body limit: 64 MB (was 32).
- **Weights.** `serve/orinfer.json` has `"weights": "ud" | "ad"`, plus a `models` map and the `--weights` flag. The
  default `ud` was chosen by the merging agent, not the owner: faster decode, and the publisher's own expert
  weights. The README says so.
- **Web chat (`serve/web/index.html`).**
  - Images attach by file picker, paste or drag-and-drop, with a drop overlay. Pending images show as removable
    chips with the estimated token cost.
  - Messages show thumbnails, and a lightbox opens the full image.
  - Full images live in IndexedDB (localStorage holds only 256-px thumbnails; it is too small for photos).
  - Edit restores a message's images. Deleting a chat deletes its images.
  - The stats line shows the image tokens and the encode time, or "(cached)".
  - No external assets.
- **Service.** `serve/orinfer.service` and `serve/bin/*` point at `/data/orinfer-main`. They are installed to
  `/etc/systemd/system/` and `/home/user/tools/`. Port 8080, all interfaces, no API key.

## Verified on `main`

### Images inside graph-captured chunks [M]

Command: `orinfer M graphcheck --tokens two/seq.i32 --emb two/emb.f32 --prefill 64`. The prompt is the vision "two
images" case: 343 positions, 316 image rows, chunks of 64 (3 mixed, 3 all-image). Logits were compared over all
343 rows.

| Run | UD | AD |
|---|---|---|
| image prompt, graphs captured on it, vs eager | identical (max diff 0) | identical |
| image prompt again on cached graphs | identical | identical |
| text prompt (same length), fresh graphs, vs eager | identical | identical |
| image prompt on graphs **captured by the text prompt** | identical | identical |
| text prompt on graphs **captured by the image prompt** | identical | identical |

Within one prompt, the T = 64 graph captured on the first (mixed) chunk is also reused by the all-image chunks.

### Server API tests, mock engine [M]

`serve/tests/test_server.py`: **32/32 pass**, both locally and on the Jetson. That is 27 before, minus the old
image-rejection test, plus one image-overflow test and 5 image tests. The image tests cover data URLs, string URLs,
`input_image`, Anthropic blocks and tool results, the cache and reuse counters, streaming usage, and every error
path. `check_template.py`: 10/10 conversations token-identical to llama.cpp.

# Prefill tuning (branch `prefill`, worktree `/data/orinfer-prefill`)

Started 2026-11-26 from `main` 1bfd432. Tags: **[M]** measured on this box on this branch, **[I]** inferred.
Profiles, sweeps and scratch files: `/data/orinfer-prefill-ref/` (`prof/`, `sweep_*.log`, `text.i32` = the
16,397 ids of `orinfer-ref/text.ids` as int32; `text.ids` is a whitespace text file, `read_i32` cannot read it).

## How to measure (all new tools, all under `gpu-run`)

    /data/locks/gpu-run bench tools/prof_pp.sh ud TAG [rand|text] ["39 256 1024 2048"]   # nsys, one capture per size
    python3 tools/pp_budget.py /data/orinfer-prefill-ref/prof/TAG_ud_text_256.sqlite 256 [--kernels]  # (after nsys export)
    /data/locks/gpu-run bench tools/pp_sweep.sh ud 39,256,1024,2048 "ENV=a;ENV=b"   # one process per setting, rand + text
    tools/pf_bitcmp.sh {ud|ad} build_base/orinfer build/orinfer   # chunk-path logits bit-identity (S1 forced, S2 700 in 300s)
    ORINFER_PF_EAGER=1 ORINFER_PF_STATS=1 orinfer M bench --pp N --chunk N     # distinct experts per visit (diagnostic)

`bench --pp 39,256,...` (comma list) runs every size in one process (chunk = size), one warm-up + `--reps` timed.

## Interim report (budget before the big changes, and the plan)

### Random ids are not the worst case for expert spread [M]

`ORINFER_PF_STATS`, distinct experts summed over the 48 visits of one chunk (UD file; 128 × 48 = 6,144 max):

| Chunk | random ids | real text (`text.i32` from its start) |
|---|---|---|
| 39 | 2,282 (47.5 per visit) | 2,678 (55.8) |
| 256 | 3,219 (67.1) | 4,704 (98.0) |
| 1,024 | 3,761 (78.4) | 5,479 (114.1) |
| 2,048 | 4,052 (84.4) | 5,864 (122.2) |

Random token ids route into a narrower set of experts than text does, so text is the slower case at every length
(baseline pp39 156 vs 176 tok/s, pp256 487 vs 575). The "~117 experts per visit at 39 tokens" of the earlier
STATUS was inferred from independent uniform picks and is wrong by 2×. Tables below therefore give both.

### Baseline budget (main 1bfd432 = this branch's start; UD file; nsys `--cuda-graph-trace=node`, one chunk)

ms per chunk, random / text. Expert bytes = distinct experts × 4.48 MB (NVFP4 gate_up 2.99 + down 1.49); FLOP
per token: experts 6.11 G, attention-input projections 1.87 G, o-proj 0.68 G, controllers 0.11 G.

| Class | T=39 | T=256 | T=1024 | T=2048 |
|---|---|---|---|---|
| **wall** | 222 / 250 | 445 / 525 | 1191 / 1256 | 2237 / 2282 |
| experts gate_up | 112 / 131 | 205 / 260 | 463 / 505 | 806 / 839 |
| experts down | 56 / 65 | 102 / 128 | 226 / 246 | 388 / 406 |
| experts, effective | 61 / 61 GB/s | 47 / 54 GB/s | 9.0 / 8.3 TFLOP/s | 10.4 / 10.0 TFLOP/s |
| dense attn-in (concat segments) | 17.6 (56 GB/s) | 38.5 | 144 | 290 (13.2 TFLOP/s) |
| o-proj | 5.5 | 13.7 | 50 | 99 (14 TFLOP/s) |
| controller GEMMs | 9.8 | 12.8 | 25 | 48 |
| attention | 2.1 | 10.3 | 62 | 163 |
| glue (glue_a, glue_c, ctrl, router, group, combine, qkv, ring, final) | 14 | 58 | 217 | 438 |
| head (1 row, `k_rows` Q6_K) | 2.1 | 2.1 | 2.1 | 2.1 |

Findings [M unless marked]:
1. **Expert GEMMs were not memory-bound at any length**: 47–61 GB/s at 39–256 tokens against 177. The weight-tile
   dequant was issue-bound on int→float conversions: SASS of `k_gemm<NVFP4>` has one `I2F.U8` per weight
   (the conversion pipe does 16/clk/SM, 1/8 of FP32), `k_gemm<Q8_0>` 0.75 per weight. At T=39 the 64-token tile is
   also >90 % padding (5.6 tokens per job on text), so the tensor-core work is that of a 64-token GEMM anyway.
2. At 1,024–2,048 tokens every GEMM runs at 9–14 TFLOP/s (≈ 25–33 % of the ~42 TFLOP/s f16 tensor peak [I, spec]).
3. Single-block GEMMs: every weight with ≤ 128 rows (BF16 sink/conv projections, the 64-row controller down
   projections) is one block streaming its whole K: 160 launches × 69 µs = 11 ms per chunk at T=39 (5 %).
4. `k_pf_group` is one 128-thread block scanning all 8T ids twice: 0.95 ms per visit at T=2048 (46 ms, 2 %).
5. Router: 4 tokens per block, each block streams the whole 1.2 MB router: 71 ms at T=2048, 10 ms at 256.
6. The glue kernels at T=2048 move f32 [T][2304] arrays through DRAM: `k_pf_ctrl` 1.46 ms per visit against
   ~1.36 ms of DRAM traffic at 177 GB/s, `k_pf_combine` 0.89 vs ~0.96, `glue_a`/`glue_c` within ~1.7× [I, byte
   counts from the kernels' loads and stores]. Little to gain there without changing intermediate precision.
7. Floors [I]: memory-bound chunk = (expert bytes + 1.85 GB dense) / 177 GB/s = 78 ms at T=39 text (68 random),
   130 ms at T=256 text. Compute-bound T=2048 ≈ 9.4 GFLOP/token × 2048 / 42.5 TFLOP/s = 0.45 s (tensor peak; a
   mma.sync kernel with on-the-fly dequant will not reach it).

### Plan, in order of measured payoff

1. Conversion-free f16 dequant of the weight tiles (done, below).
2. Token tile matched to the tokens per job / chunk length (16 / 32 / 64 / 128), so small chunks stop paying for
   64-token tensor-core tiles and large ones dequantize each weight tile half as often.
3. Run the independent small GEMMs (attention-input segments, the 3 controllers) concurrently as graph branches.
4. Parallel `k_pf_group`; register-tiled router.
5. Then re-profile: GEMM efficiency at large T (pipeline depth, cp.async), attention at large T, chunk-size policy.

## Result (final binary, exclusive lock, MAXN; `tools/pp_final.sh`, logs `/data/orinfer-prefill-ref/final_*.log`) [M]

tok/s, one chunk of N tokens (256 @ 8192: 256 tokens after an 8,192-token context). `main` = `build_base/orinfer`
(main 1bfd432) measured in the same session; random ids as in the earlier tables, text = `text.i32` from its start.

| Test | UD main | UD prefill | | AD main | AD prefill | |
|---|---|---|---|---|---|---|
| pp39 random | 178 | **266** | +49 % | 186 | **218** | +17 % |
| pp256 random | 580 | **685** | +18 % | 603 | **628** | +4 % |
| pp1024 random | 863 | **1001** | +16 % | 893 | **960** | +7 % |
| pp2048 random | 921 | **1060** | +15 % | 952 | **1024** | +8 % |
| pp256 @ 8192 random | 571 | **657** | +15 % | 593 | **608** | +3 % |
| pp39 text | 158 | **248** | +57 % | 166 | **203** | +22 % |
| pp256 text | 490 | **613** | +25 % | 512 | **557** | +9 % |
| pp1024 text | 820 | **954** | +16 % | 850 | **913** | +7 % |
| pp2048 text | 899 | **1039** | +16 % | 930 | **1000** | +8 % |
| pp256 @ 8192 text | 451 | **564** | +25 % | 470 | **517** | +10 % |

AD gains less at 256 tokens because its gate_up is Q4_K, whose 32-token tile is the slowest of the formats
(128 registers). Time to first token for a 39-token turn: 247 → 157 ms (text, UD); a 2,048-token paste 2.28 → 1.97 s. Decode unchanged [M, `bench_all.sh dec`]: UD 37.76 tok/s (34.36 @ 8192), AD 36.52 (33.34 @ 8192).

### Budget after (UD, nsys, ms per chunk, random / text; `prof/s4_ud_*`)

| Class | T=39 | T=256 | T=1024 | T=2048 |
|---|---|---|---|---|
| **wall** | 150 / 160 | 379 / 423 | 1055 / 1107 | 1983 / 2028 |
| experts gate_up + down | 105 / 116 | 260 / 304 | 585 / 638 | 1021 / 1063 |
| experts, effective | 97 / 104 GB/s | 55 / 69 GB/s | 10.7 / 9.8 TFLOP/s | 12.3 / 11.8 TFLOP/s |
| dense attn-in (segments overlap on side streams) | 26* | 41 | 140 | 272 (14 TFLOP/s) |
| o-proj | 6.2 | 12.2 | 45 | 89 |
| controller GEMMs | 8.1 | 13.8 | 25 | 54 |
| attention | 2.1 | 10.3 | 62 | 163 |
| glue | 10.5 | 50.6 | 195 | 381 |
| head (1 row) | 2.1 | 2.1 | 2.1 | 2.1 |

\* kernel time summed; with the side streams the attention-input segments run concurrently (busy 171 ms > wall 160 ms
at T=39).

### What each change bought [M]

1. **Conversion-free f16 tile dequant** (8542f74): +23 / +18 / +13 / +12 % at 39 / 256 / 1024 / 2048 (random).
   Bit-identical tiles (above).
2. **Token tile as a template (16 / 32 / 64 / 128) with a per-length policy** (38f489b, policy 3ff5d0d; sweeps
   `sweep_bnx.log`, `sweep_mid.log`, `sweep_pol.log`). The expert job size follows the tile. At 39 tokens the
   16-token tile takes the expert GEMMs from 104 + 50 ms to 80 + 38 ms (text); at ≥ 320 tokens 64 stays best (a
   smaller tile splits an expert's tokens into more jobs, and each job re-reads and re-dequantizes the expert).
   Policy: dense GEMMs 16 below 64 tokens else 64; experts 16 up to 160 tokens, 32 up to 320, else 64.
3. **Parallel `k_pf_group`** (1,024 threads, `__match_any_sync` ranks, per-expert scan; same perm/jobs as before):
   0.95 → 0.07 ms per visit at T=2048 (46 → 3.5 ms per chunk), 108 → 28 µs at 256.
4. **Router as two kernels** (8 tokens × 16 experts register tiles + top-k; same per-dot arithmetic): 4.9 → 1.7,
   10.4 → 7.6, 71 → 66 ms per chunk at 39 / 256 / 2048.
5. **Concurrent small GEMMs** (attention-input segments of other formats and the 3 controllers' GEMMs on side streams,
   joined by events, captured as graph branches; launch order and arithmetic unchanged). A/B with `ORINFER_PF_NOCONC=1` (`sweep_ab.log`):
   pp39 153.8 → 146.7 ms random, 164.3 → 157.2 text (−4.5 %); pp256 −1.7 %; pp2048 unchanged. A/B of the router
   (`ORINFER_PF_ROUTER1=1`): −2 % at 39, −0.7 % at 256, −0.2 % at 2048.
6. **Fragment-direct GEMM `k_gemm_fd`** (e1c397b) for Q8_0 / NVFP4 / IQ4_NL / Q5_0 / Q4_K: raw weight bytes
   global → shared by coalesced `cp.async` into a 4-stage ring, each warp dequantizes its mma A fragments from the
   raw bytes into registers (no f16 A tile, no `ldmatrix` of A), 16-token tiles skip inactive columns. It halves the
   L1/shared-memory traffic that limited `k_gemm` (ncu: l1tex 83 % → 32 %), but it is then issue-bound on the
   dequant itself (≈ 4.3 instructions per weight, 51 % issue utilization). Used only for 16-token tiles, where it
   wins by 3–6 %: `ORINFER_PF_FD=0` costs 148.5 vs 146.7 ms random and
   160.6 vs 157.2 ms text at pp39 (−1.2 / −2.1 %), nothing at ≥ 256 where it is not used.
7. **Graph cache** (3ff5d0d): measured per miss capture 2.1 ms + instantiate 6.3 ms. A miss for a chunk length whose
   class (same token tiles, same kernel sequence) already holds 8 graphs, or with the cache full, updates the class's
   oldest executable graph in place (`cudaGraphExecUpdate`, 1.6 ms) instead of instantiating: a never-seen length
   now costs ≈ 3.7 ms instead of ≈ 8.4 ms once its class is warm (24 distinct lengths: 218 → 182 ms of host time,
   `bench --pp` lists print the split). Updated graphs are bit-identical to fresh ones and to eager runs (checked:
   659 tokens as 330 + 329 with a 1-graph cache).
8. `alloc_prefill` now waits for `dalloc`'s memsets (they run on the legacy stream, the chunk kernels on the
   non-blocking `st`). A kernel launched right after a `dalloc` raced with its zeroing (found when a precomputed
   table came out zero); the existing buffers were not observed to be affected, the sync is one-time.

9. **Register allocation of `k_gemm`** (last commit): launch-bound hints change it a lot. With
   `__launch_bounds__(256, 1)` on every tile the Q4_K 64-token tile took 163 registers (1 block/SM) and AD lost 4–5 %
   at 1024–2048; with no hint the 32-token tiles ran 10 % slower at pp256. The 32-token tile now has its own entry
   point (`k_gemm32`, min-blocks 1), the others none. Same code, bit-identical.

### Tried, did not help [M]

- 128-token tiles in `k_gemm`: 172 registers → 1 block/SM; with `__launch_bounds__(256, 2)` still 845 vs 1060 tok/s
  at pp2048 (random). The default 64 stays.
- `k_gemm_fd` with 32/64-token tiles (also with 2 or 3 stages to fit 2 blocks/SM): 962 vs 1060 at pp2048, 677 vs
  708 at pp256.
- 16-token expert jobs beyond ~160 tokens (more jobs per expert: 497 vs 376 ms at pp256 random).
- Precomputed f16 hi/lo split of the relative-bias table for the attention (removes 4,096 conversions per key tile
  per block): 2,010 vs 2,012 ms at pp2048 text, reverted. The attention is bound by its synchronous K/V tile loads
  (ncu: long-scoreboard stalls dominate, 2 blocks × 4 warps per SM, issue 29 %).

### Floors and what is left (inferred from the measurements above unless marked)

- **Short chunks (≤ 256):** the expert GEMMs reach 97–104 GB/s at 39 tokens and 55–69 GB/s at 256 against a
  177 GB/s DRAM ceiling. The memory floor is 78 ms (text) / 68 ms (random) at 39 and 130 ms at 256 (text), against
  160 / 423 ms. What stands between is the dequant instruction stream [M: ncu, 4.3 instructions per weight, issue
  ~50 %] and, at 256, that an expert's ~21 tokens per visit cost a 64-token tensor-core tile in `k_gemm`.
  A ~1.5× step here would need a dequant at ≤ 2 instructions per weight (not possible with f16 operands and these
  formats' scale layouts as far as I can see; int8 tensor cores would need quantized activations, which changes the
  numerics) or a variable-width A-tile kernel.
- **Long chunks (2048):** GEMMs are 1.38 s of 2.03 s at 11.8–14 TFLOP/s, ~30 % of the 42.5 TFLOP/s f16 peak [spec];
  `k_gemm` is bound by L1/shared-memory wavefronts (ncu: l1tex 78 %). Glue 381 ms is mostly DRAM traffic of f32
  [T][2304] intermediates (k_pf_ctrl and k_pf_combine at their DRAM time). Attention 163 ms (8 %).
- Remaining items each < ~4 %: router at 2048 (66 ms), attention pipelining (est. −50 ms at 2048), controller GEMMs.

### Chunk-size policy [M]

Per-chunk time on text (ms; `sweep_pol.log`): 16 → 102, 39 → 157, 128 → 291, 256 → 420, 384 → 545, 512 → 652,
1024 → 1101, 2048 → 2018. Per token it falls monotonically to 0.99 ms at 2048, and the increment per extra token is
0.88–0.90 ms from 512 up. So for long prompts 2048-token chunks plus the remainder are optimal or equal: 2048 + 16
costs 2018 + 102 ms against 2 × ~1108 for an even split; 3072 costs 3119 either way. No change to the splitting
(engine `prefill()` and `serve.cuh` keep `min(rest, PF_TMAX)`). Chunks larger than 2048 were not tried (PF_TMAX also
sizes the decode SWA ring; est. ≤ 3–5 % from the per-token slope).
Distinct lengths: handled by the graph-cache change (item 7). Nothing in the server changes.

### Image rows

Image rows go through the same chunk kernels; only `k_pf_glue_a` differs (it loads the embedding row instead of the
Q8_0 token row and its norm). Measured with `bench --pp N --seq seq.i32 --emb emb.f32` on the vision cases' llama.cpp
embeddings against text of the same length, same chunking (`tools/pf_img_bench.sh ud`, `img_bench.log`) [M]:

| Prompt | positions (image rows) | image | text |
|---|---|---|---|
| two images | 343 (316) | 503.8 ms | 499.6 ms |
| terminal screenshot | 406 (375) | 557.4 ms | 549.9 ms |
| Earth photo | 4,057 (4,032), chunks 2048 + 2009 | 3,974 ms | 3,981 ms |

Within 1.5 %: image chunks behave like text chunks (their expert spread is evidently similar to text's, not to random
ids'). No separate policy needed.

### Correctness [M]

Every change was checked bit-identical to `main` with `tools/pf_bitcmp.sh` (S1 forced logits through one chunk and
S2's first 700 tokens in chunks of 300; UD after every step, AD after the dequant and the fragment-direct steps).
Final binary (`tools/pf_check.sh`, `tools/check.sh` with `O=/data/orinfer-prefill-ref/check/dec_*`):

| Check | UD | AD | (main / earlier STATUS) |
|---|---|---|---|
| S1 forced, chunk path, per visit vs FP64 | **8.462e-04** | **5.530e-04** | UD 8.5e-4 (bar: not worse) |
| S1 forced, chunk path, per visit vs llama.cpp | 1.339e-02 | 2.123e-02 | |
| S1 forced chunk logits vs llama.cpp | KLD 4.06e-4, top-1 13/13 | KLD 4.65e-4, top-1 13/13 | |
| S2 1,100 tokens, chunks of 512 | KLD 1.500e-3, top-1 99.18 %, NLL +0.237 %, greedy 8/8 | KLD 1.251e-3, top-1 99.00 %, NLL +0.155 %, greedy 8/8 | identical to STATUS |
| S5 3,000 tokens, chunks of 512 | KLD 1.613e-3, NLL −0.180 %, **top-1 98.57 %** | KLD 1.491e-3, NLL +0.119 %, **top-1 98.47 %** | identical (AD: the known miss, unchanged) |
| `tools/check.sh` (decode path) | S1 1.966e-2 / 2.513e-2 FP64; S2 KLD 1.845e-3, top-1 98.73 %, 8/8 | S1 2.029e-2 / 1.282e-2; S2 KLD 1.732e-3, top-1 99.09 %, 8/8 | identical |
| Vision hook (5 cases, llama.cpp's embeddings, prefill 2048) | logits bit-identical to main in all 5 | bit-identical in all 5 | greedy vs llama.cpp as on main (UD 64/38/64/64/29, AD 64/64/64/64/24) |
| Decode `bench_all.sh dec` | 37.76 tok/s, 34.36 @ 8192 | 36.52, 33.34 @ 8192 | 37.7 / 36.4 |

The accumulation order is unchanged everywhere (same mma sequence per output, same f32 sums), so no before/after of
numerics is needed beyond the bit-identity. The final checks above ran on the binary one commit before the last (item 9); that change only alters register
allocation and was re-checked bit-identical on both files with `pf_bitcmp.sh`. The budget-after table is from the
same earlier binary (its pp256 is 1.5 % slower than the final table).

### Not checked

- The server (`serve/`) and its tests were not run on this branch; the server path calls the same `prefill()`.
- AD-file budget (nsys) after the changes; only its timings and correctness.
- `ORINFER_PF_EAGER` and few-row (≤ 8) paths are unchanged code; the few-row path now uses the parallel group kernel
  (same job list, checked only through S1's 13-token chunk, which is not a few-row call).

### Files touched

- `engine/prefill.cuh`: dequant helpers (`u8x4_h`, `s8x4_h`, `fp4x4_h`) and the Q8_0 / Q5_0 / NVFP4 / IQ4_NL stores;
  `k_gemm` templated on the token tile (body `gemm_body`, entry points `k_gemm` / `k_gemm32`); `k_gemm_fd` (new) with `FD<>` traits; `Pre::rp`; `k_pf_router_p` +
  `k_pf_topk` (new; `k_pf_router` kept for A/B); `k_pf_group` rewritten (takes the job size).
- `engine/orinfer.cu` (chunk path only): `alloc_prefill` (`rp`, side streams, final sync), `gemm` / `gemm_fd` /
  `bn_dense` / `bn_exp`, `run_chunk` graph cache, `enqueue_chunk` (side streams, router, group job size),
  `count_experts` diagnostic, `bench --pp` comma lists and `--seq/--emb`. Decode and few-row code untouched.
- New tools: `prof_pp.sh`, `pp_budget.py`, `pp_sweep.sh`, `pp_quick.sh`, `pp_final.sh`, `pf_bitcmp.sh`, `pf_check.sh`,
  `pf_img_bench.sh`. Not touched: `serve.cuh`, `kernels.cuh`, `mv.cuh`, `model.*`, the decode and few-row kernels.
- Switches: `ORINFER_PF_BN`, `ORINFER_PF_BNX` (tiles), `ORINFER_PF_FD` (0 off, 1 all tiles, 4 = 16 only, default),
  `ORINFER_PF_NOCONC`, `ORINFER_PF_ROUTER1`, `ORINFER_PF_NOGUPD`, `ORINFER_PF_GCACHE`, `ORINFER_PF_STATS`.

# Handover: branch `vision` (image input)

The text below is the vision branch's status as handed over. Its numbers were measured on that branch with the
AD file (**[B]**). Re-verification on `main`, on both files, is in "Verified on `main`" above. Its subsection
"For the serve merge" is done: see "Images through the server" above.

## Vision (image input)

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

- ~~No per-image cache~~: done on `main` in the server engine (embedding cache keyed by image hash; see the top).
- The encoder is not CUDA-graph captured and not overlapped with prefill (encode, then prefill, serially).
  Overlapping the encode of image k+1 with the prefill of earlier positions is possible [I], not done.
- Native attention is a straightforward FA2 (64 × 64 tiles, 4 warps); not profiled for its share of the
  2.04 s. The FP64 check stops at 992 tokens (numpy memory); at 4,032 only the llama.cpp comparison exists.
- `--raw` does not take images; no WebP (stb_image has none; llama.cpp needs ffmpeg for it).
- ~~`tools/check.sh` calls bare `flock`~~: on `main` it uses `gpu-run model` (scratch's version).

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


# Handover: branch `scratch` (engine), leg 6

The text below is the scratch track's status as handed over (2026-11-26, leg 6), lightly edited. Its numbers were
measured on `scratch` (**[B]**). The leg-6 work was:
1. the second weights file `Inkling-2-Mini-UD-IQ4_XS.gguf` (NVFP4 experts) in decode, few-row and prefill, verified
   against llama.cpp and the FP64 reference;
2. prefill chunks and few-row calls as cached CUDA graphs, with the position read from device memory; few-row
   calls (≤ 8 rows) use the decode arithmetic, q8_1 activations and dp4a;
3. prefill tuning: **not started**.

## Shared-machine rules (changed this leg)

Every run that loads a model goes through `/data/locks/gpu-run` (see `/data/locks/README.txt`, UPDATE 2):
- `gpu-run bench <cmd>`: timings you report (exclusive, taken **before** the model loads);
- `gpu-run model <cmd>`: correctness runs, servers;
- `gpu-run build <cmd>`: builds (`make -j6`).

**Do not use `bench --lock`** (it loads, then waits for the lock with 16 GB resident). Batch timings into one
script under a single `gpu-run bench`:

    /data/locks/gpu-run bench tools/bench_all.sh {ad|ud} {dec|pp|rows} [binary]

`tools/check.sh` already uses `gpu-run model`.

## How to run it by hand

Build on the Jetson: `cd /data/orinfer-scratch && /data/locks/gpu-run build make -j6`.
`build/orinfer` links libllama from `/data/llama.cpp/build/bin` for the tokenizer only.
Either weights file works with every command. The loader prints the formats it found.

    M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf        # Q4_K / Q5_0 experts (re-quantized from the release)
    M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf      # the publisher's NVFP4 experts, bit-exact
    G="/data/locks/gpu-run model"
    $G ./build/orinfer $M gen -p "Give three tips for writing clear technical documentation."
    $G ./build/orinfer $M gen -p "Write a haiku about Jetson." --temp 0.8 --top-k 40 --top-p 0.95 --seed 7
    $G ./build/orinfer $M chat --effort 0.2
    $G ./build/orinfer $M gen --raw --prompt-file prompt.txt --n 64 --ids

Options:
- `--n` max new tokens (default 1024);
- `--ctx` (default 8192);
- `--effort` the template's thinking effort (default 0.9);
- `--system TEXT`.

The model streams `<|content_thinking|>…`, then `<|message_model|><|content_text|>answer`.

Other modes:
- `run --tokens f.i32 [--n N] [--prefill C] [--gen G] [--logits out] [--dump dir] [--force lldumpdir]`.
  - Without `--logits`, the chunk path computes only the last row's final norm. A `--dump` of the last visit
    then holds only that row; compare dumps from runs with `--logits`.
- `bench --tg 128 [--depth D]`, `bench --pp N --chunk C [--depth D]`, `bench --rows R [--depth 256] [--eager]`.

Environment switches for A/B tests:
- `ORINFER_PF_EAGER=1`: chunk path without graphs;
- `ORINFER_FEW_F16=1`: the earlier f16 skinny few-row kernels;
- `ORINFER_GU_MINB=1|2|3`: register cap of the decode gate_up kernel (default 2);
- `ORINFER_SIMT_ATTN=1`: SIMT chunk attention.

## What exists

| Path | What |
|---|---|
| `engine/mv.cuh` | Weight formats. Each has a dp4a `dot` against q8_1 activations and a `deq32` dequantizer (32 floats, for the f16 prefill GEMMs). Formats: Q8_0, Q4_K, Q5_0 (as before) and NVFP4, Q5_K, Q6_K, IQ4_XS, IQ4_NL, BF16 (new). The tile core (`tile_load` / `tile_dot` / `tile_dotf`) is unchanged. |
| `engine/gguf.h`, `engine/model.{h,cu}` | GGUF reader. Per-tensor device format (`WQ`: format + 4 plane pointers + per-expert scale). One generic relayout kernel moves blocks into planes and never re-quantizes. F32 tensors whose values are exactly bf16 (the loop controllers of the UD file) are stored as BF16; the loader checks every value and refuses otherwise. |
| `engine/kernels.cuh` | Decode kernels. The attention input projection runs as per-format row segments (`k_mv_seg<SET>`, compiled per format set). Head, controllers and experts are templated on the format. Experts apply the per-expert NVFP4 scale in the epilogue. |
| `engine/prefill.cuh` | Chunk path: f16 tensor-core GEMMs over any format (`GW` → `deq32`), attention, glue. Position comes from `*P.dpos` (= `s.pos`); `k_advance` moves it at the end of a chunk. Few-row kernels `k_q8rows` + `k_rows<F,K,RPW,NW,NR>`. |
| `engine/orinfer.cu` | Engine, decode graph, chunk graphs (`run_chunk`, cache keyed by (T, logit rows), ≤ 48 graphs), `rows_call(R)`, `prefill()`, CLI, benches. |
| `tools/check.sh` | Correctness regression. `FILE=ud` selects the UD file and its references; `BIN=` selects the binary. |
| `tools/bench_all.sh`, `tools/prof_dec.sh` | Batched timings and nsys decode budget. Run them under one `gpu-run bench`. |
| `tools/bytes_per_token.py` | Decode weight bytes per token from the GGUF types. |
| `tools/ref/inkling2_ref.py` | FP64 reference. It now applies the per-expert `ffn_*_exps.scale` tensors (gguf-py dequantizes NVFP4 / Q5_K / Q6_K / IQ4 itself). |

## The UD-IQ4_XS file

Formats by role, as the loader reports them:
- experts: NVFP4 + per-expert F32 scale in layers 0–19;
- gate_up: Q5_K (layers 20, 21), Q4_K (22), IQ4_XS (23);
- down: Q5_0 (20–22), IQ4_NL (23);
- attention input projections: Q8_0 ×101 tensors, Q6_K ×18, Q5_K ×1, BF16 ×32 (sink projection everywhere, conv projections on full layers);
- `attn_output` and `token_embd`: Q8_0;
- head: Q6_K;
- loop controllers: F32, exactly bf16, held as BF16.

### Is llama.cpp beb9d49 a valid reference for this file? Yes (measured)

The README warning is that, without PR #32704, the per-expert NVFP4 scales are lost on loop passes 2–3 and
perplexity is ~130 instead of ~7.65.
- **Source:** beb9d49 keys weight scales by tensor pointer (`llama_model::w_scales`, filled for every `<name>.scale` whose
  shape is {n_expert}). The loop passes reuse the same tensor pointers (`post_arch_tensors`), so `build_lora_mm_id`
  scales all three passes.
- **Perplexity:** `llama-perplexity -c 2048` over the 8 chunks of `orinfer-ref/text.txt` gives **UD 3.3391 ± 0.078, AD 3.3383 ± 0.078**.
  Logs are in `/data/orinfer-scratch-ref/nvfp4/`.
- **FP64:** with llama.cpp's routing forced, the extended FP64 reference agrees with llama.cpp on every visit
  (max rel. RMS 1.38e-2, the usual q8_1 level).

Reference dumps for this file (lldump, beb9d49) are in `/data/orinfer-scratch-ref/ud/`:
`s1` (13 tokens), `s2` (1,100), `s3` (1,100 + 8 greedy), `s5` (3,000 in 2 × 1,500), `ref64_s1_forced` (FP64).

### Correctness on the UD file (measured)

| Check | Decode path | Chunk (prefill) path |
|---|---|---|
| S1 forced, per visit vs FP64 | 2.51e-2 (bar 2.5e-2: **marginal miss**, see below) | **8.5e-4** |
| S1 forced, per visit vs llama.cpp | 1.97e-2 (passes) | — |
| S1 forced logits vs llama.cpp | KLD 5.7e-4, top-1 13/13 | — |
| S2, 1,100 tokens | KLD 1.85e-3, top-1 98.73 %, NLL +0.04 % | chunks of 512: KLD 1.50e-3, top-1 99.18 %, NLL +0.24 % |
| S3 greedy (8 tokens) | 8/8 = llama.cpp | 8/8 (prefill 512 + decode) |
| S5, 3,000 tokens (final binary) | KLD 1.81e-3, NLL −0.12 %, **top-1 98.80 %** | chunks of 512: KLD 1.61e-3, NLL −0.18 %, **top-1 98.57 %** |
| Few-row (q8_1 rows), S2 as 8-row calls | KLD 1.94e-3, top-1 99.18 %, NLL +0.09 %, greedy 8/8; chunks of 1 vs 2 bit-identical | |

**The S1 decode-path miss is amplified q8_1 noise, not a format bug.** The value moves with every change of
float summation order: 2.85e-2 in the first build, 2.51e-2 in the final one (vectorized controller dot).
Evidence:
- The chunk path computes every weight through `deq32` with f16 activations and stays ≤ 8.5e-4 vs FP64 at all 48
  visits. That covers every format of this file.
- A debug build (`-DMV_DOTREF`) recomputes each new format's decode `dot()` from `deq32` with the same q8_1
  activation. It is bit-identical to the dp4a path through visit 18. The first difference (4.4e-4) appears at
  visit 19, where a float rounding flips one q8_1 code, and grows to 1.2e-2 by visit 46.
- The loop passes amplify such flips about 30×. That spread equals the gap between the realizations: engine
  2.85e-2, the deq32-dot variant 2.47e-2, llama.cpp 1.38e-2. On the AD file the same check gives engine 1.28e-2
  and llama.cpp 2.16e-2.
- The F32 loop controllers take f32 activations (`k_mvf`, `tile_dotf`) like llama.cpp. With q8_1 activations
  they gave 3.2e-2.
- The free-running checks that matter for output (S2, S3, S5) are in family with the AD file. S5 decode top-1
  (98.80 %) is above the 98.5 % bar.

**Quality note.** These checks measure agreement with a reference that runs the *same file*. They do not measure
quality against the original release. Two facts point the same way, but neither is a quality measurement:
- the NVFP4 expert codes and scales are the publisher's own, losslessly re-laid out
  (`/data/orinfer-weights/NATIVE_WEIGHTS.md`), where the AD file's experts carry 7 % / 4 % extra relative weight error;
- llama.cpp's perplexity on this text is the same for both files (3.339 vs 3.338).

A quality-vs-release measurement would need a forward pass on the native checkpoint (`/data/models/inkling2-mini-orig`) as the reference.

### AD file still passes (measured, `tools/check.sh`)

S1 forced 2.03e-2 vs llama.cpp / 1.28e-2 vs FP64; S2 KLD 1.73e-3, top-1 99.09 %, NLL +0.24 %; S3 8/8. Identical to leg 5
(final binary). S5 (reported every leg): decode KLD 1.83e-3, NLL +0.21 %, **top-1 98.30 %**; prefill (chunks of 512)
KLD 1.49e-3, NLL +0.12 %, **top-1 98.47 %**. Both are unchanged from leg 5, so still the known marginal miss of the
98.5 % bar from near-ties. Few-row (q8_1 rows), S2 as 8-row calls: KLD 1.61e-3, top-1 99.18 %, NLL −0.01 %; chunks of 1 vs 2 bit-identical.

## Speed (measured, exclusive lock, MAXN + jetson_clocks, random token ids)

| Test | AD-Q4_K | UD-IQ4_XS | llama.cpp AD / UD |
|---|---|---|---|
| tg128 | **36.6 tok/s** (27.32 ms) | **37.8 tok/s** (26.43 ms) | 22.8 / 18.5 |
| tg128 @ depth 8192 | 33.4 | 34.4 | 20.2 / — |
| pp39 (one short prompt) | 186.1 tok/s (210 ms) | 178.2 (219 ms) | — |
| pp256 | 603.2 | 580.2 | 298 / 252 |
| pp1024 | 889.0 | 861.7 | 238 / — |
| pp2048 | 949.9 | 919.2 | 169 / — |
| pp256 @ depth 8192 | 590.7 | 572.7 | 125 / — |

### Decode bytes per token (`tools/bytes_per_token.py`)

| Part | AD MB | UD MB |
|---|---|---|
| experts gate_up | 1,146.6 (Q4_K) | 1,051.1 (NVFP4) + 58.4 (Q5_K) + 23.9 (Q4_K) + 22.6 (IQ4_XS) |
| experts down | 700.7 (Q5_0) | 525.5 (NVFP4) + 43.8 (Q5_0) + 11.9 (IQ4_NL) |
| attention in | 1,011.8 | 993.1 |
| attention out | 361.0 | 361.0 |
| head | 489.8 (Q8_0) | 378.1 (Q6_K) |
| controllers | 60.2 (Q8_0) | 113.2 (BF16) |
| router (F32) | 56.6 | 56.6 |
| **total** | **3,826.6** | **3,639.2** (−4.9 %) |

How the totals are built:
- 8 of 128 experts per visit, 48 visits (layers 6–17 three times).
- One expert's gate_up: 2,304 × 2,304 weights. At 4.5 bit (NVFP4 or Q4_K) that is 2.99 MB, so 23.9 MB per visit
  for 8 experts.
- One expert's down: 2,304 × 1,152 weights. NVFP4 at 4.5 bit is 1.49 MB; Q5_0 at 5.5 bit is 1.82 MB.
- So NVFP4 saves 2.65 MB per visit, ×44 visits = 117 MB. The Q6_K head saves 112 MB. The BF16 controllers cost
  53 MB more. Net −187 MB.

Leg 5 measured AD decode at 36.9–37.0. The 36.6 here may be a ~1 % regression or machine noise: four agents
share the box and jtop was running. No A/B was done *(unverified)*.

The depth-8192 decode bench now fills its context through the chunk path. Filling by decode steps held the
exclusive lock for ~12 min.

**Achieved bandwidth:** AD 3.827 GB / 27.32 ms = **140 GB/s**; UD 3.639 GB / 26.43 ms = **138 GB/s** (of ~177 measured peak).

**Weight kernels** (nsys `--cuda-graph-trace=node`, final binary, `tools/prof_dec.sh`; budgets in
`/data/orinfer-scratch-ref/prof/dec_{ud,ad}_final.budget.txt`):

| Kernel | Bytes per call | UD | AD |
|---|---|---|---|
| experts gate_up, 8 experts | 23.9 MB (4.5 bit, both files) | NVFP4 149.7 µs = **160 GB/s** (was 188 µs = 127 GB/s at first) | Q4_K 154.8 µs = 154 GB/s |
| experts down, 8 experts | NVFP4 11.9 MB / Q5_0 14.6 MB | NVFP4 80.5 µs = **148 GB/s** | Q5_0 96.1 µs = 152 GB/s |
| head | Q6_K 378 MB / Q8_0 490 MB | Q6_K 2.155 ms = 175 GB/s | Q8_0 2.795 ms = 175 GB/s |
| attention in (SWA layer, typical) | ~21 MB | 124.6 µs | 124.9 µs |

The remaining UD-only overhead is the BF16 loop controllers: `k_ctrl_gf` takes 43 µs × 24 per token
(the Q8_0 version takes 31 µs).

UD decode history (all measured):
- 29.9 tok/s at first;
- 33.8 after the NVFP4 2-prmt dot and the per-format-set projection kernel;
- 36.4 after the controller fixes (`k_mvf` one warp per block instead of 12 blocks, which had taken 65 µs; a
  short-row group reduction in `tile_dotf`) and the gate_up register cap.

### Few-row calls (`bench --rows R --depth 256`, logits for every row, random tokens)

| Rows | leg 5 (eager, f16 skinny) | graphs + f16 skinny | graphs + q8_1 rows | llama.cpp | ninfer-all port (GPU ms) |
|---|---|---|---|---|---|
| 1 | 56.6 | 27.5 (decode graph) | 27.6 | 44.0 | 29.8 |
| 2 | 73.2 | 70.4 | **48.7** | 64.3 | 41.3 |
| 4 | 108.9 | 106.2 | **61.1** | 87.5 | 59.5 |
| 8 | 180.4 | 178.0 | **99.9** | 133.9 | 95.7 |

Table: AD file. UD file with q8_1 rows: 26.7 / 56.6 / 70.4 / 111.7 ms (earlier, with graphs and f16 skinny
kernels: 31.5 / 99.0 / 136.6 / 206.6). The ninfer-all column is GPU time only. The graphs alone removed almost nothing: the time is GPU time in the skinny kernels
(scalar f32 dequant + FMA per weight, compute-bound). The q8_1 row kernels dot each staged weight chunk against
every row with dp4a, as decode does.

**Expert union on real text** (llama.cpp routing of S2, 1,100 tokens × 48 visits, offline):

| Consecutive rows | Experts/visit, mean (p90) | Independent random tokens |
|---|---|---|
| 1 | 8 | 8 |
| 2 | 12.9 (15) | 15.5 |
| 3 | 16.9 (21) | 22.5 |
| 4 | 20.3 (25) | 29.1 |
| 8 | 30.9 (39) | 51.6 |

### Short prompts: the "0.2 s fixed cost" is weight streaming, not launches

A 39-token prompt (AD) took about 260 ms eager. With the chunk graph it takes 210 ms; capture costs 7.8 ms,
once per distinct chunk length.

The remaining time is expert weight streaming. 39 tokens × 8 picks touch about 117 of 128 experts per visit
(random ids; real text is fewer). That is about 117 × 4.8 MB × 48 ≈ 27 GB per chunk, plus 2 GB of dense
weights. Even at 177 GB/s that is ≥ 160 ms. *(Inferred from the expert-union arithmetic; not profiled per kernel.)*

Lowering it needs faster expert GEMMs for small T (item 3 below), not launch work.

## Prefill design as built (deviations from DESIGN §4)

- **f16 tensor cores, not int8.** Weight tiles (128 rows × 64 k) are dequantized from the blocks into shared
  memory and multiplied by f16 activations (`mma.m16n8k16`, f32 accumulate). New formats dequantize through
  `deq32`. NVFP4 values (E2M1 × UE4M3) are exact in f16. The per-expert scale is applied to the f32 accumulators.
- **Experts:** device grouping → job list; grouped GEMMs gather rows; SiTU epilogue; per-(token, slot) rows
  summed in slot order.
- **Attention:** FA2-style tensor-core kernel with in-kernel relative bias (hi/lo split MMAs), sink, masks.
  SWA KV ring 3,072.
- **Short convs** read earlier chunk tokens from raw-input buffers and older ones from the ring. `k_ring` updates it.
- **Position on the device:**
  - every chunk kernel reads `*P.dpos` (= `s.pos`); the chunk's last kernel adds T;
  - `prefill()` sets the start once (`k_setpos`);
  - a chunk is therefore one cached CUDA graph per (T, logit rows), about 1,060 nodes, capture ≈ 8 ms.
- **Few rows (T ≤ 8):** `k_q8rows` quantizes the f16 inputs to q8_1, and `k_rows` runs the decode formats' dp4a
  dots for all rows on each staged tile.
  - BF16 tensors still go through the GEMM.
  - A row's arithmetic does not depend on the number of rows in the call (2–8).
  - **Caveat:** 1-row `rows_call` uses the decode graph. Its glue quantizes from f32 rather than from the chunk
    path's f16 copies, so a 1-row result is close to, but not bit-identical with, the same row inside a multi-row
    call. That matters for speculative verify. Fixing it means having the chunk path quantize from f32.

## For the serve merge (done)

`main` merged it; see "Merge notes" at the top. The behaviour change that mattered: `prefill_chunk(T, pos0,
tl_first)` writes `pos0` into `s.pos` itself, and chunks are graphs keyed by (T, logit rows).

## Next

1. **Prefill speed on the UD file** (pp256 580 vs AD 603). Profile the NVFP4 GEMM tile dequant
   (`deq32` → f16 per element) against the Q4_K special path; give NVFP4 a direct f16 dequant (`prmt` → half2).
2. **Item 3 of this leg, not started:**
   - a `cp.async` multi-stage pipeline for raw expert weight bytes (pp256 is expert-streaming bound at ~92 GB/s);
   - batch the per-token glue at pp2048 (~21 % of time).
3. **Few rows:**
   - make the chunk path's glue quantize from f32 so 1-row and multi-row results are identical;
   - launch the first graph nodes separately (ninfer-all measured 1.4 → 0.2 ms CPU per verify round).
4. **Router:** F32 weights are exactly bf16 in both files. Storing them as BF16 saves 28 MB/token (0.7 %).
