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

Everything from the three branches works on `main` on both weights files [M]:
- the text CLI, the image CLI, the engine regression checks and the vision checks against llama.cpp;
- the server test suites;
- live image requests through the OpenAI and Anthropic endpoints, and the web chat driven in a real browser.

The engine numbers equal scratch's, including the two known marginal misses (S1 decode-path vs FP64 on UD 2.513e-2;
S5 top-1 on AD 98.30 / 98.47 %). Speed is unchanged within noise. The service and scripts point at this worktree;
the service is stopped and disabled.
**Not run:** `e2e_real.py` on the AD file (UD only).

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

### Engine regression on `main`, both files [M]

Logs are in `/data/orinfer-main-ref/logs/`. The bars are unchanged.

| Check | AD (main) | AD (scratch STATUS) | UD (main) | UD (scratch STATUS) |
|---|---|---|---|---|
| S1 forced, per visit vs llama.cpp | 2.029e-2 | 2.03e-2 | 1.966e-2 | 1.97e-2 |
| S1 forced, per visit vs FP64 (bar 2.5e-2) | 1.282e-2 | 1.28e-2 | **2.513e-2 (marginal miss, known)** | 2.51e-2 |
| S1 forced logits vs llama.cpp | KLD 3.7e-4, top-1 13/13 | — | KLD 5.7e-4, top-1 13/13 | KLD 5.7e-4, 13/13 |
| S2, 1,100 tokens | KLD 1.732e-3, top-1 99.09 %, NLL +0.244 % | 1.73e-3, 99.09 %, +0.24 % | KLD 1.845e-3, top-1 98.73 %, NLL +0.038 % | 1.85e-3, 98.73 %, +0.04 % |
| S3 greedy, 8 tokens | 8/8 | 8/8 | 8/8 | 8/8 |
| S5 decode, 3,000 tokens (bar 98.5 %) | KLD 1.831e-3, NLL +0.210 %, **top-1 98.30 % (miss, known)** | same | KLD 1.808e-3, NLL −0.117 %, top-1 98.80 % | same |
| S5 prefill, chunks of 512 | KLD 1.491e-3, NLL +0.119 %, **top-1 98.47 % (miss, known)** | same | KLD 1.613e-3, NLL −0.180 %, top-1 98.57 % | same |

Every number equals scratch's to the printed digits. The two misses are the two documented in the scratch
handover; nothing new missed.

Commands: `tools/check.sh`, `FILE=ud tools/check.sh`, `FILE=ad tools/s5.sh`, `FILE=ud tools/s5.sh`.
`tools/s5.sh` is new on `main`: it is the procedure scratch ran by hand, as a script.

### Speed on `main` vs scratch [M]

Measured with `gpu-run bench tools/bench_all.sh {ud|ad} {dec|pp}`, MAXN + jetson_clocks, random token ids. The
scratch reference numbers were taken by the owner the same day.

| Test | UD main | UD scratch | AD main | AD scratch |
|---|---|---|---|---|
| tg128 | **37.67** tok/s | 37.71 | **36.42** | 36.44 |
| tg128 @ depth 8192 | 34.31 | 34.36 | 33.23 | 33.30 |
| pp256 | 580.4 | 581 | 603.6 | 604 |
| pp1024 | 860.6 | 863 | 893.5 | 892 |
| pp2048 | 919.6 | 921 | 952.4 | 952 |
| pp256 @ depth 8192 | 572.9 | — | 592.9 | — |
| pp39 | 178.4 | — | 186.3 | — |

All within −0.3 % … +0.2 %, i.e. run-to-run noise. **No regression from the merge.** The per-chunk host scan for
image ids costs nothing measurable.

### Server path speed [M]

Command: `gpu-run bench serve/tests/bench_server.py --weights {ud|ad}`. It starts server and engine in-process
and sends streaming HTTP requests on localhost.
- TTFT is client-side: request sent → first streamed token. It includes the server's JSON handling and, for
  images, the base64 transfer.
- Every prompt is cold. "cached" means a new prompt whose image embeddings come from the cache.

| | UD | AD |
|---|---|---|
| decode, 512-token generations | **37.2** tok/s | 36.0 |
| short text (~25-token prompt), TTFT | **275 ms** (engine side 233–247) | 265 ms |
| image 640×320 (128 tok), TTFT, first seen / cached | 484 / 460 ms (encode 40 ms) | 465 / 446 |
| image 1000×600 (375 tok) | 824 / 733 ms (encode 104 ms) | 798 / 707 |
| photo 3000×3002, 6.5 MB JPEG (4,032 tok) | 7.47 / 4.96 s (encode 2.48 s incl. JPEG decode + resize; prefill 880 tok/s) | 7.31 / 4.81 s |
| decode after the 4,059-position image prompt | 35.2 tok/s | 34.1 |

The server's decode speed equals the CLI bench: UD 37.2 at 512 tokens vs 37.7 for tg128, with the difference
being depth. Two serving costs for large images were found and fixed during this measurement:
1. the engine read stdin through `getline` on a stdio-synced `cin`, one character at a time. That cost about
   600 ms per 8.7 MB request line; it now reads 64 KB blocks;
2. the JSON string parser appended per character; it now appends runs in bulk.

The remaining server overhead for the 6.5 MB photo is about 0.2 s: Python JSON, base64 validation, SHA-256,
and the tokenize RPC. The image bytes still go to the engine twice (tokenize, then generate). That is a possible
future saving of about 0.1 s.

### Vision vs llama.cpp on `main`, both files [M]

Command: `FILE={ad|ud} tools/vision/verify_all.sh`. It runs the vision branch's five cases, 64 greedy tokens each,
effort 0.9.
- "hook": the engine fed llama.cpp's own image embeddings, compared with llama.cpp. For UD, the reference was
  regenerated with llama.cpp (vref) on the UD file.
- "e2e": the engine with its native encoder, end to end.

| Case (image tokens) | AD hook: greedy, KLD | AD e2e greedy | UD hook: greedy, KLD | UD e2e greedy |
|---|---|---|---|---|
| shapes (128) | 64/64, 4.75e-4 | 64/64 | 64/64, 1.02e-3 | 64/64 |
| photo (208) | 64/64, 3.06e-3 | 60/64 | 38/64*, 1.94e-3 | 38/64 |
| terminal (375) | 64/64, 1.26e-3 | 7/64 | 64/64, 1.19e-3 | 7/64 |
| two images (316) | 64/64, 2.31e-3 | 64/64 | 64/64, 2.11e-3 | 50/64 |
| Earth 3000×3002 (4,032) | 24/64*, 2.01e-3 | 11/64 | 29/64*, 1.74e-3 | 11/64 |

- The prompt layout is identical to llama.cpp's in all 10 runs.
- **AD equals the vision branch's table exactly** (the [B] table below).
- \* All divergences are near-ties:
  - AD Earth at step 24: llama.cpp log-probs −0.785 / −0.867;
  - UD photo at step 38: −0.996 / −1.139, where the engine's own two candidates are −1.067 / −1.037;
  - UD Earth at step 29: −0.902 / −0.912.
- The KLD band (1e-3 … 3e-3) is the same as the text path's.

Chat case (`tools/vision/chat_case.sh`, image then a follow-up, effort 0.2, vs llama-server `--mmproj`): **both
answers are token-identical (47 and 51 tokens) on both files.** The UD llama-server reference was generated on
`main` with `FILE=ud tools/vision/server_ref.sh`.

### Server on the real engine [M]

- `engine_vision_check.py` (new), **9/9 on both UD and AD**:
  - the server's prompt layout equals the CLI's for 3 cases;
  - 64 greedy tokens through serve mode equal the CLI's (64/64 ×3);
  - an image turn 2 from the prompt checkpoint equals cold: KLD 0, max |Δlogit| 0, 16/16; prefill 0.19 s vs 0.42 s;
  - cached embeddings equal a fresh encode: max |Δlogit| 0;
  - an image across the 2048 chunk boundary (rows 2017–2144) is answered correctly.
- `engine_reuse_check.py --long`, all paths pass on both files:
  - prompt checkpoint (ring and snapshot): bit-identical to cold;
  - live extension: KLD ~1e-11;
  - decode checkpoint: KLD 2.9e-3 (UD) / 3.6e-3 (AD), top-1 same. Greedy agreement is 6/16 on UD and 16/16 on AD.
    This is the documented decode-path (q8_1) vs prefill (f16) numerics difference, in the KLD class of the serve
    handover's 3.4e-3.
- `e2e_real.py` (UD, the server default): **all 15 checks pass** — chat, stream, multi-turn reuse, cancel, Anthropic,
  completions, tools, stop sequence, overflow, status. **Not run on AD**; the AD server path is covered by
  `engine_vision_check`, `engine_reuse_check` and `bench_server`.
- `check_template.py`: 10/10 identical to llama.cpp. `test_server.py` (mock): 32/32.

### Live tests over the LAN, through the systemd service [M]

These were run from the local machine against `http://192.168.0.84:8080`, on the final code, with the service
started by `orinfer-on` and stopped by `orinfer-off`. The whole service lifetime was held inside one
`gpu-run model` slot. **16/16 pass**:

| Test | Result |
|---|---|
| text completion | "Paris", decode 37.6 tok/s, TTFT 248 ms |
| streaming | client TTFT 0.40 s, 546 chunks, usage chunk |
| image via OpenAI (shapes, 128 tok) | correct description ("Red circle, green triangle, yellow rectangle… ORIN 2048"), `image_tokens` 128 |
| image via Anthropic (photo, 208 tok) | "A vintage New York Times front page… MEN WALK ON MOON" |
| two-turn chat, image in turn 1 | turn 1 TTFT 436 ms (cold, encode 27 ms); **turn 2 prompt_ckpt, 136 of 151 reused, 15 prefilled, `images_encoded` 0, `images_in_reused_prefix` 1, TTFT 212 ms** |
| same chat, changed effort (cold prompt) | **`images_cached` 1, `images_encoded` 0**, encode 0 ms |
| oversized image (10000×8000 px) | 400 "image too large: … 80.0 megapixels; the limit is 50" |
| large photo (3000×3002, 6.5 MB) | accepted, 4,032 tokens (downscaled), correct ("Blue Marble"), TTFT 7.2 s |
| 9 × 4,096-token images > ctx | 400 `context_length_exceeded`, "36908 prompt tokens (36864 of them for images…)" |
| malformed base64 (OpenAI, Anthropic) | 400 "the image data is not valid base64" |
| valid base64, not an image | 400 "cannot decode image" |
| remote URL (OpenAI, Anthropic) | 400 `remote_image_url_disabled`, tells the client to send a `data:` URL |

Script: `serve/tests/e2e_lan.py BASE_URL IMGDIR` (stdlib only; run from any machine; the images are the vision test images
from `/data/orinfer-vision-ref/img`, with the Earth photo saved as `earth.jpg`).

### Web chat, driven in a real browser [M]

The page was exercised in headless Firefox 160 through geckodriver (plain WebDriver), against the service through
an SSH tunnel on localhost. The tunnel is needed because the async clipboard API requires a secure context.
**16/16 pass**:
- the file picker, through WebDriver send-keys on the file input;
- **a real clipboard paste**: a PNG written to the system clipboard, then Ctrl+V;
- drag-and-drop: overlay shown, files attached; a non-image file is refused;
- thumbnails in messages, a lightbox with the full image, stats with image tokens and "(cached)";
- the second turn reuses the prefix;
- after a reload, messages and thumbnails persist and the full images are read back from IndexedDB, and the next
  turn reuses 514 positions.

Script: `serve/tests/webui_test.py BASE_URL IMGDIR OUTDIR` (needs geckodriver on port 4444; run it against
`http://127.0.0.1:PORT` for the clipboard test).

One limitation: drag-and-drop was dispatched as a synthetic `DragEvent` with a real `DataTransfer` holding the
files. That runs the same handlers, but no OS-level drag was performed.

### Server API tests, mock engine [M]

`serve/tests/test_server.py`: **32/32 pass**, both locally and on the Jetson. That is 27 before, minus the old
image-rejection test, plus one image-overflow test and 5 image tests. The image tests cover data URLs, string URLs,
`input_image`, Anthropic blocks and tool results, the cache and reuse counters, streaming usage, and every error
path. `check_template.py`: 10/10 conversations token-identical to llama.cpp.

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
