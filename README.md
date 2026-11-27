# orinfer: Inkling-2-Mini, GigaChat4 and Ornith on the Jetson AGX Orin

orinfer is a from-scratch CUDA inference engine for **Inkling-2-Mini**, a 26.4B mixture-of-experts model with
5.4B active parameters, on one Jetson AGX Orin 64 GB. It has three parts:

- the engine (`engine/`: a shared `core/` and the `inkling/` module): decode with CUDA graphs, tensor-core prefill and few-row calls, two weights files,
  speculative decoding with the publisher's DSpark drafter (`engine/inkling/spec*.cuh`, `drafter.cuh`; DFlash2 drafter and lookup drafting on branch `develop` / `core`) and a GPU sampler;
- image input (`engine/inkling/vision*`): a native CUDA vision tower;
- an HTTP server (`serve/`): OpenAI and Anthropic APIs plus a web chat.

Branch `main` (worktree `/data/orinfer-main`) merges the development branches: `scratch` (engine),
`vision` (images), `serve` (server) and `spec` (speculative decoding). `STATUS.md` holds the detailed state, with measured numbers and what
is still open. Everything below was re-verified on `main` on both weights files (see "Verified on `main`" in `STATUS.md`). This file is the short version.

Everything runs on the Jetson (`ssh orin@192.168.0.84`). The box is shared with other agents. Any run that
loads a model goes through `/data/locks/gpu-run` (see "Shared machine" below).

## Models (branch v0.2-rc)

Branch `v0.2-rc` (worktree `/data/orinfer-rc`) holds three model modules, one binary each. Each binary builds
from this tree. Integration notes and the code duplicated between modules are in `docs/v0.2-notes.md`. The sections
after this one describe the Inkling module.

| Model | Module | Files | Build (from the repo root) | Binary |
|---|---|---|---|---|
| Inkling-2-Mini (26.4B MoE) | `engine/inkling/` + `engine/core/` | `/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf` (default), `/data/models/Inkling-2-Mini-AD-Q4_K.gguf` | `GPU_RUN_GB=3 /data/locks/gpu-run build make -j6` | `build/orinfer` |
| GigaChat4-37B-A4B | `engine/gigachat4/` | `/data/models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf` (declare 28 GB), `/data/models/gigachat4-fp8-gguf/GigaChat4-37B-A4B-FP8-native.gguf` (declare 44 GB) | `GPU_RUN_GB=3 /data/locks/gpu-run build make -f engine/gigachat4/Makefile -j6 all full` | `build/g4/g4_full` |
| Ornith-1.5-35B-A3B | `engine/ornith/` | `/data/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf` (declare 24 GB), `/data/models/ornith-1.5-35b-a3b-fp8-gguf/Ornith-1.5-35B-A3B-FP8-native.gguf` (declare 41 GB) | `GPU_RUN_GB=3 /data/locks/gpu-run build make -f engine/ornith/Makefile -j6 all` | `build/orn/orn` |

Servers (one model on the box at a time; stop one before starting another):

| Model, file | Port | Start |
|---|---|---|
| Inkling, UD (default) | 8080 | `/home/user/tools/orinfer-on` (systemd service, runs `serve/server.py` from `/data/orinfer-main`); for this tree's binary, a copy of `serve/orinfer.json` with `engine`, `log` and `engine_log` pointing into `/data/orinfer-rc`, then `GPU_RUN_GB=24 /data/locks/gpu-run model python3 serve/server.py --config <copy>` |
| GigaChat4, Q4_K_M | 8101 | `GPU_RUN_GB=28 /data/locks/gpu-run model python3 /data/orinfer-g4s-out/bundles/1ab7680-q4/serve/server.py --config /data/orinfer-g4s-out/bundles/1ab7680-q4/g4serve.json` |
| GigaChat4, FP8 | 8102 | same with `1ab7680-fp8`, `GPU_RUN_GB=44` |
| Ornith, Q4_K_M | 8103 | `GPU_RUN_GB=24 /data/locks/gpu-run model python3 /data/orinfer-orns-out/bundles/d95dffe-q4/serve/run_server.py --config /data/orinfer-orns-out/bundles/d95dffe-q4/ornserve.json` |
| Ornith, FP8 | 8104 | same with `d95dffe-fp8`, `GPU_RUN_GB=41` |

The GigaChat4 and Ornith bundles hold frozen copies of the engine binary and HTTP server, built from `g4-spec` and
`ornith-spec`. The regressions below show that the binaries built from this tree give bit-identical logits. GigaChat4
and Ornith servers take a request field `speculation` (`auto` | `off`). With `auto` the model's own MTP block drafts
and one verify pass checks the drafts (lossless: greedy output is identical to plain decoding, sampled output keeps
the plain sampler's distribution).

Measured decode speed, tok/s, plain -> speculative, through the server at temperature 0 (5 tasks x 256 tokens,
exclusive hold, MAXN + `jetson_clocks`):

| Model | Q4_K_M (4-bit) | FP8 |
|---|---|---|
| GigaChat4-37B-A4B | 61.7 -> 64.4 | 38.5 -> 47.8 |
| Ornith-1.5-35B-A3B | 70.8 -> 84.3 | 38.6 -> 57.5 |

Inkling-2-Mini, UD file, recorded in `STATUS.md` (engine level, not through the server): plain tg128 37.8 tok/s;
speculative (DFlash2 + lookup, greedy, `seval`, 256 tokens) code / essay / facts 57.3 / 50.0 / 49.0 tok/s.

GigaChat4, first speculative round after a 30,000-token prompt (MTP cache catch-up): 0.19 s (Q4_K_M) / 0.13 s (FP8),
down from 8.7 / 17.4 s. The 1ab7680 bundles measured 61.5 -> 64.3 (Q4_K_M) and 38.4 -> 47.8 (FP8) at T = 0.

Regressions run on this tree (logs `/data/orinfer-rc-out/reg/`):

| Model, file | Check | Result |
|---|---|---|
| GigaChat4 Q4_K_M | `tools/g4/reg4.sh` (S1 forced + free logits, two greedy generations), sha256 | identical to `g4-spec` and to the verified `reg4/base` sums |
| GigaChat4 FP8 | `tools/g4/reg4.sh` with the FP8 file, sha256 | identical to `g4-spec` |
| GigaChat4 both files | `g4_full sgen`, 8 prompts x 256, greedy, gate and k1 | speculative == plain 8 / 8; token hashes and acceptance identical to `g4-spec` |
| Ornith Q4_K_M | S1 logits, attention kernels 1 and 2 (`tools/orn/job_regress.sh` commands) | bit-identical to the verified logits |
| Ornith FP8 | `orn runs` script of the FP8 check (S1 graph / block scales / eager, 400-token token path and chunk path + 32 generated) | 6 / 6 bit-identical to the verified logits |
| Ornith both files | `tools/orn/spec_check.py`, T = 0 and 0.5 | all checks passed (greedy == plain, same seed == same text) |
| Inkling UD | `tools/check.sh` (S1 forced, S2 1,100-token free run) | logits bit-identical to `core`; KLD 5.747e-4, top-1 98.73 % as recorded |

## Build

```bash
cd /data/orinfer-main
/data/locks/gpu-run build make -j6        # build/orinfer (about 2 min)
/data/locks/gpu-run build make vref lltmpl  # optional: llama.cpp reference tools used by the checks
```

The engine tokenizes with its own native tokenizer (`engine/tok/`, `make TOKENIZER=llama` = libllama instead) and
links `/data/llama.cpp/build/bin` only for libmtmd (used only with `--vision-encoder mtmd`) and stb_image. It does all model math itself. The sources are a shared core plus one module per model; the binary picks
the module from the GGUF's `general.architecture` (`docs/core-layout.md`).

## Weights

Both files work with every command.

| File | Experts | Decode (tg128) | Prefill (pp2048) |
|---|---|---|---|
| `/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf` (**server default**) | the publisher's NVFP4 codes, losslessly re-laid out | 37.7 tok/s | 920 tok/s |
| `/data/models/Inkling-2-Mini-AD-Q4_K.gguf` | Q4_K / Q5_0, re-quantized from the release | 36.4 tok/s | 952 tok/s |

Images also need `/data/models/mmproj-Inkling-2-Mini-Q8_0.gguf`. It is picked up automatically from next to
the model.

## Command line

```bash
M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf
G="/data/locks/gpu-run model"
$G ./build/orinfer $M gen -p "Give three tips for writing clear technical documentation."
$G ./build/orinfer $M gen --image photo.jpg -p "Describe this image."           # one or more --image
$G ./build/orinfer $M gen --image big.jpg --image-max-tokens 1024 -p "What is this?"
$G ./build/orinfer $M chat --effort 0.2               # interactive; "/image PATH" attaches an image to the next turn
$G ./build/orinfer $M gen -p "Write a haiku." --temp 0.8 --top-k 40 --top-p 0.95 --seed 7
```

- Common options: `--n` (max new tokens), `--ctx`, `--effort` (thinking effort, default 0.9), `--system TEXT`.
- Speculative decoding: `--spec auto` (default) or `--spec off`; `--spec-stats` prints rounds, acceptance and timings.
  Greedy output is the same either way. Sampling (`--temp`, `--top-k` <= 1024, `--top-p`, `--min-p`, `--seed`) runs
  on the GPU in both modes.
- Output: the model writes its reasoning first, then `<|message_model|><|content_text|>` and the answer.
  Speeds go to stderr.
- Image cost: one token per 40 × 40 pixels. Images above 4,096 tokens are downscaled to fit.

## Server

The server is a systemd service: `/etc/systemd/system/orinfer.service`, which runs `serve/server.py` from
this worktree. It is installed but **not enabled at boot**, because the model takes about 18 GB on a shared GPU.

```bash
/home/user/tools/orinfer-on       # start, wait until the model is loaded (~15 s)
/home/user/tools/orinfer-status   # state, weights, queue, last request's speed, image cache, memory
/home/user/tools/orinfer-off      # stop; frees the memory
```

The service listens on **port 8080 on all interfaces, with no API key**. Anyone on the LAN can use it. To
change that, set `"api_key"` or `"host": "127.0.0.1"` in `serve/orinfer.json`.

- Web chat: <http://192.168.0.84:8080/>. Images attach with the clip button, by pasting, or by dropping them
  onto the page.
- API base: `http://192.168.0.84:8080/v1`.

### Speculative decoding in the server

The server generates through speculative decoding by default: `"speculation": "auto"` in `serve/orinfer.json`
(`"off"` = plain decode steps). A request can override it with the extension field `"speculation": "auto" | "off"`.
At temperature 0 both modes return the same text; `timings.speculation` shows rounds, tokens per round and the accepted
fraction. `serve/README.md`, "Speculative decoding", has the details, the per-option table and the measured speeds.

### Which weights the server uses

`serve/orinfer.json` has `"weights": "ud"` (the default) or `"ad"`. Restart after changing it
(`orinfer-off; orinfer-on`). For a one-off foreground run, `server.py --weights ad` does the same.

**The `ud` default was picked by the agent that did the merge, not by the owner.** Reasons:

- decode is faster (37.7 vs 36.4 tok/s);
- the expert weights are the publisher's own NVFP4 codes, not a re-quantization.

The AD file prefills about 3 % faster. Both files pass the same correctness checks (see `STATUS.md`).

### Requests

Text:

```bash
H=http://192.168.0.84:8080
curl $H/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}], "reasoning_effort": "low"}'
```

An image through the OpenAI endpoint, as a `data:` URL:

```bash
IMG=$(base64 -w0 photo.jpg)
curl $H/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}},
    {"type": "text", "text": "Describe this image."}]}],
  "reasoning_effort": "low", "max_tokens": 1000}'
```

The same image through the Anthropic endpoint:

```bash
curl $H/v1/messages -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini", "max_tokens": 1000,
  "messages": [{"role": "user", "content": [
    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "'"$IMG"'"}},
    {"type": "text", "text": "Describe this image."}]}]}'
```

How images are handled:

- **Remote image URLs** (`http(s)://`) get a 400 that tells the client to send a `data:` URL. Fetching can be
  enabled with `"allow_remote_images": true`.
- **Usage:** `usage.prompt_tokens` includes the image tokens. `prompt_tokens_details.image_tokens` gives them
  separately. `timings` adds `encode_ms` and image-cache counters.
- **Errors:** an image that would overflow the context gets 400 `context_length_exceeded`, and the message
  counts the image tokens.
- **Embedding cache:** the engine keeps image embeddings in a bounded cache keyed by content hash. A multi-turn
  chat does not re-encode its images, and prefix reuse works across turns that contain images.

`serve/README.md` documents the full API, the config fields and the engine protocol.

## Checks

Run these from `/data/orinfer-main`. Each script takes its own `gpu-run` slot.

| What | Command |
|---|---|
| engine regression (S1 / S2 / S3) | `tools/check.sh`, `FILE=ud tools/check.sh` |
| 3,000-token free-running check (S5) | `FILE=ad tools/s5.sh`, `FILE=ud tools/s5.sh` |
| images in graph-captured chunks = eager | `gpu-run model build/orinfer $M graphcheck --tokens SEQ --emb EMB` (vref outputs) |
| vision vs llama.cpp | `FILE=ad tools/vision/verify_all.sh`, `FILE=ud ...`; `tools/vision/chat_case.sh` |
| server API (mock engine, no GPU) | `python3 serve/tests/test_server.py` |
| server on the real engine | `serve/tests/e2e_real.py`, `engine_reuse_check.py --long`, `engine_vision_check.py --file ud` (under `gpu-run model`) |
| chat template vs llama.cpp | `/data/venv/bin/python serve/tests/check_template.py` |
| speed | `/data/locks/gpu-run bench tools/bench_all.sh {ud\|ad} {dec\|pp\|rows}` |

## Shared machine

`/data/locks/README.txt` has the full protocol. In short:

- `gpu-run bench CMD`: timings you will report (exclusive, taken before the model loads);
- `gpu-run model CMD`: any other run that loads a model;
- `gpu-run build CMD`: builds (`make -j6` at most).

Do not keep a loaded model idle. Stop the service (`orinfer-off`) before benchmarking. The service itself does
not take a `gpu-run` slot, because the user starts it deliberately.

## Layout

| Path | What |
|---|---|
| `engine/main.cu` | picks the model module from the GGUF architecture (`inkling2_loop` → Inkling) |
| `engine/core/` | model-independent: GGUF reader, weight formats (`fmt.h`), decode matvec formats (`mv.cuh`), tokenizer interface and its libllama backend, lookup drafting, JSON |
| `engine/inkling/ink_engine.cu` | Inkling engine (decode graph, chunk graphs, `prefill` / `prefill_seq`), CLI (`ink::cli_main`), benches |
| `engine/inkling/ink_kernels.cuh`, `ink_prefill.cuh` | decode kernels, chunk path |
| `engine/inkling/ink_model.{h,cu}` | Inkling constants, weights, GGUF loader (both files) |
| `engine/inkling/ink_verify*.cuh`, `drafter.cuh`, `dflash2.cuh`, `spec*.cuh`, `spec_*.h` | speculative decoding: verify rows, DSpark and DFlash2 drafters, gate, cost tables |
| `engine/inkling/vision.{h,cpp}`, `vision_enc.{h,cu}`, `mm.h` | image decode, preprocessing, CUDA vision tower, mixed prompts |
| `engine/inkling/serve.cuh` | `orinfer MODEL serve`: resident engine for the server (prefix reuse, image cache) |
| `serve/` | HTTP server, web chat, config, systemd unit, scripts, tests |
| `tools/` | checks, benches, references (`ref/`, `llref/`, `vref/`, `vision/`) |
| `DESIGN.md`, `PROFILE.md` | engine design and profiling notes from the scratch track |
