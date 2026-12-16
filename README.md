# orinfer — a from-scratch CUDA inference engine for four MoE models on one Jetson AGX Orin

orinfer runs four large mixture-of-experts models on a single **Jetson AGX Orin 64 GB** (JetPack 7.2 / L4T R39.2,
CUDA 13.2, compute capability 8.7): **Inkling-2-Mini (26.4B)**, **GigaChat4-37B-A4B**, **Ornith-1.5-35B-A3B** and
**Qwen4-35B-A3B**. No PyTorch and no TensorRT: GGUF weights, hand-written CUDA kernels, whole-token CUDA graphs, tensor-core prefill
and lossless speculative decoding. An HTTP server with OpenAI and Anthropic APIs and a web chat is included.

Measured against llama.cpp on the same machine, same GGUF files (256 generated tokens, temperature 0):

| Model | Decode, tok/s (ours / llama.cpp) | Prefill, tok/s (ours / llama.cpp) |
|---|---|---|
| Inkling-2-Mini, UD-IQ4_XS | 43.0 / 17.5 +spec (35.9 / 17.7 plain) | 666 / 171 |
| GigaChat4-37B-A4B, Q4_K_M | 66.2 / 41.2 at 1k → 50.0 / 33.2 at 256k | 1 194 / 663 at 1k → 339 / 153 at 256k |
| Ornith-1.5-35B-A3B, Q4_K_M | 76.3 / 58.6 at 1k → 19.3 / 19.2 at 256k | 1 435 / 821 at 1k → 501 / 473 at 256k |
| Qwen4-35B-A3B, UD-Q4_K_XL | 59.8 / 43.1 +spec (46.8–47.0 / 31.4 plain) at 1k → 51.2 / 32.0 +spec (39.7 / 21.3 plain) at 256k | 1 155 / 663 at 1k → 677 / 589 at 256k |
| Qwen4-35B-A3B, **Swift Q4_K_XL** (current defaults) | **102.5** +spec (46.7 plain) at 1k → 66.3 at 8k → 70.2 at 32k → 73.9 at 256k⁵ | 1 311 at 1k → 934 at 64k → 663 at 256k |

The full four-depth tables are below. Everything was measured on this box with `jetson_clocks` and an exclusive GPU.

## Quick start

```bash
# 1. models and trees under the data root; override it if yours is elsewhere (see "Data root")
export DATA=/data
export MODELS=$DATA/models

# 2. build: everything, or one module at a time
make -j12                                              # all four modules
make -f engine/inkling/Makefile    -j12                # Inkling  -> build/orinfer
make -f engine/gigachat4/Makefile  -j12 all full       # GigaChat -> build/g4/g4_full
make -f engine/ornith/Makefile     -j12 all            # Ornith   -> build/orn/orn
make -f engine/qwen4/Makefile      -j12                # Qwen4    -> build/q4/q4

# 3. run a greedy generation
./build/orinfer        $MODELS/Inkling-2-Mini-UD-IQ4_XS.gguf gen -p "Write a haiku about the sea."
./build/g4/g4_full     gen --model $MODELS/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf --raw -p "def fact(n):" -n 128
./build/orn/orn        gen --model $MODELS/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf -p "Explain attention."
./build/q4/q4          gen --model $MODELS/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -p "Explain attention."
```

Each binary takes `MODEL.gguf` as its first argument. Memory: declare more than the weights need (see the table);
GigaChat4 Q4 needs ~28 GB, its FP8 file ~44 GB, Ornith Q4 ~24 GB, FP8 ~41 GB, Inkling ~21 GB, Qwen4 ~28 GB.

## Models and builds

| Model | Module | Weights (under `$MODELS`) | Declare | Build | Binary |
|---|---|---|---|---|---|
| Inkling-2-Mini (26.4B MoE, 5.4B active) | `engine/core/` + `engine/inkling/` | `Inkling-2-Mini-UD-IQ4_XS.gguf` (default), `Inkling-2-Mini-AD-Q4_K.gguf` | 21 GB | `make -f engine/inkling/Makefile -j12` | `build/orinfer` |
| GigaChat4-37B-A4B (MoE, MLA + GDN) | `engine/gigachat4/` | `gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf`, `gigachat4-fp8-gguf/GigaChat4-37B-A4B-FP8-native.gguf` | 28 / 44 GB | `make -f engine/gigachat4/Makefile -j12 all full` | `build/g4/g4_full` |
| Ornith-1.5-35B-A3B (MoE) | `engine/ornith/` | `ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf`, `ornith-1.5-35b-a3b-fp8-gguf/Ornith-1.5-35B-A3B-FP8-native.gguf` | 24 / 41 GB | `make -f engine/ornith/Makefile -j12 all` | `build/orn/orn` |
| Qwen4-35B-A3B (MoE, GDN + sparse attention, hyper-connections) | `engine/qwen4/` | `qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (+ split 2, the per-layer token table, read through the page cache) | 28 GB | `make -f engine/qwen4/Makefile -j12` | `build/q4/q4` |

Images for Inkling also need `mmproj-Inkling-2-Mini-Q8_0.gguf` next to the model (picked up automatically); Qwen4 takes `mmproj-Qwen4-35B-A3B-BF16.gguf` through the server config.
The engine tokenizes with its own native tokenizer (`engine/tok/`; `make TOKENIZER=llama` uses libllama instead) and
does all model math itself.

## Speculative decoding

All four engines draft and then verify whole rows, so the generated text is **identical to plain decoding** by
construction (greedy: bit-identical; sampled: the same distribution). Drafters:

- Inkling: the publisher's DSpark drafter, plus DFlash2 and lookup drafting on `develop`.
- GigaChat4, Ornith and Qwen4: the model's own MTP head (GigaChat's MTP cache is filled over the prompt through the chunk
  path; the gate amortises that one-time fill over the request, so short generations at long prompts stay plain).
- Qwen4 also drafts with a hybrid suffix/n-gram proposer on repeated text and, behind `--drafter dflash2`, with the
  RadixArk DFlash2 block-8 drafter (greedy only). Its MTP default is adaptive and temperature-aware — see the Qwen4
  section below.

```bash
./build/g4/g4_full  gen --model MODEL.gguf --raw -p "..." -n 128 --spec auto   # default; --spec off to compare
./build/orn/orn     gen --model MODEL.gguf -p "..." --spec off
```

`--spec-stats` (Inkling) and the HTTP `timings.speculation` field show rounds, tokens per round and acceptance.

## Benchmarks (JetPack 7.2, `jetson_clocks`, exclusive GPU)

Decode, 256 tokens, temperature 0. `+spec` = speculative decoding. `llama` = llama.cpp, same files, `-ngl 99 -fa on`.

| Model | Depth | ours | ours +spec | llama | llama +spec | ours / llama |
|---|---|---|---|---|---|---|
| Ornith Q4_K_M | 1 024 | 70.5 | **76.3** | 45.2 | 58.6 | 1.56× |
| | 8 192 | 65.3 | **66.3** | 43.5 | 49.6 | 1.50× |
| | 65 536 | **41.9** | 41.9 | 33.8 | 63.0¹ | 1.24× |
| | 256 000 | **19.3** | 19.3 | 19.2 | 40.1¹ | 1.005× |
| Ornith FP8 | 1 024 | 38.5 | **52.0** | 25.5 | 33.4 | 1.51× |
| | 8 192 | 37.1 | **47.7** | 24.9 | 41.3 | 1.49× |
| | 65 536 | 27.6 | **28.3** | 21.3 | 27.2 | 1.30× |
| | 256 000 | 15.4 | **16.2** | 14.4 | 28.4¹ | 1.07× |
| GigaChat4 Q4_K_M | 1 024 | 61.7 | **66.2** | 31.2 | 41.2 | 1.98× |
| | 8 192 | 60.5 | **62.4** | 30.6 | 54.3 | 1.98× |
| | 65 536 | **57.5** | 57.5² | 28.3 | 30.4 | 2.03× |
| | 256 000 | **50.0** | 50.0 | 22.7 | 33.2 | 2.20× |
| GigaChat4 FP8 | 1 024 | 38.5 | **45.1** | 22.6 | 31.0 | 1.70× |
| | 8 192 | 38.0 | **53.3** | 22.3 | 35.4 | 1.70× |
| | 65 536 | 36.9 | **40.1** | 21.1 | 22.4 | 1.75× |
| | 256 000 | **33.7** | 33.7² | 17.9 | 26.5 | 1.88× |
| Inkling UD-IQ4_XS | 1 024 | 35.9 | **43.0** | 17.7 | 17.5 | 2.03× |
| | 8 192 | 34.2 | **42.1** | 16.7 | 16.5 | 2.05× |
| | 65 536 | 25.0 | **31.9** | 11.7 | 11.5 | 2.14× |
| Qwen4 UD-Q4_K_XL | 1 024 | 46.8 | **59.8**³ | 31.4 | 43.1 | 1.49× |
| | 8 192 | 45.7 | **57.8**³ | 30.9 | 45.4 | 1.48× |
| | 65 536 | 44.0 | **55.0**⁴ | 27.7 | 36.9 | 1.59× |
| | 256 000 | 39.7 | **51.2**⁴ | 21.3 | 32.0⁴ | 1.86× |
| **Qwen4 Swift Q4_K_XL** | 1 024 | 46.7 | **102.5**⁵ | — | — | — |
| | 8 192 | 45.4 | **66.3**⁵ | — | — | — |
| | 65 536 | — | **60.9**⁵ | — | — | — |
| | 256 000 | — | **73.9**⁵ | — | — | — |

Prefill (prompt processing), tok/s:

| Model | 1 024 | 8 192 | 65 536 | 256 000 |
|---|---|---|---|---|
| Ornith Q4 | **1 435** / 821 (1.75×) | **1 375** / 868 (1.58×) | **995** / 736 (1.35×) | **501** / 473 (1.06×) |
| Ornith FP8 | **1 465** / 811 (1.81×) | **1 404** / 867 (1.62×) | **1 009** / 741 (1.36×) | **505** / 475 (1.06×) |
| GigaChat4 Q4 | **1 194** / 663 (1.80×) | **944** / 590 (1.60×) | **657** / 353 (1.86×) | **339** / 153 (2.22×) |
| GigaChat4 FP8 | **1 223** / 649 (1.88×) | **966** / 584 (1.65×) | **666** / 356 (1.87×) | **342** / 157 (2.18×) |
| Inkling UD-IQ4_XS | **666** / 171 (3.9×) | **657** / 120 (5.5×) | **470** / 39 (12.1×) | — |
| Qwen4 UD-Q4_K_XL | **1 155** / 663 (1.74×) | **1 153** / 709 (1.63×) | **918** / 660 (1.39×) | **677** / 589 (1.15×)⁴ |
| **Qwen4 Swift Q4_K_XL** | **1 311** | **1 299** | **934** | **663** |

¹ Ornith's llama.cpp +spec figure at 65k/256k was measured on degenerate, repeating output: the drafter then predicts the next token almost perfectly (our own acceptance on that text is 87.5%), so the number inflates to 63 while the text loops. On prose the 65k acceptance is 21–67% and each drafted row costs 0.52–0.59 of a plain step, so speculation is a loss and our gate keeps the request plain (41.9 = plain decode).
² GigaChat4 Q4 at 65k and FP8 at 256k: speculation is a loss there, so the gate keeps the request plain.
³ Qwen4 at 1k / 8k: through the HTTP server (bundle 2fc8470, one run per cell). Qwen4's llama.cpp +spec is MTP with n-max 1 (its best setting at 1k). llama.cpp's MTP text for Qwen4 is not identical to its own plain text (18/32 leading tokens at 65k); ours is.
⁴ Qwen4 at 65k / 256k: through the HTTP server (bundle 2fc8470; `--ctx` 66 560 / 257 024, one run per cell; peak memory of the engine process 33.0 / 38.7 GB, llama-server VmHWM 45.6–46.2 GB including mapped file pages). The QSA block selection that grows with depth runs on all SMs in decode, and the gate counts its measured cost per row, so `auto` drafts at depth (63% acceptance at 65k). The 256k prompt repeats its source text after ~161k tokens, so every drafter accepts almost everything there (ours 89% at b601917, llama.cpp 100%) and the +spec figures at 256k are optimistic for prose. A planted fact at positions 19k and 76k of 65k / 255k prompts is recalled by both engines.

⁵ Qwen4 Swift Q4_K_XL is the current configuration: 2-bit draft screen, temperature-aware adaptive stop (T=0 thr 0.50 / dmax 5; T>0 thr 0.45 / cap 3), hybrid suffix/n-gram drafting, cache-only catch-up, prefix cache. Greedy; T=1.0 (top_p 0.95, top_k 20): 1k 71.3, 8k 56.5, 32k 57.1, 256k 66.2. The llama.cpp column was not re-measured on this fine-tune — the UD-Q4_K_XL rows above keep the original comparison. The 256k prompt ends in templated code, so its acceptance is high (95.9 %) and the 256k +spec figure is optimistic for prose.

Inkling at depth is detailed in [docs/inkling-bench.md](docs/inkling-bench.md).

Caveats: the GigaChat4 FP8 runs use the publisher's native FP8 weights, llama.cpp its Q8_0 conversion — not the
same weights; on Ornith the llama.cpp text diverges from ours at token 3–8.

## Qwen4: current defaults (Swift Q4_K_XL)

The Qwen4 rows above (UD-Q4_K_XL) are the first-release configuration. Since then the engine's defaults were reworked
— no arithmetic change, the greedy output is still bit-identical to plain decode — and on the Swift-Qwen4-35B-A3B
Q4_K_XL file (a fine-tune, 3.06 GB/token) the numbers are:

| depth | greedy | T=1.0 | prompt |
|---|---:|---:|---|
| 1k | **102.5** | 71.3 | docs |
| 8k | 66.3 | 56.5 | docs |
| 16k | 69.6 | 51.0 | docs |
| 32k | 70.2 | 57.1 | docs |
| 64k | 60.9 | 51.7 | docs (code: 68.2 / 61.3) |
| 128k | 68.4 | 62.6 | code |
| 256k | 73.9 | 66.2 | code (templated tail: acceptance inflated) |

- **Speculation:** adaptive MTP with a temperature-aware policy. At T=0 the draft stops when the draft head's
  probability falls below 0.50 and may go up to 5 drafts; at T>0 the threshold is 0.45 with at most 3 drafts — the
  head's probability overestimates acceptance at temperature. The draft head is a 2-bit screen of all 248,320 rows
  with exact rescoring of the top 384 (1.54 ms/step, was 2.31). A hybrid suffix/n-gram proposer (8-grams, up to 4
  tokens) takes over on repeated text: 118.8 tok/s on a repeated JSONL prompt, neutral on prose and code.
- **Round:** catch-up is cache-only (0.43 ms, was 1.28), commit 0.85 ms. Verify R=2/3/4 = 24.7/28.3/31.6 ms; R=5..7
  exist behind `--dmax` and pay only where acceptance holds (1k). The round at 1k is 45.8 ms for 4.64 tokens.
- **Context:** F16 KV to 262,144 (`--ctx`); a prompt/prefix cache (`--prefix-memory-gib`, serve default 2 GiB) turns
  an 8k prompt's 8.6 s into 0.009 s; `--kv fp8` halves the KV (3.86 -> 1.93 GiB at 131k) and loads `--ctx 1048576`
  (512k prefill 2,341 s, the QSA scan is quadratic); `--kv i8|q3|q2` exist but fail the KLD gate.
- **Prefill:** 1 311/1 415/1 299 tok/s at 1k/2k/8k (f16 pre-dequant of the dense weights, cp.async 128x128 GEMMs,
  fused hc epilogue), 934/817/663 at 64k/128k/256k, where attention rather than the experts dominates.
- **Gates:** `q4 vtest` 81/81; `q4 spec --check` IDENTICAL 256/256 at 1k and 8k; the default path's KLD is unchanged.
  Quality-affecting paths are opt-in: `--prefill-int8` (+0.046 KLD), `--vi8 dense|expert|all` (+0.027), `--drafter
  dflash2` (block-8 DFlash2, greedy only: 82.2 tok/s at 1k, 38.0 at 8k).

## Model benchmark screenshots

Four local models driven through DeepSeek Harness in headless mode with full machine access (one run each; Qwen4's
horse needed a second run, see `docs/bench/browser-os/README.md`).
Each wrote a single-file "Browser OS" (taskbar, clock, Start menu, Notes with localStorage, Calculator, Paint,
draggable windows) and a low-poly galloping-horse three.js scene.

**Browser OS** — each app with its Paint window drawing "LocalLama" and a heart:

| Inkling-2-Mini | GigaChat4 | Ornith-1.5 | Qwen4 |
|---|---|---|---|
| <img src="docs/bench/browser-os/inkling-2-mini.png" width="420"> | <img src="docs/bench/browser-os/gigachat4.png" width="420"> | <img src="docs/bench/browser-os/ornith.png" width="420"> | <img src="docs/bench/browser-os/qwen4.png" width="420"> |

**Galloping horse** — low-poly three.js scene with a seamless loop, shadows and orbit controls:

| Inkling-2-Mini | GigaChat4 | Ornith-1.5 | Qwen4 |
|---|---|---|---|
| <img src="docs/bench/horse/inkling-2-mini.png" width="420"> | <img src="docs/bench/horse/gigachat4.png" width="420"> | <img src="docs/bench/horse/ornith.png" width="420"> | <img src="docs/bench/horse/qwen4.png" width="420"> |

The harness, prompts and checkers live outside this repository (on the Orin: \`/data/tests\`, \`~/.dsh/profiles\`).

## Advanced agentic tests (75-minute runs)

Three from-scratch engineering tasks, one per role, each graded by a hidden automatic checker that imports or
compiles the deliverable. Unlike the UI tasks above, the model has to design an algorithm, write it, test it and
debug it inside one session.

| role | deliverable | what it must contain |
|---|---|---|
| CV engineer | `homography.py` | interest-point detector, rotation/scale-tolerant descriptors with a ratio test, RANSAC, DLT refinement, panorama stitch — numpy only, no OpenCV/scipy |
| simulations engineer | `euler1d.py` | 1-D compressible Euler: HLLC flux, MUSCL reconstruction with a TVD limiter, second-order time integration, exact `t_end` |
| embedded engineer | `proto.c`, `proto.h` | C11, no heap, no floating point, 128-byte stack: SPSC ring buffer, COBS/CRC-16 framing with a byte-wise decoder state machine, Q15 PID with anti-windup |

The checkers are calibrated against reference solutions (32/32, 36/36, 29/29) and against deliberately broken
variants (detector without rotation invariance 26/32, first-order solver 18/36, one wrong decoder rule 15/29), so a
pass means the deliverable works, not that the checks are lenient.

Conditions, identical for all four models: 4-bit weights, one server at a time, the same prompts; a 131,072-token
context and a 16,384-token output cap for every model; 75 minutes of wall clock per task, with automatic
continuation after an output-limit cut-off (the model is shown the last lines of its cut-off response and told to
act); web tools disabled; each run isolated in its own workspace. One run per cell.

| model | CV /32 | simulations /36 | embedded /29 | total /97 |
|---|---|---|---|---|
| Qwen4-35B-A3B, UD-Q4_K_XL | **7** (4/20 pairs, 3 stitch checks) | 4 | **29** | **40** |
| GigaChat4-37B-A4B, Q4_K_M | 0 | 4 | 12 | 16 |
| Inkling-2-Mini, UD-IQ4_XS | 3 (2/20, 1) | 4 | 0 | 7 |
| Ornith-1.5-35B-A3B, Q4_K_M | 0 | 0 | 1 | 1 |

- Only Qwen4 solved a task end to end: the embedded deliverable passes all 29 checks (strict compile with
  `-Wall -Wextra -Werror -mgeneral-regs-only`, two-thread ring buffer, COBS edge cases, decoder error codes, CRC,
  Q15 PID with saturation and extreme values) — in 50 minutes and 47 steps, before the cap.
- No model solved the solver. The 4/36 shared by three models are the four runtime checks: the code runs, but the
  solution contains NaN or does not converge under refinement.
- CV separates the models: Qwen4 registers 4 of 20 pairs to 0.3–0.8 px and fails the rest (degenerate or wrong
  homography); Inkling passes 2 pairs; GigaChat4 and Ornith return no usable homography (0/20).
- Working style matters as much as size: on the embedded task Ornith produced 241k output tokens in 13
  continuations, never ran a test and never compiled its code; Inkling produced no files at all in the same cell.
  GigaChat4 got the ring buffer and the CRC (12/29) but no COBS, decoder or PID.
- One run per cell: differences of a few points are not significant; the total is a coarse summary, not a ranking.

Per-run detail (one run per cell; wall clock, generated tokens, the model's own test runs and the deliverable):

| model | task | score | wall | generated | own tests | deliverable |
|---|---|---|---|---|---|---|
| Qwen4 | embedded | 29/29 | 50:34 | 169k | 13 | `proto.c` 498 + `proto.h` 65 |
| Qwen4 | CV | 7/32 | 75:00 | 211k | 62 | `homography.py` 484 |
| Qwen4 | simulations | 4/36 | 75:01 | 222k | 32 | `euler1d.py` 161 |
| GigaChat4 | embedded | 12/29 | 75:00 | 255k | 19 | `proto.c` 385 + `proto.h` 60 |
| GigaChat4 | CV | 0/32 | 75:00 | 162k | 39 | `homography.py` 732 |
| GigaChat4 | simulations | 4/36 | 52:15 | 179k | 23 | `euler1d.py` 428 |
| Inkling-2-Mini | CV | 3/32 | 75:01 | 153k | 87 | `homography.py` 515 |
| Inkling-2-Mini | simulations | 4/36 | 75:01 | 162k | 21 | `euler1d.py` 135 |
| Inkling-2-Mini | embedded | 0/29 | 75:00 | 187k | 0 | no files |
| Ornith-1.5 | simulations | 0/36 | 75:01 | 179k | 73 | `euler1d.py` 232 |
| Ornith-1.5 | CV | 0/32 | 75:00 | 145k | 61 | `homography.py` 567 |
| Ornith-1.5 | embedded | 1/29 | 75:00 | 242k | 0 | `proto.c` 164 + `proto.h` 83 |

The tasks, prompts and checkers live outside this repository (on the Orin: `/data/tests/adv3`, `~/.dsh/profiles`).

## Server

One model resident behind an OpenAI/Anthropic-compatible API plus a web chat (`serve/`):

```bash
python3 serve/server.py --config serve/orinfer.json      # port 8080, Inkling by default
```

Qwen4 runs as a bundle on port 8105 (image input included): `bash tools/q4/make_bundle.sh`, then
`python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json` (see `engine/qwen4/STATUS.md`).

The server supports per-request `"speculation": "auto" | "adaptive" | "off"`, image input (`data:` URLs), prefix
reuse and a bounded image-embedding cache. `serve/README.md` documents the API and the config.

## Data root

All commands and configs assume the data root **`/data`** (`/data/models`, `/data/locks`, ...). On a box where the
models live elsewhere, symlink it once:

```bash
sudo ln -s /path/to/models-root /data   # example
```

The `DATA` and `MODELS` variables in the commands above are conveniences only; the binaries take paths as arguments.

### Qwen4 on a fresh checkout

Some Qwen4 defaults point at paths on the author's box. Each has an override:

- **Build:** `engine/qwen4/Makefile` takes `stb_image.h` from `STB` (default `/data/ref-qwen4-llama/vendor/stb`). Point it at a directory (path without spaces) that holds `stb_image.h`: `make -f engine/qwen4/Makefile -j12 STB=/path/to/stb`.
- **Model:** `--model` defaults to a path under `/data/models/qwen4-35b-a3b/`. Pass `--model FILE-00001-of-00002.gguf`. The per-layer token table is read from split 2, found by replacing that suffix with `-00002-of-00002.gguf`; if the file is named or placed differently, pass `--ple FILE`.
- **Draft head:** used only when the MTP drafter is loaded (`q4 spec`, or `q4 serve --spec off|auto`; `--spec none` does not load it). `--dh-rank F` selects a reduced MTP draft head; without it the draft head is the full output head (a working baseline, but not the benchmark configuration). `F` must hold all 248,320 token ids as int32 in rank order (best first); the first `--dh-n` of them are used (`q4 serve` default 65,536, `q4 spec` 32,768). `--dh-lo nv4|screen|screen4|screen2|screen3` (`q4 spec`, `q4 serve`) builds a low-bit copy of that table at load
  and drafts from it; `screen` (the default) uses a 2-bit screen of all rows and exactly rescores the top 384 on the
  Q6_K rows, so the drafted tokens are unchanged (STATUS-drafter-fp8.md §F, §R). `--dmax N` caps the adaptive depth,
  `--adapt-thr` sets the stop probability, `--prefix-memory-gib G` the prefix cache.
- **HTTP server:** `tools/q4/serve/run_server.py` uses the server directory named by `ORINFER_SERVE`, else a `server.py` next to it, else `/data/orinfer-gserve/serve` (the `gigachat4-serve` branch checkout).

## Reproducing the numbers

All measurements were taken on an otherwise idle box with `jetson_clocks` and an exclusive GPU. If your machine runs
other jobs, serialize the model loads yourself (a `flock` around the command is enough); otherwise memory pressure
and the timings will differ.

## Layout

| Path | What |
|---|---|
| `engine/core/` | model-independent core: GGUF reader, weight formats, decode matvec formats, tokenizer, lookup drafting, JSON |
| `engine/inkling/` | Inkling engine, kernels, chunk path, vision tower, speculative decoding (DSpark/DFlash2), server binding |
| `engine/gigachat4/` | GigaChat4 engine: GDN + sparse MLA, tensor-core prefill, MTP drafter and its gate, server |
| `engine/ornith/` | Ornith engine: attention v3 for long context, tensor-core prefill, MTP drafter and its gate, server |
| `engine/qwen4/` | Qwen4 engine: hyper-connections, PLE, QSA block selection, tensor-core prefill, MTP drafter and its gate, vision tower, server |
| `serve/` | HTTP server, web chat, config, tests |
| `tools/`, `bench/` | checks, benches, reference tooling |
| `STATUS.md`, `DESIGN.md`, `PROFILE.md`, `engine/*/STATUS*.md` | measured state, design notes, per-module status |

## Documentation

- `STATUS.md` — the state of the engine, measured numbers, what is open.
- `engine/gigachat4/STATUS-spec.md`, `engine/ornith/STATUS-spec.md` — speculative decoding per model (acceptance,
  cost tables, gates).
- `DESIGN.md`, `PROFILE.md` — engine design and profiling notes.
- `docs/` — merge notes and layout.

## Checks

Every module has its own regression scripts (`tools/check.sh`, `tools/g4/reg4.sh`, `tools/orn/job_regress.sh`,
`tools/orn/spec_check.py`, `serve/tests/`). They compare logits against stored references and verify that
speculative output equals plain output. Run them after any change to the kernels.
