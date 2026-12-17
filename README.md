# orinfer — a from-scratch CUDA inference engine for four MoE models on one Jetson AGX Orin

orinfer runs four large mixture-of-experts models on one **Jetson AGX Orin 64 GB**. The system uses JetPack 7.2, L4T R39.2, CUDA 13.2 and compute capability 8.7. The four models are **Inkling-2-Mini (26.4B)**, **GigaChat4-37B-A4B**, **Ornith-1.5-35B-A3B** and **Qwen4-35B-A3B**. orinfer does not use PyTorch or TensorRT. It uses GGUF weights, hand-written CUDA kernels, whole-token CUDA graphs, tensor-core prefill and lossless speculative decoding. The repository includes an HTTP server with OpenAI and Anthropic APIs and a web chat.

The table below compares orinfer with llama.cpp on the same machine and the same GGUF files. The test generates 256 tokens at temperature 0:

| Model | Decode, tok/s (ours / llama.cpp) | Prefill, tok/s (ours / llama.cpp) |
|---|---|---|
| Inkling-2-Mini, UD-IQ4_XS | 43.0 / 17.5 +spec (35.9 / 17.7 plain) | 666 / 171 |
| GigaChat4-37B-A4B, Q4_K_M | 66.2 / 41.2 at 1k → 50.0 / 33.2 at 256k | 1 194 / 663 at 1k → 339 / 153 at 256k |
| Ornith-1.5-35B-A3B, Q4_K_M | 76.3 / 58.6 at 1k → 19.3 / 19.2 at 256k | 1 435 / 821 at 1k → 501 / 473 at 256k |
| Qwen4-35B-A3B, UD-Q4_K_XL | 59.8 / 43.1 +spec (46.8–47.0 / 31.4 plain) at 1k → 51.2 / 32.0 +spec (39.7 / 21.3 plain) at 256k | 1 155 / 663 at 1k → 677 / 589 at 256k |

The benchmark tables are below. All tests ran on this machine with `jetson_clocks` and an exclusive GPU.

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

`orinfer` takes `MODEL.gguf` as its first argument. The other binaries take `gen` as the first argument and set the model file with `--model`. Declare more memory than the weights need (see the table). GigaChat4 Q4 needs ~28 GB and its FP8 file needs ~44 GB. Ornith Q4 needs ~24 GB and FP8 needs ~41 GB. Inkling needs ~21 GB. Qwen4 needs ~28 GB.

## Models and builds

| Model | Module | Weights (under `$MODELS`) | Declare | Build | Binary |
|---|---|---|---|---|---|
| Inkling-2-Mini (26.4B MoE, 5.4B active) | `engine/core/` + `engine/inkling/` | `Inkling-2-Mini-UD-IQ4_XS.gguf` (default), `Inkling-2-Mini-AD-Q4_K.gguf` | 21 GB | `make -f engine/inkling/Makefile -j12` | `build/orinfer` |
| GigaChat4-37B-A4B (MoE, MLA + GDN) | `engine/gigachat4/` | `gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf`, `gigachat4-fp8-gguf/GigaChat4-37B-A4B-FP8-native.gguf` | 28 / 44 GB | `make -f engine/gigachat4/Makefile -j12 all full` | `build/g4/g4_full` |
| Ornith-1.5-35B-A3B (MoE) | `engine/ornith/` | `ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf`, `ornith-1.5-35b-a3b-fp8-gguf/Ornith-1.5-35B-A3B-FP8-native.gguf` | 24 / 41 GB | `make -f engine/ornith/Makefile -j12 all` | `build/orn/orn` |
| Qwen4-35B-A3B (MoE, GDN + sparse attention, hyper-connections) | `engine/qwen4/` | `qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (+ split 2, the per-layer token table, read through the page cache) | 28 GB | `make -f engine/qwen4/Makefile -j12` | `build/q4/q4` |

Images for Inkling also need `mmproj-Inkling-2-Mini-Q8_0.gguf` next to the model file. The engine finds this file automatically. Qwen4 takes `mmproj-Qwen4-35B-A3B-BF16.gguf` through the server config. The engine uses its own native tokenizer (`engine/tok/`). The command `make TOKENIZER=llama` uses libllama instead. The engine does all model math itself.

## Speculative decoding

All four engines draft tokens and then verify whole rows. Thus the generated text is **identical to plain decoding**: greedy output is bit-identical, and sampled output has the same distribution. The engines use these drafters:

- Inkling uses the DSpark drafter from the publisher. The `develop` branch also has DFlash2 and the lookup drafter.
- GigaChat4, Ornith and Qwen4 use the MTP head of the model. GigaChat fills the MTP cache over the prompt through the chunk path. The gate spreads this one-time fill over the request. Thus short generations with long prompts stay plain.
- Qwen4 also uses a hybrid suffix/n-gram proposer on repeated text. With `--drafter dflash2`, it uses the RadixArk DFlash2 block-8 drafter (greedy only). Its MTP default is adaptive and temperature-aware. See the Qwen4 section below.

```bash
./build/g4/g4_full  gen --model MODEL.gguf --raw -p "..." -n 128 --spec auto   # default; --spec off to compare
./build/orn/orn     gen --model MODEL.gguf -p "..." --spec off
```

The `--spec-stats` flag (Inkling) and the HTTP `timings.speculation` field show rounds, tokens per round and acceptance.

## Benchmarks (JetPack 7.2, `jetson_clocks`, exclusive GPU)

The decode tests generate 256 tokens at temperature 0. `+spec` means speculative decoding. `llama` means llama.cpp with the same files and `-ngl 99 -fa on`.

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

Prefill (prompt evaluation), tok/s:

| Model | 1 024 | 8 192 | 65 536 | 256 000 |
|---|---|---|---|---|
| Ornith Q4 | **1 435** / 821 (1.75×) | **1 375** / 868 (1.58×) | **995** / 736 (1.35×) | **501** / 473 (1.06×) |
| Ornith FP8 | **1 465** / 811 (1.81×) | **1 404** / 867 (1.62×) | **1 009** / 741 (1.36×) | **505** / 475 (1.06×) |
| GigaChat4 Q4 | **1 194** / 663 (1.80×) | **944** / 590 (1.60×) | **657** / 353 (1.86×) | **339** / 153 (2.22×) |
| GigaChat4 FP8 | **1 223** / 649 (1.88×) | **966** / 584 (1.65×) | **666** / 356 (1.87×) | **342** / 157 (2.18×) |
| Inkling UD-IQ4_XS | **666** / 171 (3.9×) | **657** / 120 (5.5×) | **470** / 39 (12.1×) | — |
| Qwen4 UD-Q4_K_XL | **1 155** / 663 (1.74×) | **1 153** / 709 (1.63×) | **918** / 660 (1.39×) | **677** / 589 (1.15×)⁴ |

¹ The Ornith llama.cpp +spec figure at 65k/256k was measured on degenerate, repeating output. There the drafter predicts the next token almost perfectly. The acceptance of orinfer on that text is 87.5%, so the number inflates to 63 while the text loops. On prose, the 65k acceptance is 21–67%, and each drafted row costs 0.52–0.59 of a plain step. Thus speculation is a loss, and the gate keeps the request plain (41.9 = plain decode).

² For GigaChat4 Q4 at 65k and FP8 at 256k, speculation is a loss. The gate therefore keeps the request plain.

³ The Qwen4 1k / 8k values come from the HTTP server (bundle 2fc8470, one run per cell). The Qwen4 llama.cpp +spec uses MTP with n-max 1 (its best setting at 1k). The llama.cpp MTP text for Qwen4 is not identical to its own plain text (18/32 leading tokens at 65k). The orinfer MTP text is identical.

⁴ The Qwen4 65k / 256k values come from the HTTP server (bundle 2fc8470; `--ctx` 66 560 / 257 024, one run per cell). The engine process has peak memory 33.0 / 38.7 GB. The llama-server VmHWM is 45.6–46.2 GB including mapped file pages. The QSA block selection grows with depth and runs on all SMs in decode. The gate counts its measured cost per row, so `auto` drafts at depth (63% acceptance at 65k). The 256k prompt repeats its source text after ~161k tokens. Thus every drafter accepts almost everything there (orinfer 89% at b601917, llama.cpp 100%), and the +spec figures at 256k are optimistic for prose. Both engines recall a planted fact at positions 19k and 76k of 65k / 255k prompts.

The Qwen4 UD-Q4_K_XL rows above are the first-release comparison. The Qwen4 section gives the current defaults and final text-prompt matrix.

See [docs/inkling-bench.md](docs/inkling-bench.md) for details on Inkling at depth.

Caveats: the GigaChat4 FP8 runs use the native FP8 weights from the publisher. The llama.cpp runs use its Q8_0 conversion, so the weights are not the same. On Ornith, the llama.cpp text diverges from the orinfer text at token 3–8.

## Qwen4: current defaults (Q6_K_XL and Swift Q4_K_XL)

The Qwen4 rows above (UD-Q4_K_XL) are the first-release configuration. The engine defaults changed after that release. The arithmetic did not change, and greedy output is still bit-identical to plain decode. The current Q6_K_XL setup uses the Dec-7 MTP head from a separate GGUF (`--mtp-from`), the 2-bit draft screen and the ranked draft head. The Swift-Qwen4-35B-A3B Q4_K_XL file is a fine-tune.

The text-prompt matrix uses the same prompts for both engines. The 1k prompt is the README prefix (~4 KB). The 8k prompt is README+DESIGN+STATUS. The code prompt is the `engine/qwen4/q4.cu` prefix (~4 KB).
Both engines use the system line `Reasoning effort is set to off.`
Both engines use the instruction `Summarize the text above in one paragraph.`
A nonce is added to each prompt. Tests generate 256 tokens; prompt tokens are 1027 / 8169 / 1626. T=1 uses temp 1, top_p 0.95, top_k 20 and seed 11. tok/s = completion_tokens / decode_seconds, with EOG included.

| interface | 1k greedy | 8k greedy | code greedy | 1k T=1 | 8k T=1 | code T=1 |
|---|---:|---:|---:|---:|---:|---:|
| **orinfer CLI (Q6_K_XL)** | **88.99** | **81.80** | **75.06** | **81.13** | **73.11** | **63.95** |
| Torch CLI | 88.93 | 78.27 | 73.42 | 77.38 | 64.02 | 60.01 |
| **orinfer server (Q6_K_XL)** | **89.02** | **81.25** | **74.24** | **84.08** | **73.10** | **69.22** |
| Torch server | 88.46 | 78.78 | 73.20 | 79.38 | 65.01 | 63.08 |

The Q6_K_XL head-to-head uses a different engine (Torch) with the same quant files and the same prompts. Torch is a black box. Each cell has one warm-up request and one timed request. The orinfer CLI uses `--mtp-from FILE --dh-lo screen --dh-rank RANK --dh-n 40960`. Both servers use context 32768, prefill 4096 and prefix cache off. The Torch CLI uses `--spec 5 --spec-policy adaptive-stop` and its default greedy flags. STATUS-drafter-fp8.md §Y reports Swift Q4_K_XL on the same text prompts. Greedy values are 95.14 / 76.73 / 78.04 tok/s. T=1.0 values are 95.79 / 84.31 / 89.61 tok/s.

- **Speculation:** The adaptive stop uses an online acceptance EMA with confidence floors. For greedy output, the cap is 6 drafts and the per-token floor is 0.74. When acceptance is low, the policy uses cap 4 and a cumulative chain floor of 0.69. At T>0, a deterministic cumulative floor of 0.60 applies with cap 6. This path has no timing-dependent model. `--dmax` and `--adapt-thr` still exist. `--adapt-thr` selects the old static threshold rule (T=0 threshold 0.65). The draft head uses a 2-bit screen and an exact rescore of the top 384. This works for both Q6_K and Q8_0 output heads. The ranked draft head (`--dh-rank`) uses a 40 960-row list from the project corpus frequency. It does not use Torch calibration data. It cuts the draft step to about 0.7–0.8 ms. For Q6_K_XL, `--mtp-from` loads the Dec-7 MTP head from a separate GGUF. At T>0, the drafter samples each draft token from the draft head with the same temperature, top-k and top-p as the target. Verification uses lossless rejection sampling, so the output distribution does not change. A hybrid suffix/n-gram proposer (8-grams, up to 4 tokens) takes over on repeated text.
- **Round:** Catch-up is cache-only. At 1k, the greedy window is 43.15 ms. The HC verify kernels are faster: `hc_mix_f` R=7 falls from 3.15 to 0.93 ms/window, and `hc_di` R=7 falls from 2.6 to 0.71 ms/window. The total GPU window falls from 43.95 to 43.15 ms.
- **Context:** The F16 KV cache extends to 262 144 tokens (`--ctx`). A prefix cache (`--prefix-memory-gib`) reuses prompt prefixes. `--kv fp8` halves the KV cache and enables `--ctx 1048576`. `--kv i8`, `--kv q3` and `--kv q2` fail the KLD gate. For requests with prompt + max_tokens <= 2048, an indexer-off fast path is bit-identical. It adds 2.6 % at 1k greedy and cuts TTFT from 1.50 to 0.90 s.
- **Prefill:** Prefill runs at 1 077–1 214 tok/s on the 1k–8k–code prompts. It runs at 934 / 817 / 663 tok/s at 64k / 128k / 256k. Attention dominates at these depths.
- **Gates:** `q4 vtest` passes 81/81. `q4 spec --check` is IDENTICAL 256/256 on Swift and on Q6_K_XL (with `--mtp-from`, screen and rank). Sampler checks report 0 mismatches. The KLD of the default path is unchanged. Quality-affecting paths are opt-in: `--prefill-int8` (+0.046 KLD), `--vi8 dense|expert|all` (+0.027 KLD) and `--drafter dflash2`. `--drafter dflash2` is greedy only: 82.2 tok/s at 1k and 38.0 at 8k. `--kv fp8` adds +0.00011 KLD.

## Model benchmark screenshots

The test uses four local models through DeepSeek Harness in headless mode with full machine access. Each model has one run, except the Qwen4 horse, which needed a second run (see `docs/bench/browser-os/README.md`). Each model wrote a single-file "Browser OS" with a taskbar, clock, Start menu, Notes with localStorage, Calculator, Paint and draggable windows. Each model also wrote a low-poly galloping-horse three.js scene.

**Browser OS** — each app has a Paint window that shows "LocalLama" and a heart:

| Inkling-2-Mini | GigaChat4 | Ornith-1.5 | Qwen4 |
|---|---|---|---|
| <img src="docs/bench/browser-os/inkling-2-mini.png" width="420"> | <img src="docs/bench/browser-os/gigachat4.png" width="420"> | <img src="docs/bench/browser-os/ornith.png" width="420"> | <img src="docs/bench/browser-os/qwen4.png" width="420"> |

**Galloping horse** — low-poly three.js scene with a seamless loop, shadows and orbit controls:

| Inkling-2-Mini | GigaChat4 | Ornith-1.5 | Qwen4 |
|---|---|---|---|
| <img src="docs/bench/horse/inkling-2-mini.png" width="420"> | <img src="docs/bench/horse/gigachat4.png" width="420"> | <img src="docs/bench/horse/ornith.png" width="420"> | <img src="docs/bench/horse/qwen4.png" width="420"> |

The harness, prompts and checkers are outside this repository (on the Orin: \`/data/tests\`, \`~/.dsh/profiles\`).

## Advanced agentic tests (75-minute runs)

Three from-scratch engineering tasks cover one role each. A hidden automatic checker grades each task and imports or compiles the deliverable. Unlike the UI tasks above, the model must design an algorithm, write it, test it and debug it in one session.

| role | deliverable | what it must contain |
|---|---|---|
| CV engineer | `homography.py` | interest-point detector, rotation/scale-tolerant descriptors with a ratio test, RANSAC, DLT refinement, panorama stitch — numpy only, no OpenCV/scipy |
| simulations engineer | `euler1d.py` | 1-D compressible Euler: HLLC flux, MUSCL reconstruction with a TVD limiter, second-order time integration, exact `t_end` |
| embedded engineer | `proto.c`, `proto.h` | C11, no heap, no floating point, 128-byte stack: SPSC ring buffer, COBS/CRC-16 framing with a byte-wise decoder state machine, Q15 PID with anti-windup |

The calibration uses reference solutions (32/32, 36/36, 29/29) and deliberately broken variants. These variants are a detector without rotation invariance (26/32), a first-order solver (18/36) and one wrong decoder rule (15/29). Thus a pass means the deliverable works; it does not mean the checks are lenient.

The conditions are identical for all four models. Each model uses 4-bit weights, one server at a time and the same prompts. Every model has a 131,072-token context and a 16,384-token output cap. Each task has 75 minutes of wall clock. After an output-limit cut-off, continuation is automatic: the model sees the last lines of its cut-off response and receives an instruction to act. The test disables web tools. It isolates each run in its own workspace and uses one run per cell.

| model | CV /32 | simulations /36 | embedded /29 | total /97 |
|---|---|---|---|---|
| Qwen4-35B-A3B, UD-Q4_K_XL | **7** (4/20 pairs, 3 stitch checks) | 4 | **29** | **40** |
| GigaChat4-37B-A4B, Q4_K_M | 0 | 4 | 12 | 16 |
| Inkling-2-Mini, UD-IQ4_XS | 3 (2/20, 1) | 4 | 0 | 7 |
| Ornith-1.5-35B-A3B, Q4_K_M | 0 | 0 | 1 | 1 |

- Only Qwen4 solved one task completely. The embedded deliverable passes all 29 checks. These checks are a strict compile with `-Wall -Wextra -Werror -mgeneral-regs-only`, a two-thread ring buffer, COBS edge cases, decoder error codes and CRC. They also cover Q15 PID with saturation and extreme values. The run took 50 minutes and 47 steps, before the time cap.
- No model solved the solver task. Three models share a 4/36 result: these are the four runtime checks. The code runs, but the solution contains NaN or does not converge under refinement.
- CV separates the models. Qwen4 registers 4 of 20 pairs to 0.3–0.8 px and fails the rest with a degenerate or wrong homography. Inkling passes 2 pairs. GigaChat4 and Ornith return no usable homography (0/20).
- The style of work matters as much as model size. On the embedded task, Ornith produced 241k output tokens in 13 continuations. Ornith never ran a test and never compiled its code. Inkling produced no files in the same cell. GigaChat4 got the ring buffer and the CRC (12/29), but no COBS, decoder or PID.
- The test uses one run per cell. Differences of a few points are not significant. The total is a coarse summary, not a ranking.

The table gives per-run detail: one run per cell, wall clock, generated tokens, the test runs by the model and the deliverable:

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

The tasks, prompts and checkers are outside this repository (on the Orin: `/data/tests/adv3`, `~/.dsh/profiles`).

## Server

The server holds one model in memory and provides an OpenAI/Anthropic-compatible API and a web chat (`serve/`):

```bash
python3 serve/server.py --config serve/orinfer.json      # port 8080, Inkling by default
```

Qwen4 runs as a bundle on port 8105 with image input. Run `bash tools/q4/make_bundle.sh`. Then run `python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json`. See `engine/qwen4/STATUS.md`.

The server supports the per-request `"speculation": "auto" | "adaptive" | "off"` field, image input (`data:` URLs), prefix reuse and a bounded image-embedding cache. The file `serve/README.md` documents the API and the config.

## Data root

All commands and configs assume the data root **`/data`** (`/data/models`, `/data/locks`, ...). If the model files are elsewhere, create one symlink:

```bash
sudo ln -s /path/to/models-root /data   # example
```

The `DATA` and `MODELS` variables in the commands above are only conveniences. The binaries take paths as arguments.

### Qwen4 on a fresh checkout

Some Qwen4 defaults point to paths outside a fresh checkout. Each default has an override:

- **Build:** `engine/qwen4/Makefile` takes `stb_image.h` from `STB` (default `/data/ref-qwen4-llama/vendor/stb`). Set this variable to a directory that holds `stb_image.h` (the path must not contain spaces): `make -f engine/qwen4/Makefile -j12 STB=/path/to/stb`.
- **Model:** `--model` defaults to a path under `/data/models/qwen4-35b-a3b/`. Pass `--model FILE-00001-of-00002.gguf`. The engine reads the per-layer token table from split 2. To find this split, change that suffix to `-00002-of-00002.gguf`. If the file has a different name or location, pass `--ple FILE`.
- **Draft head:** The engine loads the draft head only with the MTP drafter (`q4 spec`, or `q4 serve --spec off|auto`). `--spec none` does not load it. `--dh-rank F` selects a reduced MTP draft head. `F` holds all 248,320 token ids as int32 in rank order (best first). The engine uses the first `--dh-n` ids (`q4 serve` default 65,536, `q4 spec` 32,768). Without `--dh-rank`, the draft head is the full output head. The list can come from the project corpus frequency (`make -f engine/qwen4/Makefile rank`). `--dh-lo nv4|screen|screen4|screen2|screen3` builds a low-bit copy at load. The default `screen` uses a 2-bit screen and an exact rescore of the top 384. It works for Q6_K and Q8_0 output heads. The draft tokens are unchanged (STATUS-drafter-fp8.md §R). For Q6_K_XL, `--mtp-from FILE` loads the Dec-7 MTP head from a separate GGUF. `--dmax N` caps the adaptive depth. `--adapt-thr` selects the old static stop threshold. `--prefix-memory-gib G` sets the prefix cache.
- **HTTP server:** `tools/q4/serve/run_server.py` uses the server directory that `ORINFER_SERVE` names. Without that variable, it uses a `server.py` next to it, or else `/data/orinfer-gserve/serve` (the `gigachat4-serve` branch checkout).

## Reproduce the numbers

The tests used an otherwise idle machine with `jetson_clocks` and an exclusive GPU. If your machine runs other jobs, serialize the model loads yourself. A `flock` around the command is sufficient. Otherwise, memory pressure and the timings will differ.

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

- `STATUS.md` — the engine state, measured numbers and open items.
- `engine/gigachat4/STATUS-spec.md`, `engine/ornith/STATUS-spec.md` — speculative decoding for each model (acceptance, cost tables, gates).
- `DESIGN.md`, `PROFILE.md` — engine design and profiling notes.
- `docs/` — merge notes and layout.

## Checks

Every module has its own regression scripts (`tools/check.sh`, `tools/g4/reg4.sh`, `tools/orn/job_regress.sh`, `tools/orn/spec_check.py`, `serve/tests/`). The scripts compare logits against stored references and verify that speculative output equals plain output. Run the scripts after any change to the kernels.
