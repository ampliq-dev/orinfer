# orinfer

orinfer is a C++/CUDA inference engine for four MoE models on one Jetson AGX Orin 64 GB. The system uses JetPack 7.2, L4T R39.2, CUDA 13.2 and sm_87. The models are Inkling-2-Mini (26.4B), GigaChat4-37B-A4B, Ornith-1.5-35B-A3B and Qwen4-35B-A3B. orinfer uses GGUF weights, hand-written CUDA kernels and whole-token CUDA graphs. It does not use PyTorch or TensorRT. The engine has lossless speculative decoding and an HTTP server with OpenAI and Anthropic APIs.

## Performance

Qwen4-35B-A3B is the current default model. The text-prompt test uses 1 027, 8 169 and 1 626 prompt tokens for the 1k, 8k and code prompts. Each run generates 256 tokens with the system line `Reasoning effort is set to off.`.
The rate is completion tokens divided by decode seconds, with EOG included. Greedy uses temperature 0. T=1 uses temperature 1, top_p 0.95, top_k 20 and seed 11.

| Qwen4, text prompts (tok/s) | 1k greedy | 8k greedy | code greedy | 1k T=1 | 8k T=1 | code T=1 |
|---|---:|---:|---:|---:|---:|---:|
| Q6_K_XL CLI | 88.99 | 81.80 | 75.06 | 81.13 | 73.11 | 63.95 |
| Q6_K_XL server | 89.02 | 81.25 | 74.24 | 84.08 | 73.10 | 69.22 |
| Swift Q4_K_XL (fine-tune) CLI | 95.14 | 76.73 | 78.04 | 95.79 | 84.31 | 89.61 |

The Swift row uses the same text-prompt method. Swift token-file results are separate. Swift token files, greedy tok/s: 102.5 (1k), 66.3 (8k), 69.6 (16k), 70.2 (32k). At 64k, 128k and 256k it reaches 60.9, 68.4 and 73.9 tok/s. T=1 token files: 74.3 / 67.9 / 63.4 tok/s at 1k / 8k / 16k. At 32k / 64k / 128k / 256k: 61.9 / 61.9 / 57.8 / 71.4 tok/s. The 256k prompt ends in templated code, so its acceptance is high and the 256k speculation number is optimistic.

The Q6_K_XL text-prompt prefill is 1 077–1 214 tok/s; TTFT is 0.94 / 7.1 / 1.35 s at 1k / 8k / code. Swift Q4_K_XL token-file prefill is 1 311 / 1 415 / 1 299 tok/s at 1k / 2k / 8k. At 64k / 128k / 256k it is 934 / 817 / 663 tok/s. Swift token-file TTFT is 0.88 s at 1k and 6.9 s at 8k. The Q6_K_XL 1k greedy text-prompt window is 43.15 ms (66 windows). Gates: `q4 vtest` passes 81/81, and `q4 spec --check` is IDENTICAL 256/256.

The head-to-head table uses the same quant file, prompts and token counts. The orinfer rows use the Dec-7 MTP head, the 2-bit screen and the 40 960-row ranked draft head. Torch is a black box. Each cell has one warm-up and one timed request.

| Q6_K_XL, text prompts (tok/s) | 1k greedy | 8k greedy | code greedy | 1k T=1 | 8k T=1 | code T=1 |
|---|---:|---:|---:|---:|---:|---:|
| orinfer CLI | **88.99** | **81.80** | **75.06** | **81.13** | **73.11** | **63.95** |
| Torch CLI | 88.93 | 78.27 | 73.42 | 77.38 | 64.02 | 60.01 |
| orinfer server | **89.02** | **81.25** | **74.24** | **84.08** | **73.10** | **69.22** |
| Torch server | 88.46 | 78.78 | 73.20 | 79.38 | 65.01 | 63.08 |

## Models

| Model | Weights under `$MODELS` | Declare | Build | Binary |
|---|---|---|---|---|
| Inkling-2-Mini (26.4B MoE, 5.4B active) | `Inkling-2-Mini-UD-IQ4_XS.gguf` (default), `Inkling-2-Mini-AD-Q4_K.gguf` | 21 GB | `make -f engine/inkling/Makefile -j12` | `build/orinfer` |
| GigaChat4-37B-A4B (MoE) | `gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf`, `gigachat4-fp8-gguf/GigaChat4-37B-A4B-FP8-native.gguf` | 28 / 44 GB | `make -f engine/gigachat4/Makefile -j12 all full` | `build/g4/g4_full` |
| Ornith-1.5-35B-A3B (MoE) | `ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf`, `ornith-1.5-35b-a3b-fp8-gguf/Ornith-1.5-35B-A3B-FP8-native.gguf` | 24 / 41 GB | `make -f engine/ornith/Makefile -j12 all` | `build/orn/orn` |
| Qwen4-35B-A3B (MoE) | `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`; Swift Q4_K_XL option | 28 GB | `make -f engine/qwen4/Makefile -j12` | `build/q4/q4` |

Qwen4 is the current default work: UD-Q6_K_XL with the Dec-7 MTP head (`--mtp-from`). Swift-Qwen4-35B-A3B Q4_K_XL is a fine-tune and a supported option. Qwen4 split 2 holds only the per-layer token table, which the engine reads through the page cache. Pass `--ple FILE` if the file has another name. The old UD-Q4_K_XL file remains for the moved first-release tests.

The engine uses its own tokenizer in `engine/tok/`. `make TOKENIZER=llama` uses libllama instead. Images for Inkling need `mmproj-Inkling-2-Mini-Q8_0.gguf` next to the model. Qwen4 takes `mmproj-Qwen4-35B-A3B-BF16.gguf` through the server config. `engine/qwen4/Makefile` needs `stb_image.h`; set `STB=/path/to/stb` when the default path is absent.

## Quick start

```bash
export DATA=/data
export MODELS=$DATA/models
export Q6=$DATA/torch-prefix/share/torch/models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
export MTP=$DATA/torch-prefix/share/torch/models/mtp-Qwen4-35B-A3B-Q8_0.gguf
make -j12
./build/q4/q4 gen --model $Q6 --mtp-from $MTP -p "Explain attention."
./build/orinfer $MODELS/Inkling-2-Mini-UD-IQ4_XS.gguf gen -p "Write a haiku about the sea."
./build/g4/g4_full gen --model $MODELS/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf --raw -p "def fact(n):" -n 128
./build/orn/orn gen --model $MODELS/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf -p "Explain attention."
./build/q4/q4 serve --model $Q6 --mtp-from $MTP --spec adaptive --ctx 32768
bash tools/q4/make_bundle.sh
python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json
bash /mnt/ssd/pi-agx/start-qwen4.sh
```

The data root is `/data`; create a symlink if the models live elsewhere. The bundle serves Qwen4 with image input on port 8105. The Pi script starts the Qwen4 HTTP server on port 8107; `/mnt/ssd/pi-agx/stop-qwen4.sh` stops it. The server API and config are documented in `serve/README.md` and `tools/q4/serve/`. Run `make -f engine/qwen4/Makefile rank` to build `our_freq_rank.i32`.

## Speculative decoding

- All four engines draft tokens and verify whole rows. Greedy output is bit-identical to plain decoding. Sampled output has the same distribution.
- Greedy MTP uses an online acceptance EMA with cap 6 and confidence floor 0.74. A low-acceptance regime uses cap 4 and cumulative floor 0.69. At T>0 the cap is 6 with cumulative floor 0.60. `--adapt-thr` selects the old static threshold.
- The 2-bit draft screen works for Q6_K and Q8_0 output heads. It rescores the top 384 candidates exactly.
- The ranked draft head uses 40 960 rows from the project corpus frequency (`--dh-rank F --dh-n 40960`). For Q6_K_XL, `--mtp-from FILE` loads the Dec-7 MTP head from a separate GGUF.
- A hybrid suffix/n-gram proposer (8-grams, up to 4 tokens) takes over on repeated text. At T>0 the drafter samples each draft token with the target temperature, top-k and top-p. Verification uses lossless rejection sampling.
- `--drafter dflash2` uses the RadixArk DFlash2 block-8 drafter. It works with greedy output only.

## Context and extras

- The F16 KV cache extends to 262 144 tokens with `--ctx`.
- `--kv fp8` halves the KV cache and enables `--ctx 1048576`. The KV cache is 1.65 GiB at 131k.
- The prefix cache (`--prefix-memory-gib`, default 2.0 GiB) reuses prompt prefixes. The 8k TTFT falls from 8.6 s to 0.009 s on a hit. The cache uses an LRU budget.
- For requests with prompt and max_tokens at most 2048, an indexer-off fast path is bit-identical. It adds 2.6 % at 1k greedy and cuts TTFT from 1.50 s to 0.90 s.
- Quality paths are opt-in. `--prefill-int8` adds +0.046 KLD, `--vi8 dense|expert|all` adds +0.027 KLD, and `--kv fp8` adds +0.00011 KLD. `--kv i8`, `--kv q3` and `--kv q2` fail the KLD gate.

## Limits

- The target is one AGX Orin 64 GB board (sm_87). This is a development preview, not a container, and one process holds one model.
- QSA prefill is quadratic at depth. A 512k prefill takes about 39 min, and no full 1M prefill was run.

## More

- [STATUS.md](STATUS.md), [DESIGN.md](DESIGN.md), [PROFILE.md](PROFILE.md) and `engine/*/STATUS*.md` document the measured state and design.
- [docs/benchmarks.md](docs/benchmarks.md) holds the first-release comparison, old depth tables, footnotes and reproduction notes.
- [docs/agentic-tests.md](docs/agentic-tests.md) holds the 75-minute agentic tests. [docs/demos.md](docs/demos.md) holds the Browser OS and horse screenshots.
- [docs/inkling-bench.md](docs/inkling-bench.md), [docs/core-layout.md](docs/core-layout.md) and [docs/v0.2-notes.md](docs/v0.2-notes.md) hold module details.
- Regression checks: `tools/check.sh`, `tools/g4/reg4.sh`, `tools/orn/job_regress.sh`, `tools/orn/spec_check.py` and `serve/tests/`. Run them after kernel changes.
