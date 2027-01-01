# orinfer

orinfer is a C++/CUDA inference engine for six models on one Jetson AGX Orin 64 GB. The system uses JetPack 7.2, L4T R39.2, CUDA 13.2 and sm_87. The models are Inkling-2-Mini (26.4B), GigaChat4-37B-A4B, Ornith-1.5-35B-A3B, Qwen4-35B-A3B, Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, 95.2B total / 6.7B active) and Muse Glimmer 1.5 30B (dense, text). orinfer uses GGUF weights for the first four models and for Muse Glimmer 1.5. Mistral 5 Nano uses its own M5PK pack, built by `m5_convert` from the official Hugging Face safetensors. orinfer has hand-written CUDA kernels, whole-token CUDA graphs, lossless speculative decoding and an HTTP server with OpenAI and Anthropic APIs. It does not use PyTorch or TensorRT.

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

![Qwen4-35B-A3B on Orinfer](docs/figures/qwen4-orinfer.png)

The head-to-head table uses the same quant file, prompts and token counts. The orinfer rows use the Dec-7 MTP head, the 2-bit screen and the 40 960-row ranked draft head. Torch is a black box. Each cell has one warm-up and one timed request.

| Q6_K_XL, text prompts (tok/s) | 1k greedy | 8k greedy | code greedy | 1k T=1 | 8k T=1 | code T=1 |
|---|---:|---:|---:|---:|---:|---:|
| orinfer CLI | **88.99** | **81.80** | **75.06** | **81.13** | **73.11** | **63.95** |
| Torch CLI | 88.93 | 78.27 | 73.42 | 77.38 | 64.02 | 60.01 |
| orinfer server | **89.02** | **81.25** | **74.24** | **84.08** | **73.10** | **69.22** |
| Torch server | 88.46 | 78.78 | 73.20 | 79.38 | 65.01 | 63.08 |

## NemoChonk Performance

Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) has 95.2B total parameters and 6.7B active parameters. It is text-only; vision is out of scope. The weights come from the official Hugging Face safetensors. Our converter `m5_convert` writes the packed M5PK format. The companion patch `m5_nano_q6sel.patch` stores dense tensors as Q6_0 or Q8_0 per tensor. Routed experts stay exact MXFP4.

| Mistral 5 Nano (MAXN, jetson_clocks) | Prefill 1k | Prefill 8k | Decode greedy | Decode T=1 | KLD vs original |
|---|---:|---:|---:|---:|---:|
| Original BF16 + MXFP4 (full model) | 549 tok/s | 531 tok/s | 12.8 tok/s | — | 0 |
| Q6_0 + selective Q8 (`--patch m5_nano_q6sel.patch`) | 549 tok/s | 531 tok/s | 30.3 tok/s | 25.8–28.5 tok/s | 0.0039 mean |

- Arena: full model 55.68 GiB, Q6sel 50.50 GiB. Load: 32.6 s.
- Q6sel adds 0.258 GB/token of active weights. It uses Q8_0 on GDN out and all MoE dense tensors (172 tensors) and on embeddings. The rest stays Q6_0 (270 Q6_0 + 173 Q8_0 tensors).
- KLD gates: 10-token doc 0.0035, 2-token doc 0.0082 (<= 0.01), mean over 12 rows 0.0039.
- MTP fixed depth 1 helps by 3–8% on high-acceptance prompts. Adaptive mode is `--mode auto`. Greedy spec output is bit-identical to plain greedy. T=1 uses exact rejection sampling and passes `--smpcheck` (TV 0.0060 at top-k 32, 100k trials).
- Build: `make -f engine/mistral5/Makefile -j12`. Binary: `build/nc/nc`.

![Mistral 5 Nano on Orinfer](docs/figures/nemochonk-orinfer.png)

### Experimental external GPU (RTX 3080 via OCuLink)

`main` also has an experimental two-worker mode for Mistral 5 Nano. Layers 0–32 stay on the Orin iGPU; layers 33–39 and the output head run on an RTX 3080, with their weights, routed-expert work, KV/indexer cache and GDN state in the card's VRAM. The workers exchange only HC streams over an AF_UNIX socket. On the tested machine a 32-token decode benchmark improved from **30.32 to 36.63 tok/s (+20.8%)**, and greedy output matched the one-GPU build 32/32 tokens. This is plain greedy only (no MTP/speculation or server yet), requires the runtime openrm/nvgpu setup and an external-powered card. Build, launch, measurements and limits: [engine/mistral5/EGPU.md](engine/mistral5/EGPU.md). Hardware bring-up, raw logs and the standalone experiment live in the sibling `orinfer-egpu` repository; orinfer `main` is the only engine source.

The same two-GPU prototype now covers the **dense Muse Glimmer 1.5 30B**. With split 20, Orin holds layers 0–19 and the RTX 3080 holds layers 20–51 plus the output head (5.777 / 8.820 GiB weight arenas). Plain greedy decode improved from **8.43 to 12.99 tok/s (+54.1%)**, 1k prompt prefill from **299.04 to 471.66 tok/s (+57.7%)**, and greedy output matched the one-GPU run 32/32 and 16/16. This mode is target-only plain decoding: DFlash2 on Orin still gives 59.77 tok/s on the short test prompt and is not yet combined with the eGPU path. Dense models benefit far more than the low-active-parameter MoE Qwen4-35B-A3B. Details: [engine/muse/EGPU.md](engine/muse/EGPU.md).

### NemoChonk decode speed by depth

Default configuration with the Q6sel patch. MTP is off, so tokens per round is 1.00. The prompt is prefilled once. Then the next 16 tokens are timed. T=1.0 uses temperature 1.0, top_p 0.95, top_k 20 and seed 11. The prompts are unique, non-repeated pseudo-word texts. The model's tekken tokenizer (through the black-box `llama-nemochonk` oracle) turns them into token files. `--ctx` is set just above the depth (1k uses `--ctx 4096` so the indexer path is active). Long prefills use `M5_PF_SCORED` to keep a larger prefill chunk (2048 at 128k, 1024 at 192k); decode is unchanged.

| Depth | T=0 greedy tok/s | T=1.0 tok/s |
|---:|---:|---:|
| 1k (1024) | 32.24 | 30.45 |
| 4k (4096) | 30.76 | 29.13 |
| 8k (8192) | 30.04 | 28.29 |
| 32k (32768) | 26.64 | 25.30 |
| 128k (131072, pre-max standard) | 17.59 | 17.10 |

The pre-max point is 128k, the next standard point below the 256k context limit. Max context is 256k (`--ctx 262144`). KV and indexer keys cost 23,040 B/token (22.5 KiB). At 256k, KV is 6.04 GB. The memory ceiling is about 310k tokens. 512k does not fit. At 256k, device free after state is 3.245 GiB and VmHWM is 59.03 GB. A long prefill at 256k crosses the 2.5 GB memguard floor, so the long prefill is verified at 192k (`--ctx 196608`): a unique 32k prompt prefills at 452.40 tok/s; decode at depth 32k is 26.63 tok/s greedy and 25.27 tok/s at T=1.

| Max-context long prefill (Q6sel, MTP off) | Prefill tok/s | T=0 greedy tok/s | T=1.0 tok/s | KV |
|---|---:|---:|---:|---:|
| 128k depth (`--ctx 131584`) | 315.75 | 17.59 | 17.10 | 3.02 GB |
| 192k context, 32k prompt (`--ctx 196608`) | 452.40 | 26.63 | 25.27 | 4.53 GB |

### Unsloth GGUF (UD-Q4_K_XL + MTP)

The GGUF loader reads the unsloth files directly: `UD-Q4_K_XL` shard 00001/00002 (49.71 GiB total) and a separate MTP file (`--mtp`, Q8_0 or BF16). The Q4_K_XL file has no Q4_K tensors: dense weights are Q8_0, routed experts MXFP4, router and indexer matrices F32. The loader maps the GGUF names to the engine tensors, deinterleaves the Q8_0 and MXFP4 blocks into the engine planes, and uses the existing Q8_0/MXFP4/BF16 GEMV, prefill and tensor-core paths. Arena: 51.29 GiB (MTP Q8_0) or 51.36 GiB (MTP BF16). Load: 79.7 s.

- Prefill 1k/8k: 568.07/551.37 tok/s (Q6sel 552.26/536.04).
- Decode depth 1k: 28.24 greedy / 26.92 T=1. Depth 8k: 26.50/25.18. Depth 32k at 128k context: 23.84/22.72.
- KLD vs original: doc10 mean 0.00570 (max 0.0204, top64 0.00422), doc2 mean 0.02175; combined 12-row mean 0.00837. Argmax 10/10 and 2/2.
- MTP greedy (prompt10): all fixed depths 1-3 and auto are identical 32/32 to plain. Auto 23.07 vs plain 21.46 tok/s, 1.29 tokens/round. Prompt2: plain 26.41, fixed d1 29.12 (1.55), d2 30.87 (2.13), auto 29.12.
- MTP T=1: prompt2 plain 25.59, auto 25.61 (plain fallback), fixed d1 27.32. `--smpcheck --top-k 32` TV 0.00466. BF16 MTP runs with the same greedy tokens.
- Max context: 128k (`--ctx 131072`) with MTP. KV is 3.02 GB; device free after state is 4.84 GiB; VmHWM 56.9 GB. A unique 32k prompt at 128k prefills at 463.76 tok/s. 160k and 192k cross the 2.5 GB memguard floor; the long-prefill ceiling is about 155–160k. 256k does not fit.

## Muse Glimmer 1.5 30B

Muse Glimmer 1.5 30B is a dense 29.6B transformer with 52 layers (text model only; the ViT-G/14 perception encoder is out of scope). orinfer reads the unsloth `UD-Q4_K_XL` GGUF (14.61 GiB) and the DFlash2 drafter GGUF (1.75 GiB) directly. Weights are Q4_K; the loader maps the GGUF data region into the GPU arena with no relayout. There are 39 local layers (SWA 2048, NORM RoPE theta 500000) and 13 global layers (NoPE), gated attention, QK RMSNorm, SwiGLU 19968. Prefill uses fragment-direct Q4_K f16 tensor-core GEMMs (BN=128) and f16 flash attention. Decode and verify use an int8 tensor-core Q4_K GEMM (`mma.m16n8k32`, per-32-group scale/min epilogue, q8 activations); column arithmetic is identical for R=1 and R=16, and each batch width has one CUDA graph. The DFlash2 Q4_K projections use the same int8 TC path. KV is 13 KiB/token on the global layers (1.625 GiB at 128k, 13.0 GiB at 1M) plus a fixed 78.0 MiB local ring. DFlash2 is a block-16 drafter: 5 layers, conv kernel 2 / group 16, selector rank 256 / top 16, target taps at layer inputs 2, 14, 26, 38 and 50. Build: `make -f engine/muse/Makefile -j12`. Binary: `build/muse/muse`.

| Muse Glimmer 1.5 30B (MAXN, jetson_clocks, exclusive GPU) | Value |
|---|---:|
| Load: plain / with DFlash2 | 7.0-8.5 s / 7.4-9.1 s |
| Arena: plain / with DFlash2 | 14.597 GiB / 16.339 GiB |
| Device used: ctx 131072 plain / ctx 8192 spec / ctx 1M spec | 18.9 / 19.0 / 33.6 GiB |
| Prefill 1k / 8k (plain) | 281.1 / 292.5 tok/s |
| Prefill 1k / 8k with DFlash2 injection | 276.9 / 289.2 tok/s |
| Plain decode greedy / T=1 (1k depth) | 8.23 / 8.21 tok/s |
| DFlash2 decode greedy / T=1 (1k depth, repo-code prompt) | 17.61 / 12.74 tok/s |
| DFlash2 decode greedy (high-acceptance prompt p1) | 70.71 tok/s, 12.80 tok/round, accept 0.797 |
| Near-max 1M decode plain / spec greedy (timing only) | 4.57 / 8.39 tok/s |
| Max context | 1,048,576 (fits; near-max decode measured at 1,048,000) |

- Correctness: tokenizer parity 404,096 pieces + 46,752-token corpus, 0 mismatches. Greedy vs `llama-nemochonk` oracle on the final int8 TC path: IDENTICAL 32/32 on all three short prompts and IDENTICAL 16/16 on the 1027/4096-token prompts. Logits KLD 4e-5..5e-4 (prefill), max|dlogit| 0.18-0.75; `smpcheck` TV 0.00115 (200k trials, T=1, top_p 0.95, top_k 20, seed 11).
- Greedy spec==plain: IDENTICAL 64/64 at every measured depth (1k/4k/8k/32k/128k) and on the short prompt. Spec decode is lossless: T=1 uses exact rejection sampling with the target top-k/top-p distribution.
- Plain decode is 7.35-8.25 tok/s on the Orin, below the ~12 tok/s byte floor (the int8 TC GEMM is weight-bandwidth and epilogue bound). Verify uses the same int8 TC kernel for all 16 rows, so spec speed scales with accepted tokens per round: 70.7 tok/s on the high-acceptance prompt, 44.1 tok/s at 128k with 59.4% acceptance, 17.6 tok/s on the low-acceptance 1k code prompt.

### Muse Glimmer 1.5 decode speed by depth

The prompt is prefilled once in one process; a state snapshot then restores the post-prefill KV, feature ring and drafter context for each mode (plain/spec x greedy/T=1), 64 tokens per mode. Prompt files are slices of the repository source text. T=1 uses temperature 1, top_p 0.95, top_k 20, seed 11. DFlash2 uses 15 drafts.

| Depth | Prefill tok/s | Plain greedy | Plain T=1 | Spec greedy | tok/round | accept | Spec T=1 | tok/round | accept | Greedy spec==plain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1k (1027) | 278.0 | 8.23 | 8.21 | 17.61 | 3.20 | 0.169 | 12.74 | 2.29 | 0.094 | IDENTICAL 64/64 |
| 4k (4096) | 292.4 | 8.14 | 8.11 | 19.19 | 3.56 | 0.187 | 20.38 | 3.71 | 0.203 | IDENTICAL 64/64 |
| 8k (8169) | 289.3 | 8.12 | 8.09 | 16.56 | 3.05 | 0.146 | 13.94 | 2.56 | 0.120 | IDENTICAL 64/64 |
| 32k (32768) | 278.2 | 7.94 | 7.90 | 25.68 | 4.92 | 0.290 | 17.02 | 3.15 | 0.158 | IDENTICAL 64/64 |
| 128k (131072) | 240.3 | 7.38 | 7.35 | 44.07 | 9.14 | 0.594 | 31.34 | 6.40 | 0.478 | IDENTICAL 64/64 |
| near-max 1M* | - | 4.57 | 4.56 | 8.39 | 3.20 | 0.183 | 5.89 | 2.14 | 0.099 | timing only |

\* ctx 1,048,576, `--start-pos 1048000`, 16 tokens, KV beyond the prompt zeroed: timing only, not real context. The prefill column is the `mbench` prefill with DFlash2 injection; plain prefill is in the table above. Near-max decode was run with separate CLI processes.


## Models

| Model | Weights under `$MODELS` | Declare | Build | Binary |
|---|---|---|---|---|
| Inkling-2-Mini (26.4B MoE, 5.4B active) | `Inkling-2-Mini-UD-IQ4_XS.gguf` (default), `Inkling-2-Mini-AD-Q4_K.gguf` | 21 GB | `make -f engine/inkling/Makefile -j12` | `build/orinfer` |
| GigaChat4-37B-A4B (MoE) | `gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf`, `gigachat4-fp8-gguf/GigaChat4-37B-A4B-FP8-native.gguf` | 28 / 44 GB | `make -f engine/gigachat4/Makefile -j12 all full` | `build/g4/g4_full` |
| Ornith-1.5-35B-A3B (MoE) | `ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf`, `ornith-1.5-35b-a3b-fp8-gguf/Ornith-1.5-35B-A3B-FP8-native.gguf` | 24 / 41 GB | `make -f engine/ornith/Makefile -j12 all` | `build/orn/orn` |
| Qwen4-35B-A3B (MoE) | `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`; Swift Q4_K_XL option | 28 GB | `make -f engine/qwen4/Makefile -j12` | `build/q4/q4` |
| Mistral 5 Nano / NemoChonk (95.2B MoE, 6.7B active) | Official HF safetensors `NemoChonk-Nano-95B-A7B-Preview` -> own `m5_convert` packs `m5_nano.m5pk`; `m5_nano_q6sel.patch`; direct unsloth GGUF `UD-Q4_K_XL` shards + MTP (`--mtp`) | Full 55.68 GiB / Q6sel 50.50 GiB | `make -f engine/mistral5/Makefile -j12` | `build/nc/nc` |
| Muse Glimmer 1.5 30B (dense, text) | `muse/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `muse/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 18.9 GiB at 128k plain; 34.4 GiB at 1M with drafter | `make -f engine/muse/Makefile -j12` | `build/muse/muse` |

Mistral 5 Nano packs use per-tensor Q6_0 and Q8_0 with the M5PK format. The loader reads the official safetensors or the packed M5PK file. The vision tower is out of scope; Mistral 5 Nano is text-only. Muse Glimmer 1.5 30B is text-only in orinfer (its `mmproj` vision encoder is not implemented); the DFlash2 drafter loads from its own GGUF.

Qwen4 is the current default work: UD-Q6_K_XL with the Dec-7 MTP head (`--mtp-from`). Swift-Qwen4-35B-A3B Q4_K_XL is a fine-tune and a supported option. Qwen4 split 2 holds only the per-layer token table, which the engine reads through the page cache. Pass `--ple FILE` if the file has another name. The old UD-Q4_K_XL file remains for the moved first-release tests.

The engine uses its own tokenizer in `engine/tok/`. `make TOKENIZER=llama` uses libllama instead. Images for Inkling need `mmproj-Inkling-2-Mini-Q8_0.gguf` next to the model. Qwen4 takes `mmproj-Qwen4-35B-A3B-BF16.gguf` through the server config. `engine/qwen4/Makefile` needs `stb_image.h`; set `STB=/path/to/stb` when the default path is absent.

## Quick start

```bash
export DATA=/data
export MODELS=$DATA/models
export Q6=Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
export MTP=mtp-Qwen4-35B-A3B-Q8_0.gguf
make -j12
./build/q4/q4 gen --model $Q6 --mtp-from $MTP -p "Explain attention."
./build/orinfer $MODELS/Inkling-2-Mini-UD-IQ4_XS.gguf gen -p "Write a haiku about the sea."
./build/g4/g4_full gen --model $MODELS/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf --raw -p "def fact(n):" -n 128
./build/orn/orn gen --model $MODELS/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf -p "Explain attention."
./build/q4/q4 serve --model $Q6 --mtp-from $MTP --spec adaptive --ctx 32768
make -f engine/mistral5/Makefile -j12
./build/nc/nc --model $MODELS/m5_nano.m5pk --patch $MODELS/m5_nano_q6sel.patch --ctx 262144 --tokens prompt.ids --gen 32 --mode auto --mtp-prompt
./build/nc/nc --model $MODELS/unsloth-q4/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf --mtp $MODELS/unsloth-q4/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --ctx 131072 --tokens prompt.ids --gen 32 --mode auto
make -f engine/muse/Makefile -j12
./build/muse/muse gen --model $MODELS/muse/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --dflash $MODELS/muse/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --tokens prompt.ids --gen 128 --temp 0
./build/muse/muse gen --model $MODELS/muse/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --tokens prompt.ids --gen 128 --temp 1 --top-p 0.95 --top-k 20 --seed 11
bash tools/q4/make_bundle.sh
python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json
bash /mnt/ssd/pi-agx/start-qwen4.sh
```

The data root is `/data`; create a symlink if the models live elsewhere. The bundle serves Qwen4 with image input on port 8105. The Pi script starts the Qwen4 HTTP server on port 8107; `/mnt/ssd/pi-agx/stop-qwen4.sh` stops it. The server API and config are documented in `serve/README.md` and `tools/q4/serve/`. Run `make -f engine/qwen4/Makefile rank` to build `our_freq_rank.i32`.

## Speculative decoding

- All six engines draft tokens and verify whole rows. Greedy output is bit-identical to plain decoding. Sampled output has the same distribution.
- Greedy MTP uses an online acceptance EMA with cap 6 and confidence floor 0.74. A low-acceptance regime uses cap 4 and cumulative floor 0.69. At T>0 the cap is 6 with cumulative floor 0.60. `--adapt-thr` selects the old static threshold.
- The 2-bit draft screen works for Q6_K and Q8_0 output heads. It rescores the top 384 candidates exactly.
- The ranked draft head uses 40 960 rows from the project corpus frequency (`--dh-rank F --dh-n 40960`). For Q6_K_XL, `--mtp-from FILE` loads the Dec-7 MTP head from a separate GGUF.
- A hybrid suffix/n-gram proposer (8-grams, up to 4 tokens) takes over on repeated text. At T>0 the drafter samples each draft token with the target temperature, top-k and top-p. Verification uses lossless rejection sampling.
- `--drafter dflash2` uses the RadixArk DFlash2 block-8 drafter. It works with greedy output only.
- NemoChonk MTP: fixed depth 1 gives +3–8% on high-acceptance prompts. `--mode auto` selects the depth. Greedy spec is bit-identical to plain. T>0 uses exact rejection sampling. Adaptive T>0 selects exact plain sampling because sampled verify is slower. `--smpcheck` passes with TV 0.0060 at top-k 32.
- Unsloth UD-Q4_K_XL MTP loads with `--mtp` (Q8_0 or BF16). Greedy d1-3 and auto are identical 32/32; `--smpcheck --top-k 32` passes with TV 0.00466.
- Muse Glimmer 1.5 loads its DFlash2 drafter with `--dflash` (block 16, 5 layers, selector rank 256/top 16, loaded directly from the drafter GGUF). Greedy spec==plain is identical 64/64 at every measured depth; T=1 uses exact rejection sampling (`--smpcheck` TV 0.00115 at 200k trials, temp 1, top_p 0.95, top_k 20, seed 11). One `mbench` process runs plain/spec x greedy/T=1 on a snapshot of one prefill.

## Context and extras

- The F16 KV cache extends to 262 144 tokens with `--ctx`.
- NemoChonk context is memory-bound. KV and indexer keys cost 23,040 B/token (22.5 KiB): 8 attention layers + 1 MTP layer, each with K 256 floats, V 256 floats and indexer key 128 floats (2,560 B). Fixed state: GDN 31.7 MB, 3-row MTP snapshots 95 MB, prefill buffers 1.48 GiB (1.65 GiB with `--mtp-prompt`). The Q6sel arena is 50.50 GiB of 61.4 GiB total. Pass `--ctx N`. For Q6sel, maximum context is 262144 (256k); KV at 256k is 6.04 GB. Device free after state at 256k is 3.245 GiB; VmHWM is 59.03 GB. The memory ceiling is about 310k tokens; 512k does not fit. The unsloth UD-Q4_K_XL arena is 51.29 GiB with MTP Q8_0; its verified max context is 128k (`--ctx 131072`). 160k and 192k hit the memguard floor; 256k does not fit.
- `--kv fp8` halves the KV cache and enables `--ctx 1048576`. The KV cache is 1.65 GiB at 131k.
- The prefix cache (`--prefix-memory-gib`, default 2.0 GiB) reuses prompt prefixes. The 8k TTFT falls from 8.6 s to 0.009 s on a hit. The cache uses an LRU budget.
- For requests with prompt and max_tokens at most 2048, an indexer-off fast path is bit-identical. It adds 2.6 % at 1k greedy and cuts TTFT from 1.50 s to 0.90 s.
- Quality paths are opt-in. `--prefill-int8` adds +0.046 KLD, `--vi8 dense|expert|all` adds +0.027 KLD, and `--kv fp8` adds +0.00011 KLD. `--kv i8`, `--kv q3` and `--kv q2` fail the KLD gate.

## Limits

- The target is one AGX Orin 64 GB board (sm_87). This is a development preview, not a container, and one process holds one model.
- QSA prefill is quadratic at depth. A 512k prefill takes about 39 min, and no full 1M prefill was run.
- Q6sel Mistral 5 Nano context is limited by memory. The maximum is 256k (`--ctx 262144`); 512k does not fit. A long prefill at 256k crosses the 2.5 GB memguard floor; the long 32k prefill is verified at 192k (`--ctx 196608`). Long prefills slow down at large `--ctx` because the score buffer shrinks the prefill chunk.
- Unsloth UD-Q4_K_XL is limited to 128k context (`--ctx 131072`). 160k and 192k cross the 2.5 GB memguard floor; the long-prefill ceiling is about 155–160k.
- Muse Glimmer 1.5 context is 1,048,576 tokens and fits: global KV 13.0 GiB + fixed local ring 78 MiB; device used 33.6 GiB at ctx 1M with the drafter. A full 1M prefill was not run; 131k prefill is 240 tok/s. Plain decode is 7.35-8.25 tok/s (1k..128k); DFlash2 spec reaches 70.7 tok/s on a high-acceptance prompt and 44.1 tok/s at 128k.

## More

- [STATUS.md](STATUS.md), [DESIGN.md](DESIGN.md), [PROFILE.md](PROFILE.md) and `engine/*/STATUS*.md` document the measured state and design. [engine/mistral5/STATUS.md](engine/mistral5/STATUS.md) covers Mistral 5 Nano and [engine/muse/STATUS.md](engine/muse/STATUS.md) covers Muse Glimmer 1.5 30B.
- [docs/benchmarks.md](docs/benchmarks.md) holds the first-release comparison, old depth tables, footnotes and reproduction notes.
- [docs/agentic-tests.md](docs/agentic-tests.md) holds the 75-minute agentic tests. [docs/demos.md](docs/demos.md) holds the Browser OS and horse screenshots.
- [docs/pi-comparison.md](docs/pi-comparison.md) holds a three-model quality comparison through the Pi harness. [docs/long-horizon.md](docs/long-horizon.md) holds the long-horizon engineering tasks (embedded library and aircraft simulation).
- Social cards: [Qwen4](docs/figures/qwen4-orinfer-reddit.png), [Mistral 5 Nano](docs/figures/nemochonk-orinfer-reddit.png).
- [docs/inkling-bench.md](docs/inkling-bench.md), [docs/core-layout.md](docs/core-layout.md) and [docs/v0.2-notes.md](docs/v0.2-notes.md) hold module details.
- Regression checks: `tools/check.sh`, `tools/g4/reg4.sh`, `tools/orn/job_regress.sh`, `tools/orn/spec_check.py` and `serve/tests/`. Run them after kernel changes.
