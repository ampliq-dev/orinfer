# Muse Glimmer 1.5 30B — engine status

Branch `muse` (worktree `/home/ampliq/d/jetson/work/orinfer-muse` on the PC, `/mnt/ssd/orinfer-muse` on the Orin).
Target: `unsloth/Muse-Glimmer-1.5-30B-GGUF` `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (14.61 GiB) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.75 GiB). Text only; vision (`mmproj`) is out of scope.

## Model and loader

- 52-layer dense causal transformer, hidden 6656, 39 local layers (SWA 2048, NORM RoPE theta 500000) + 13 global layers (NoPE), gated attention (sigmoid gate on the attention output), 32 Q / 2 KV heads (head_dim 128), QK RMSNorm (q weight 3.87, k weight 1.0, eps 1e-5), SwiGLU FFN 19968, centered pre/post norms (post eps 1e-8), embedding RMSNorm, final norm + 202,048-vocab head, logit scale 0.1961161345 and 20*tanh softcap.
- GGUF: 731 tensors (418 Q4_K + 313 F32). The loader maps the raw tensor data region of the GGUF file into the GPU arena (no relayout) and uses the Q4_K blocks directly. Norm weights already include the `1+w` shift; Q/K projection weights are in ggml's interleaved NORM-rope layout (as produced by the reference conversion), so target RoPE pairs adjacent dims. The DFlash2 drafter keeps HF's NEOX (rotate-half) layout.
- Tokenizer: own `engine/tok` native BPE (`inkling2` pre-tokenizer) from the GGUF.
- Memory: weights 14.60 GiB; drafter 1.74 GiB; local KV ring 39 x 2 x 2048 x 128 x 2 B (K and V) = 78.0 MiB fixed; global KV 13 layers = 13,312 B/token (13 KiB/token): 1.625 GiB at 128k, 13.0 GiB at 1M. Feature ring 260 MiB; drafter context ring 40 MiB.

## Forward

- `engine/muse/muse_kernels.cuh`: own kernels. Prefill uses a Q4_K fragment-direct f16 tensor-core GEMM (`k_gemm_q4k`, BM=128, BK=128 stages, BN=64/128, cp.async pipeline). Decode and verify use an int8 tensor-core Q4_K GEMM (`k_gemm_q4k_i8`, `mma.m16n8k32.s8` per 32-value group with scale/min correction in the f32 epilogue; weights staged as raw 80-byte rows, activations quantized to q8 with per-32-group float scale and code sum; BN=8 for T<=8, BN=16 otherwise). Column arithmetic is independent of R/BN, so plain R=1 and verify R=16 are bit-identical. The DFlash2 block (B=16) and small drafter injection (m<=16) use the same int8 TC GEMM; prefill injection keeps the f16 FD GEMM.
- Target attention `k_attn_flash`: f16 tensor-core flash attention, 8 query tokens x 16 q heads per KV head per block, FK=32 key tiles, f16 KV cache (SoA `[kv][pos][head_dim]`), online softmax, fused sigmoid gate epilogue. Decode/verify use fixed split-K (4 local, 32 global) with a deterministic merge; a row's arithmetic does not depend on the other rows in the batch, so verify R=16 is bit-identical to plain R=1. Prefill uses S=1.
- Decode/verify: one CUDA graph per batch width R (lazy capture; R=1 plain, R=k+1 verify). Prefill: eager chunked forward (chunk 512), KV commit and drafter context injection after each chunk.
- DFlash2 (`arch dflash`, block 16): 5 layers, 32 Q / 8 KV heads, conv kernel 2 / group 16, selector rank 256 / top 16, target taps = layer inputs 2, 14, 26, 38, 50. Implemented directly from the drafter GGUF (no conversion): f16/bf16 conv projections, Q4_K block projections, selector BF16 codebooks and 16x16 lattice kernel, per-block CUDA graph, full context injection (fc + 5 layers K/V) and lossless rejection sampling. llama.cpp also supports this drafter format (`--spec-type draft-dflash2 -md`, verified with the reference tree); our extraction/tap convention matches it.

## PC RTX 4090 correctness

- Tokenizer: `tokcheck vocab` 404,096 pieces, 0 mismatches; corpus 9 records / 139,602 B / 46,752 tokens in all four modes, 0 tokenize mismatches, 72 detokenize cases, 0 stream mismatches.
- Greedy tokens vs llama.cpp oracle (`llama-nemochonk`, black box), final int8 TC path: IDENTICAL 32/32 on "The capital of France is", code prompt, and "Explain in two sentences why the sky is blue."; IDENTICAL 16/16 on 1027- and 4096-token code prompts. (The 8169-token prefill prompt has top two oracle logits 0.024 apart; prefill logits differ by max 0.47 and KLD 0.00037, so that first token is a near tie. The intermediate DP4A prototype had p3 flipping only the last token at a near tie; that path was replaced. On the final int8 TC path p3 matches the oracle 32/32.)
- Logits parity vs oracle (f32, post-softcap):
  - 1 token: max|dlogit| 0.175, KLD 4.2e-5
  - 2 tokens (BOS + Hello): max 0.351, KLD 5.2e-4
  - 3 short prompts: max 0.21-0.22, KLD 2.3e-4 .. 4.1e-4
  - 1027 tokens: max 0.196, KLD 2.7e-4; 4096 tokens: max 0.753, KLD 2.5e-4; 8169 tokens: max 0.472, KLD 3.7e-4.
- Greedy spec==plain: IDENTICAL 64/64 in `mbench` on p1/p2/p3, depth 1k/4k/8k/32k/128k, and the p1 64-token run; DFlash2 never changes greedy output.
- T=1 rejection sampling: `smpcheck` (temp 1, top_p 0.95, top_k 20, seed 11, 200,000 trials): TV 0.00115, max|dP| 0.00066.
- PC timing (development only, RTX 4090): prefill 1.8-1.9k tok/s with BN=128 (1k/8k); final int8 TC plain decode 27.2 tok/s; spec decode 62-258 tok/s depending on prompt/acceptance (p1 greedy ~258, T=1 ~102; depth 1k code greedy ~63).
- Orin `mbench` greedy spec==plain IDENTICAL 64/64 at every depth (1k/4k/8k/32k/128k) and on the short high-acceptance prompt. Orin p1 greedy 32/32 identical vs oracle was measured on the FD decode; final i8 TC path matches oracle on PC. Orin prefill path is unchanged (FD kernel) so prefill logits/token parity from the earlier runs still applies.

## Orin measurements (MAXN, jetson_clocks, exclusive GPU)

Hardware: AGX Orin 64 GB, 16 SM, sm_87, CUDA 13.2. Binary built on Orin with nvcc 13.2 for sm_87.
Model files verified sha256 (main `638bff03...d584fa`, dflash `06617fd2...e4be9`).

### Files and load

- Plain (no DFlash2): load 7.0-8.5 s; arena 14.597 GiB; device used 18.9 GiB at ctx 131072; VmHWM 17,061 MB; MemAvailable ~43.6 GB.
- With DFlash2: load 7.4-9.0 s; arena 16.339 GiB; device used ~19.0 GiB at ctx 8192 (includes 0.47 GiB snapshot); 33.6 GiB with DFlash2 (31.47 GiB plain), VmHWM 30.9 GB (28.7 GB plain) at ctx 1,048,576; VmHWM ~17.6 GB at 8k.
- KV: global layers 13,312 B/token (13 KiB): 1.625 GiB at 128k, 13.0 GiB at 1M. Local ring 78.0 MiB fixed. Feature ring 260 MiB; drafter context ring 40 MiB.
- Max context: 1,048,576 tokens (`--ctx 1048576`) fits with DFlash2. A full 1M prefill was not run; near-max decode was measured at `--start-pos 1048000` with zeroed KV beyond the 6-token prompt (timing only).

### Prefill

- Plain, no drafter (FD kernel, unchanged from the previous commit): 1027 tok in 3654 ms = **281.1 tok/s**; 8169 tok in 27924 ms = **292.5 tok/s**.
- With DFlash2 context injection (`mbench`): 1027 = 277.98 tok/s; 4096 = 292.43; 8169 = 289.33; 32768 = `278.2`; 131072 = 240.3.

### Decode by depth

One `mbench` process per depth: prefill once, snapshot state, run plain greedy, spec greedy, plain T=1 and spec T=1 for 64 tokens each. Prompt files are slices of the repo source text. T=1 = temperature 1, top_p 0.95, top_k 20, seed 11. DFlash2 uses 15 drafts. Decode and verify both use the int8 tensor-core `mma.m16n8k32` Q4_K GEMM with the same per-row arithmetic (greedy spec==plain bit-identical).

| Depth | Prefill tok/s | Plain greedy | Plain T=1 | Spec greedy | tok/round | accept | Spec T=1 | tok/round | accept | Greedy spec==plain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1k (1027) | 278.0 | 8.23 | 8.21 | 17.61 | 3.20 | 0.169 | 12.74 | 2.29 | 0.094 | IDENTICAL 64/64 |
| 4k (4096) | 292.4 | 8.14 | 8.11 | 19.19 | 3.56 | 0.187 | 20.38 | 3.71 | 0.203 | IDENTICAL 64/64 |
| 8k (8169) | 289.3 | 8.12 | 8.09 | 16.56 | 3.05 | 0.146 | 13.94 | 2.56 | 0.120 | IDENTICAL 64/64 |
| 32k (32768) | `278.2` | 7.94 | 7.90 | 25.68 | 4.92 | 0.290 | 17.02 | 3.15 | 0.158 | IDENTICAL 64/64 |
| 128k (131072) | 240.3 | 7.38 | 7.35 | 44.07 | 9.14 | 0.594 | 31.34 | 6.40 | 0.478 | IDENTICAL 64/64 |
| near-max 1M* | - | `4.57` | `4.56` | `8.39` | `3.20` | `0.183` | `5.89` | `2.14` | `0.099` | (separate CLI runs) |

\* 1M = ctx 1,048,576, `--start-pos 1048000`, 16 tokens, KV beyond the prompt zeroed: timing only, not real context. Prefill column is mbench prefill with DFlash2 injection.

Short high-acceptance prompt (p1, 6 tokens, 64 tokens generated): plain greedy 8.25, spec greedy 70.71 tok/s (12.80 tok/round, accept 0.797, IDENTICAL 64/64); plain T=1 8.21, spec T=1 28.24 tok/s (4.92 tok/round, accept 0.277).

Decode: plain is 7.35-8.25 tok/s (below the ~12 tok/s byte floor; the int8 TC GEMM is weight-bandwidth and epilogue bound). DFlash2 verify uses the same int8 TC kernel for all R rows, so a round costs about 1.5x a plain step at 1k and spec speed scales with accepted tokens per round. Near-max 1M decode is attention/KV bound (4.57 tok/s plain).

Oracle parity on PC (int8 TC path): p1/p2/p3 greedy IDENTICAL 32/32; depth 1027/4096 greedy IDENTICAL 16/16; logits KLD 2.5e-4..3.7e-4 (prefill unchanged); smpcheck TV 0.00115. The earlier DP4A prototype had p3 diverging only at the last token on an argmax near tie (q8 activation rounding/accumulation order vs the oracle's quant path, not a bug); the final int8 TC path matches the oracle on p3 and the 1027/4096 prompts.
Note: Orin p1 greedy oracle check: `Orin p1 greedy 32/32 identical was checked on the earlier FD decode; the final i8 TC path is identical on PC p1/p2/p3 and deterministic on the same kernels on sm_87.`.

## Commands

```bash
make -f engine/muse/Makefile -j12                 # sm_87 binary build/muse/muse (+ mbench target)
./build/muse/muse gen --model M --dflash D --tokens prompt.ids --gen 256 --temp 0
./build/muse/muse gen --model M --tokens prompt.ids --gen 256 --temp 1 --top-p 0.95 --top-k 20 --seed 11
./build/muse/muse smpcheck --model M --dflash D --tokens prompt.ids --temp 1 --top-p 0.95 --top-k 20 --seed 11
./build/muse/mbench M D prompt.ids CTX GEN DRAFTS
```

`mbench` prefills once, snapshots KV/feature/drafter state, then runs plain greedy, spec greedy, plain T=1 and spec T=1 on the same prefill.

## Limits / open items

- Vision is not implemented (text-only). No HTTP server integration yet.
- Drafter proposals use raw head logits (the drafter GGUF carries no logit scale/softcap metadata) and the selector has no post-softcap; matches the reference DFlash2 graph.
- Near-max decode timing uses `--start-pos` with zeroed KV beyond the prompt (`mbench` synthetic start) unless a full long prefill was run; noted in the table.

## eGPU experiment (RTX 3080 over OCuLink, 2026-12-26)

Worktree `/mnt/ssd/orinfer-main`, `main`; build is now sm_87+sm_86 fatbin.
This is a separate plain-target worker path, not a change to the existing
single-GPU defaults or DFlash2.

- Added partial-range Engine loading/execution (`first_layer,last_layer,
  external_x,skip_head`), compact GGUF loader for selected layers, AF_UNIX
  workers in `engine/muse/muse_egpu.cu`, CLI `egpu-worker`/`tokenize`, and
  `tools/egpu_muse.py`. Only x[T,E] crosses between GPUs; state stays local.
- Chosen split **20**: Orin prefix has token_embd + layers 0–19 (compact arena
  5.777 GiB); RTX 3080 suffix has layers 20–51 + output head/norm (8.820 GiB
  arena), 0.237 GiB free of 9.646 GiB after graph capture. Each layer is
  272,311,296 B; output head is 756,467,712 B; full model 14.597 GiB.
- Muse Q4_K_XL, ctx 4096, MAXN/jetson_clocks, plain target, same binary for both:
  decode emitted32 after prompt6: baseline 8.43 tok/s (31 steps/3794.9 ms =
  122.42 ms/step), hybrid **12.99 tok/s** (31 steps/2462.9 ms = 79.448 ms/step)
  = **+54.1% speedup, −35.1% per-step latency**. Stage means: prefix 45.70 ms,
  suffix 33.75 ms. A smaller split28 gave only 90.56 ms/step.
- Prefill prompt1024: baseline 3424.3 ms = 299.04 tok/s, hybrid 2171.0 ms =
  **471.66 tok/s (+57.7%)**. Decode after 1k prompt/gen16: baseline8.63 vs
  hybrid13.24 tok/s (+53.4%). Prompt6 prefill:26.67 →47.21 tok/s (+77%).
- Gates: greedy tokens identical to one-GPU baseline **32/32** (prompt6) and
  **16/16** (prompt1024). Modified main default mode still gives original
  32/32 and same timing within0.03%. Worker logs report Orin cc8.7 pci0000 vs
  NVIDIA GeForce RTX3080 cc8.6 pci0005:01:00.
- **DFlash2 on Orin is still much faster in absolute terms** on the short prompt:
  59.77 tok/s, 3 rounds, 10.67 tok/round, accept0.659, same32 tokens. eGPU is
  target-only plain here; combining DFlash2 feature taps/drafter/verify with
  the split is required before claiming the fastest Muse mode.
- Scope: only target plain greedy, ctx<=4096 tested; no sampling, server, or
  long-context testing. Details `EGPU.md`; raw logs and model-selection
  analysis in sibling experiment repo `orinfer-egpu`.
