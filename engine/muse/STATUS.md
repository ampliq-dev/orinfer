# Muse Glimmer 1.5 30B — engine status

Branch `muse` (worktree `/home/ampliq/d/jetson/work/orinfer-muse` on the PC, `/mnt/ssd/orinfer-muse` on the Orin).
Target: `unsloth/Muse-Glimmer-1.5-30B-GGUF` `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (14.61 GiB) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.75 GiB). Text only; vision (`mmproj`) is out of scope.

## Model and loader

- 52-layer dense causal transformer, hidden 6656, 39 local layers (SWA 2048, NORM RoPE theta 500000) + 13 global layers (NoPE), gated attention (sigmoid gate on the attention output), 32 Q / 2 KV heads (head_dim 128), QK RMSNorm (q weight 3.87, k weight 1.0, eps 1e-5), SwiGLU FFN 19968, centered pre/post norms (post eps 1e-8), embedding RMSNorm, final norm + 202,048-vocab head, logit scale 0.1961161345 and 20*tanh softcap.
- GGUF: 731 tensors (418 Q4_K + 313 F32). The loader maps the raw tensor data region of the GGUF file into the GPU arena (no relayout) and uses the Q4_K blocks directly. Norm weights already include the `1+w` shift; Q/K projection weights are in ggml's interleaved NORM-rope layout (as produced by the reference conversion), so target RoPE pairs adjacent dims. The DFlash2 drafter keeps HF's NEOX (rotate-half) layout.
- Tokenizer: own `engine/tok` native BPE (`inkling2` pre-tokenizer) from the GGUF.
- Memory: weights 14.60 GiB; drafter 1.74 GiB; local KV ring 39 x 2 x 2048 x 128 x 2 B (K and V) = 81.8 MB fixed; global KV 13 layers = 13,312 B/token (13 KiB/token): 1.70 GiB at 128k, 13.0 GiB at 1M. Feature ring 272 MB.

## Forward

- `engine/muse/muse_kernels.cuh`: own kernels. Q4_K fragment-direct f16 tensor-core GEMM (`k_gemm_q4k`, BM=128, BK=128 stages, BN=16 for decode/verify, BN=64 for prefill, cp.async 2/4-stage pipeline); per-row arithmetic is independent of the token tile, so prefill/decode/verify produce the same row results for the same inputs.
- Target attention `k_attn_flash`: f16 tensor-core flash attention, 8 query tokens x 16 q heads per KV head per block, FK=32 key tiles, f16 KV cache (SoA `[kv][pos][head_dim]`), online softmax, fused sigmoid gate epilogue. Decode/verify use fixed split-K (4 local, 32 global) with a deterministic merge; a row's arithmetic does not depend on the other rows in the batch, so verify R=16 is bit-identical to plain R=1. Prefill uses S=1.
- Decode/verify: one CUDA graph per batch width R (lazy capture; R=1 plain, R=k+1 verify). Prefill: eager chunked forward (chunk 512), KV commit and drafter context injection after each chunk.
- DFlash2 (`arch dflash`, block 16): 5 layers, 32 Q / 8 KV heads, conv kernel 2 / group 16, selector rank 256 / top 16, target taps = layer inputs 2, 14, 26, 38, 50. Implemented directly from the drafter GGUF (no conversion): f16/bf16 conv projections, Q4_K block projections, selector BF16 codebooks and 16x16 lattice kernel, per-block CUDA graph, full context injection (fc + 5 layers K/V) and lossless rejection sampling. llama.cpp also supports this drafter format (`--spec-type draft-dflash2 -md`, verified with the reference tree); our extraction/tap convention matches it.

## PC RTX 4090 correctness

- Tokenizer: `tokcheck vocab` 404,096 pieces, 0 mismatches; corpus 9 records / 139,602 B / 46,752 tokens in all four modes, 0 tokenize mismatches, 72 detokenize cases, 0 stream mismatches.
- Greedy tokens vs llama.cpp oracle (`llama-nemochonk`, black box): IDENTICAL 32/32 on "The capital of France is", code prompt, and "Explain in two sentences why the sky is blue."; IDENTICAL 16/16 on 1027- and 4096-token code prompts. (On one 8169-token prompt the top two oracle logits are 0.024 apart and our 0.47-max logit difference flips them; KLD is 0.00037.)
- Logits parity vs oracle (f32, post-softcap):
  - 1 token: max|dlogit| 0.175, KLD 4.2e-5
  - 2 tokens (BOS + Hello): max 0.351, KLD 5.2e-4
  - 3 short prompts: max 0.21-0.22, KLD 2.3e-4 .. 4.1e-4
  - 1027 tokens: max 0.196, KLD 2.7e-4; 4096 tokens: max 0.753, KLD 2.5e-4; 8169 tokens: max 0.472, KLD 3.7e-4.
- Greedy spec==plain: IDENTICAL 128/128 on four prompts and at depth 1k in `mbench`; DFlash2 never changes greedy output.
- T=1 rejection sampling: `smpcheck` (temp 1, top_p 0.95, top_k 20, seed 11, 200,000 trials): TV 0.00102, max|dP| 0.00084.
- PC timing (development only, RTX 4090): prefill 1.8-1.9k tok/s with BN=128 (1k/8k); plain decode 22.7 tok/s; spec decode 66-261 tok/s on 128-token generations depending on prompt acceptance.
- Orin p1 greedy tokens vs oracle: IDENTICAL 32/32; `mbench` greedy spec==plain IDENTICAL 64/64 at every depth (1k/4k/8k/32k/128k) and on the short high-acceptance prompt.

## Orin measurements (MAXN, jetson_clocks, exclusive GPU)

### Files and load

- Files on Orin: `/mnt/ssd/models/muse/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (sha256 `638bff03...d584fa`, matching HF/PC) and `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`06617fd2...e4be9`). Binary: `/mnt/ssd/orinfer-muse/build/muse/{muse,mbench}`, built with nvcc 13.2 for sm_87.
- Plain (no DFlash2): load 7.0-8.5 s; arena 14.597 GiB; device used 18.9 GiB at ctx 131072; VmHWM 17,061 MB; MemAvailable ~43.6 GB.
- With DFlash2: load 7.5-9.0 s; arena 16.339 GiB; device used 21.4 GiB at ctx 8192 (includes 0.47 GiB snapshot); 34.38 GiB at ctx 1,048,576; VmHWM 17.6 GB at 8k, 30.9 GB at 1M.
- KV: global layers 13,312 B/token (13 KiB): 1.625 GiB at 128k, 13.0 GiB at 1M. Local ring 78.0 MiB fixed. Feature ring 260 MiB; drafter context ring 40 MiB.
- Max context: 1,048,576 tokens (`--ctx 1048576`) fits with DFlash2 (device used 34.38 GiB). A full 1M prefill was not run; near-max decode was measured at `--start-pos 1048000` with zeroed KV beyond the 6-token prompt (timing only).

### Prefill

- Plain, no drafter: 1027 tok in 3654 ms = **281.1 tok/s**; 8169 tok in 27924 ms = **292.5 tok/s**.
- With DFlash2 context injection (`mbench`): 1027 = 276.9 tok/s; 4096 = 292.4; 8169 = 289.2; 32768 = 277.8; 131072 = 240.2 tok/s (545.7 s).

### Decode by depth

One `mbench` process per depth: prefill once, snapshot state, run plain greedy, spec greedy, plain T=1 and spec T=1 for 64 tokens each. Prompt files are slices of the repo source text (unique code/text, not repeated). T=1 = temperature 1, top_p 0.95, top_k 20, seed 11. DFlash2 uses 15 drafts. `tok/round` and `accept` are measured per round.

| Depth | Prefill tok/s | Plain greedy | Plain T=1 | Spec greedy | tok/round | accept | Spec T=1 | tok/round | accept | Greedy spec==plain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1k (1027) | 276.9 | 4.62 | 4.61 | 11.88 | 3.20 | 0.160 | 10.75 | 2.86 | 0.138 | IDENTICAL 64/64 |
| 4k (4096) | 292.4 | 4.60 | 4.58 | 13.00 | 3.56 | 0.187 | 13.74 | 3.71 | 0.203 | IDENTICAL 64/64 |
| 8k (8169) | 289.2 | 4.59 | 4.58 | 11.12 | 3.05 | 0.146 | 8.94 | 2.42 | 0.105 | IDENTICAL 64/64 |
| 32k (32768) | 277.8 | 4.53 | 4.52 | 19.05 | 5.33 | 0.323 | 12.04 | 3.32 | 0.177 | IDENTICAL 64/64 |
| 128k (131072) | 240.2 | 4.35 | 4.34 | 30.80 | 9.14 | 0.594 | 15.37 | 4.57 | 0.244 | IDENTICAL 64/64 |
| near-max 1M* | - | 3.25 | 3.24 | 6.83 | 3.20 | 0.186 | 4.81 | 2.29 | 0.118 | (separate CLI runs) |

\* 1M = ctx 1,048,576, `--start-pos 1048000`, 16 tokens, KV beyond the prompt zeroed: timing only, not real context. Prefill column in the table is the mbench prefill with DFlash2 injection (plain prefill is in the section above).

Short high-acceptance prompt (p1, 6 tokens, 64 tokens generated): plain greedy 4.64, spec greedy **48.02 tok/s** (12.80 tok/round, accept 0.797, IDENTICAL 64/64); plain T=1 4.63, spec T=1 16.13 tok/s (4.20 tok/round, accept 0.224).

The plain decode rate is below the 12 tok/s byte floor because the fragment-direct Q4_K kernel at BN=16 is ALU-bound on dequant. Verify R=16 does the same tile work for 16 rows, so spec speed scales with accepted tokens per round (high-acceptance greedy 48 tok/s; 128k code prompt 30.8 tok/s). Exact rejection sampling is lossless; T=1 acceptance is lower than greedy.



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
