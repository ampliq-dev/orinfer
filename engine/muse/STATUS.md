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
  - 1027 tokens: max 0.392, KLD 4.5e-4; 4096 tokens: max 0.218, KLD 4.1e-5; 8169 tokens: max 0.472, KLD 3.7e-4.
- Greedy spec==plain: IDENTICAL 128/128 on four prompts and at depth 1k in `mbench`; DFlash2 never changes greedy output.
- T=1 rejection sampling: `smpcheck` (temp 1, top_p 0.95, top_k 20, seed 11, 200,000 trials): TV 0.00102, max|dP| 0.00084.
- PC timing (development only): prefill 1.53-1.58k tok/s (1k/4k/8k); plain decode 22.7 tok/s; spec decode 66-261 tok/s on 128-token generations depending on prompt acceptance.

## Orin measurements (MAXN, jetson_clocks, exclusive GPU)

[ORIN_RESULTS_PLACEHOLDER]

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
