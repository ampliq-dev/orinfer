# Qwen4-35B-A3B (qwen4exp) module — status

File: `/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` (unsloth UD-Q4_K_XL, two
splits; split 2 holds only the PLE table `per_layer_token_embd.weight`, 11.5 GB IQ4_NL).
Build: `make -f engine/qwen4/Makefile -j6` -> `build/q4/q4`.

## Done

- Loader (split 1 into the arena, 22.4 GiB; PLE table stays in the file, mmap + page cache, host gathers 16 rows per
  token into pinned memory read by the GPU), tokenizer (`qwen4` pre-tokenizer), chat front.
- Decode, one token per call, one CUDA graph per token: hyper-connections (hc norm / W_di / W_up mix, combine),
  PLE at layer 1, GDN (sigmoid gate), attention with the indexer cache (raw + pooled keys), MoE, hc head.
  Dense attention only (exact while a position sees <= 512 complete blocks, i.e. up to position 2050).
- Chunk prefill (`q4_prefill.cuh`, tensor-core GEMMs, Q5_K tile added, K = 8192 / 256 compiled): same scope.

## Accuracy (24-token prompt, FP64 reference `tools/q4/qwen4_ref.py`)

| | top-1 vs FP64 | KL(top-64) median / max |
|---|---|---|
| engine decode | 22 / 24 | 0.010 / 0.12 |
| llama.cpp (same file) | 23 / 24 | 0.015 / 0.11 |

- Decode drift comes from the q8_1 activations of the matvecs. The W_up matvec of the hc mix (K = 256) had to
  take f32 activations: with q8_1 the mixed vector of layer 0 was off by 1 % (emulated exactly in numpy).
- Chunk prefill (f16 activations): residual within 1e-3 of FP64 up to layer 24; last-row argmax = reference.
- Compare tools: `tools/q4/q4cmp.py` (per-layer dumps), `tools/q4/klcmp.py` + `tools/q4/llprobs.py` (logits).

## llama.cpp reference (same file, `-ngl 99 -fa on -c 32768`, PLE on CPU, lazy mmap; greedy, 256 tokens)

| prompt | mode | pp t/s | tg t/s | acceptance |
|---|---|---|---|---|
| 1024 | plain | 663 | 31.4 | |
| 1024 | MTP n-max 1 | 645 | 43.1 | 78 % |
| 1024 | MTP n-max 2 | 641 | 39.9 | 51 % |
| 8192 | plain | 709 | 30.9 | |

llama.cpp MTP output is not identical to its plain output (diverges after 12 / 71 tokens).

## Open

QSA block selection beyond 2050 positions; speed (graph-only timing, fused hc kernels); MTP drafter and verify
rows; server bundle; vision.
