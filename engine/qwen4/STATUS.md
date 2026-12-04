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

## Server (port 8105)

`q4 serve` (`q4_serve.cuh`): the JSON-lines engine protocol of the Ornith module (generate / tokenize / detokenize /
status / reset / cancel / quit), `--ctx N` (<= 65536), `--spec none|off|auto`, `--dh-rank F` (draft head, 65,536 rows).
Per request `speculation`: `off` = plain steps, `auto` = MTP rounds with the gate (prior restored per request); greedy
output identical in both. Sampling: temperature / top_k / top_p / seed (host sampler); min_p, penalties, logit_bias
ignored. A prompt that strictly extends the live sequence continues it, otherwise reset + chunk prefill (no checkpoints).
HTTP: the gigachat4-serve server with the `qwen4` profile (`tools/q4/serve/`: qwen4.py, Qwen4.jinja, run_server.py,
q4serve.json; reasoning efforts off / low / high / xhigh). Bundle: `bash tools/q4/make_bundle.sh` ->
`/data/orinfer-qwen4-out/bundles/<rev>-q4/`; start `python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json`
(model ~26-28 GB resident).

Speed (bundle 952c603-q4, ctx 32768, speed harness cells.py: token-id prompts, 256 tokens greedy, ignore_eos, stream):

| prompt | mode | ttft s | pp t/s | tg t/s |
|---|---|---|---|---|
| 1024 | off | 0.93-0.98 | 1046-1104 | 45.2-45.5 |
| 1024 | auto | 0.96 | 1070 | 52.3-52.4 (acceptance ~75 %) |
| 8192 | off | 7.57 | 1083 | 43.1 |
| 8192 | auto | 7.59 | 1081 | 47.1 (acceptance ~70 %) |

Checks over HTTP: English and Russian chat answers sensible; greedy auto == off (300 tokens, identical text); a client
disconnect cancels the generation (engine reason cancel, next request served).

## Open

QSA block selection beyond 2050 positions; speed (graph-only timing, fused hc kernels); the gate never leaves plain steps
within a request once acceptance drops (it learns only from drafting rounds); vision.
