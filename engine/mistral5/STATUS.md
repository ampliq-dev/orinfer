# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) — engine status

Branch: `nemochonk` (worktree `/mnt/ssd/orinfer-nemochonk` on the Jetson, local worktree
`/home/ampliq/d/jetson/work/orinfer-m5`). Target weights: the official Hugging Face checkpoint
`/home/ampliq/d/models/NemoChonk-Nano-95B-A7B-Preview` (`consolidated-*.safetensors`, 60,861
tensors). No external converted checkpoint or reference engine binary is used as an input; the
`llama-nemochonk` GGUF build is used only as an optional black-box logits/tokenizer oracle.

## Done

- **M1 design + loader.** `DESIGN.md` (architecture, tensor map, forward math, memory, plan).
  Verified official storage: dense BF16, router biases F32, routed experts U8 MXFP4 (OCP packed
  adjacent nibbles) + U8 UE8M0 `weight_scale`, 112 optional FP8 `qscale_weight` F32 tensors ignored
  (original-precision BF16 dense path). Own converter `m5_convert` -> packed engine file `M5PK`
  (`m5_nano.m5pk`, 55.68 GiB incl. MTP; trunk-only mask 53.94 GiB). Loader `m5_model.cu` reads
  either the official safetensors directory directly (host mmap/H2D, vectors widened BF16->F32,
  experts stacked) or M5PK via O_DIRECT staging. Converter/packed loader verified bit-identical on
  tensor hashes (token_embd, output_norm, GDN q, routed expert up/down).
- **Kernels.** Own sm_87 kernels in `m5_kernels.cuh`: BF16 GEMV R=1..4, BF16 GEMM (chunk prefill),
  hyper-connection read/write, RMS/LayerNorm, GDN conv + L2 + delta-product, dense/sparse decode
  attention, prefill attention, indexer top-2048 radix selection, router/top10, MoE up/down (decode
  R rows and union GEMM for prefill), MTP forward/append. Unit-tested on the 4090 against CPU
  reference: wr_read_rms 4.8e-7, gemv_bf16 5.7e-6, GDN conv/L2 7.5e-8, GDN delta 2.8e-9 (state
  3.5e-10), attention 1.2e-7, sparse decode attention 1.4e-7, router weights 3e-8, MoE up/down
  6e-7/4.8e-7, GEMM 5.2e-6, indexer select exact, MoE union up/down 1.9e-6/1.6e-7.
- **CPU float reference** (`m5_ref`, own implementation from the documented math, double
  accumulation). On the 10-token prompt `2599,15327,47938,142486,148678,2584,1327,58479,17234,1046`
  it gives 10/10 greedy argmax agreement with the black-box llama oracle; max|dlogit| 0.08-0.58,
  cosine 0.9996-0.99998 (oracle uses its own activation/KV quantisation). 8-token greedy
  continuation `7806 1284 1923 7510 1032 1049 1058 27169` matches the oracle argmax at all 8
  positions exactly. On the 27-token prompt `1077,3747,...` it gives 27/27 argmax agreement with the
  oracle, max|dlogit| 1.29, full-vocab KL 0.0015 mean / 0.0097 max. MTP reference hook
  (`--mtp-test`) implemented for GPU parity (`mtp.draft` tok 1033 -> 1408 on BF16 weights).
- **Prefill + MTP.** Chunk prefill (T<=256, FP32-activation BF16/FP8 GEMM, optional BF16 WMMA
  tensor-core path, union-of-experts MoE GEMM, indexer top-2048 radix selection, flash-style sparse
  attention, MTP prompt-cache fill option). Multi-depth MTP draft/verify (depths 1-3, recursive
  MTP hidden feedback, prompt cache fill, per-row GDN snapshots so a rejection never re-runs a
  target token, target-hidden catch-up append, per-depth CUDA graphs). 2-bit draft-head screen
  (BF16 and FP8 head) with exact rescore (`--dh-screen`). Decode sparse indexer selection for
  context >2048.
- **FP8 companion for Orin memory headroom** (own quant of the official BF16 dense weights; the
  official checkpoint stores BF16 dense matrices, and routed experts are already MXFP4). Format
  `F_FP8`: E4M3 codes per weight + F16 block scale per 32 values; all BF16 matrices including
  token_embd and output head are quantised (experts stay exact MXFP4 from the packed model).
  Stored as a 5.02 GiB patch (`m5_nano_fp8.patch`, produced by
  `m5_convert ... --fp8-patch`) loaded alongside the packed main file via `M5_PATCH`/`--patch`:
  packed plan drops from 55.681 GiB to **51.250 GiB** (trunk 53.940 -> 49.578 GiB), so the full
  MTP model fits the 61 GiB Orin with margin. Accuracy vs BF16 reference (2-token + 10-token
  prompts): greedy argmax 10/10, max|dlogit| 0.8-1.4, mean|dlogit| 0.12, full-vocab KL mean
  0.0059, top-64 KL mean 0.0051. CPU ref supports `M5_PATCH=...` with the same FP8 decoder.
  Unit-tested FP8 GEMV/GEMM/TC/embed/head kernels against CPU dequant (max err ~1e-5; TC ~4e-2
  from BF16 activation rounding).

## In progress / next

- Orin copy of the 55.68 GiB packed model (running), then GPU parity vs `m5_ref` (max|dlogit|,
  greedy tokens), load time/free memory for full+MTP vs trunk-only, plain decode/prefill tok/s,
  MTP spec gate and acceptance, head screen/rank optimisation, KLD check.

## Open

- Tokenizer: `engine/tok` supports qwen35/o200k/gigachat4 splitters and GGUF vocab+merges; the
  official release ships `tekken.json` (n4-v6/tekken pretokenizer, 262144 tokens, 532391 merges
  reconstructed from ranks in converted GGUFs). `--tokens FILE` (i32) is used for all current
  tests; native tekken support is pending.
- Vision tensors (`vision_encoder.*`, `patch_merger.*`, `vision_language_adapter.*`,
  `pre_mm_projector_norm.*`, 3.05 GiB) are out of scope and never loaded.
- Quant variants (FP8 dense using the published `qscale_weight`, community Q3_K_M/IQ3_S/etc.) not
  implemented yet; original BF16 dense + MXFP4 experts is the reference path.
