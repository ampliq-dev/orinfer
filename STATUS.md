# STATUS — orinfer-scratch (from-scratch track)

Updated 2026-11-25, leg 3 (in progress). Branch `scratch`, local commits only.

## What exists and works

| Path | What |
|---|---|
| `engine/mv.cuh` | decode matvec core for Q8_0 / Q4_K / Q5_0 "plane" layouts, q8_1 activations, dp4a; load/dot split |
| `engine/gguf.h`, `engine/model.{h,cu}` | GGUF v3 reader; loader into one `cudaMalloc` arena (O_DIRECT reads, GPU re-layout, no re-quantization, staging freed) |
| `engine/kernels.cuh` | all decode kernels (glue, attention, router, experts, head, argmax, prefetch) |
| `engine/orinfer.cu` | engine (visit plan, CUDA-graph capture) + CLI `run` / `bench` |
| `bench/mvbench.cu` | microbenchmark of the engine's own matvec kernels (CPU-checked) |
| `tools/check.sh` | correctness regression (S1 forced per-visit + logits, S2 free-running logits, S3 greedy) |
| `tools/cmp_s2.py`, `tools/prof_budget.py` | free-running logits check; per-token kernel budget from an nsys sqlite |

Build: `flock -s /data/locks/gpu.lock make -j6` → `build/orinfer`, `build/mvbench`.

## Verified (measured on this box)

**Correctness** (`tools/check.sh`, last run at commit ac6ee39 / d988f28):
- S1 (13 tokens, one token per call, routing forced from the llama.cpp dump): every visit's `l_out`
  within 2.5e-2 rel. RMS of llama.cpp (max 1.95e-2 at first version, 2.5e-2 after fusions); vs the FP64
  arbiter max 1.47e-2–1.81e-2, where llama.cpp itself is at 2.16e-2. Logits KLD vs llama.cpp 2.9e-4–4.6e-4.
  The one top-1 difference on S1 (row 0) is a near-tie: FP64 top-2 gap 0.0098 logits.
- S2 free-running (1,100 tokens fed one per call through the decode path, crosses the 1,024 SWA window):
  KLD(llama.cpp‖engine) mean 1.47e-3–1.70e-3, top-1 98.8–99.1 %, mean NLL within −0.06 … +0.09 % of
  llama.cpp's 1.248225 (tolerances: KLD ≤ 3e-3, top-1 ≥ 98.5 %, NLL ±0.5 %).
- S3: the 8 greedy tokens after the 1,100-token prompt equal llama.cpp's exactly.
- Runs are bit-identical (deterministic).

**Speed** (`bench --tg 128`, under `flock -x`, depth 0, CUDA graph, MAXN + jetson_clocks):
- 27.16 ms/token = **36.8 tok/s** (llama.cpp 22.9), 531 kernels/token (+48 prefetch nodes on a side branch).
- Load: 16.5 GB in ~7 s, arena 15.38 GiB.

**Matvec microbench** (`build/mvbench`, graph mode, back-to-back on distinct buffers):
Q8_0 7.5 MB 165–171 GB/s, 21 MB concat 172, head 490 MB 176, k/v 2.5 MB 150, 1.25 MB 97–128;
Q4_K 8 experts 161; Q5_0 8 experts 160; plain read same pattern 169–178.

## Next

1. Fold `k_glue_b` into `k_attn` (each split block recomputes its kv head's Q/R/K/V; split 0 writes cache + conv state).
2. Loop-controller path: parallelize the 3 controller norms in the `k_ctrl_gf` last block (1 bsum<3>).
3. Router weights into the glue-input prefetch; gate_up variants toward 170 GB/s.
4. Prefill (multi-token) path — not started.

## Notes / pitfalls found

- Q4_K 6-bit scale extraction with a dynamic byte index forces the 16 B meta into local memory: 64 vs 161 GB/s.
- Weight prefetch into L2 during a glue kernel shortens the next matvec (cat 124→115 µs, o 45→36) but slows the
  latency-bound glue by the same amount: no net gain (kept behind `--prefetch`).
- Glue-input prefetch (conv state, norms, queries, rel table) during the expert stream + `L2::evict_first`
  on weight streams: glue_a 26→21 µs.
