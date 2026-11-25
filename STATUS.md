# STATUS — orinfer-scratch (from-scratch track)

Updated 2026-11-25, end of leg 3. Branch `scratch`, local commits only. DESIGN.md §3.5 records where the
measurements changed the design.

## What exists

| Path | What |
|---|---|
| `engine/mv.cuh` | decode matvec core for Q8_0 / Q4_K / Q5_0 "plane" layouts, q8_1 activations, dp4a, load/dot split, L2 evict-first streams |
| `engine/gguf.h`, `engine/model.{h,cu}` | GGUF v3 reader; loader into one `cudaMalloc` arena (O_DIRECT reads, GPU re-layout, no re-quantization, staging freed) |
| `engine/kernels.cuh` | all decode kernels (glue A/C, fused attention, router + top-k, experts, controllers, head, argmax, prefetch) |
| `engine/orinfer.cu` | engine (visit plan, CUDA-graph capture, side-branch prefetch) + CLI `run` / `bench` |
| `bench/mvbench.cu` | microbenchmark of the engine's own matvec kernels (CPU-checked) |
| `tools/check.sh` | correctness regression: S1 forced per visit + logits, S2 free-running logits, S3 greedy |
| `tools/cmp_s2.py`, `tools/prof_budget.py` | free-running logits check; per-token kernel budget from an nsys sqlite |
| `profile/scratch/` | `tg128_v4.budget.txt` (nsys budget), `mvbench.txt` (under `flock -x`) |

Build: `flock -s /data/locks/gpu.lock make -j6` → `build/orinfer`, `build/mvbench`.
- Run: `build/orinfer <gguf> run --tokens f.i32 [--n N] [--gen G] [--logits out.f32] [--dump dir] [--force lldumpdir] [--eager]`.
- Bench: `build/orinfer <gguf> bench --tg 128 [--depth D] [--reps R] [--lock /data/locks/gpu.lock]`.
  With `--lock`, the run holds the lock shared while loading and filling the context, and exclusive only
  while timing.
- Debug: `-DGLUE_PROF` build + `gprof` mode times the phases inside `k_glue_a`.

## Verified (measured on this box, final build = HEAD of leg 3)

**Correctness** (tolerances from DESIGN §8.3):
- **S1** (13 tokens, one per call, routing forced from the llama.cpp dump):
  - per-visit `l_out` max rel. RMS 2.03e-2 vs llama.cpp (limit 2.5e-2);
  - 1.28e-2 vs the FP64 arbiter, where llama.cpp itself is at 2.16e-2;
  - logits KLD 3.7e-4, top-1 13/13.
- **S2** free-running (1,100 tokens through the decode path, crosses the 1,024 SWA window), within tolerance:
  - KLD mean 1.73e-3 (≤ 3e-3);
  - top-1 99.09 % (≥ 98.5 %);
  - NLL +0.24 % vs llama.cpp's 1.248225 (±0.5 %).
- **S3**: the 8 greedy tokens after the 1,100-token prompt equal llama.cpp's exactly.
- **S5** free-running (3,000 tokens):
  - KLD 1.83e-3 and NLL +0.21 % (vs 1.112237): pass.
  - **Top-1 98.30 %: just below the 98.5 % target.** All 51 mismatches are low-margin: llama.cpp's
    log-prob gap to the engine's choice is median 0.058, max 0.33 (22 are below 0.05).
  - By row range: 98.73 % on rows < 1100, 98.05 % on rows ≥ 1100.
  - For scale: llama.cpp against itself under a different batch shape gets 99.27 %.
- **Determinism**: two runs are bit-identical.

**Speed** (`flock -x`, MAXN + jetson_clocks, CUDA graph, greedy loop entirely on the device):

| Test | orinfer-scratch | llama.cpp | ninfer-all port (other track) |
|---|---|---|---|
| tg128 @ depth 0 | **27.04 ms = 36.98 tok/s** (best build 26.95 ms = 37.1) | 22.9 | 29.87 |
| tg128 @ depth 8192 | **29.66 ms = 33.7 tok/s** | 20.2 | 27.16 |

- Kernels per token: 482 on the critical path, plus 48 prefetch kernels on a side branch (530 graph nodes).
- Load: 16.5 GB in ~7 s.

Per-token budget (nsys, `profile/scratch/tg128_v4.budget.txt`):
- weight streams 22.8 ms: gate_up 7.45, concat 5.97, down 4.35, head 2.81, o-proj 2.17;
- glue_a 0.90, attention 0.87, controller gain/forget 1.00, router 0.65, glue_c 0.44, ctrl_down 0.37;
- sum ≈ 27.0 ms.
- Floor with these bytes at 176 GB/s: ≈ 21.8 ms.

**Matvec microbench** (`profile/scratch/mvbench.txt`, graph mode, distinct buffers):
- Q8_0: 7.5 MB 165–171 GB/s; 21 MB concat 172; 490 MB head 176; 2.5 MB 150.
- Experts: Q4_K 8× gate_up 158–166; Q5_0 8× down 155–160.
- Plain read of the same bytes: 169–178.

## Not done / naive

- **Prefill does not exist.** Prompts go through the single-token path at ~28 ms/token (≈ 35 tok/s, vs
  llama.cpp's 300). Next leg's main item (DESIGN §4).
- Batched decode (T > 1) does not exist.
- Glue is still ≈ 4.2 ms/token on the critical path: single-block kernels, latency/issue-bound on one SM.
- The attention is split-K over 16 fixed splits with a scalar inner loop. It is fine at depth ≤ 8k
  (+2.6 ms at 8192), but not tuned.
- Sampling: greedy only. No tokenizer (token ids in, logits out).

## Next

1. **Prefill** (DESIGN §4): T-token glue (one block per token), int8 `mma.m16n8k32` GEMMs for the dense
   projections, a device-side grouping of tokens per expert plus grouped GEMMs, flash attention with
   in-kernel bias, and short convs over the chunk with the ring history. Validate against single-token
   results on S2 (`run` already produces them).
2. **Glue latency.** Merge glue_c into the router blocks (each block recomputes the mix; block 0 writes
   state). Shorten glue_a's dependent phases. Merge ctrl_down into glue (1.25 MB in 15 blocks).
3. **gate_up** at 155 µs in the engine vs 144 µs in isolation: the side-branch prefetch shares bandwidth
   with it. Try issuing the prefetch during `down` instead.

## Pitfalls found

- Extracting the Q4_K 6-bit scales with a dynamic byte index forces the 16 B meta into local memory:
  64 GB/s instead of 161.
- Weight prefetch into L2 during a glue kernel speeds up the next matvec, but slows the latency-bound glue
  by the same amount: net zero. The router-weight prefetch is net zero too. Both are behind flags
  (`--prefetch`, `--pf-router`).
- Quantizing the down-input inside the down kernel's prologue costs 15 µs per launch (107 vs 91 µs). The
  gate_up kernel emits q8_1 instead.
- The PTX `ld...L2::evict_first.v4.s32` form is rejected by ptxas. Use `createpolicy` + `L2::cache_hint`.
- Do not leave a loaded model waiting on `flock -x`. Probe with `flock -x -n` first, or use `--lock`.
