# STATUS

Updated 2026-11-25, end of leg 1.

## Done

- [x] **Weights decision.** v1 converts from the local GGUF `/data/models/Inkling-2-Mini-AD-Q4_K.gguf`,
  keeping every block bit-exact and re-tiled, with no re-quantization (DESIGN §1).
  - The original `thinkingmachines/Inkling-2-Mini` is NVFP4/MXFP8 experts + BF16 (19.5 GB). It is
    **region-blocked (HTTP 403)** from this box. Not downloaded: it awaits the user's decision.
  - The GGUF repo (AtomicChat) publishes no imatrix.
- [x] **llama.cpp profiled** (PROFILE.md). Harness at `tools/llref/`. Raw reports in `/data/prof/`.
- [x] **DESIGN.md written.**
- [x] **Reference repos cloned**, read-only, at `/data/ref/`: `ninfer` (40dec5ff), `ninfer-3090`
  (115dee6b), and `ninfer-all` (5fe3107). ninfer-all **implements Inkling-2** for desktop GPUs,
  but has no sm_87 build target.

## Verified (measured)

| Measurement | Result |
|---|---|
| Decode T=1 | 44.0 ms/token, 3.83 GB/token, 6,264 kernels, GPU 98.7% busy, host not limiting |
| Experts | stream at 130 GB/s, the same as the dense Q8_0 matvecs |
| Glue | 14.9 ms/token of non-matmul kernels |
| Prefill | dominated by the relative-bias materialization (62% at pp2048) |
| Decode T = 1/2/4/8 | 44.0 / 64.3 / 87.5 / 133.9 ms per call |

## Nothing implemented yet

No engine code exists yet. `tools/llref/` holds analysis tools only:

| File | What it is |
|---|---|
| `llbench.cpp` | libllama timing harness; build line in its header comment and in the leg-1 report |
| `nsys_budget.py` | per-call kernel budget from an nsys sqlite export |
| `profile_all.sh` | reruns all leg-1 profiles |

## Next (leg 2)

1. `tools/llref/lldump`: dump per-visit reference tensors (DESIGN §8.1) to `/data/orinfer-ref/`.
2. Converter (`tools/convert.py`, gguf-py + numpy) → `inkling2-mini.orin`, plus a C++ loader.
3. FP64/FP32 numpy reference forward (`tools/ref/inkling2_ref.py`).
4. Matvec microbench: row-split Q8_0 / Q4_K / Q5_0 kernels must reach ≥ 160 GB/s on 7–24 MB
   matrices, otherwise the decode budget in DESIGN §3.3 must be revised.
5. Optional, a cheap baseline: try building ninfer-all for `sm_87` on aarch64. Its CMake refuses
   unknown archs, but it supports sm_86. That would give a working Inkling engine to compare
   against and borrow from.

## Build notes

- nvcc: `/usr/local/cuda/bin/nvcc`, `-arch=sm_87`.
- Linking libllama: `-I/data/llama.cpp/include -I/data/llama.cpp/ggml/include -L/data/llama.cpp/build/bin -lllama -lggml -lggml-base -Wl,-rpath,/data/llama.cpp/build/bin`.
- Any libllama harness must set `swa_full=false`; the library default is `true` and is 2.3× slower at 8k depth.
