# GigaChat4 decode module — status

Branch `g4-decode` (worktree `/data/orinfer-g4a`, off `main` 5c1d93d). Outputs: `/data/orinfer-g4a-out/`.
Design: `/data/orinfer-gdesign/DESIGN-gigachat4.md` (legs G1, G2, G3). Spec: `/data/orinfer-gref/docs/gigachat4-spec.md`.
Tags: **[M]** measured on this box, **[I]** inferred.

## Files

| File | What |
|---|---|
| `iface.h` | contract with the attention blocks (`gdn.cuh`, branch `g4-gdn`; `mla.cuh`, branch `g4-mla`) |
| `g4_model.{h,cu}` | loader: GGUF -> one arena; dequantization hash check |
| `g4_kernels.cuh` | embedding, GatedNorm finish kernels, concatenated projection, output projection + norm partials, router, experts, head, argmax |
| `stub_attn.cuh` | attention stand-ins: inject the reference's block output (`lin_gated` / `mla_gated`) by position |
| `g4.cu` | program `g4` (`run`, `bench`, `deqcheck`, `bytes`) |
| `g4test.cu` | per-sub-block unit tests against the FP64 reference unit dumps (one layer loaded) |
| `Makefile` | `make -f engine/gigachat4/Makefile [GDN=real] [MLA=real]` from the repo root -> `build/g4/` |
| `../../tools/g4/` | `deq_hash.py` (gguf-py side of the dequantization check), `cmp_dump.py` (dump comparison) |

## State

(being filled in)

## Shared-header pieces copied into this module

- `k_relayout` and `Loader` (staging reader) from `engine/model.cu` (anonymous namespace there), reduced to the
  identity row map and the formats Q4_K, Q5_0, Q6_K, BF16<-F32. Marked in `g4_model.cu`.
- Glue helpers in the style of `engine/kernels.cuh` (warp reductions, q8_1 store, router top-k, argmax), rewritten
  for E = 2560 (the originals are hard-wired to Inkling's 2304 / GT = 768).
- Reused unchanged by include: `engine/gguf.h`, `engine/mv.cuh`, `engine/model.h` (WQ, formats, plane_bytes, CK).
