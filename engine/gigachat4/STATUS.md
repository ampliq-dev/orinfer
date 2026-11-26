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

- G1 loader: done. Every GGUF tensor is placed (the full load fails on any unplaced tensor). Quantized blocks are moved
  into mv.cuh planes. F32 GatedNorm gates and the router are stored as BF16; all 629 F32 tensors except `ssm_a` are
  exactly bf16 [M]. Norm weights, conv taps, dt_bias, ssm_a and ssm_norm stay F32.
  Concatenated projections share one allocation per format run:
  - GDN: qkv | z | beta | alpha. That is 1 segment where qkv is Q4_K, 2 where it is Q6_K.
  - MLA: q_a | kv_a | gate | idx_k | idx_w (one segment), and q_b | idx_q_b (`qb_cat`).
- G2 pipeline outside attention: implemented. The unit tests below pass. The full-model runs are pending.
- Attention: GDN merged from `g4-gdn` (ba63b49) and built as `build/g4/g4_gdn`. MLA is stubbed until `g4-mla` lands.

### Unit tests (g4test, FP64 unit dumps `/data/orinfer-gref-out/unit/s1`, 24 tokens) [M]

Each stage is fed with the reference's own input. The numbers below are rel. RMS over the 24 tokens, for layers 0 (dense), 1, 3 (MLA) and 4.

| Stage | rel. RMS |
|---|---|
| embedding (Q4_K row) | 0 (bit-exact) |
| GatedNorm, pre (attn_norm, ffn_norm), post (+ residual) | 5e-8 – 1.8e-7 (f32) |
| concatenated projection (q8_1 activation) | 0.6e-3 – 4.7e-3 per piece |
| output projection ssm_out / attn_output | 6.0e-3 – 8.4e-3 |
| router logits / weights | 4.5e-8 / 9e-8; own top-8 = reference 24/24 on each tested layer |
| routed + shared experts (q8_1 activations twice) | 7.4e-3 – 9.0e-3 |
| dense FFN layer 0 (8192-wide q8_1 down input) | 1.29e-2 |
| output norm / head logits | 7.9e-8 / 1.2e-3; top-1 24/24; KLD 5.5e-5 |

### Whole stack with both attention blocks stubbed (FP64 block outputs injected), vs the FP64 reference [M]

`tools/g4/job_stub_s1.sh`, outputs in `/data/orinfer-g4a-out/runs/`. In this mode the remaining error comes only
from the pipeline outside attention.

| Set | Mode | worst per-layer rel. RMS (any boundary) | logits KLD (mean / max) | top-1 |
|---|---|---|---|---|
| S1 unit (24 tok) | routing forced | 1.95e-2 (ffn_norm, layer 1); l_out <= 1.61e-2 | 7.7e-4 / 1.2e-2 | 24/24 |
| S1 unit | free | l_out 4.4e-2 (layer 30) | 1.40e-3 / 1.1e-2 | 24/24 |
| FP64 s1 (140 tok) | routing forced | ffn_out 2.24e-2 (layer 16); l_out <= 1.72e-2 | 2.5e-4 / 4.6e-3 | 99.29 % |
| FP64 s1 (140 tok) | free | l_out 5.6e-2 (layer 30) | 1.56e-3 / 5.0e-2 | 96.43 % |

Router, free-running, against FP64:
- S1: top-8 sets equal 90.6 % overall, 92.5 % at layers 1–5; all 9 mismatches at layers 1–5 have the 8th/9th gap
  below 2e-3 (largest 1.96e-3).
- 140 tokens: 89.7 % overall, 92.1 % at layers 1–5; 44 of 55 mismatches at layers 1–5 have a gap below 2e-3, the
  largest is 7.5e-3. These are cascades through earlier flips, with the injected attention taken from the FP64
  trajectory.

Determinism: two graph runs gave bit-identical logits. Eager and graph runs gave bit-identical logits.

Bug found by the GatedNorm test: the BF16 relayout worked in 32-value groups per row, so the `gate_down` tensors
(K = 16) were left empty. Relayout and hash now run over the flat values.

## Notes for later legs

- Prefill (G4): the GDN author measured the T-row scan at 3.66 µs per row per layer. That is about 180 ms of GDN per
  2,048-token chunk; DESIGN §4.3 assumed about 15 ms. The author's estimate with the per-row inputs built in parallel
  first is 1.5–2 µs per row. Until then, prefill estimates in the design are optimistic by roughly 100–160 ms per
  2,048-token chunk.
- Verify (G5): `mla_enqueue_rows` takes R ≤ 8 rows laid out contiguously (proj [R][6400], out_q8 [R][4608], sel
  [R][2048]). `gdn_enqueue_spec` / `gdn_commit` use eager replay with a per-layer stash `GdnState::spec`
  (`gdn_spec_bytes(8)` = 660 KB). The pipeline's projection and scratch buffers must become [R][...] for verify.
- RoPE convention (from the reference author): the engine default follows the publisher (frequencies and angles in
  f32, cos/sin rounded to bf16, the reference's `--rope hf32`). `iface.h` carries FP64 frequencies and the MLA block
  derives its values from them. No RoPE runs in this module's kernels.

## Shared-header pieces copied into this module

- `k_relayout` and `Loader` (staging reader) from `engine/model.cu` (anonymous namespace there), reduced to the
  identity row map and the formats Q4_K, Q5_0, Q6_K, BF16<-F32. Marked in `g4_model.cu`.
- Glue helpers in the style of `engine/kernels.cuh` (warp reductions, q8_1 store, router top-k, argmax), rewritten
  for E = 2560 (the originals are hard-wired to Inkling's 2304 / GT = 768).
- Reused unchanged by include: `engine/gguf.h`, `engine/mv.cuh`, `engine/model.h` (WQ, formats, plane_bytes, CK).
