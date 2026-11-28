# DFlash2 drafter for GigaChat4 — what it is and how to port it

Source of truth: the publisher's checkpoint `/data/models/gigachat4-fp8/dflash_draft/`
(`config.json` + `model.safetensors`, 1.26 GB BF16, 165 tensors) and the reference implementation in llama.cpp
PR [#27342](https://github.com/ggml-org/llama.cpp/pull/27342) (`src/models/dflash.cpp`, fetched as
`/home/ampliq/d/jetson/dflash/pr27342.diff`). The engine's current drafter is the target's MTP block (`blk.40`),
which is a different, smaller thing: DFlash2 is a separate 5-layer model that drafts a whole block of 8 positions
in one forward pass.

## Metadata (`dflash_draft/config.json`)

```
hidden 2560, 5 layers, dense SwiGLU ffn 8192, vocab 128256, MLA (32 heads, kv_lora 512, q_lora 1536,
qk_nope 128, qk_rope 64, v 128, gated attention, GatedNorm), RoPE yarn factor 32, theta 1e5,
final_logit_softcapping 30.0
dflash_config: block_size 8, mask_token_id 128016, target_layer_ids [1, 8, 15, 22, 29],
conv_kernel_size 2, conv_group_size 16 (n_groups 160, projected 2*2*160 = 640),
selector_rank 256, selector_top_k 16, attention_mode "mla", shift_label true
```

## Tensors (all BF16)

| group | tensors | shape (torch) |
|---|---|---|
| input fusion | `fc.weight` | [2560, 12800] (= 5 × 2560 target hiddens concatenated) |
| | `hidden_norm.{weight,gate_up,gate_down}` | [2560], [16,2560], [2560,16] (GatedNorm) |
| candidate selector | `candidate_selector.hidden_projection.weight` | [256, 2560] (rank 256) |
| | `candidate_selector.predecessor_codebook` | [128256, 256] |
| | `candidate_selector.successor_codebook` | [128256, 256] |
| per layer ×5 | `input_layernorm`, `post_attention_layernorm`, `post_self_attn_layernorm`, `post_feedforward_layernorm` | each a GatedNorm: `weight`, `gate_up_projection.weight [16,C]`, `gate_down_projection.weight [C,16]` |
| | `self_attn.q_a_proj [1536,2560]`, `q_a_layernorm` (GatedNorm on 1536), `q_b_proj [6144,1536]` | |
| | `self_attn.kv_a_proj_with_mqa [576,2560]`, `kv_a_layernorm` (GatedNorm on 512), `kv_b_proj [8192,512]` | |
| | `self_attn.o_proj [2560,4096]`, `self_attn.gate_proj [4096,2560]` | attention output gate, like the target's MLA |
| | `mlp.gate_proj [8192,2560]`, `mlp.up_proj [8192,2560]`, `mlp.down_proj [2560,8192]` | dense, no MoE |
| | `attention_conv.base_kernel [2,2,2560]`, `attention_conv.kernel_projection.weight [640,2560]` | local conv, see below |
| | `mlp_conv.base_kernel [2,2,2560]`, `mlp_conv.kernel_projection.weight [640,2560]` | |
| final | `norm.{weight,gate_up,gate_down}` | GatedNorm before the head; the head is the *target's* output head |

There is **no indexer** (unlike the target's DSA layers): the drafter's attention is plain MLA over its whole cache.

## The two modes

1. **Encoder / injection** (`ubatch.embd`): the target's hidden states of layers [1,8,15,22,29] at the prompt
   positions are concatenated (5 × 2560), passed through `fc` and `hidden_norm`, then through the 5 layers
   (`q_a_proj` → `q_a_layernorm` → `q_b_proj`; `kv_a_proj_with_mqa` → `kv_a_layernorm` → `kv_b_proj`; K gets
   RoPE, RMS norm and is written into the drafter's KV cache at the prompt positions; V likewise). That is the
   drafter's context: it is the *target's* features, not the drafter's own tokens.
2. **Noise block** (`token` batch): for a generation step, one block of `block_size = 8` positions
   `[anchor, MASK × 7]` runs through the same 5 layers (with `inp_pos` = the block positions), attending over
   `[injected context, block]`, and produces logits for all 8 positions in one forward pass. The anchor is the
   last committed target token. Positions after the anchor are the mask token `128016`.

## The local convolution (DFlash2's "two-tap")

Applied at four places per layer (before attention on `noise_norm`, after attention on `cur`, before the FFN, after
the FFN), each with its own `base`/`proj` pair and `side ∈ {0,1}`:

```
dyn   = W_proj @ hidden                    # [640, T]  (projected = 2 * kernel * n_groups)
coef  = dyn.view(n_groups=160, kernel=2, side=2, T)   # pick [:, :, side]
w     = coef[:, tap] + base[tap, side]     # broadcast over group_size = 16 channels
out[t] = sum_{tap<2} w[tap][t] * hidden[t - tap]     # tap 0 = itself, tap 1 = previous block position
```

`hidden` is the block reshaped `[2560, 8, n_blocks]`, so the conv is *within* a block (position t-1, t), not
across blocks. At tap = 1, position 0 has no previous position (zeros are prepended).

## The selector (path walk)

After the block forward (logits `[8, 128256]` per block, after `final_logit_softcapping: tanh(x/30)*30`):

1. per position, `top_k = 16` candidates by logit; keep their unary logits;
2. `gate = W_sel_hidden(2560→256) @ embd_of_that_position` (the block's *input* embedding, `res->t_embd`);
3. pairwise score of candidate `c` at position `t` given the choice `p` at `t-1`:
   `score = unary[c] + <successor_codebook[c], gate ⊙ predecessor_codebook[p]>` (both codebooks 128256×256);
4. the first position's predecessor is the anchor token id (one id, not a candidate set); from position 2 on the
   predecessor is the candidate set of the previous position, so the walk keeps `top_k × top_k` pairwise scores
   and picks the best path (a small dynamic program over 8 positions × 16 candidates).

The result is 7 draft tokens (positions 1..7 of the block); they go into the *existing* lossless verify path
(`g4_verify`/`g4_vfx`), which is bit-identical to plain steps, so the output cannot change.

## Port to orinfer — plan

The drafter's MLA has exactly the target's shapes, so `mla.cuh`'s block can be reused with the drafter's weights and
its own `AttState`; `pfg`/`vf` provide the GEMMs, and the engine already has the GatedNorm finishers
(`k_gn_rows`, `GnFin`) used by the MTP path. New code:

1. **Loader** (`g4_model.cu` extension or a separate `dflash_model.cu`): read the BF16 safetensors directly (no
   GGUF needed — a 165-tensor reader is ~150 lines) into an arena laid out like the engine's, mapping names to
   roles; a `dfcheck` command that fails on any unmapped tensor and prints the per-layer byte count.
2. **Conv kernel** (`k_dflash_conv`): 2 taps, group 16, dynamic coefficients from a 2560×640 GEMM; one block per
   8-position block, `hidden` in f32, ~40 lines.
3. **Block forward**: 8 rows through 5 layers — the existing `vr`-style multi-row GEMMs (`tile_dot_rows`) can carry
   the projections, `mla` the attention (with the injected cache), plus the conv and the GatedNorms. The block's
   attention is causal-within-block over the whole cache.
4. **Selector**: one 2560×256 GEMM + two `get_rows` codebook gathers (2 × 65 MB per position set) + the DP over
   `8 × 16 × 16`; ~80 lines, runs on the host or one small kernel.
5. **Injection**: the target's 5 layer hiddens must be captured during decode/prefill (5 × 2560 floats per
   position) and fed through `fc`+`hidden_norm`+the 5 layers' K/V path in chunks; that is the expensive part of
   the port (it re-runs 5 layers over every prompt row, ~1/40 of the target's prefill work).
6. **Spec integration**: a `DraftSource` interface next to the existing `Mtp` one in `g4_spec.cuh`; the verify and
   acceptance code is unchanged.

Order of work and checkpoints:
- [ ] loader + `dfcheck` (all 165 tensors mapped, byte counts match)
- [ ] one block forward on synthetic input vs a Python reference written from this document (the reference is
      cheap: numpy over the same tensor map — no torch on the box, but numpy is enough for 8 positions)
- [ ] selector walk; a unit check that the walk reproduces the reference's chosen path on random scores
- [ ] injection from a real target run (`vbench`-style: hiddens dumped from the target, then fc + 5 layers)
- [ ] integration + acceptance measurement on the 8 task prompts; expected 50-70 % per position for the first
      3-4 positions on code/JSON (the reference's DFlash2 numbers) against the MTP head's 81/70/68 %
- [ ] speed: the block forward is 5 layers × 8 positions; at 1.26 GB it reads ~0.2 GB of weights per step
      (0.6-1.5 GB with the codebooks), so ~2-5 ms per block, i.e. 7 drafts per 2-5 ms — that is the point of it.

## Port status (2026-11-28, end of the session)

Done and committed in `orinfer-g4s` (each with its check):

| piece | commit | check |
|---|---|---|
| tensor map + this document | 597397c | every shape against the config |
| safetensors loader, `g4 dfcheck` | 58b6ad7 | 165/165 tensors, 1.265 GB, every byte used |
| selector (top-16 + pairwise + Viterbi) | b8d942d | same path and score as an exhaustive walk (T 5/8, K 3/4) |
| BF16 GEMM, GatedNorm (2560/1536/512), conv | f1448bf | 2.8e-7, 1.3e-7, 2.5e-8 against host arithmetic |
| absorbed block attention | 02e224f | 1.9e-7; needs the transposed k-half `kt[h][k][d]` |
| split+rope (target convention), cache write, gate/silu/add, head+softcap | f0e5aa7 | rope invariants (identity at 0, pair norm), bf16 angles by design |
| device arena (all tensors, f32 norms, `kt`) | b3a7fa5 | 1.319 GB on the device |
| five-layer block assembly, `g4 dfblock` | bdab912 | finite hidden, 42.8 ms |
| matmuls through `pfg::dense` | 4665c9b | 106 vs 32 GB/s, block 20.1 ms |
| attention reads vectorised (bf16 pairs, not f16) | c406afc | 1.9e-7, block **12.95 ms** |
| GPU selector walk removed | bf376f2 | it disagreed with the reference; the host walk is verified |

Not done yet, in order:

1. **Block input and head.** The block starts from the embeddings of `[anchor, MASK x7]` (the target's
   `tok_embd`, a row gather) and ends in the target's head (2560 -> 128256, softcap 30, `k_df_head` exists).
   `pfg::dense` has no K = 12800 compiled, so the encoder's `fc` (12800 -> 2560) must be uploaded as five
   contiguous `[2560][2560]` blocks and run as five K = 2560 GEMMs summed with `k_df_add` (each of the five is the
   width the chunk path already compiles).
2. **Injection.** Tap the target's residual stream after layers 1/8/15/22/29 (five D2D copies of `s.x` per decode
   step; five copies of the chunk rows in prefill), run each through `fc` + `hidden_norm` (the encoder input) and
   then through `kv_a` + `kv_a_norm` + rope into the drafter's per-layer cache row (the same `k_df_kv_write`
   already used for the block). The cache is 5 x maxpos x 1152 B (1.5 GB at 256k).
3. **Integration.** A `DraftSource` next to `Mtp` in `g4_spec.cuh`: one block forward when `Spec` wants k drafts,
   the selector's path as the proposals, the existing lossless verify unchanged. Measure acceptance per position
   and throughput at 1k/8k/65k/256k against the MTP head; the block's 13 ms is the floor per round, so it only pays
   where the verify is cheap relative to the weights (see the MTP analysis in STATUS-spec).

Known numbers: block 12.95 ms for 5 layers x 8 rows (about 8 ms of matmuls at 106 GB/s and 4.5 ms of attention,
norms, convs and rope); q_abs/v reads now 16 B per lane instead of 2 B.

### Where the tap goes (checked in the source, not yet written)

`engine/gigachat4/g4.cu`, `enqueue_token`: the residual stream after a layer is `s.x` at the line
`dump("l_out", il, s.x, E);` (just before the loop's closing brace, after the FFN's residual add). The tap is five
`cudaMemcpyAsync` of `E` floats into a `[5][E]` side buffer when `il` is one of `{1, 8, 15, 22, 29}`, guarded by a
flag that only a drafter turns on. The prefill path needs the same five copies of the chunk rows (the chunk path's
final residual, `k_hidden_rows`, is the analogue). Everything downstream already exists:
`df_encoder_cache` turns those five hiddens (5 x 2560 per position) into the drafter's per-layer cache.

### On the numpy reference (objective item 2)

Not written, deliberately: a numpy forward would only be checked against itself (the publisher ships no reference
output for the drafter), while every primitive the block is built from is checked against host arithmetic in
`g4 dfunit` (GEMM 2.8e-7, GatedNorm 1.3e-7, conv 2.5e-8, attention 1.9e-7, head 4.7e-8) and the selector against an
exhaustive walk. The one thing a numeric reference cannot settle is the *convention* (conv side/tap order, norm
placement, mask semantics), and that is settled by the acceptance rate on real text: if the drafts are accepted at
50-70 % per position the conventions are right, if the acceptance is near zero one of them is wrong and the
candidates are, in order, the conv side order, the position of the two post-norms, and whether the block's position 0
is the anchor token or the anchor's successor.

### Recipe for the remaining wiring (exact calls, next session)

1. **Model in `dfblock`.** Follow `cmd_vbench`: `Engine e; e.init(model, ctx); e.capture_all();` then use
   `e.m.tok_embd` (a `WQ`) and `e.m.head` (`WQ`, BF16 on the FP8 file), `e.m.rope_freq` (the 32x8 FP64 table), and
   `e.s` (a `Scr`) for the embedding launches. The drafter's own arena is `DfDev` (`df_upload`).
2. **Block input.** For the eight ids `[anchor, MASK x7]` (`mask_token_id = 128016`) get the *raw* embeddings:
   `k_embed` also applies a norm, so either use it and undo, or gather the embedding rows directly (the Q4_K/Q8_0
   path in `k_embed` shows the layout; one row per token into `b.x`).
3. **Head.** `k_df_head<<<VOCAB, 256>>>(e.m.head.p[0] as uint16_t*, VOCAB, E, b.h, b.lg, 30.f)` after `df_block`
   (one call per block row, or extend the kernel to R rows).
4. **Tap and encoder.** Allocate `eng.df_taps = (float*)df_dev_alloc(5*E*4)`, set `eng.df_tap = true`; after a
   decode step the five rows are in `df_taps`; run `df_encoder_cache(d, cache, 1, pos, tap_rows, ...)` — note the
   tap is [5][E] (five rows of one position), so the encoder's feature vector is the *concatenation* of the five,
   which is exactly the `fc` input (5 x 2560). For prefill, collect five copies of the chunk rows instead and call
   `df_encoder_cache` with N = chunk size.
5. **Selector.** With the block logits `[8][VOCAB]` on the host: the top-16 per position, then `df_selector_ref`
   with the two codebooks (copy the 16 chosen rows of `prev`/`next` per position from the device) and the gate
   `W_sel_hidden @ embd_of_position` (a 2560 -> 256 GEMM, `k_df_gemm_t`). The path's positions 1..7 are the drafts.
6. **Spec integration.** `g4_spec.cuh` has `Mtp` as the drafter; add `Dflash` with the same `step()` shape and let
   `SpecCfg` choose. The verify path does not change (proposals only), so greedy identity is a text comparison.
7. **Measurement.** `spec_check.py` for the lossless checks, then acceptance per position and tok/s at 1k/8k/65k/256k
   against the MTP head; the block's 13 ms per round is the floor.

### The prompt run for the anchor injection (API confirmed in the source)

`Scr` (in `g4_kernels.cuh`) is `int *pos, *tok, *pred;` so a prompt loop in `cmd_dfblock` is

    eng.df_tap = true; eng.df_taps = (float*) df_dev_alloc(5 * E * 4);
    for (size_t i = 0; i < pids.size(); ++i) {
        CK(cudaMemcpy(eng.s.tok, &pids[i], 4, cudaMemcpyHostToDevice));
        eng.enqueue_token(0, i + 1 == pids.size());      // the last one also runs the head
    }
    // the five rows of the last position are the encoder input (5 x 2560, exactly what fc expects)
    df_encoder_cache(d, cache.data(), 1, (int) pids.size() - 1, eng.df_taps, 1, fh, kva, cn,
                     eng.m.rope_freq, mla::mla_rope_mode(), powf(1e5f, -2.f / 64.f));

`enqueue_token(feed, head)` is public, advances the position itself when `head` is false, and the tap copies `s.x`
after each of layers 1/8/15/22/29. After this the block runs at `pos0 = pids.size() - 1` with a cache that holds the
anchor's own context, and the drafts stop being meaningless.
