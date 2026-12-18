# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) — engine design note

## 0. Target weights (official release only)

Source: `/home/ampliq/d/models/NemoChonk-Nano-95B-A7B-Preview` — the official Hugging Face
checkpoint: `params.json`, `tekken.json`, `consolidated.safetensors.index.json`,
`consolidated-0000{1..4}-of-00004.safetensors` (60,861 tensors, 63.28 GB total = text 54.14 GiB +
MTP 1.75 GiB + vision 3.05 GiB). No other checkpoint, converter or binary is used as an input.

Facts verified in `params.json` and the safetensors headers:

| item | official storage |
|---|---|
| text weights (excl. MTP) | 54.14 GiB (BF16 dense 9.37 GiB + F32 router biases + U8 MXFP4 routed experts 44.6 GiB) |
| MTP weights | 1.75 GiB (`mtp_layers.0.*`, `mtp_linear`, `mtp_norm*`, `mtp_norm_e/h`) |
| vision | 3.05 GiB (`vision_encoder.*`, `patch_merger.*`, `vision_language_adapter.*`, `pre_mm_projector_norm.*`) — out of scope, never loaded |
| dense matrices (attention/GDN/FFN/MoE projections, embeddings, output head, norms, convs, HC logits) | **BF16** |
| router biases, `qscale_weight` | F32 |
| routed experts (`layers.N.experts.<e>.w{1,2}.weight`) | **U8 MXFP4 payload** `[out, in/2]`, OCP packed: byte j = value 2j (low nibble) | value 2j+1 (high nibble), E2M1 LUT `{0,±0.5,±1,±1.5,±2,±3,±4,±6}` |
| routed expert scales (`*.weight_scale`) | U8 `[out, in/32]`, UE8M0: value = E2M1 * 2^(e-127) |
| `*.qscale_weight` (112 tensors, 0.15 GiB) | F32 `[out, in/32]` = `2^ceil(log2(block_max_abs / 448))` for optional FP8 E4M3 fake-quant of the BF16 weight; **metadata only** — original-precision execution uses the BF16 weights, so the loader ignores it |

The model card lists precision MXFP4 (the routed experts). Dense tensors are published as BF16;
using them without the optional FP8 fake-quant is the original high-precision path and is what this
engine implements first. `qscale_weight` can be used later to build an FP8 variant for Orin memory.

Tensor layout matches "rows = output dim, K = input dim" row-major, i.e. our `WQ` planes directly:
HF `weight [out, in]` (BF16) == our `F_BF16 [rows=out][K=in]`; HF expert `weight [out, in/2]`
concatenated over e=0..511 == our `F_MXFP4 [rows=512*out][K/2]` codes, and the same for
`weight_scale [out, in/32]` -> scales `[rows=512*out][K/32]`. GDN `*_conv1d.weight [channels, 4]`
is already `[channel][tap]` with tap 3 = current token (causal conv, oldest tap first), and our GDN
conv kernel reads it as-is. Other tensors are copied/widened without permutation.

## 1. Architecture

Global: E = 3072, vocab = 262144, head dim 256, 16 q heads, 1 kv head, RMS eps 1e-5 (1e-6 for the
indexer LayerNorms), no RoPE, context 1M, squared-ReLU tanh clamp 16.0, wide residual 3 streams with
max_forget 0.1, routed expert scale 3.16, 512 experts, top-10 routed + 1 shared, latent dim 768,
expert FFN 4096, dense FFN 12288, router bias space `score`, normalized sigmoid gating, router bias
`ffn_exp_probs_b`, MTP 1 layer (depth 3 in params; one published MTP block).

Megatron layer layout from `params.json` (`n_layers = 72`, `hybrid_layer_pattern`):

```
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
M = Gated DeltaProduct (GDN), * = NoPE MQA attention, E = latent MoE FFN, - = dense FFN
```

Adjacent mixer+E are fused in one checkpoint layer; standalone mixers and standalone `-` FFN layers
are separate checkpoint layers (layer ids 0..71). The engine keeps 40 logical layers (the 40 mixer
blocks), attaching a dense FFN to the preceding mixer:

| layers | mixer | FFN |
|---|---|---|
| 0, 1, 38, 39 | GDN | dense 12288 |
| 3, 7, 12, 17, 22, 27, 32, 36 | attention | MoE |
| 2, 6, 11, 16, 21, 26, 31, 35 | GDN | none |
| remaining 20 | GDN | MoE |

Checkpoint layer ids (`params.json` pattern parse): logical l0 = layers 0 (GDN) + 1 (dense),
l1 = 2 + 3, l2 = 4, l3 = 5 (attn+MoE), l4 = 7 (GDN+MoE), l5 = 9, ..., l38 = 68 + 69,
l39 = 70 + 71. MTP is stored separately under `mtp_layers.0.*` (+ `mtp_linear`, `mtp_norm_e/h`,
`mtp_norm`).

MTP block: one attention+MoE layer (same shapes: NoPE MQA + top-2048 indexer + 512-expert latent
MoE), input `eh_proj @ [RMSNorm(emb(tok), mtp_norm_e), RMSNorm(h, mtp_norm_h)]` (2E -> E),
routing/latent-down from `shortcut_moe_pre_norm(x)` computed before attention, shared expert from
`ffn_norm(post-attention x)`, final `shared_head_norm` (mtp_norm) and the shared BF16 output head.

## 2. Internal tensor names and forward math

The engine's internal tensor names are `blk.<logical>.<field>` mapping to the checkpoint tensors:

| internal | checkpoint source (mixer layer `m`, FFN layer `f`) |
|---|---|
| `blk.<l>.attn_{read,write,retain}.weight` | `layers.<m>.attention_connection.reader.read_logit`, `...writer.write_logit`, `...writer.discount.retention_logit` (BF16 vec3) |
| `blk.<l>.attn_norm.weight` | `layers.<m>.attention_norm.weight` |
| GDN `gdp_{q,k,v,decay,beta,gate,out}.weight` | `layers.<m>.attention.{wq,wk,wv,w_decay,w_beta,wo_gate,wo}.weight` |
| GDN `gdp_{q,k,v}_conv.weight` | `layers.<m>.attention.{q,k,v}_conv1d.weight` |
| GDN `gdp_a_log`, `gdp_dt_bias`, `gdp_o_norm` | `layers.<m>.attention.decay.{A_log,dt_bias}`, `...o_norm.weight` |
| attention `attn_{q,k,v,out}.weight` | `layers.<m>.attention.{wq,wk,wv,wo}.weight` |
| indexer `idx_q_norm.weight/bias`, `idx_wq_b.weight`, `idx_wk.weight`, `idx_k_norm.weight/bias`, `idx_weights.weight` | `layers.<m>.attention.indexer.{q_input_norm.weight/bias, wq_b.weight, wk.weight, k_norm.weight/bias, weights_proj.weight}` |
| `blk.<l>.ffn_{read,write,retain}.weight`, `ffn_norm.weight` | `layers.<f>.ffn_connection.*`, `...ffn_norm.weight` |
| dense `ffn_up/ffn_down` | `layers.<f>.ffn.ffn.w1/w2.weight` |
| MoE `moe_sc_read`, `moe_sc_norm`, `ffn_gate_inp`, `ffn_exp_probs_b`, `moe_down_proj`, `moe_up_norm`, `moe_up_proj`, `ffn_up_shexp`, `ffn_down_shexp` | `layers.<f>.{shortcut_moe_reader.read_logit, shortcut_moe_pre_norm.weight, gate.weight, router_biases, routed_expert_down_proj.weight, routed_expert_norm.weight, routed_expert_up_proj.weight, shared_experts.w1.weight, shared_experts.w2.weight}` |
| MoE `ffn_up_exps` / `ffn_down_exps` (+ `.scales`) | `layers.<f>.experts.<e>.w1.weight` / `.weight_scale`, `w2.weight` / `.weight_scale` stacked e=0..511 |
| globals `token_embd.weight`, `output.weight`, `output_norm.weight`, `output_wide_read.weight` | `tok_embeddings.weight`, `output.weight`, `norm.weight`, `wide_residual_readout.read_logit` |
| MTP `mtp.eh_proj`, `enorm`, `hnorm`, `shared_head_norm`, `attn_norm`, `ffn_norm`, `moe_sc_norm`, `attn_*`, `idx_*`, `ffn_gate_inp`, `ffn_exp_probs_b`, `moe_down_proj`, `moe_up_norm`, `moe_up_proj`, `ffn_up_shexp`, `ffn_down_shexp`, `ffn_up_exps`, `ffn_down_exps` | `mtp_linear.weight`, `mtp_norm_e.weight`, `mtp_norm_h.weight`, `mtp_norm.weight`, `mtp_layers.0.attention_norm.weight`, `mtp_layers.0.ffn_norm.weight`, `mtp_layers.0.shortcut_moe_pre_norm.weight`, `mtp_layers.0.attention.{wq,wk,wv,wo}.weight`, `mtp_layers.0.attention.indexer.*`, `mtp_layers.0.gate.weight`, `mtp_layers.0.router_biases`, `mtp_layers.0.routed_expert_{down_proj,up_proj,norm}.weight`, `mtp_layers.0.shared_experts.w{1,2}.weight`, `mtp_layers.0.experts.<e>.w{1,2}.weight+weight_scale` |

Forward (per token; sigmoid/silu as usual):
- Wide residual: 3 streams `R[3][E]` initialised to the embedding replicated 3x.
  `wr_read(R, logits, norm)`: `w_k = sigmoid(logit_k)`; `tmp = sum_k w_k R[k]`; `RMSNorm(tmp, norm, 1e-5)`.
  `wr_write(R, u, wlog, tlog)`: `gamma_k = 1 - 0.1*sigmoid(-tlog_k)`; `w_k = 2*sigmoid(wlog_k)`;
  `R[k] = gamma_k R[k] + w_k u`.
- Per layer (save `R_in = R` before the mixer):
  1. `x = read(hc_attn, attn_norm)`; `u = mixer(x)`; `write(hc_attn, u)`.
  2. Dense FFN (if dense): `x = read(hc_ffn, ffn_norm)`; `u = ffn_down(sqrelu(ffn_up x))`; write.
  3. MoE: `rx = read(hc_moe, pre_exp_norm)` from **R_in**; `x = read(hc_ffn, ffn_norm)` from the
     post-mixer R; `u = moe(rx, x)`; write.
- Output: `h = RMSNorm(wr_read(R, output_wide_read), output_norm, 1e-5)`; `logits = output.weight @ h`.
  `h` is the hidden state fed to MTP.

GDN mixer (24 v-heads, 24 qk-heads, group_rep=1, 3 householder steps, conv kernel 4):
- projections K=E: q [24*128=3072], k [3*24*128=9216], v [3*24*64=4608], decay [24], beta [72],
  gate [1536]; output [1536 -> 3072].
- conv1d over 16896 channels: `y[c] = silu(sum_{t=0..2} w[c,t]*hist[t][c] + w[c,3]*x[c])` with
  `hist[0]` = 3 steps back, `hist[2]` = 1 step back (shift per token).
- q,k L2-normalised per 128-dim head with eps 1e-6 (`q * 1/sqrt(sum+1e-6)`), q scaled by 1/sqrt(128).
- per v-head h: `ld = -exp(A_log[h]) * softplus(decay_raw[h] + dt_bias[h])`, `S *= exp(ld)`;
  for u=0..2: `beta_u = sigmoid(beta_raw[h*3+u])`, `v_pred = S^T k_u`,
  `S += k_u * beta_u*(v_u - v_pred)^T`; `o[h] = S^T q[h]`.
- `o *= silu(gate_raw)`; grouped RMSNorm per head: 24 groups of 64 (`o_norm` [1536], eps 1e-5);
  `out = gdp_out @ o`. State S fp32 `[24][128][64]` = 768 KiB/layer.
- The channel order inside k/v/beta is head-major `[h][u][d]` (validated against black-box reference
  logits; the alternative `[u][h][d]` order is a single permutation switch in the loader if needed).

Attention (NoPE MQA):
- `q = wq x` (4096), `k = wk x` (256), `v = wv x` (256), scale 1/16.
- Indexer: `qin = LayerNorm(x, q_input_norm.w+b, 1e-6)`; `qi = wq_b qin` (4x128);
  `ki = LayerNorm(wk x, k_norm.w+b, 1e-6)` cached per position; `wi = weights_proj x / sqrt(512)`.
  Score(j) = `sum_h wi_h * max(dot(qi_h, ki_j), 0)`. If visible length > 2048 select top-2048 by
  score (ties: lower index), else all visible.
- softmax attention over selected KV rows; `o = wo @ concat_h o_h`.

MoE: `logits = gate_inp @ rx` (512); `sc_e = sigmoid(logit_e) + bias_e`; top-10 by sc (ties lower e);
weights `w_k = 3.16 * softmax_k(log_sigmoid(logit[top_k])) = 3.16*sigmoid(logit_k)/sum`;
`latent = down_proj @ rx` (768); per expert `h = sqrelu(up_exps[e] @ latent, 16)`,
`acc += w_k * (down_exps[e] @ h)`; `routed = up_proj @ RMSNorm(acc, routed_norm, eps)`;
shared `sh = down_shexp @ sqrelu(up_shexp @ x, 16)`; `u = routed + sh`.
`sqrelu(v,16) = (v = 16*tanh(v/16)) > 0 ? v^2 : 0`.

MTP: given trunk `h` at pos-1 and token tok at pos:
`x = eh_proj @ [RMSNorm(emb(tok),enorm), RMSNorm(h,hnorm)]`; `rx = RMSNorm(x, moe_sc_norm)`;
`xn = RMSNorm(x, attn_norm)`; run MTP attention (own KV/indexer cache) -> `x += attn_out`;
`xn2 = RMSNorm(x, ffn_norm)`; `moe(rx, xn2)` -> `x += moe_out`; `out = RMSNorm(x, shared_head_norm)`;
`logits = output.weight @ out`.

## 3. Memory / KV / active bytes

- Packed engine model: 55.681 GiB with MTP (trunk-only 53.940 GiB), text weights excl. MTP
  54.14 GiB, MTP 1.75 GiB, vision 3.05 GiB excluded. Original BF16 full+MTP fits the 61.4 GiB
  Orin at ctx 8192 with Qwen4 stopped (device free 3.535 GiB after load, VmHWM 58.7 GB, load
  19.5 s). Own **Q8_0 dense companion** (`F_Q8_0`: int8 codes + F16 scale per 32 values, 443
  tensors = 5.022 GiB patch, routed experts stay MXFP4) reduces the packed plan to **51.250 GiB**
  (device free 5.647 GiB, VmHWM 54.1 GB, load 34.9 s); it is the Orin speed path and passes the
  added mean-KLD <= 0.01 gate (CPU-ref weight-only 0.00132; GPU decode path 0.0044 on the 10-token
  doc, 0.0084 last row on prompt-2). Optional FP8 companion (51.250 GiB, KLD 0.0059) remains for
  sm_89+ / comparison; F16 dense has the same 2 B/weight size as BF16 and no byte saving.
- GDN state 32 layers ~31 MB; attention KV (8 layers + MTP) + indexer keys are fp32 tensors; at
  ctx 8192 measured state 524.3 MB KV + 31.7 MB GDN.
- Active bytes/token measured from the packed model: BF16 original **9.47 GB** (8.82 GiB): head
  1.61, GDN dense 3.95, attention 0.52, dense FFN 0.60, MoE dense 1.82, routed experts 0.97 GB;
  byte floor at 177 GB/s = 53.5 ms -> 18.7 tok/s BF16 ceiling. Q8_0 dense reduces dense bytes to
  ~4.52 GB, plus MXFP4 experts 0.94 GB = **5.46 GB/token**, floor 30.8 ms -> **32.5 tok/s Q8
  ceiling**; measured steady decode at depth 1027 is 39.6 ms (25.25 tok/s).
- Prefill path: 1024-token chunks, dense BF16 WMMA fast kernel (BM128 x BN128 x BK64, cp.async
  double buffer, 20.4 TFLOP/s microbench), grouped MXFP4 expert GEMM BM128 x BN32 with BF16
  tensor cores and in-shared dequant, register-state GDN delta kernel; Q8 companion uses
  int8*F16 dequant-to-BF16 dense GEMM and DP4A decode GEMV. Measured Orin prefill: BF16 532 tok/s
  (p1k) / 513 tok/s (p8k); Q8 538 tok/s (p1k) / 490 tok/s (p8k).
- Draft screen: 4-bit E2M1/F16 side table (480 MiB) for the BF16 head, exact rescore; Q8 head uses
  the full Q8 head (screen skipped). Decode host Sampler + exact rejection sampling for T>0.

## 4. Engine plan and gates

- Module `engine/mistral5/`, binary `build/nc/nc`. Loader reads the original safetensors directory
  directly (host/GPU) and our own packed engine format (`M5PK`, plane layout, 4096-aligned) produced
  by `m5_convert` from the official checkpoint; the packed file is what is copied to Orin.
- Hand kernels (fp32 activations, exact BF16/MXFP4 weights; no activation quantisation initially):
  GEMV batch R=1..4, GDN conv/delta-product, indexer+sparse attention, MoE router/top10/experts,
  hyper-connections, MTP draft block; whole-token CUDA graphs.
- Correctness gates: own CPU float reference + black-box llama-nemochonk runs on the same weights
  (greedy tokens identical; report max|dlogit|); spec greedy == plain greedy (verified 32/32 at
  depths 1-3 and adaptive); Q8 final path added mean KLD 0.0044 (10-token doc) / 0.0084 (prompt-2
  last row) <= 0.01; T>0 uses exact rejection sampling and passes an MC `--smpcheck` (TV 0.033 at
  100k trials/4096 candidates, max|dP| 0.0011); adaptive gate uses measured costs + EMA acceptance.
- MTP: draft/verify with GDN state snapshot, exact greedy acceptance; then head screen/rank,
  adaptive stop/confidence, n-gram/suffix, cache-only catch-up.
- Open: tokenizer (tekken pre-tokenizer; `--tokens` i32 for early tests), vision (out of scope),
  quant support for later (FP8 dense via qscale, community quants), long-context sparse-indexer
  validation.


## Round 2 addendum

- **Q6_0 dense companion**: own 6-bit packed format (8 groups of 4 signed 6-bit values in 24 B
  per 32-value block + F16 scale) for 442 dense tensors (head included; embedding kept Q8_0),
  routed experts still exact MXFP4. 50.256 GiB arena, 4.40 GB/token active bytes (Q6 dense
  3.46 GB + MXFP4 0.94 GB), byte floor 24.9 ms at 177 GB/s -> 40.2 tok/s ceiling; measured
  33.1 ms (30.20 tok/s) at depth 1027. Decode: `k_gemv_q6_dp4a<R>` unpack to int8 registers +
  DP4A; prefill `k_gemm_q6_fast<64>` dequant-to-BF16. CPU ref and GPU agree on weight-only KLD
  (0.00472 / 0.00470 on the 10-token doc); prompt2 short-doc mean is 0.0201 (combined 12-row
  mean 0.00727 <= 0.01).
- **Decode**: MoE up 4 rows/warp (`k_moe_up4`, shared x LDS), router top-k 2 (256-thread load +
  warp0 select, shared arrays), up_shexp-before-routed quant-cache reuse, per-row 1024-thread
  hyper-connection read/write kernels for all R (bit-identical spec verify). R=1 and R>1 use the
  same GDN reg<4> kernel, RMSNorm/write kernels and router arithmetic so verify rows are
  bit-identical to plain rows (required for the greedy spec==plain gate after Q6 head).
- **MTP**: logsumexp from argmax partial maxima (`k_lse_part`/`k_lse_final`), draft confidence
  floor 0.65 greedy / 0.60 sampled in adaptive mode; prompt2 fixed d=1 pays (+3.2% vs plain);
  prompt10 low acceptance falls back to plain. Sampled `--smpcheck` TV 0.00510 (top-k 32).
- **Prefill round-2 attempts**: BF16 activation-conversion cache, job-major MoE block order,
  down job<2> B-streaming (-1.2 ms/layer), MoE down path; int8 TC dense (slower due per-32
  scaling epilogue), BM256, job-block up, MMA-column skip, GDN G16, attention NW32, down4 —
  measured and rejected. Prefill remains 528.5 tok/s (p1k) / 483.5 tok/s (p8k); MoE B duplication
  and dequant are the main remaining barriers to 700-800.


## Round 3 addendum

- **Prebuilt MTP/verify graphs**: `prepare_spec_runtime()` captures g_plain, g_verify2/3/4
  (snap_rows >= 3), g_mtp, g_mtp_append once after load; one-time cost calibration is done at
  load (plain 32.0, ver2 41.9, ver3 50.1, ver4 58.4, draft 4.6, append 0.18 ms). Generate
  reuses graphs; adaptive request overhead is negligible. Greedy acceptance uses a smoothed
  posterior (prior counts, hysteresis 0.85, probe every 16th round), with the draft confidence
  floor (0.65/0.60) retained. T>0 adaptive selects exact plain sampling because sampled
  draft/verify host distribution work makes fixed sampled d1 slower than plain on measured
  prompts; fixed sampled spec/rejection remains available and smpcheck passes.
- **Sampler**: histogram-bin top-k selection on host (262k scan x2, 1024 bins, nth_element only
  on the threshold-bin superset) reduces real-logit dist from ~5-7 ms to 1.44 ms; plain/auto T=1
  tokens and timing identical.
- **KLD/speed trade-off**: Q6 dense + Q8 head/embedding gives CPU doc10 0.00365 and doc2 0.0201
  (>0.01) — does not fix the short doc; Q8 dense gives doc2 0.0068 (passes) at ~25-26 tok/s;
  Q6+Q6 head gives doc10 0.00470, doc2 0.0201, combined 12-row 0.00727, decode 30.2 tok/s.
  Chosen current path Q6h; owner decision requested for strict per-doc short-doc gate.
- **Prefill bottleneck quantified**: MoE dequant is only 1.8/3.5 ms/layer (no-dequant test caps
  p1k ~570 tok/s), B duplication is 3.4/5.5 ms/layer; shared-B/job-block/BM256 attempts were
  slower due to occupancy/serialization; accepted 528.9 tok/s p1k / 483.7 p8k.


## Round 4 addendum

- **Selective Q8 mixed companion**: per-tensor `F_Q6_0`/`F_Q8_0` patch support already existed in
  the loader (`m5_model.cu`), converter (`m5_convert --q6-patch --q6-head`) and CPU ref; `m5_ref`
  can overlay a second patch (`M5_PATCH2`) by group tags (`M5_UPGRADE`) for sensitivity sweeps.
  Chosen set upgrades 172 tensors (32 `*.gdp_out` + 140 MoE dense: gate/latent down/up/shared)
  to Q8_0; everything else remains Q6_0 except embedding Q8_0. Added active bytes 0.258 GB/token
  (246 MiB); final patch `/home/orin/m5_nano_q6sel.patch` with formats Q6_0 x270 / Q8_0 x173,
  arena 50.496 GiB, load 32.6 s. GPU KLD doc10 mean 0.003520, doc2 mean 0.008212 (below 0.01
  hard gate; CPU 0.006785; soft 0.008 target narrowly missed on GPU by 0.00021). Decode
  34.93 ms / 28.63 tok/s at depth 1027, 29.88 at depth2; prefill 528.4 / 485.8 tok/s.
- Sensitivity details (doc2 CPU mean drop): GDN 0.009115/0.493 GB, MoE 0.008525/0.220 GB,
  attention 0.002446/0.0535 GB, FFN 0.001931/0.0755 GB, head 0.000911/0.201 GB, idx/MTP 0;
  GDN-out alone 0.007630/0.0377 GB; GDN q/k/v/gate individually can worsen KLD (cancellation).
  GDN-out+MoE 0.006785 at 0.258 GB is the smallest group-level set reaching the soft target on
  CPU; adding Q8 head yields 0.005669 but costs another 0.201 GB and pushes decode <28 tok/s.


## Round 5 addendum

- Decode: streaming loads (`__ldcs`) + register-LUT shuffles for MXFP4 expert GEMVs:
  up 0.1356->0.1217 ms/layer (137 GB/s), down 0.1354->0.1039 ms/layer (161 GB/s; pure memory
  pattern 166-167). Fused `k_wr_fused_a/b` HC update+next read/RMSNorm (including next-layer
  pre-experts read), fused reduce+rmsnorm, router logsigmoid reuse. Steady depth 1027
  33.02 ms = 30.28 tok/s (was 34.93/28.63); active 4.658 GB -> 26.3 ms floor. Remaining:
  dense GEMV ~22.3 ms at 167/177 GB/s, MoE up MIO/LUT bound, host glue ~4.4 ms.
- Prefill: PF chunk 1024->2048 (buffers/scored/job grid), p1k 549.41 / p8k 531.35 tok/s
  (was 528.9/485.8). Full-B-in-shared up_job, down RGRP3, and adaptive-N MMA skip were tried
  and reverted (slower due occupancy/branching). Next design needs small-BM B-reuse streaming
  kernel + BF16 dequant vectorization for 650-750.
- Gates/KLD bit-identical to round 4 (doc10 0.003520, doc2 0.008212, TV 0.00596).
