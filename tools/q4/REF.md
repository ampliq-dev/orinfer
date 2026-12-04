# qwen4exp (Qwen4-35B-A3B) forward pass: reference spec

Implemented by `tools/q4/qwen4_ref.py` (float64 numpy on the dequantized GGUF weights). Source of truth:
llama.cpp commit beb9d49, `/data/llama.cpp`. File:line references below are into that tree:
`Q` = `src/models/qwen4exp.cpp`, `G` = `src/llama-graph.cpp`, `M` = `src/llama-memory-hybrid-idx.cpp`,
`KV` = `src/llama-kv-cache.cpp`, `O` = `ggml/src/ggml-cpu/ops.cpp`, `SP` = `common/speculative.cpp`.
(The newer clone at `/data/ref-qwen4-llama` has the same forward math in `qwen4exp.cpp`.)

Notation: ggml shapes are `[ne0, ne1, ...]`; numpy shapes are written `(rows, cols)` = reversed. A GGUF weight
`{in, out}` dequantizes to numpy `(out, in)` and is applied as `y = x @ W.T`. `rms(x) = x / sqrt(mean(x^2) + eps)`
over the last axis (O:4270). All norm gammas are used exactly as stored (the converter already folded `1 + w`; Q:366).
`sigmoid`, `silu(x) = x*sigmoid(x)`, `softplus(x) = log(1 + e^x)`.

## 1. Hyperparameters (GGUF metadata, Q:26-172)

| key | value | use |
|---|---|---|
| embedding_length `E` | 2048 | |
| block_count | 41 (40 trunk + 1 MTP, `nextn_predict_layers` 1) | `n_layer` = 40 |
| attention.head_count / head_count_kv / key_length | 16 / 2 / 256 | full-attention layers, GQA group 8 |
| attention.layer_norm_rms_epsilon `eps` | 1e-6 (f32 9.99999997e-7) | every RMSNorm, l2-norm, grouped norms |
| rope.dimension_count `n_rot` | 64 | IMROPE, both attention and indexer |
| rope.freq_base | 1e7 | |
| rope.dimension_sections | [11, 11, 10, 0] | text: all sections read the same position |
| attention.recurrent_layers | layer i recurrent iff (i+1) % 4 != 0, i < 40; layer 40 (MTP) not | Q:152-159 |
| ssm.conv_kernel / state_size / group_count / time_step_rank / inner_size | 4 / 128 / 16 / 32 / 4096 | GDN: 16 key heads, 32 value heads, dim 128 |
| hyper_connection.count `hc` / low_rank | 4 / 256 | |
| attention.indexer.head_count / key_length / top_k | 4 / 128 / 2048 | QSA |
| attention.compress_ratios | 4 on every attention layer (3, 7, ..., 39) and on 40 (MTP); 0 elsewhere | `kpool` = 4 (Q:62-83) |
| expert_count / expert_used_count / expert_ff / shared_ff | 256 / 8 / 512 / 512 | |
| expert_weights_scale, attention.scale, embedding_scale | absent -> 0 -> not applied | G:2522, Q:1064, G:2911 |
| ple.layers | [1] | PLE on layer 1 only (must be a GDN layer, Q:162-166) |
| ple.ngram_size / heads_per_ngram / conv_kernel | 3 / 8 / 4 | `ple_n_heads` = (3-1)*8 = 16 |
| embedding_length_per_layer_input | 128 | PLE head dim |
| ple.eos_token_id / image_token_id | 248044 / 248056 | |
| ple.layer_multipliers (u64) | [23703573157769, 20109073645365, 8052911324071] | |
| ple.head_offsets (u64) | [0, 10000019, 20000098, ..., 150002747] | 16 entries |
| ple.head_vocab_sizes (u64) | [10000019, 10000079, ..., 10000339] | 16 primes |
| tokenizer.ggml.add_bos_token | false | no BOS is prepended |
| vocab | 248320 | |

## 2. Top level (Q:452-580)

1. `x = token_embd[tok]` (T, E). No scale. Dump `embd`.
2. Wide residual: `R = repeat(x, hc)` -> (T, hc, E), stream s = copy s (Q:491-494).
3. For il = 0..39: (PLE if il == 1, §6) -> `cur, inj_a = hc_mix(R, hc_attn_*)` -> token mixer (GDN §4 or attention
   §5) -> `R = hc_combine(R, mixer_out, inj_a)` -> `cur, inj_f = hc_mix(R, hc_ffn_*)` -> MoE §7 ->
   `R = hc_combine(R, ffn_out, inj_f)` (Q:499-555). There is no other norm in the block.
4. `H = R.reshape(T, hc*E)` is `t_h_nextn`, the MTP input (Q:558).
5. Head mixer = output norm: `h = hc_mix(R, output_hc_norm, output_hc_down, output_hc_up)` (no inject),
   `logits = h @ output.T` (Q:569-579; `output.weight` if present, else tied `token_embd`). No soft-cap.

## 3. Hyper-connections

`hc_mix(R, norm, down, up, inject|down_inject)` (Q:352-420), per token:
- `xn[s] = rms(R[s]) * gamma[s]` where the stored gamma `{E*hc}` (flat 8192 in the file, loaded as `[E, hc]`) is
  numpy `(hc, E)`: stream s uses elements `s*E .. s*E+E-1` (Q:367, Q:257 `TENSOR_ALLOW_RESHAPE`).
- `flat = concat_s xn[s]` (hc*E = 8192, stream-major).
- `li = (W_down_inject @ flat) / hc` with `hc_*_down_inject.weight {8192, 260}`: rows 0..255 are `lo`, rows
  256..259 are `inject` (one per stream). Both scaled by 1/hc **before** the split (Q:373-381). (Separate
  `hc_*_down` / `hc_*_inject` tensors, if a file has them, are the same math, Q:382-417.)
- `gate = W_up @ silu(lo)` with `hc_*_up {256, 8192}` -> 8192 (Q:385-386).
- `mixed = mean_s (xn[s] * sigmoid(gate[s]))` -> (E) (Q:397-410; fused op O:11673-11732 is identical:
  `scale * sum_s x*sigmoid(g)`, scale 1/hc).
- Returns `mixed` (the mixer input) and `inject` (hc).

`hc_combine(R, y, inject)` (Q:422-450): `R[s] += 2*sigmoid(inject[s]) * y` for each stream s (identity comb; fused
O:11753-11826 with comb = NULL is identical).

Head mixer: same `hc_mix` with `output_hc_norm/down/up` (down `{8192, 256}`, no inject).

## 4. Gated DeltaNet layers (Q:1087-1217)

Input `x` (T, E) = hc_mix output.
- `qkvz = attn_qkv_gate @ x` (`{2048, 12288}`): first 8192 = qkv (q 16x128 | k 16x128 | v 32x128), last 4096 = z
  (32 value heads x 128) (Q:673-694).
- `ba = ssm_beta_alpha @ x` (`{2048, 64}`): rows 0..31 beta, 32..63 alpha (Q:1112-1120).
- `beta = sigmoid(beta)`, `g = softplus(alpha + ssm_dt.bias) * ssm_a` (ssm_a = -exp(A_log), stored) (Q:1131-1138).
- Causal depthwise conv over the 8192 qkv channels with `ssm_conv1d {4, 8192}` (numpy (8192, 4)):
  `c[t] = sum_{k=0..3} w[:, k] * qkv[t - 3 + k]` (zero history), then `silu` (Q:1152-1163, ggml_ssm_conv).
- q, k, v views of `c` (Q:1170-1186); `q = l2n(q)`, `k = l2n(k)` per head over 128 with
  `l2n(x) = x / sqrt(sum x^2 + eps)` (models.h:14-17: `rms_norm(x, eps/n)/sqrt(n)`).
- Value head h (0..31) reads key/query head `h % 16` (O:11354-11355; GGUF value-head order is "tiled").
- Recurrence per value head, state `S` (128 x 128, `S[i_k][j_v]`, zero init), per token (O:11416-11458):
  `S *= exp(g_t)`; `delta = (v_t - S^T k_t) * beta_t`; `S += k_t delta^T`; `o_t = (S^T q_t) / sqrt(128)`.
  (The 1/sqrt(d) scale is applied to the output inside the op, O:11348/11456.)
- `o = rms(o) * ssm_norm` per head (128), then `* sigmoid(z)` -- **sigmoid**, not SiLU as in Qwen3.5 (Q:706-716).
- `out = ssm_out @ o.reshape(4096)` (Q:1213).

## 5. Full-attention layers with QSA (Q:1010-1085, Q:813-1008)

Input `x` (T, E). Positions p = 0..T-1.

Attention proper (Q:1026-1084):
- `qg = attn_q @ x` -> 16 heads x 512, per head `[q (256) | gate (256)]` interleaved (Q:1029-1050).
- `q = rms(q) * attn_q_norm` (256), `k = rms(attn_k @ x per head) * attn_k_norm`, `v = attn_v @ x` (2 KV heads).
- RoPE (IMROPE, §8) on q and k at position p, n_rot 64 of 256 dims.
- softmax attention, scale 1/sqrt(256) (Q:1064), query head h uses KV head h // 8 (ggml mul_mat broadcast),
  over the cell set `A_t` selected by QSA (below) instead of the causal mask (Q:1066-1067, Q:994-999).
- `out = attn_output @ (attn * sigmoid(gate))` (Q:1075-1081).

QSA selection (Q:813-948, inputs M:750-1003), per attention layer:
- `k_raw = indexer.k_proj @ x` (128), cached raw: no norm, no rope (Q:829-835).
- Blocks: consecutive groups of `kpool` = 4 cells in sequence order, block j = positions 4j..4j+3; only complete
  blocks exist (M:447-451, "by_order" mode set in Q:81-83).
- Pooled key of block j: `kp_j = rope(rms(mean(k_raw[4j..4j+3])) * indexer.k_norm, pos = 4j)` -- mean first, then
  norm, then rotation at the block's **first** member position (Q:844-856; M:883-891 sets the M-RoPE position
  (p0, ext.y, ext.x, p0); for text ext.x = ext.y = p0, KV:1170-1176 + llama-batch.cpp:180-195).
- Query: `qi = rope(rms(indexer.q_proj @ x per head (4 x 128)) * indexer.q_norm, pos = p)` (Q:865-869).
- Score of block j for token t: `s[t,j] = sum_{h<4} max(qi[t,h] . kp_j, 0) / sqrt(128)` + mask, mask = 0 if
  block j is visible, else -inf (Q:871-875, O:12637-12717).
- Visible: `j < (t+1) // 4`, i.e. the block ends at or before t (M:937-955).
- Tail: the `n_tail = (t+1) % 4` cells t, t-1, ..., t-n_tail+1 (the incomplete block containing t), always kept
  (M:971-1002, Q:897-901).
- Picked blocks: top `n_top = min(n_pool_padded, top_k / kpool)` = min(n_pool_padded, 512) scores, where
  `n_pool_padded = max(64, roundup(n_pool + 1, 64)) > n_pool` (M:365-367, Q:796, Q:877-878). A picked block is
  live only if visible (score finite; Q:926-929). So the selection is: the visible blocks with the
  min(#visible, 512) largest scores.
- `A_t` = cells of the live picked blocks + tail cells (Q:909-944). `A_t` is always a subset of {0..t}.
- Consequence: while #visible = (t+1)//4 <= 512, i.e. **t < 2051 (context <= 2051 tokens), A_t = {0..t}** and
  QSA is exactly dense causal attention; the indexer only matters beyond that.
- Tie-break among equal scores (ggml_top_k, "unordered") is unspecified; the reference picks the lower block index.
  Equal scores are realistic: a block whose 4 head dots are all negative scores exactly 0.

## 6. PLE n-gram embedding (layer 1, before the attention hc_mix; Q:506-508, Q:1266-1513)

Row hashing per token i (Q:1294-1353, host side, uint64 arithmetic with wrap-around):
- `ctx[0] = tok[i]`; for s = 1, 2: `ctx[s] = tok[i-s]`, except: a missing predecessor (i-s < 0) or an EOS
  (`ple.eos_token_id` 248044) at or before it makes ctx[s] and all older entries = 248044 (Q:1327-1339;
  predecessors from the KV cells, KV:2024-2075). The token's own EOS does not cut.
- For n = 2, 3: `mixed_n = XOR_{j<n} (ctx[j] * mult[j] mod 2^64)`; for g = 0..7, head `h = (n-2)*8 + g`:
  `row[h] = mixed_n % vocab[h] + offset[h]` (Q:1341-1352). (All 8 heads of an n-gram share `mixed_n`; they differ
  only in modulus and offset.)
- `emb = concat_h per_layer_token_embd[row[h]]` (16 x 128 = 2048; head-major) (Q:1414-1419). Table is in split 2
  (`per_layer_token_embd.weight`, IQ4_NL `{128, n_rows}`); an optional `per_layer_token_embd.scale` multiplies it.

Module (Q:1425-1513), `R` = the incoming (T, hc, E) residual:
- `key = rms_group(ple_key @ emb) * ple_norm_key` (`{2048, 8192}` -> (hc, E)); `query = rms_group(R) * ple_norm_query`
  (grouped = RMS over each stream's E, gamma (hc, E)).
- `s[t, st] = sum_e key*query / sqrt(E)`; `gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))` (sign(0) = 0).
- `value = ple_value @ emb` (E); `gated[st] = value * gate[st]` (T, hc, E).
- `nrm = rms_group(gated) * ple_norm_conv`, flattened stream-major to 8192 channels.
- Dilated causal depthwise conv, kernel 4, dilation = ngram_size = 3: `c[t] = sum_{k=0..3} w[:, k] * nrm[t - 3*(3-k)]`
  (zero history), `ple_conv1d {4, 8192}` (F16) numpy (8192, 4) (Q:1465-1506); then `silu`.
- `R_new = R + gated + silu(c)` (Q:1508-1512). This R_new replaces the residual for layer 1 onwards.

## 7. MoE + shared expert (Q:1219-1264, G:2362-2700)

Input `x` (T, E) = ffn hc_mix output.
- `logits = ffn_gate_inp @ x` (F32, 256); `p = softmax(logits)`; top-8 by p (G:2409, 2475); `w = p[top] / sum`
  (sum clamped >= 6.1035e-5, G:2500-2521); no extra scale.
- expert e: `down_e(silu(gate_e x) * up_e x)` (gate/up `{2048, 512, 256}`, down `{512, 2048, 256}`); routed =
  `sum_k w_k * expert_{top_k}(x)`.
- shared: `down_sh(silu(gate_sh x) * up_sh x) * sigmoid(ffn_gate_inp_shexp . x)` (Q:1237-1255, G:2141-2300 PAR).
- `ffn_out = routed + shared`.

## 8. RoPE (IMROPE)

`build_rope` (G:1831, G:1812-1829) with `rope_type` IMROPE (llama-model.cpp:4062), n_rot 64, base 1e7, no YaRN
(no scaling metadata), freq_scale 1, attn_factor 1. Frequencies `theta_i = p_axis(i) * base^(-2i/64)`, i = 0..31
(O:6503, 6351-6419); axis for i: i%3==1 && i<33 -> h, i%3==2 && i<30 -> w, i%3==0 && i<33 -> t, else e. Text
tokens have positions (p, p, p, 0) (llama-batch.cpp:180-195), so every i reads p (the 4th is never selected with
these sections). Rotation: NEOX pairs `(d, d+32)` for d < 32 (O:6571-6572):
`y_d = x_d cos - x_{d+32} sin`, `y_{d+32} = x_d sin + x_{d+32} cos`; dims 64.. pass through. Same function for
attention q/k (256 dims) and the indexer q / pooled k (128 dims).

## 9. MTP block (blk.40; Q:582-671, driver SP:2128-2170)

Inputs per MTP row: a token id and an hc-wide hidden `h` (hc*E = 8192) from the trunk.
- Driver (SP:2133-2166, pending_h zero-initialised SP:2036): MTP row k = (tok[k] at position k, h = H[k-1]), the
  very first row gets h = 0. During drafting the next row is (greedy/sampled next token at position T, H[T-1]).
  Row k predicts token k+1. The MTP context has its own attention + indexer cache over its rows; no recurrent
  layer (llama-model.cpp:3543-3549).
- `hn = rms_group(h.reshape(hc, E)) * nextn.hnorm` (gamma (hc, E)) (Q:634);
  `en = rms(token_embd[tok]) * nextn.enorm`, repeated to hc streams (Q:637-638).
- `R = eh_proj @ concat(en, hn[s])` per stream s (`{4096, 2048}`, embedding half first) -> (hc, E) (Q:641).
- One block exactly as §2 step 3 with layer 40's weights: attention with QSA (compress_ratios[40] = 4) + MoE,
  both with hc_mix / hc_combine (Q:644-652).
- `R` is the MTP's own h_nextn (chaining input of the next draft step) (Q:655-658).
- Head: `hc_mix(R, nextn.hc_head_norm, nextn.hc_head_down, nextn.hc_head_up)` -> `output` (shared lm head) (Q:661-669).

## 10. What the reference runs and dumps

`qwen4_ref.py tokens.txt outdir [--mtp] [--layers N] [--logits-rows N] [--min-dump] [--only a,b,...]`
(`--only` restricts the dumps to the listed base names). Dumps (`.npy`, float32
unless noted; `-LL` = layer):
`tokens` (i32), `embd` (T,E); per layer `l_in-LL` (T,4,E, residual entering the layer, before PLE; layer LL's
output = `l_in-(LL+1)`, last = `l_out_final`), `mix_in-LL` (T,E), `mix_out-LL` (T,E), `ffn_in-LL`, `ffn_out-LL`,
`router_topk-LL` (i32, T,8, descending prob), `router_w-LL` (T,8, renormalized); full dump only: `l_mid-LL`
(after the mixer combine), `attn_inject-LL`/`ffn_inject-LL` (T,4), `gdn_core-LL` (before the gated norm),
`attn_pregate-LL`, indexer `idx_k_raw`, `idx_pooled_k`, `idx_q`. PLE (layer 1): `ple_out-01` (T,4,E, residual
after PLE), `ple_rows-01` (i32, T,16), `ple_gate-01` (T,4), `ple_gated_value-01`, `ple_conv_out-01`.
Attention layers: `idx_score-LL` (T, n_pool; -inf = invisible) and `idx_sel_pools-LL` (i32, picked block ids,
-1 padded). Head: `result_norm` (T,E), `logits` (last `--logits-rows` rows, all by default), `logits_top5` (i32),
`logits_top5_val`, `logits_lse` (all rows). MTP (`mtp_` prefix): `mtp_in_tokens`, the same per-layer names with
`-40`, `mtp_h_nextn` (T+1,4,E), `mtp_result_norm`, `mtp_logits*`.

## 11. Points an engine port is likely to get wrong (surprising / ambiguous)

1. Hyper-connections: the low-rank `lo` and the 4 `inject` logits are both divided by hc = 4 **before** SiLU /
   before the 2*sigmoid; the stream mix is a plain **mean** of `xn * sigmoid(gate)` (no learned mixing matrix, no
   Sinkhorn as in DeepSeek-V4's hc); the residual update is the identity per stream plus `2*sigmoid(inject_s) * y`.
   The residual is never normalised in place: the per-stream RMSNorm only feeds the mixer.
2. There is no `output_norm`: the head mixer (`output_hc_*`) is the final norm. The MTP block has its own head mixer
   (`nextn.hc_head_*`) but shares `output.weight` (Q6_K, not tied to the IQ4_NL `token_embd`).
3. GDN output gate is `sigmoid(z)` (Qwen3.5 used SiLU). Value head h pairs with key head `h % 16` in GGUF order.
4. QSA is a no-op (exactly dense causal attention) for every token with t <= 2050. Both reference runs (24 and 326
   tokens; 81 complete blocks, n_pool_padded 128 > 64) are in that regime: the attention output path exercised is
   dense causal; the indexer (scores, pooling, rope at the block's first position) is computed and dumped but does
   not change any output. The reference implements the top-k path too (selection over the visible blocks), but it
   is only exercised by a synthetic small-config smoke test, not on the real model.
5. Beyond 2051 tokens a token's **own** block can be dropped: when (t+1) % 4 == 0 the tail is empty and the token's
   own (just completed) block competes in the top-512 like any other; nothing forces the local window. Likewise the
   3 most recent complete blocks are not protected. Ties (score exactly 0 after the ReLU sum) are broken
   arbitrarily by ggml_top_k.
6. The indexer pools **raw** projected keys (mean before RMSNorm and before RoPE), the pooled key is rotated at the
   first member's position while each query is rotated at its own position; head weights are all 1/sqrt(128) (no
   learned weights projection), scores are rectified per head then summed.
7. Indexer q/k use the same IMROPE n_rot = 64 as attention, on 128-dim vectors (half the dims rotated).
8. PLE: the gather table lives in split 2 (11.5 GB, 160M rows of 128); hashes use 64-bit wrap-around multiply then
   XOR; the 8 heads of an n-gram share one hash. Missing predecessors read as EOS 248044 (the PLE EOS is the
   `<|endoftext|>`/pad id, not the tokenizer EOS 248046). The PLE gate uses a signed square root of the scaled dot
   product; the conv is dilated by the n-gram size (taps t, t-3, t-6, t-9), and both `gated` and `silu(conv)` are
   added to every stream of the residual.
9. MTP alignment follows llama.cpp's driver: row k = (tok[k], H[k-1]) at position k with a zero H for row 0;
   `H` is the hc-wide (8192) residual before the head mixer, normalised per stream with `nextn.hnorm` (gamma 4x2048).
10. The merged tensors: `attn_qkv_gate` = [qkv 8192 | z 4096], `ssm_beta_alpha` = [beta 32 | alpha 32],
    `hc_*_down_inject` = [lo 256 | inject 4].

## 12. Reference runs

Prompts tokenized with the qwen4-aware llama.cpp tokenizer (59b7165; beb9d49 rejects pre-tokenizer "qwen4"), no
BOS. Dumps in `/data/orinfer-qwen4-out/ref64/{s24,s300,s2600}/` (`prompt.txt`, `tokens.txt`, `run.log`, `*.npy`).
CPU only, under `gpu-run mem`.

| run | tokens | flags | time | peak RSS | trunk check | MTP check |
|---|---|---|---|---|---|---|
| s24 | 24 | full dump, `--mtp` | 217 s | 2.3 GB | next token " Madrid" for "... the capital of Spain is"; teacher-forced top-1 = next prompt token at 14/23 | draft after " Madrid": "."; MTP top-1 == trunk top-1 at 19/24 rows |
| s300 | 326 | `--min-dump --mtp --logits-rows 64` (trimmed to 32 afterwards) | 1910 s (incl. pauses) | 4.7 GB | next " becoming" for "... in many cities they are once again"; top-1 = next prompt token at 200/325 | draft " the"; MTP == trunk top-1 at 224/326 |

| s2600 | 2600 (ids supplied by the engine author) | `--min-dump --logits-rows 32 --only mix_in,router_topk,idx_sel_pools,idx_score,logits,l_out_final,result_norm` | 1274 s (OpenBLAS, 6 threads) | 4.4 GB | top-1 = next prompt token at 1788/2599 | - |

QSA top-k selection was inactive at every attention layer in s24 and s300 (as predicted in §5) and active in
s2600 at all 10 trunk attention layers for the 549 tokens t >= 2051. In s2600 the most recent complete block was
dropped from the selection for 2 tokens at layer 35 (point 5 of §11 happens in practice), and layer 3 has one
token with an exact score tie at the top-512 boundary (selection there is implementation-defined).
s2600 has no `l_in` dumps (size); `mix_in` for all layers, `router_topk`, `idx_sel_pools`/`idx_score` per attention
layer, `l_out_final`, `result_norm`, last-32-row logits plus top5/lse for all rows.

llama.cpp cross-check (s24, CPU-only build of 59b7165, `llama-eval-callback -nr`, last row only): top-1 agrees
(23327 " Madrid", our max logit 19.89). The 6 printed logits differ by up to 0.78 (e.g. 6.965 vs 6.183); the
`result_norm` and per-layer sums drift by ~1% after layer 0 and 5-10% by layer 30. The drift starts at the first
quantized matmul: from our own `mix_in-00` (which matches llama.cpp's `hc_mixed-0` to ~0.3%), the f64 product
with `attn_qkv_gate` (Q8_0) differs from llama.cpp's `linear_attn_qkvz-0` by up to 2%, which is llama.cpp CPU's
Q8_0 quantization of the activation (the input has a few large outlier channels). No structural mismatch found.
