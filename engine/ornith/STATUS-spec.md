# Ornith-1.5 speculative decoding — status

Branch `ornith-spec` (worktree `/data/orinfer-orns`, off `ornith-decode`; merged up to 17184aa). Outputs:
`/data/orinfer-orns-out/`. Tags: **[M]** measured on this box, **[I]** inferred.

## Files

| File | What |
|---|---|
| `orn_mtp.cuh` | MTP block (blk.40) as a drafter: `Mtp` (one entry per call, own scratch and KV cache, two graphs), `enqueue_layer` (the trunk's per-layer body on any scratch set; + BF16 experts for the FP8 file's MTP block), `orn mtpcheck`, `orn mtpeval`, `orn mtpbench` |
| `orn.cu` | two hooks: `Engine::load_mask` (ALL_LAYERS loads blk.40), `spec_cmd` dispatch |
| `tools/orn/job_mtpcheck.sh`, `job_mtpeval.sh`, `job_mtpbench.sh` | stage 1 jobs; `spec_prompts.txt` = the 8 task prompts |
| `tools/orn/mtp_ref.py` | FP64 MTP block alone (ornith_ref.mtp_block unchanged, through ref_fp8's reader) on given trunk states |

## Stage 1: the MTP layer as a drafter

### Tensors [M]
Both files carry the whole MTP block: `blk.40.{attn_*, ffn_*_exps, ffn_*_shexp, ffn_gate_inp*, attn_norm,
post_attention_norm}` + `blk.40.nextn.{eh_proj, enorm, hnorm, shared_head_norm}`; no own embedding or head (trunk's).
Q4_K_M: Q4_K (eh_proj, q/k/out, gate/up), Q6_K (v, down), 547 MB in the file. Native FP8 file: **all BF16** (the
publisher's MTP weights are not FP8), 1.69 GB, of which experts 1.61 GB.

### Forward pass [M] (`job_mtpcheck.sh`, logs `mtpcheck.log`, `mtpcheck_nat.log`)
Entry (h_in, y) -> e = embd(y); u = [rms(e; enorm) | rms(h_in; hnorm)] W_eh^T; decoder layer (attention with own KV
cache + MoE); M = rms(u'; shared_head_norm); logits = M head^T. Chaining takes M. The pair (H_t, x_{t+1}) sits at rope
position t + 1; llama.cpp's extra first entry (zero hidden, x_0) is optional (`--zero-row`).

| Check (s1, 23 entries, fed the reference's own trunk states) | Result |
|---|---|
| Q4_K_M vs llama.cpp MTP dumps (zero-row convention) | enorm / hnorm 7.6e-8 / 5.8e-8 (row 0 too: llama.cpp's first entry is enorm of x_0's embedding with a zero hidden); eh_proj 4.7e-4; attn_out 7.4e-3; l_out 1.1e-2; shared_head_norm 1.2e-2; **logits KLD 4.8e-4 (max 1.2e-3), top-1 23/23, routing 23/23, greedy drafts identical to llama.cpp's on all 23 entries** |
| Q4_K_M vs FP64 (cmp/s1_mtp), MTP routing forced to FP64's | shared_head_norm 1.7e-2, logits KLD 7.5e-4, top-1 22/22 (free routing: 22/23 sets equal, KLD 1.4e-3); `--out-f32` 5.3e-4 |
| native FP8 vs FP64 on the same weights (`mtp_ref.py`) | shared_head_norm 2.5e-4, **logits KLD 1.6e-7**, top-1 22/22, routing 23/23 |

### Offline acceptance [M] (`orn mtpeval`, logs `mtpeval/t0both.log`, `mtpeval/tsamp.log`; Q4_K_M)
8 chat prompts (en/ru code, en story, ru essay, ru explanation, JSON, quote-and-edit, reasoning with thinking on),
256 generated tokens each, token path. Every entry (H_t, x_{t+1}) runs in order (the MTP cache as speculation builds
it); drafts 2..3 chain M with the actual token (= the drafted chain whenever the earlier drafts were accepted).

Greedy, simulated rounds (round at t accepts the leading matching drafts, emits accepted + 1):

| tokens per round | D=1 | D=2 | D=3 |
|---|---|---|---|
| all 8 prompts | **1.777** | **2.290** | **2.531** |
| en_code / ru_code | 1.890 / 1.797 | 2.649 / 2.358 | 3.024 / 2.734 |
| en_story / ru_essay / ru_explain | 1.577 / 1.637 / 1.669 | 1.81 / 1.96 / 2.06 | 1.86 / 2.01 / 2.24 |
| en_json / en_quote / en_reason | 1.962 / 1.976 / 1.932 | 2.763 / 2.594 / 2.763 | 3.382 / 3.000 / 3.212 |

Conditional acceptance per chain position (teacher forced, all positions): 0.79 / 0.59 / 0.46 (greedy). Zero-row
convention: same to the third digit (1.777 / 2.278 / 2.521): **no zero row** is used (simpler, = vLLM).
llama.cpp's measured MTP acceptance with 1 draft: 74 % (ours: 77.7 % of rounds).

Sampled, lossless rule (estimate: per position sum min(p, q) for a sampled draft, p(argmax q) for a point-mass draft,
temperature only; expected tokens per round = 1 + mean_t sum_j prod_{i<=j} acc_i):

| T | D=1 sampled-q / point-mass | D=2 | D=3 | acc. of draft 1 per task (code, story, essay, explain, json, ru_code, quote, reason) |
|---|---|---|---|---|
| 0.5 | 1.808 / 1.806 | 2.355 / 2.353 | 2.677 / 2.687 | 0.88 0.65 0.66 0.75 0.94 0.80 0.97 0.94 |
| 1.0 | 1.789 / 1.775 | 2.300 / 2.305 | 2.582 / 2.625 | 0.88 0.54 0.66 0.70 0.94 0.80 0.85 0.94 |

Vocabulary-subset draft heads by id range lose drafts: draft 1 = model's token 0.818 with the full head, 0.670 / 0.712
/ 0.729 / 0.765 restricted to ids < 32k / 64k / 100k / 151,646 (greedy). A frequency-ranked subset is untested.

### Cost of a draft entry [M] (`mtpbench`, exclusive)
Q4_K_M: **2.69 ms** (2.88 at MTP depth 8,192), 16 kernels; the Q6_K head (417 MB) is ~2.34 ms of it [I, bytes at
178 GB/s]; the layer itself reads 41 MB. Native FP8: **6.63 ms** (6.81 at 8,192): BF16 head 1,017 MB + BF16 layer
~125 MB per entry.

### Ceiling estimate [I] (arithmetic from the measurements above)
Verify bytes per pass of R rows = shared tensors once + routed experts x U(R) + one extra GDN state pass for the
commit (63 MB). U(R) = mean expert union of R consecutive tokens over the 40 layers, from llama.cpp's routing of the
1,100-token s2 text [M]: **1.66 / 2.24 / 2.77 for R = 2 / 3 / 4** (x 8 experts). Q4_K_M: shared 1,324 MB, experts
610 MB of 1,934; FP8: shared 3,485 MB, experts 1,011 MB of 4,495. Time = plain step x bytes ratio + 0.3 ms per extra
row (per-row small kernels) [I]. Catch-up of accepted positions in the MTP cache ~0.35 ms per accepted draft (Q4,
layer without head) [I]. Round = verify(D + 1) + D drafts + catch-up; tok/s = tokens per round / round.

Q4_K_M (plain 14.03 ms = 71.3 tok/s): verify 2 / 3 / 4 = 1.24 / 1.42 / 1.59 x bytes -> 17.7 / 20.6 / 23.2 ms.

| draft cost | D | round ms | all prompts (greedy) | code (en) | prose (en_story) |
|---|---|---|---|---|---|
| 2.69 (as is) | 1 | 20.7 | **86 tok/s (1.21x)** | 91 | 76 |
| 2.69 | 2 | 26.4 | **87 (1.22x)** | 100 | 69 (loses) |
| 2.69 | 3 | 31.8 | 80 | 95 | 59 |
| 0.9 (cheap draft head) | 2 | 22.9 | **100 (1.40x)** | 116 | 79 |
| 0.9 | 3 | 26.4 | 96 | 114 | 71 |

Pessimistic variant (expert cost proportional to (row, expert) pairs, as the Inkling engine found for its dp4a experts):
verify 19.6 / 24.7 / 29.8 ms -> D=1 79, D=2 75 tok/s with the current draft cost.

FP8 (plain assumed 30 ms = 33 tok/s after the other worker's tuning; 26.3 today untuned): verify 2 / 3 / 4 = 1.16 /
1.29 / 1.41 x bytes (needs a 4-token BF16 matvec: the shared BF16 kernel takes at most 2 tokens with the 24-bit split,
so R = 3, 4 would read the 3 GB of BF16 tensors twice) -> 35.2 / 39.4 / 43.3 ms. Draft 6.63 ms as is: D=1 42 tok/s,
D=2 43 (1.26-1.28x). With a cheap draft head (~2.7 ms per entry: e.g. a Q5_0 copy of the head): D=2 50 tok/s
(1.50x), D=3 48; code ~58.

Conclusions [I]: (1) the trunk head read dominates the draft (~87 % on Q4_K_M, ~86 % on FP8); a cheaper drafting head
(quantized copy and / or frequency-ranked vocabulary subset; lossless either way, only acceptance can change) is
worth 1.2-1.5x by itself at D=2-3. (2) D=1-2 for prose, D=2-3 for code / JSON / reasoning: the gate needs per-request
acceptance tracking. (3) Expert-kernel efficiency at R rows decides between the optimistic and pessimistic columns.

## Next
Stage 2: verify rows (multi-row q8_1 matvecs with one weight read, tile_dot_rows as in the Inkling verify path; GDN
`gdn_enqueue_spec` / `gdn_commit` (they survived the copy unchanged); attention per row with the decode kernels; expert
union kernels; multi-row FP8 / BF16 tensor-core matvecs), `memcmp` against decode steps.
