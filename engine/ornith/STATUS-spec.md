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

## Stage 2: verify rows (in progress)

Files: `orn_vr.cuh` (verify pass, union experts, `routes`, `xbench`, `vtest`, `vbench`), `orn_vr8.cuh` (4-token BF16 matvec,
`bf16test`). Stage-1 checks re-run on the merged binary (stream-ordering fix of ornith-decode 900cd88, plus a device
sync in this module's allocator): `mtpcheck2.log` digit-identical to stage 1 (nothing moved) [M].

### Verify pass, 4-bit file [M]
R <= 4 rows in one pass: per-row embedding, norms, routers and attention (decode kernels, row-strided scratch; attention
rows in order, each writing its K/V row before reading the cache); projections, output projections and the head as
multi-row kernels (`tile_dot_rows`: weight tile loaded once, each row's float expression = the format's own `dot`);
GDN layers through `gdn_enqueue_spec` (row records + raw conv rows stashed, S and ring untouched) and `gdn_commit(n)`
(replay of the n accepted records) — the copied GigaChat4 functions work unchanged; experts over the union of the rows'
experts (one tile load per expert, decode's slot-order sum per row).

**Bit-identity (`vtest`, `vtest1.log`): 56 / 56 PASS** — depths 0, 40, 700, 5,000, widths 1-4, every accept count
n = 0..R: logits of every row byte-identical to the plain decode step; after `vr_commit(n)` the GDN state (S + conv
ring, 30 layers), the KV rows of the n positions and pos equal n plain steps byte for byte; the next plain step after
the commit gives byte-identical logits (rejection leaves no trace).

**Cost (`vbench`, exclusive, real-text tokens; logs `vbench256.log`, `vbench8k.log`)**, verify + commit vs plain step:

| | plain | R=1 | R=2 | R=3 | R=4 |
|---|---|---|---|---|---|
| depth 256 | 14.11 ms | 16.49 (1.17x) | 20.69 (1.47x) | 26.40 (1.87x) | 32.80 (2.33x) |
| depth 8,192 | 15.96 ms | 18.36 (1.15x) | 24.65 (1.55x) | 32.39 (2.03x) | 40.48 (2.54x) |

Commit (GDN replay of R rows, 30 layers) 0.77-0.80 ms of that.

### Multi-row experts at unit level (`xbench`, routing of generated text; logs `xbench_*.log`, `xbench3.log`) [M]
Expert union of R consecutive generated tokens (40 layers, `routes`): code 1.61 / 2.13 / 2.59 x 8 experts for R = 2 / 3
/ 4, JSON 1.65 / 2.22 / 2.72, prose 1.52 / 1.96 / 2.35 (prompt text s2: 1.66 / 2.24 / 2.77).
Union kernels vs R decode calls (k_ffn_gu + k_ffn_dn) on the same routing, layers 32-39: **byte-identical on every
window** (the only mismatches came from garbage ids in the last rows of two routing files, a missing stream sync in
`routes`, fixed); but **time ~ R x one decode call**: R = 2 / 3 / 4 = 1.90-2.21x / 2.59-3.32x / 3.30-4.29x (bytes
0.47-0.82 of R calls), gate/up and down alike; R = 1 costs 1.41x a decode call (union build + kernel structure). That
is the pessimistic case of stage 1: the expert kernels are bound by per-(row, expert) instruction work, not by bytes.

### Implication [I]
Round cost with these kernels, greedy, all prompts: D=1 20.7 + 2.69 + 0.3 = 23.7 ms -> 75 tok/s (1.05x); with a 0.9 ms
draft head 81 tok/s (1.14x); D=2 ~1.0-1.12x. The expert path must get cheaper per extra row before speculation pays
well on the 4-bit file.

### 4-token BF16 matvec (FP8 file) [M] (`bf16test.log`)
`k_mv_bf16_nt` (two mma column groups sharing one weight read): every token byte-identical to the decode kernel
(`wf8::k_mv_bf16<.., NT 1, SPLIT 3>`) for NT = 1-4; BF16 head (1,017 MB): 1 / 2 tokens 5.67 / 5.69 ms, 3 / 4 tokens
8.03 / 8.18 ms (single-token call 5.70 ms; so 4 rows cost 1.44x one).

### Draft head (in progress)
`DraftHead` (orn_mtp.cuh): vocabulary subset (ranked ids) x format (Q6_K rows / Q8_0 / Q5_0 / IQ4_NL built at load), argmax
mapped back to ids, optional scatter for sampled drafts. Frequency ranking from ~18k model-generated tokens + 0.8 M
tokens of local docs / code (`vocab_rank.sh`): held-out coverage of the eval generations 0.872 / 0.900 / 0.914 at
32k / 64k / 98k rows (id order 0.767 / 0.820 / 0.844) — the corpus is too small; soft counts (summed softmax per
generation step, `vocabstat`) running. Not yet measured: draft cost and acceptance per candidate.

### Verify pass, FP8 file [M] (2026-11-27 18:10, 3338bdb; log `/data/orinfer-g4s-out/s1/ovt_f8.log`)
`vtest` (depths 0 / 700, widths 1-4, every accept count): **28 / 28 PASS** (logits rows byte-identical to plain steps,
GDN state, KV rows, pos and the next plain step equal). Cost, verify + commit against the plain step (28.44 ms at depth 0,
30.38 at 8,192): **1.212 / 1.576 / 2.087 / 2.406x** at depth 0, 1.198 / 1.516 / 2.068 / 2.358x at 8,192. Bar (R = 1 near
1.0x, an extra row well under 0.5x) missed. The GigaChat4 FP8 verify had the same shape (1.49 / 1.85 / 2.51 / 2.89x) and
went to 1.00 / 1.21 / 1.53 / 1.75x by: token count as a template parameter (no run-time NT / format dispatch inside the
kernels: those cost 135-168 registers and one block per SM), routed format fixed at compile time, expert union per chunk
of <= 4 rows, gate/up writing [row][entry][FF] so the down needs no gather, the per-row slot sum through ent[row][slot],
and a BF16 block for 3-4 tokens with one weight load (`/data/orinfer-g4s/engine/gigachat4/g4_vfx.cuh`, checked by
`vfxbench`). `k_gu_nt` here has STACK 304 (F8W arrays in local memory) and `k_dn_nt` 144: start there.

## Next (state at the stop, 2026-11-27 ~16:45; exact)

Binary: `make -f engine/ornith/Makefile -j3 B=build/orn2 build/orn2/orn` under `GPU_RUN_GB=4 gpu-run build`, then copy
to `build/orn/orn` (jobs run `build/orn/orn`). `ornith-decode` merged through 4ced972 (cd06aab).

Half-done, in order:
1. **FP8 verify pass: run, identical, too slow (see above).** Port the g4_vfx.cuh design, then vtest + vbench again.
   (Old text:) Code: `orn_vr8.cuh` (`vr_enqueue_f8`, `vr8::k_mv_f8_nt`, `k_out_nt`, `k_gu_nt`,
   `k_dn_nt`, `k_mv_bf16_nt`), dispatched from `vr_enqueue` when the experts are F8. Run first (one hold, ~40 GB, alone):
   `GPU_RUN_GB=41 /data/locks/gpu-run bench build/orn/orn vtest --model /data/models/ornith-1.5-35b-a3b-fp8-gguf/Ornith-1.5-35B-A3B-FP8-native.gguf --tokens /data/orinfer-orns-out/vocab/gen.i32 --depths 0,700 --widths 1,2,3,4 --bench 0,8192 --reps 10`
   (jetson_clocks check first). Expect identity against the warp-streaming decode kernels (they are bit-identical to
   the block kernels used here by their author's construction; if a case fails, compare per layer with `--f8-block` /
   `ORN_F8_BLOCK=1` decode). Plain step reference: 28.5 ms. Resource usage: `k_gu_nt` STACK 304 (F8W arrays in local
   memory), `k_dn_nt` 144 — check whether that costs time.
2. **4-bit expert path**: `k_vr_gu` spilled (64 regs, STACK 56-104 vs decode 0); fixed in source (one weight tile live
   at a time), build was finishing at the stop — check `cuobjdump --dump-resource-usage build/orn/orn | c++filt` for
   `k_vr_gu<mv::FQ4K` STACK 0, rerun `vtest` (4-bit, `--depths 0,700 --widths 1,2,3,4 --bench 256,8192`, GPU_RUN_GB=24
   under bench) and compare with 1.17 / 1.47 / 1.87 / 2.33x. Then in order (coordinator): one-row overhead (target R=1
   = plain + commit; the other model's worker gets 1.07x; union build `k_vr_union` + per-row norm/router/attention
   launches), activation-only sums of the Q4_K min term once per row (exact ints), int8 tensor-core partial sums with
   decode's float epilogue unchanged. Target: an extra row <= 0.25 plain step. Reference for split down
   (per-entry slot outputs + per-row slot-order sum): `/data/orinfer-g4s` (branch g4-spec, read-only).
3. **Draft head**: soft-count ranking done (`/data/orinfer-orns-out/vocab/soft.f32` = [VOCAB] softmax mass then
   [VOCAB] sampled counts, 32 held-out prompts, T=1). Not yet: build a rank file from it (ids by mass, desc) and check
   held-out coverage like `vocab_rank.sh`; then `mtpeval --dh-rank RANK --dh-list "full;q4:all;q5:all;q8:all;q6k:65536;q4:65536;q4:32768" --temps 0,1 -n 256`
   (4-bit, GPU_RUN_GB=24) and `mtpbench --dh q4 --dh-n N` for cost (both files; FP8 head is BF16: q4/q5/q8 copies cut
   the 5.7 ms head read). Pick by expected tok/s with the vbench costs.
4. Loop / gate / server (stages 3-4): not started.

## Next (old)
Stage 2: verify rows (multi-row q8_1 matvecs with one weight read, tile_dot_rows as in the Inkling verify path; GDN
`gdn_enqueue_spec` / `gdn_commit` (they survived the copy unchanged); attention per row with the decode kernels; expert
union kernels; multi-row FP8 / BF16 tensor-core matvecs), `memcmp` against decode steps.
