# Ornith-1.5 speculative decoding — status

Branch `ornith-spec` (worktree `/data/orinfer-orns`, off `ornith-decode`; merged up to 17184aa). Outputs:
`/data/orinfer-orns-out/`. Tags: **[M]** measured on this box, **[I]** inferred.

## Files

| File | What |
|---|---|
| `orn_mtp.cuh` | MTP block (blk.40) as a drafter: `Mtp` (one entry per call, own scratch and KV cache, two graphs), `enqueue_layer` (the trunk's per-layer body on any scratch set; + BF16 experts for the FP8 file's MTP block), `orn mtpcheck`, `orn mtpeval`, `orn mtpbench` |
| `orn.cu` | two hooks: `Engine::load_mask` (ALL_LAYERS loads blk.40), `spec_cmd` dispatch |
| `tools/orn/job_mtpcheck.sh`, `job_mtpeval.sh`, `job_mtpbench.sh` | stage 1 jobs; `spec_prompts.txt` = the 8 task prompts |
| `orn_vws.cuh`, `vf8bench.cuh` | FP8 verify rows: warp-streaming kernels for NT <= 4 tokens, expert union; `ornpf vf8bench` unit check |
| `orn_spec.cuh`, `orn_spec_costs.h` | speculation loop (`Spec`), gate and cost tables, MTP catch-up through the chunk path, server binding, `orn hscheck` |
| `orn_hs.cuh` | screened BF16 head (FP8 file) |
| `orn_serve.cuh` (hooks) | `--spec none|off|auto`, request fields `speculation`, `head_screen`; `Session::on_fed`, `feed_greedy`, `push_fed` |
| `tools/orn/spec_check.py`, `job_costs.sh`, `job_dhbench.sh`, `make_spec_bundle.sh`, `bench_client.py` | checks, cost tables, bundles |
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

## Stage 2: verify rows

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

### Verify pass, FP8 file, rewritten (orn_vws.cuh) [M]
The first FP8 verify used the block functions of fp8.cuh (no overlap of loads and math, 304-byte stack in gate/up, the
down looping over all union entries inside 128 blocks). `orn_vws.cuh` instead runs the decode's own warp-streaming
kernels (orn_f8k.cuh `ws::`) with NT <= 4 tokens per weight load, NT fixed at compile time: F8 tokens fill the free
columns of the same mma (lane t4 holds token t4), BF16 takes two tokens per mma and a second column group on the same
weight fragment for NT 3-4 (columns 3t..3t+2 of a token summed in the header's order by two shuffles). Experts: union of
the rows' experts (entry 0 = shared), every entry for all NT tokens; gate/up writes actE[t][entry][FF], the down
streams its 16-row tile through blocks of 3 entries and writes outS[t][entry][E], `k_vdn_sum` forms the decode's
slot-order fmaf chain per row, residual and partials. Registers 96-210, stack 0 except gate/up (48 bytes, launch bounds
of 3 blocks per SM as decode).

Unit level, `ornpf vf8bench` (synthetic banks of the real shapes, 3 experts shared between neighbouring rows; log
`/data/orinfer-orns-out/s2/vf8bench.log` ): every value of every row bit-identical to R
decode calls (MoE m / x / partials, output projections F8 and BF16, GDN / attention projections, head), R = 1..4.

| x one decode call | R=1 | R=2 | R=3 | R=4 |
|---|---|---|---|---|
| MoE (union 9 / 14 / 19 / 24 entries) | 1.06 | 1.62 | 2.22 | 2.77 |
| output projection F8 / BF16 | 1.00 / 1.01 | 1.02 / 1.05 | 1.09 / 1.11 | 1.09 / 1.17 |
| GDN projection BF16 / attention F8 | 0.97 / 0.97 | 0.97 / 0.97 | 0.99 / 0.97 | 1.00 / 0.97 |
| head BF16 | 0.99 | 0.99 | 0.99 | 0.99 |

The MoE follows the union's bytes (14 / 9 = 1.56 at R = 2); everything else costs nothing per extra row.

Model, `orn vtest` (log `/data/orinfer-orns-out/s2/vt_f8ws.log`): **28 / 28 PASS** (depths 0 / 700, widths 1-4, every
accept count; logits rows byte-identical, GDN state, KV rows, pos, next plain step). Cost, verify + commit against the plain
step (28.43 ms at depth 0, 30.39 at 8,192):

| | R=1 | R=2 | R=3 | R=4 |
|---|---|---|---|---|
| before (3338bdb), depth 0 | 1.212 | 1.576 | 2.087 | 2.406 |
| now, depth 0 | **1.022** | **1.253** | **1.414** | **1.592** |
| now, depth 8,192 | 1.021 | 1.241 | 1.460 | 1.639 |

Bar (about 1.2x for two rows): verify alone 1.225x, with the commit (0.79 ms GDN replay) 1.253x: **missed by 0.05**; the
remainder above the union's bytes is the per-row work (norms, router, attention / GDN rows, commit).

### Draft head [M]
`DraftHead` IQ4_NL copy built at load, optionally a vocabulary subset ranked by soft counts (`vocab/soft_rank.i32`, ids by
summed softmax mass over 32 held-out generations; mass coverage 0.9972 / 0.9977 at 32k / 64k rows). Cost of a draft
entry (`tools/orn/job_dhbench.sh`, mtpbench, chained, depth 0), acceptance (`mtpeval`, 8 task prompts x 256 tokens,
logs `mtpeval/dh_f8.log`, `mtpeval/dh_q4.log`; tokens per round for 1 / 2 / 3 drafts, greedy | T = 1):

| head | FP8 ms | FP8 greedy | FP8 T=1 | Q4 ms | Q4 greedy | Q4 T=1 |
|---|---|---|---|---|---|---|
| full (BF16 / Q6_K) | 6.61 | 1.784 / 2.273 / 2.534 | 1.780 / 2.280 / 2.569 | 2.69 | 1.777 / 2.290 / 2.531 | 1.746 / 2.212 / 2.444 |
| Q8_0 all rows | 4.07 | 1.784 / 2.276 / 2.534 | 1.778 / 2.278 / 2.562 | 3.49 | 1.777 / 2.287 / 2.524 | 1.747 / 2.212 / 2.444 |
| Q5_0 all | 2.93 | 1.782 / 2.284 / 2.538 | 1.776 / 2.280 / 2.553 | 2.35 | 1.784 / 2.276 / 2.517 | 1.752 / 2.208 / 2.450 |
| IQ4_NL all | 2.64 | 1.778 / 2.278 / 2.521 | 1.778 / 2.275 / 2.549 | 2.08 | 1.779 / 2.278 / 2.501 | 1.744 / 2.205 / 2.424 |
| Q8_0 65,536 | 1.74 | 1.739 / 2.223 / 2.420 | 1.744 / 2.214 / 2.460 | 1.14 | 1.740 / 2.210 / 2.396 | 1.719 / 2.166 / 2.341 |
| **IQ4_NL 65,536** | **1.37** | 1.734 / 2.208 / 2.405 | 1.740 / 2.211 / 2.451 | **0.78** | 1.742 / 2.205 / 2.387 | 1.719 / 2.163 / 2.336 |
| IQ4_NL 32,768 | 1.14 | 1.713 / 2.147 / 2.339 | 1.709 / 2.160 / 2.394 | 0.55 | 1.709 / 2.147 / 2.322 | 1.688 / 2.108 / 2.271 |

Chosen: IQ4_NL of the 65,536 most probable rows on both files (draft entry 1.37 / 0.78 ms against 6.61 / 2.69; 2-3 % fewer
tokens per round; by the verify costs above the best expected tok/s). Proposals only: outputs cannot change.

## Stage 3: loop, gate, server (orn_spec.cuh) [M]
`Spec` (copy of the GigaChat4 design: Gate with cost tables `orn_spec_costs.h`, lossless accept / reject on the plain
sampler's distribution, device argmax for greedy) with Ornith's MTP side: catch-up of MTP pairs through the chunk path's
layer code (`pf::layer` on blk.40 with the MTP KV cache, inputs from `k_mtp_in_rows` + eh_proj GEMM; any number of rows,
prompts included, chunk-size independent), the draft entry and chained drafts through the single-row MTP graphs with the
draft head; trunk hiddens of prompt rows from the chunk path's final residual (`k_hidden_rows`), of generated rows from
the plain step / verify rows. Validity of hiddens and MTP rows follows their tokens (`stoks`, cut to the common prefix at
each request): drafts never depend on earlier requests.
Server: `orn MODEL serve --spec none|off|auto` (MTP block loaded unless none), request field `speculation`, done event
`spec` (rounds, tokens_per_round, accept_rate, plain_steps, ms); plain greedy without bias / penalties now takes the
device argmax (`Session::feed_greedy`, no logits copy), as GigaChat4's server.

Screened head (`orn_hs.cuh`, copy of GigaChat4's head_screen.cuh without softcap, E = 2048, recompute with the decode
head's block function `mv_block_bf16<E, 8, 1, 1, 3>`): `orn hscheck` on the FP8 file's head (24 calls, R = 1-4, K = 1 /
40 / 1024, random and peaked inputs): **0 violations** (every finite screened logit bit-equal to the full head, the K
largest always present); 3.10 ms per call (1-4 rows) against 5.67 ms per row for the full head; 25.5 candidates per row
at K = 1. In the server's decode loop on FP8 (plain and verify rows, K = 1 greedy, top_k or 1024 sampled; full head for
bias / penalties, prompt logits and requests with "head_screen": false). Not used on the 4-bit file: an int8 copy (508 MB)
reads more than the Q6_K head (417 MB).

Checks through the engine protocol (`tools/orn/spec_check.py`: 8 task prompts x T = 0 / 0.5 / 1, 256 tokens, seed 11, top_p
0.95 / top_k 40 sampled; greedy: plain == speculative (and on FP8 also == plain with the full head); sampled: two
speculative runs with the same seed give the same text):

| file | greedy identical | same seed same text | T=0 plain -> spec tok/s | T=0.5 | T=1.0 |
|---|---|---|---|---|---|
| Q4_K_M (`s3/sc_q4.log`, host-argmax plain then) | 8 / 8 | 16 / 16 | 65.45 -> 82.40 (1.26x) | 67.55 -> 76.39 (1.13x) | 67.56 -> 75.74 (1.12x) |
| native FP8, screened head (`s3/sc_f8.log`; greedy also == plain with the full head) | 8 / 8 | 16 / 16 | 38.54 -> 56.51 (1.47x) | 37.52 -> 52.83 (1.41x) | 37.53 -> 51.28 (1.37x) |

Loop cost per draft (greedy, Q4): 1.49 ms per draft (entry + catch-up + host), verify per round 19.7 ms; sampled
2.09 ms per draft (logits copy and host sampler per draft).

### Gate cost tables [M] (`tools/orn/job_costs.sh`, logs `/data/orinfer-orns-out/costs/`; values in `orn_spec_costs.h`)
ms at depth 0 / 2,048 / 8,192 / 30,000; verify = verify + commit; draft = mtpbench entry (IQ4_NL 65,536) + 0.7 ms loop
share (catch-up and host, from the loop's own statistics).

| | Q4_K_M | FP8 (screened head) |
|---|---|---|
| plain | 13.97 / 14.58 / 15.96 / 20.65 | 25.77 / 26.36 / 27.73 / 32.41 |
| draft entry | 0.78 / 0.84 / 0.98 / 1.44 | 1.36 / 1.42 / 1.55 / 2.03 |
| verify R=1 | 14.92 / 15.53 / 16.91 / 21.61 (1.07x) | 26.46 / 27.08 / 28.42 / 33.10 (1.03x) |
| verify R=2 | 20.75 / 20.78 / 23.64 / 32.93 (1.49x) | 33.07 / 31.98 / 34.86 / 44.42 (1.28x) |
| verify R=3 | 26.18 / 26.57 / 31.00 / 44.93 | 37.66 / 37.24 / 41.48 / 55.66 |
| verify R=4 | 32.82 / 32.98 / 38.81 / 57.31 | 42.71 / 41.25 / 46.90 / 65.66 |

The screened head makes the FP8 plain step 25.77 ms (38.8 tok/s, from 28.43); the verify ratios rise slightly because
the head is now a smaller share of the step.

## Stage 4: bundles [M]
`/data/orinfer-orns-out/bundles/27ba464-q4` (port 8103, declare 26 GB) and `27ba464-fp8` (port 8104, declare 44 GB):
engine 27ba464 + gigachat4-serve 4183db5 with the ornith profile (`--spec auto`), default "auto", README in each
(start command, table), `bench_client.py` over `prompts/` (8 tasks, 256 tokens, reasoning on, seed 11, top_p 0.95 /
top_k 20 sampled). Through the HTTP server, plain -> speculative decode tok/s (harmonic over tasks):

| file | T = 0 | T = 0.5 | T = 1.0 |
|---|---|---|---|
| Q4_K_M | 70.7 -> 84.3 (1.19x) | 67.5 -> 77.3 (1.15x) | 67.5 -> 76.7 (1.14x) |
| FP8 | 38.6 -> 57.7 (1.50x) | 37.6 -> 53.1 (1.41x) | 37.6 -> 51.9 (1.38x) |

Same run: greedy text off == auto on all 8 tasks, same-seed auto runs identical at T = 0.5 / 1: **0 mismatches** (both).

## Perplexity (item 3) [M]
Ornith: ornith-decode e7e8458, STATUS section 11 (Q4_K_M - FP8 = +0.0039 +- 0.0041 nats per token overall, PPL 6.422 /
6.397; en_prose +0.028 +- 0.006). GigaChat4: g4-decode 9aec4bf (+0.0192 +- 0.0038 overall, PPL 5.901 / 5.789).

## Next (old, state 2026-11-27 ~20:30)

State: items 1-3 done (bundles 27ba464-q4 / -fp8, Stage 4). New bundle: commit, `bash tools/orn/make_spec_bundle.sh PORT
MODEL TAG GB`, `/data/orinfer-orns-out/bundles/run_bench.sh B PORT` under gpu-run model, `write_readme.sh B PORT GB DESC`.
1. Item 4 (4-bit verify rows, both models): not started. Ornith 4-bit: verify 1.07 / 1.49 / 1.87 / 2.35x; the expert
   union kernels cost ~R x one decode call (instruction-bound, `xbench`). Lens first: `cuobjdump --dump-resource-usage`
   of `k_vr_gu` / `k_vr_dn` (registers, stack), resident blocks; then per-row offset sums of Q4_K (exact ints) and int8
   tensor-core partial sums with decode's float epilogue. GigaChat4 first.
2. Item 5 (GPU sampling): not started. Host sampler + sampler_dist cost ~0.6 ms per draft and per verify row on top of
   the 1 MB logits copy (sampled draft 2.09 ms against 1.49 greedy on Q4).
3. Item 6: statistical check of the sampled lossless rule (both models) not written; prompt catch-up of the MTP cache now
   runs through the chunk path in passes of 2,048 (not timed at 30k).
4. Gate: tables have no host-sampler term (sampled rounds cost more than the table says); 4-bit sampled gains only
   1.12-1.13x.

## Next (old, state at the stop, 2026-11-27 ~16:45)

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

## Sampled speculation keeps the plain distribution (2026-11-27) [M] — bar met

The rule now lives in `engine/spec_sample.h` (shared with the other model's tree): `sampler_dist` (the plain sampler's
target distribution), `draw`, `accept_round` (accept draft a with probability min(1, p/q); on the first rejection draw
from max(0, p - q); bonus token from the last row; counts of accepted drafts visible to the following rows' penalties).
`Spec::generate` calls it; the request field `"speculation": "k1".."k4"` fixes the drafts per round (tests).

Unit level (`build/<m>/spectest 1000000`, CPU, log `/data/orinfer-orns-out/spectest.log`): a synthetic target
p(x | last two tokens) and a different draft q over 6 tokens, the loop of `Spec::generate` (k drawn per round from
0..3, drafts from q with the round-start counts, `accept_round`), 3 emitted tokens, 10^6 runs per setting, against the
exact plain-sampler probabilities of all 216 sequences. Settings: T = 1; T = 0.5; T = 1 top_p 0.8 min_p 0.05; T = 0.5
top_k 3; T = 1 presence 0.6 frequency 0.4 + bias; T = 0.7 top_p 0.9 presence 0.8; each with a far draft (acceptance
~0.42) and a near one (~0.92). Pass: chi-square p > 1e-3. All 24 rule / plain runs pass (p 0.015-0.92, total variation
0.0007-0.0034, equal to plain sampling's own noise); the two broken rules fail every time (verify against a q other than
the drafted one: p < 1e-100; penalty counts frozen at the round start: p < 1e-100), so the test has power.

Full model (`tools/sdist.py`, the engine's serve protocol, Q4_K_M, 3,000 seeds per arm, first 4 generated tokens,
"speculation" "off" against "k3", disjoint seeds; two-sample chi-square on the joint 4-token sequences, cells with
fewer than 10 pooled, plus each position's marginal; pass: every p > 1e-3; log `/data/orinfer-g4s-out/sdist/`):

| prompt | T | sequences | chi2 | df | p (joint) | min p (positions) | acceptance |
|---|---|---|---|---|---|---|---|
| story | 0.5 | 161 | 19.2 | 23 | 0.691 | 0.220 | 0.409 (8,346 drafts) |
| story | 1.0 | 2,211 | 77.9 | 74 | 0.355 | 0.073 | 0.496 (7,357) |
| capital | 0.5 | 53 | 21.5 | 16 | 0.158 | 0.269 | 0.187 (7,926) |
| capital | 1.0 | 1,353 | 61.2 | 41 | 0.022 | 0.061 | 0.297 (7,795) |
| fruit | 0.5 | 498 | 71.0 | 68 | 0.378 | 0.516 | 0.611 (6,556) |
| fruit | 1.0 | 3,742 | 60.1 | 50 | 0.155 | 0.559 | 0.482 (6,976) |

All pass; acceptance 0.19-0.61, so rejected and accepted drafts are both exercised. Power at this size [I]: 3,000
seeds per arm detect a shift of roughly 0.03-0.05 in the probability of a frequent sequence; the unit test above is the
fine-grained check.

## Sampling on the GPU (2026-11-27) [M]

`engine/gpu_sample.cuh` (shared with the other model's tree): the plain sampler's candidate step on the device — bias
and penalty edits, then the K largest logits (K = top_k or 1024; greedy with bias / penalties: K = 1) sorted by value
descending, ties to the lower id, i.e. exactly `specs::host_cands`. A histogram of the top 12 key bits (16 blocks per
row), then one block per row collects the elements above the boundary bin and the boundary-bin candidates, sorts them
on 64-bit keys and sorts the K survivors (exact 4-pass radix select when the boundary bin holds more than 4,096, e.g.
a screened head with K above its finite count). Only the K (id, value) pairs are copied; the host finishes with
`specs::finish_probs` and the same `std::discrete_distribution` draw, so a seed gives the same token stream as the host
sampler. Used for: plain sampled steps in the server and in the speculation loop, every draft's distribution, and all
verify rows of a round in one launch (each row's penalty counts include the drafts before it). `--sampler host` keeps
the old path; `ORINFER_GSAMPLE_CHECK=1` compares every GPU candidate list with `host_cands` on the same logits.

Equivalence:
- `build/<m>/gstest` (synthetic rows: normal, many ties, mostly -inf, +0 / -0; vocabularies 128,256 and 248,320;
  K = 1 / 20 / 1024 / 4096; with and without bias + presence + frequency edits and per-row extra tokens): 768 of 768
  candidate lists byte-identical (ids and value bits) to `host_cands`.
- Model logits, check mode, Q4_K_M, both models, 2 prompts x T = 1 / 0.5 x 40 seeds x 24 tokens x off / k3 with
  presence 0.4, frequency 0.2, top_p 0.95 (logs `/data/orinfer-g4s-out/sdist/{g4,orn}_check.json.engine.log`):
  GigaChat4 11,500 lists, Ornith 9,500 lists, 0 differ (first kernel version; the faster selection kernel is checked by
  gstest above and by the check-mode runs of the new bundles).
- What differs from the old host path: the penalty is now `presence + (frequency x count)` with the product rounded on
  its own (`specs::pen_of`, no fused multiply-add) on both host and GPU, so penalised logits can differ from the previous
  build in the last bit; streams of requests with penalties may therefore differ from the old bundles. Without
  penalties nothing changed.

Cost (`gstest`, exclusive, edits + launch + copy + sync + host distributions, `/data/orinfer-orns-out/gstest_bench.log`):

| vocabulary | 1 row | 4 rows | 1 row, penalties over 500 tokens | 4 rows, penalties |
|---|---|---|---|---|
| 128,256 (GigaChat4) | 0.13 ms | 0.20 ms | 0.34 ms | 0.46 ms |
| 248,320 (Ornith) | 0.18 ms | 0.28 ms | 0.48 ms | 0.82 ms |

against the host path's 1 MB / 0.5 MB logits copy + partial sort per row (~0.85 ms per token GigaChat4 4-bit, ~0.6 ms
per draft and per verify row Ornith). Gate: `CostModel::samp1` (one row: a plain step or a draft) and `sampv` (the verify
rows of a round) are added to the plain / draft / verify costs when T > 0: GigaChat4 0.13 / 0.20 ms, Ornith 0.18 /
0.28 ms (the no-penalty values). Server tok/s at T = 0.5 / 1: the new bundles (Stage 4 update below).

## 4-bit extra verify rows: lens and bound (2026-11-27) — not reached, kernels unchanged

Bar: an extra verify row on the 4-bit file at <= 0.25-0.3 of a plain step, exactly. Now 1.17 / 1.47 / 1.87 / 2.33x for
R = 1..4: extra rows cost +0.30 / +0.40 / +0.46 of a step (the first one is at the bar's upper edge, the next ones not).

Lens [M] (`cuobjdump --dump-resource-usage build/orn/orn.o`): the union kernels already have the row count as a template
parameter; `k_vr_gu<FQ4K / FQ6K, R>` 64 registers, no stack; `k_vr_dn<FQ4K, 8, R>` 40-48 registers with a 32-byte
stack frame (`<FQ6K>` 40 / 64 bytes). No spill or occupancy problem of the kind the FP8 path had.

Bound [I] (bytes from the stage-1 table: Q4_K_M experts 610 MB of 1,934 per step; expert union of neighbouring rows
1.61-1.66x for R = 2): at the bytes floor an extra row costs 0.63 x 610 / 1,934 = 0.20 of a step plus ~0.3 ms of per-row
small kernels, about 0.22. The measured union kernels run at ~R x one decode call (instruction-bound, `xbench`), so the
remaining route is exact int8 tensor-core partial sums (mma.m16n8k32.s8, s32 accumulators) with decode's float
epilogue unchanged. Not started in this pass (GigaChat4 first, and its bound below the bar was not reachable either);
it is the next item for this file.

## Stage 4 update: bundles d95dffe-q4 (8103) / d95dffe-fp8 (8104), GPU sampling [M]

`/data/orinfer-orns-out/bundles/d95dffe-{q4,fp8}` supersede 27ba464-* on the same ports (old bundles kept). Through
the server (bench_client.py, the 8 task prompts x 256 tokens, exclusive; harmonic total over tasks), plain -> speculative:

| file | T = 0 | T = 0.5 | T = 1 |
|---|---|---|---|
| Q4_K_M | 70.8 -> 84.3 (1.19x) | 70.2 -> 84.3 (1.20x) | 70.2 -> 83.1 (1.18x) |
| FP8 | 38.6 -> 57.5 (1.49x) | 38.4 -> 56.2 (1.46x) | 38.4 -> 55.0 (1.43x) |

Before (27ba464, host sampler): Q4 T = 1 67.5 -> 76.7, FP8 T = 1 37.6 -> 51.9; sampled speculation now gains as much as
greedy. Mismatches 0 (greedy off == auto, same-seed auto runs identical). Check mode of the GPU sampler on each file
(30 seeds x 24 tokens, penalties, top_p 0.95, off / k3): 1,500 lists each, 0 differ (the final selection kernel).
First-draft catch-up at a 30,000-token prompt (`tools/catchup.py`, prompt reused from its checkpoint, 16 greedy tokens):
Q4 1.18 s with speculation against 0.31 s without -> ~0.87 s; FP8 ~0.93 s. Speculation then runs normally (the second
request at the same prompt: 0.30 s).

## Next (2026-11-27 ~22:30)

1. 4-bit extra verify rows (bar missed, see above): int8 tensor-core partial sums in `k_vr_gu` / `k_vr_dn` (exact,
   decode's float epilogue unchanged); bytes floor of an extra row ~0.22 of a step [I].
2. Statistical check on the FP8 file at full model level (done on Q4_K_M only; the rule is file-independent and the
   verify rows are byte-identical to decode on both files).

## Stage 5: depth (2026-11-28) [M]

Three changes, one per loss at long context (`REPORT-2026-11-28.md` has the full picture; engine commits 1845184,
54e41da, 7b7d4c4, bundles `7b7d4c4-{q4,fp8}`).

### Attention v3
`k_att3` (default, `--att 3`): 4 query heads per warp (113 registers, 4 blocks/SM against 2), the four warps of a
block walk the same positions so the block reads a whole 1 KB position (K and V of both KV heads) at once, two rows
prefetched per warp, partials straight into Scratch2, branchy accumulator rescale. Decode at 30k 20.77 -> 18.5 ms
(48.3 -> 54.0 tok/s), the attention part 6.69 -> 4.54 ms = 92 -> 135 GB/s (the read pattern itself does 175,
`bench/kvbench.cu`). Logits are bit-identical to v2 (8 rows, max |d| 0.0), so the FP64 checks carry over.

### MTP window
The drafter's cache keeps the last 16,384 pairs, rope re-based to the window (only differences matter); the window
is recomputed when it stops covering the pairs or the generation outgrows MTP_ALLOC (16k + 8k). First-draft catch-up
7 s -> 0.35 s at 65k and 41 s -> 0.35 s at 256k. Greedy text is unchanged (`tools/catchup.py` compares the ids).

### Gate
Cost tables to 65,536 / 262,144 (vbench / mtpbench): an extra verify row at 262k costs 0.52 (Q4) / 0.59 (FP8) of a
plain step, so speculation turns itself off there. 5 % safety margin on the plain step (a predicted tie loses 5-10 %
when acceptance comes in low: the 65k Q4 cell predicted +1.6 %, measured -6 %), and the post-backoff probe runs only
when a 95 % first draft would win more than 2 % (it costs the catch-up: 0.35 s at 262k).

| server, 256 tokens, T=0 | 1,024 | 8,192 | 65,536 | 256,000 |
|---|---|---|---|---|
| Q4_K_M off / auto | 70.5 / 76.3 | 65.3 / 66.3 | 41.7 / gate off | 19.3 / gate off |
| FP8 off / auto | 38.5 / 52.0 | 37.1 / 47.7 | 27.6 / 25.9 | 15.4 / 16.2 |

Next: tensor cores in the attention (FA2 with `mma.m16n8k16`): 253 SASS instructions per position for 4 heads at
~1.25 IPC is what keeps the kernel at 135 of the 175 GB/s the pattern allows, and only tensor cores make a verify
row cheap enough for speculation to pay at 262k.

## Depth attention: where the limit is (2026-11-28, `bench/attcost.cu`) [M]

The real `k_att3` inner loop with pieces switched off (same 64x128 launch, random K/V), 30k positions:

| variant | GB/s |
|---|---|
| loads + score dots (4 heads/warp) | 172.3 |
| + online softmax (exp, rescale) | 172.1 |
| + output accumulation (`o += e*v`, 32 FFMA + 8 cvt) | **138.0** |
| the real kernel (`orn bench`, 30k) | ~135 |
| 8 warps, 2 heads/warp (32 warps/SM) | 112.2 |

So the score dot and the softmax are free (they overlap with the loads), the output accumulation is what costs
the last 20 %, and the kernel is already at its compute limit — more warps with fewer heads per warp is worse
(the row is read by 4 warps instead of 2, and the per-warp overhead doubles). 160+ GB/s needs the P·V
accumulation on tensor cores (`mma.m16n8k16`: 2 mma per 16 positions instead of 32 FFMA per position); with
4 query heads in 16 mma rows the fragment wastes 75 % (or the accumulator needs 128 registers, or a per-tile
repack), so the realistic gain is 138 -> ~160 GB/s, i.e. the 262k decode 19.3 -> ~21.5 tok/s.

### Next: P·V on tensor cores (plan)
`attcost` says 172 GB/s is reachable with the score dot and the softmax in SIMT; only the output accumulation
costs the last 20 %. A tile-based FA2 for the P·V part keeps the K read and the score math as they are and
changes the accumulation:
- a tile of 16 positions: 4 score vectors per lane are not enough to feed `mma`, so the scores of the tile must
  live in the mma layout (16x16 = 8 f32 per lane, as in FA2: row max and sum over 4 lanes with two shuffles);
- P (f16, relative to the tile max) is the A operand: 4 query heads in rows 0-3 of 16, 16 positions as K;
- V (f16) is the B operand: K = 16 positions, N = 8 dims per `mma.m16n8k16`, 32 tiles for 256 dims; V must be
  staged in shared (8 KB per tile) for `ldmatrix`, since the B fragment wants 4 halves of one dim across
  4 positions;
- O stays in the C layout: 32 n8 tiles x 4 values = 128 registers per lane for 8 heads (2 warps per KV head:
  64 dims each, 32 registers), rescaled once per tile instead of once per position.
Steps: (1) unit kernel on synthetic data, values against the SIMT path (bit-exact is impossible with f16 P, so a
1e-3 relative bar and the FP64 chain); (2) integrate as `k_att4` behind `--att 4`, run `vtest` (verify rows) and
the 400-token FP64 comparison; (3) measure 30k/65k/262k, keep it only if the 262k decode gains >= 8 %.

## P·V on tensor cores: built, measured, **not** faster than v3 (2026-11-28) [M]

`bench/attcost.cu` now has `kAtt4<STAGE>`: the same launch as `k_att3` (64 blocks x 128, 4 query heads per warp, one KV
head, 256 dims), the score dots unchanged (reduce-scatter without the broadcast), and the output accumulation on
`mma.m16n8k16` (f16 A and B, f32 C) in 16-position tiles:

- pass 1: per position the four scores as in v3; the scattered score of head h is written to a `[pos][head]` f16 tile by
  lane 8h, V of the position goes to shared (`[pos][dim]`, +8 halves of row padding: without it the 8 ldmatrix rows of a
  matrix all hit the same 4 banks);
- `ldmatrix.trans x2` on the score tile *is* the mma A fragment (lane = head, k = position pair), the tile max is a
  2-shuffle reduction over the 4 lanes of a head, P = exp(s - m) as f16, one accumulator rescale per tile;
- V through `ldmatrix.trans x4` (2 n8 tiles = 16 dims) feeds 32 mma per tile; C stays in the C layout (only rows 0-3 =
  lanes 0-15 are real, rows 8-15 are the duplicated A rows and are discarded).

30,000 positions, exclusive, `jetson_clocks`, one binary (`build/attcost 30000 10`):

| variant | ms | GB/s |
|---|---|---|
| loads + score dots | 0.354 | 173.6 |
| + online softmax | 0.355 | 173.3 |
| SIMT full (`o += e*v`, the v3 inner loop) | 0.463 | 132.8 |
| mma path, pass 1 only (loads + scores + shared staging) | 0.357 | 172.1 |
| + the score ldmatrix / max / exp / A path | 0.482 | 127.4 |
| + 32 ldmatrix.x4 and 32 mma per tile (full, 4 blocks/SM) | 0.534 | 115.0 |
| the mma block with a garbage B fragment, no ldmatrix | 0.578 | 106.3 |

Accuracy, per split (before the 64-way merge), normalised output of the mma path against the SIMT path: 0 of 1024
(split, kv, head) entries differ by more than 1e-2 relative, worst 3.6e-3, typical ~1e-3 [M]. f16 P relative to the tile
max is therefore inside the tolerance, but the path is not faster, so it was **not integrated**: there is no `--att 4`,
`attn.cuh` is untouched and v3's output is bit-identical by construction.

Why it loses [I]:

1. The C-layout waste is paid in registers. Four real query heads occupy 4 of the 16 mma rows, so C holds 64 f32 per
   lane of which 32 are useful. The kernel needs 168 registers, runs 3 blocks/SM, and the 64-block grid needs 4 — the
   remaining 16 blocks run as a second wave with a quarter of the memory parallelism, which alone takes it from 0.53 to
   0.84 ms (72 GB/s). `__launch_bounds__(128, 4)` gets the 4 blocks back at the price of ~264 B of spill stores per
   thread; every mma number above is with it.
2. With the occupancy fixed the new block still costs 0.177 ms where the 32 FFMA + 8 cvt per position that it replaces
   cost 0.106. It issues ~10 instructions per position against 40, so this is latency, not issue: the warps all reach
   the block together and issue no global loads while it runs, and with 16 warps/SM the DRAM pipeline drains. The
   "hmma with no ldmatrix at all" row shows the same cost with the shared-memory read removed, so it is neither bank
   conflicts nor ldmatrix throughput (a standalone `ldmatrix.x4.trans` costs 2-4 cycles of issue), and rotating the
   discarded C rows over 4 accumulator pairs — worth 42 % in isolation (19.0 -> 32.9 TFLOP/s of a 32-mma run) — changes
   nothing measurable in the kernel.

What would have to change to retry [I]:

- **Transposed V in the cache.** The B fragment wants 4 halves of one dim across 4 positions; in a `[dim][pos]` copy of V
  that is one coalesced 8-byte load per lane and 32-byte sectors per dim, so no shared memory, no ldmatrix and no
  `__syncwarp`. Cost: a second V copy (512 B per position per layer, i.e. twice the V cache, +2.7 GB at 262k x 10
  layers) written once per token by `k_att_pre`. This is the only variant that removes the round trip.
- Or overlap staging with the mma: two half-tiles of 128 dims (4 KiB each, the same 32 KiB per block) so tile T's mma
  runs while tile T+1's V is staged.
- Or make C fully useful: 8 query heads in A rows 0-7, 2 warps per KV head, 128 dims per warp -> 32 C registers, ~105
  registers in total, 4 blocks/SM without spills.

The bar was 155 GB/s; the mma path reaches 115 at 30k, below v3's 133. The depth numbers of stage 5 (19.3 tok/s at
262k, and the note that only tensor cores would make an extra verify row cheap there) stand unchanged.
