# GigaChat4 speculative decoding — status

Branch `g4-spec` (worktree `/data/orinfer-g4s`, off `g4-decode`, merged from it regularly). Outputs:
`/data/orinfer-g4s-out/`. Tags: **[M]** measured on this box, **[I]** inferred.

## Files

| File | What |
|---|---|
| `g4_spec.cuh` | MTP drafter (`Mtp`, single row, graphs), `MtpRows` (catch-up of up to 8 pairs in one pass), `Spec` (the loop: draft, verify, lossless accept / reject, commit), `Gate`, server binding, commands `mtpcheck`, `mtpeval`, `vcheck`, `vbench`, `sgen` |
| `g4_verify.cuh` | `Verify`: R consecutive tokens through the whole pipeline in one pass (both files), the multi-row kernels |
| `g4_spec_costs.h` | cost tables of the gate (per file, by depth) |
| `../../tools/g4/mtp_ref.py` | FP64 MTP head on a reference run's trunk states (any GGUF the reference reads; FP8 through `ref_fp8.py`) |
| `g4_serve.cuh` (hook) | `Session::on_fed` (trunk hiddens of prompt positions for the drafter); `--spec none|off|auto`, request field `speculation` |
| `g4.cu` (small) | `Engine::mtp` / `load_mask` (load blk.32), include and dispatch |

## Stage 1: the MTP head as a drafter [M]

Forward pass, `g4 mtpcheck` (MTP block fed the reference's own trunk states; one-layer job), logs `s1/mc2.log`:

| File | Reference | Convention | Logits KLD mean (max) | top-1 |
|---|---|---|---|---|
| 4-bit | llama.cpp s1 (24 rows) | zero row | 1.59e-3 (5.3e-3) | 24/24 |
| 4-bit | FP64 s1 (139 rows) | none | 6.6e-4 (1.1e-2) | 139/139 |
| 4-bit | FP64 s2_512 (511 rows) | zero row | 6.1e-4 (1.3e-2) | 508/511 |
| FP8 | FP64 on the native file (139 rows, `mtp_ref.py`) | none | 1.1e-6 (3.2e-5) | 138/139 |
| FP8 | same | zero row | 8.3e-7 (6.6e-6) | 138/139 |

4-bit intermediates against llama.cpp: enorm / hnorm 1.2e-7 / 9e-8 (row 0 included), eh_proj 6e-4, attn_out 1.6e-2,
l_out 2.4e-2 (q8_1 activations as the trunk; the FFN is the dense 8192-wide one).

The earlier "row 0 differs from llama.cpp" was not a convention difference: the loader's device-to-device copies and
the legacy-stream memsets were still running when the first kernel on the non-blocking stream read the norm weights
(intermittent). Fixed by device synchronisation after the load and the allocations (now also in g4-decode, b4d3271).

Acceptance, `g4 mtpeval` (8 prompts x 256 generated tokens: en / ru code, JSON, facts, prose, one with reasoning;
logs `ev1/q4.log`, `ev1/f8.log`). Greedy: draft == the model's own next token; sampled: sum_x min(p, q) (the lossless
rule's acceptance), top_p 1. Conditional rates (d2 given d1 accepted, d3 given d1 and d2):

| File | T | d1 | d2 \| d1 | d3 \| d1, d2 | tokens / round, 1 / 2 / 3 drafts |
|---|---|---|---|---|---|
| 4-bit | 0 | 0.810 | 0.692 | 0.681 | 1.81 / 2.37 / 2.75 |
| 4-bit | 0.5 | 0.802 | 0.655 | 0.587 | 1.80 / 2.33 / 2.64 |
| FP8 | 0 | 0.820 | 0.713 | 0.684 | 1.82 / 2.41 / 2.81 |
| FP8 | 0.5 | 0.830 | 0.708 | 0.644 | 1.83 / 2.42 / 2.80 |
| FP8 | 1.0 | 0.820 | 0.688 | 0.618 | 1.82 / 2.39 / 2.73 |

Per prompt, d1 greedy (4-bit / FP8): en code 0.91 / 0.91, en JSON 0.96 / 0.96, en essay 0.73 / 0.70, en technical
(reasoning) 0.77 / 0.79, ru Python 0.85 / 0.84, ru C++ 0.90 / 0.93, ru facts 0.78 / 0.80, ru story 0.59 / 0.64.

The two open questions, settled by acceptance against the main model:
- **Zero-hidden first entry** (llama.cpp): no effect (greedy d1 0.8103 without, 0.8093 with; FP8 0.8201 / 0.8211;
  d2 / d3 within 0.4 points either way). Not used: the pair (h_{q-1}, x_q) sits at MTP position q - 1.
- **Chained hidden**: normed (after the shared-head norm, llama.cpp) >= prenorm (SGLang): 4-bit greedy d2 0.692 /
  0.695 (tie), sampled T 0.5 d3 0.587 / 0.579; FP8 greedy d2 0.713 / 0.703, T 0.5 d3 0.644 / 0.627. Default: normed.

Draft cost (graph replay; 50 steps):

| File | step with head | without (catch-up) | trunk step | weight bytes with / without head |
|---|---|---|---|---|
| 4-bit | 1.643 ms | 0.576 ms | 16.05 ms | 264.3 / 79.7 MB |
| FP8 (BF16 MTP head) | 5.159 ms | 1.441 ms | 27.51 ms | 874.1 / 217.5 MB |

The FP8 file stores the MTP head (and embedding) in BF16: 657 MB per draft step. The drafter now builds an FP8 copy
of that head at load (128 x 128 block scales, as the file's own FP8 tensors; `G4_MTP_HEAD_BF16=1` keeps BF16).
Proposals only change; outputs cannot.

## Stage 2: verify rows

### 4-bit file [M]

`g4 vcheck` (log `v1/q4b.log`, `prof/vc2.log`):
- Kept rows' logits memcmp-equal to plain decode steps: 0 of 896 differ.
- Random widths 1..8, random accepted count n <= R, junk tokens in the rejected rows.
- Prompts of 60 / 120 / 2,000 / 2,040 tokens (the last two cross the 2,048 selection boundary inside calls).
- After the replay, GDN S + conv, MLA kv / ik rows and the position are byte-equal to the plain run, and the 8 tail
  plain steps are identical.

`g4 sgen` greedy, 8 prompts x 256 tokens x k = 1 / 2 / 3: 24 / 24 token-identical to plain; online acceptance as
offline (k = 1: 0.815, 1.82 tokens per round). Its tok/s came from a build that still had the spill bug.

Verify cost (`g4 vbench`, exclusive, depth 60, plain 16.09 ms; `prof/vb2.log`):

| R | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| ms | 17.15 | 23.94 | 31.33 | 37.72 |
| × plain | 1.07 | 1.49 | 1.95 | 2.35 |

nsys of the R = 2 pass (`prof/p3.txt`): per-call kernel time against decode (decode in brackets):

| Kernel | R = 2 | decode | extra |
|---|---|---|---|
| expert gate/up `k_ffn_gu_u` | 7.1 ms | (4.0) | +3.1 |
| expert down `k_ffn_dn_u` + `k_ffn_dn_sum_r` | 4.5 + 0.46 ms | (2.8) | +2.2 |
| output projection `k_out_q4_r` | 2.7 ms | (1.7) | +1.0 |
| GatedNorm finishes, router, union (per row, forked) | 1.7 + 0.7 + 0.37 ms | (0.8 + 0.35) | +1.6 |
| projections `k_mv_seg_r` | 3.9 ms | (3.5) | +0.4 |
| head `k_head_r` | 1.54 ms | (1.55) | 0 |

So the expert kernels carry about 5.3 ms of the extra 7.9 ms. They are bound by the integer work per
(row, expert) pair, as on Ornith.

### FP8 file [M]

Identity, `g4 vbench --check` (one 42 GB hold, logs `/data/orinfer-g4s-out/s1/vb_f8c.log`): prompt 60 and prompt 2040
(crosses 2,048), 64 kept rows each, widths 1..8 at random with junk tokens in rejected rows: **0 rows differ, state
after the replay equal, tail steps equal: BIT-IDENTICAL** (bar met).

Cost (depth 60, exclusive, MAXN + clocks; plain step 27.55 ms):

| R | first version (6b8c432) | now (g4_vfx.cuh) |
|---|---|---|
| 1 | 1.490 | **0.997** |
| 2 | 1.850 | **1.206** |
| 3 | 2.508 | **1.532** |
| 4 | 2.894 | **1.745** |
| 5 | 4.348 | 2.630 |
| 6 | 4.730 | 2.892 |
| 7 | 5.454 | 3.252 |
| 8 | 5.756 | 3.408 |

What changed (nsys of the first version: expert gate/up 378 us and down 388 us per call against 230 / 121 us in decode,
projections 302 against 188, head 4.7 ms against 3.7): the block functions were dispatched on the token count and the
format at run time inside the kernels (135-168 registers, one block per SM). `g4_vfx.cuh` has the token count as a
template parameter (widths above 4 are launches of <= 4 tokens), the routed format fixed (FP8 banks, BF16 shared expert
first), the experts of each chunk of <= 4 rows as their own union, gate/up writing [row][entry][FF] so the down needs no
gather, the slot sum walking each row's slots through `ent[row][slot]`, and a BF16 block for 3-4 tokens with one weight
load (two mma groups per weight fragment, `mv_block_bf16_x2`: shared expert, BF16 projection segments, dense FFN, head).
`build/g4/vfxbench` (synthetic banks, no model) checks every kernel bit for bit against R decode calls (0 differ,
R = 1..8) and times them: MoE 1.02 / 1.52 / 2.10 / 2.55x one decode call for R = 1..4 (union 9 / 14 / 19 / 23 entries
with 3 experts shared between neighbours), output projection 1.00 / 1.03 / 1.05 / 1.10, head 1.00 / 1.00 / 1.25 / 1.20.

MTP head FP8 copy (built at load, 328 MB; `mtpeval --both-heads`, 8 prompts x 256 greedy tokens, log `s1/me_f8.log`):
draft step **3.33 ms (FP8 copy) against 5.17 ms (BF16 head)**; tokens per round for 1 / 2 / 3 drafts 1.819 / 2.405 /
2.806 with the copy, 1.820 / 2.405 / 2.806 with the BF16 head (acceptance unchanged).

Expected gain from these numbers [I]: (verify(k+1) + k draft) / tokens per round = 0.729 / 0.736 / 0.750 of a plain
step per token for k = 1 / 2 / 3, i.e. about 1.37x.

## Stage 3: loop + deterministic gate [M]

Screened head (FP8, merged from g4-decode eb841ae) inside the verify rows: `vbench --head-mode 1 --check` (log
`s1/vbh1.log`): BIT-IDENTICAL on both cases; plain step 25.86 ms, verify 0.995 / 1.218 / 1.530 / 1.764x.

Cost tables (`g4_spec_costs.h`, from `vbench --depths 60,2048,8192,30000`, logs `s1/vd_q4.log`, `s1/vd_f8.log`):

| ms | 4-bit 60 / 2k / 8k / 30k | FP8 (screened head) 60 / 2k / 8k / 30k |
|---|---|---|
| plain | 16.08 / 16.35 / 16.49 / 16.83 | 25.84 / 26.14 / 26.29 / 26.61 |
| draft | 1.65 / 1.67 / 1.70 / 1.75 | 3.33 / 3.35 / 3.38 / 3.43 |
| verify R=2 | 24.13 / 24.97 / 24.92 / 25.81 | 31.58 / 32.50 / 32.36 / 33.35 |
| verify R=3 | 31.72 / 32.45 / 32.80 / 33.49 | 40.17 / 40.43 / 41.49 / 41.62 |
| verify R=4 | 38.04 / 39.04 / 39.79 / 40.71 | 45.52 / 46.30 / 48.04 / 48.08 |

The table in the header adds what the loop pays on top (sgen: per-draft cost with the MTP catch-up rows 1.92 / 3.75 ms,
host time per round 0.6 / 0.7 ms). The gate's prior for deeper drafts follows the request's own first-draft rate
(before that fix a request that ran k = 1 never learned that k = 2 pays: FP8 greedy 48.96 -> 49.42 tok/s).

`sgen` with the gate (`--k -1`), 8 prompts x 256 tokens (code / JSON / prose / reasoning in English and Russian),
seed 7, top-p 1, FP8 with the screened head; logs `s1/sw_{f8,q4}_{t0,t05,t1}.log`. Plain / speculative tok/s:

| task | FP8 T=0 | FP8 T=0.5 | FP8 T=1 | Q4 T=0 | Q4 T=0.5 | Q4 T=1 |
|---|---|---|---|---|---|---|
| en_code | 38.6 / 49.5 | 37.1 / 46.3 | 37.1 / 46.8 | 61.8 / 69.2 | 58.6 / 61.4 | 58.5 / 62.9 |
| en_json | 38.6 / 55.6 | 37.1 / 49.5 | 37.0 / 51.5 | 61.8 / 74.5 | 58.7 / 67.0 | 58.6 / 66.5 |
| en_prose | 38.6 / 46.1 | 37.1 / 42.8 | 37.1 / 42.6 | 61.8 / 64.4 | 58.8 / 57.9 | 58.6 / 57.0 |
| en_tech.think | 38.6 / 47.8 | 37.2 / 46.8 | 37.1 / 44.5 | 61.8 / 65.4 | 58.8 / 56.8 | 58.6 / 57.4 |
| ru_code | 38.6 / 49.0 | 37.2 / 45.9 | 37.2 / 45.6 | 61.8 / 67.6 | 58.7 / 59.3 | 58.6 / 58.7 |
| ru_cpp | 38.6 / 54.3 | 37.2 / 48.5 | 37.1 / 49.5 | 61.8 / 69.5 | 58.7 / 62.6 | 58.5 / 65.2 |
| ru_facts | 38.6 / 49.9 | 37.2 / 47.8 | 37.1 / 45.3 | 61.8 / 66.2 | 58.7 / 59.5 | 58.6 / 58.2 |
| ru_prose | 38.6 / 45.0 | 37.2 / 40.8 | 37.1 / 41.5 | 61.8 / 58.5 | 58.6 / 54.8 | 58.4 / 55.4 |

| total | FP8 | 4-bit |
|---|---|---|
| T = 0 | 38.63 -> **49.42 (1.28x)** | 61.81 -> 66.63 (1.08x) |
| T = 0.5 | 37.16 -> **45.88 (1.23x)** | 58.71 -> 59.71 (1.02x) |
| T = 1.0 | 37.09 -> **45.67 (1.23x)** | 58.56 -> 59.92 (1.02x) |

- Greedy identity: 8 of 8 identical on both files (and k = 1 / 2 fixed: identical). Same seed, same text: 8 of 8 at
  T = 0.5 and 1.0 on both files (two speculative runs per prompt).
- 4-bit loses on prose with these tables (ru_prose 61.8 -> 58.5): the loop's real per-round cost was above the vbench
  numbers; the header now carries the loop costs, so the gate backs off there (not re-measured with sgen; the bundle
  benchmark below runs with it).
- Sampled plain decode pays the host sampler (~0.85 ms per token on 4-bit: 61.8 greedy vs 58.7 sampled).
- Not written: a statistical test of the lossless rule (chi-square of sampled tokens, plain vs speculative).

## Stage 4: server and bundles [M]

`g4_full MODEL serve --spec auto|off` loads the MTP block; request field `speculation` ("auto" | "off"); done event
`spec` -> HTTP `timings.speculation`. The decode loop of a request uses the screened head on the FP8 file
(`head_k_for`: K = 1 greedy, top_k or 1024 sampled; full head for bias / penalties; prompt logits and checkpoints
always from the full head; engine and verify graphs kept per head mode, switching is a pointer swap). `--head-screen 0`
turns it off.

Bundles (`/data/orinfer-g4s-out/bundles/`, README in each): **006cc9f-q4** (port 8101, declare 28 GB) and
**006cc9f-fp8** (port 8102, declare 44 GB), engine 006cc9f + gigachat4-serve 4183db5, default "auto".
Through the server (`bench_client.py`: 5 tasks x T = 0 / 0.5 / 1 x off / auto, 256 tokens, top_p 0.95 top_k 40 when
sampled, seed 11; greedy off == auto text on every task, same-seed auto runs identical: 0 mismatches):

### 006cc9f-fp8/bench.json  mismatches 0
| task | T=0.0 off / auto | T=0.5 off / auto | T=1.0 off / auto |
|---|---|---|---|
| en_code | 38.0 / 48.5 | 38.0 / 45.9 | 38.0 / 48.2 |
| en_json | 38.6 / 50.6 | 38.0 / 49.0 | 38.0 / 50.0 |
| en_prose | 38.6 / 44.3 | 38.0 / 45.5 | 38.0 / 43.9 |
| ru_prose | 38.6 / 47.6 | 38.0 / 47.5 | 38.0 / 47.2 |
| ru_code | 38.6 / 48.3 | 38.0 / 48.8 | 38.0 / 48.2 |
| all | 38.5 / 47.8 (1.24x) | 38.0 / 47.3 (1.24x) | 38.0 / 47.4 (1.25x) |
### 006cc9f-q4/bench.json  mismatches 0
| task | T=0.0 off / auto | T=0.5 off / auto | T=1.0 off / auto |
|---|---|---|---|
| en_code | 61.7 / 65.4 | 60.3 / 61.0 | 60.3 / 62.7 |
| en_json | 61.7 / 65.5 | 60.3 / 65.6 | 60.3 / 60.2 |
| en_prose | 61.8 / 62.8 | 60.4 / 61.5 | 60.3 / 59.7 |
| ru_prose | 61.8 / 63.5 | 60.3 / 60.6 | 60.3 / 61.0 |
| ru_code | 61.8 / 62.6 | 60.3 / 60.9 | 60.3 / 61.1 |
| all | 61.7 / 64.0 (1.04x) | 60.3 / 61.9 (1.03x) | 60.3 / 60.9 (1.01x) |

## Next (old, in this order, state at 617c4db)

1. 4-bit extra rows (owner's item 5): the 4-bit verify costs 1.07 / 1.50 / 1.97 / 2.37x for R = 1..4 and the loop pays
   only 1.01-1.04x through the server. Exact route: the activation-only part of the Q4_K offset term once per row; the
   integer partial sums on the int8 tensor-core instruction (mma.m16n8k32.s8, s32 accumulators: check the width bound
   for K = 2560 / 768 sub-blocks) with decode's float epilogue unchanged; vcheck after each change. Target: an extra
   row <= 0.25 of a plain step; if the exact route cannot reach it, report and stop (changing decode arithmetic is the
   owner's call).
2. GPU sampling for T > 0 (host sampler costs ~0.85 ms per token on 4-bit: 61.8 greedy vs 58.7-60.3 sampled).
3. A statistical test of the lossless rule (chi-square of sampled first tokens, plain vs speculative, many seeds).
4. Chunked MTP prompt catch-up (lazy, 8 pairs per pass: ~2-3 s at 30k [I]); block drafter (dflash_draft) later.
5. Port to g4-decode: the head-mode graph cache in g4.cu and the serve wiring (`head_k_for`) live only on g4-spec.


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
| story | 0.5 | 37 | 10.5 | 12 | 0.573 | 0.395 | 0.431 (8,295 drafts) |
| story | 1.0 | 336 | 25.8 | 41 | 0.969 | 0.471 | 0.452 (8,038) |
| capital | 0.5 | 103 | 23.3 | 27 | 0.669 | 0.396 | 0.209 (8,448) |
| capital | 1.0 | 1,070 | 88.3 | 71 | 0.080 | 0.285 | 0.296 (8,120) |
| fruit | 0.5 | 82 | 14.1 | 12 | 0.294 | 0.118 | 0.810 (6,050) |
| fruit | 1.0 | 1,555 | 58.8 | 54 | 0.304 | 0.059 | 0.587 (6,943) |

All pass; acceptance 0.21-0.81, so rejected and accepted drafts are both exercised. Power at this size [I]: 3,000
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

## Cheap draft head (vocabulary subset) [M] — measured, does not pay, left off (opt-in)

`--dh-rank FILE [--dh-n 65536]` (engine and server): the MTP head computes only the N most probable rows (4-bit file:
those Q4_K rows gathered; FP8 file: an FP8 copy of those BF16 rows) and scatters them into a -inf filled logits buffer;
proposals only. Rank file `/data/orinfer-g4s-out/vocab/soft_rank.i32` (`g4 vocabstat`: the Q4_K_M trunk sampling at
T = 1 from 12 held-out prompts x 2 seeds x 600 tokens, 14,012 positions, ids by summed softmax mass; coverage of the
first 32,768 / 65,536 ids 0.9997 / 0.9999 in sample). `g4 mtpeval --dh-compare` (exclusive, the 8 task prompts x 256
tokens, logs `/data/orinfer-g4s-out/vocab/dh_{q4,f8}.log`), tokens per round for k = 1 / 2 / 3:

| file | head | draft step | greedy | T = 1 |
|---|---|---|---|---|
| Q4_K_M | Q4_K, all rows | 1.645 ms | 1.810 / 2.371 / 2.753 | 1.800 / 2.322 / 2.618 |
| Q4_K_M | Q4_K, 65,536 rows | 1.137 ms | 1.775 / 2.294 / 2.632 | 1.763 / 2.240 / 2.502 |
| FP8 | FP8 copy, all rows | 3.320 ms | 1.819 / 2.405 / 2.806 | 1.820 / 2.385 / 2.734 |
| FP8 | FP8 copy, 65,536 rows | 2.448 ms | 1.777 / 2.306 / 2.647 | 1.785 / 2.306 / 2.617 |

With the gate's cost tables (tokens per round / (k x draft-in-loop + verify(k + 1))) the subset head changes the best
expected rate by -0.4 % to +0.6 % [I] on both files: the draft step is a small part of a round here (verify 24-41 ms),
and the subset loses 2-6 % of tokens per round. Not enabled in the bundles.

## 4-bit extra verify rows: lens and bound (2026-11-27) — bar missed, stopped as instructed

Bar: an extra verify row on the 4-bit file at <= 0.25-0.3 of a plain step, exactly (identity tests byte for byte).
Now: 1.07 / 1.49 / 1.95 / 2.35x for R = 1..4 (`prof/vb2.log`), i.e. +0.42-0.46 of a step per extra row.

Lens [M] (`cuobjdump --dump-resource-usage build/g4/g4_full.o`): the 4-bit verify kernels take the row count at run
time (the FP8 path was fixed by making it a template parameter):

| kernel | registers | stack bytes | note |
|---|---|---|---|
| `k_ffn_gu_u<FQ4K>` (gate/up over the union) | 115 | 0 | `__launch_bounds__(.., 1)`, runtime R |
| `k_ffn_dn_u<FQ4K, 768>` / `<FQ6K, 768>` | 74 / 64 | 32 / 64 | runtime R, stack frame |
| `k_ffn_dn_u<FQ4K, 8192>` / `<FQ6K, 8192>` (dense layer) | 168 / 128 | 32 / 64 | |
| `k_out_q4_r<.., R = 1..4>` | 60 / 82 / 100 / 128 | 16 | R templated already |
| `k_mv_seg_r` | 127 | 0 | runtime R |

Bound [I] (arithmetic from measured numbers): at R = 2 the expert kernels cost 7.1 + 4.5 + 0.46 = 12.06 ms against
6.8 ms in decode (1.77x), while the expert union of two neighbouring rows is 14 entries against 9 (1.56x, vfxbench
routing). Even with gate/up and down exactly at the union-bytes bound (what the template-R rewrite reached on FP8:
MoE 1.52x), the expert part of an extra row is 6.8 x 0.56 = 3.8 ms = 0.24 of a step, and the other extra work measured
by nsys (output projection +1.0 ms, per-row GatedNorm finishes / router / union +1.6 ms, projections +0.4 ms) adds
another 0.19: an extra row at about 0.40-0.43 of a step, not 0.25-0.3. Int8 tensor-core partial sums and per-row offset
sums only cut instructions, which cannot take the expert part below the union-bytes floor. Reaching 0.25-0.3 would
need fewer bytes per extra row (a different expert format or routing), which changes decode arithmetic: owner's call.
Not done: the template-R rewrite of `k_ffn_gu_u` / `k_ffn_dn_u` (expected [I]: R = 2 from 1.49 to ~1.40x).

## Stage 4 update: bundles bf5d282-q4 (8101) / bf5d282-fp8 (8102), GPU sampling [M]

`/data/orinfer-g4s-out/bundles/bf5d282-{q4,fp8}` supersede 006cc9f-* on the same ports (old bundles kept). Through the
server (bench_client.py, 5 tasks x 256 tokens, exclusive; harmonic total over tasks), plain -> speculative:

| file | T = 0 | T = 0.5 | T = 1 |
|---|---|---|---|
| Q4_K_M | 61.7 -> 64.4 (1.04x) | 61.2 -> 64.0 (1.04x) | 61.2 -> 63.7 (1.04x) |
| FP8 | 38.5 -> 47.8 (1.24x) | 38.4 -> 48.4 (1.26x) | 38.4 -> 48.1 (1.25x) |

Before (006cc9f, host sampler): Q4 T = 0.5 / 1 60.3 -> 61.9 / 60.9, FP8 T = 1 38.0 -> 47.4. Mismatches 0. Check mode of the
GPU sampler (30 seeds x 24 tokens, penalties, top_p 0.95, off / k3): Q4 2,000 lists, FP8 1,500 lists, 0 differ.
First-draft catch-up at a 30,000-token prompt (`tools/catchup.py`, 16 greedy tokens, prompt reused from its checkpoint):
Q4 ~8.7 s, FP8 ~17.4 s (16 tokens in 17.8 s against 0.4 s) — the MTP cache is filled position by position on the first
speculative round. This is the largest open cost for long prompts (Ornith, which catches up through the chunk path:
~0.9 s).

## MTP prompt catch-up through the chunk path (2026-11-27) [M]

`Spec::sync_mtp`: with more than VR_MAX pending MTP pairs (a prompt), all but the last VR_MAX - 1 go through the
chunk path in passes of up to 2,048 rows (`Spec::mtp_chunk`): inputs `k_mtp_in_rows` (f16 [GN_enorm(e) ; GN_hnorm(h)]),
eh_proj as a prefill GEMM (K = 5,120 added to `pfg::gemm_any`), GatedNorm(attn_norm), then only the MTP block's
MLA cache rows (`pf4::pf_mla_cache_rows`: projection GEMMs + `k_pf_mla_glue1`). A catch-up row leaves nothing
behind but its kv / indexer-key rows, so attention, FFN and the rest of the layer are skipped. The last VR_MAX - 1
pairs and the draft pair still run through the row pass. `G4_MTP_NOCHUNK=1` restores row passes only.

First-draft catch-up at a 30,000-token prompt (`tools/catchup.py`, exclusive): Q4 8.7 s -> **0.19 s**, FP8 17.4 s ->
**0.13 s**. sgen, 8 prompts x 256 tokens, seed 7 (logs `/data/orinfer-g4s-out/cu/`):

| run | accept, chunk path | accept, G4_MTP_NOCHUNK=1 |
|---|---|---|
| Q4 T = 0, gate / k1 | 0.823 / 0.818 | 0.819 / 0.815 |
| FP8 T = 0, gate (head mode 1) | 0.755 | 0.755 |

Greedy identity 8 / 8 on both files (gate and k1); same seed, same text at T = 0.5: 8 / 8 on both files.

## Stage 4 update: bundles 1ab7680-q4 (8101) / 1ab7680-fp8 (8102), chunk-path catch-up [M]

`/data/orinfer-g4s-out/bundles/1ab7680-{q4,fp8}` supersede bf5d282-* on the same ports (old bundles kept); built by
`tools/g4/bundle_job.sh`. Through the server (bench_client.py, 5 tasks x 256 tokens, exclusive), plain -> speculative:

| file | T = 0 | T = 0.5 | T = 1 | catch-up at 30k |
|---|---|---|---|---|
| Q4_K_M | 61.5 -> 64.3 (1.05x) | 61.1 -> 64.6 (1.06x) | 61.1 -> 64.2 (1.05x) | 8.7 s -> 0.19 s |
| FP8 | 38.4 -> 47.8 (1.25x) | 38.4 -> 48.6 (1.27x) | 38.4 -> 48.3 (1.26x) | 17.4 s -> 0.13 s |

Mismatches 0 (greedy off == auto, same-seed auto runs identical); GPU sampler check mode PASSED on both files.

## Next (2026-11-27 ~23:20)

1. 4-bit extra rows: template-R rewrite of `k_ffn_gu_u` / `k_ffn_dn_u` (expected R = 2 from 1.49 to ~1.40x [I]); the
   0.25-0.3 bar needs fewer bytes per extra row (owner's decision, see the bound above).
2. Port to g4-decode: the head-mode graph cache in g4.cu and the serve wiring (`head_k_for`) live only on g4-spec.
3. Full-model distribution check on the FP8 file (done on Q4_K_M; the rule is file-independent).

## DFlash2 drafter port (started 2026-11-28; design in `DFLASH2.md`)

The publisher's drafter is a separate five-layer block-diffusion model (1.26 GB BF16 in
`/data/models/gigachat4-fp8/dflash_draft/`), not the target's MTP block: `fc` fuses the target hiddens of layers
1/8/15/22/29, five MLA layers with a dense SwiGLU FFN, GatedNorm, a two-tap local convolution (kernel 2, group 16)
around the attention and the FFN, a block of eight positions `[anchor, MASK x7]`, and a top-16 candidate selector
with a predecessor/successor path walk. [M] for everything below, all checked in `g4 dfunit`/`dfcheck`/`dfsel`.

| piece | commit | check |
|---|---|---|
| tensor map, algorithm, port plan (`DFLASH2.md`) | 597397c | every shape against the config |
| safetensors loader, `g4 dfcheck` | 58b6ad7 | 165/165 tensors, 1.265 GB, every byte used |
| selector | b8d942d | same path and score as an exhaustive walk |
| GEMM, GatedNorm (2560/1536/512), conv | f1448bf | 2.8e-7 / 1.3e-7 / 2.5e-8 |
| absorbed block attention | 02e224f | 1.9e-7, needs the transposed k-half |
| split+rope, cache write, gate/silu, head | f0e5aa7 | rope invariants; head 4.7e-8 |
| device arena | b3a7fa5 | 1.319 GB |
| five-layer block, `g4 dfblock` | bdab912 | finite, 42.8 ms |
| matmuls through `pfg::dense` | 4665c9b | 20.1 ms (106 vs 32 GB/s) |
| attention reads vectorised (bf16, not f16) | c406afc | **12.95 ms**, 1.9e-7 |
| encoder input (`fc` in five K = 2560 blocks) | 602141e | 13.02 ms |
| cache injection (encoder half) | 4e38d93 | 16 rows, 0 non-finite |
| tap hook in `enqueue_token` (inert) | 1c4cb0f | off by default, decode unchanged |

Not done: the tap wiring into `df_encoder_cache`, the target's embeddings/head in `dfblock`, the `DraftSource` in
`g4_spec.cuh`, and the acceptance/speed measurement against the MTP head. `DFLASH2.md` ends with the exact call
sequence for all four.

Update (late 2026-11-28): the chain now runs end-to-end on real weights. `g4 dfblock --model <gguf>` gathers the
block's rows from `token_embd` (must be BF16 - the FP8 file is), runs the five layers, the target's head with the
softcap, the selector gate and `df_drafts`, and prints a path:
`chain on real weights (anchor 9906, empty cache): score 66.598, drafts 1292 1200 28778 3 403 19 22826`
(commits 602141e..bd89a04; the block is 13.0 ms). The drafts are meaningless until the cache is filled: the tap hook
(1c4cb0f) plus `df_encoder_cache` (4e38d93) are in place, and the missing line is one call after a prompt run -
`eng.df_tap = true` with `eng.df_taps = df_dev_alloc(5*E*4)`, then the five rows of the last prompt position *are*
the encoder input (the 5 x 2560 concatenation the `fc` expects), so
`df_encoder_cache(d, cache, 1, pos, eng.df_taps, ...)` fills one position and the drafts become real for that
anchor. Tapping the whole prompt needs the same five copies in the prefill chunk path.
