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

## Next (in this order)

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

