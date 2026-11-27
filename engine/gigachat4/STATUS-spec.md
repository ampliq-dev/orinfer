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

## Stage 3/4 code present, not yet measured

- `Spec::generate`: MTP draft (catch-up rows + draft row in one `MtpRows` pass, greedy chain on the device), verify,
  greedy accept or the lossless rule (host; target = `g4fe::Sampler`'s distribution: top-k / 1024 cap, T, min_p,
  top_p, penalties), commit, MTP state bookkeeping (`hall` = trunk hiddens by position, `mtp_n`).
- `Gate`: deterministic, cost table x acceptance prior + per-request counts, back-off 8..256 plain steps with probes.
- `g4_spec_costs.h`: **provisional** values (estimates). Replace them with vbench measurements.
- Server: `g4_full MODEL serve --spec auto|off` loads the MTP block; request field `speculation`; done event `spec`
  holds the statistics. The HTTP server in `/data/orinfer-gserve` already forwards both.
- The MTP prompt catch-up runs lazily at the first draft, 8 pairs per pass (no chunked form yet: about 2–3 s at 30k
  [I]).

## Next (in this order)

1. **FP8 identity + cost + MTP-head copy, one 42 GB hold** (build at a clean tree first):
   - `GPU_RUN_GB=42 gpu-run bench bash -c 'B=build/g4/g4_full; F8=/data/models/gigachat4-fp8-gguf/GigaChat4-37B-A4B-FP8-native.gguf; $B vbench --model $F8 --mtp --check --check-tokens /data/orinfer-giga-ref/s5/tokens.i32 --check-n0 2040 --prompt-file /data/orinfer-g4s-out/prompts/en_code.txt --n 64 --rmax 8 --reps 1 --iters 10'`
     (jetson_clocks first). It prints vcheck RESULT lines, then the plain / verify R = 1..8 / draft-step ms.
   - Then, in another hold:
     `$B mtpeval --model $F8 --prompts $(cat /data/orinfer-g4s-out/ev1/prompts.lst) --n 256 --temps 0 --both-heads --ctx 4096`
     (acceptance with the FP8 head copy against the BF16 head).
   - If vcheck mismatches: the likely place is `blk_nt` for BF16 with NT 3–4 (pairs gathered) or the union kernels.
     Compare stage by stage.
2. Same vbench at depths 2k / 8k / 30k on both files (`--prompt-file /data/orinfer-g4a-out/pf/long_big.txt --raw --n0 8192`, ctx follows).
   Put the numbers into `g4_spec_costs.h` (plain, draft, ver[R]).
3. `sgen --k -1,1,2` on both files: greedy identity (expect all identical) and tok/s with the gate. Then
   `--temp 0.5` / `1.0`. A statistical unbiasedness test (χ² of sampled tokens, plain vs spec) is not written.
4. 4-bit expert kernels: offset sums once per row, then int8 mma for the integer partial sums with decode's float
   epilogue. Target: an extra row <= 0.25 of a plain step. Re-run vcheck after each change.
5. Server bundles (8101 4-bit, 8102 FP8) with `--spec auto`; task-set benchmarks; chunked MTP prompt catch-up;
   lookup drafting; stage 5 (block-diffusion drafter).
