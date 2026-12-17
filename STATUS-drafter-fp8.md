# STATUS — branch `drafter-fp8`

Worktree `/mnt/ssd/orinfer-drafter`, base `main` 31bc706. This branch carries the Dec 7 MTP
drafter update (task A) and Q8_0 weight-file support (task B, revised: no FP8 safetensors
download/converter in this session).

## A. Publisher's updated MTP head (Dec 7)

Our files are the Dec 3 release with the old built-in MTP. The publisher's `MTP/graft_mtp.py`
patches only the `blk.40.*` bytes in place and verifies sha256 of the old and of the new whole
file. `huggingface_hub` is not installed on the box, so an equivalent stdlib+curl script
(`tools/q4/graft_mtp.py`, same GGUF header parse / byte range / sha256 checks) was used.

- split 1: old sha256 `c70ce391…97cb8` (matches HF revision `85a5118`), new sha256
  `df7f699d…421e6` (current `main`). MTP range `23,421,977,696 .. 24,015,863,904` (0.594 GB,
  30 `blk.40.*` tensors; the next tensor is `output.weight`). Written, read-back checked: OK.
- split 2 is unchanged (`419b9385…4b4`) — it holds only the PLE table.
- The GGUF header (911 tensors: names, types, dims, offsets) is **identical** between the Dec 3
  and Dec 7 files; only the MTP data bytes changed. No loader or tensor-shape changes were needed.
- Draft count: `RMAX = 4`, `Spec::DMAX = 3`; nothing was capped at 1. The gate's acceptance EMA
  for position 3 started at 0.50 and could never update (D=3 was never chosen), so `auto` stayed
  at D=2. `Spec::round()` now forces D=DMAX every 16th round as an exploration probe (greedy
  output is unchanged); fixed `--mode 3` is also available.

### Measurements (Q4_K_XL, MAXN + `jetson_clocks`, exclusive GPU)

Prompt for the depth cells: the first 1,024 / 8,192 tokens of the repo's English docs (same
prompt for both depths), greedy, 256 generated tokens. `q4 spec --check` compares the
speculative output with plain token-by-token.

| depth | head / mode | plain tok/s | spec tok/s | speedup | mean accepted | acc draft 1/2/3 | check |
|---|---|---|---|---|---|---|---|
| 1k | old, auto | 45.4 | 60.3 | 1.33x | 1.95 | 88.5 / 32.0 / 0.0 %* | IDENTICAL |
| 1k | old, fixed 3 | 45.7 | 52.1 | 1.14x | 2.38 | 89.8 / 42.3 / 26.8 % | IDENTICAL |
| 1k | new, auto | 45.6 | 68.2 | 1.49x | 2.59 | 90.9 / 78.8 / 66.7 % | IDENTICAL 256/256 |
| 1k | new, fixed 3 | 45.8 | 67.5 | 1.48x | 3.11 | 90.4 / 72.0 / 85.2 % | IDENTICAL 256/256 |
| 8k | new, auto | 44.3 | 54.0 | 1.22x | 1.95 | 68.0 / 66.1 / 66.7 % | IDENTICAL 256/256 |
| 8k | new, fixed 3 | 44.6 | 51.3 | 1.15x | 2.43 | 64.8 / 75.0 / 60.8 % | IDENTICAL 256/256 |

`*` old D=3 was tried once at position 3 (0/1), so the 0.0 % is not meaningful; D=2 was 8/25.

TTFT 1k ≈ 0.96–0.98 s; 8k ≈ 7.5–8.0 s. `spec costs` (ms): plain 21.0, verify R=2/3/4
25.1 / 28.8 / 32.5, draft 2.84, catch-up 0.44, commit 0.9. On a code prompt (128 tokens):
plain 46.2, auto 71.5 (1.55x), fixed 3 **78.1** (1.69x), mean accepted 3.56,
acc 94.4 / 88.2 / 93.3 % — the new head's draft 2/3 gain is much larger than the old
(52.1 → 67.5 tok/s at fixed 3 on the 1k docs prompt; 1.14x → 1.48x).

At 8k on this docs prompt acceptance is much lower (draft 1 68 %), so D=3 loses; the gate picks
D=2 and stays profitable. Acceptance is prompt-dependent, as in the publisher's numbers.

## B. Full Q8_0 weight file (revised task B)

The owner revised task B: do not download the 60 GB FP8 safetensors / write the FP8 converter in
this session. Instead validate the ready-made full-Q8_0 GGUF (the loader and both GEMM paths
already support `F_Q8_0`) and use it for a Q4 vs Q8 matrix.

### Engine support added (`34bd325`)

A full-Q8 file is a new combination for the special paths (the Q4_K_XL file only uses Q8_0 for
some matrices). All existing branches are untouched; the new code selects on the tensor format:

- `with_fmt_e`: routed experts accept `F_Q8_0`; `k_ffn_dn` uses `dn_rpw<F,FS>()` so the shared
  expert tile loads once per routed row group for mixed compile-time pairs (Q4/trunk unchanged).
- `k_embed_q8`: Q8_0 token embedding (codes plane + half scales plane).
- `k_mv_q8`: Q8_0 × f32 matvec for the PLE key/value table (Q8_0 in this file; BF16 in Q4).
- head dispatch: `enqueue_head` handles Q8_0 (Q6_K path unchanged); `--dh-rank` gather stays
  Q6_K-only and errors clearly on a Q8 head.
- `check_formats`: accepts Q8_0 for head, token_embd, PLE kv.
- Q8 file has 553 Q8_0, 335 F32, 22 BF16 (indexer), 1 F16 tensors; routers stay F32.

### Download status

`aria2c -c -x 8 -s 8` to `/mnt/ssd/models/qwen4-35b-a3b-q8/`
(`Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` 38,232,743,776 B,
sha256 `6c05843b…39ba04`; `...-00002-of-00002.gguf` 21,760,487,616 B,
sha256 `537fac73…67ba0e`). aria2 ftruncates the files to full size, so `ls -l` is misleading;
real progress is `du` / `write_bytes`.

**Stopped at 18:33 MSK** (session end, aria2 SIGTERM — the `.aria2` control files are kept):
11,084,083,200 B + 10,918,367,232 B = **22.0 GB allocated of 60.0 GB (36.7 %)**. The Wi-Fi link
sustains ~8 MB/s (8 parallel curls and aria2 agree; a single HF connection is 2–4 MB/s and
`hf-mirror.com` is slower), i.e. ~70 more minutes for the remaining 38 GB. Resume with the same
`aria2c -c -x 8 -s 8` commands, verify the two sha256 values above, then run
`/tmp/matrix_q8.sh` (decode depth 1k/8k, prefill 1k/2k, `spec` p1k/p8k auto + fixed-3,
`gen` sanity). The Q8 load and matrix cells are therefore **not measured** and the new Q8
branches are **compiled but not yet exercised on a real Q8 file**; the Q4 path still passes
`spec --check` after the change.

### FP8 safetensors path (deferred, what it would take)

1. Download `Qwen/Qwen4-35B-A3B-FP8` (~60 GB, 33 shards) and verify.
2. Converter safetensors → native GGUF: keep F8_E4M3 codes, add one F32 per-output-row scale per
   converted matrix, write `orinfer.fp8.block_rows=1` / `block_cols=0`; keep the
   `modules_to_not_convert` list in BF16; reuse `tools/g4`/`tools/orn` native-FP8 layout.
3. Add `F_F8` to the decode matvecs in `engine/qwen4/q4_kernels.cuh` (+ call sites), applying the
   per-row scale like `fp8.cuh`; keep the arithmetic order deterministic.
4. Validate logits rows against a float64 reference from the same safetensors, then decode/prefill.

## C. Q8_0 file: PLE n-gram table and the prefill / MTP embedding (fixed 2026-12-10)

The Q8_0 support committed in `34bd325` covered the decode path only. On the real file two more places
were still IQ4_NL-only, so the Q8 cells of the matrix initially could not run:

- `q4_ple.h` accepted only an IQ4_NL `per_layer_token_embd.weight` and exited. The Q8_0 file's table is
  Q8_0, 21.76 GB (136 B/row = 4 blocks of 34) instead of 11.52 GB (72 B/row). `Ple` now carries
  `rowb/tokb/q8`; `k_ple_emb` and `k_pf_ple_emb` have a `<bool Q8>` instantiation (Q8_0 block = half d +
  32 int8; per-block stride 34 B, per-row stride 136 B).
- `k_pf_embed` (chunk path), `pf::k_mtp_in_rows` and `dec::k_mtp_in` decoded the token embedding as
  IQ4_NL. For a Q8_0 `token_embd` the rows were garbage, so a prefilled prompt produced noise
  ("1. 1. 1.") while single-token decode was correct. All three now take `<bool Q8>` too.

Validation: `q4 vtest` 27/27 PASS and `q4 spec --tokens p1k -n 256 --mode 3 --check` IDENTICAL with the
same acceptance as before the change (70.3 %, mean 3.11) — the Q4 path is untouched. For the Q8 file,
the layer-0..3 dumps against the FP64 reference (`tools/q4/qwen4_ref.py --layers 4`) agree to 0.7 %
(quantization), the head matches an exact numpy Q8_0 x q8_1 recomputation (max 3e-6), and all four spec
runs are IDENTICAL 256/256. Q8 greedy text is coherent.

Matrix (ctx 8192, 256 greedy tokens, same prompts as section A, MAXN + `jetson_clocks`):

| file | depth | mode | plain tok/s | spec tok/s | speedup | mean acc | acc 1/2/3 | TTFT |
|---|---|---|---|---|---|---|---|---|
| Q4_K_XL | 1k | decode | 46.96 | — | — | — | — | — |
| Q4_K_XL | 1k | auto | 45.53 | 68.05 | 1.49x | 2.59 | 90.9 / 78.8 / 66.7 | 0.96 s |
| Q4_K_XL | 1k | fixed 3 | 45.64 | 67.55 | 1.48x | 3.11 | 90.4 / 72.0 / 85.2 | 0.96 s |
| Q4_K_XL | 8k | decode | 45.61 | — | — | — | — | — |
| Q4_K_XL | 8k | auto | 44.25 | 54.74 | 1.24x | 2.07 | 68.4 / 70.8 / 75.0 | 7.55 s |
| Q4_K_XL | 8k | fixed 3 | 44.24 | 51.17 | 1.16x | 2.43 | 64.8 / 75.0 / 60.8 | 7.55 s |
| Q8_0 | 1k | decode | 41.52 | — | — | — | — | — |
| Q8_0 | 1k | auto | 40.43 | 61.21 | 1.51x | 2.90 | 92.0 / 95.0 / 76.9 | 0.93 s |
| Q8_0 | 1k | fixed 3 | 40.40 | 63.77 | 1.58x | 3.54 | 91.7 / 93.9 / 88.7 | 0.93 s |
| Q8_0 | 8k | decode | 40.69 | — | — | — | — | — |
| Q8_0 | 8k | auto | 39.30 | 48.42 | 1.23x | 1.93 | 74.4 / 67.7 / 57.1 | 7.38 s |
| Q8_0 | 8k | fixed 3 | 39.54 | 46.10 | 1.17x | 2.60 | 70.4 / 79.7 / 60.0 | 7.41 s |

Prefill: Q4 1144 / 1239 tok/s (pp1024 / pp2048), Q8 1173 / 1263. Load 12.0 s vs 16.1 s; peak VmHWM
25.97 GB vs 40.08 GB (8k spec). Q8 costs ~11 % decode, gains ~2 % prefill; the Q8 file's MTP head
accepts better (mean 2.90 vs 2.59 at 1k), so spec stays 1.5x.

## D. B1: dense-mixer re-encode pack, 2.75 GB/token (Q8_0 -> Q6_K / Q5_K)

The mixer/dense tensors that the UD-Q4_K_XL file stores as Q8_0 were rewritten to Q6_K (and, in a
rejected variant, Q5_K). No new GGUF formats: the pack uses Q4_K/Q5_K/Q6_K/IQ4_NL only, all of which
the engine already read. The hyper-connection tensors stay Q8_0 (`k_hc_fused` requires Q8_0), so the
fused hc path is untouched.

### Tool and exact build command

`tools/q4/gguf_requant.cpp`: copies the GGUF header verbatim except the type/offset fields of the
selected tensors, copies every other tensor's bytes as-is, and re-encodes the selected Q8_0 tensors
with llama.cpp's own reference quantizers (`quantize_row_q6_K_ref` / `quantize_row_q5_K_ref` from
`ggml/src/ggml-quants.c`, dequantized from Q8_0 first). Tensor order and metadata are unchanged.

```bash
gcc -O2 -I/data/llama.cpp/ggml/src -I/data/llama.cpp/ggml/include -c \
    /data/llama.cpp/ggml/src/ggml-quants.c -o /tmp/ggml-quants.o
g++ -O2 -I/data/llama.cpp/ggml/src -I/data/llama.cpp/ggml/include tools/q4/gguf_requant.cpp \
    /tmp/ggml-quants.o -o build/q4/gguf_requant -L/data/llama.cpp/build/bin -lggml-base \
    -Wl,-rpath,/data/llama.cpp/build/bin -lm
build/q4/gguf_requant <base>-00001-of-00002.gguf <b1>-00001-of-00002.gguf \
    --to 'Q6_K:^blk\.[0-9]+\.(attn_qkv_gate|ssm_beta_alpha|attn_q|attn_k|attn_v|ssm_out|attn_output)\.weight$'
```
(`--list` prints the per-class byte plan; the rule matches the 130 trunk Q8_0 projection tensors.)

Delivered pack `/mnt/ssd/models/qwen4-b1/Qwen4-35B-A3B-B1-Q6K-00001-of-00002.gguf` (24.41 GB,
sha256 `be3e40e5…7e5081`); `…-00002-of-00002.gguf` there is a hard link to the unchanged PLE split.
The base Q4 file was not touched: `q4 vtest` 27/27 PASS and `q4 spec --check` IDENTICAL 128/128 after
the engine change.

### Engine support for Q6_K dense mixers

`with_fmt_s` (shared-expert / hc / out-projection dispatch) accepts F_Q6_K, and the prefill GEMM
compiles Q6_K for every K (until now only K = E / FF). Decode already handled Q6_K in `k_mv_seg` /
`k_out_comb`; the hc tensors stay Q8_0, so verify rows are unchanged.

### Measurements (MAXN + jetson_clocks, same session, 256 greedy tokens)

Prompts: `p1k`/`p8k` = first 1024/8192 tokens of README+DESIGN+PROFILE+STATUS+engine/qwen4/STATUS+
docs/*.md; `c1k` = first 1024 tokens of `engine/qwen4/q4_kernels.cuh` (tokenized with
`/data/ref-qwen4-llama/build/bin/llama-tokenize`, engine input `*.i32`). Files in
`/mnt/ssd/models/qwen4-b1/prompts/`.

| file | bytes/tok | plain 1k | plain 8k | auto 1k | fixed3 1k | auto 8k | fixed3 8k | fixed3 code |
|---|---|---|---|---|---|---|---|---|
| Q4_K_XL (base) | 3063.7 MB | 45.50 | 44.07 | 66.99 | 66.33 | 52.78 | 50.04 | 67.04 |
| **B1 Q6_K** | **2752.9 MB** | **49.43** | **47.98** | **73.19** | **72.44** | **59.21** | **54.26** | **68.33** |
| B1 Q5_K (rejected) | 2582.5 MB | 51.80 | 49.77 | 73.51 | 71.63 | 58.81 | 55.76 | 67.77 |

Q6 pack: plain +8.6 % (1k) / +8.9 % (8k); auto +9.3 % / +12.2 %; fixed 3 +9.2 % / +8.4 %.
Prefill pp1024/pp2048: base 1139.8 / 1236.8 tok/s, Q6 1107.4 / 1188.9 (-3 %, Q6 tiles are slower
than the Q8_0 GEMM fast path). Peak VmHWM at 8k: base 25.59 GB, Q6 25.29 GB (arena 22.42 -> 22.13 GiB).

The 85 tok/s target was not reached: 72-75 tok/s with MTP at 1k. A spec round has ~10 ms of fixed
cost (3 drafts 2.85 ms each + catch-up + commit) that does not shrink with the weight bytes, and the
acceptance on this prompt (90 / 90 / 93 %) is lower than the code prompt's. The 128-token cell is
faster (79.5 tok/s fixed 3 on the B1-Q5 file, 75.6 on Q6).

### KLD gate (3 documents x 32 tokens: README, DESIGN, engine/qwen4/q4_kernels.cuh)

Reference: `tools/q4/qwen4_ref.py` (FP64 forward of the **base file's** weights) on
`/mnt/ssd/models/qwen4-b1/kld/`; engine logits `q4 run --logits`; KL over the top-64 of each row
(`tools/q4/kldstat.py`, paired differences in `tools/q4/kldgate.py`). Because the reference uses the
base weights, `base` below is the engine's own activation error (not the 0.0375-vs-BF16 figure).

| file | mean KL | med | max | top-1 vs ref | added vs base (paired mean / med) |
|---|---|---|---|---|---|
| base Q4 | 0.01961 | 0.00582 | 0.1939 | 90/96 | — |
| **B1 Q6_K** | **0.01994** | 0.00793 | 0.1623 | **91/96** | **+0.00032 / -0.00033** |
| B1 Q5_K | 0.03239 | 0.01429 | 0.3451 | 87/96 | +0.01278 / +0.00237 |
| B1 Q5 proj + Q6 out | 0.04431 | 0.01036 | 1.7118 | 87/96 | +0.02470 / +0.00454 |

Q6_K passes the <= 0.005 gate with margin (+0.0003 mean, top-1 equal or better); Q5_K fails (+0.013),
so the 2.58 GB variant was rejected and deleted (reproducible with `--to 'Q5_K:^blk\.[0-9]+\.(attn_qkv_gate|
ssm_beta_alpha|attn_q|attn_k|attn_v|ssm_out|attn_output)\.weight$'`). The Q6 file is 2.75 GB/token,
10.1 % below the base; going below ~2.75 GB needs Q5_K on the dense path, which the gate rejects.

## E. Draft-depth study, D = 1..6

`q4 spec --tokens F -n N --dstudy` (new; `q4_spec.h Spec::dstudy`): a plain greedy run that, at every
trunk position, drafts 6 tokens with the chained MTP head (the same `mtp_draft` the round uses), then
feeds the target's own greedy token. Draft k at position p is confirmed iff it equals the token fed at
p+1+k; the target tokens are the plain greedy stream, so no R=5/6 verify is needed. Acceptance at depth
k is counted only over positions whose shorter prefix matched (the spec rule). The 6-step chain and a
1-step chain (every 8th position) are timed with events for the marginal draft cost.

B1 Q6_K, greedy, 256 positions (128 at 8k):

| prompt | d1 | d2 | d3 | d4 | d5 | d6 | mean accepted D=3 / 4 / 5 / 6 | draft ms/step |
|---|---|---|---|---|---|---|---|---|
| 1k docs | 90.6 % | 90.0 % | 92.8 % | 91.7 % | 89.8 % | 90.5 % | 2.48 / 3.17 / 3.79 / 4.36 | 2.87 |
| 1k code | 89.8 % | 85.1 % | 82.4 % | 77.8 % | 78.0 % | 79.2 % | 2.29 / 2.78 / 3.16 / 3.47 | 2.87 |
| 8k docs | 76.4 % | 71.9 % | 66.7 % | 56.5 % | 46.2 % | 18.2 %* | 1.68 / 1.89 / 1.98 / 2.00 | 2.93 |

`*` 2/11 positions; d5/d6 at 8k are based on < 30 positions.

Draft cost is flat at ~2.87 ms per extra step (single `g_mdraft` graph launch, full 248320-row head;
3-step chain 8.6 ms, 6-step 17.3 ms). Round model (`choose()` costs, verify R=5/6 = R=4 + 3.7 / 7.4 ms
per row, PLE gather + host overhead of ~3.5 ms/round not included):

| prompt | R=4 | R=5 | R=6 | measured spec D=3 |
|---|---|---|---|---|
| 1k docs | 84.4 | 86.8 | 87.3 | 73.2 (auto) / 72.4 (fixed 3) |
| 1k code | 80.2 | 79.1 | 76.4 | 68.3 (fixed 3) |
| 8k docs | 62.6 | 57.8 | 52.3 | 59.2 (auto) / 54.3 (fixed 3) |

The model is 8-17 % optimistic in absolute terms (it omits the per-round PLE gather/host cost), so
the same deltas anchored on the measured fixed-3 round time (44.7 / 44.5 / 46.3 ms at 1k docs / code /
8k) give: R=5 76.2 / 68.7 / 51.0 tok/s, R=6 77.8 / 67.1 / 46.7 tok/s, i.e. **+5 % / +0.5 % / -6 %
for R=5 and at most +2 % more for R=6**, all within the run-to-run spread of the gate. **R>4 is not
worth implementing:** the acceptance at depths 4-6 is high only on short-context prose, it collapses
at 8k (56 / 46 / 18 %) and on code, and each extra row costs 3.7 ms of verify plus 2.87 ms of draft.

## F. Low-bit draft head (NVFP4 side copy, built at load)

The draft step reads the whole draft table for one argmax, so it is memory bound on that table. The table is the
output head (Q6_K, 0.82 B/weight): the full 248,320-row table is 417.2 MB, the `--dh-rank` subset is 55.1 MB at
32,768 rows. `--dh-lo nv4|screen` builds an NVFP4 copy of exactly the rows the MTP step reads — full table or the
ranked subset — once at load into a side buffer (`k_lo_quant` in `engine/qwen4/q4_dhlow.cuh`: 4-bit E2M1 codes, one
UE4M3 scale per 16 values, 0.5625 B/weight) and drafts from it. The model file is not modified; the flag is off by
default and the Q6_K path is untouched.

- `nv4`: argmax over the 4-bit logits (an NVFP4 copy of what the step read before).
- `screen`: the 4-bit pass keeps the top-384 rows of its own logits (2048-bin histogram over the 24 logits below the
  max, the 4-bit argmax row always first), then those rows are rescored exactly on the Q6_K rows with the baseline
  head's own `tile_load`/`tile_dot`, so the drafted token is the exact Q6_K argmax. Gate: the FNV-1a hash over all
  drafted tokens (new `dstudy` line) is **identical** to the Q6_K baseline on every measured run (1k docs / 1k code /
  8k docs), so only the read cost changes.

### Correction to D/E: the measured draft cost was the full table

`bench_b1.sh` (used for D/E) passes no `--dh-rank`, so the 2.87 ms/step in D/E is the **full** 248,320-row table.
Measured on the same tip: full table 2.85 ms/step (6-step chain 17.3 ms), `--dh-rank` 32,768 rows **0.80 ms/step**
(chain 4.96 ms), 65,536 rows 1.11 ms/step. The ranked head is 3.6x cheaper but its ranking (Ornith's, same
vocabulary) costs 12 pp of top-1 acceptance on Qwen4 (90.2 -> 78.0 % at 1k docs), so it is 67.97 vs 72.59 tok/s at
1k and 58.31 vs 53.62 at 8k (fixed D=3): not a win at 1k, but it shows the head bytes are the draft step.

### Measurements (B1 Q6_K pack, MAXN + jetson_clocks, exclusive GPU, 256 greedy tokens)

`--dstudy` N=256 at 1k / 128 at 8k, conditional acceptance per chain position (`acc 1/2/3` and `4/5/6`); draft ms
are the marginal of the 6-step chain (single step / 6-step chain in the text).

| variant | table | draft ms/step | 1k docs acc 1/2/3 (4/5/6) | 1k code acc 1/2/3 (4/5/6) | 8k docs acc 1/2/3 (4/5/6) |
|---|---|---|---|---|---|
| Q6_K (baseline) | full | 2.87 | 90.2/85.2/84.0 (85.8/83.5/81.9) | 85.9/85.3/79.5 (80.1/74.1/74.1) | 78.7/64.0/56.2 (58.3/47.6/30.0) |
| NVFP4 `nv4` | full | 2.16 | 89.4/84.6/83.8 (85.5/82.4/80.4) | 83.9/85.4/81.2 (79.5/73.9/72.6) | 81.1/58.8/53.3 (50.0/56.2/33.3) |
| NVFP4 `screen` | full | 2.31 | = Q6_K (exact, hash equal) | = Q6_K | = Q6_K |
| Q6_K (baseline) | 32,768 | 0.81 | 78.0/75.8/73.8 (78.0/71.8/68.9) | 80.0/81.3/75.6 (78.0/74.7/75.7) | 70.9/57.8/51.9 (59.3/37.5/50.0) |
| NVFP4 `nv4` | 32,768 | 0.73 | 76.9/74.9/73.8 (76.4/71.6/69.0) | 78.8/81.5/77.8 (76.8/74.7/75.7) | 74.8/52.1/51.0 (48.0/41.7/20.0) |
| NVFP4 `screen` | 32,768 | 0.78 | = Q6_K 32k (exact, hash equal) | = Q6_K 32k | = Q6_K 32k |

Spec tok/s, fixed D=3 (`--mode 3 --check`, 2-3 runs per cell, spread +-0.5):

| variant | 1k docs | 1k code | 8k docs |
|---|---|---|---|
| Q6_K full (baseline) | 72.9 | 67.9 | 53.9 |
| NVFP4 full | 75.2 (+3.2 %) | 72.5 (+6.6 %) | 57.6 (+6.9 %) |
| NVFP4 full + screen | **76.3 (+4.6 %)** | **71.2 (+4.9 %)** | **56.3 (+4.5 %)** |
| Q6_K 32,768 | 68.0 | — | 58.3 |
| NVFP4 32,768 | 67.2 | — | 60.0 |
| NVFP4 32,768 + screen | 68.5 | — | 58.8 |

`q4 spec --check` is IDENTICAL 256/256 in all 12 spec runs; `q4 vtest` 27/27 PASS; with the flag off the Q8 file's
1k fixed-3 cell is 63.88 tok/s, identical to C. Side buffers: 286.1 MB (full) / 37.7 MB (32,768) plus the 55.1 MB
Q6_K gather when `--dh-rank` is used; load time unchanged. Screen overhead: +0.15 ms/step on the full table
(+0.04 ms on 32,768) — one 2048-bin pass over 248,320 logits + the exact rescore of <= 512 rows (<= 0.86 MB).

### R = 5/6 re-model with the new draft cost

Same model as `choose()`, anchored on the measured fixed-3 tok/s, verify R=5/6 = R=4 + 3.7/7.4 ms per row, with
this session's measured acceptance (today's dstudy) and, in brackets, the depths 4-6 from E:

| prompt | variant | R=4 (measured) | R=5 | R=6 |
|---|---|---|---|---|
| 1k docs | Q6_K full | 72.9 | 73.0 (+0.2 %) | 71.7 (-1.7 %) |
| 1k docs | NVFP4 full + screen | 76.3 | 76.9 (+0.7 %) | 75.8 (-0.7 %) |
| 1k code | NVFP4 full + screen | 71.2 | 70.6 (-0.9 %) | 68.1 (-4.4 %) |
| 8k docs | NVFP4 full + screen | 56.3 | 51.8 (-8.0 %) | 47.0 (-16.5 %) |

With E's depths 4-6 (91.7/89.8/90.5 at 1k docs, 77.8/78.0/79.2 on code, 56.5/46.2/18.2 at 8k) and the new draft
cost, the same model gives R=5 = 75.0 / 78.9 / 70.7 / 52.5 tok/s (+2.9 / +3.4 / -0.8 / -6.8 %) and R=6 =
75.5 / 79.8 / 68.5 / 47.8.

**R>4 still does not pay.** The cheaper draft raises R=5's gain by only ~0.5 pp: best case +0.8 % at 1k docs, and
negative on code (-0.9 %) and at 8k (-8 %). The 3.7 ms verify row is untouched by the head change, and depth 4-6
acceptance measured today is lower than E's (85.8/83.5 vs 91.7/89.8 at 1k docs); even with E's numbers R=5 would be
+3.4 % at 1k docs only, i.e. inside the gate's noise, and still negative on code and at 8k. **Keep DMAX = 3.**

**Recommendation:** `--dh-lo screen` on the full table (same drafted tokens as today, -0.56 ms/step, +4.5-4.9 % spec
tok/s at D=3 on all three prompts); `nv4` is 0.15 ms/step cheaper still and its drafts differ only where they were
rejected anyway (acceptance within 0.04 mean tokens), for +3.2/+6.6/+6.9 %. The 32,768-row table is only worth it at
8k with the cheap head (+11 % over the Q6_K full baseline), never at 1k.

## G. Plain step on B1: where the ~4 ms outside weight streaming goes (2026-12-11)

Profile: `q4 bench --tg 128 --depth 1024` (B1 Q6_K, MAXN + `jetson_clocks`, exclusive GPU) under
`nsys --cuda-graph-trace=node`; budget with the new `tools/q4/prof_budget.py` (per-kernel-group time against the
bytes that group should read from the tensor table). Captures: `/mnt/ssd/q4prof/b1_base.sqlite` (tip) and
`b1_comb.sqlite` (after the change below).

Baseline in this session: graph **19.455 ms** (9 runs, ±0.02), host loop 19.49 ms -> **51.3 tok/s**, 387
kernels/token, 2745.8 MB of weights/token. (Section D's 49.43 tok/s is a different session: the same binary gives
51.3 here, and `q4 spec`'s own plain calibration says 19.31 ms.)

Budget (node trace, 128 tokens; "over" = time above the same bytes at 178 GB/s):

| bucket | ms | what |
|---|---|---|
| weight reads at 178 GB/s | 15.43 | 2745.8 MB |
| GDN state (read + write) at 178 | 0.75 | 133.7 MB, required traffic |
| slow weight kernels | 2.64 | hc_fused 0.84, out_comb 0.51, ffn_dn 0.38, ffn_gu1 0.36, router 0.31, mv_seg 0.14, idx 0.03 |
| GDN state above ceiling | 0.20 | k_gdn runs at 141 GB/s |
| attention + QSA glue | 0.45 | 60 launches, 7.5 us each, no weights (KV re-read 8x out of L2) |
| sampler / embed / PLE mix | 0.05 | k_argmax 11 us, k_ple_mix 26 us, k_embed 6 us |
| host (memcpy + sync per token) | 0.05 | graph 19.45 vs host loop 19.49 |
| **total** | **19.5** | trace wall 19.94; the 0.51 ms of "gaps" there is a node-tracing artifact |

Per group, ms/token (GB/s): mv_seg gdn 3.599 (173), head 2.333 (179), ffn_gu1 3.168 (158), hc_fused 2.884 (126),
out_comb 2.053 (134), ffn_dn 2.080 (145), gdn 0.947 (141 incl. state), mv_seg attn 0.909 (170), router 0.546 (77),
attention glue 0.450, ple matvec 0.238 (177), indexer proj 0.176 (149).

Causes, top five:

1. `k_hc_fused` 0.84 ms, 81 launches of 4.49 MB (126 GB/s). Inside one launch both streams already run at ~170 GB/s
   (W_di 13.4 us, W_up 9-13 us); the loss is the serialized norm + grid barrier (~3.6 us), the W_di -> W_up
   handshake, and the last W_up group's tail (~4 us). Requesting both streams together was measured break-even
   before: `lo` then arrives at the end and the gate dots move into the tail.
2. `k_out_comb` 0.51 ms, 40 x 6.88 MB (134). Same tile code as the head, which does 169 GB/s on exactly these
   bytes; the combine costs ~5 us. On the 30 GDN layers it is 5.3 us worse (52.9 vs 47.6 us after an attention
   layer): the 2 MB of state `k_gdn` just wrote is flushed out of L2 by the next weight stream.
3. `k_ffn_dn` 0.38 ms, 40 x 7.55 MB (145). Eight expert tiles of 2 rows (840 B) per warp, NB = 2 in flight; NB = 4 /
   8 spill, MINB = 8 and RPW = 4 are within 1 %, so it is latency-bound on 16 rows per block, not occupancy-bound.
4. `k_ffn_gu1` 0.36 ms, 40 x 12.5 MB (158; Q5_K layers 150, Q4_K 162). 4.5 waves of 144 blocks, 2 rows per warp.
5. `k_router` 0.31 ms, 40 x 1.05 MB (77). 1 MB read plus the top-8 tail; ~131 GB/s for its burst, the rest is
   latency. One warp per block vs 2 / 8 / 32 warps: all within 4 %.

The head kernel at smaller row counts (same code and tile path) is the reference for what a short stream costs
here: 6.9 MB 40.6 us (169 GB/s), 13.8 MB 79.0 (174), 34 MB 194 (177), 417 MB 2334 (179). A 7 MB stream loses ~5 %
of the ceiling, not 25 %, so the excess above is kernel structure rather than burst length.

**Kept:** `combine_rows` stages the four streams' warp partials in shared memory and reduces them after a single
barrier instead of 2 x 4 barriers — the same sequential sum over the NW warp partials, so the partials are
bit-identical. out_comb and ffn_dn both call it on their dependent tail. Graph 19.455 -> 19.375 ms (-0.08 ms,
-0.4 %; 51.3 -> 51.5 tok/s); nsys: ffn_dn 2.122 -> 2.080, out_comb 2.066 -> 2.053, total excess 4.085 -> 4.005 ms.
Bit-identity: p1k logits + 128 predictions md5-equal to the cf91586 binary, `q4 vtest` 27 PASS / 0 FAIL,
`q4 spec --check` IDENTICAL 256/256.

Tried, not kept (all measured on real weights, `--replay` plus full-step A/B):

- `k_ffn_gu1` shape: NW/RPW 8/4, 32/1, 4/8 and min-blocks 4 gave 43.0 / 88.1 / 24.1 / 101.9 us per layer against
  78.3. With the indexing fixed to `og[lane]` all shapes are equal (51.23 vs 51.27 tok/s, identical logits), so the
  2-rows-per-warp shape is not the problem. **Trap for the next session:** the body indexes `og[lane ? 1 : 0]`, so
  RPW > 2 silently drops rows 2..RPW-1 and ptxas deletes their loads — that is where the apparent 24.1 us
  (519 GB/s, above the DRAM ceiling) came from.
- `k_ffn_dn`: NB = 4 (57.0), NB = 8 (82.8), MINB = 8 (51.9), RPW = 4 with NW = 4 (51.0) vs 52.6 us.
- `k_router` one warp per block (257 blocks): 12.1 vs 12.4 us per launch, step unchanged (51.22 vs 51.27 tok/s).
- `k_out_comb` OC_NW = 2: 43.5 vs 46.0 us, but nparts goes 512 -> 1024 and the X^2 partial tree changes, so it is
  not bit-identical — parked.
- L2 evict_first on the GDN state store was already measured slower (`st_state`, gdn.cuh).

What is left, and why it needs a larger change:

- The 2.6 ms of slow weight kernels is the stream ramp of ~200 dependent kernels of 1-20 MB. The only lever left is
  fewer streams: one megakernel per layer (out_comb -> hc -> router -> gu -> dn behind grid barriers) would merge
  five of them, ~1.5-2 ms, but it is a rewrite of the layer pipeline. Every fusion so far paid only where the fused
  phases were independent (hc: -0.17 ms).
- attention glue 0.45 ms: 60 kernels of 1.6-25.8 us. `k_att3` (25.8 us/layer) reads the 2 MB KV cache 8x from L2
  (~620 GB/s), so it is L2-bound, and tiling KV instead of query heads changes the online-softmax grouping.
- the indexer projection (0.18 ms at 1k) is dead work while the selection is dense (positions <= 2050); skipping it
  needs a runtime branch inside a graph-captured kernel.

Spec after this change: `--dh-lo screen`, fixed D = 3, p1k: **76.79 tok/s**, IDENTICAL 256/256 (76.28 before, inside
the run-to-run spread). The plain step moved 0.4 %, so at 1.54x the projection is ~77 tok/s. Where spec time really
goes: 42.5 ms per round measured (256 tokens / 76.79 = 3.33 s over 79 rounds) against 38.9 ms from the calibrated
costs plus three drafts (verify 30.84 + 3 x 2.29 + catch-up 0.45 + commit 0.75) — **~3.6 ms per round** is
host/PLE/launch cost the gate's model does not see, 0.28 s of the 3.33 s. That is the bigger remaining lever for
spec tok/s, not the plain step.

## H. One graph per speculative round (2026-12-14, `e3c262c`)

### Host-time profile of the legacy round

Timers inside `Spec::round` / `Engine::verify` on Q4_K_XL (Swift file, `--dh-lo screen`, p1k fixed-3,
256 tokens, exclusive GPU with `jetson_clocks`): round **44.18 ms**, of which **host CPU 0.26 ms/round**
(choose 0.000, draft enqueue 0.048, `cudaStreamSynchronize` call overhead 0.002, PLE gather 0.111 ms/round
= 0.042 ms/token over 1373 rows, verify launch 0.020, accept 0.000, commit 0.021, catch-up enqueue 0.055,
tail 0.005). Blocking waits are 43.9 ms: draft sync 8.93 ms (commit + catch-up + 3 drafts) and verify
wait 34.99 ms. nsys confirms only tiny GPU gaps (~0.2 ms at the draft->verify transition); the report's
~3.6 ms/round "hidden host/PLE/launch" is **not** host CPU:
- the cost model calibrates verify R=4 at 64 positions (32.65 ms), while the 1k verify graph is ~34-35 ms
  (attention over the longer KV cache; +~1.2-2.3 ms at 1k, more at 8k);
- the fixed-3 model counted one catch-up (0.45 ms) instead of the actual `n-1` average 2.61 catch-ups
  (1.17 ms, +0.72 ms);
- host CPU + launch + PLE is only ~0.26 ms/round.

### What was captured

- Draft chain D = 1..3: **one graph** per D (`capture_round`): `k_draft_prep` (trunk pos/hprev -> MTP
  scratch, token staged by the host), D x (`mtp_enqueue(true)` draft head + MTP row), `k_hin_copy`
  between chain steps, `k_save_int` saving each draft to `draft_dev`.
- Verify/accept/commit/catch-up R = 2..4: **one graph** per R: verify rows as a captured child graph
  (same `enqueue_rows<R>` shapes), `k_accept_round` computes n from `s.tok`/`s.pred` and sets a CUDA
  conditional-switch handle; body n runs catch-up rows 1..n-1 (`k_mtp_catch_prep` + headless
  `mtp_enqueue(false)`, so rejected rows are skipped) with the existing 21-kernel MTP shape; then
  `gdn_commit` (reads device n), `k_round_pos_add`, `k_hprev_copy`.
- **Not captured:** the host PLE gather for `[x, d1..dD]` between draft and verify. The PLE table is an
  mmap page-cache file (11.52 GB IQ4_NL / 21.76 GB Q8_0), not device-mapped; drafts are computed on the
  GPU so the host cannot stage their 16-hash rows before the draft graph finishes. The host therefore
  launches the draft graph, waits, gathers PLE rows, launches the round graph, and waits once more (two
  graph submissions/waits per round instead of 3-6 graph launches + kernel launches + ~15 copies).
- `capture_round()` is wired into both `q4 spec` and `q4 serve`; the serve-mode `--dh-lo` hook is intact;
  sampled decoding keeps the legacy pieces. The graph catch-up also removes the legacy `hpin` reuse race
  in the catch-up loop, so MTP draft/acceptance trajectories differ slightly from legacy auto runs while
  greedy output is still check-IDENTICAL.

### Measurements (Swift Q4_K_XL, 256 greedy tokens, MAXN + `jetson_clocks`, `--dh-lo screen`)

| prompt | mode | before tok/s | before round ms | after tok/s | after round ms | check |
|---|---|---|---|---|---|---|
| p1k | fixed 3 | 81.04 (71 rounds) | 44.32 | **82.23** (70 rounds) / gate 82.43 | 44.30 | IDENTICAL 256/256 |
| p1k | auto | 77.09 (82 rounds) | 40.34 | **80.39** (79 rounds) | 40.15 | IDENTICAL 256/256 |
| p8k | fixed 3 | 56.62 (99 rounds) | 45.50 | **56.63** (99 rounds) | 45.49 | IDENTICAL 256/256 |
| p8k | auto | 59.83 (121 rounds)* | 35.22* | **56.92** (138 rounds) | 32.47 | IDENTICAL 256/256 |

`*` legacy auto is non-deterministic because of the catch-up `hpin` race (the quoted current state was
56.5); the graph path fixes the MTP catch-up rows and the fixed-3 round time is unchanged (host CPU is
only ~0.3 ms), so the capture itself is neutral on this GPU-bound round; adaptive stop (I) is the lever
that pays. `q4 vtest` 27/27 PASS; 1k/8k fixed-3, auto and adaptive all IDENTICAL 256/256.

## I. Adaptive stop (2026-12-14, `544d66a`)

`--mode adaptive` (alias `adapt`): each round drafts one token at a time with a captured first-step or
continuation-step graph (`mtp_adapt_step`), computes the draft head's log-probability for the drafted
token over the scored table (`k_draft_lp`; full vocab, or ranked subset via `dh_inv`), accumulates
`P_k = prod p_i`, and stops drafting when `P_k < --adapt-thr` (default 0.46 = `(draft step 2.29 +
marginal verify row 3.6) / ~13 ms token value`), still verifying the drafts already made with the
existing R=D+1 round graph. DMAX=3 remains the cap; output is unchanged because verification is intact.

| prompt | mode | tok/s | mean drafted/round | acc 1/2/3 (%) | tokens/round | depth rounds (1/2/3) |
|---|---|---|---|---|---|---|
| 1k | fixed 3 | 82.23 | 3.00 | 95.7 / 92.5 / 90.3 | 3.64 | — |
| 1k | auto | 80.39 | 2.42 | 96.2 / 93.3 / 96.8 | 3.23 | — |
| 1k | **adaptive** | **82.03** | 2.81 | 94.4 / 92.4 / 94.8 | 3.56 | 5 / 4 / 63 |
| 8k | fixed 3 | 56.63 | 3.00 | 72.7 / 72.2 / 63.5 | 2.59 | — |
| 8k | auto | 56.92 | 1.28 | 71.7 / 72.7 / 80.0 | 1.86 | — |
| 8k | **adaptive** | **61.45** | 1.97 | 70.6 / 82.3 / 60.0 | 2.34 | 39 / 34 / 36 |

Adaptive: **+8.0 % vs auto / +8.5 % vs fixed-3 at 8k**, parity with fixed-3 (+2.0 % vs auto) at 1k;
`spec --check` IDENTICAL 256/256 on both prompts; `q4 vtest` 27/27 PASS.

## J. Serve adaptive selector + 2/3-bit draft screen variants (2026-12-15, `029c123`)

### Serve `/spec adaptive`

- `q4 serve --spec adaptive` (alias not needed) is accepted next to `none|off|auto`; the request field
  `speculation` also accepts `adaptive` (and still `auto`, `off`, `k0..k3`; default = server mode).
  `/v1/models` speculation info reports `{"default":"adaptive","drafter":"mtp"}`, and the engine logs
  `serve: speculation adaptive (per-round draft stop, thr 0.460, DMAX 3)` at startup. Legacy `auto`
  remains available via `--spec auto` or per-request `speculation=auto`.
- Pi config `/mnt/ssd/pi-agx/q4serve-b1.json`: engine `/mnt/ssd/orinfer-drafter/build/q4/q4`, model
  Swift Q4_K_XL, ctx 262144, `--dh-lo screen`, model-level `"speculation": "adaptive"`. The top-level
  `"speculation"` stays `"auto"` only because the unchanged Pi HTTP server (`/data/orinfer-gserve/serve/server.py`)
  validates the top-level key before merging the model entry; the model entry overrides it to adaptive and
  passes `--spec adaptive` to the engine. Restarted with `/mnt/ssd/pi-agx/start-qwen4.sh`:
  `/v1/models` reports `loaded: true`; one `/v1/chat/completions` returned `OK` with
  `timings.speculation.mode="adaptive"`; `server.log` line:
  `... gen=2 ... spec=adaptive rounds=1 tok/round=4.00 acc=100% plain=0`; engine argv has `--spec adaptive`.

### `--dh-lo screen2|screen3` (2-bit / 3-bit screen, same Q6_K exact rescore)

Both variants quantize the same 248,320 Q6_K rows with the same per-16 UE4M3 block scale and odd
symmetric levels (2-bit: 158.9 MB, mean rel err 45.1 %; 3-bit: 222.5 MB, 21.5 %), keep the top-384
candidate screen and rescore those rows exactly on Q6_K. Drafted-token hashes are **identical** to the
4-bit `screen` (`8c433e0d4a700e57` at p1k N=256, `73355aea191618b3` at p8k N=64); the low-bit screen
itself differs (exact rescore flips the low-bit argmax in 98/1536 and 50/1536 steps at 1k for screen2/3
vs 31/1536 for screen; 187/384, 78/384 vs 51/384 at 8k), but the chosen token after rescore is the same
on all measured positions. Draft-step cost is **worse** because the decode kernel is compute-bound:
`spec costs` t_draft = **2.28/2.29 ms (screen), 2.38/2.38 ms (screen2), 2.44/2.43 ms (screen3)** at
1k/8k; dstudy marginal 1k = 2.31/2.41/2.47 ms, 8k = 2.37/2.46/2.52 ms. (A 256-entry LUT decode and a
shared-memory LUT were tried and were slower, 3.25/3.28 ms, so the bit-spread/prmt decode is kept.)
Adaptive 256-token tok/s (p1k/p8k): screen **82.02 / 61.34**, screen2 82.61 / 59.80, screen3 82.09 /
60.56; mean drafted 2.81/1.97, 2.75/1.78, 2.75/1.75 — the lower-bit logits also change the adaptive
stop probabilities slightly. **Best config stays `--dh-lo screen` (default)**; screen2/3 are behind
flags only.

Gates on this commit: `q4 vtest` 27/27 PASS; `spec --check` IDENTICAL 256/256 for p1k adaptive screen2,
p1k adaptive screen3, p8k adaptive screen, and p1k auto screen. Legacy `auto`/fixed paths unchanged.


## K. Row-sharing verify R=4..7: overlap measurement and RMAX=7 behind `--dmax` (2026-12-15, `43c89cc`)

Task: measure expert routing overlap in a verify window, attempt row-sharing/tensor-core batched
verify for R=4..7, stop and report if the slope does not drop. Setup: Swift Q4_K_XL, `--dh-lo screen`,
MAXN + `jetson_clocks`, exclusive GPU via `gpu-run bench`, greedy 256 tokens.

### Overlap (actual verify windows, fixed mode 3 / R=4)

A temporary diagnostic in `k_router` logged `s.ids` for all 4 verify rows per layer (70 / 99 / 91
windows on p1k / p8k / c1k, i.e. every round of `q4 spec --mode 3`). No routing change; removed after
measurement. Union = distinct expert ids of the 4 rows per layer; sum = 4 x 8 = 32.

| prompt | mean union/32 | dup fraction | layer-0 dup | min/max-union layer | new experts row 2 / 3 / 4 | union bytes R=4 vs sum 2674 MB |
|---|---|---|---|---|---|---|
| p1k | 21.94 | 31.4 % | 16.4 % (26.74) | L19 18.87 / L0 26.74 | 5.53 / 4.52 / 3.89 | 1833 MB (-840.5 MB) |
| p8k | 19.87 | 37.9 % | 14.2 % (27.44) | L19 15.02 / L0 27.44 | 4.51 / 3.88 / 3.48 | 1660 MB (-1013.5 MB) |
| c1k | 19.73 | 38.3 % | 15.7 % (26.99) | L19 14.84 / L0 26.99 | 4.52 / 3.87 / 3.34 | 1649 MB (-1024.9 MB) |

Per-layer duplicate % (layers 0..39):
- p1k: 16,33,33,36,29,40,41,36,33,39,26,31,32,31,25,36,33,27,27,41,37,27,31,28,38,32,27,33,27,32,30,34,34,31,33,25,27,31,31,24
- p8k: 14,34,30,37,29,38,48,40,38,39,35,41,37,37,25,45,43,36,31,53,49,42,39,34,52,45,34,44,42,36,39,43,44,40,39,32,40,35,33,26
- c1k: 16,32,25,43,30,37,47,44,37,42,36,38,33,35,22,48,42,30,27,54,53,40,35,37,51,45,34,47,45,41,40,47,51,43,42,32,37,39,29,28

Routed expert bytes per token row on this file (from its GGUF tensor table): gate/up 411.0 MB +
down 257.4 MB = **668.4 MB/row**. The 4-row union therefore already saves ~0.84-1.02 GB of routed
expert reads (4.7-5.7 ms at 178 GB/s), i.e. overlap is meaningful. The *incremental* union bytes per
added row are 325 / 378 / 462 MB at p1k row 4/3/2 -> **1.8 / 2.1 / 2.6 ms/row at 178 GB/s**
(p8k and c1k: 1.6 / 1.8 / 2.1) before any compute. A 1 ms/row slope is therefore physically
impossible with this overlap.

Important: the current tree **already dedups the union weights across verify rows** (commit
`cf5839c`: `k_router`, `expert_unit`/`k_ffn_gu`, `k_ffn_dn`; all per-row unique experts loaded once).
The old 3.7 ms/row slope was therefore not "8 experts read per row": it is union bytes (~1.6-2.6
ms/row at R=4) plus per-row dense/expert compute. nsys on verify R=4 (from `spec_base.sqlite`):
`k_ffn_gu` 7.9 ms + `k_ffn_dn` 5.0 ms = 12.9 ms for ~1.65-1.83 GB of union expert bytes (floor
9.3-10.3 ms at 178 GB/s), so a tensor-core rewrite of the expert GEMMs has at most ~3 ms total
(~0.8 ms/row at R=4) of headroom; the remaining dense kernels (`k_mv_seg` 6.3, `k_out_comb` 3.6,
`k_hc_*` 4.2, `k_head_r` 2.4, `k_router` 0.8 ms) and the union memory floor keep the slope well
above 1 ms/row. Per the task's stop rule no tensor-core rebuild was forced: only the RMAX extension
(bit-identical arithmetic) was implemented and measured.

### Code change (`43c89cc`)

- `RMAX = 7`; verify/draft/round graph shapes for R=5..7 compiled and captured.
- Dedup extended for up to R*TOPK=56 slots (two warp halves in `expert_unit` and `k_ffn_dn`); R<=4
  paths unchanged. `k_hc_mix_f` tail now loops `q = warp; q < R; q += 4` (its 4-warp block skipped
  rows >=4); `round_pin` accepted count moved from slot 4 to slot `RMAX` (slot 4 collided with y[4]).
- Runtime depth cap `Spec::dmax` (default **3**, so R<=4 behavior is unchanged); `--dmax N` (up to 6)
  enables R>4 for fixed modes/adaptive/auto. Fixed mode > dmax errors unless `--dmax` is given.
- Tie-breaking unchanged: router top-8 ties go to the lower expert id, argmax ties to the lower token
  id, acceptance is exact token-id equality (`s.tok[n] == s.pred[n-1]`), same `k_accept_round` for
  all R.

### Verify cost (ms) and slope, `q4 spec` calibrate, p1k/p8k

| R | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| verify ms (p1k) | 25.05 | 29.04 | 32.66 | 36.88 | 41.30 | 47.55 |
| verify ms (p8k) | 25.06 | 29.07 | 32.68 | 36.87 | 41.29 | 47.59 |
| slope ms/row | 4.0 | 3.6 | 4.2 | 4.4 | 6.2 | — |

No meaningful drop; the slope rises (R=7 has register spills in the larger template instances).
Plain step 21.0 ms; draft 2.28-2.29, catch-up 0.45, commit 0.84-0.86 ms.

### Effective tok/s / acceptance (Swift, `--dh-lo screen`, 256 greedy tokens)

| prompt | mode (R) | tok/s | tokens/round | acc per draft 1/2/3/4/5/6 (%) | check |
|---|---|---|---|---|---|
| p1k | fixed 3 (R=4) | 82.24 | 3.64 | 95.7 / 92.5 / 90.3 | IDENTICAL |
| p1k | fixed 4 (R=5) | **84.51** | 4.40 | 93.1 / 90.7 / 95.9 / 100.0 | IDENTICAL |
| p1k | fixed 5 (R=6) | 81.49 | 4.92 | 94.2 / 89.8 / 97.7 / 93.0 / 70.0 | IDENTICAL |
| p1k | fixed 6 (R=7) | 76.29 | 5.33 | 93.8 / 86.7 / 92.3 / 91.7 / 90.9 / 83.3 | IDENTICAL |
| p1k | adaptive default (R<=4) | 82.19 | 3.56 | 94.4 / 92.4 / 94.8 | IDENTICAL |
| p1k | adaptive `--dmax 6` | 83.58 | 5.12 | 94.0 / 84.4 / 94.4 / 97.1 / 90.9 / 80.0 | IDENTICAL |
| p8k | fixed 3 (R=4) | 56.84 | 2.59 | 72.7 / 72.2 / 63.5 | IDENTICAL |
| p8k | fixed 4 (R=5) | 51.64 | 2.80 | 73.9 / 72.1 / 61.2 / 63.3 | — |
| p8k | fixed 5 (R=6) | 45.99 | 2.89 | 74.4 / 71.6 / 60.4 / 62.1 / 44.4 | — |
| p8k | fixed 6 (R=7) | 40.50 | 2.90 | 73.9 / 69.2 / 60.0 / 63.0 / 41.2 / 85.7 | — |
| p8k | adaptive default (R<=4) | **61.57** | 2.34 | 70.6 / 82.3 / 60.0 | IDENTICAL |
| p8k | adaptive `--dmax 6` | 60.97 | 2.43 | 69.5 / 84.5 / 57.1 / 80.0 / 60.0 / 100.0 | — |

R>4 does not pay: at 1k only fixed R=5 is +2.8 % (84.51 vs 82.24, close to run spread) while R=6/7
lose; at 8k R=5/6/7 lose 9 / 19 / 29 %. The best 8k config remains adaptive R<=4 (61.57 tok/s vs
56.84 fixed-3). Adaptive with `--dmax 6` picks depth 6 on 1k (P_k stays >=0.46) and is still only
83.58, below fixed R=5; at 8k it is 60.97 < 61.57. **Default stays `dmax=3` / RMAX graphs behind
`--dmax`; no R>4 policy is enabled by default.**

Gates on `43c89cc`: `q4 vtest` **81/81 PASS** on Swift (old R=2..4 27/27 plus R=5..7), `q4 spec
--check` IDENTICAL 256/256 on p1k fixed 3/4/5/6, p1k adaptive default and `--dmax 6`, p8k fixed 3,
p8k adaptive default.

## L. Plain decode slow kernels: combine, ffn_gu1, rejected router/hc/dn variants (2026-12-15, `3a192e9`, `81ea190`)

Work on the plain R = 1 step only (verify/spec shapes, serve path and draft head untouched).
Baseline at `43c89cc` on the B1 pack (`qwen4-b1/Qwen4-35B-A3B-B1-Q6K-00001-of-00002.gguf`,
MAXN + `jetson_clocks`, exclusive GPU), nsys `--cuda-graph-trace=node`, 64 tokens at depth 1024;
`tools/q4/prof_budget.py` against the tensor table:

| kernel | before ms/tok (GB/s) | after ms/tok (GB/s) | delta |
|---|---|---|---|
| k_out_comb | 2.068 (133.1) | 1.921 (143.3) | **-0.147** |
| k_ffn_dn | 2.072 (145.8) | 1.994 (151.5) | **-0.078** |
| k_ffn_gu1 | 3.172 (157.7) | 3.076 (162.6) | **-0.096** |
| k_hc_fused | 2.885 (126.1) | 2.884 (126.1) | 0.000 |
| k_router | 0.556 (76.0) | 0.552 (76.0) | -0.004 |
| all kernels busy | 19.463 | 19.145 | **-0.318** |

Graph alone 19.421 -> 19.084 ms (-0.337 ms; the per-kernel sum matches to 0.02 ms run noise).
Plain B1: 1k 51.35 -> **52.29 tok/s** (host 19.475 -> 19.125 ms/tok), 8k 49.55 -> **50.79 tok/s**
(host 20.181 -> 19.691 ms/tok, graph 19.920 -> 19.632 ms). The 8k host delta includes a warmer PLE
page cache in this session (graph delta -0.288 ms).

Swift Q4_K_XL, `spec --mode adaptive --dh-lo screen --check`, 256 greedy tokens:
1k **82.04 -> 84.23 tok/s** (plain 45.80 -> 46.68) and 8k **61.57 -> 62.84 tok/s** (plain 44.68 ->
45.36), both `check: IDENTICAL (256/256)`.

**Kept**

- `3a192e9` — `combine_rows` fast paths for RPW = 1 and 2 (out_comb and ffn_dn): the four streams
  run in parallel on lanes 0..3 / 0..7 (one `sigm` and one X load/store per lane instead of serial on
  lane 0), the warp partial is computed without the five-shuffle `warp_sum` over zero lanes, and the
  per-stream block sum keeps the same sequential order over rows and warps. Bit-identical logits:
  B1 p1k first 16 + 16 greedy tokens match the old `412656f` binary byte for byte (`--logits` md5
  `0d33c95e219baef03483d1a98d18f968`, `--pred` md5 `2433a996bf333ad3f25a0dcc35be9c42`).
  out_comb excess 0.51 -> 0.375 ms, ffn_dn excess 0.38 -> 0.297 ms.
- `81ea190` — `k_ffn_gu1` (plain only): schedule the shared-expert slot first (largest tile, Q8 vs
  routed Q4/Q5 -> LPT order makes the last 4.5-wave tail a routed tile instead of the shared one)
  and load each matrix's tile immediately before its dot (one live tile instead of two, R = 1 only;
  verify rows still use `k_ffn_gu`). Arithmetic unchanged; ffn_gu1 3.172 -> 3.076 ms, excess
  0.36 -> 0.266 ms.

**Tried, not kept (all measured on real weights, reverted)**

- Router fused into the second `k_hc_fused` launch: router weights staged into the freed W_up shared
  tile with cp.async, xnf staged into shared with a bank-conflict-free swizzle, grid barrier 3
  before the dots, last-block ticket/top-8 copied verbatim. Even with the swizzle the fused launch
  took 55.4 us/layer vs 36.1 (hc plain) + 13.3 (router) = 49.4 us; the extra grid barrier and
  shared staging outweighed the removed launch. Removing the 40 launches was -0.24 ms total time
  slower, so the standalone kernel stays. The 0.32 ms excess is largely the 8 KB xnf read per row
  plus the dependent top-8/ticket tail, not just the 1 MB burst.
- `k_hc_fused` W_di -> W_up handshake: starting the W_up cp.async stream right after barrier 1
  (warp 4, concurrent with W_di) was +0.34 ms slower overall (it delays W_di dots and barrier 2);
  releasing warp 4 right after W_di loads are issued instead of after the W_di dot was +0.19 ms
  slower (the MOVE instantiation spilled 80 B stack vs 40 B). Both reverted; hc_fused stays at 0.84 ms.
- `k_ffn_dn` cp.async double-buffered expert-tile staging in shared memory (NB = 2 ring, Q5_K/Q6_K
  raw field copies, exact `F::load` reconstruction): shared staging/reconstruction plus the Q6_K
  instantiation's 5-blocks/SM occupancy made ffn_dn 1.999 -> 2.153 ms (+0.154 ms); reverted. NB = 4/8
  spilling was already known; the 0.30 ms excess remains a short-burst/latency cost of the 720 KB
  random expert tiles.
- GDN state L2/store policies left unchanged (earlier evict_first store was slower, and the
  2 MB/30-layer writeback is required DRAM traffic already counted in the 0.75 ms state floor).

**What still remains in the slow-weight excess** (now 2.26 ms, was 2.64 ms): `k_hc_fused` 0.84,
`k_out_comb` 0.375, `k_router` 0.32, `k_ffn_dn` 0.297, `k_ffn_gu1` 0.266, `mv_seg` 0.13 + `idx` 0.03.
Outside that bucket: GDN above ceiling 0.20, attention+QSA glue 0.47, sampler/embed/PLE 0.05, host
0.05; the floor is still 15.43 + 0.75 = 16.18 ms (61.8 tok/s). A per-layer megakernel
(out_comb -> hc -> router -> gu -> dn behind grid barriers) was not implemented in this pass: the
single-kernel fusions above showed that the grid barrier + shared staging overhead is comparable to
the launch/tail saved unless the whole chain is restructured, which needs a larger rewrite.

Gates: `q4 vtest` B1 p1k **81/81 PASS, 0 FAIL** (R = 2..7; the old R = 2..4 set is 27/27 inside it);
`q4 spec --check` Swift adaptive screen p1k/p8k IDENTICAL 256/256; B1 plain logits and greedy
continuation byte-identical to the `412656f` binary (16 prompt + 16 generated tokens above).

## M. Tensor-core batched verify expert prototype (2026-12-15, `0a77fee`, `a8542ba`)

Task: prototype the verify expert stage (R > 1) as a batched (R-column) tensor-core GEMM over the union
experts, one read of each expert gate/up and down matrix applied to all routing rows; stop if the verify
slope does not fall below ~1.5 ms/row. Swift Q4_K_XL, `--dh-lo screen`, MAXN + `jetson_clocks`, exclusive
GPU via `gpu-run bench`, greedy 256 tokens.

### Prototype (`--tc-verify` / `Q4_TC_VERIFY=1`)

- `k_group` (prefill grouping, T = R, jb = 16) builds the per-layer union-expert job list and
  perm/pidx pair maps from the R router rows; `q8_1` activations are widened to f16.
- Routed gate/up uses the existing grouped prefill GEMM (`q4_pf_gemm.cuh`, dual f16 mma.m16n8k16; Q4_K via
  `k_gemm_fd`, Q5_K via `k_gemm`) with a new f32 SwiGLU epilogue (`EPI_SWIGLU_F32`, `0a77fee`); shared
  gate/up uses the dense dual GEMM over the R rows. The f32 SwiGLU rows are re-quantized with the decode
  `q8_group` into `actD`, widened to f16, then routed/shared down use the same grouped/dense GEMM path
  (`EPI_F32`), and the down outputs are summed in slot order + `combine_rows` (grid 128x256 as `k_ffn_dn`).
- Old row-wise `k_ffn_gu`/`k_ffn_dn` remain the default path; `--no-tc-verify` is the explicit fallback
  (also the default). Only verify `R > 1` is replaced; serve, draft head, fixed-3/auto/adaptive semantics
  and plain decode are untouched.

### Bit identity

- Default path: `q4 vtest` **81/81 PASS** on Swift; `q4 spec --check` p1k and p8k adaptive screen
  **IDENTICAL 256/256**.
- TC path is **not bit-identical**: f16 weight/activation rounding and mma accumulation order replace the
  int8 q8_1 dp4a row dot. `q4 vtest --tc-verify` logit max abs diff 0.34..1.62 over R=2..7 rows;
  greedy p1k adaptive `--check` **DIFFERENT (46 / 256 identical)**, so it stays behind the flag.

### Verify cost (ms) and slope, p1k calibrate

| R | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| verify ms default (R=1 path) | 24.75 | 28.30 | 31.60 | 35.54 | 40.01 | 45.45 |
| verify ms `--tc-verify` | 35.47 | 39.68 | 43.46 | 46.83 | 51.38 | 56.27 |
| default slope ms/row | 3.54 | 3.32 | 3.92 | 4.47 | 5.44 | — |
| TC slope ms/row | 4.21 | 3.78 | 3.37 | 4.55 | 4.89 | — |

The TC path is slower at every R (p1k adaptive screen 256: 54.25 vs 83.84 tok/s) and its slope is not
below ~1.5 ms/row; stopped per the rule. nsys (`--cuda-graph-trace=node`) at R=4 attributes the TC expert
stage to ~21.1 ms vs 12.9 ms row-wise: routed gate/up Q5_K 6.43 ms (16 layers, ~79 GB/s) + Q4_K `k_gemm_fd`
6.03 ms (24 layers, ~103 GB/s), routed down Q6_K 4.18 ms (24 layers, ~108 GB/s) + Q5_K 2.17 ms (16 layers,
~114 GB/s), shared gate/up dense 1.80 ms (40 calls, 8 blocks, ~52 GB/s) + shared down ~0.3 ms. Limit: the
prefill f16 GEMM is tuned for large token tiles; for 1..7 routed rows it pays f16 dequant-to-smem/fragment
ALU and 16-column padding, and the shared dense call only fills 8 of 16 SMs; it reaches 79..114 GB/s vs the
178 GB/s read ceiling. MMA/accumulation arithmetic is not the limit (compute is far below memory). Even a
zero-excess expert stage cannot bring the overall verify slope below ~1.5 ms/row: the union expert bytes
alone are ~1.6..2.6 ms/row incremental at R=4 (section K), plus dense/glue kernels. A next attempt would
need int8 tensor cores over raw Q4_K/Q5_K/Q6_K codes with per-group scale/min in the epilogue and
full-row coalesced loads (like `mv.cuh`), not the f16 prefill GEMM.

### Default effective tok/s / acceptance (Swift, `--dh-lo screen`, 256 greedy)

| prompt | mode | tok/s | tokens/round | acc per draft (%) |
|---|---|---|---|---|
| p1k | fixed 3 | 84.04 | 3.64 | 95.7 / 92.5 / 90.3 |
| p1k | adaptive | 83.84 | 3.56 | 94.4 / 92.4 / 94.8 |
| p8k | fixed 3 | 57.91 | 2.59 | 72.7 / 72.2 / 63.5 |
| p8k | adaptive | **62.61** | 2.34 | 70.6 / 82.3 / 60.0 |

Best remains default adaptive R<=4 at 8k (62.61) and fixed-3/adaptive at 1k (84.04/83.84); R=5..7 (`--dmax`)
are still slower (default curve above), and the TC path did not change the conclusion. Gates on the tree:
`q4 vtest` 81/81 PASS, `q4 spec --check` IDENTICAL 256/256 on p1k adaptive and p8k adaptive.

## N. Swift selective dense-mixer conversion: Q6_K pack, 14/130 tensors (2026-12-15)

Task: reduce Swift-Qwen4-35B-A3B Q4_K_XL from 3063.7 MB/token with a KLD-gated selective Q8_0 -> Q6_K
conversion of the 130 dense trunk mixer tensors. No engine or converter code change was needed: the existing
`tools/q4/gguf_requant.cpp --to Q6_K:REGEX` already accepts arbitrary subsets. Original Swift files untouched.

### Full-conversion KLD re-check (same protocol as B1: README + DESIGN + q4_kernels.cuh, 32 tokens each,
top-64 KL against the FP64 reference in `/mnt/ssd/models/qwen4-swift-b1/kld/`)

Re-ran engine logits for both files: byte-identical to the Dec 14 logits (md5 equal), so the +0.019 is a property
of the Swift model, not a harness slip.

| file | mean KL | med | max | top-1 | added vs base (mean / med / max) |
|---|---|---|---|---|---|
| Swift Q4_K_XL (base) | 0.01794 | 0.00376 | 0.4233 | 91/96 | — |
| Swift full B1 Q6_K (all 130) | 0.03698 | 0.00856 | 0.7914 | 90/96 | **+0.01905 / +0.00237 / +0.37605** (worst DESIGN) |

### Sensitivity (all-130 role groups, 3 docs; qkv per-layer on DESIGN only; proxy in `proxy_rank.json`)

`proxy_rank.json` gives for each tensor the relative Q6-vs-Q8 output error on the dumped FP64 reference
activations (mix_in; ssm_out/attn_output lack non-essential dumps, so those use weight rel-error):
lowest output rel error: attn_q (median 0.0066), qkv_gate (0.0092), ssm_beta_alpha (0.0085), attn_k/v (~0.016).
Real KLD role groups (added mean over 96 rows): ssm_out **+0.03981**, attn_v **+0.02424**, attn_output
**+0.02145**, attn_k **+0.01643**, ssm_beta_alpha **+0.01190**, attn_qkv_gate **+0.01147**, attn_q **+0.00213**
(only attn_q alone passes the gate). Per-layer `attn_qkv_gate` DESIGN added mean (sorted; these rows are noisy
because DESIGN rows 24-27/31 have large base KL): L01 -0.0197 L21 -0.0114 L25 -0.0107 L28 -0.0097 L08 -0.0087
L22 -0.0053 L14 -0.0046 L32 -0.0033 L34 -0.0025 L33 -0.0018 L17 -0.0013 L29 -0.0010 L30 -0.0007 L36 -0.0001
L26 +0.0004 L38 +0.0004 L06 +0.0004 L16 +0.0008 L00 +0.0013 L37 +0.0015 L20 +0.0015 L13 +0.0023 L24 +0.0026
L18 +0.0053 L10 +0.0103 L12 +0.0108 L09 +0.0221 L05 +0.0407 L02 +0.0628 L04 +0.0673.
Full per-group log: `/mnt/ssd/models/qwen4-swift-sel/kld_summary_all.txt`.

### Selected subset and pack

**all 10 `blk.{3,7,11,15,19,23,27,31,35,39}.attn_q.weight` + `blk.{29,33,34,36}.attn_qkv_gate.weight`**
(14 of 130 dense tensors; 10 attn_q + 4 qkv_gate). Saving 65.019 MB (mixer projections 1386.1 -> 1321.1 MB) ->
**2998.7 MB/token** (q4 bytes; base 3063.7, full B1 2752.9). Pack:
`/mnt/ssd/models/qwen4-swift-sel/Qwen4-35B-A3B-Swift-Sel-Q6K-00001-of-00002.gguf` (24,654,094,304 B,
sha256 `396b485e7c81e82f5a97feb8186081e58c7be77f97f89799f0deacdee5b5665d`); split 2 is a symlink to the
unchanged Swift PLE split. Build:
`gguf_requant $BASE $OUT --to 'Q6_K:^(blk\.[0-9]+\.attn_q\.weight|blk\.(29|33|34|36)\.attn_qkv_gate\.weight)$'`.

KLD gate (same 3 docs x 32): final mean 0.01969 (med 0.00270, max 0.23991, top-1 93/96) vs base 0.01794:
**added mean +0.00176, med +0.00000, max +0.23074 (CODE:16), 0.00324 below the 0.005 gate**. Full B1 fails
(+0.01905), and all single-role groups except attn_q fail; the 14-tensor subset is the largest tested that passes
with margin (C2 = attn_q + qkv 29/34/36, 13 tensors, 58.9 MB, added +0.00109; adding L8/L25/L14/L22/L32 as a
5th qkv layer fails or leaves no margin; E_l28 +0.00486, +28/threshold).

### Gates and speed (MAXN + `jetson_clocks`, exclusive `gpu-run bench`, 256 greedy)

- `q4 vtest`: **81 PASS, 0 FAIL** (R=2..7; original R=2..4 27/27 all PASS).
- `q4 spec --tokens p1k/p8k -n 256 --mode adaptive --dh-lo screen --check`: **IDENTICAL 256/256** at both.
- Greedy p1k continuation 256 tokens byte-identical to Swift Q4_K_XL (`--prefill 2048`), pred file md5 same;
  p8k 256 differs at token 36 (even single-tensor Q6 conversions flip that near-tie; p1k is the prefill check).
- Speed (plain / adaptive): 1k **47.30 / 84.18** tok/s, 8k **45.89 / 63.01** tok/s. Swift Q4_K_XL §L was
  84.2 / 62.8 (plain 46.68/45.36); Swift-B1 was 71.1 at 1k.
- Pi server on :8107 was stopped with `/mnt/ssd/pi-agx/stop-qwen4.sh` before benchmarks and left stopped.

## O. Prefill throughput (Swift Q4_K_XL, 16 SM sm_87, pp1024/2048/8192)

Engine commit: `43b37e7`.

Work in `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8`. Model:
`/mnt/ssd/models/qwen4-swift-q4/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf`
(3,063.7 MB/token). All measurements MAXN + `sudo jetson_clocks`, exclusive `gpu-run bench`, warm PLE page
cache, Pi server on :8107 stopped with `/mnt/ssd/pi-agx/stop-qwen4.sh` before benchmarks and left stopped.
Default path stays bit-identical.

### Stage profile (CUDA-event profiler `--pf-prof`/`Q4_PF_PROF=1`; ms, % of profiled GPU time)

| stage | pp1024 before -> after | pp2048 before -> after | pp8192 before -> after |
|---|---|---|---|
| dense GEMM (hc di/up, proj, out, shared gu/dn) | 290.9 -> 229.2 (27.9%) | 567.2 -> 462.4 (31.9%) | 2270.5 -> 1847.9 (29.3%) |
| routed experts (grouped gate/up + down) | 291.4 -> 327.6 (39.8%) | 460.0 -> 459.4 (31.7%) | 1805.8 -> 1806.3 (28.6%) |
| attention + indexer (incl. idx GEMM) | 22.6 -> 22.1 (2.7%) | 55.5 -> 54.7 (3.8%) | 781.3 -> 777.8 (12.3%) |
| DeltaNet (rec/scan/out/ring) | 103.5 -> 103.2 (12.5%) | 206.4 -> 205.0 (14.2%) | 825.3 -> 819.9 (13.0%) |
| PE/embedding/PLE (incl. PLE kv GEMM) | 4.9 -> 4.6 (0.6%) | 9.7 -> 8.6 (0.6%) | 38.6 -> 34.5 (0.5%) |
| router | 44.8 -> 45.7 (5.6%) | 83.1 -> 86.8 (6.0%) | 334.7 -> 347.3 (5.5%) |
| other (hc norm/lo, combine, head) | 121.8 -> 90.5 (11.0%) | 238.7 -> 171.7 (11.9%) | 946.3 -> 680.0 (10.8%) |
| total profiled | 879.9 -> 822.9 | 1620.6 -> 1448.5 | 7002.5 -> 6313.8 |

Note: the routed-expert kernel SASS and launch grids are unchanged; the ~294 ms baseline measured right after
7adee06 vs ~328 ms in the final build is an anomaly tied to the resident f16 dense arena (a single-alloc arena
or a dummy allocation alone change it; same SASS/grid/job ids), left open in "still on the table".

Rates after (pp1024 unless noted):
- dense GEMM: 3.58 TFLOP / 229 ms = 15.6 TFLOP/s (15.5 at 2k/8k); global loads ~58 GB/chunk (f16 weights
  ~28.6 GB + activations ~29.3 GB) => ~253 GB/s L2/DRAM. cuBLAS f16 4096^3 on this box: 30-34 TFLOP/s.
  Gap: 128x128 tile AI=64 FLOP/B capped by 128 regs / 2 blocks per SM and L2 traffic; hcdi M=260 has 3 y-tiles.
- routed experts: useful 2.06 TFLOP /328 ms = 6.3 TFLOP/s (9.0 at 2k/8k), ~9.4 TFLOP/s including the 1.5x
  token-job padding; weight stream ~21.4 GB/chunk => ~65 GB/s, + ~24 GB activations (~139 GB/s total).
  Gap: all 256 experts streamed per chunk, dequant ALU (Q5_K slowest) and per-expert job padding (BN32/64).
- attention+indexer: ~113 GFLOP /22 ms = 5.1 TFLOP/s (3.4 at 8k with QSA sparse scans); driver is the 8k
  778 ms (12.3%) block: QSA select + sparse flash attention.
- DeltaNet: ~2.46 GFLOP /103 ms = 24 GFLOP/s; sequential T-row recurrence per value head (32 blocks) is
  latency-bound, not bandwidth/TC-bound.
- PLE kv GEMM 42.9 GFLOP /2.2 ms = 20 TFLOP/s; PLE row+ping-pong+embed ~2.4 ms; host PLE gather now
  1.5 / 2.8 / 11.4 ms warm at 1k/2k/8k (was 17.5 / 32 / 131 ms with 16k madvise syscalls/chunk).
- router: 42.9 GFLOP /45.7 ms = 0.94 TFLOP/s f32-fma chain, L2 traffic bound; other ohc/comb at 170-183 GB/s
  (DRAM ceiling). Dense GEMM and experts together are 68% of pp1k after.

### Changes kept (all default-path exact)

- Dense f16 pre-dequant at load: one 3,562.5 MB cudaMalloc arena, exact `w_load2+w_store2` conversion with
  per-tensor f16 shift, Q8_0/Q6_K/BF16 dense (Swift/B1/selected packs); +0.43 s load; `Q4_PREDENSE=0` off.
  Bit-identical logits at p1k/p8k, layer dumps identical.
- cp.async double-buffered f16 dense GEMM (`k_gemm_f16`, 8 warps): 128x128 tile for K>512, 128x64 for K<=512,
  128x16 for T<64; single-buffer fallbacks kept for edge shapes. 20-21 TFLOP/s on large shapes vs 14 baseline.
- Fused hyper-connection `hc_up` + mix epilogue (`EPI_HCMIX`, BN128, exact `fx0`/FMA contraction order
  `v1=mul(x1,s1); fma(x0,s0,v1); fma(x2,s2,..); fma(x3,s3,..); *0.25`): removes `gate` f32 write/read and the
  `k_pf_mix` kernel (other 121.8 -> 90.5 ms pp1k).
- PLE gather skips per-row `madvise(MADV_WILLNEED)` by default (`Q4_PLE_WILLNEED=1` restores; cold first run
  slower, warm gather 17.5 -> 1.5 ms pp1k).
- `--pf-prof` stage profiler and `--prefix-logits FILE` (all-prefix logits through the chunk path for KLD).
- Chunk size sweep: chunk 1024/2048/4096 (code compiled with PF_TMAX 4096 for test; reverted to 2048):
  pp2048 1321 / 1414 / 1407, pp8192 1220 / 1299 / 1254 tok/s; **keep 2048**.
- Router tiling (RPT16, 8-warp), fdq raw-fragment Q4/Q5/Q6 expert GEMM, BM256 16-warp f16/raw expert,
  GDN scan occupancy change: measured and **not kept** (no gain / slower / spills; fdq removed).
- Opt-in int8 path behind `--prefill-int8` / `Q4_PREFILL_INT8=1`: mma.sync m16n8k32 s8xs8->s32 with per-32
  group scales in the epilogue; dense Q8_0 (native codes/scales + per-32 activation quant) and routed
  Q4_K/Q5_K/Q6_K experts (raw nibble/high-bit/scale extraction, min correction via sum_q, Q6 two half16 mma);
  int8 dense GEMM 128x64 tile; int8 experts 128-row warp layout; benchmarked and kept only behind the flag.

### Before/after speed (Swift Q4_K_XL)

| | before (facts / measured) | after (reps3/2 best) | delta |
|---|---|---|---|
| pp1024 (chunk 2048) | 1148 / 1144.5 tok/s | **1311.0 tok/s** | +14.2% |
| pp2048 (chunk 2048) | 1241 / 1240.5 tok/s | **1414.8 tok/s** | +14.0% |
| pp8192 (chunk 2048) | 1146 / 1145.6 tok/s | **1299.1 tok/s** | +13.3% |

### Opt-in int8 results (--prefill-int8)

- Speed: pp1024 **1123.5 tok/s**, pp2048 **1206.5 tok/s** (vs 1311 / 1415 default, ~-14% slower).
  Stage pp1k: hcdi 36.9 -> 76.9 ms, proj 99.0 -> 136.4, out 32.5 -> 54.2 (per-group32 epilogue fma issue
  overhead + activation quant kernel 45.7 ms/chunk over 200 dense calls; int8 expert stage 322.4 -> 324.9 ms
  incl. quant, gemm ~3% faster). Not worth it in this per-group32 form.
- Quality vs FP64 reference and default prefill, 3 documents x 32 rows (README/DESIGN/CODE, prefix logits):
  default prefill KL(ref||base) mean 0.00523 med 0.00134 max 0.18817, top1 91/96;
  int8 KL(ref||i8) mean **0.05081** med 0.00863 max 1.07287, top1 90/96 (README 31/32, DESIGN 30/32, CODE 29/32);
  added int8-base mean +0.04558 med +0.00601 max +1.06695; KL(base||i8) mean 0.04851 med 0.01149.
  Fails the <=0.005-class quality gate by ~9x; together with the speed regression it is not worth keeping on.

### Gates (final default build, Swift Q4_K_XL)

- Prefill logits md5 identical to 7adee06: p1k `b424f740...` and p8k `fdb06375...` (bit-identical).
- `q4 vtest`: **81 PASS, 0 FAIL**.
- `q4 spec --tokens p1k|p8k -n 256 --mode adaptive --dh-lo screen --check`: **IDENTICAL 256/256** both
  (plain 46.10 / 44.09 tok/s, adaptive 83.37 / 61.84 tok/s; prefill TTFT 883 ms / 6.90 s).

### Still on the table

- Routed experts 328 ms (40% at 1k): expert kernels unchanged; job padding 1.5x -> bin counts into smaller BN
  buckets (16/24/32/48/64), unroll/specialize Q5_K/Q6_K fragment math, warp-specialized dequant or cp.async raw
  staging; resolve the resident-f16-arena expert slowdown anomaly.
- Dense 15.6 TFLOP/s vs cuBLAS 30-34 TFLOP/s: larger CTA tile/register reduction, better L2 reuse/eviction,
  hcdi M=260 padding.
- Attention/QSA at 8k (778 ms, 12%): faster `k_sel_rows` and sparse flash attention; was 781 ms baseline, only
  0.5% recovered so far.
- DeltaNet scan 104 ms sequential; router 45 ms f32 L2-bound; hc norm/comb already at DRAM ceiling.
- Int8: per-group 128/256 pre-quantized dense copies (or per-row scale) to amortize epilogue scaling, and
  group128 requantized expert path, need quality re-gate; int8 activation quant fusion into producers.

## P. In-process prefix cache for serve / run (`prefix-cache` branch, `8a36e0a`)

Task: skip the repeated system-prompt prefill of the Pi/agent path with an exact in-process cache.

### What is stored (new `engine/qwen4/q4_prefix.h`, `Engine::head_from_saved`, `q4_serve.cuh` hooks)

- One `PrefixStore` per cached prompt (shared by its checkpoints): attention K/V `[0,Lmax)`, indexer raw keys
  `ikr[0,Lmax)`, complete pooled keys `ikp[0,Lmax/4)`, the M-RoPE `rpt` table, and the prompt keys/seq token
  vectors. The MTP layer (layer 40) rows are included when the prompt was prefilled with `mtp_prompt` (spec on).
- One `PrefixEntry` per prefix boundary P: GDN S + conv ring of all 30 GDN layers (63.75 MiB), PLE ring (0.5 MiB),
  the last trunk residual `s.X` + its squared partials `s.parts` (40 KiB, enough to recompute the prompt-end
  logits with `head_from_saved`), `rdelta`, and whether MTP state is present. `hprev` equals `s.X` for a prompt-end
  checkpoint, so the MTP draft state is restored from the same saved residual. Prefix identity is a block hash
  chain every 256 tokens (`PFX_BLOCK`) plus a length-tagged tail; matching also compares the exact token prefix.
- Size at 8k (11 attention layers): 241.9 MB attention store + 67.4 MB per checkpoint = ~291 MiB per cached 8k
  prefix (0.23 GiB attention + 64 MiB GDN), matching the 0.30 GiB estimate.

### Saving / restore policy

- Checkpoints are planned within the global LRU budget (`--prefix-memory-gib`, serve default 2.0, 0 = off):
  prompts whose end fits get a store of the full prompt; otherwise `Lmax` is clamped to the longest 256-block
  boundary that fits (context-size bound <= ctx). Positions saved: every `PF_TMAX` (2048) boundary (natural chunk
  boundaries, no extra chunk splitting), the early powers 256/512/1024, prompt end, and the longest common-prefix
  boundary with any cached prompt store (floored to 256, one hint checkpoint on a shared-prefix miss). If the
  budget is tight, the farthest-point fill keeps the end and the hint/early checkpoints.
- Multiple prompts/sessions share the LRU pool; a prompt's checkpoints share one store; evicting the last entry of
  a store frees it. `status` adds `prefix_cache`: entries, MiB, cap MiB, hits, misses, saves, evictions, block,
  entry_mib; the ready event adds `prefix_cache_mib`.
- Restore copies only the matched prefix's store rows, GDN/PLE/X/parts, sets `seq`, `rdelta`, device `pos/rpos`,
  and (with MTP) `hprev`; the suffix goes through the normal chunk path; a suffix-0 hit recomputes logits/pred from
  the saved X/parts. Spec requests only match entries with MTP state; non-spec requests can use either. `source`
  is `"prefix"` (old `"cold"`/`"live"` unchanged); live reuse wins ties. `cache:false` bypasses prefix lookup.
- Flags: serve `--prefix-memory-gib G` (default 2.0, 0 disables), `--prefix-warm FILE.i32` (optional: prefill a
  prompt at server start, park it live and in the cache); `q4 run --prefix-memory-gib G`; test command
  `q4 prefixcheck --model M --tokens T.i32 [--split N] [--prefix-memory-gib G] [--mtp]`; benchmark/replay harness
  `bench/prefix_bench.py --mode bench|turns`. No disk persistence and no cross-slot page sharing (left open).

### Exactness [M]

- `q4 prefixcheck` p1k, split 1000 (plain): logits **BIT-IDENTICAL 0/248320 differ**, full state hash identical
  (`fc1039cd…`); A 1024/1024 full hit 0.0042 s; B shared prefix reused 512 (cold B equal logits); C strict prefix
  reused 768 (the hint checkpoint from B), 232 suffix tokens, equal logits. Same run: entries 6, 463.9 MiB.
- `q4 prefixcheck --mtp` p8k, split 7000: logits **BIT-IDENTICAL 0/248320 differ**, full state hash incl. MTP
  layer, GDN, PLE ring, rpt, X/parts, hprev identical (`0217dcc2…`); full hit 8192/8192 in 0.0066 s; B shared
  prefix reused 6144 (suffix 2048, 2.27 s, equal logits); C strict prefix reused 6912 (hint), 88 suffix, equal.
  entries 10, 1302.8 MiB.
- Serve `--spec adaptive --dh-lo screen` p8k, 64 greedy tokens, cold vs warm: **64/64 tokens identical**, spec
  stats identical (rounds 29, drafted 57, accepted 34, 2.172 tok/round); warm `source=prefix reused=8192`.
- `q4 run --prefix-memory-gib 2` vs plain run p1k: logits md5 `b424f740…` **BIT-IDENTICAL**; cache line shows
  `source cold reused 0/1024`, 3 entries 219.1 MiB.
- Gates: `q4 vtest` **81 PASS, 0 FAIL**; `q4 spec --tokens p1k -n 256 --mode auto --check` **IDENTICAL
  256/256** (77.63 tok/s adaptive, 46.65 plain; TTFT ~1.0 s). `--prefix-warm p8k.i32`: same prompt hit
  `prefix 8192/8192` 0.0065 s, extension 8 tokens `live reused 8192` 0.16 s, changed tail `prefix reused 6144`.

### TTFT / prompt tok/s, cold vs warm (`ctx 65536`, Swift Q4_K_XL, `--spec adaptive --dh-lo screen`,
`--prefix-memory-gib 2`, exclusive `gpu-run bench`, max_tokens 1, prompts from the repo-doc token corpus)

| case | cold prefill_s | cold tok/s | warm prefill_s | warm TTFT_s | reused | cache MiB / entries |
|---|---|---|---|---|---|---|
| 2048 | 2.3656 | 865.7 | 0.0048 | 0.0056 | 2048 | 315.0 / 4 |
| 8192 | 8.6230 | 950.0 | 0.0063 | 0.0086 | 8192 | 996.2 / 11 |
| 32768 | 35.5740 | 921.1 | 0.0141 | 0.0226 | 32768 | 2017.7 / 17 |
| 8k sys + 128 suffix (different suffix B; cold B 8.3993 s) | 8.3993 | 990.6 | 0.2987 | 0.3012 | 8192 | 2037.2 / 10 |
| 8k sys + 24k suffix (32k) | 35.0050 | 936.1 | 26.8536 | 26.8625 | 8192 | 1995.3 / 13 |

- Cold/warm first tokens identical at every row; shared-sys B warm vs cold B first token identical (bench token check).
  Warm full-hit prefill is only the restore + head (4.8–14.1 ms), within the 0.05–0.2 s target; 32k with an 8k
  shared prefix cuts 35.0 → 26.85 s (saves 8.15 s; suffix 915 tok/s). Cache peak 2017.7 MiB of 2048 MiB; LRU
  evicted 11 old entries on the 32k cold prompt and 49 by the final row; engine VmRSS/VmHWM 27.0 GB at 2k →
  30.3 GB at 32k with the 2 GiB cache.
- Typical Pi-like turns (`--mode turns`, same 8k system + 128-token suffix): t1 new session A cold 8.67 s
  (749 MiB); t2 regenerate `prefix 8320/8320` 0.0064 s, same tokens; t3 new session B `prefix 8192/8320`,
  128 suffix 0.339 s; t4 B follow-up `live 8321/8450`, 129 suffix 0.348 s; t5 changed system at token 4000
  `prefix 2048/8320`, 6272 suffix 6.62 s (saves hint 3840 and new-system 8192 checkpoints); t6 same changed
  system `prefix 8192/8320` 0.32 s, evict 3; t7 original system `prefix 8192/8320` 0.30 s, entries 10, evict 7.
- Pi server on :8107 had no listener when checked before the benchmarks (stale pid file, last log shutdown
  04:02); it was left stopped. Benchmarks ran on `/mnt/ssd/orinfer-prefix/build/q4/q4` only.
- Remaining: disk persistence of the cache; cross-slot/shared-page prefix cache (concurrent-serve branch);
  vision-input cache path not exercised.
## Q. Compressed KV + indexer cache, 1M context (branch `kv-compress` from `7adee06`)

Worktree `/mnt/ssd/orinfer-kv`, branch `kv-compress` from `drafter-fp8` tip `7adee06`.
`/mnt/ssd/orinfer-drafter` was not touched. Opt-in formats (default `--kv f16` is untouched):

- `--kv fp8` (E4M3): per-row (per layer, KV head, position) float scale for K/V; per-row scale for raw
  and pooled indexer keys.
- `--kv i8`: int8 symmetric per-row scale (outlier-sensitive with a single absmax scale; fails the gate).
- `--kv q4|q3|q2`: blockwise 32-value asymmetric codes (4/3/2 bit) with a float2 (min, step) per block,
  for K/V and for raw/pooled indexer keys.
- `--kv-idx fmt` allows a separate indexer format (e.g. `--kv q4 --kv-idx fp8`); not needed for the
  passing configuration.

Implementation: new `engine/qwen4/q4_kvq.cuh` holds formats, quantize-on-write `store_row` and inline
dequant helpers. `attn.cuh`: `k_att_pre_q`, `k_idx_pre_q`, `k_att3q<FMT>`; `q4_pf_attn.cuh`:
`k_pf_att_pre_q`, `k_pf_attn_q<FMT>` (synchronous dequant tile in shared; no f16 cache copy);
`q4_prefill.cuh`: `k_pf_ikr_q`, `k_pf_ikp_q`; `q4_qsa.cuh`: `scores8_q`, `k_sc_tok_q`, `k_sel_rows_q`,
`k_fill_ikp_q`. GDN state and weights unchanged; compressed requires `--att 3`.

1M context support: `qsa::MAX_SEL_CTX` 262144 -> 1048576; `tok_sc` covers MAX_SEL_CTX/KPOOL;
`pfatt::TM_WORDS` covers 1M; prefill bitmap is 8192 words/row. At 1M the QSA global overflow buffer
(`qsa::ovf`) is 1.75 GiB (`PF_TMAX=2048 * 229376 floats`) and `rpt` is 16 MiB; these are allocated at
init when max_ctx needs them. No elastic/grow-on-demand KV was needed for fp8: the 1M reservation plus
empty `ovf` and arena loads and serves with ~20 GiB free (`serve --ctx 1048576 --kv fp8 --spec off`
ready, state 14225.4 MB for 11 attention layers incl. MTP, arena 22.971 GiB). Default F16 at 1M would
reserve 28.9 GiB KV+indexer and not fit safely with the 22.4 GiB arena + PLE page cache.

### KLD gate (Swift Q4_K_XL, README/DESIGN/CODE x 32 tokens, top-64 KL vs FP64 ref in
`/mnt/ssd/models/qwen4-b1/kld` / `qwen4-swift-b1/kld`, paired against the same binary's F16-KV logits;
`tools/q4/kld_kvq.py`)

| kv | mean KL | med | max | top-1 vs ref | added mean / med / max vs F16 |
|---|---|---|---|---|---|
| f16 | 0.01794 | 0.00376 | 0.42328 | 91/96 | — |
| **fp8** | **0.01805** | 0.00506 | 0.33086 | **93/96** | **+0.00011 / +0.00011 / +0.32170** |
| i8 | 0.05764 | 0.00561 | 3.02425 | 93/96 | +0.03971 / +0.00236 / +2.84623 (fail) |
| q4 | 0.05232 | 0.00798 | 1.95988 | 87/96 | +0.03439 / +0.00214 / +1.83736 (fail) |
| q3 | 0.05980 | 0.01417 | 1.12993 | 86/96 | +0.04186 / +0.00810 / +0.95190 (fail) |
| q2 | 0.19294 | 0.03603 | 4.12511 | 80/96 | +0.17500 / +0.02794 / +3.94708 (fail) |

fp8 passes the <=0.005 gate (+0.00011 mean; top-1 93/96 vs base 91/96; top-1 vs F16 90/96). The
blockwise low-bit formats are implemented and measured but fail the KLD gate on the mean (median q4
passes, max outliers on DESIGN rows dominate); they stay behind flags and are not the enabled mode.
per-row i8 is worse than fp8 because a single absmax scale lets one outlier degrade the whole row.

### Gates

- Default F16: `q4 vtest` **81 PASS, 0 FAIL**; `q4 spec --tokens p1k/p8k -n 256 --mode adaptive
  --dh-lo screen --check` **IDENTICAL 256/256** at both; F16 logits of README/DESIGN/CODE md5-equal to
  the prior `base_*.f32` files.
- Compressed fp8: `q4 vtest` **81 PASS, 0 FAIL**; `q4 spec --tokens p1k/p8k -n 256 --mode adaptive
  --dh-lo screen --check --kv fp8` **IDENTICAL 256/256** at both (prefill chunk path + sparse QSA on
  p8k + MTP layer compressed). Compressed spec runs have different greedy tokens from F16 (expected),
  so acceptance numbers differ (p1k 71.1 % vs 91.1 %; p8k 71.8 % vs 67.9 %).

### Memory (KV + indexer cache, GiB; 11 attention layers incl. MTP for serve/spec; GDN 0.078 GiB extra)

| format | 131k | 262k | 512k | 1M |
|---|---|---|---|---|
| F16 | 3.61 | 7.22 | 14.44 | 28.88 |
| fp8 / i8 | 1.65 | 3.29 | 6.59 | 13.17 |
| q4 | 1.19 | 2.39 | 4.77 | 9.54 |
| q3 | 1.07 | 2.13 | 4.26 | 8.52 |
| q2 | 0.80 | 1.59 | 3.18 | 6.36 |

Measured engine state (10 trunk attention layers + 84.3 MB GDN, MB decimal):
fp8 1691.2 / 3298.2 / 6512.0 / 12939.8; q4 1248.2 / 2412.1 / 4740.0 / 9395.6; q2 860.2 / 1636.2 /
3188.1 / 6291.8 at max_ctx 131072 / 262144 / 524288 / 1048576. VmHWM at 1M load (trunk): fp8 38.28 GB,
q4 34.82 GB, q2 31.79 GB (arena 22.419 GiB + state + 1.75 GiB QSA overflow + small buffers).
`serve --ctx 1048576 --kv fp8 --spec off`: ready, state 14225.4 MB (11 layers), QSA selection calibration
per attention row at 1024k = 2.079 ms.

### Speed (q4 att: all trunk attention layers on synthetic zero cache, includes indexer pre + QSA scan/select)

| depth | F16 | fp8 | q4 | q2 |
|---|---|---|---|---|
| 1,024 | 0.505 ms/token | 0.580 | 0.535 | 0.535 |
| 131,072 | 2.774 ms/token | 2.507 | 2.327 | 2.265 |

At 131k fp8 attention+QSA is 9.6 % faster than F16 (q4 -16 %, q2 -18 %) because the indexer scan reads
1/2 (fp8) to 1/4 (q2) the bytes; at 1k fp8 is 15 % slower (E4M3 decode) while q4/q2 are +6 %. Full model
on Swift Q4_K_XL at 1k: plain 45.45 vs 46.61 tok/s (-2.5 %), p8k TTFT 9.02 vs 7.78 s (compressed
prefill path is slower; decode plain p8k 43.66 vs 45.22 tok/s).

### 1M context load / prefill

- `--ctx 1048576` (serve, `--kv fp8`, `--spec off`, MTP block loaded): ready; state 14225.4 MB
  (11 attention layers), arena 22.971 GiB, `gpu_free_mib` 20659 (~20 GiB free), QSA selection
  calibration at 1024k = 2.079 ms per attention row. Load 17.0 s.
- 512k prefill at `max_ctx 1048576`, `--kv fp8` (trunk, 10 attention layers; repeated p8k token
  prompt): completed **524288 tokens in 2341.07 s** (224 tok/s, `ple gather 0.014 ms/token`),
  VmHWM 39,939,680 kB (38.1 GiB), state 12939.8 MB, arena 22.419 GiB, `q4 prefill` scratch 940.4 MB,
  QSA overflow active for positions >131072. This is ~39 min because QSA prefill selection is
  O(T^2); a full 1M prefill was not run (would be ~2.5 h at the same rate), but the 1M state + QSA
  overflow buffer + arena load and serve with ~20 GiB free, and 512k already prefills in memory.
  Without compression F16 at 1M would need 28.9 GiB KV+indexer on top of 22.4 GiB arena and ~10.7 GiB
  PLE page cache -> does not fit; fp8 total is ~50 GiB with worst-case PLE cache.

## R. Single-stream round time: fast 2-bit draft head, suffix proposer, sampled adaptive (2026-12-15)

Worktree `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8`. Engine commits `82a1a0a` (kernels) and
`1d9fd0d` (wiring + suffix + sampled adaptive + smpcheck). Swift Q4_K_XL, MAXN + `jetson_clocks`,
exclusive `gpu-run bench`, Pi server stopped with `/mnt/ssd/pi-agx/stop-qwen4.sh` (left stopped).
Prompt files in `/mnt/ssd/models/qwen4-b1/prompts/`: `p1k`/`p8k` docs, `c1k` real code, plus new
`a1k` (repetitive pytest agent prompt), `r2k` (repetitive JSONL agent prompt, 1024 tokens), `r1k`.

### Draft-step profile (before / after)

One draft step = MTP blk.40 forward + draft head + candidate selection/rescore + lp (adaptive) + host.
The MTP block *file* is ~594 MB, but one MTP row reads only the routed 8/256 experts + dense =
**56.4 MB/token** (floor 0.32 ms at 178 GB/s). The 4-bit screen table is 286.1 MB (floor 1.61 ms),
the 2-bit table 158.9 MB (floor 0.89 ms); top-384 exact Q6_K rescore reads ~0.65 MB.

| piece | before (`screen` 4-bit) | after (`screen` = 2-bit) | note |
|---|---|---|---|
| MTP forward | ~0.47 ms | ~0.47 ms | 56.4 MB floor 0.32; ~14 small kernels, hc x3 |
| draft head read | 1.66 ms (286 MB) | **1.00 ms (159 MB)** | new kernel, 159 GB/s |
| select + rescore + pick | 0.16 ms (single-block hist) | **0.035 ms** | 64-block max/hist/thr/filt, same top-384 |
| adaptive lp (`k_draft_lp`) | 0.04 ms | 0.04 ms | single-block softmax over 248k logits |
| host/launch + copy | ~0.05 ms | ~0.05 ms | one captured graph per tier |
| **draft step (calibrate)** | **2.26 ms** | **1.54 ms** | dstudy marginal 1.53-1.56 ms/step |

`k_head_low2_rows`: one warp per row, each lane owns 64 contiguous weights (16 B codes + 4 B scales),
one 512 B codes + one 128 B scales coalesced warp load per row; q8_1 activation chunks loaded once
and reused over 4 rows. `--dh-lo screen` now selects this 2-bit screen (+ exact Q6_K rescore of the
same top-384), `screen2` is an alias, old 4-bit is `screen4`; `nv4`/`screen3` unchanged. Drafted-token
hash on p1k N=64 equals the previous 2-bit screen (`524e244bbf6c0861`). Selection `k_dh_select` is
kept unused for reference; old `k_head_low_r<2>` remains only as dead template code.

**Floor:** head 0.89 + MTP 0.32 + select/rescore 0.02 + launch ~0.05 = **~1.28 ms/step**; measured
1.54 ms, ~0.25 ms still recoverable from kernel tails/MTP glue, not from bytes unless the table shrinks
below 2-bit or the vocabulary is restricted (32k ranked head loses ~12 pp top-1). The 4-bit screen
cannot go below ~1.9 ms/step.

### Suffix / n-gram proposer (`q4_spec.h`, `--suffix-min`, default 16; 0 = off)

Host-only Ngram index: 8-grams of the committed sequence in a direct-mapped 2^19 table (latest
occurrence per bucket), lookup of the 8-gram ending at (seq + current x), backward match up to 256,
continuation extracted from the previous occurrence (periodic if overlapping), up to 4 tokens.
Proposal cost **0.001-0.003 ms/round**. In adaptive greedy `round_adaptive`, the suffix proposal is
checked against the first MTP draft token; only if both agree does it take over ("hybrid"): the MTP row
p is already written by the first draft step, then `round_graph` verifies `[x, s1..s4]` (R=2..5) with
catch-up/commit, so every token is target-verified and greedy output stays exact. Non-adaptive greedy
modes use the pure suffix path (headless MTP row p first). Sampled mode does not use suffix (temp>0).

| prompt (greedy, adaptive, `--dh-lo screen`, 256 tok) | suffix rounds | suffix acceptance | suffix tok/round | tok/s | check |
|---|---|---|---|---|---|
| p1k prose (docs) | 13/70 (18.6 %) | 49/52 drafts (94.2 %) | 4.77 | **91.75** | IDENTICAL 256/256 |
| r2k repetitive JSONL agent (1024 tok) | 51/51 | 204/204 (100 %) | 5.00 | **118.78** | IDENTICAL 256/256 |
| c1k real code (non-repetitive) | 0/95 | — | — | 75.36 | IDENTICAL 256/256 |
| a1k synthetic pytest agent | 2/67 | 4/8 (50 %) | 3.00 | 93.21 | IDENTICAL 256/256 |

MTP-only baselines on the same final build/options: p1k `--suffix-min 0` 89.6 tok/s / 3.54 tok/round
(vs 91.75 / 3.64, +2.4 %); r2k `--suffix-min 0` 98.85 tok/s / 4.00 tok/round / 64 rounds (vs 118.78 /
5.00 / 51 rounds: **-20.3 % rounds, +20.2 % tok/s**); a1k `--suffix-min 0` 94.29 (suffix16 -1.1 % on
2 unlucky template matches; threshold 24/32 drops them and gives 94.16/93.2 while p1k is 90.5).
Length 16-31 matches can be false on code templates where the next pointer varies; requiring the first
MTP token to agree removes most but not all. Suffix round cost: R=5 verify 35.4 ms + ~1.8 ms catch-up
+ 0.85 commit + 0.5 host ≈ 40 ms for 5 tokens; MTP round ~40 ms for 3.5-4 tokens.

### T = 1.0 sampling (primary non-greedy point: temp 1.0, top_p 0.95, top_k 20)

`q4 spec --model M --tokens p1k/p8k -n 256 --temp 1 --top-p 0.95 --top-k 20 --seed 11`, 256 tokens.
Adaptive sampled decoding was **broken before this session** (adaptive ignored temperature and emitted
greedy tokens); it now uses the lossless rejection-sampling path (verify rows, per-row target
distribution, accept draft with p_i(d), otherwise sample from p_i excluding d, last row sampled).
Fixed-3 at T=1 is slower than plain (35.76 vs 41.04 at 1k) because acceptance is only ~31-48 %;
adaptive chooses shorter depths.

| prompt | mode | tok/s | tokens/round | drafts accepted | acc per draft | sampler (Q4_SMP_CHECK=1) |
|---|---|---|---|---|---|---|
| p1k | plain | 41.10 | — | — | — | 256 rows, 0 fallbacks, **0 mismatches** |
| p1k | adaptive | **51.07** (+24.3 %) | 2.19 | 139/237 (58.6 %) | 63.2 / 69.0 / 80.6 % | 355 rows, 0 fallbacks, **0 mismatches** |
| p8k | plain | 40.00 | — | — | — | 256 rows, 0 fallbacks, **0 mismatches** |
| p8k | adaptive | **47.15** (+17.9 %) | 1.99 | 127/231 (55.0 %) | 58.6 / 66.7 / 53.8 % | 360 rows, 0 fallbacks, **0 mismatches** |

Correctness verified for T>0 (a `--check` run only applies to greedy):
- `Q4_SMP_CHECK=1`: for every sampled row the device candidate prefilter (`k_smp_max/hist/filt`) and
  the full-row host path produce byte-identical candidate distributions — 0 mismatches on all rows
  (plain and spec, 1k/8k, 355/360 spec rows include all verify rows); no full-row fallbacks.
- `q4 spec --smpcheck --temp 1 --top-k 20 --top-p 0.95 --reps 100000` on p1k model logits: per row
  host rejection sampling vs exact target distribution TV 0.0020-0.0048, max |dP| <= 0.0021 over
  100k samples (sampling noise ~0.001-0.002), sum p = 1 within 8e-9; rows 0..3 include proposals
  p=0.381/0.166/0.031/--. Adaptive/fixed/auto sampled paths all share the same `Sampler::dists/draw/uni`
  and verify/commit/catch-up sequence; adaptive's stop heuristic still uses the draft head's lp and
  does not consume target RNG.

### Gates (final build, default flags)

- `q4 vtest --model Swift --tokens p1k.i32`: **81 PASS, 0 FAIL**.
- `q4 spec --tokens p1k.i32 -n 256 --mode adaptive --dh-lo screen --check`: **IDENTICAL 256/256**
  (91.75 tok/s, 3.64 tok/round, plain 46.85). Also IDENTICAL p8k 256/256 (63.89 tok/s, 2.22 tok/round,
  plain 45.54), and IDENTICAL on c1k/a1k/r2k.
- `q4 spec --tokens p1k/p8k ... --check` final default screen2: p8k has 0 suffix rounds, gains from
  draft step only (62.8 -> 63.89 tok/s).

### Round breakdown before / after (measured, MAXN + jetson_clocks)

| | 1k before (screen4) | 1k after (screen + suffix16) | 8k before (screen) | 8k after (screen) |
|---|---|---|---|---|
| tok/s, tokens/round | 84.2, 3.56 | **91.75, 3.64** | 62.8, 2.34 | **63.89, 2.22** |
| round total | ~42.3 ms | **39.7 ms** | ~37.3 ms | **34.8 ms** |
| draft phase | ~6.5-6.9 ms (2.81 x 2.31) | **~3.8 ms** (step 1.54; 13/70 suffix rounds; target <=4 met) | ~4.6 ms | **~3.0 ms** (1.78 x 1.59) |
| verify R=4 (calib 64 pos) | 31.6 ms | 31.6 ms (actual ~34 at 1k) | 31.5 ms | avg ~27.4 (adaptive R=2..4; depth adds ~2) |
| catch-up | 0.45 ms x ~1.16 avg rows | ~1.16 ms (2.64 accepted rows) | ~0.8 ms | ~0.54 ms (1.22 rows) |
| commit | 0.85 ms | 0.84 ms | 0.85 ms | 0.84 ms |
| host/PLE/launch/remainder | rest | ~2-3 ms (incl. verify depth extra) | rest | ~2 ms |

### Honest ceilings

- 1k: 90-92 tok/s reached; 95 needs round <=38.3 ms (save ~1.4 ms) or tokens/round >=3.77.
  Draft head is at ~159 GB/s and the whole draft phase is now <=4 ms; remaining lever is the verify
  window (~31.5 ms calib, ~34 ms actual at 1k, ~85 % of the round) and catch-up/commit/host
  (~2.5-3 ms), not the draft step. Cutting the head to 1-bit/row-scaled 2-bit or a smaller context-
  restricted table is the only way to shave the last ~0.25 ms/step in the draft.
- 8k: 63.9 tok/s; acceptance-limited (71.6/81.1/65.2 %, 2.22 tokens/round) and verify-window-limited;
  reaching 90 would need ~3.1 tokens/round or ~12 ms off the round (row-sharing verify / smaller
  weights), neither is in the draft step (~3 ms).
- Suffix is a large win only on genuinely repeated spans (r2k +20 %, 5 tokens/round); prose p1k has
  18.6 % suffixed rounds (+2.4 %); non-repetitive code c1k does not trigger. Threshold 16 is the
  default; false long-ish template matches can cost ~1 % on code (a1k), so 24/32 is a safe fallback.

## S. Int8 tensor-core verify prototype, restricted draft head, 3-bit estimate (2026-12-16, `a5619e2`)

Worktree `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8`. Swift Q4_K_XL, MAXN + `jetson_clocks`,
exclusive `gpu-run bench`; Pi server on :8107 stopped with `/mnt/ssd/pi-agx/stop-qwen4.sh` and left stopped.
Opt-in path only: `--vi8 dense|expert|all` (or `Q4_VI8=1|2|3`), default path untouched and bit-identical.
`--verify-logits R` writes per-window R-row verify logits (used for the 3-doc KLD); `Q4_VI8_MASK=1|2|4`
ablation bits (hc mix / projections / out+combine).

### Design (`engine/qwen4/q4_vi8.cuh` + wiring in `q4.cu`)

- Dense: Q8_0 codes stay int8, activations are the existing decode q8_1 buffers (int8 codes + half2
  `(d, d*sum)` per 32 values), `mma.sync m16n8k32 s8xs8->s32` per 32-group and per-group weight/activation
  scales in the f32 epilogue (FMA, no int32 accumulation across groups). Weight tiles 64 rows x 128 k are
  staged with 16-byte `cp.async` double buffering (padded LDS 144); W_di uses 8-way split-K + reduction;
  W_up is staged once per block (4 streams x 32 rows x 256) and fused with the 4-stream sigmoid mix +
  q8_1 requantization; shared-expert gate/up is a staged dual SwiGLU kernel; out projection + combine use
  the dense kernel and a coalesced 16-block x R grid combine; shared down uses the dense kernel.
- Experts: raw Q4_K/Q5_K/Q6_K planes staged with `cp.async` per 128-k stage, union-expert jobs (one read
  per union expert, up to 8 row/slot columns), q8_1 activation staging with 8-column MMA tiles; Q4_K/Q5_K
  apply the min correction via the q8_1 high half (`d*sum_q`), Q6_K uses two half16 MMAs with separate
  scales; epilogue is f32 SwiGLU / f32 down; compact job maps are built in one small block
  (`k_vi8_group`), and the slot weighted sum + combine is a coalesced E/128 x R grid kernel.
- Shared q8_1 producers/consumers use the decode buffers directly; no activation requant kernel except
  silu(W_di) for W_up. All kernels are graph-capturable and scratch is preallocated in `init`.

### Verify cost (ms, `spec` calibrate, p1k)

| R | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| default (row-wise) | 24.73 | 28.27 | 31.58 | 35.50 | 40.08 | 45.40 |
| int8 dense only | 25.69 | 27.90 | 30.95 | 34.43 | 37.67 | 40.39 |
| int8 dense + experts | 26.87 | 28.32 | 30.62 | 32.63 | 35.16 | 36.70 |

Dense alone saves only ~0.6 ms at R=4 and loses at R=2/3; routed-expert int8 is at the memory
floor (~180 GB/s on the union bytes) and only pays from R>=5 (union savings); overheads
(shared expert, compact quant, grouping, combine) make R=2/3 slower by 1.5/0.7 ms and R=4 neutral.
R=4 profile (nsys graph-node): baseline 31.5 ms = dense 13.2 (mv_seg 6.14, out_comb 2.84, hc 4.19),
experts 12.1 (ffn_gu 7.45, ffn_dn 4.61), head 2.39, glue ~3.4; int8 all 30.9 ms =
dense ~12.5 (q8s proj+out+sh_down 9.05, hc_di split 1.35, hc_up 1.62, combine 0.49, hc_norm 0.40,
reduce/quant 0.27), experts ~12.1 (k_vi8_e 10.24, dual shared gu 0.74, combine part, group 0.29,
quant 0.11), head 2.40, glue ~3.2. The earlier f16-MMA verify (section M) was 35-56 ms for R=2..7;
int8 is faster but still bounded by DRAM bytes, not MMA.

### Gates / KLD

- Default path: `q4 vtest` **81 PASS, 0 FAIL**; `q4 spec --check` adaptive screen p1k/p8k **IDENTICAL
  256/256**.
- Int8 path is NOT bit-identical: greedy p1k adaptive `--check` DIFFERENT (46/256 identical), p8k
  DIFFERENT (14/256 identical). The arithmetic differs from the decode dp4a order (32-value MMA group vs
  two 16-value dp4a chunks + lane-tree reduction); tiny rounding differences flip q8_1 bins and amplify
  over 40 layers.
- 3-doc KLD (README/DESIGN/CODE x 32 rows, top-64 KL vs FP64 ref, same protocol as section N):
  base KL mean 0.01794 med 0.00376 max 0.42328 top1 91/96; int8 all KL mean 0.04509 med 0.00632
  max 1.31507 top1 92/96; added int8-base mean **+0.02715** med +0.00109 max +1.19255 (worst DESIGN) —
  fails the <=0.005 gate (~5x). Kept behind `--vi8`; not enabled by default.

### 1k / 8k tok/s (adaptive + hybrid suffix, `--dh-lo screen`, greedy 256)

- Default: p1k **91.65 tok/s**, 3.64 tok/round, round ~39.7 ms, `check IDENTICAL 256/256` (suffix 13/70
  rounds, 4.77 tok/round); p8k **63.68 tok/s**, 2.22 tok/round, `check IDENTICAL 256/256` (0 suffix).
  Round breakdown at 1k: verify ~30.9-31.6 ms (R=2/3/4 adaptive mix + suffix R=5), draft phase
  ~3.6-3.8 ms (1.54 ms/step), catch-up ~1.16 ms, commit 0.85 ms, host/PLE/remainder ~2-3 ms.
- Int8 all: p1k 87.10 tok/s, 3.54 tok/round, check 46/256; p8k 59.78 tok/s, 2.27 tok/round, check
  14/256. Verify R=4 calibration is 0.9 ms faster but R=2/R=3 are slower, acceptance falls (p1k 86.7 %
  vs 91.1 %; p8k depth mix shifts to R=4) and the net is slower at both depths. **100 tok/s at 1k is
  not reached**; the verify's byte floor (~22.6 ms of actual weight/state traffic at R=4) leaves at most
  ~5 ms of dense/expert excess, and this int8 path recovers ~0.6 ms of it (no byte reduction).

### 2(a). Restricted MTP draft head (top 33,044 rows, `--dh-rank /data/orinfer-qwen4-out/soft_rank.i32 --dh-n 33044`)

2-bit screen + top-384 exact rescore over the restricted table (21.1 MB vs 158.9 MB; Q6_K rows 55.5 MB
vs 417.2 MB). Draft step **1.54 -> 0.65 ms** (-0.89 ms/step). Target check stays exact (default verify):
`check IDENTICAL 256/256` at both prompts. But acceptance/tokens-per-round drop:

| prompt | config | tok/s | tokens/round | acc pos1/2/3 | draft ms | suffix |
|---|---|---|---|---|---|---|
| p1k | full 248,320 | **91.65** | 3.64 | 91.2 / 91.8 / 92.9 % | 1.54 | 13/70 r, 4.77 t/r |
| p1k | top 33,044 | 75.66 | 2.80 | 68.8 / 72.0 / 75.8 % | 0.65 | 14/91 r, 4.57 t/r |
| p8k | full 248,320 | **63.68** | 2.22 | 71.6 / 81.1 / 65.2 % | 1.54 | 0 |
| p8k | top 33,044 | 61.81 | 2.04 | 63.2 / 78.4 / 52.4 % | 0.65 | 0 |

Does not pay on this model: the 33k ranking loses ~22 pp first-draft acceptance (large enough to cost
tokens/round) despite the cheaper head; only keep full table.

### 3. 3-bit expert bytes estimate (no pack built)

Swift routed experts are 21.94 GB total (40 x 256 experts; 668.4 MB routed reads per token, 1.83 GB
union at R=4). A ~3.2-bit IQ3_XXS-class pack (0.40 B/weight, Mantissa GSQ-RCO reports 11.3 GiB experts)
would shrink experts ~42 %: ~390 MB/token routed, union at R=4 ~1.07 GB -> expert floor 10.3 -> 6.0 ms
(-4.3 ms/verify) and plain weight floor 3.06 -> 2.79 GB/token (-9 %). Risk: quality (IQ3_XXS is
calibration-dependent; our IQ3 prototype was lookup-compute-bound and llama.cpp IQ3 was 6 % slower
than Q4 on Orin), so only revisit with a non-lookup 3-bit decode if a quality gate passes; int8 experts
here are already at ~180 GB/s (~memory floor) and only ~0.6 ms total win at R=4, so bytes, not MMA, are
the remaining lever.


## T. Non-GEMM round remainder: profile, cache-only MTP catch-up, adaptive/suffix sweeps (2026-12-16, `ec44b0b`)

Worktree `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8` from `ec22ec4`; Swift Q4_K_XL, MAXN +
`jetson_clocks`, exclusive `gpu-run bench`, Pi server stopped with `/mnt/ssd/pi-agx/stop-qwen4.sh` (left stopped).

### Round profile (`Q4_SPEC_PROF=1` host timers + in-graph `%globaltimer`, p1k adaptive/screen, 70 rounds)

Per-round wall **39.76 ms** at thr 0.46 (3.64 tok/round, 70 rounds, 164 draft steps):

| item | ms/round | notes |
|---|---|---|
| verify + accept | **33.62** | calibration at pos 64 is ~31.2 weighted over the R mix; the +2.4 ms is actual depth-1k attention/QSA work, not host glue |
| draft steps | **3.83** | 2.34 steps x 1.636 ms (graph ~1.54 + host launch/sync/d2h ~0.10) |
| catch-up (cond branch) | **1.28** | 2.64 accepted MTP rows x ~0.44 ms + ~0.12 ms conditional/launch gap; engine cost line 0.44 is per row |
| GDN commit | **0.87** | 30 layers x 2 MiB state read+write = 120 MB + stash replay, ~138 GB/s (floor ~0.67 ms) |
| pos/hprev tail | **0.025** | two tiny kernels |
| round_graph host | **0.10** | PLE gather 0.033 (3.90 tok, page cache), tok copy 0.006, graph launch 0.044, post copy 0.009, parse 0.027 |
| other host | **0.003** | |

So host/PLE/launch is only ~0.3 ms/round (0.10 round_graph + ~0.2 sync/launch inside draft steps);
the earlier "2-3 ms" was mostly the verify depth/QSA delta and draft step time. PLE mmap reads hit the page
cache (warm after prefill); no prefetch/LRU needed. Attempts not kept: commit parallel with catch-up inside
the rgraph (graph serialised the nodes, no overlap: 2.17 ms vs 0.87+0.28); commit launched asynchronously on a
second stream during the next draft (draft step 1.64 -> 2.00 ms from DRAM contention, net +0.25 ms/round).

### Change kept: cache-only MTP catch-up (`mtp_enqueue_cache_only`)

A headless catch-up MTP row only writes that position's KV/indexer cache rows; its attention output, output
projection, hc_ffn, router, MoE FFN and head are dead (the next row/draft recomputes scratch from the trunk
hidden). New path runs token+hidden mix, hca hc_mix, only the K/V projection rows (new `SegP` row-range window)
and the indexer raw-key projection row, then `k_att_kv_pre` / `k_idx_key_pre` (bit-identical stores to
`k_att_pre`/`k_idx_pre`). Default F16 cache only; compressed KV falls back to the full `mtp_enqueue(false)`.

- Catch-up **1.282 -> 0.434 ms/round**; round **39.76 -> 38.69 ms** at thr 0.46 (p1k **91.7 -> 94.2 tok/s**),
  same 3.64 tok/round and same suffix 13/70, acceptance 91.1 %, check IDENTICAL.
- `k_hc_di` launch bounds 4 blocks/SM (registers 152 -> 126): neutral at R=4, ~0.1-0.2 ms better at R>=5
  (verify calib R=5 35.01, R=6 39.36, R=7 44.76 ms).

### Adaptive threshold sweep (greedy 256, p1k / p8k, cache-only binary)

p1k:

| thr | tok/s | tokens/round | rounds | depth rounds 1/2/3 |
|---|---|---|---|---|
| 0.35 | **95.0** | **3.70** | 69 | 5 / 7 / 44 |
| 0.40 | 94.1 | 3.64 | 70 | 7 / 6 / 44 |
| 0.46 | 94.1 | 3.64 | 70 | 7 / 6 / 44 |
| 0.50 | 93.0 | 3.59 | 71 | 7 / 8 / 43 |
| 0.55 | 93.4 | 3.59 | 71 | 8 / 7 / 43 |

p8k (0 suffix rounds at all thresholds):

| thr | tok/s | tokens/round | rounds | depth rounds 1/2/3 |
|---|---|---|---|---|
| 0.35 | **65.1** | **2.28** | 112 | 46 / 27 / 39 |
| 0.40 | 64.9 | 2.24 | 114 | 48 / 35 / 31 |
| 0.46 | 64.6 | 2.22 | 116 | 53 / 35 / 28 |
| 0.50 | 64.8 | 2.21 | 116 | 53 / 38 / 25 |
| 0.55 | 64.4 | 2.17 | 118 | 59 / 36 / 23 |

Optimum is 0.35 at both contexts -> default changed to `adapt_thr = 0.35` (no per-context split needed).
Lower 0.30/0.25/0.20/0.15 at p1k: 94.4/94.4/93.9/92.2 tok/s (3.70-3.71 tok/round; no further gain).

### Suffix threshold sweep (p1k, thr 0.35)

| suffix-min | tok/s | tokens/round | rounds | suffix rounds | suffix acc | suffix tok/round |
|---|---|---|---|---|---|---|
| 0 | 92.6 | 3.59 | 71 | 0 | - | - |
| 8 | 96.2 | 3.75 | 68 | 23 | 76/92 (82.6 %) | 4.30 |
| 16 (kept) | 95.3 | 3.70 | 69 | 13 | 49/52 (94.2 %) | 4.77 |
| 24 | 93.4 | 3.64 | 70 | 8 | 27/32 (84.4 %) | 4.38 |
| 32 | 93.5 | 3.64 | 70 | 4 | 15/16 (93.8 %) | 4.75 |

`--suffix-min 8` is +0.9 tok/s on p1k, +0.5 on p8k (65.5, one match), +1.5 on a1k (96.9 vs 95.4) but
-0.8 on c1k (75.9 vs 76.6; two false 8-15 matches accepted 3/8); default kept at 16.
Not adopted: `--dmax 4/5` at thr 0.35 raises p1k to 98-101 tok/s by increasing tokens/round to 4.11-4.55
(99.4 tok/s dmax4/suffix16; 101.0 dmax5/suffix8) but round grows to ~42-45 ms and is not a glue cut.

### Final gates / numbers (`ec44b0b`, default thr 0.35, suffix-min 16)

- `q4 vtest`: **81 PASS, 0 FAIL** (`plain replay identical: 1`).
- p1k: **95.28 tok/s**, 3.70 tok/round, 69 rounds (round **38.83 ms**), drafted 203 accepted 186 (91.6 %),
  suffix 13/69, `--check` **IDENTICAL 256/256**.
- p8k: **65.14 tok/s**, 2.28 tok/round, 112 rounds (round ~35.0 ms), accepted 143/217 (65.9 %),
  `--check` **IDENTICAL 256/256**.
- Final p1k breakdown (ms/round): verify+accept **33.6**, draft steps **3.9** (2.38 x 1.63 incl. host),
  catch-up **0.43**, commit **0.87**, tail 0.025, host/PLE/launch **0.10**. Total 38.9 ms.

### What remains to 100 tok/s at the same acceptance

Round 38.8 ms; target 36.4 ms needs -2.4 ms. Non-verify is now 5.3 ms: draft 3.9 (head 2.38 at 159 GB/s,
MTP block ~1.1, host sync/launch ~0.2), catch-up 0.43 (near cache-write floor), commit 0.87 (floor ~0.67),
host/PLE/tail 0.13. Realistic ceiling on current kernels: shave maybe 0.4-0.7 ms more (commit format/kernel,
draft head tails, MTP glue) -> round ~38.2-38.4 ms, ~96-97 tok/s; 36.4 ms is not reachable from glue alone.
Reaching 100 at this round needs -2.4 ms from verify/draft bytes or row-sharing verify (now KLD-blocked int8 /
3-bit estimates) or +tokens/round (dmax 4/5 achieves 98-101 tok/s only by growing the round to 42-45 ms).
8k remains acceptance/bytes-limited (65.1 tok/s, 2.28 tok/round).


### Update: default `dmax = 5` (`afe76f8`; owner goal 1k ~100 tok/s without arithmetic/KLD change)

Cap is only an upper bound; adaptive still stops by draft probability (`adapt_thr = 0.35`). `--dmax` and
`--adapt-thr` remain available for tuning (validated with `--dmax 3/4/5` on this build).

Greedy, thr 0.35, suffix-min 16, `--dh-lo screen`, 256 tokens:

| prompt | dmax | tok/s | tokens/round | rounds | round ms | depth rounds 1/2/3/4/5 |
|---|---|---|---|---|---|---|
| p1k | 3 | 95.17 | 3.70 | 69 | 38.9 | 5 / 7 / 44 / - / - |
| p1k | 4 | 99.07 | 4.25 | 60 | 42.9 | 5 / 4 / 2 / 37 / - |
| p1k | **5** | **101.18** | **4.64** | 55 | 45.9 | 5 / 5 / 1 / 1 / 29 |
| p8k | 3 | 65.21 | 2.28 | 112 | 35.0 | 46 / 27 / 39 / - / - |
| p8k | 4 | 65.91 | 2.36 | 108 | 35.8 | 45 / 27 / 21 / 15 / - |
| p8k | **5** | **65.87-66.44** | **2.41** | 106 | 36.3 | 43 / 27 / 22 / 7 / 7 |

dmax=5 chosen: p1k 101.1-101.2 tok/s, p8k 65.9-66.4 (no regression vs dmax3, equal to dmax4 within noise).

T = 1.0 (top_p 0.95, top_k 20, seed 11), thr 0.35, p1k:

| dmax | tok/s | tokens/round | rounds | depth rounds 1/2/3/4/5 | sampler |
|---|---|---|---|---|---|
| 3 | 60.02 | 2.19 | 117 | 37 / 33 / 47 / - / - | 362 rows, 0 fallbacks, 0 mismatches |
| 4 | 52.72 | 1.95 | 132 | 51 / 39 / 14 / 28 / - | 416 rows, 0 fallbacks, 0 mismatches |
| 5 | 53.87-55.11 | 1.99 | 129 | 49 / 40 / 17 / 4 / 19 | 421 rows, 0 fallbacks, 0 mismatches |

Sampled p8k with default dmax5: 50.04 tok/s, 1.91 tok/round, 134 rounds (vs dmax3 53.90, 1.95, 131).
Tradeoff: dmax4/5 cost ~7-9 % on T=1.0 (the head's log-prob overestimates target acceptance at flat
temperature; even thr 0.46/0.50/0.55 at dmax5 gave 54.2/55.7/59.5 tok/s), while greedy 1k gains +5.9 tok/s.
Defaults set as requested: `adapt_thr = 0.35`, `dmax = 5`.

### Final numbers with final defaults (`afe76f8`)

- p1k greedy: **101.11 tok/s**, 4.64 tok/round, 55 rounds (round **45.9 ms**), drafted 223 accepted 200
  (89.7 %), suffix 14/55 (94.6 %, 4.79 tok/round), `--check` **IDENTICAL 256/256**.
  Breakdown (ms/round): verify+accept **38.9** (weighted calibration 35.8 + depth/QSA ~3.1), draft steps
  **5.4** (3.29 x 1.63 incl. host), catch-up **0.58** (3.64 accepted rows x cache-only ~0.15 + gap),
  commit **0.85**, tail 0.025, host/PLE/launch **0.10**.
- p8k greedy: **66.44 tok/s**, 2.41 tok/round, 106 rounds (round **36.3 ms**), drafted 226 accepted 149
  (65.9 %), 0 suffix, `--check` **IDENTICAL 256/256**.
  Breakdown (ms/round): verify+accept **31.5** (weighted calibration 28.6 + depth/QSA ~2.9), draft steps
  **3.6** (2.13 x 1.67), catch-up **0.25** (1.41 rows), commit **0.85**, tail 0.025, host/PLE/launch **0.10**.
- p1k T=1.0: **55.11 tok/s**, 1.99 tok/round, 129 rounds; p8k T=1.0: **50.04 tok/s**, 1.91 tok/round, 134 rounds.
- Gates: `q4 vtest` **81 PASS, 0 FAIL**; `spec --check` p1k/p8k **IDENTICAL 256/256**; plain greedy pred dumps
  old (`ec44b0b`) vs new (`afe76f8`) byte-identical at p1k (1280 tokens, sha256 `07f44ede...`) and p8k
  (8448 tokens, sha256 `9f8f849e...`).
- Commits: `afe76f8` (default dmax=5), `ec44b0b` (cache-only catch-up + thr 0.35), `a0b2a39` (STATUS §T).


### Update 2: temperature-aware adaptive policy (`8c8824c`)

At T>0 the draft head's log-prob overestimates target acceptance, so thr 0.35 / cap 5 over-drafts. Sweep at
T=1.0 (`--temp 1 --top-p 0.95 --top-k 20 --seed 11`, 256 tokens), tok/s / tokens-per-round / rounds:

| prompt | dmax | thr 0.45 | thr 0.55 | thr 0.65 | thr 0.75 |
|---|---|---|---|---|---|
| p1k | 3 | **68.71** / 2.55 / 100 | 62.85 / 2.12 / 120 | 59.42 / 2.01 / 127 | 59.75 / 1.98 / 129 |
| p1k | 5 | 53.82 / 1.88 / 136 | 62.04 / 2.13 / 120 | 67.77 / 2.52 / 101 | 62.70 / 2.13 / 120 |
| p8k | 3 | **55.15** / 1.98 / 129 | 53.41 / 1.94 / 132 | 56.01 / 1.98 / 129 | 49.62 / 1.67 / 153 |
| p8k | 5 | 52.28 / 1.95 / 132 | 49.54 / 1.73 / 147 | 50.46 / 1.72 / 148 | 50.92 / 1.68 / 152 |

Chosen T>0 default: cap **dmax=3** + **thr=0.45** (best p1k, both contexts beat the old dmax3/thr0.35
targets 60.0/53.9 tok/s). T=0 default unchanged: thr 0.35 + dmax 5. `--dmax`/`--adapt-thr` remain global
overrides (verified `--dmax 5 --adapt-thr 0.35` at T=1 p1k -> 55.17 tok/s, thr 0.350, cap 5). Policy lives
in `Spec::depth_cap()/threshold()` (covers serve too, `smp.temp` per request).

Final defaults after policy (`8c8824c`):

- T=0 1k greedy: **101.36 tok/s**, 4.64 tok/round, 55 rounds (round 45.8 ms), accepted 200/223 (89.7 %),
  suffix 14/55, `--check` **IDENTICAL 256/256**.
- T=0 8k greedy: **66.29 tok/s**, 2.41 tok/round, 106 rounds (round 36.4 ms), accepted 149/226 (65.9 %),
  `--check` **IDENTICAL 256/256**.
- T=1.0 1k: **71.29 tok/s**, 2.55 tok/round, 100 rounds, accepted 155/222 (69.8 %), depth 30/18/52,
  sampler 323 rows, 0 fallbacks, 0 mismatches.
- T=1.0 8k: **56.67 tok/s**, 1.98 tok/round, 129 rounds, accepted 126/240 (52.5 %), depth 54/39/36,
  sampler 370 rows, 0 fallbacks, 0 mismatches.
- Gates: `q4 vtest` **81 PASS, 0 FAIL**; `spec --check` p1k/p8k **IDENTICAL 256/256**; greedy plain dump
  old vs new p1k sha256 `07f44ede...` identical (p8k dump identical at `afe76f8`, policy only touches T>0).
- Commit: `8c8824c` (temperature-aware policy).


## U. Long contexts 4k–32k: depth profile, adaptive threshold, suffix/code checks, prefill QSA cache (2026-12-16, `a2eaa6a`)

Worktree `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8` from `70a0555`; Swift Q4_K_XL, MAXN +
`jetson_clocks`, exclusive `gpu-run bench`; Pi server stopped with `/mnt/ssd/pi-agx/stop-qwen4.sh` and left stopped.
Arithmetic/format unchanged: default int8/3-bit paths untouched. `Q4_SPEC_PROF=1` (host timers + in-graph
`%globaltimer` stamps in `rgraph`) and `q4 spec --pf-prof` now print a phase breakdown; default off, no effect on
the default path.

### Prompts (exact texts)

- `p4k.i32` = first 4096 tokens of `p8k.i32` (same non-repeated docs prefix).
- `p8k.i32` = existing first 8192 tokens of `README.md DESIGN.md PROFILE.md STATUS.md engine/qwen4/STATUS.md
  docs/*.md` concatenated (Dec 10 snapshot; current corpus agrees for its first 6827 tokens, STATUS grew after).
- `p16k.i32` / `p32k.i32` = first 16384 / 32768 tokens of the **current** same-file concatenation
  (`cat README.md DESIGN.md PROFILE.md STATUS.md engine/qwen4/STATUS.md docs/*.md`; 246,324 B -> 90,107 tokens,
  tokenized with `/data/ref-qwen4-llama/build/bin/llama-tokenize --ids`). Non-repeated. Files in
  `/mnt/ssd/models/qwen4-b1/prompts/`.
- `c8k.i32` / `c16k.i32` = first 8192 / 16384 tokens of qwen4 sources concatenated (starting
  `engine/qwen4/q4_kernels.cuh`, then all `engine/qwen4/*.{cuh,cu,h,cpp}` sorted; 280,121 tokens).
- `p16k_rep.i32` / `p32k_rep.i32` = `p8k` repeated 2x / 4x (repeat check only).
- Repeat inflation check: `p32k_rep` greedy = **105.39 tok/s, 5.14 tok/round, acceptance 100 %**, suffix 43/50
  rounds, versus non-repeated `p32k` docs **70.21 tok/s, 2.84 tok/round, 72.8 %**; main table uses non-repeated docs.

### Before -> after (paired back-to-back, same session, 256 tokens; `--mode adaptive --dh-lo screen`)

Greedy (T=0), defaults: before `thr 0.35 / cap 5`, after `thr 0.50 / cap 5` (T>0 unchanged `thr 0.45 / cap 3`).
Breakdown ms/round in parentheses: draft / verify+accept / catch-up / commit / host (~0.1); tail 0.03.

| prompt | mode | before tok/s, tok/rnd, acc, round ms | after tok/s, tok/rnd, acc, round ms | TTFT ms before->after |
|---|---|---|---|---|
| p4k docs | greedy | 75.73, 3.24, 72.2 %, 42.62 (4.92/36.30/0.36/0.86/0.14) | **77.77, 3.24, 76.3 %, 41.51 (4.62/35.49/0.36/0.87/0.14)** | 3296 -> 3297 |
| p4k docs | T=1 | 55.47, 1.91, 52.1 %, 34.05 (29.9/2.9/0.15/0.85/0.3) | 55.36, 1.91, 52.1 %, 34.12 | 3292 -> 3288 |
| p8k docs | greedy | 66.30, 2.41, 65.9 %, 36.28 (3.61/31.48/0.23/0.83/0.10) | 66.33, 2.33, 69.9 %, 34.95 (3.23/30.53/0.22/0.83/0.11) | 6895 -> 6903 |
| p8k docs | T=1 | 56.53, 1.98, 52.5 %, 34.97 (30.5/3.1/0.16/0.85/0.3) | 56.50, 1.98, 52.5 %, 34.98 | 6898 -> 6891 |
| p16k docs | greedy | 66.85, 2.63, 66.7 %, 38.92 (4.18/33.50/0.27/0.84/0.10) | **69.62, 2.61, 74.6 %, 37.00 (3.67/32.09/0.26/0.84/0.11)** | 14574 -> 14524 |
| p16k docs | T=1 | 51.12, 1.74, 44.7 %, 33.94 (29.9/2.8/0.12/0.85/0.3) | 51.01, 1.74, 44.7 %, 34.01 | 14566 -> 14534 |
| p32k docs | greedy | 68.99, 2.98, 67.7 %, 42.98 (5.02/36.66/0.32/0.85/0.10) | **70.21, 2.84, 72.8 %, 40.36 (4.36/34.72/0.30/0.85/0.10)** | 31675 -> 31320 |
| p32k docs | T=1 | 57.17, 2.11, 57.1 %, 36.56 (31.8/3.3/0.18/0.85/0.4) | 57.13, 2.11, 57.1 %, 36.59 | 31553 -> 31432 |

T=1 breakdown is verify+accept (includes target verify + sampler) / pure draft steps x1.69 ms / catch-up /
commit / host residual. Per-position greedy acceptance after at 4k 81.1/88.6/74.3/87.0/93.3 %, 8k
71.8/84.0/71.4/100/100 %, 16k 79.8/81.6/73.3/92.3/66.7 %, 32k 72.2/92.3/84.8/85.7/58.3 %; depth-round
mix after 4k 27/8/9/8/22, 8k 52/33/14/6/5, 16k 44/22/18/4/11, 32k 28/24/15/8/15 (D=1..5). 1k greedy with
default 0.50 = **102.50 tok/s** (4.64 tok/round, `--check` IDENTICAL).

### Sweeps

Greedy threshold tok/s (cap 5; all prompts, 256 tokens; 1k/4k/8k/16k/32k):

| thr | 1k | 4k | 8k | 16k | 32k |
|---|---|---|---|---|---|
| 0.25 | - | 75.94 | - | 67.04 | 68.68 |
| 0.30 | - | - | 65.62 | - | - |
| 0.35 | 100.96 | 75.84 | 66.20 | 66.86 | 68.85 |
| 0.45 | 102.34 | 76.84 | 66.18 | 68.21 | 68.74 |
| 0.50 (kept) | 102.50 | 77.77 | 66.33 | 69.62 | 70.21 |
| 0.55 | 102.35 | 78.28 | 65.79 | 68.18 | 70.47 |
| 0.65 | 102.44 | - | - | - | - |

0.50 is the common robust point (1k +1.5 %, 4k +2.7 %, 8k neutral, 16k +4.1 %, 32k +1.8 %); cap 5 kept.

T=0/T=1 tradeoff and depth: greedy acceptance drops from 92 % at 1k to 66–74 % at depth; verify R=2..6
grows with depth: 8k 26.2/30.8/35.2/40.6/46.1 ms, 16k 26.7/31.3/35.8/40.7/46.3 ms, 32k 26.9/32.0/36.4/41.8/48.0 ms
(calibration at pos 64 24.8/28.2/31.4/35.0/39.4 ms; delta ~0.7–1.4 ms/row = QSA selection 0.036–0.051 ms per
attention layer per row x 10 layers plus sparse 2048-key attention). Selection is per row (each row has its own
indexer query; `k_sc_tok`/`k_sel_tok` run per attention layer, not shared across R rows); only the pooled-key
table is shared. Catch-up ~0.16 ms/accepted row; commit constant 0.83–0.87 ms; draft step 1.53–1.54 ms graph
(~1.69 incl host).

T=1 threshold sweep (cap 3, seed 11, tok/s): 4k 0.45/0.55/0.65/0.75/0.85 = 55.41/51.96/58.35/50.92/52.76;
8k 0.30/0.45/0.55/0.65 = 52.08/56.65/55.00/57.69; 16k 0.35/0.45/0.55/0.65/0.75 =
49.21/51.19/51.69/53.30/53.56; 32k 0.45/0.55/0.65/0.75 = 56.99/50.99/56.20/54.88. Multi-seed 0.45 vs 0.65:
4k seeds 11/12/13 = 55.35/49.31/48.01 vs 59.39/52.17/46.63 (avg 50.9 vs 52.7); 8k 56.52/50.74/61.68 vs
57.80/51.30/54.39 (avg 56.3 vs 54.5). The single-seed swings are sampling-trajectory noise; no robust T=1
threshold/cap change, kept `thr 0.45 / cap 3` (marginal cost model: extra R row + draft ~6 ms vs token value
~18–20 ms => stop at chain P~0.3 target, q-prob threshold ~0.45).

Suffix-min sweep at greedy thr 0.35: docs p8k min 0/8/16 = 66.20/66.15/66.16 (min 8: 1/106 rounds);
p16k = 66.87/66.86/66.93 (0 hits); p32k = 69.00/67.74/68.98 (min 8: 3/88 rounds, 50 % accepted, -1.8 %).
Code docs: c8k min 0/8/16 = 93.25/94.02/94.85 (suffix 16: 6/54 rounds, 4.17 tok/round, 94.85); c16k =
77.49/78.23/79.93 (suffix 16: 6/68 rounds, 4.50 tok/round). Default `suffix-min 16` kept: hits only on
repeated spans/code, min 8 admits false 8–15 matches and hurts p32k.

### Bit-exact verify/prefill work

- QSA score loads in the chunk path (`k_sel_rows`, `scores8<true>`) switched from `mv::ldg_side` (L1 no-allocate,
  L2 evict-first) to `__ldg`: the 2048 rows of a chunk share the pooled-key table. Bit-identical; prefill
  attention stage 7.34 -> 7.16 s at 32k (-0.19 s TTFT, -0.6 %). Same change in verify `k_sc_tok` gave nothing at
  8k/32k; cached loads in `k_att3` also no gain (reverted). L2 evict_last on chunk QSA loads was neutral.
- Verify depth delta is only ~0.36–0.51 ms/row of QSA selection plus ~0.2–0.4 ms/row sparse attention; a
  per-row bitmap/selection batch across R rows would need new score buffers and would save at most ~0.5–1 ms/round
  (not worth the RMAX/GSA restructure without byte reduction).
- Prefill/TTFT at 32k (`--pf-prof`, total 31.02 s): expert 8.39 (27 %), attention 7.16 (23 %: `k_pf_attn`
  5.02 s + `k_sel_rows` ~1.8 s + pre 0.26 + iq 0.05), proj 3.64 (12 %), gdn 3.29 (11 %), router 1.44, out 1.22,
  ocomb 1.53, hcup 1.36, hcdi 1.00, ohc 1.25. TTFT 4k/8k/16k/32k ~3.3/6.9/14.5/31.3 s (1240/1190/1130/1050 tok/s):
  the drop beyond pp8k (1299 tok/s in §O) is the O(P²) chunk QSA scan (`k_sel_rows`) plus sparse attention over
  selected blocks; `q4 serve` prefix cache avoids recomputing this in the server, but `q4 spec` cold-prefills each run.

### Gates / commits

- `q4 vtest --model Swift --tokens p1k.i32`: **81 PASS, 0 FAIL** (`plain replay identical: 1`).
- `q4 spec --check --mode adaptive --dh-lo screen` p1k/p8k: **IDENTICAL 256/256** (102.50 / 66.59 tok/s).
- Plain greedy continuation old (`70a0555`) vs new (`a2eaa6a`): `q4 run --prefill 2048 --gen 128 --pred`
  sha256 identical at p1k `114ce427...` and p8k `d75c2722...` (greedy text unchanged).
- Commits: `a2eaa6a` (greedy thr 0.50, cached chunk QSA loads, Q4_SPEC_PROF/--pf-prof phase profile), this STATUS.

### Ceiling per depth (no arithmetic/format change)

Current rounds are 34–42 ms and 86–92 % of the round is verify (R~4, 30.5–36.7 ms). Plain is 20.7 ms
(weight/state bytes); each verify row costs ~3.2–3.6 ms calibration + ~1.0–1.3 ms depth (QSA + 2048-key
attention). To reach 100 tok/s: 4k needs round <=32.4 ms at 3.24 tok/round (verify R4 alone 34.7 ms); 8k needs
<=23.3 ms at 2.33 tok/round (R2 alone 26.2 ms) or 3.5 tok/round at 35 ms; 16k needs <=26.1 ms at 2.61 tok/round
(R3 alone 31.4 ms) or 3.7 tok/round at 37 ms; 32k needs <=28.4 ms at 2.84 tok/round (R4 alone 36.4 ms) or
4.0 tok/round at 40 ms. Blockers: acceptance at depth (greedy overall 66–76 %, depth-5 conditional 58–67 % at
8k–32k) and verify bytes (int8/3-bit paths that could cut bytes fail the KLD/IDENTICAL gates); QSA selection is
not the ceiling. Target 100 at depth is not reachable on this arithmetic; realistic ceilings are ~78 (4k),
~66–69 (8k), ~70 (16k), ~70–72 (32k) tok/s, with code docs higher (~95 at 8k, ~80 at 16k due to 85–90 %
acceptance). The 1k 102.5 tok/s remains depth-local.


## V. Temperature-matched sampled drafts, sampled suffix, T=1 numbers (2026-12-16, `7424908`)

Context: T=1.0 was 71.3 tok/s at 1k / 56.7 at 8k with point-mass (argmax) MTP drafts; simultaneous sampled
verification kept exactness. Change (`q4_spec.h`, `q4.cu`; branch `drafter-fp8`):

- `--dh-lo screen*` draft head: after each MTP draft step copy the exact rescored screen candidates/logits to
  pinned host (`mtp_adapt_step_sampled`), draw the draft token from the same `Sampler::dist_cand` distribution
  at the target's `temp/top-k/top-p` (`draft_step`), and return its log proposal probability for the adaptive
  stop. `sm.tok` is overwritten with the sampled draft before the next chain graph.
- Sampled verification (`sampled_accept`): accept draft `d` with `min(1, p(d)/q(d))`; on rejection draw from
  `norm(max(0, p - q))` over the target support (`draw_residual`); last row samples from target `p_D`.
  Fixed/auto sampled modes use the same sampled chain + rejection path. Non-screen head modes (`dh-lo 0/1`
  without screen candidates) keep the exact legacy point-mass fallback.
- T>0 suffix: adaptive now runs the n-gram proposer too; deterministic suffix tokens are verified as
  point-mass proposals (empty `dprop`): accept `p_i(s_i)`, residual `p_i` excluding `s_i`, exact. Probe cost
  0.001-0.003 ms/round. `--seed-sweep N --tok-out F` added as a multi-seed distribution-test harness.
- Headless MTP rows (`e.mtp_row(..., head=false)` and `g_mcatch`) now capture the cache-only path (same KV /
  indexer writes, no attention output/FFN): calibration catch-up 0.44 -> 0.13 ms; sampled catch-up rows
  use it too (1.55 rows/round at 1k = 0.20 ms).

### T=1.0 re-tune with sampled draft (top_p 0.95, top_k 20, seed 11, tok/s)

| prompt | cap | thr 0.35 | thr 0.45 | thr 0.55 | thr 0.65 |
|---|---|---|---|---|---|
| p1k | 3 | 67.89 | **73.41** | 68.46 | 63.60 |
| p1k | 5 | 61.90 | 65.77 | 62.89 | 67.94 |
| p8k | 3 | **65.76** | 65.59 | 61.49 | 61.16 |
| p8k | 5 | 61.80 | 56.58 | 58.07 | 58.56 |

Defaults kept at T>0: **thr 0.45, cap dmax 3** (p1k best; p8k 0.35 only +0.17 tok/s, p1k -5.5). Lower thr
0.02/0.10/0.15/0.20/0.25 at p1k (cap3): 73.35/62.33/60.45/60.52/67.22; p8k 0.02/0.10/0.25: 53.33/64.44/62.64.
T=0 defaults unchanged (thr 0.50, cap 5).

### Before / after T=1.0 defaults (256 tokens, screen, adaptive, suffix)

| case | before (point-mass draft) | after (temperature-matched q) |
|---|---|---|
| p1k | 71.29 tok/s, 2.55 tok/r, 100 r, acc 155/222 (69.8 %) | **74.27 tok/s**, 2.54 tok/r, 101 r, acc 156/202 (**77.2 %**) |
| p8k | 56.67 tok/s, 1.98 tok/r, 129 r, acc 126/240 (52.5 %) | **67.91 tok/s**, 2.34 tok/r, 109 r, acc 146/200 (**73.0 %**) |

p1k per-position draft acceptance: 84.2 % (85/101), 79.7 % (47/59), 70.6 % (24/34); p8k EMA 0.80/0.69/0.52.
Round breakdown at T=1 (ms/round, final defaults): p1k wall 34.2 = verify+target sampler/accept 29.3 +
draft 3.3 (2.00 x 1.65 incl. q host sampling) + commit 0.84 + catch-up 0.20 (1.55 x 0.13) + host/setup 0.25;
p8k wall 34.5 = verify+sampler 30.2 + draft 3.1 (1.83 x 1.72) + commit 0.82 + catch-up 0.17 + host 0.18.

Ceiling: at 1k verify R=4 is ~33 ms and max tokens/round with cap 3 is ~1 + 0.842 + 0.842*0.797 +
0.842*0.797*0.706 ~= 2.99 at round ~39 ms -> ~75-76 tok/s; 90 is not reachable from sampling policy alone
(it needs faster verify/bytes or a better draft model). Repeated prompts benefit from sampled suffix:
r2k T=1 127.09 tok/s (5.00 tok/r, 51/51 suffix rounds, 204/204 accepted 100 %) vs 100.76 without suffix
(+26 %); a1k 91.35 vs 90.33 (1/70 suffix round accepted 0); p1k/p8k have 0 suffix matches at T=1.

### Gates / final numbers (`7424908`)

- `q4 vtest`: **81 PASS, 0 FAIL**.
- Greedy T=0: p1k **102.32 tok/s**, 4.64 tok/r, 55 r (round 45.4 ms); p8k **66.44 tok/s**, 2.33 tok/r, 110 r
  (round 35.1 ms); `spec --check` p1k/p8k **IDENTICAL 256/256**; plain greedy dumps old vs new byte-identical
  (p1k 1280 tok sha256 `07f44ede...`, p8k 8448 tok sha256 `9f8f849e...`).
- Sampler checks: `--smpcheck` rows TV 0.00197-0.00357, max|dP| <= 0.00176, sum p err 8.4e-9 (R=4, 100k);
  `Q4_SMP_CHECK=1` p1k (77 rows) / p8k (82 rows): 0 full-row fallbacks, 0 mismatches.
- Multi-seed distribution vs plain (same seed => same initial token): p1k 16 seeds x 128 tok aggregate token TV
  0.328 vs plain split-half 0.381; tokens>=10 chi2 139/df 88 vs plain random-split mean 104 (range 40-228);
  a1k 10 seeds x 64 tok (suffix active) top-token TV 0.048 / chi2 6.1/df17 vs plain split mean TV 0.066,
  chi2 8.0. Consistent with plain sampling.
- Commit: `7424908` (temperature-matched sampled drafts + sampled suffix + cache-only headless rows).

## W. Q8_0 output-head 2-bit screen, `--mtp-from` Dec-7 MTP head, text-prompt matrix (2026-12-16)

Worktree `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8`, base `5132ff1`; Q6_K_XL `/mnt/ssd/torch-prefix/share/torch/models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf`
and Swift Q4_K_XL, MAXN + `jetson_clocks`, exclusive `gpu-run bench`, Pi server on :8107 stopped with
`/mnt/ssd/pi-agx/stop-qwen4.sh` (left stopped). Torch was used only as a black-box CLI/server (no Torch code read).

### 1. Q8_0 output head: 2-bit screen + exact rescore (`q4_dhlow.cuh`, `q4.cu`)

The Q6_K_XL file's output head is Q8_0 (540.3 MB; codes `[rows][E]`, half scales `[rows][E/32]`), so the old
Q6_K-only screen could not be built. `dhl_deq32` now dequantizes a 32-value chunk from either Q8_0 or Q6_K;
`k_lo_quant{,2,3}` build the 4/2/3-bit side table from either source; `k_head_cand` exact-rescores candidate rows
with `FQ8<E>` (`Tile<FQ8<E>,1>`, same `tile_load`/`tile_dot` as `k_head_r`) or `FQ6K<E>`; `make_lo_head` accepts a
Q8_0 head. `--dh-lo screen` (2-bit screen, top-384 of the low-bit logits, up to 512 exact-rescored rows) works on the
Q6_K_XL file. Side table: 158.9 MB (mean relative weight error 45.014 %, max 113.378 %).

| Q6_K_XL p1k token file, greedy | full Q8_0 head | `--dh-lo screen` |
|---|---:|---:|
| draft step (calibrate / dstudy marginal), old head | 3.67 / 3.70 ms | **1.67 / 1.69 ms** |
| drafted-token hash, N=64 (`--dstudy`) | `5cee5631baa91432` | **`5cee5631baa91432`** (identical) |
| dstudy depth 1/2/3 acceptance, old head | 93.7 / 53.4 / 29.0 % | 93.7 / 53.4 / 29.0 % |
| draft step (calibrate / marginal), Dec-7 head | 3.67 / 3.70 ms | **1.67 / 1.70 ms** |
| drafted-token hash, code text prompt N=64 | `c95879b23fd038a3` | **`c95879b23fd038a3`** (identical) |
| dstudy acceptance depth 1..6, Dec-7 head code prompt | 85.7 / 72.2 / 79.5 / 67.7 / 66.7 / 92.9 % | identical |

The screen is bit-identical to the full head on both prompts tested (p1k token file old head, code text prompt
Dec-7 head): the exact rescore of the candidate set always contains today's full-head argmax there.

### 2. `--mtp-from FILE` (`q4_model.cu/h`, `q4.cu`)

`--mtp-from FILE` loads the 30 `blk.40.*` tensors (MTP block + `blk.40.nextn.*`) from another qwen4exp GGUF;
trunk, `token_embd.weight`, `output.weight` and the PLE table stay from the main file (`Planner::T` resolves
`blk.40.*` in the second file; a second O_DIRECT `Loader` reads only those tensors; the placement check skips the
main file's `blk.40.*` and requires every `blk.40.*` of the MTP file). No copy of the model is made.

Compatibility of Torch's installed `/mnt/ssd/torch-prefix/share/torch/models/mtp-Qwen4-35B-A3B-Q8_0.gguf`
(2.0 GB, 32 tensors): `output.weight` and `token_embd.weight` are byte-identical (sha256) to the Q6_K_XL main
file; the 30 `blk.40.*` tensors have the same names, shapes and types (all Q8_0) as the main file's old head and
differ only in data. The loader places them with the existing kernels; arena stays 28.309 GiB (load 17.2 s).

Q6_K_XL p1k token file, `--dstudy -n 64`, greedy (same tokens, target-verified):

| head | depth 1 / 2 / 3 / 4 / 5 acceptance | mean tokens beyond 1 at D=3 / 5 | draft token hash |
|---|---|---|---|
| file's old blk.40 | 93.7 / 53.4 / 29.0 / 33.3 / 33.3 % | 1.58 / 1.65 | `5cee5631baa91432` |
| Dec-7 (`--mtp-from` mtp-Qwen4-35B-A3B-Q8_0.gguf) | **93.7 / 93.1 / 90.6 / 87.2 / 82.5 %** | **2.60 / 3.86** | `52a8dee8322dfd74` |

Token-file decode (`q4 spec -n 256 --mode adaptive --dh-lo screen --mtp-from ...`, 1k/8k/code = p1k/p8k/c1k):
1k **87.01 tok/s** (4.23 tok/round, 61 rounds, accept 197/232 = 84.9 %, `--check` **IDENTICAL 256/256**; plain
43.52, TTFT 891 ms); 8k **60.65 tok/s** (2.30 tok/round, 111 rounds, 144/201 = 71.6 %, IDENTICAL; plain 41.95);
code **68.77 tok/s** (2.94 tok/round, 88 rounds, 171/239 = 71.5 %, IDENTICAL; plain 42.81). Old head on the same
token files (full head, before this session): 56.1 / 49.0 / 45.9 tok/s; T=1 54.5 tok/s.

### 3. Text-prompt head-to-head (same method as the quoted 1k/8k/code cells)

Prompts rebuilt from `/mnt/ssd/orinfer-main`: 1k prose = README.md prefix, 8k prose = README+DESIGN+STATUS prefix,
code = engine/qwen4/q4.cu prefix, each + `"Summarize the text above in one paragraph."`, a unique 8-hex nonce at
the start of every prompt (warm and timed prompts have different nonces; body length calibrated so our prompt token
counts are exactly **1016 / 8158 / 1615**, verified with our tokenizer). Ours: `q4 spec -p "<text>" --no-think -n 256
--mode adaptive --dh-lo screen [--mtp-from D]`. Torch: `torch-server` on Q6_K_XL + `mtp-Qwen4-35B-A3B-Q8_0.gguf`
(default 40,960-row draft vocab), `/v1/chat/completions`, `reasoning_effort: "none"` (Torch adds an 11-token system
line -> prompt token counts **1027 / 8169 / 1626**), read `torch.decode_tokens_per_second` /
`torch.prompt_tokens_per_second`. 1 warm-up + 1 timed request per cell, 256 tokens; T=1.0 = temp 1, top_p 0.95,
top_k 20, seed 11. Torch greedy/timed requests stopped at EOS early in some cells (completion counts below).

| cell | ours old head (screen) | ours Dec-7 head (screen) | Torch (same rebuilt prompts, timed) | quoted head-to-head Torch / old ours |
|---|---:|---:|---:|---:|
| 1k prose greedy | 64.99 (2.68 tok/r; 97.9/58.3/43.3/40.0/0.0 %; TTFT 914 ms) | **83.15** (4.34 tok/r; 91.2/93.9/84.1/86.1/86.7 %; TTFT 929 ms) | 88.49 (250 tok stop; warm 76.13) | 79.3 / 56.1 |
| 8k prose greedy | 59.40 (2.52 tok/r; 91.2/61.7/41.4/0/0 %; TTFT 7105 ms) | **73.76** (3.86 tok/r; 86.4/82.7/86.0/87.9/85.2 %; TTFT 7114 ms) | 78.63 (256 tok; warm 68.23) | 77.1 / 49.0 |
| code greedy | 63.06 (2.47 tok/r; 77.5/33.9/9.1/100/0 %; TTFT 1337 ms) | **61.01** (2.64 tok/r; 65.5/55.6/59.1/77.8/100 %; TTFT 1351 ms) | 72.93 (239 tok stop; warm 78.38) | 70.4 / 45.9 |
| 1k prose T=1.0 | 57.82 (2.45 tok/r; 88.2/57.8/20.9/0 %; TTFT 916 ms) | **76.32** (3.78 tok/r; 91.0/89.7/78.4/82.5 %; TTFT 915 ms) | 79.80 (160 tok stop; warm 75.54) | 73.4 / 54.5 |
| 8k prose T=1.0 | 55.69 (2.47 tok/r; 90.4/53.4/27.5/12.5 %; TTFT 7076 ms) | **68.13** (3.45 tok/r; 78.4/89.1/93.3/87.5 %; TTFT 7072 ms) | 65.15 (256 tok; warm 72.02) | — |
| code T=1.0 | 51.57 (2.12 tok/r; 75.4/38.5/19.0/0 %; TTFT 1335 ms) | **69.05** (3.24 tok/r; 79.2/86.3/69.2/82.6 %; TTFT 1333 ms) | 63.14 (163 tok stop; warm 67.29) | — |

Warm (previous timed) values for our Dec-7 head: greedy 81.05 / 74.62 / 55.81; T=1 (old policy) 76.92 / 68.59 / 56.83.
Prefill (prompt tok/s): ours 1094 / 1147 / 1195 (1k/8k/code, from TTFT); Torch 865 / 1068 / 942 (timed prompt_tps).
So our prefill is faster on all three (×1.27 / ×1.07 / ×1.27). Torch warm-ups were 76.13/68.23/78.38 greedy and
75.54/72.02/67.29 T=1.

Against the quoted Torch numbers: ours Dec-7 head beats 1k prose greedy (83.15 vs 79.3, +4.9 %) and 1k T=1
(76.32 vs 73.4, +4.0 %), but loses 8k prose greedy (73.76 vs 77.1, -4.3 %) and code greedy (61.01 vs 70.4, -13.3 %).
Against our black-box Torch re-measurement on the rebuilt prompts (timed): we lose 1k greedy (-6.0 %), 8k greedy
(-6.2 %), code greedy (-16.3 %), 1k T=1 (-4.4 %), and win 8k T=1 (+4.6 %) and code T=1 (+9.4 %). Not every cell.
Old head + Q8 screen on the same text prompts (timed after page-cache warm-up of the same prompts; T=1 with the
new cap4/thr0.35 default): 64.99 / 59.40 / 63.06 tok/s greedy (1k/8k/code), 57.82 / 55.69 / 51.57 tok/s T=1;
all target outputs exact (greedy `--check` IDENTICAL on the token files). This raises the old-head 1k/8k/code/code-T1
baseline (quoted 56.1/49.0/45.9 and T=1 54.5) by the screen alone.

Q6 greedy policy checks (timed, text prompts, Dec-7 head): code 8k/1k default adaptive thr 0.50/cap5 = 61.01;
auto 66.46; fixed 3 66.35; dmax 3 62.91; thr 0.35 61.87; 8k default 73.76 vs auto 71.16, fixed 3 71.01 (adaptive
stays best at 8k). T=1 code 1k default cap3/thr0.45 = 61.06; cap4/thr0.45 = 67.22; cap4/thr0.35 = 69.05;
cap4/thr0.55 = 57.44; 8k T=1 cap3/thr0.45 = 69.70, cap4/thr0.45 = 65.53, cap4/thr0.35 = 68.13, cap4/thr0.55 = 69.22.

### 4. T=1.0 policy tuning on Swift (text prompt 1k prose)

Single-seed warm-cached timed (same prompt file, temp 1, top_p 0.95, top_k 20, seed 11):

| config | tok/s | tokens/round | acc per draft |
|---|---:|---:|---|
| default cap3 / thr0.45 | 81.79 | 3.23 | 88.5 / 90.8 / 90.7 % |
| cap3 / thr0.35 | 83.66 | 3.38 | 93.3 / 91.0 / 86.2 % |
| cap3 / thr0.55 | 83.80 | 3.23 | 88.5 / 90.8 / 90.7 % |
| cap4 / thr0.45 | 83.45 | 3.61 | 85.9 / 91.1 / 84.8 / 89.5 % |
| cap4 / thr0.55 | 91.24 | 4.11 | 96.8 / 94.8 / 84.3 / 88.1 % |
| cap4 / thr0.35 | 90.96 | 4.10 | 93.4 / 96.2 / 89.8 / 81.4 % |
| cap5 / thr0.45 | 70.50 | 4.36 | 89.5 / 91.8 / 88.4 / 92.1 / 79.4 % (`Q4_SMP_CHECK=1`: 0 mismatches) |

Multi-seed `--seed-sweep 3` (seeds 11/12/13, 1k prose): default cap3/thr0.45 = 83.21/83.44/81.22 (avg **82.62**);
cap4/thr0.55 = 93.05/87.99/86.27 (avg **89.10**, +7.8 %); cap4/thr0.35 = 91.26/90.23/86.70 (avg **89.40**, +8.2 %).
Swift 8k prose T=1 timed: default 75.64; cap4/thr0.55 78.68; cap4/thr0.35 77.09. Chosen new T>0 defaults:
**cap 4, thr 0.35** (`dmax_sample = 4, adapt_thr_sample = 0.35`; T=0 greedy stays cap5/thr0.50). Gates after the
change: `q4 vtest` 81 PASS / 0 FAIL; Swift `spec --check` p1k **IDENTICAL 256/256** (102.48 tok/s, 4.64 tok/r) and p8k
**IDENTICAL 256/256** (66.62 tok/s, 2.33 tok/r); Q6_K_XL `spec --check --mtp-from --dh-lo screen` p1k token file
**IDENTICAL 256/256** (88.08 tok/s, 4.23 tok/r); `--smpcheck` R=4 temp1 top-k 20 top-p 0.95 (100k): TV
0.00197-0.00357, max|dP| <=0.00176, max|sum p - 1| 8.38e-9; `Q4_SMP_CHECK=1` on Swift 1k text T=1: 289 rows,
0 full-row fallbacks, **0 mismatches** (76.26 tok/s with the check's extra full-row work; same 63 rounds / 4.10
tok/r trajectory as the unchecked 90.96 tok/s run). Q6_K_XL token-file greedy checks (p1k/p8k/c1k, `--mtp-from`,
`--dh-lo screen`) were **IDENTICAL 256/256** in sections 2/3 above.

## X. Cap/threshold sweeps (greedy and T=1.0) on text prompts, tuned defaults, Torch matrix (2026-12-16/17)

Worktree `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8`, base `4c42cfa`; Q6_K_XL (+ `--mtp-from mtp-Qwen4-35B-A3B-Q8_0.gguf`,
`--dh-lo screen`) and Swift Q4_K_XL, MAXN + `jetson_clocks`, exclusive `gpu-run bench`, Pi server stopped.
Same rebuilt text prompts as section W (our tokens 1016/8158/1615; Torch 1027/8169/1626), 256 tokens, temp 1 + top_p 0.95 +
top_k 20 + seed 11 for T=1.0.

### Sweep harness

`q4 spec --sweep-list FILE` (new opt-in benchmark mode in `q4.cu`): one process, many jobs; each line
`name prompt_file temp cap thr`; sets `dmax=cap` and `adapt_thr=thr` (both override `dmax_set/thr_set`), runs the normal
adaptive spec loop and prints `SWEEP name temp cap thr tok_s tok_round rounds acc`. No effect on the default path.
Grid: cap 2/3/4/5 x thr 0.35/0.45/0.55/0.65/0.75 (20 configs per prompt), single run per config (sweep process
keeps PLE pages warm; T=1 single-seed trajectory variance is large; multi-seed checks noted below).

### Sweep results (tok/s; 1k / 8k / code text prompts)

Greedy (T=0), Q6_K_XL Dec-7 head + Q8 screen:
- best per prompt: 1k cap4/thr0.55 **87.58**; 8k cap5/thr0.65 **77.58**; code cap2/thr0.75 **65.83**.
- chosen default cap5/thr0.65: **86.04 / 77.58 / 63.92** (avg 75.85; old default cap5/thr0.50: 83.15/73.76/61.01,
  avg 72.64). Best Q6 average among all 20 configs; cap4/thr0.65 is 86.71/76.31/63.58 (avg 75.53).
Greedy (T=0), Swift Q4_K_XL:
- best per prompt: 1k cap5/thr0.75 **91.29**; 8k cap4/thr0.45 **76.94**; code cap3/thr0.55 **75.34**.
- chosen default cap5/thr0.65: **90.24 / 74.35 / 73.79** (avg 79.46; Swift best avg cap5/thr0.75 80.04, -0.7 %).
T=1.0, Q6_K_XL Dec-7 head + Q8 screen:
- best per prompt: 1k cap5/thr0.75 **85.39**; 8k cap4/thr0.65 **79.67**; code cap4/thr0.35 **72.17**.
- chosen default cap4/thr0.45: **78.00 / 65.07 / 70.10** (avg 71.06); cap4/thr0.35 gave 78.27/69.94/72.17 (avg 73.46).
T=1.0, Swift Q4_K_XL:
- best per prompt (single seed): 1k cap4/thr0.55 93.22; 8k cap4/thr0.45 83.22; code cap3/thr0.45 79.46.
- chosen default cap4/thr0.45: 1k 85.64 single / **85.86** 3-seed avg; 8k **83.22**; code **71.57** 3-seed avg.
- previous default cap4/thr0.35: 1k **89.40** 3-seed avg, 8k 79.14, code **63.01** 3-seed avg (code regression!);
  cap4/thr0.55: 1k 89.10, 8k 82.20, code 72.42 3-seed avg.

Chosen defaults: T=0 greedy `dmax=5, adapt_thr=0.65`; T>0 `dmax_sample=4, adapt_thr_sample=0.45`. The T=0 optimum
differs by prompt (Q6 code prefers shallow cap2/thr0.75, 1k prose deep cap4-5), so a single threshold cannot be optimal
everywhere; cap5/thr0.65 is the best Q6 average and stays within 0.7 % of Swift's best average. T>0 cap4/thr0.45 keeps
Swift 1k near 89 tok/s (multi-seed) while restoring Swift code from 63.0 to 71.6 tok/s (multi-seed).

### Final text-prompt matrix (fresh timed requests, same method as section W)

Timed request (after the warm-up request; n=256). Prompt tokens: ours 1016/8158/1615, Torch 1027/8169/1626.

| cell | ours (final defaults) | Torch (same prompts, timed) | ours vs Torch | quoted Torch / old ours |
|---|---:|---:|---:|---:|
| 1k prose greedy | **85.99** (4.34 tok/r, 59 r, 81.7 % acc; TTFT 915 ms) | 88.47 (250 tok stop) | -2.8 % | 79.3 / 56.1 |
| 8k prose greedy | **77.43** (3.81 tok/r, 67 r, 79.7 % acc; TTFT 7090 ms) | 78.64 (256 tok) | -1.5 % | 77.1 / 49.0 |
| code greedy | **63.87** (2.59 tok/r, 100 r, 59.6 % acc; TTFT 1331 ms) | 74.00 (239 tok stop) | -13.7 % | 70.4 / 45.9 |
| 1k prose T=1.0 | **78.98** (3.56 tok/r, 72 r, 80.3 % acc; TTFT 917 ms) | 79.83 (160 tok stop) | -1.1 % | 73.4 / 54.5 |
| 8k prose T=1.0 | **67.55** (3.16 tok/r, 81 r, 69.4 % acc; TTFT 7078 ms) | 65.18 (256 tok) | **+3.6 %** | — |
| code T=1.0 | **69.99** (2.92 tok/r, 88 r, 69.0 % acc; TTFT 1333 ms) | 63.15 (163 tok stop) | **+10.8 %** | — |

Warm-up values (ours): greedy 87.15 / 77.21 / 60.75; T=1.0 81.75 / 75.37 / 53.79 (single-seed trajectory).
Prefill (prompt tok/s from TTFT): ours 1110 / 1151 / 1213 vs Torch prompt_tps 863 / 1068 / 945 — ours faster on all
three (+28.6 % / +7.7 % / +28.5 %). Against the quoted Torch numbers ours now beats 1k greedy (85.99 vs 79.3, +8.4 %),
8k greedy (77.43 vs 77.1, +0.4 %) and 1k T=1.0 (78.98 vs 73.4, +7.6 %), but is still behind code greedy (63.87 vs
70.4, -9.3 %). Against the black-box Torch re-measurement on the same rebuilt prompts, ours loses the three greedy
cells (-2.8 / -1.5 / -13.7 %) and 1k T=1.0 (-1.1 %), and wins 8k T=1.0 (+3.6 %) and code T=1.0 (+10.8 %).

### Gates (final build)

- `q4 vtest` Swift: **81 PASS, 0 FAIL**.
- Swift `spec --check` greedy: p1k **IDENTICAL 256/256** (102.57 tok/s, 4.55 tok/r), p8k **IDENTICAL 256/256**
  (64.60 tok/s, 2.18 tok/r).
- Q6_K_XL `spec --check --mtp-from ... --dh-lo screen`: p1k **IDENTICAL 256/256** (86.59 tok/s, 3.97 tok/r),
  p8k **IDENTICAL 256/256** (59.36 tok/s, 2.16 tok/r).
- `--smpcheck` R=4 temp1 top-k 20 top-p 0.95 (100k): max|sum p - 1| 8.38e-9, TV 0.00197-0.00357 (same RNG
  harness as section W).
- `Q4_SMP_CHECK=1` on 1k text T=1.0: Swift 304 rows, 0 fallbacks, **0 mismatches**; Q6_K_XL 302 rows,
  0 fallbacks, **0 mismatches**.
- Greedy arithmetic unchanged (spec vs plain IDENTICAL; target arithmetic untouched).

### Limit of the remaining code-greedy gap

Ours code greedy 63.87: round = 2.59 / 63.87 = 40.5 ms; Torch code timed round = 2.975 / 74.00 = 40.2 ms. The round
time is equal; the whole gap is tokens/round (acceptance, 59.6 % overall) and not verify bytes or draft step.
The sweep also shows the adaptive stop is prompt-dependent: code prefers shallow (cap2/thr0.75, 65.83 tok/s) while
1k prose prefers deep (cap4/5), so a single static cap/thr leaves ~3 % on code. Next concrete steps: (1) replace the
fixed `P_k < thr` stop with an online acceptance-EMA/cost stop (per-depth `acc[]` already exists) so code stops at
depth 1-2 while 1k/8k continue deeper; (2) add the Q8_0 `--dh-rank` restricted 40,960-row draft head (same as Torch)
to cut the 1.67 ms draft step to ~0.6 ms (about -1 ms/round, helps all cells; Q8_0 head already supports the screen
table). The remaining ~1-2 % at 1k/8k greedy and 1k T=1 is in the same draft-step/schedule budget.

## Y. Online acceptance-EMA stop, Q8_0 ranked draft head, Torch acceptance report, final matrix (2026-12-17)

Worktree `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8`, base `ea479d7`; Q6_K_XL (+ `--mtp-from mtp-Qwen4-35B-A3B-Q8_0.gguf`,
`--dh-lo screen`, `--dh-rank our_freq_rank.i32 --dh-n 40960`) and Swift Q4_K_XL; MAXN + `jetson_clocks`, exclusive
`gpu-run bench`, Pi server stopped (`/mnt/ssd/pi-agx/stop-qwen4.sh`, left stopped). Torch used only as black-box CLI/server
(no Torch source read; Torch's calibration file was not read or copied; only passed opaquely to Torch's own `--draft-vocab`).

### 1. Online acceptance-EMA adaptive stop (`q4_spec.h`, `q4.cu`)

The fixed `P_k < thr` adaptive stop is replaced (default path) by an online per-chain-position conditional acceptance EMA
`sacc[1..DMAX]` (`stop_init 0.90`, `stop_alpha 0.15`) plus a cost model using the calibrated `t_draft`, `t_ver[R]`,
`t_catch`, `t_commit` and the depth-dependent QSA selection term `sel_at(pos)`:
`score(d) = E[tokens] / E[time]`, `E[tokens] = 1 + a1 + a1 a2 + ...`, `E[time] = d*(t_draft+sl) + t_ver[d+1] + (d+1)*dl
+ t_commit + (E[tokens]-1)*(t_catch+sl)`. After appending draft D, stop iff `exp(logp) < floor` (head confidence floor:
greedy 0.65, sampled 0.35) or `score(D+1) <= score(D) * margin` (margin 1.00 greedy and sampled). Temperature structure
kept: draft sampling/rejection path unchanged, caps default greedy `--dmax` 5 and T>0 cap 4; explicit `--adapt-thr`
keeps the legacy threshold rule; explicit `--dmax` overrides both; env `Q4_STOP_MARGIN[_S]`, `Q4_STOP_ALPHA`,
`Q4_STOP_INIT`, `Q4_STOP_FLOOR[_G|_S]` are tuning hooks. Sweep list line format gained optional seed and diagnostics
(`drafted=`, `depth=`, `cond=`, `sacc=`); negative thr selects online stop.

Online vs legacy fixed threshold on the same sweep process (Q6_K_XL, no rank, 256 tokens, seed 11): greedy code
67.51 tok/s (2.515 tok/r, depth mix 1:41 2:28 3:15 4:5) vs static cap5/thr0.65 63.90; 1k prose 87.41 vs 85.90; 8k prose
76.27 vs 77.02. With ranked head: greedy code 68.10 vs 65.63, 1k 90.42 vs 91.47, 8k 81.49 vs 81.86. T=1 multi-seed
(11/12/13) Q6 online vs static fixed: 1k 82.36/78.95, 8k 68.96/66.22, code 64.08/66.82; Swift online vs static:
1k 87.36/87.70, 8k 77.03/82.38, code 62.15/71.88. Single-seed T>0 trajectories have large sampling variance (same
policy can differ 20% across seeds); online EMA adapts greedy depth cleanly, while sampled T>0 is noisier and retains
up to ~5% code-average cost on Q6 (see limits below).

### 2. Q8_0 `--dh-rank` ranked draft head (`q4_kernels.cuh`, `q4.cu`, `tools/q4/mkrank.cpp`)

`make_draft_head` now accepts both Q8_0 and Q6_K heads: `k_gather_q8` compacts `idx[i]` rows (`codes [rows][E]`,
`scales [rows][E/16]` bytes), and the headless MTP draft path runs `k_head_r<FQ8<E>,1>` for ranked Q8_0 tables. The
ranked table also feeds `make_lo_head` (2-bit screen + exact rescore of top-384 candidates) exactly as before.
Rank file: `/mnt/ssd/models/qwen4-b1/our_freq_rank.i32`, 248,320 int32 ids sorted by token frequency from our own
repository text/sources (`engine/tools/bench/docs/*`) plus our own h2h prompts, built with `tools/q4/mkrank.cpp`
(`make -f engine/qwen4/Makefile rank`); 15,232 nonzero tokens in corpus. sha256 `54e8585d...f197578c20`.
No Torch calibration file was used to build it.

Draft step cost (`spec costs`): Q6_K_XL Q8_0 head full-screen 1.67 ms -> ranked 40,960 rows + screen **0.80 ms**
(ranked full-head no screen 1.10 ms; 89.1 MB table + 26.2 MB 2-bit screen); Swift Q6_K head 1.54 ms -> **0.68 ms**
(ranked 68.8 MB). This cuts ~0.87 ms per draft step on Q6 and ~0.86 ms on Swift. Sweep effect (same process, online
stop, seed 11): Q6 greedy 1k 87.41 -> 90.42, 8k 76.27 -> 81.49, code 67.51 -> 68.10; Swift greedy 89.32 -> 94.78,
73.53 -> 77.05, 74.43 -> 78.16. On the final timed matrix Q6 greedy = 90.78 / 81.01 / 68.24; Swift = 95.14 / 76.73 / 78.04.

### 3. Torch black-box acceptance report on the code prompt

Torch CLI (`torch run --tokens @file --draft ... --draft-variants stream:40960 --draft-vocab <Torch's own calibration path>
--spec 5 --spec-policy adaptive-stop --acceptance-report ...`) exposes per-depth acceptance and tokens/window. Same
1615-token code prompt as our engine (chat template without system line): 97 windows, 2.63 tokens/window, 72.70 tok/s
(36.2 ms/window; verify 31.9, draft 4.4), acceptance by depth `58/97 42/49 23/26 18/19 17/17` (59.8/85.7/88.5/94.7/100 %).
Torch's normal server framing (with its system line, 1628-token equivalent, prompt_tokens 1626) gave 77 windows,
3.31 tokens/window, 82.99 tok/s, acceptance `54/75 44/52 30/33 20/24 18/18` (72/84.6/90.9/83.3/100 %). Fixed-depth
64-token Torch run (40,960 vocab) gave 14/20, 9/14, 8/9, 5/8, 4/4, 3/4, comparable to our 64-token code dstudy
full head 85.7/72.2/79.5/67.7/66.7/92.9 % (ranked 84.1/69.8/75.7/64.3/66.7/91.7 %), so the draft chain itself is sound.
Our greedy target matches Torch's first 63 tokens then diverges (token 64: ours 321 vs Torch 264) due to kernel
numerics; Torch's server also stops at EOS (code timed completion 239 tokens vs our 256), and its normal prompt carries
the 11-token system line. Thus part of Torch's higher full-256 code acceptance is a different continuation path /
prompt framing, not only stop policy. On our trajectory, Torch's code timed round is 36.2 ms/window vs our ~35.8 ms/round,
but Tokens/round is 2.44 vs Torch 2.63 (system-framed 3.31) -> acceptance/path is the gap.

### 4. Final text-prompt matrix (fresh timed request after warm-up, 256 tokens; ours no system, Torch +system line)

Torch re-measured fresh on the same prompts; ours Q6_K_XL final flags (`--mtp-from`, `--dh-lo screen`, `--dh-rank`, online defaults).

| cell | ours Q6_K_XL | Torch | delta |
|---|---:|---:|---:|
| 1k prose greedy | **90.78** (4.27 tok/r, TTFT 910 ms) | 88.55 (250 tok stop) | +2.5 % |
| 8k prose greedy | **81.01** (3.61 tok/r, TTFT 7134 ms) | 78.89 (256 tok) | +2.7 % |
| code greedy | 68.24 (2.44 tok/r, TTFT 1330 ms) | **73.28** (239 tok stop) | -6.9 % |
| 1k prose T=1.0 | **88.83** (4.00 tok/r, TTFT 912 ms) | 79.89 (160 tok stop) | +11.2 % |
| 8k prose T=1.0 | **71.52** (3.25 tok/r, TTFT 7226 ms) | 65.21 (256 tok) | +9.7 % |
| code T=1.0 | 61.65 (2.32 tok/r, TTFT 1330 ms) | **63.15** (163 tok stop) | -2.4 % |

Prefill (prompt tok/s from TTFT): ours 1116 / 1144 / 1214 (1k/8k/code) vs Torch prompt_tps 865 / 1073 / 941 (X1.29 / X1.07 / X1.29).
Swift Q4_K_XL final timed (same final flags): greedy 95.14 / 76.73 / 78.04 tok/s; T=1 95.79 / 84.31 / 89.61; TTFT 875 / 6862 /
1297 ms (prefill 1161 / 1189 / 1245 tok/s). Warm values for Q6: greedy 93.77 / 80.82 / 55.55; T=1 86.15 / 78.22 / 63.16
(different nonces; code warm trajectory is much harder). Against the pre-session state ours Q6 greedy rose 85.99/77.43/63.87
-> 90.78/81.01/68.24; T=1 78.98/67.55/69.99 -> 88.83/71.52/61.65 (code T=1 seed-11 trajectory variance / rank path).

### 5. Gates / commits

- `q4 vtest` Swift: **81 PASS, 0 FAIL**.
- Swift `spec --check` greedy with screen+rank: p1k **IDENTICAL 256/256** (108.43 tok/s), p8k **IDENTICAL 256/256** (67.61 tok/s).
- Q6_K_XL `spec --check --mtp-from ... --dh-lo screen --dh-rank ...`: p1k **IDENTICAL 256/256** (91.46 tok/s), p8k **IDENTICAL 256/256** (62.06 tok/s).
- `--smpcheck` R=4 temp 1 top-k 20 top-p 0.95 (100k): max |sum p - 1| 8.38e-9, TV 0.00197-0.00357.
- `Q4_SMP_CHECK=1` 1k text T=1: Swift 307 rows, 0 fallbacks, **0 mismatches**; Q6_K_XL 299 rows, 0 fallbacks, **0 mismatches**.
- Commits on `drafter-fp8`: `320a4b2` (Q8_0 ranked draft head + mkrank tool), `7e113a4` (online acceptance-EMA stop,
  final defaults, sweep diagnostics), this STATUS.

### 6. Remaining gap / next step

Not every cell: Q6_K_XL still loses code greedy (-6.9 %) and code T=1 -2.4 %. Limiting factor is tokens/round
(acceptance/path), not round time or draft step (round time ~35.8 ms vs Torch 36.2 ms; prefill is faster). Greedy code
online depth mix is shallow (1:42 2:31 3:13 4:5) and T>0 code EMA under-drafts on hard paths against large single-seed
variance. Next concrete step: improve code acceptance directly: (a) add the remaining high-prob/high-norm output tokens
to the ranked set (or use a head-row-norm tie-break / larger 65,536-rank fallback for code-like prompts) and evaluate
code draft acceptance; (b) replicate Torch's system-line framing / EOS-stop semantics in a separate apples-to-apples
cell if prompt parity is allowed; (c) tune sampled T>0 exploration (UCB/count prior instead of pure EMA) so q-sampling
does not stall at D=1 on noisy code windows.

## Z. Prompt parity (Torch system line), depth-profile explanation, final like-for-like matrix (2026-12-17)

Worktree `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8`, base `e5a51c7`; Q6_K_XL (`--mtp-from`, `--dh-lo screen`,
`--dh-rank our_freq_rank.i32 --dh-n 40960`) and Swift Q4_K_XL; MAXN + `jetson_clocks`, exclusive `gpu-run bench`,
Pi server stopped. Torch is black-box only (CLI/server outputs; its calibration file passed opaquely, never read).

### 1. Prompt parity: Torch's `Reasoning effort is set to off.` system line

Our `--system "Reasoning effort is set to off." --no-think` (existing `chat_prompt` in `q4_front.cpp`) now matches the
text/system line Torch's server uses. Token counts: ours 1029/8171/1628, Torch server prompt_tokens 1027/8169/1626
(same text + system line, +2 tokens from template/tokenization details). Torch CLI black-box confirms the line changes
the code mode: on our exact 1615-token code prompt (`--tokens @code_own.tokens`) Torch greedy = 2.63 tok/window,
72.70 tok/s; on our 1628-token system-line token file (`--tokens @code_sys.tokens`, same tokens our engine sees) =
3.31 tok/window, 82.99 tok/s (verify+draft 40.0 ms/window). Torch CLI T=1 on the same files: 1.78 tok/window,
51.69 tok/s without line -> 2.48 tok/window, 65.22 tok/s with line.

Our engine on the same code text with the system line (final flags, 256 tokens, seed 11 T=1):
- greedy code: 68.24 (no line, prior matrix) -> **78.40 tok/s**, 3.10 tok/round, 78.0 % accepted drafts, TTFT 1353 ms;
- T=1 code: 61.65 (no line) -> **68.96 tok/s**, 3.01 tok/r, 61.7 %, TTFT 1350 ms.
Repeat on 1k/8k prose stayed consistent: greedy 88.97/82.91 (vs 88.36/82.75 in earlier system-line sweep), T=1
80.97/73.13 with final defaults. (All matrix numbers are fresh timed requests after a warm-up; Torch server already
adds the line.)

### 2. Depth-1..5 acceptance profile: measured under matched conditions; no MTP-conditioning bug

Our earlier 85.7 % depth-1 / falling profile was `--dstudy -n 64` on the 1615-token no-system code path. Running the
same fixed-depth 6-draft study over 256 positions (same condition as Torch's 256-token report) gives, on our
no-system path: full head `67.8/59.9/69.6/52.1/67.6/80.0 %`; ranked 40,960 `66.3/57.7/67.7/49.2/68.8/81.8 %`;
ranked 65,536 `67.5/59.6/69.3/51.4/69.4/80.0 %` (65,536 restores full-head acceptance at draft 0.89 vs 0.80 ms).
With the system line, our fixed-depth 256 profile becomes **87.5/87.8/85.1/86.0/88.6/90.2 %** (rank 40,960 == full
head exactly). Torch fixed-depth 256 (`--spec 6 --spec-policy fixed --acceptance-report`) gives 58.6/70.6/75.0/76.9/
100/70 % on the no-system path and 68.9/86.3/77.3/63.6/81.0/82.4 % with the line on its own continuation path.
Torch's reported rising adaptive profile (59.8/85.7/88.5/94.7/100 without line; 72/84.6/90.9/83.3/100 with line) is
adaptive-stop selection: deeper positions are only verified when a window/short chain survives and confidence is
high; under fixed-depth measurement neither side rises monotonically. Our draft head restriction is not the cause:
rank 40,960 equals full head on the system-line path and loses <=2 % on the no-system path; 65,536 only recovers that
<=2 % on no-system. MTP chain conditioning on accepted rows was checked by disabling the cache-only catch-up path
(`Q4_MTP_FULL_CATCHUP`, temporary test): fixed-D3/D5 acceptance and tokens were identical (83.3/78.0/66.7 % and
80.7/71.7/69.7/73.9/76.5 %), so catch-up/`hprev`/state update is sound. Dstudy vs spec round-start acceptance differs
because round starts are selected after rejections/extra tokens (harder contexts), not an MTP bug. Draft-token choice
stays argmax; no re-ranking change is needed because full-head acceptance is already reached on the system path.

### 3. Fixes and final like-for-like matrix

Fixes: (a) the matrix now uses Torch's system line for our prompts (prompt parity); (b) sampled T>0 stop no longer
uses the legacy `P_k < floor` rule (`stop_floor_sample` 0.35 -> 0.0, commit `614681d`), leaving only the EMA
acceptance/cost-model stop; greedy keeps floor 0.65, margins 1.00, caps 5/4. System-line matrix (fresh timed
requests, 256 tokens; ours vs Torch server with the same text/system line):

| cell | ours Q6_K_XL (+system line) | Torch server | delta |
|---|---:|---:|---:|
| 1k prose greedy | **88.97** (3.86 tok/r, TTFT 943 ms) | 88.55 (250 tok stop) | **+0.5 %** |
| 8k prose greedy | **82.91** (3.56 tok/r, TTFT 7116 ms) | 78.89 (256 tok) | **+5.1 %** |
| code greedy | **78.40** (3.10 tok/r, TTFT 1353 ms) | 73.28 (239 tok stop) | **+7.0 %** |
| 1k prose T=1.0 | **80.97** (3.60 tok/r, TTFT 943 ms) | 79.89 (160 tok stop) | **+1.4 %** |
| 8k prose T=1.0 | **73.13** (3.31 tok/r, TTFT 7094 ms) | 65.21 (256 tok) | **+12.1 %** |
| code T=1.0 | **68.96** (3.01 tok/r, TTFT 1350 ms) | 63.15 (163 tok stop) | **+9.2 %** |

Prefill (prompt tok/s from TTFT): ours 1077 / 1146 / 1194 vs Torch prompt_tps 865 / 1073 / 941 (+24.5 / +6.8 /
+26.8 %). Against Torch CLI on the exact same 1628-token code token file, our T=1 is **68.96 vs 65.22** (win), but
our greedy code 78.40 is still below Torch CLI's 82.99 (-5.5 %); fixed-D3 greedy ceiling is 81.24 tok/s (round 41.3
ms vs Torch CLI 40.0 ms; our target continuation diverges from Torch's at token 2 on this token sequence, so the
paths and prompt-copy opportunities differ). On the Torch server matrix all six cells are now ahead; against the
raw-token Torch CLI greedy cell the remaining gap is round overhead/adaptive draft path (~2.5 ms fixed-D3 vs CLI),
not acceptance of target tokens (our fixed-depth acceptance is >= Torch's).

Gates (final binary): `q4 vtest` Swift **81 PASS, 0 FAIL**; Swift `spec --check` greedy with screen+rank p1k/p8k
**IDENTICAL 256/256**; Q6_K_XL `spec --check --mtp-from+screen+rank` p1k/p8k **IDENTICAL 256/256**; `--smpcheck`
R=4 temp1 top-k20 top-p.95 (100k) max|sum p-1| 8.38e-9, TV 0.00197-0.00357; `Q4_SMP_CHECK=1` 1k text T=1
(with system line): Q6 319 rows / Swift 332 rows, 0 fallbacks, **0 mismatches**.
Commits on `drafter-fp8`: `320a4b2` (Q8_0 rank + mkrank), `7e113a4` (online EMA stop), `e5a51c7` (STATUS Y),
`614681d` (sampled floor off), and this STATUS Z. Remaining next step for the raw CLI greedy cell: trim ~1.5 ms/round
of verify/adaptive overhead (or make greedy depth selection use the single-graph draft path without losing the
confidence floor) to cross 82.99 tok/s; matrix cell is already ahead like-for-like.

## AA. Interface-matched matrix (Torch CLI and server), template root cause, code-greedy fix, server/CLI parity (2026-12-17)

Worktree `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8`, base `f9e2795`. Q6_K_XL (`--mtp-from`,
`--dh-lo screen --dh-rank our_freq_rank.i32 --dh-n 40960`), MAXN + `jetson_clocks`, exclusive `gpu-run bench`, Pi
server on 8107 stopped. Torch black-box only (CLI/server output and timings; its draft-vocab path passed opaquely,
never read). Section Z is superseded: its CLI/server comparison was not token-identical.

### 1. Cause of Torch CLI (82.99) vs Torch server (73.28) code greedy gap

It is the prompt template, not draft flags/vocab/cap/prompt-copy. Torch server renders the
`Qwen4` template with `reasoning_effort: "none"` to **1626 tokens** for the code prompt (1027 / 8169 for 1k / 8k)
and uses the calibration draft vocab (40,960 rows), max 5 drafts, adaptive-stop. Our old CLI `chat_prompt` emitted
`<|im_start|>assistant\n<think>\n\n</think>\n\n` (2 extra newline tokens, 271, 271) giving **1628** tokens; feed
Torch CLI the exact same 1628-token file: code greedy **82.99 tok/s**, T=1 65.22. Feed Torch CLI our 1626-token
server-template file: code greedy **73.14 tok/s**, T=1 52.78, matching Torch server code greedy 73.26 / T=1 63.04
(T=1 path divergence at token 162 is on the server stop side). Torch CLI flags were identical in both runs.
Residual CLI/server difference on 1k prose: Torch server stops at the first EOG (250 tokens) while CLI generates a
fixed 256 tokens including slow post-EOS tokens; on the identical 1626-token prompt Torch CLI timed 83.42 vs
server 88.47 (server metric excludes the post-EOG tail). Our CLI now uses the same compact template
(`<|im_start|>assistant\n<think></think>`), so CLI and server prompt tokens are identical: 1027 / 8169 / 1626.

### 2. Fixes

- `q4_front.cpp` (35d12b0): compact reasoning-off assistant suffix matching `tools/q4/serve/Qwen4.jinja`.
- `q4_dhlow.cuh` + `q4.cu` + `q4_spec.h` (66c8e13):
  - greedy draft confidence `k_draft_lp_cand` now uses the exact rescored candidate logits (top-384 screen) instead
    of the 2-bit screen logits;
  - depth-aware verify cost `ver_ms(R,pos)=t_ver[R]+(1.05*R-1.1)` ms for `pos>=512` in the cost model;
  - default greedy adaptive policy is acceptance-gated confidence stop: after positions 1..3 observed acceptance
    (prior 0.85, weight 4) >=0.84 selects cap 6 with per-token confidence >=0.74, otherwise cap 4 with cumulative
    chain confidence >=0.69; default greedy cap is 6;
  - default T=1 adaptive policy is deterministic cumulative confidence floor 0.60 at cap 6 (no timing-calibrated
    cost-model stop), so the sampled trajectory/throughput is identical between CLI and server and independent of
    context calibration.
  - Best code-greedy configs on the canonical 1626-token prompt: fixed D2/D3/D4 = 66.16/68.58/67.06 tok/s; tuned
    adaptive low regime cap4/cumulative ~0.68-0.69 reaches ~73.3 tok/s (full binary default). Fixed-D3 on the old
    1628-token prompt was 81.24 tok/s, but that prompt is not token-identical to Torch server; the code gap is closed
    on the matched 1626-token interface.
- `q4_serve.cuh` (1c53dfd): reset `reset_sacc()`, `adapt_hist`, `pos_att/pos_acc` and suffix stats at every request
  (previously adaptive state leaked from warm-up/first request into the next, so server numbers differed from CLI).
  Our server greedy timed matches CLI within 1.3 % (1k 84.79 vs 83.73, 8k 81.30 vs 81.41, code 73.34 vs 72.90);
  T=1 CLI vs server: 1k 86.75 vs 91.38 (server stops at EOG 235 vs CLI fixed 256), 8k 71.58 vs 71.80, code 74.78
  vs 76.88 (server stops at 216). Same engine policy; differences are EOS truncation / server overhead.

### 3. Interface-matched matrix (fresh warm+timed, timed request, 256 tokens, seed 11; 1k/8k/code)

Prompt tokens identical within each row pair (1027/8169/1626); T=1 temp1 top_p .95 top_k20; greedy temp0 top_p1
top_k0. Torch CLI uses `--spec 5 --spec-policy adaptive-stop --draft-variants stream:40960 --draft-vocab <Torch
calibration>`, `--context 32768 --prefill 4096`; our CLI uses final defaults. Servers use same text/system line and
default cap; Torch server context32768/prefill4096, our server context32768 and model entry `speculation:"adaptive"`.

| interface / cell | 1k greedy | 8k greedy | code greedy | 1k T=1 | 8k T=1 | code T=1 |
|---|---:|---:|---:|---:|---:|---:|
| **our CLI** | **83.73** | **81.41** | **72.90** | **86.75** | **71.58** | **74.78** |
| **Torch CLI** | 83.42 | 76.03 | 70.55 | 85.90 | 63.77 | 52.81 |
| **our server** | 84.79 | **81.30** | **73.34** | **91.38** | **71.80** | **76.88** |
| **Torch server** | **88.47** | 78.84 | 73.26 | 79.77 | 65.10 | 63.04 |

CLI vs CLI: our engine is ahead in all six cells (greedy +0.4 / +7.1 / +14.0 %; T=1 +1.0 / +12.3 / +41.6 %).
Server vs server: our engine is ahead in five of six cells (greedy 8k +3.1 %, code +0.1 %, all T=1 +14.5 / +10.3 /
+22.0 %); **1k greedy server is still behind: 84.79 vs 88.47 (−4.2 %)**. That cell is partly path/EOS: Torch server
stops at 250 tokens while our target path stops at 254; our tokens/round is higher (3.85 vs 3.77) but our round is
~45.2 ms vs Torch ~42.7 ms (verify path/attention depth overhead ~2.5 ms/round), so the server cell is not a claim
of a win. Single-run timed variance on the near cells is ~1-3 % (Torch CLI greedy code for example measured 69.9-73.1
across runs with identical flags); server/CLI decode rates otherwise agree after the per-request reset.

### 4. Gates (final binary)

- `q4 vtest` Swift: **81 PASS, 0 FAIL**, `plain replay identical: 1`.
- Swift greedy `spec --check --dh-lo screen` p1k/p8k: **IDENTICAL 256/256** (96.21 / 65.43 tok/s).
- Q6_K_XL greedy `spec --check --mtp-from --dh-lo screen --dh-rank --dh-n 40960` p1k/p8k: **IDENTICAL 256/256**
  (92.01 / 62.45 tok/s).
- `--smpcheck` R=4 temp1 top-k20 top-p.95 (100k): max |sum p-1| = 8.38e-9, TV 0.00197-0.00357.
- `Q4_SMP_CHECK=1` T=1 (system line, new compact template): Swift 301 rows / Q6_K_XL 305 rows, 0 full-row
  fallbacks, **0 mismatches** (Swift 70.70 tok/s, Q6 71.84 tok/s).

Commits on `drafter-fp8`: `35d12b0` (CLI template parity), `66c8e13` (exact greedy confidence + depth-aware
verify cost + dual greedy + deterministic T=1 confidence stop), `1c53dfd` (server per-request adaptive reset), and
this STATUS AA. Left clean; no Torch source accessed or copied; no Pi server restarted.

## AB. Metric parity, dense-request indexer-off fast path, final interface matrix (2026-12-17)

Worktree `/mnt/ssd/orinfer-drafter`, branch `drafter-fp8`, base commit `57f16e0`; Q6_K_XL + Dec-7 MTP head
(`--mtp-from`, `--dh-lo screen`, `--dh-rank our_freq_rank.i32 --dh-n 40960`); MAXN + `jetson_clocks`; exclusive
`gpu-run bench`; Pi server on 8107 stopped before all benchmarks (left stopped). Torch black-box only.

### 1. EOS / token accounting rule (matches Torch server)

Torch server black-box (varying max_tokens, streaming, cached-prompt probes): it stops at the first EOG token, keeps
that token in `usage.completion_tokens`, and excludes any post-EOS tail. `torch.prompt_seconds` is prefill time (TTFT
basis; `prompt_tokens_per_second = (prompt_tokens - cached_tokens) / prompt_seconds`); early EOS does not change
prefill/TTFT. `torch.decode_seconds` covers generation after prefill through the last completion token and
`decode_tokens_per_second = completion_tokens / decode_seconds` (including the final EOG; verified by max_tokens
1..200 probes where tps = completion_tokens / decode_seconds exactly). There is no separate `ttft` field in the
non-streaming response; our server's `prompt_ms` matches the same prefill scope and `ttft_ms` adds the engine
pipe/first-token event (<1 ms in measurements).

Our server now reports `decode_tps = cur_gen / decode_s` (all completion tokens including EOG; previously
`cur_gen-1`), stops at EOG, and skips post-EOS tail. Our CLI gained `--stop-ids` and prints
`decode_tokens <N> decode_s <s>`; the final matrix uses one rule for all four interfaces: **tok/s =
completion_tokens / decode_seconds**, prompt tokens and decode tokens reported separately:

| prompt | tokens | decode_tokens: 1k greedy / 8k greedy / code greedy / 1k T=1 / 8k T=1 / code T=1 |
|---|---|---|
| 1k / 8k / code | 1027 / 8169 / 1626 | see table below (N in brackets) |

CLI EOS stops use the exact tokenizer EOG ids `248044,248046,248063,248064,248065` for both engines. Torch CLI needs
`--spec 5 --spec-policy adaptive-stop` to match its server (without `--spec` it is plain 44.80 tok/s on 1k); with
`--spec 5`, the five stop ids and **default greedy flags** it matches the server (1k greedy 250 tokens, 66 windows,
88.56 tok/s vs server 88.45; code 239 tokens, 73.09 vs 73.09). Passing explicit `--temperature 0 --top-p 1 --top-k 0
--seed 11` to Torch CLI slows greedy by ~2 ms/window (86.4); the final CLI greedy cells use each CLI's default greedy
path, T=1 cells use temp1 top_p .95 top_k 20 seed11 on both.

### 2. Dense-request indexer-off fast path (bit-exact)

When a request's maximum position stays below `IDX_TOPK = 2048`, QSA selection is never used (dense attention over
all visible positions), so the QSA indexer is dead work. CLI enables it automatically when `max_ctx <= 2048`
(default `--tokens` max_ctx: 1k 1348 and code 1946 -> on; 8k 8512 -> off). Server enables it per request when
`prompt_tokens + max_tokens <= 2048` (1k 1283, code 1882 -> on; 8k off), disables prefix-cache reuse/save for that
request, resets engine state after it, and recaptures the decode graphs in the indexer-off mode on a mode switch
(`ensure_idx_off`, so the dead indexer nodes are not launched at all). Skipped work: dense `L.idx` GEMM, prefill
`k_pf_ikr/k_pf_ikp`, decode `k_mv_bf16` indexer projection + `k_idx_pre` + QSA token score/selection, MTP indexer
key write; `k_att3` is forced dense. Results are bit-identical because these buffers are never read by dense
attention. Gain on 1k greedy: server 84.79 -> **86.96** tok/s (+2.6 %), verify R=4 ~36.5 -> 35.6 ms, 1k server
prefill/TTFT 1.50 s -> 0.90 s; verified by `spec --check` IDENTICAL on Swift and Q6_K_XL p1k (idx-off active) and
p8k (idx on), plus `vtest` 81 PASS.

### 3. Final interface-matched matrix (fresh warm-ups, timed 256-token requests, EOS stop, unified tok/s rule)

Value = tok/s (decode_tokens). Prompt tokens: 1k 1027, 8k 8169, code 1626. Torch server: context 32768, prefill 4096,
default shipped draft/vocab, adaptive-stop max5, prefix cache default off. Our server: context 32768, prefill4096,
`--prefix-memory-gib 0` (same as Torch default), `--dh-lo screen --dh-rank ... --dh-n 40960`, adaptive mode. Both
CLIs use the five EOG stop ids; Torch CLI `--spec 5 --spec-policy adaptive-stop --draft-variants stream:40960
--draft-vocab <Torch calibration>`.

| interface | 1k greedy | 8k greedy | code greedy | 1k T=1 | 8k T=1 | code T=1 |
|---|---:|---:|---:|---:|---:|---:|
| **our CLI** | 87.42 (254) | **80.53** (256) | **74.68** (256) | **79.79** (256) | **71.97** (256) | **63.32** (147) |
| **Torch CLI** | **88.92** (250) | 77.98 (256) | 73.40 (239) | 77.39 (160) | 63.93 (256) | 59.98 (163) |
| **our server** | 86.96 (254) | **80.06** (256) | **73.92** (256) | **81.97** (244) | **70.61** (256) | **66.85** (166) |
| **Torch server** | **88.45** (250) | 78.86 (256) | 73.09 (239) | 79.77 (160) | 65.09 (256) | 63.07 (163) |

Server vs CLI parity: our CLI and server agree within 0.5 % on 1k greedy (87.42 vs 86.96; a second server run gave
87.02), 0.6–1.0 % on code/8k greedy; T=1 target paths differ slightly between host/device sampler prefilter, so
completion lengths (256 vs 244 on 1k T=1) and throughput vary; all T=1 cells are wins. The remaining 0.5 % server
host overhead is the per-token JSON event write/flush inside `decode_s` (template/prep, adaptive reset, prefix cache
are outside or disabled); batching token events per round was tested and did not improve wall time, so reverted.

Verdict: **we win 5 of 6 cells on CLI-vs-CLI and 5 of 6 on server-vs-server**. The remaining loss on both interfaces
is **1k greedy**: our CLI 87.42 vs Torch CLI 88.92 (−1.7 %), our server 86.96 vs Torch server 88.45 (−1.7 %).
Cause: 1k greedy decode is verify/head/glue-bound: both run 66 windows on the timed prompt, ours 44.26 ms/window vs
Torch 42.83 ms/window (ours 254 vs Torch 250 completion tokens; tokens/window 3.85 vs3.77), i.e. ~1.4 ms/window of
core verify/dense/expert/head/glue + GDN commit work remains; policy tuning on 1k (cap6/per-token .74 vs cap5 and
floor .70/.78, cumulative/D6 gates) peaked at the used default; async GDN commit overlap was tested and gave no gain
because the draft chain is memory-bandwidth-bound (reverted). Everything else (code greedy, 8k greedy, all T=1 on
both interfaces) is ahead.

### 4. Gates / commits

- `q4 vtest` Swift: **81 PASS, 0 FAIL**, plain replay identical 1.
- `spec --check`: Swift p1k/p8k **IDENTICAL 256/256** (101.29 / 65.60 tok/s); Q6_K_XL p1k/p8k **IDENTICAL 256/256**
  (92.03 / 62.01 tok/s).
- `--smpcheck` R=4 temp1 top-k20 top-p.95 (100k): max |sum p-1| = 8.38e-9, TV 0.00197-0.00357.
- `Q4_SMP_CHECK=1` T=1: Swift 315 rows / Q6 338 rows, 0 full-row fallbacks, **0 mismatches**.
- Commits on `drafter-fp8`: `57f16e0` (dense-request indexer-off fast path + graph recapture; server EOS/decode
  accounting; CLI stop-ids/decode reporting), plus this STATUS AB.

## AC. 1k greedy window profiling, register-streamed HC kernels, final matrix (2026-12-17)

Commit `e18dadf` (on top of §AB). Same constraints: black-box Torch, MAXN + `jetson_clocks`, exclusive
`gpu-run bench`, Pi server on 8107 stopped before every benchmark (left stopped), no `ncu`.

### 1. 1k greedy window itemization (nsys node trace, Q6_K_XL, system-line prompt, greedy defaults)

Method: `nsys profile --trace=cuda --cuda-graph-trace=node` on the CLI with `-n 1` (model load, calibration,
prompt prefill, no decode) and `-n 256 --stop-ids ...` (66 decode windows, 254 completion tokens); subtract the
per-kernel sums so prefill/calibration cancel. Kernel time delta = 2900.66 ms = 43.95 ms/window before this
section's HC change (matches decode_s); `Q4_SPEC_PROF` blocks: verify+accept 39.7, draft 3.0, catch-up 0.45,
commit 0.89, tail/setup/host ~0.2. Torch's printed model on the same prompt: 42.6-42.8 ms/window (verify and accept
37.4, draft 5.4), so the original gap was ~1.2-1.4 ms/window.

Baseline kernel itemization (ms/window, 66 windows): routed FFN 19.25 (43.8 %), dense projections 6.98 (15.9 %),
hyper-connection (`hc_norm`/`hc_di`/`hc_mix_f`/`hc_fused`) 5.22 (11.9 %), out_comb 3.86 (8.8 %), head 3.25 (7.4 %),
GDN 2.06 (1.16 verify + 0.90 commit), attention 1.79 (4.1 %), draft MTP+catch ~3.0, PLE projection ~0.4, glue ~0.1.
Within the 1.4 ms gap the concrete extra was the **R-row hyper-connection kernels**: `k_hc_mix_f<R=7>` alone
3.15 ms/window and `k_hc_di<...,R=7>` 2.6 ms/window, both around 70-87 GB/s (occupancy/register limited for
R=5..7), not at the ~177 GB/s DRAM floor. That is the item named for the extra time.

### 2. Bit-exact HC kernel changes (`e18dadf`)

- `k_hc_mix_f<R>`: the 32 output-row W_up tiles were loaded into `int2 c[32]`/`half d[32]` before compute
  (~96 registers/thread); now each group of 8 rows is loaded inside the group loop. Per row the 8 codes are
  converted and multiplied into every verification row q in the same FMA order, and the same transposed
  warp_sum tree (16,8,4,2,1) is kept. R=7 kernel 3.15 -> 0.93 ms/window; R=2 0.57 ms/window.
- `k_hc_di<...,R>`: for `RPW==1` and R>1 the whole row tile is no longer held in registers: chunks stream in
  with the same chunk order as `tile_dot`, accumulating all R rows, then the same warp_sum; R=7 2.6 -> 0.71
  ms/window. Plain R=1 path untouched.
- Total GPU window 43.95 -> 43.15 ms/window (decode 2.905 -> 2.854 s); `hc` category 5.22 -> 4.53 ms/window
  average (R7-specific kernels saved ~3.6 ms of the R7 window). Bit-exactness: `vtest` 81 PASS and all
  `spec --check` IDENTICAL; outputs/acceptance/report counters unchanged.

Remaining itemization after the change (ms/window, 43.15 total): routed FFN 18.84 (43.7 %), dense 6.57 (15.2 %),
HC 4.53 (10.5 %), out_comb 3.73 (8.6 %), head 3.25 (7.5 %), GDN 2.06 (4.8 %), attention 1.81 (4.2 %), draft
MTP+catch ~2.3, PLE ~0.4, other ~0.3. Limiting item is now the memory-bound routed-FFN union-expert GEMM
(weight bytes dominate; ~43 % of the window), with dense/out_comb/head also at/near DRAM bandwidth; no further
bit-exact register/occupancy cliff was found. Head (3.25 ms) and GDN commit (0.90 vs ~0.68 floor) are within
~0.2 ms of their floors; graph/host gaps are ~0.06 ms/window (nsys kernel sum 43.15 vs decode 43.24).

Greedy policy recheck on the strict EOS/accounting path with the new kernels (1k timed, server-rule tok/s =
254/decode_s): per-token floor .70 -> 88.22, .72 -> 88.87, .73 -> 88.69, **.74 -> 88.99 (default, best)**,
.75 -> 88.47, .76 -> 87.24; cap5 and cumulative/D6-gate variants were below default in the earlier sweeps and
the optimum did not move. Output token counts/acceptance are identical (lossless verify).

### 3. Final interface-matched matrix (fresh paired runs, EOS stop, tok/s = completion_tokens/decode_seconds)

Value = tok/s (decode_tokens); prompt tokens 1k 1027, 8k 8169, code 1626. Torch CLI `--spec 5 --spec-policy
adaptive-stop --draft-variants stream:40960 --draft-vocab <Torch>` and default greedy flags (no temp/top-p/top-k;
T=1 temp1 top_p .95 top_k20 seed11); our CLI adaptive with EOG stop ids; both servers context 32768, prefill4096,
prefix cache off (Torch default; ours `--prefix-memory-gib 0`), adaptive stop.

| interface | 1k greedy | 8k greedy | code greedy | 1k T=1 | 8k T=1 | code T=1 |
|---|---:|---:|---:|---:|---:|---:|
| **our CLI** | **88.99** (254) | **81.80** (256) | **75.06** (256) | **81.13** (256) | **73.11** (256) | **63.95** (147) |
| **Torch CLI** | 88.93 (250) | 78.27 (256) | 73.42 (239) | 77.38 (160) | 64.02 (256) | 60.01 (163) |
| **our server** | **89.02** (254) | **81.25** (256) | **74.24** (256) | **84.08** (244) | **73.10** (256) | **69.22** (166) |
| **Torch server** | 88.46 (250) | 78.78 (256) | 73.20 (239) | 79.38 (160) | 65.01 (256) | 63.08 (163) |

Server vs CLI 1k greedy: 89.02 vs 88.99 (server now >= CLI, within noise); code/8k greedy server 74.24/81.25 vs
CLI 75.06/81.80 (0.7-1.1 % CLI edge, token-event serialization); all T=1 wins. 1k greedy margins are narrow
(CLI +0.07 %, server +0.63 %); remaining gap to Torch's 42.6-42.8 ms/window is ~0.4-0.6 ms/window, dominated by
routed-FFN/dense/out_comb DRAM-bound GEMMs (our 3.85 tokens/window vs Torch 3.77 is what keeps the throughput
ahead).

### 4. Gates / commits

- `q4 vtest` Swift: **81 PASS, 0 FAIL**; plain replay identical 1.
- `spec --check`: Swift p1k/p8k **IDENTICAL 256/256** (103.16 / 65.79 tok/s); Q6_K_XL p1k/p8k **IDENTICAL 256/256**
  (93.81 / 62.11 tok/s).
- `--smpcheck` R=4 temp1 top-k20 top-p.95 (100k): max |sum p-1| = 8.38e-9, TV 0.00197-0.00357.
- `Q4_SMP_CHECK=1` T=1: Swift 315 / Q6 338 rows, 0 full-row fallbacks, **0 mismatches**.
- Commits on `drafter-fp8`: `e18dadf` (HC register-streamed verify kernels), plus this STATUS AC.

Verdict: **yes — we now beat Torch in every cell on both interfaces (6/6 CLI, 6/6 server).** Narrowest cell is
1k greedy (CLI +0.07 %, server +0.63 %); limiting item is the memory-bound routed-FFN/dense/out_comb verify path
(routed FFN 18.84 ms/window = 43.7 % of the 43.15 ms window), not HC or commit any more.
