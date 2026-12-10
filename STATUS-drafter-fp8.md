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
