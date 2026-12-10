# STATUS — branch `drafter-fp8`

Worktree `/mnt/ssd/orinfer-drafter`, base `main` 31bc706. This branch carries the Dec 7 MTP
drafter update (task A) and the Q8_0 weight-file validation (task B, revised: no FP8 safetensors
download/converter in this session).

## A. Publisher's updated MTP head (Dec 7)

Our files are the Dec 3 release with the old built-in MTP. The publisher's `MTP/graft_mtp.py`
patches only the `blk.40.*` bytes in place and verifies sha256 of the old and the new whole file.
`huggingface_hub` is not installed on the box, so `tools/q4/graft_mtp.py` was run as an equivalent
stdlib+curl script (`/tmp/graft2.py`, same header parse / range / sha256 checks).

- split 1: old sha256 `c70ce391…97cb8` (matches the HF `85a5118` revision), new sha256
  `df7f699d…421e6` (current `main`). MTP range `23,421,977,696 .. 24,015,863,904` (0.594 GB,
  30 `blk.40.*` tensors, next tensor `output.weight`). Written and read-back checked: OK.
- split 2 is unchanged (`419b9385…4b4`) — it holds only the PLE table.
- The GGUF header (911 tensors: names, types, dims, offsets) is **identical** between the Dec 3
  and Dec 7 files; only the MTP data bytes changed. No loader and no tensor-name/shape changes.
- Draft count: `RMAX = 4`, `Spec::DMAX = 3`; nothing was capped at 1. The gate's acceptance EMA for
  position 3 started at 0.50 and could never be updated (D=3 was never chosen), so `auto` stayed at
  D=2. `Spec::round()` now forces D=DMAX every 16th round as an exploration probe (greedy output is
  unchanged). Fixed `--mode 3` is also available.

### Measurements (Q4_K_XL, MAXN + `jetson_clocks`, exclusive GPU)

Prompt for the depth cells: the first 1,024 / 8,192 tokens of the repo's English docs (same prompt
for both depths), greedy, 256 generated tokens. `q4 spec --check`:

| depth | mode | plain tok/s | spec tok/s | speedup | mean accepted | acc draft 1/2/3 | check |
|---|---|---|---|---|---|---|---|
| 1k | before (old head, recorded) | 44.1 | 52.2 | 1.18x | 1.75 (D=1) | 74.7 % | identical |
| 1k | auto | 45.8 | 68.3 | 1.49x | 2.59 | 90.9 / 78.8 / 66.7 % | IDENTICAL 256/256 |
| 1k | fixed 3 | 45.8 | 67.8 | 1.48x | 3.11 | 90.4 / 72.0 / 85.2 % | IDENTICAL 256/256 |
| 8k | auto | 44.3 | 54.8 | 1.24x | 2.07 | 68.4 / 70.8 / 75.0 % | IDENTICAL 256/256 |
| 8k | fixed 3 | 44.6 | 51.3 | 1.15x | 2.43 | 64.8 / 75.0 / 60.8 % | IDENTICAL 256/256 |

TTFT 1k ≈ 0.96–0.98 s; 8k ≈ 7.5–8.0 s. `spec costs`: plain 21.0 ms, verify R=2/3/4
25.0 / 28.8 / 32.5 ms, draft 2.84 ms, catch-up 0.44 ms.
Acceptance at 8k is much lower on this docs prompt (draft 1 68 %), so D=3 loses there; the gate
picks D=2 and stays profitable.

Code commit: `b993056 q4 spec: exact per-draft acceptance counters, TTFT, and a max-depth gate probe`.

## B. Q8_0 weight file (revised task B)

The owner revised task B: do not download the 60 GB FP8 safetensors / write the FP8 converter in
this session. Instead validate the ready-made full-Q8_0 GGUF, which the loader and both GEMM paths
already support (`F_Q8_0`), and use it for a Q4 vs Q8 speed matrix.

- Download (aria2c, resume) to `/mnt/ssd/models/qwen4-35b-a3b-q8/`:
  `Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` (38,232,743,776 B) and `...-00002-of-00002.gguf`
  (21,760,487,616 B). Verify sizes and HF LFS sha256 when complete.
- Its built-in MTP block is checked against the updated Q4 file by measured per-draft acceptance
  (and, if time, by raw Q8 tensor comparison with the standalone `MTP/mtp-…-Q8_0.gguf`).

### FP8 safetensors path (deferred, what it would take)

1. Download `Qwen/Qwen4-35B-A3B-FP8` (~60 GB, 33 shards) and verify.
2. Converter safetensors → native GGUF: keep F8_E4M3 codes, add one F32 per-output-row scale per
   converted matrix, write `orinfer.fp8.block_rows=1` / `block_cols=0`; keep the
   `modules_to_not_convert` list in BF16; reuse `tools/g4`/`tools/orn` native-FP8 layout.
3. Add `F_F8` to the decode matvecs in `engine/qwen4/q4_kernels.cuh` (+ call sites), applying the
   per-row scale like `fp8.cuh`; keep the arithmetic order deterministic.
4. Validate logits rows against a float64 reference from the same safetensors, then decode/prefill.
