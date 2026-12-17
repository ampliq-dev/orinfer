# Advanced agentic tests (75-minute runs)

Three from-scratch engineering tasks cover one role each. A hidden automatic checker grades each task and imports or compiles the deliverable. Unlike the UI tasks above, the model must design an algorithm, write it, test it and debug it in one session.

| role | deliverable | what it must contain |
|---|---|---|
| CV engineer | `homography.py` | interest-point detector, rotation/scale-tolerant descriptors with a ratio test, RANSAC, DLT refinement, panorama stitch — numpy only, no OpenCV/scipy |
| simulations engineer | `euler1d.py` | 1-D compressible Euler: HLLC flux, MUSCL reconstruction with a TVD limiter, second-order time integration, exact `t_end` |
| embedded engineer | `proto.c`, `proto.h` | C11, no heap, no floating point, 128-byte stack: SPSC ring buffer, COBS/CRC-16 framing with a byte-wise decoder state machine, Q15 PID with anti-windup |

The calibration uses reference solutions (32/32, 36/36, 29/29) and deliberately broken variants. These variants are a detector without rotation invariance (26/32), a first-order solver (18/36) and one wrong decoder rule (15/29). Thus a pass means the deliverable works; it does not mean the checks are lenient.

The conditions are identical for all four models. Each model uses 4-bit weights, one server at a time and the same prompts. Every model has a 131,072-token context and a 16,384-token output cap. Each task has 75 minutes of wall clock. After an output-limit cut-off, continuation is automatic: the model sees the last lines of its cut-off response and receives an instruction to act. The test disables web tools. It isolates each run in its own workspace and uses one run per cell.

| model | CV /32 | simulations /36 | embedded /29 | total /97 |
|---|---|---|---|---|
| Qwen4-35B-A3B, UD-Q4_K_XL | **7** (4/20 pairs, 3 stitch checks) | 4 | **29** | **40** |
| GigaChat4-37B-A4B, Q4_K_M | 0 | 4 | 12 | 16 |
| Inkling-2-Mini, UD-IQ4_XS | 3 (2/20, 1) | 4 | 0 | 7 |
| Ornith-1.5-35B-A3B, Q4_K_M | 0 | 0 | 1 | 1 |

- Only Qwen4 solved one task completely. The embedded deliverable passes all 29 checks. These checks are a strict compile with `-Wall -Wextra -Werror -mgeneral-regs-only`, a two-thread ring buffer, COBS edge cases, decoder error codes and CRC. They also cover Q15 PID with saturation and extreme values. The run took 50 minutes and 47 steps, before the time cap.
- No model solved the solver task. Three models share a 4/36 result: these are the four runtime checks. The code runs, but the solution contains NaN or does not converge under refinement.
- CV separates the models. Qwen4 registers 4 of 20 pairs to 0.3–0.8 px and fails the rest with a degenerate or wrong homography. Inkling passes 2 pairs. GigaChat4 and Ornith return no usable homography (0/20).
- The style of work matters as much as model size. On the embedded task, Ornith produced 241k output tokens in 13 continuations. Ornith never ran a test and never compiled its code. Inkling produced no files in the same cell. GigaChat4 got the ring buffer and the CRC (12/29), but no COBS, decoder or PID.
- The test uses one run per cell. Differences of a few points are not significant. The total is a coarse summary, not a ranking.

The table gives per-run detail: one run per cell, wall clock, generated tokens, the test runs by the model and the deliverable:

| model | task | score | wall | generated | own tests | deliverable |
|---|---|---|---|---|---|---|
| Qwen4 | embedded | 29/29 | 50:34 | 169k | 13 | `proto.c` 498 + `proto.h` 65 |
| Qwen4 | CV | 7/32 | 75:00 | 211k | 62 | `homography.py` 484 |
| Qwen4 | simulations | 4/36 | 75:01 | 222k | 32 | `euler1d.py` 161 |
| GigaChat4 | embedded | 12/29 | 75:00 | 255k | 19 | `proto.c` 385 + `proto.h` 60 |
| GigaChat4 | CV | 0/32 | 75:00 | 162k | 39 | `homography.py` 732 |
| GigaChat4 | simulations | 4/36 | 52:15 | 179k | 23 | `euler1d.py` 428 |
| Inkling-2-Mini | CV | 3/32 | 75:01 | 153k | 87 | `homography.py` 515 |
| Inkling-2-Mini | simulations | 4/36 | 75:01 | 162k | 21 | `euler1d.py` 135 |
| Inkling-2-Mini | embedded | 0/29 | 75:00 | 187k | 0 | no files |
| Ornith-1.5 | simulations | 0/36 | 75:01 | 179k | 73 | `euler1d.py` 232 |
| Ornith-1.5 | CV | 0/32 | 75:00 | 145k | 61 | `homography.py` 567 |
| Ornith-1.5 | embedded | 1/29 | 75:00 | 242k | 0 | `proto.c` 164 + `proto.h` 83 |

The tasks, prompts and checkers are outside this repository (on the Orin: `/data/tests/adv3`, `~/.dsh/profiles`).
