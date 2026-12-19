# Long-horizon comparison (follow-up to the 80-task Pi comparison)
Date: 2026-12-19. Work root: `/home/ampliq/d/jetson/work/pi-compare/long/`. This is a separate follow-up to [REPORT.md](REPORT.md); the original 80-task report is kept intact.

## 1. Scope and protocol
Two long-horizon agentic tasks were run for all three models (Qwen4-35B-A3B UD-Q4_K_XL + MTP, Mistral 5 Nano UD-Q4_K_XL, Muse Glimmer 1.5 30B UD-Q4_K_XL + DFlash2):

1. **`emb` — embedded C11 library (`proto.h`/`proto.c`)**: the repository's existing advanced-agentic task with its original calibrated hidden checker (29 checks; reference passes 29/29; includes strict compile with `-mgeneral-regs-only`, symbol/stack/struct-size constraints, ring buffer, COBS/CRC framing, decoder state machine, bit-exact Q15 PID differential fuzz). Source prompt: `adv-tests/emb/prompt.txt`; checker: `/mnt/ssd/pi-compare/long_checkers/emb/check_emb.py` on the Orin (ARMv8, matching the task's test machine); 75-minute wall cap.
2. **`aircraft` — Cessna-172S-like 6-DOF flight simulation (`sim.py`, `trajectory.csv`, `plots.png`, `report.md`)**: a new long-horizon task with a full parameter table, sign conventions, trim state, fixed control schedule (elevator doublet, aileron doublet, throttle step, turn entry/roll-out), 60 s RK4 integration at dt=0.01, and a hidden checker (14 checks: files, schema/grid, no NaN, trim, envelopes, response signs, reference RMSE) built against our reference implementation from the same parameters. Prompt: `long/prompts/aircraft.txt`; reference: `long/aircraft_ref/sim_ref.py` (+ `reference_traj.csv`); checker: `long/checkers/aircraft/check_aircraft.py`; 60-minute wall cap.
3. `sim` (Euler 1-D HLLC solver) and `cv` (homography) checkers were located and are kept available (`long/checkers/`), but were **not run** in this pass to keep the total budget reasonable; the owner's priority was `emb` + `aircraft`.

Pi long-horizon setup (PC): separate `pi-agent-long/<model>/` copies of the improved Pi config, persistent sessions via `--session-id`, neutral system prompt, tools read/bash/edit/write, no web/skills/MCP/extensions; isolated work dir under `long/runs/<model>/<task>/work`. Context: Qwen4/Muse server ctx 32768 (`--parallel 1`; Qwen4 with MTP draft, Muse with DFlash2), Pi contextWindow 32768, maxTokens 8192, compaction reserve 8192/keepRecent 12000; Mistral server ctx 32768 after an initial ctx-16384 attempt, Pi contextWindow 32768/maxTokens 4096/compaction reserve 4096/keepRecent 12000. All models kept their original thinking settings (Qwen4 off; Mistral/Muse `reasoning_effort=low`). Sampling unchanged from REPORT.md. No downloads ran during these tests. A watchdog restarted the Mistral server when its memory headroom fell below 3 GB (restarts are recorded below). All servers were stopped at the end; Orin GPU/RAM are free.

Runner behavior (`scripts/long_runner.py`): one fresh session per model/task; if an invocation ends with stopReason `length`, the runner sends the adv3-style continuation quote (tail of cut reasoning/text, instructing the model to act with a tool now); if it ends normally while the deliverable is <40 lines, up to 3 nudges; errors retry after server health returns; overall wall cap enforced per attempt. Raw invocation JSONL/err, runner logs, summary.json and checker outputs are in `long/runs/<model>/<task>/` (attempt 1 subdirectories where a session was restarted). For Mistral/aircraft and Mistral/emb the first session hit harness/context problems; both were resumed with a fresh session over the preserved files, and combined totals are reported.

## 2. Results

### 2.1 `emb` (29 hidden checks)
| Model | Hidden score | Wall | Admitted assistant turns / tool calls | Output tokens | Input tokens (sessions with stats) | Max input ctx | Compactions | Deliverable | Blind judge overall (2 judges) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| qwen4 | **26/29** (89.7%) | 35.2 min (2113 s) | 38 / 37 | 59,466 | 151,974 | 25,679 | 7 | 406 lines proto.c | 3.50 |
| mistral | **29/29** (100.0%) | 75.1 min (4508 s) | 53 / 58 | 54,717 | 202,802 | 29,610 | 22 | 325 lines proto.c | 5.00 |
| muse | **27/29** (93.1%) | 5.1 min (309 s) | 8 / 7 | 9,277 | 4,839 | 13,611 | 0 | 357 lines proto.c | 2.50 |

Per-model failure notes:

- **qwen4**: reason=completed; cuts/nudges=0/0; failed checks: `decode_corrupted` (corrupted stream: byte 4531: *out written although result was -4), `decode_garbage` (garbage between frames: byte 3073: *out written although result was -4), `decode_frame_bulk` (it 163 kind 4 n 179: proto_decode_frame returned 0, expected -1).
- **mistral**: reason=cap; cuts/nudges=0/0; failed checks: none.
  - Process note: Session 1 at ctx 16384/model window 16384 ran ~40 min and hit repeated Pi context-overflow/compaction recovery loops; 44 invocations, 21 effective assistant turns, 14 tool calls, 26,057 output tokens, 17 compactions. Files were preserved and a fresh session was started at ctx 32768 for the remaining 35 min (session 2: 32 turns, 44 tools, 28,660 output, 5 compactions), fixing ring-buffer validation and PID bugs and reaching 29/29. Total wall ~75 min; final files combine both sessions.
- **muse**: reason=completed; cuts/nudges=0/0; failed checks: `encode_limits` (len 250 with out_cap == exact size - 1 returned 258), `decode_frame_bulk` (it 25390 kind 4 n 152: proto_decode_frame returned -1, expected -3).

Emb qualitative: Qwen4 worked iteratively for 35 min (38 turns/37 tools, 406-line proto.c, 7 compactions) but wrote `*out` on CRC-error paths and returned 0 instead of -1 in one bulk decode case (26/29). Mistral's first session at ctx16384 got trapped in Pi context-overflow/compaction recovery loops and was restarted; the second 35-min session fixed ring-buffer validation and PID arithmetic and reached 29/29. Muse finished in 5 min with a clean-looking, stricter-compiling implementation (27/29) but failed `out_cap == exact-1` in `proto_encode` and one decode precedence case; blind judges ranked it below Qwen4 for dead/misleading code and boundary-safety reasons despite a higher auto score.

### 2.2 `aircraft` (14 hidden checks)
| Model | Auto checks | Reference RMSE (V, h, alpha, theta, phi, beta, psi, nz) | Wall | Turns / tool calls | Output tokens | Max input ctx | Compactions | Blind judge overall (2 judges) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| qwen4 | **14/14** (100%) | V=0.000791, h=0.004341, alpha_deg=0.007183, theta_deg=0.009212, phi_deg=0.008891, beta_deg=0.004733, psi_deg=0.004941, nz=0.007468 | 8.30 min (498 s) | 23 / 23 | 17,183 | 24,743 | 1 | 4.50 |
| mistral | **14/14** (100%) | V=9.274e-05, h=0.001472, alpha_deg=1.144e-05, theta_deg=9.958e-05, phi_deg=5e-05, beta_deg=2.885e-06, psi_deg=0.0001136, nz=1.95e-06 | 20.45 min (1227 s) | 32 / 36 | 18,023 | 27,376 | 1 | 4.50 |
| muse | **14/14** (100%) | V=9.274e-05, h=0.001472, alpha_deg=1.144e-05, theta_deg=9.958e-05, phi_deg=5e-05, beta_deg=2.885e-06, psi_deg=0.0001136, nz=1.95e-06 | 2.54 min (152 s) | 7 / 8 | 4,641 | 10,172 | 0 | 3.00 |

Aircraft notes:
- **qwen4**: reason=completed; sim.py 313 lines; single session.
- **mistral**: reason=completed; sim.py 274 lines; Session note: Session 1 ran 18:45 with 27 effective assistant turns, 29 tool calls, 16,619 output tokens, 1 compaction; it then hit a harness 500 error because Pi tried to read plots.png as an image on a server started without mmproj. Artifacts already existed and passed 14/14. Session 2 (new session, 101.5 s, 5 turns, 7 tools, 1,404 output tokens, 0 compactions) continued from existing files and finished cleanly. Combined wall 20:27, 32 turns, 36 tool calls, 18,023 output tokens.
- **muse**: reason=completed; sim.py 117 lines; single session.

All three aircraft deliverables passed all 14 checks and matched the reference trajectory to within ~0.01 in every reported RMSE, including trim, envelope, elevator/aileron/throttle/turn response signs, plots and report presence. Differences are therefore mainly in process and quality of code/report/validation, which the blind judges assess.

### 2.3 Blind judge tables
Fresh blind judges scored each anonymized task bundle; 2 independent judges per task (averages 1–5). Keys are in `long/blind_key/` and were not given to judges.

| Task | Qwen4 | Mistral | Muse | Judges |
|---|---:|---:|---:|---:|
| emb | 3.50 | 5.00 | 2.50 | 2 |
| aircraft | 4.50 | 4.50 | 3.00 | 2 |

Judge comments (verbatim highlights):

- **emb / qwen4**: Strongest visible iteration and 21-test suite, but proto_encode writes past out_cap before checking it, crashes on NULL payload with len>0, and proto_decode_frame mishandles leading delimiters. | Strong incremental process with debug scratch files, a strict-build check and a real 21-test suite, but proto_encode writes past out_cap on too-small buffers (ignores cap until the end, no NULL check) and proto_decode_frame mishandles leading/empty delimiters, so the core Part B contract is not full
- **emb / mistral**: Cleanest, memory-safe implementation (no undefined symbols, correct out_cap/NULL handling, robust malformed and leading-delimiter streams), with extensive randomized testing and the process note's 29/29 hidden score. | Cleanest and most robust submission: no libc symbols, exact out_cap pre-check, well-factored COBS scan/fill encoder and decoder, correct ring buffer and PID, thorough claimed testing (3,000 randomized malformed streams, stack/symbol verification, noted hidden 29/29), with only minor per-byte atomic 
- **emb / muse**: Functionally correct and capacity-safe on valid inputs in a quick run, but the encoder carries dead/misleading passes, proto_decode_frame has a start-pointer bug when empty segments precede a frame, and testing was thin. | Complete and strictly compiling with correct normal-case round-trips, but a size-pass undercount on the maximum zero-free frame makes proto_encode return success and write one byte past out_cap, the encoder is cluttered with dead code/comments, ring-buffer head/tail semantics are inverted, and testi
- **aircraft / qwen4**: Equations for the 6-DOF model are correct and the three delivered test scripts pass with real numbers, but the accumulated-time loop shifts every control switch by one 0.01 s step (CSV nz at switch samples inconsistent with the state), grid convergence is checked only over 10 s, and the report misst | Complete, correct 6-DOF implementation with verified trim forces, 10 s RK4 grid convergence, response-sign/energy checks and end-to-end finite-difference kinematics; minor accumulated-time bug leaves load-factor samples stale at control switch instants, and the report's validation claims all reprodu
- **aircraft / mistral**: Correct, clean 6-DOF implementation with the most rigorous validation (full 60 s dt=0.005 convergence, exact rotation/kinematics identity, trim, response signs, CSV grid and reproducibility all verified) and an accurate, concise, honest report. | Same correct equations and trajectory as C, but with the strongest delivered validator (full 60 s dt=0.01/0.005 convergence, exact CSV-vs-resimulation, independent rotation check, trim, response signs, envelopes) and transparent limits; report is terse with no numeric validation results and the plot
- **aircraft / muse**: Physics is correct and the trajectory matches B to machine precision with plausible responses, but validation is only a short print-only smoke test with no assertions for trim/responses/convergence, key report claims are not reproducible from the deliverable, and the process shows minimal self-testi | Physics and trajectory are correct and effectively identical to B, but the 12-line validator only asserts grid/finiteness and unconditionally prints 'all checks passed', the report wrongly claims the throttle step builds speed (its own printout shows V falling 56.02 to 55.95 over 20-25 s), and the s

## 3. Verdict and caveats
Long-horizon ranking: **Mistral 5 Nano > Qwen4-35B-A3B > Muse Glimmer 1.5 30B** on the combined evidence. Mistral is the only model to pass all 29 embedded checks and (5.00 blind process/code score) produced the most robust code despite the worst harness friction (context/compaction loop and an image-input harness error that required a fresh session); on aircraft it passed all 14 checks with near-reference dynamics and shared the top blind score (4.50) with Qwen4. Qwen4 is second: 26/29 emb with the strongest self-testing/iteration (3.50 blind) and 14/14 aircraft (4.50 blind), but its embedded code has boundary-safety/leading-delimiter defects. Muse is third: fastest by far (5 min emb, 2.5 min aircraft) and 27/29 emb + 14/14 aircraft, but blind judges gave only 2.50 for its embedding code/process (dead/misleading code, out_cap off-by-one, thin testing) and 3.00 for aircraft (smoke-test validator, non-reproducible report claims) despite machine-precision trajectory agreement.

Caveats: (1) one run per model/task; wall caps were 75 min for emb and 60 min for aircraft, and Mistral used the full cap on emb with a session restart; (2) Qwen4/Muse used 32k server context; Mistral's first 16k attempt hit Pi compaction/overflow recovery loops, so the 32k continuation is the usable result (documented); (3) Mistral memory headroom required a watchdog and occasional server restarts; (4) aircraft auto-checker and reference implementation were built for this study from the task specification (no pre-existing hidden checker for this new task); thresholds are reported with the exact RMSE values; (5) `sim` and `cv` were not run to keep the budget reasonable (checkers available under `long/checkers/`); (6) blind judges saw artifacts, reports, process summaries and code, not the full raw transcripts; (7) Pi input was set to text-only for long runs to avoid accidental image inputs without mmproj; the Mistral aircraft first session hit a 500 image error when reading plots.png before this change.

## 4. Files
- Long-horizon work root: `/home/ampliq/d/jetson/work/pi-compare/long/`
- Prompts: `long/prompts/{emb,sim,cv,aircraft}.txt`, `long/prompts/mistral_emb_continue.txt`, `long/prompts/mistral_aircraft_continue.txt`
- Raw runs: `long/runs/<model>/<task>/{work,inv*.jsonl,inv*.err,runner.log,summary.json,score.json,score.txt}`; Mistral attempt-1 subdirs preserve interrupted sessions.
- Checkers/reference: `long/checkers/emb/` (copied to Orin `/mnt/ssd/pi-compare/long_checkers/emb/`), `long/checkers/aircraft/`, `long/aircraft_ref/`, `long/checkers/sim/`, `long/checkers/cv/` (not run).
- Blind bundles: `long/blind/{emb,aircraft}/bundle.md` + `rubric.md` + `assets/<A|B|C>/`; keys in `long/blind_key/`; judge outputs `outputs/long_judge_*.json`, merged `outputs/long_judge_scores.json`, `outputs/long_judge_summary.json`.
- Servers/checkers on Orin: `/mnt/ssd/pi-compare/serve.sh`, `/mnt/ssd/pi-compare/logs/`, `/mnt/ssd/pi-compare/long_checkers/`; Pi long configs in `pi-agent-long/<model>/`.
