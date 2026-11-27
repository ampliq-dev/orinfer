# STATUS — orinfer `main` / `develop` / `core`

Updated 2026-11-26. Branch `main` (worktree `/data/orinfer-main`), local commits only, no remotes.
`README.md` is the newcomer guide. This file holds the state, the measured numbers and what is open.
Tags: **[M]** measured on this box on `main`, **[I]** inferred, **[B]** measured on a source branch before the merge.

`main` = `scratch` (38dcc29, the engine) + `vision` (47844d1, image input) + `serve` (090ddc1, the server) + `spec`
(821cc7b, speculative decoding; merged in leg 7), plus:
- images through the server;
- either weights file in the server (default UD-IQ4_XS);
- server and CLI generating through speculative decoding (`auto` default) with a GPU sampler;
- the service and scripts pointing at this worktree;
- verification tooling for both files.

The source worktrees are untouched.

## Branch `core`: `develop` + `deep` merged, then the core / model-module split (2026-11-27)

Worktree `/data/orinfer-core`, logs and scripts `/data/orinfer-core-ref/`. **[M]** = measured on `core`,
**[I]** = inferred. Base: `develop` at 77e7c5f (its tree was clean, but its worker was still running verification jobs at
the time; anything `develop` commits later must be merged in) and `deep` at 58b6fab.

### Merge: conflicts and how they were settled
- Textual: `engine/orinfer.cu` (mode dispatch: both `slog` and `dprof` / `dscmp` kept) and `engine/spec.cuh` (`scal`:
  the `+dflash2` table name and deep's `--fill` both kept). `STATUS.md` merged without conflict (both sections kept).
- **Cost tables.** `deep` widened the tables to 11 depth columns (to 131,072) and re-measured them; `develop`'s
  `spec_costs_df2.h` still had 9 columns (it would have compiled with the last two columns zero) and copied main's old
  plain / verify rows. Neither branch had measured verify calls of 5..8 rows with develop's row-loop expert kernels
  plus deep's attention, nor DFlash2's draft beyond 8,192. Measured on the merged binary (`tools/scal_deep.sh`, DFlash2
  attached, one short exclusive hold per column group): verify 5..8 at 0 ... 65,536 (131,072 inferred: deep's value +
  the depth-independent change), the DFlash2 draft column at 0 ... 65,536. Plain and verify 1..4 (kernels the merge did
  not change) stay deep's: the merged binary reproduces them within 0.8 % / 0.7 % at every column [M]. Finding: the
  row-loop kernels are faster than the register-tile ones on UD (5-row call 70.7 vs 75.9 ms at depth 0) but slower on
  AD (76.6 vs 73.9; 8 rows 105.8 vs 98.7) [M]. Only lookup rounds use more than 4 rows (k = 3 for the drafter).
- **DFlash2 at depth.** Its draft cost grows from 5.46 ms (depth 0) to ~7.4 ms at 2,048 and is flat beyond (7.3-7.5 ms
  at 4k-65k, both files) [M]: every DFlash2 layer attends to a 2,048-position window. Deep's drafter-attention fix
  (`k_ds_fa`) is for DSpark's global middle layer, whose cost grew with the whole context; it does not apply to DFlash2
  as a depth problem. DFlash2's `df2::k_attn` has the same latency-bound shape as DSpark's old kernel (8 splits, each warp
  walking its keys one by one), so a tensor-core version could save part of the ~1.9 ms it adds between depth 0 and
  2,048 [I]; not done (draft numerics would change; worth at most ~3 % of a round).
- **`fill_depth` with DFlash2.** With DFlash2 attached the DSpark drafter's own context cache holds only 2 x 8
  positions, so deep's `Drafter::fill_depth` would have written past it: it now forwards to `Drafter2::fill_depth`
  (new, same replication for DFlash2's cache). `dprof` uses the default drafter (`--drafter2 none` = DSpark); `dscmp`
  stays DSpark-only (it compares DSpark's two attention kernels).
- **Gate.** `deep` switched the depth rule off because the draft's share of a plain step no longer grows with depth;
  with DFlash2 the share falls with depth (28 % at 0, 22 % at 32k, 18 % at 64k), so the rule stays off. `develop`'s
  draft-source choice (lookup vs drafter, agreement tables) reads the same `c_ver` / `c_plain` cost model, now with the
  deep columns. Checked end to end at 8k / 32k (below).
- Tools: `tools/scal_deep.sh` and `tools/deep_e2e.sh` take `OUT=` (log directory) and `SCAL_ARGS=`; `deep_e2e.sh`
  declares 52 KB per position (DFlash2's cache is 20 KB per position for the whole context, DSpark's was 12 KB). The
  server test scripts take `ORINFER_TEST_PORT` (two workers ran the same suites on the same default ports).
- Seen, not changed: `orinfer M gen` / `chat` construct `Spec` without `--drafter2`, so the CLI drafts with DSpark while
  `serve`, `seval`, `sgen`, `stest`, `scal` default to DFlash2 (develop's state).
- Incident: the box was hard-reset at 00:38 (external reset line; not caused by a job) during an AD `scal` hold; the
  tree and git state were intact (`git fsck` clean), the interrupted columns were re-measured. Two `scal` runs made
  under heavy CPU load from other jobs gave +2-8 % at single columns; those columns were re-measured too.

### Merge verification [M]
Binary of 75bacf0, both weights files, logs `/data/orinfer-core-ref/merge/`. A standalone server bundle of this build
for other workers: `/data/orinfer-core-ref/merged-75bacf0/README.txt`.
- `tools/check.sh` AD: S1 2.029e-2 / 1.282e-2, logits KLD 3.676e-4, S2 KLD 1.732e-3, top-1 99.09 %, NLL +0.244 %, S3 8/8;
  UD: S1 1.966e-2 / 2.513e-2 (the known miss), KLD 5.747e-4, S2 1.845e-3, 98.73 %, +0.038 %, S3 8/8 — every number
  equal to the recorded ones. S5 not re-run (decode and chunk kernels unchanged by either branch).
- `vtest` (`tools/vtest_deep.sh`): UD and AD at depths 300 (random ids), 1,300 and 40,000 (text), widths 1..8 drawn per
  call (every width occurs at every depth): 6 / 6 PASS, 0 differing rows, 0 argmax mismatches.
- `seval` (develop's reduced sizes: 1 seed, 2 reps, 192 tokens; UD code + @edit, AD essay + @quote; greedy and T=1):
  greedy identity 4 / 4 per file, reproducibility 8 / 8 per file (same tokens and gate decisions).
- `stest` 1,000 seeds per side: UD DFlash2 story T=1 qflat and AD lookup repetition T=1 — both outputs identical,
  digit for digit, to develop's (`corr_stest_*` in `/data/orinfer-develop-ref/`); deep's DSpark T=0.8 case skipped
  (DSpark's sampling path is unchanged by the merge).
- Server (own instances, ports 1847x): mock suite `test_server.py` 36 / 36; `spec_server_check.py` UD 23 / 23, AD 23 / 23;
  `spec_engine_check.py --file ud --long` 24 / 24; `spec_task_check.py --weights ud` 6 / 6 (rounds and lookup rounds
  equal to develop's own run).
- Speed, UD, exclusive holds, MAXN + jetson_clocks:
  - plain (`tools/bench_all.sh ud dec|pp`): tg128 37.77 tok/s, 34.36 at depth 8,192; pp39 / 256 / 1024 / 2048 = 266.3 /
    685.7 / 998.5 / 1058.8, pp256 @ 8192 657.3 — the bars (37.7; 686 / 999 / 1060).
  - speculative, default configuration (DFlash2 + lookup), greedy, seval: code / essay / facts (256 tokens) 57.34 /
    50.03 / 49.02 tok/s (develop 57.64 / 50.11 / 49.11, same round counts: within noise); edit / quote / json /
    summary (512) 61.77 / 59.36 / 58.76 / 49.96 (develop 61.79 / 59.78 / 58.78 / 50.02); greedy identity 7 / 7.
  - deep, server (`tools/deep_e2e.sh ud 32768`, 320 tokens, effort 0.2): needle greedy auto 40.64 vs off 29.43 (1.381 x;
    deep's branch 39.29, 1.333 x), T=1 39.16 vs 29.22 (1.340 x, worst seed pair 1.286; deep 35.03, 1.197 x); prose
    greedy 37.45 vs 29.41 (1.273 x; deep 31.24, 1.059 x), T=1 35.26 vs 29.20 (1.208 x, worst 1.166; deep 31.34, 1.071 x).
- Skipped (recorded on the branches, kernels unchanged by the merge): S5; AD speed tables; T=1 shallow speeds; deep's
  DSpark T=0.8 `stest`; deep points at 8k and 65k (deep's table); `e2e_real.py`, `engine_reuse_check.py`, the vision
  checks (serve and vision code unchanged by both branches except develop's lookup fields).

### Restructure: shared core + Inkling module (design §7.5, leg G0)

Commit after the merge. Layout, old → new path table, the core's offer to a model module, the tokenizer interface and
a porting checklist: `docs/core-layout.md`. In short: `engine/core/` (gguf.h, arch.h, fmt.h, mv.cuh, tokenizer.h +
tok_llama.cpp, frontend, lookup.h, serve_json.h), `engine/inkling/` (everything else, six files renamed `ink_*`),
`engine/main.cu` (architecture seam: `inkling2_loop` → `ink::cli_main`, any other architecture refused).
The model seam for the shared CLI / server, `core::IModel` (`engine/core/model_api.h`, documented in
`docs/core-layout.md`), is committed as a header; Inkling's adapter to it and the move of `serve.cuh`'s request
handling into the core are the next step (not done).

Changed from the design while moving the code:
- **Tokenizer**: not the per-model run-time-loaded libraries of §7.4 (built first, then dropped on the owner's
  decision: a native tokenizer, branch `tokenizer`, removes the need for two libllama builds in one process). Instead
  one interface, `core::Tokenizer` (`engine/core/tokenizer.h`), chosen at build time (`make TOKENIZER=llama`, the
  default until the native backend lands); its libllama backend makes exactly the former frontend's calls.
- The chat format left the frontend for the model module (`inkling/ink_chat.h`, `ink::chat_turn`).
- `model.h` is split (formats → `core/fmt.h`, namespace `core`, visible in `ink` through `using namespace core`), so
  `ink::WQ` still compiles for Inkling code and a module can write `core::WQ`.
- `spec_rows_wide.cuh` stays a separate file (`ink_verify_wide.cuh`) rather than being folded into `ink_verify.cuh`;
  `serve.cuh`, `spec_sample.cuh`, `spec.cuh`, the CLI stay in `inkling/` until `IModel` / `IVerify` / `IDraft` exist
  (design §7.5: templating and interfaces are step 2, when the second module needs them).
- `lookup.h` and `serve_json.h` moved to the core already (model-free today).

Proof of no change [M] (logs `/data/orinfer-core-ref/g0/` and `sass2*.txt`, objects of the merge commit in
`old_obj/`):
- Machine code: `tools/sass_cmp.py` over every kernel of `orinfer.o` + `model.o` + `vision_enc.o` (merge) against
  `inkling/ink_engine.o` + `ink_model.o` + `vision_enc.o`: 368 functions each side, 368 identical instruction for
  instruction (64-bit encodings, so registers, immediates, constant offsets and branch targets included), 0 different;
  the same for the two linked binaries (368 / 368) and `mvbench` (22 / 22). The only name differences are nvcc's
  per-file tags of the anonymous namespace (`..._GLOBAL__N__<hash>_<len>_orinfer_cu_...`), normalised by the tool.
- The same SASS result for the native-tokenizer build (`build_nat`, the default since 05cc357): 368 / 368 in the objects
  and in the linked binary (`sass3*.txt`).
- Tokenizer: `build/tok_dump` = `llama-tokenize` of /data/llama.cpp on 20 prompts (specials, code, Cyrillic, CJK,
  emoji, tabs / newlines, JSON, URLs), UD and AD files, 20 / 20 each, for the llama backend and for the native one;
  native = llama backend in ids, pieces and decode on all 20 (both files).
- Functional, on the restructured build with the native tokenizer (`build_nat` = what `make` builds since 05cc357;
  logs `/data/orinfer-core-ref/g0/`):
  - `tools/check.sh` AD and UD: every number identical to the merge binary's and the recorded ones (AD S1 2.029e-2 /
    1.282e-2, KLD 3.676e-4, S2 1.732e-3 / 99.09 % / +0.244 %, S3 8/8; UD 1.966e-2 / 2.513e-2, 5.747e-4, 1.845e-3 /
    98.73 % / +0.038 %, 8/8).
  - `vtest` both files, depths 300 / 1,300 / 40,000, widths 1..8: 6 / 6 PASS, 0 differing rows.
  - `seval` (same arguments as the merge run): 16 + 16 runs, token and gate-decision hashes identical to the merge
    binary's run for run (so tokenizer, chat format, sampler and gate are unchanged end to end); greedy identity 4 / 4,
    reproducibility 8 / 8 per file.
  - Vision, `encode` of a 3000 x 3002 photo (4,032 tokens): native tower embeddings bit-identical old vs new; libmtmd
    reference encoder (now loading its own vocab-only libllama model under the native tokenizer) bit-identical old vs new.
  - Server: mock 36 / 36; `spec_server_check.py` UD 23 / 23, AD 23 / 23; `spec_engine_check.py --long` 24 / 24.
  - Bench (exclusive): UD tg128 37.73, @8192 34.34, pp39 / 256 / 1024 / 2048 = 266.2 / 686.0 / 997.5 / 1060.0, pp256 @
    8192 657.1; AD tg128 36.52, @8192 33.34 (merge binary: UD 37.77 / 34.36 / 266.3 / 685.7 / 998.5 / 1058.8 / 657.3).
- Still owed (queued twice, never admitted while the comparison run held memory; stopped so nothing starts
  unattended): the 32k prose point on the restructured build (`OUT=/data/orinfer-core-ref/g0 gpu-run bench
  tools/deep_e2e.sh ud 32768 ud_32k_prose --tasks prose`; the merge binary gave 37.45 / 35.26 tok/s, and the kernels
  and gate are proven identical) and the rewritten smoke test of the frozen bundle
  (`/data/orinfer-core-ref/bundle_smoke.sh`, logs outside the bundle; the comparison worker has been running the
  bundle since 02:00, which exercises the same path). `build/orinfer` is now the restructured native-tokenizer build.

### Next step
Inkling's adapter to `core::IModel` (engine/core/model_api.h): wrap Engine + Spec + serve.cuh's checkpoint code, then
move serve.cuh's request handling, checkpoint store and image cache to the core over the interface, with the same
proofs (SASS, check.sh, vtest, seval hashes, server suites). Until then a second model plugs in at the architecture
seam (`engine/main.cu` -> its own `cli_main`) and uses `core/` (fmt.h, mv.cuh, gguf.h, tokenizer.h); it does not yet
get the shared server for free.

### Native tokenizer on `core` (branch `tokenizer` 10cc32e merged as 77a5ef9; switch-over 05cc357)
- `make` builds with `TOKENIZER=native` (`engine/tok/`, no llama.cpp for tokenization); `make TOKENIZER=llama` keeps the
  libllama backend. libmtmd + libllama stay linked for Inkling's optional `--vision-encoder mtmd` only; with the native
  backend that path loads its own vocab-only libllama model (`fe::model_path()`).
- Interface corrections asked for by the tokenizer's author, all applied (`engine/core/tokenizer.h`, documented in
  `docs/core-layout.md`): `encode(text, parse_special, add_special)` (was `add_bos`); `eog_ids()`, `special(TokRole)`,
  `add_bos_flag()` added (GigaChat4's server needs them); ids outside `[0, n_vocab)` render as "" and are not EOG;
  `find` = the decoded-text single-token match (what both backends do); `thread_safe()` (native true, llama false);
  `Utf8Stream` = serve.cuh's `Utf8` rule byte for byte (U+FFFD for malformed bytes; the earlier version passed them
  through).
- libllama defects found by the tokenizer's author, guarded in the llama backend: ids >= n_vocab never reach libllama
  (on `core` serve.cuh's `detokenize` already filtered by ink::VOCAB = 200,058 = n_vocab, so that crash was not
  reachable here); inputs above 16 KB are tokenized on a thread with 512 bytes of stack per input byte (one word of
  ~26,100 characters overflowed the 8 MB default in the inkling2 splitter) [M: 30,000 letters and 40,000 spaces
  tokenize, same ids as native]. The stable `main` binary still has the long-word crash (not changed; inferred).
- Left as they are (owner's decision): `LoadOptions::publisher_split` off for Inkling, no NFC for Ornith.

## Draft sources on `develop`: lookup drafting and the DFlash2 drafter (work in progress)

Branch `develop` (worktree `/data/orinfer-develop`) = `main` + the work below. Logs, scripts and binaries of this
work: `/data/orinfer-develop-ref/`. **[M]** = measured on `develop`, **[I]** = inferred.

### What exists
- **Lookup drafting** (`engine/lookup.h`, gate in `Spec::generate`): the draft is what followed the best earlier
  occurrence of the sequence tail (prompt + generated tokens; image rows never match). Per round: verified without a
  drafter pass when the first lookup token is near certain (match-length table M >= 0.95), otherwise the drafter drafts
  and the gate picks drafter or lookup by expected tokens per ms (agreement tables A / D: the drafter's draft agrees
  with the lookup draft up to that position / not). Tables per match-length bin, greedy and sampled, prior from
  held-out prompts (`engine/spec_lookup_calib.h`), learned from every round's committed tokens, reset per request.
  Sampling: a lookup draft is a point-mass proposal through the same accept / residual kernel (accept with p(d),
  residual = p without d).
- **DFlash2 drafter** (`engine/dflash2.cuh` kernels, `engine/spec_dflash2.cuh` host, `--drafter2 PATH`):
  incoai/Inkling-2-Mini-DFlash2 (Apache-2.0, 990 MB BF16 safetensors, commit 4f9088e, SHA-256 of model.safetensors
  217980ab…ee = the hub's LFS oid), converted to `/data/models/dflash2-Inkling-2-Mini-Q8_0.gguf` (538 MB) by
  `/data/orinfer-develop-ref/conv_dflash2.sh` (llama.cpp's converter, unmodified files, three runtime patches in
  `conv_wrap.py`: skip null token-id keys, target_layers unshifted [5, 23, 41, 48], vocabulary cut to the 200,058 real
  tokens). Attached to the DSpark `Drafter` (which keeps its 4-bit head copy and a 16-position cache).
- **Verify kernels for 5..8 rows** (`engine/spec_rows_wide.cuh`): expert kernels that loop over each expert's rows.
- Tools: `orinfer M slog` (per-position drafter log), `tools/spec_sim.py` (gate replay on logs),
  `tools/dflash2_offline.py` (float32 DFlash2 reference), `tools/llama_spec_acc.py`, task prompts `tools/spec_tasks/`
  (edit, quote, json, summary + held-out set), `seval` configs `dspark` (drafter only) / `lookup` / `auto`, `@task`
  prompts, `--drafter2`, `--k`; `stest --src lookup`.

### Findings so far
- llama.cpp beb9d49 cannot measure DFlash2 on Inkling: 0 of 375 drafts accepted [M], because its DFlash path feeds
  the raw token-embedding rows; Inkling's input embedding includes its RMS norm (`model.llm.embed_norm`). With the norm
  the float32 reference accepts 90 % of first drafts [M]; without it 0 % [M] (`DF2_RAW_EMBED=1`).
- Offline acceptance, same positions (greedy continuation, every position, 7 drafts), DSpark (the engine's) vs DFlash2
  (float32 reference) [M]: tokens per round at k = 3: code 3.03 / 3.53, essay 1.85 / 2.44, facts 2.58 / 2.98,
  edit 3.58 / 3.84, quote 3.70 / 3.84, json 3.22 / 3.61, summary 2.52 / 3.08; conditional acceptance per position
  over all seven prompts 0.83 0.77 0.75 0.75 0.67 0.67 0.66 / 0.90 0.87 0.86 0.87 0.87 0.86 0.87.
- The engine's DFlash2 matches the reference: code 3.57 tokens/round at k = 3 (reference 3.53), essay 2.41 (2.44);
  the same draft as the reference at position 1 in 98 % / 93 % of positions [M].
- Wide verify does not pay: 5..8-row calls cost 72.6 / 83.0 / 94.4 / 104.2 ms [M] (were 78.2 / 88.4 / 99.3 / 108.7)
  vs 53.2 for 4 rows, so even at 100 % acceptance 5 rows deliver fewer tokens per ms than 4. Expert gate_up costs
  ~13-14 µs per (row, expert) pair and visit for 2, 4 and 8 rows alike (10.6 / 19.6 / 44 ms per call for 16 / 32 / 64
  pairs) [M]: sharing a weight tile between rows buys little; the dp4a dot work per pair is the limit [I]. Shared-
  memory staging (112 ms) and wider blocks did not help [M].
- Lookup drafting on top of DSpark (UD, greedy, 512 tokens) [M]: edit 57.1 -> 60.1 tok/s, quote 59.9 -> 59.7,
  json 54.3 -> 54.2, summary 46.1 -> 46.3. DSpark already copies from the context (95 % acceptance on edit / quote),
  and rounds cannot be longer than 4 rows profitably, so lookup mostly saves drafter passes.
- Candidate tree: the target's token at the first rejected position is the drafter's second choice in 20-28 % of
  rejections (DSpark, every position, chains of 1-3 drafts) [M]; one extra row at the least confident position hits
  in 5-7 % of rounds (+0.05-0.07 tokens per round) at +8.6..19 ms per round [M/I]: not worth building.

## State in one paragraph

Everything from the three branches works on `main` on both weights files [M]:
- the text CLI, the image CLI, the engine regression checks and the vision checks against llama.cpp;
- the server test suites;
- live image requests through the OpenAI and Anthropic endpoints, and the web chat driven in a real browser.

The engine numbers equal scratch's, including the two known marginal misses (S1 decode-path vs FP64 on UD 2.513e-2;
S5 top-1 on AD 98.30 / 98.47 %). Speed is unchanged within noise. The service and scripts point at this worktree;
the service is stopped and disabled.

Since leg 7 the server and the CLI generate through speculative decoding (`auto`):
- greedy output is identical to plain decoding on every server path tested, on both files;
- decode is +12-38 % faster on the eval prompts, and 1.00-1.23 x at 2k-30k context;
- costs: 1.38 GiB of memory and ~2.5 % prefill speed.
`e2e_real.py` now passes on AD too. Details in the next section.

## Speculative decoding at depth (branch `deep`, worktree `/data/orinfer-deep`)

Goal: verify calls whose depth-dependent cost is one cache read per call instead of one per row (rows stay
bit-identical to decode steps), a drafter whose cost does not grow 8x with depth, cost tables and gate rules for
contexts beyond 32k. Logs and binaries: `/data/orinfer-deep-ref/`.

Result in short [M]: at 128k a 4-row verify costs 111 ms instead of 160 and the draft 8.9 ms instead of 36; every
verify row is still bit-identical to its decode step (`vtest`, both files, depths to 40,000). Speculation through the
server is now faster than plain decoding at every measured depth and task: needle extraction 1.26-1.35 x greedy and
1.15-1.28 x at T=1 from 8k to 126k (main: ~0.97 x at 126k), free prose 1.04-1.11 x; worst single T=1 seed pair 1.006 x
(old gate rule) / 1.022 x (new default). Plain decode, prefill and shallow speculation are unchanged.

Code changes (all behind the existing interfaces):
- `engine/spec_rows.cuh`: `k_vr_attn_x` (shared-read verify attention with the decode arithmetic reorganised, default
  for full-attention visits with >= 1,536 cached keys), `k_vr_attn_s` (shared read, decode instruction stream per row;
  `ORINFER_VR_ATTN=s`, kept for A/B), `vr_attn_merge_d`, `VP::xmin`; `k_vr_attn` returns early when the x kernel
  takes the call.
- `engine/drafter.cuh`: `k_ds_fa` / `k_ds_fa_merge` (tensor-core drafter attention, depth-dependent split count;
  `ORINFER_DRAFT_ATTN_OLD=1` = the old kernel).
- `engine/spec.cuh`: kernel selection (`ORINFER_VR_ATTN`, `ORINFER_VR_XMIN`), cost model with 11 depth columns and
  linear extrapolation, the deep gate rule off by default (`ORINFER_GATE_LO_D0=8192` restores it), `Spec::fill_depth` /
  `Drafter::fill_depth`, `scal --fill`, new modes `dprof` and `dscmp`.
- `engine/spec_costs.h`: re-measured tables for both files. `engine/orinfer.cu`: two mode dispatch lines.
- New: `bench/attnbench.cu`, `serve/tests/bench_deep.py`, `tools/{prof_depth.sh,prof_depth.py,scal_deep.sh,
  deep_e2e.sh,vtest_deep.sh,guard.sh,watchdog.sh}`.
- Untouched: `kernels.cuh`, `prefill.cuh`, `mv.cuh`, `serve.cuh`, `server.py`, the gate's draft-source logic.

### How to measure

- `orinfer M dprof --depths D1,D2 [--fill 4096] [--rows 2,3,4] [--calls N]`: plain step, verify calls and the draft
  graph (+ one-position injection, as in the cost table) timed at each depth, each phase between `k_mark` kernels.
  Depths beyond `--fill` are reached by `Spec::fill_depth`: a real prefill of 4,096 positions, then the
  full-attention K/V rows and the drafter's context rows replicated up to the depth and the position set there
  (the SWA, conv and feature rings hold real rows). Attention reads the same bytes as at a real depth; at 32k the
  filled timings under nsys are within 0.1-2.6 % of the cost table's real-prefill ones [M].
- `tools/prof_depth.sh {ud|ad} D1,D2 tag [binary]` (under `gpu-run bench`): nsys + per-phase kernel budget
  (`tools/prof_depth.py`), output `/data/orinfer-deep-ref/prof/<tag>.budget.txt`.
- `orinfer M scal --fill 4096 --depths ...`: cost-table columns beyond the fill depth the same way.

### Budget before (UD, nsys, kernel ms per call, `prof/base_ud.budget.txt`) [M]

| | depth 4,096 | 32,768 (filled) | 131,072 (filled) |
|---|---|---|---|
| plain step, total | 29.4 | 35.0 | 53.9 |
| of which `k_attn` (48 visits) | 2.76 | 8.32 | 27.17 |
| verify 2 / 3 / 4, total | 40.6 / 52.7 / 63.8 | 52.0 / 67.6 / 81.9 | 97.1 / 129.0 / 160.1 |
| of which `k_vr_attn` | 5.30 / 7.10 / 9.02 | 18.10 / 24.86 / 31.77 | 62.88 / 86.36 / 110.58 |
| draft + injection, total | 5.95 | 12.66 | 35.84 |
| of which `k_ds_attn` (3 layers) | 1.49 | 8.24 | 31.39 |

- All depth-dependent time is in three kernels: `k_attn` (plain), `k_vr_attn` (verify), `k_ds_attn` (draft). Every
  other kernel is flat in depth (the expert kernels vary only with the tokens' expert union).
- Plain attention runs at the DRAM roof: 32 KB per position per token (8 full-attention visits x 4 KB), and from
  32k to 128k `k_attn` grows by 18.85 ms for 98,304 positions = 167 GB/s.
- Verify attention costs R times the plain step's: `k_vr_attn` at 128k = 2.31 / 3.18 / 4.07 x `k_attn` for
  R = 2 / 3 / 4. Every row reads the whole cache again; there is no reuse through L2 (4 MB against 128 MB per visit at
  32k). Even at 4k the SWA windows (40 visits x 1,024 positions x 4 KB = 168 MB per row) cost 2.1 ms per extra row.
- The drafter's `k_ds_attn` is not bandwidth-bound: layer 1 is a global layer (the config's `local_layer_ids` are
  [0, 2], so the 1,024 window applies to layers 0 and 2 only) and reads 4 KB per context position, which is 0.54 GB at
  128k = 3.2 ms at the roof, but takes ~30 ms. The kernel has 64 blocks (8 kv heads x 8 splits); each warp walks
  1/8 of the context key by key (16k dependent iterations at 128k), so it is latency-bound.

### Plan (in order)

1. Shared-read verify attention (`k_vr_attn_s`): one block per (kv head, split) for all rows, 4 warps per row. Each
   warp is exactly the decode kernel's warp for that row (same split bounds from the row's position, same keys in the
   same order, same per-key code, same merges), so bit-identity holds by construction; the block stages the union of
   the rows' key ranges in shared memory (cp.async tiles), so each key comes from DRAM once per call. For all 48
   visits (SWA too). Expected floor: the per-row arithmetic stays (it is what bit-identity fixes), so the kernel
   becomes compute-bound when R x (arithmetic per row) exceeds one cache read; to be measured.
2. Drafter attention: more parallel work per key range (split count following the depth, keys staged in shared
   memory, the 8 block rows sharing each key) so the global layer runs near the roof. Draft numerics may change in
   the last bits (proposals only, never the verified output); acceptance re-checked.
3. Drafter memory: layers 0 and 2 only need the last 1,024 context rows (ring instead of full context: 8 KB per
   position less).
4. Cost tables to 131,072 (and beyond if memory allows) for both files with the new costs; re-tune the depth rules of
   the gate (pause threshold) against measured end-to-end runs at 8k / 32k / 65k / 128k on needle extraction and free
   prose, greedy and T=1.
5. Server context: memory arithmetic for 65,536 / 131,072.

### Progress log (newest last)

- **Drafter attention on the tensor cores** (`ds::k_ds_fa` + `k_ds_fa_merge`, default; `ORINFER_DRAFT_ATTN_OLD=1`
  = the old kernel): draft graph + injection 4.59 -> 4.39 ms at depth 256, 5.87 -> 4.77 at 4k, 12.58 -> 6.05 at 32k,
  35.64 -> 8.83 at 128k [M, `dprof`, wall clock, `dprof_s1.txt` vs `dprof_x1.txt`].
  - Why the old kernel grew with depth: the drafter's middle layer is global by design (`mtp_config.local_layer_ids`
    = [0, 2]; the 1,024 window is for layers 0 and 2 only), so 4 KB per context position per draft is inherent
    (0.54 GB at 128k, ~3.2 ms at the roof). What was not inherent: 64 blocks, each warp walking 1/8 of the context
    one dependent key at a time (~0.64 us per key), i.e. latency-bound at ~17 GB/s.
  - First version had a bug: keys past the end of a split's last tile were left as stale shared memory, and
    p = 0 times a stale NaN / Inf in P V poisoned rows (acceptance with 1 draft fell from 0.81 to 0.57 on code).
    Fixed by zero-filling those rows (cp.async with source size 0).
  - Draft quality after the fix (`draftq5.log`, seval greedy, fixed 3 drafts and fixed 1 draft per round, so the
    acceptance does not depend on the gate; same text both ways) [M]: UD new / old acceptance code 0.53 / 0.53 and
    0.81 / 0.81, essay 0.30 / 0.30 and 0.52 / 0.52, facts 0.40 / 0.40 and 0.66 / 0.66; AD code 0.54 / 0.54 and
    0.80 / 0.80, essay 0.31 / 0.31 and 0.55 / 0.55, facts 0.41 / 0.41 and 0.67 / 0.67 (the AD "old" figures are
    from the first draftq run, `draftq.log`, same binary otherwise). Tokens per round equal or within 0.01 (UD essay, 3 drafts: 135 vs 134 rounds); the draft numerics differ in rounding only.
- **`k_vr_attn_s`** (shared read, the decode instruction stream per row): bit-identical (`vtest` UD depth 300 / 1,300:
  0 differing rows) but only 12-14 ms faster per call at 128k (verify 2 / 3 / 4: 97.5 / 129.6 / 160.4 -> 83.2 / 110.0 /
  143.8 ms) and 0.4-1.0 ms slower at 256-4k. Finding: one row's attention costs ~22-24 ms at 128k in that instruction
  stream, about what the whole decode kernel takes (27 ms), so the decode kernel is itself bound by its arithmetic
  (per key and row: 3 butterfly sums = 15 shuffles + 15 adds, 6 exponentials whose results are warp-uniform, ~106
  instructions), not by DRAM. Sharing the read cannot help while each row repeats that stream.
- **`k_vr_attn_x`** (shared read, same values computed once each: one lane per key for the score with the butterfly's
  tree order, a lane scan for the running maxima, the exponentials once per key; contraction order taken from
  `k_attn`'s SASS): bit-identical (`vtest` 0 differing rows) on the first version, which was slower (occupancy: 142
  registers, one warp per row doing the scores while three waited). Reworked (K / V tiles f16 in shared memory by
  cp.async, the 4 warps of a row each computing half of the score tree for 32 keys and 3 heads, 64 registers):
  still bit-identical, and the first kernel whose cost per extra row is well below a cache read.
- `bench/attnbench.cu` (new): the three verify attention kernels on random K/V for one visit, outside the model;
  compares s and x bit for bit with the per-row kernel (all equal) and times them. One full-attention visit, ms
  [M, `attnbench_final.txt`]:

  | keys | one read (R = 1) | row R = 2 / 3 / 4 | s R = 2 / 3 / 4 | x R = 2 / 3 / 4 |
  |---|---|---|---|---|
  | 131,072 | 4.88 | 7.54 / 10.30 / 13.11 | 5.68 / 7.88 / 10.62 | 3.92 / 5.40 / 7.17 |
  | 32,768 | 1.18 | 1.86 / 2.57 / 3.29 | 1.47 / 2.11 / 2.62 | 0.96 / 1.37 / 1.74 |

  Where x's time goes at 131,072 keys, R = 4 (variants with a phase compiled out): loads and barriers only 3.20 ms
  (= one read at ~170 GB/s), + phase A (scores) only 4.18, + phase B (recurrence) only 4.24, both 7.17. Below ~1,500
  keys the per-row kernel is faster (one tile, little to share), so `x` mode launches both and each returns at once
  for the other's calls (`VP::xmin`, `ORINFER_VR_XMIN`, default 1,536); SWA visits (<= 1,023 keys) use the per-row
  kernel.
- `vtest` with the final kernels (`vtest_deep1.log`): UD and AD at depths 300 (random ids), 1,300 and 40,000
  (text; the 40,000 runs go through `k_vr_attn_x` for every full-attention visit): 6 of 6 PASS, 0 differing rows,
  0 argmax mismatches [M].
- **Cost tables** (`engine/spec_costs.h`, both files, 11 columns 0 ... 131,072, linear extrapolation beyond; `tools/scal_deep.sh`,
  logs `scal_{ud,ad}_x7.txt` and `scal_{ud,ad}_131k.txt`) [M]. UD, ms, before (main's table; 131,072 from
  `prof/base_ud`, under nsys) -> after:

  | depth | plain | draft + inject | verify 2 | verify 3 | verify 4 |
  |---|---|---|---|---|---|
  | 0 | 26.37 -> 26.41 | 4.39 -> 4.35 | 35.96 -> 35.98 | 44.58 -> 44.55 | 51.43 -> 51.42 |
  | 8,192 | 29.15 -> 29.20 | 6.79 -> 5.08 | 41.02 -> 39.50 | 51.32 -> 49.08 | 60.84 -> 58.13 |
  | 32,768 | 33.91 -> 33.96 | 12.56 -> 6.15 | 52.45 -> 45.94 | 67.82 -> 58.60 | 81.48 -> 70.25 |
  | 65,536 | (not in table) -> 40.23 | -> 7.08 | -> 52.54 | -> 67.19 | -> 82.66 |
  | 131,072 | 53.68 -> 52.78 | 36.11 -> 8.86 | 97.53 -> 67.55 | 129.60 -> 88.38 | 160.43 -> 111.01 |

  Depth-dependent part (cost at depth minus cost at 0) in units of the plain step's: at 32,768 verify 2 / 3 / 4 went
  from 2.19 / 3.08 / 3.99 to 1.32 / 1.86 / 2.49, at 131,072 from ~2.3 / ~3.1 / ~4.0 (nsys) to 1.20 / 1.66 / 2.26;
  the draft's from 1.08 to 0.24 (32k) and 0.17 (128k). Shallow columns unchanged within 0.1 %.
- **Speculative vs plain through the server at depth** (`tools/deep_e2e.sh`, `serve/tests/bench_deep.py`: own server
  on port 18093, `gpu-run bench`, jetson_clocks, ctx = prompt + 2,048, 2 prompt checkpoints; prompt = the warehouse
  log of `ctx/gen_doc.py` (five needles) + a task; every request after the first restores the prompt checkpoint, so
  off and auto decode from the same state; 320 new tokens, reasoning effort 0.2; T=1 = temperature 1, top-k 0, top-p
  1, seeds 1-3, mean and worst seed pair; 0 service requests during any run) [M], UD, decode tok/s:

  | prompt tokens | task | sampling | off | auto | auto / off (worst pair) | auto: tok/round, acceptance |
  |---|---|---|---|---|---|---|
  | 8,205 | needle (quote the codes) | greedy | 34.16 | 43.07 | 1.261 | 2.63, 87 % |
  | 8,205 | needle | T=1 | 33.87 | 39.02 | 1.152 (1.063) | |
  | 8,168 | prose (story) | greedy | 34.17 | 38.10 | 1.115 | 2.38, 82 % |
  | 8,168 | prose | T=1 | 33.88 | 36.42 | 1.075 (1.050) | |
  | 32,708 | needle | greedy | 29.48 | 39.29 | 1.333 | |
  | 32,708 | needle | T=1 | 29.26 | 35.03 | 1.197 (1.107) | |
  | 32,671 | prose | greedy | 29.49 | 31.24 | 1.059 | |
  | 32,671 | prose | T=1 | 29.27 | 31.34 | 1.071 (1.068) | |
  | 65,489 | needle | greedy | 24.80 | 33.07 | 1.334 | |
  | 65,489 | needle | T=1 | 24.66 | 31.47 | 1.276 (1.189) | |
  | 65,452 | prose | greedy | 24.81 | 25.91 | 1.044 | |
  | 65,452 | prose | T=1 | 24.66 | 26.37 | 1.070 (1.022) | |
  | 125,919 | needle | greedy | 19.36 | 26.05 | 1.346 | 2.57, 87 % |
  | 125,919 | needle | T=1 | 19.26 | 24.08 | 1.250 (1.095) | 2.52-2.61, 85 % |
  | 125,882 | prose | greedy | 19.36 | 21.42 | 1.106 | 1.82, 65 % |
  | 125,882 | prose | T=1 | 19.26 | 20.91 | 1.085 (1.080) | 1.78, 63 % |

  Gate rule check (same binary, `ORINFER_GATE_LO_D0=8192` = the old rising pause threshold): 32k prose T=1 1.030
  (worst 1.006, 249 of 320 tokens by plain steps on seed 1) vs 1.071 (worst 1.068) with the rule off. Logs
  `e2e_ud_*.log` / `.json`. For comparison: main at 30k 1.00-1.05; main on the 126k needle prompt (CLI, slightly
  different question) 18.8 tok/s with speculation vs ~19.3 plain. The 126k run used 5 GB headroom (approved), a
  memory watchdog, and the engine took 22.6 GB of device memory (log: kv cache 4,481 MiB at ctx 128,048; prompt
  checkpoints 166 MiB each, the same as at ctx 10,240).
- **What a verify row still costs at depth, and whether it is a floor.** UD at 131,072: verify 2 / 3 / 4 = 67.6 /
  88.4 / 111.0 ms, +21-23 ms per extra row; at depth 0 the same steps are +8.6 / +6.9 ms (experts, projections, head:
  per-row work that does not depend on depth). So the depth-dependent cost per extra row is ~12-16 ms at 128k, about
  half of what the plain step pays for depth there (26.4 ms), where it was a whole read (~27 ms) before [M, tables].
  Per full-attention visit (`attnbench`, 131,072 keys): one read alone 3.2 ms; x kernel R = 2 / 3 / 4 = 3.9 / 5.3 /
  7.1 ms, so ~1.6 ms per extra row and visit, x 8 visits = ~13 ms per row, which matches [M]. That remainder is the
  per-row arithmetic that bit-identity fixes: for every (key, row) the 3 scores with decode's exact 32-partial tree
  (~190 FP operations per head) and the 3 x 4-dim recurrence acc = fma(v, p, corr acc) per lane, which no row can share
  with another. Compiled out one at a time (`XEXP`), scores alone add 1.0 ms and the recurrence alone 1.0 ms over the
  3.2 ms read at R = 4, both together 3.9 ms: they do not overlap well (barrier between the phases; a software-pipelined
  variant with one barrier per tile was 4-6 % slower). Estimated issue floor of that arithmetic, ~65 warp instructions
  per key and row: ~0.8 ms per row and visit [I], i.e. about half of the remaining 1.6 ms. So it is not yet at the
  floor (a better phase overlap could save up to ~half), but the floor itself is not "almost nothing": with the decode
  arithmetic, each extra row costs at least ~6-7 ms per token at 128k [I]. Going below that needs different arithmetic
  for verify rows (e.g. tensor-core attention), which gives up bit-identity with decode.
- **Regression on the final binary** (`regress.log`) [M]:
  - plain decode / prefill (`tools/bench_all.sh ud dec|pp`): tg128 37.79 tok/s, 34.36 at depth 8,192; pp39 / 256 /
    1024 / 2048 = 266.3 / 686.1 / 1001.4 / 1060.4, pp256 @ 8192 657.1 (the decode and chunk kernels are untouched);
  - shallow speculation (`tools/spec_bench.sh`, 256 tokens): UD greedy code / essay / facts 50.96 / 43.15 / 45.21
    tok/s (off 37.55); AD greedy 49.89 / 40.96 / 42.82 (off 36.36); greedy identity 3 / 3 on both files. UD T=1
    (seeds 1-3, mean) 47.73 / 39.99 / 42.48 vs off 37.22 / 37.20 / 37.22 (the spec branch's table: 49.51 / 39.32 /
    43.40; T=1 texts differ with any change of the draft numerics, seed spread 3-12 %);
  - `tools/check.sh` (AD) and `FILE=ud tools/check.sh`: every number as before (AD S1 2.029e-2 / 1.282e-2, logits
    KLD 3.676e-4, S2 KLD 1.732e-3, 99.09 %, +0.244 %, S3 8 / 8; UD S1 1.966e-2 / 2.513e-2 = the known miss, KLD
    5.747e-4, ...). S5 not re-run (decode and chunk kernels untouched, S1-S3 digit-identical);
  - `stest` UD, 1,000 seeds per side: T=1 qflat (1) chi2 222.5 / df 235, p 0.711 (identical to before: verify row 0
    and a flat q do not involve the drafter), (2) per position p 0.28-0.88, pair 0.62, (3) 8 / 8 same-seed runs
    identical; T=0.8 / k40 / p0.95 (1) chi2 2.9 / df 3, p 0.40 (q is the drafter's own, so it moved slightly), (2) p
    0.42-0.89, pair 0.42, (3) 8 / 8;
  - `serve/tests/spec_server_check.py --engine <deep binary>` (own server, port 18082): UD 23 / 23, AD 23 / 23;
    `spec_engine_check.py --file ud --long`: 24 / 24.
- **Server context (question 5)**, from the allocation code [I], checked against the 126k bench server's log below:
  - per context position: engine K/V of the 8 full-attention visits 32 KiB (8 x K + V x 1,024 x f16) plus the
    drafter's context cache 12 KiB (3 layers x 4 KiB; all three are allocated for the whole context although layers 0
    and 2 only read the last 1,024 positions);
  - fixed: SWA rings 480 MiB, prompt checkpoints 166 MiB each (the SWA window + conv ring + logits; `SNAP_ROWS =
    NSWA`, so **checkpoints do not grow with the context**), decode checkpoints 5 MiB each, verify / drafter scratch;
  - so relative to today's 32,768: 65,536 costs +1.38 GiB (engine +1.0, drafter +0.375), 131,072 +4.1 GiB (+3.0,
    +1.125): the service would go from ~21 GB RSS to ~22.4 / ~25.1 GB.
  - What has to change: only `--ctx` in `serve/orinfer.json`. Cost tables now cover 131,072 (and extrapolate beyond),
    the gate's depth rule no longer depends on 32k, the feature ring (2,048 positions) is independent of the context.
    Not changed: the default stays 32,768 as asked. Optional saving, not done: a 1,024-row ring for the drafter's layers
    0 and 2 (8 KiB per position, 1 GiB at 131k) needs the server's rewind / checkpoint paths to restore those rows,
    as the main SWA ring's snapshots do.
- Incident: an Nsight Compute kernel-replay run on a 25 GB process exhausted host memory (ncu backs device memory up
  in system memory) and the machine had to be power-cycled. No ncu on this box.

## Speculative decoding on `main` (leg 7)

`spec` (821cc7b) merged at 24ab7b8 (conflicts: the mode dispatch in `orinfer.cu`, this file). On top of it:
- server and CLI generate through `Spec` (`auto` default, `off` = plain steps through the same object);
- GPU sampler everywhere, with min_p, logit_bias and presence / frequency penalties added on the GPU;
- the drafter context kept in step with the server's prefix reuse;
- speculation reported in timings, `/status`, `/metrics`, the log, the status page and the web chat;
- the gate cost table extended to 32k, and a deep-context pause threshold.

Design notes and the per-option table are in `serve/README.md`, "Speculative decoding". Logs and run scripts of this
leg: `/data/orinfer-main-ref/spec/`. Binaries: `/data/orinfer-main-ref/bin/` (`orinfer-922c524` = `main` before
this leg).

### What changed in the code

- `engine/spec.cuh`:
  - `generate()` emits the pending token before feeding it, and `emit()` returns `EMIT_CONT`, `EMIT_STOP` (stop after
    this token, which is fed) or `EMIT_STOP_UNFED` (stop, not fed: end-of-generation tokens and cancels, as in the
    plain server loop). An `on_fed()` callback runs after every commit. On return, s.logits / s.pred belong to the
    state (the last committed verify row is copied there).
  - `SpecCfg::align` caps rounds at multiples of N positions, so decode checkpoints land where plain decoding puts
    them.
  - Server support: `rewind` / `fed_chunk` / `sync_ctx` / Markov-state save + load, `prefill_seq` (images),
    `reset_gate_keep_ctx`, `begin_adjust` / `end_adjust`.
  - `calibrate()` keeps the deviation. With `scale_unknown = false` (serve mode) a file without a table gets the
    default table unscaled. All draft graphs are captured at construction.
  - `scal --depths`. The deep-context pause threshold (`lo_at`).
- `engine/spec_sample.cuh`: min_p, a "capped" flag, logit adjustments (bias, penalties; verify rows count the drafts
  in front of them), row argmax.
- `engine/spec_costs.h`: depth columns 16,384 and 32,768.
- `engine/serve.cuh`:
  - host sampler removed; generation through `Spec::generate`;
  - the drafter context kept in step with `kv`;
  - prompt checkpoints keep the Markov state;
  - rejected verify rows invalidate their SWA ring rows;
  - `--drafter`, `--spec`, `--spec-calibrate`;
  - speculation report in done / status / ready; device memory accounting.
- `engine/orinfer.cu`: CLI `gen` / `chat` through `Spec` (`--spec auto|off`, `--min-p`, `--drafter`, `--calib`,
  `--spec-stats`).
- `serve/`:
  - `server.py`: config `speculation` / `drafter`, the request field `speculation`, `logit_bias`, `cache_prompt`,
    `ignore_eos`, `top_k` at most 1024, 400 for unsupported sampler fields, exact usage when a stop sequence ends the
    response inside a round, speculation in timings / status / metrics / log;
  - mock engine with bursts; web chat setting + stats; status page card;
  - tests: 4 new mock tests, `spec_engine_check.py`, `spec_server_check.py`, `bench_spec_server.py`,
    `cancel_latency.py`; `e2e_real.py --weights`.
- `tools/spec_*.sh` etc.: they `cd`'d to the spec worktree and would have run its binary; now their own repo.

### Verified [M]

Binaries: t3 = the merge + server integration (0304729), t4 = + cost-table columns, t6 = + deep threshold and
min_p fallback, **t7 = final** (+ first-step rule, c86f542). Later changes touch only gate decisions in serve mode
(beyond 8k positions, and the first decoded token), never the arithmetic. So identity results from earlier binaries
carry over; the final-binary runs are marked t7.

- **Engine regression** (`tools/check.sh`, `FILE=ud tools/check.sh`), on the merge 24ab7b8: every number equals
  main's STATUS (AD S1 2.029e-2 / 1.282e-2, logits KLD 3.68e-4, 13/13, S2 KLD 1.732e-3, 99.09 %, +0.244 %, S3 8/8; UD
  S1 1.966e-2 / **2.513e-2 (the known miss)**, KLD 5.75e-4, S2 1.845e-3, 98.73 %, +0.038 %, S3 8/8). Re-run on the final binary (t7): the same numbers again, digit for digit.
  No bar loosened.
- **`vtest`** (verify rows vs decode steps, bit for bit), t1: UD and AD, depths 40 / 256 / 1,300 with random ids and
  300 / 1,300 with real text: 10 of 10 PASS, 0 differing rows.
- **`stest`** (t3, 1,000 seeds per side): results equal the spec branch's.
  - UD T=1 qflat: (1) chi2 222.5 / df 235, p 0.71; (2) p 0.32-0.83; (3) 8 / 8.
  - UD T=0.8 / k40 / p0.95: (1) p 0.47; (2) 0.48-0.94; (3) 8 / 8.
  - AD T=1 qflat: (2) all p > 0.3; (3) 8 / 8.
  - **min_p 0.05** (new, t3 / t4): (1) kernel level p 0.31. (2) with 3 drafts per round: position 5 p 3e-5 (1,000
    seeds), 0.005 (2,000 seeds), position 3 0.025 then 0.52.
  - Controls, all fine: plain on both sides (p >= 0.08); min_p with 1 draft per round (p >= 0.10); top-p 0.9 with
    3 drafts, the same 1,024-token list without min_p (p >= 0.29).
  - Not explained, so min_p with temperature > 0 runs plain steps (see "Decisions").
- **`seval`** (t3, greedy + T=1, off / auto, 2 repetitions, both files): greedy identity 6 / 6 and 6 / 6;
  reproducibility 12 / 12 and 12 / 12. These ran while another job shared the GPU: the startup check reported
  114 % / 25 % deviation from the cost table, and the outputs were still reproducible. That is the startup decision
  working as intended.
  t7, uncontended (startup deviation 1.7 %), UD greedy + T=1 seed 1: greedy identity 3 / 3. Speeds match the spec
  branch's table: greedy 50.72 / 43.12 / 44.88 tok/s (spec 50.68 / 43.00 / 44.86); T=1 52.29 / 37.91 / 46.39
  (spec 52.3 / 37.9 / 46.1); off 37.5 / 37.15.
- **`serve/tests/spec_engine_check.py`** (protocol level, auto vs off):
  - UD (t2): 23 / 23. AD with `--long` (t2): 24 / 24.
  - Cases: cold, prompt checkpoint (ring and SWA snapshot), live, decode checkpoint, stop_ids at 5 positions,
    max_tokens at 4, end of turn, image prompt + turn 2, penalties + logit_bias.
  - The state left behind by `auto` equals `off`'s bit for bit: the continuation's logits differ by max |d| 0.
  - Cancel mid-generation: the next turn reuses the live state at the right position; vs cold, KLD 3e-9, 16/16.
  - Seeded runs repeat.
  - t7: UD 23 / 23 again.
- **`serve/tests/spec_server_check.py`** (HTTP, auto vs off at temperature 0):
  - UD 23 / 23 and AD 23 / 23 (t4). Every case returns the same text, usage and finish: plain prompt, regenerate
    (checkpoint with logits, no prefill), 3-turn chat (prompt checkpoints), completion resumed from a decode
    checkpoint, image prompt + turn 2, stop sequence (OpenAI and Anthropic), max_tokens 40 / 77, tool call, stream
    = non-stream (UTF-8, reasoning split).
  - A regenerated turn and a turn restored from a prompt checkpoint make **exactly the same gate decisions** as a cold
    run of the same prompt, so the drafter state is restored correctly.
  - Seeded T=1 requests sent twice give the same text.
  - t7: UD 23 / 23 and AD 23 / 23 again.
- **Existing suites on `main`** (t6 unless noted):
  - `e2e_real.py` UD 15 / 15 and **AD 15 / 15** (the first AD run); cancel on disconnect 0.16 / 0.11 s, as before.
  - `engine_reuse_check.py --long` UD and AD: all paths agree. Decode checkpoint KLD 2.92e-3 / 3.61e-3, greedy
    6/16 and 16/16 (as before); live extension 8.6e-12 / 1.1e-11.
  - `test_server.py` (mock): 36 / 36. `check_template.py`: 10 / 10.
  - `engine_vision_check.py` UD and AD: all pass (t6 / t7).
  - `tools/vision/verify_all.sh` UD and AD: identical to main's table above: AD hook 64 / 64 / 64 / 64 / 24 and
    e2e 64 / 60 / 7 / 64 / 11; UD hook 64 / 38 / 64 / 64 / 29 and e2e 64 / 38 / 7 / 50 / 11. The KLDs are the same.
    The CLI `gen` that these use now runs `--spec auto`.
  - `spec_engine_check.py --file ud --long` (t7): 24 / 24.
- **Engine-level cancel latency** (`cancel_latency.py`): cancel op to done event 2-58 ms, 0 tokens after the cancel
  (main: 64 ms, 1 token after it).

### Speed [M]

- **Engine benchmarks** (`gpu-run bench tools/bench_all.sh`, t4 / t6). Unchanged against main within noise:

| | UD now | UD main | AD now | AD main |
|---|---|---|---|---|
| tg128 | 37.77 | 37.67 | 36.54 | 36.42 |
| tg128 @ 8192 | 34.32 | 34.31 | 33.31 | 33.23 |
| pp39 | 178.2 | 178.4 | 186.0 | 186.3 |
| pp256 / 1024 / 2048 | 581.0 / 862.1 / 919.9 | 580.4 / 860.6 / 919.6 | 604.3 / 893.6 / 950.8 | 603.6 / 893.5 / 952.4 |
| pp256 @ 8192 | 571.9 | 572.9 | 592.3 | 592.9 |

  The decode graph still has 530 kernels per token.
- **Server path**, speculation off -> auto: the eval prompts, depth 2k-30k, TTFT and prefill tables are in
  `serve/README.md`, "Speculative decoding / Speed". In short:
  - UD greedy code / essay / facts: 37.4 -> 50.0 / 42.5 / 44.5 tok/s; AD: 36.2 -> 49.8 / 40.7 / 42.7.
  - T=1: every run faster than off except one essay seed at -0.2 %.
  - Depth (UD): 8k 1.05-1.23 x, 16k 1.02-1.13 x, 30k 1.00-1.05 x (worst single run 0.995 x).
  - TTFT: UD 268 ms auto vs 271 off (main 275); AD 259 vs 260 (main 265).
- **Gate cost table at depth** (`scal --depths 8192,16384,32768`). Today's 8192 column matches the original within
  0.3 %. UD at 32k: plain 33.9 ms, draft 12.6 ms, verify 2 / 3 / 4 rows 52.5 / 67.8 / 81.5 ms. With the 8k costs held
  constant beyond 8k, the gate was optimistic at depth: prose at T=1 on a 30k prompt ran at 0.986 x off (worst seed
  0.963), and T=1.6 at 0.982. The deep threshold fixed both (1.009 / 1.007).

### Memory [M]

- Speculative engine: **1,412-1,418 MiB of device memory** (`spec_mib` in the ready event, from `cudaMemGetInfo`
  around its construction). Components:
  - drafter weights ~0.49 GB, including the Markov head;
  - a 4-bit copy of the output head for drafting, 0.26 GB;
  - the drafter's context K/V for 32,768 positions, 0.40 GB;
  - the feature ring, 75 MB;
  - verify scratch, the adjusted-logit buffers and the graphs, the rest.
- Whole engine process (`serve/tests/mem_check.py`, UD, ctx 32,768, old binary vs new):
  - RSS at ready 19,082 -> 20,491 MiB (+1,409);
  - RSS after a 4,032-token image 19,852 -> 21,231 MiB;
  - MemAvailable drop 13,339 -> 15,158 MiB.
- Image cache (512 MiB cap, host) and checkpoints (4 prompt x 166 MiB and 9 decode checkpoints,
  allocated at startup, so inside the RSS figures) keep their sizes and budgets. A prompt checkpoint grows by 9 KB (the Markov state).
- Measured on t6. t7 differs only in gate logic, so its memory is the same [I].
- The ready event's `load_mib` (the free-memory drop while loading, 18.0 GB) is system-wide on Tegra, so it is only
  indicative.

### Decisions taken on the owner's behalf

1. **Drafter always loaded** (also with `"speculation": "off"`): the GPU sampler and the off path live in the same
   engine object. Cost about 1.3 GiB of device memory (see Memory).
2. **`auto` is the default.**
3. **`top_k` 1025 … 200,057 now gets a 400** (the GPU sampler keeps 1,024 candidates). `top_k` >= vocab means off.
4. **Unknown sampler extensions now get a 400** when set to a non-neutral value (`repeat_penalty`, `typical_p`,
   `mirostat`, `grammar`, `json_schema`, ...). They were silently ignored before.
   - `logit_bias` is implemented; it was silently ignored before.
   - `cache_prompt` and `ignore_eos` are passed through.
5. **min_p with temperature > 0 runs plain steps** (`timings.speculation.fallback = "min_p"`) because of the
   unexplained stest result above. Greedy requests are unaffected.
6. **Startup check is report-only.** The gate always uses the fixed table. A busy GPU at startup can make the gate's
   choices less than optimal for that run of the server, but cannot change outputs, and seeded requests stay
   reproducible. A file without a table uses the default table unscaled. Surfaced in `/status`, the status page and
   the log.
7. **Verify rounds never cross a multiple of `--snap-every`**, so decode checkpoints land where plain decoding puts
   them (like-for-like reuse). Cost: at most one shortened round per 256 tokens.
8. **Gate at depth:** cost table to 32k, and the pause threshold rises from 0.85 at 8k to 1.0 at 32k. At or below 8k
   the gate is unchanged from the spec branch.
9. **The first decoded token of a server request is a plain step** (TTFT of the first visible token).
10. **Exact usage:** a response cut by a stop sequence counts the tokens up to the one that completed it, and reports
    finish `stop` even if the engine had already reached max_tokens or end of turn inside the same round.
11. **End-of-generation tokens are not fed**, as in the plain server and CLI. The live state ends before the EOG
    token, so the next turn's text starts with it.
12. **CLI `gen` / `chat` default to `--spec auto`.** Their old CPU sampler is gone (same semantics, GPU).

### Not done / open

- **min_p with speculation**: not explained (see stest above). Such requests run plain steps. Next steps:
  - a kernel-level test of k_dist with min_p on the verify rows' exact logits;
  - check whether the min_p cut is applied to q (the drafter's distribution) as it is to p;
  - more seeds at position 5.
- **Prefill costs ~2.5 % more through the server** (drafter injection + feature taps: 889 -> 867 tok/s at 2k, 866 ->
  846 at 8k, two alternating measurements each). It was not optimised: the chunk path belongs to the prefill agent.
  Injecting lazily (only before a request that speculates) would remove it for `off`, at the price of an injection
  burst at the first `auto` request.
- **Speculation at depth** gains less as the context grows (1.05 x at 30k for summaries, ~1.0 x for prose at T=1).
  The deep threshold keeps it from losing more than ~0.5 % in any measured run, but the gate is still tuned only at
  ≤ 8k. AD depth was measured to 8k only (1.04-1.21 x).
- **Not measured**: AD at 16k / 30k; T=1 depth runs on AD.
- **spec_server_check's cancel line** printed "idle 1.2-1.7 s after close" because it measured after the next request.
  Fixed in the script. The real figures (`e2e_real.py`) are 0.16 / 0.11 s (UD / AD) and engine-level 2-58 ms.
- `AGENTS.md` (outside the repo) still says "DSpark on Orin does not pay" for llama.cpp. That is true for
  llama.cpp, not for this engine. Not edited (outside this task).

## Merge notes (how the conflicts were resolved)

1. **Image rows in graph-captured chunks.**
   - The problem:
     - `vision` passed the image embeddings through `Pre::emb`, a pointer set per `prefill()` call and indexed by
       prompt-global row (`-1-id`);
     - on `scratch`, a chunk is a cached CUDA graph that bakes `Pre P` (a kernel argument) at capture time;
     - merged naively, a graph captured on a text chunk would hold `emb = nullptr`, and one captured on an image
       chunk would hold a pointer that is later freed or grown.
   - The fix:
     - `P.emb` is now one fixed device buffer of `tmax × E` floats, allocated once in `alloc_prefill`;
     - `prefill()` takes **host** embeddings. Per chunk, it gathers that chunk's image rows into the buffer and
       renumbers the chunk's ids to index it (`-1-j`, j = image row within the chunk);
     - whether a position is an image row is decided on the device from the ids (the unchanged 4-line branch in
       `k_pf_glue_a`). One cached graph per (T, logit rows) therefore serves text, image and mixed chunks;
     - `prefill_seq(mm::Seq)` wraps it.
   - Checked with the new mode `orinfer M graphcheck` (below).
2. **`prefill()` signature.** It combines scratch's device-side position (`k_setpos` at the start) with vision's
   optional embeddings argument. Callers that pass only ids are unchanged. The `serve` branch's
   `eng.prefill(ids, T, c0, T, nullptr)` works as is: `prefill_chunk` now sets `s.pos` itself, and the server
   always passes the absolute start position.
3. **`Pre` struct.** Scratch's `dpos` / `pos0()` plus vision's `emb`.
4. **`tools/check.sh`.**
   - Scratch's version (FILE=ud, `gpu-run model`) is kept.
   - Vision's overridable output dir is folded in. The default output moved to `/data/orinfer-main-ref/{ad,ud}`,
     so runs on `main` do not overwrite scratch's outputs.
   - The reference dirs are unchanged.
5. **`tools/bench_all.sh`, `tools/prof_dec.sh`.** They had `cd /data/orinfer-scratch` hard-coded. As copied to
   `main`, they would have benchmarked **scratch's binary**. They now `cd` to their own repo.
6. **`.gitignore`, `Makefile`.** Both changes were kept. New Makefile targets: `make vref`, `make lltmpl`.
7. **STATUS.** This file is new. The scratch status and the vision status follow below, lightly edited.
   `serve/README.md` stays the serve handoff, updated.

**Engine bugs found during the merge:** none beyond item 1. That one is a merge hazard, not a bug in either branch.

## Images through the server (new on `main`)

- **Engine (`engine/serve.cuh`).**
  - Segment format: `{"image": {"data": base64, "sha256": hex, "max_tokens": n}}`.
  - Layout: computed from the image header (`vis::probe_bytes`, stb_image's info call) and the size policy. Nothing
    is decoded until the image is needed.
  - Keys: every image row gets a key in the engine's position record `kv`: `-1 - (iid*8192 + row)`, with `iid`
    assigned per (hash, token cap, encoder). The existing prefix-reuse code (live state, prompt checkpoints,
    decode checkpoints) therefore compares image spans by hash without any change.
  - Embedding cache: LRU in host memory, bounded by `--image-cache-mb` (default 512), same key. An image is encoded
    only when some of its rows lie after the reuse point **and** it is not cached.
  - Encoding happens before the state is touched, so a bad image leaves the live state and checkpoints intact.
  - Mixed chunks go through `prefill_seq`.
  - `--image-max-mpix` (50) refuses huge images from the header, before decoding.
  - Events carry a `vision` object; `status` reports the cache; `reset {"images": true}` clears it.
- **Server (`serve/chat.py`, `serve/server.py`).**
  - Input: OpenAI `image_url` / `input_image` parts with `data:` URLs, and Anthropic `image` blocks with base64
    sources, also inside `tool_result`.
  - Rendering: the real chat template renders an image part as `<|content_image|><|unused_200054|><|end_message|>`,
    and the prompt is split at the placeholder. This is llama-server's `--mmproj` layout.
  - The server computes the SHA-256.
  - Remote `http(s)` URLs get **400 `remote_image_url_disabled`**. Fetching can be enabled with
    `"allow_remote_images": true` (implemented; not exercised against the internet).
  - Clear 400s for:
    - bad base64;
    - bytes that are not an image;
    - more than 20 MB or more than 50 MP;
    - a placeholder injected in the text;
    - images in assistant messages;
    - context overflow (the message counts the image tokens).
  - Usage and timings:
    - `usage.prompt_tokens` includes image tokens; `prompt_tokens_details.image_tokens` gives them separately;
    - `timings` adds `images`, `image_tokens`, `images_encoded`, `images_cached`, `images_in_reused_prefix` and
      `encode_ms`.
  - Body limit: 64 MB (was 32).
- **Weights.** `serve/orinfer.json` has `"weights": "ud" | "ad"`, plus a `models` map and the `--weights` flag. The
  default `ud` was chosen by the merging agent, not the owner: faster decode, and the publisher's own expert
  weights. The README says so.
- **Web chat (`serve/web/index.html`).**
  - Images attach by file picker, paste or drag-and-drop, with a drop overlay. Pending images show as removable
    chips with the estimated token cost.
  - Messages show thumbnails, and a lightbox opens the full image.
  - Full images live in IndexedDB (localStorage holds only 256-px thumbnails; it is too small for photos).
  - Edit restores a message's images. Deleting a chat deletes its images.
  - The stats line shows the image tokens and the encode time, or "(cached)".
  - No external assets.
- **Service.** `serve/orinfer.service` and `serve/bin/*` point at `/data/orinfer-main`. They are installed to
  `/etc/systemd/system/` and `/home/user/tools/`. Port 8080, all interfaces, no API key.

## Verified on `main`

### Images inside graph-captured chunks [M]

Command: `orinfer M graphcheck --tokens two/seq.i32 --emb two/emb.f32 --prefill 64`. The prompt is the vision "two
images" case: 343 positions, 316 image rows, chunks of 64 (3 mixed, 3 all-image). Logits were compared over all
343 rows.

| Run | UD | AD |
|---|---|---|
| image prompt, graphs captured on it, vs eager | identical (max diff 0) | identical |
| image prompt again on cached graphs | identical | identical |
| text prompt (same length), fresh graphs, vs eager | identical | identical |
| image prompt on graphs **captured by the text prompt** | identical | identical |
| text prompt on graphs **captured by the image prompt** | identical | identical |

Within one prompt, the T = 64 graph captured on the first (mixed) chunk is also reused by the all-image chunks.

### Engine regression on `main`, both files [M]

Logs are in `/data/orinfer-main-ref/logs/`. The bars are unchanged.

| Check | AD (main) | AD (scratch STATUS) | UD (main) | UD (scratch STATUS) |
|---|---|---|---|---|
| S1 forced, per visit vs llama.cpp | 2.029e-2 | 2.03e-2 | 1.966e-2 | 1.97e-2 |
| S1 forced, per visit vs FP64 (bar 2.5e-2) | 1.282e-2 | 1.28e-2 | **2.513e-2 (marginal miss, known)** | 2.51e-2 |
| S1 forced logits vs llama.cpp | KLD 3.7e-4, top-1 13/13 | — | KLD 5.7e-4, top-1 13/13 | KLD 5.7e-4, 13/13 |
| S2, 1,100 tokens | KLD 1.732e-3, top-1 99.09 %, NLL +0.244 % | 1.73e-3, 99.09 %, +0.24 % | KLD 1.845e-3, top-1 98.73 %, NLL +0.038 % | 1.85e-3, 98.73 %, +0.04 % |
| S3 greedy, 8 tokens | 8/8 | 8/8 | 8/8 | 8/8 |
| S5 decode, 3,000 tokens (bar 98.5 %) | KLD 1.831e-3, NLL +0.210 %, **top-1 98.30 % (miss, known)** | same | KLD 1.808e-3, NLL −0.117 %, top-1 98.80 % | same |
| S5 prefill, chunks of 512 | KLD 1.491e-3, NLL +0.119 %, **top-1 98.47 % (miss, known)** | same | KLD 1.613e-3, NLL −0.180 %, top-1 98.57 % | same |

Every number equals scratch's to the printed digits. The two misses are the two documented in the scratch
handover; nothing new missed.

Commands: `tools/check.sh`, `FILE=ud tools/check.sh`, `FILE=ad tools/s5.sh`, `FILE=ud tools/s5.sh`.
`tools/s5.sh` is new on `main`: it is the procedure scratch ran by hand, as a script.

### Speed on `main` vs scratch [M]

Measured with `gpu-run bench tools/bench_all.sh {ud|ad} {dec|pp}`, MAXN + jetson_clocks, random token ids. The
scratch reference numbers were taken by the owner the same day.

| Test | UD main | UD scratch | AD main | AD scratch |
|---|---|---|---|---|
| tg128 | **37.67** tok/s | 37.71 | **36.42** | 36.44 |
| tg128 @ depth 8192 | 34.31 | 34.36 | 33.23 | 33.30 |
| pp256 | 580.4 | 581 | 603.6 | 604 |
| pp1024 | 860.6 | 863 | 893.5 | 892 |
| pp2048 | 919.6 | 921 | 952.4 | 952 |
| pp256 @ depth 8192 | 572.9 | — | 592.9 | — |
| pp39 | 178.4 | — | 186.3 | — |

All within −0.3 % … +0.2 %, i.e. run-to-run noise. **No regression from the merge.** The per-chunk host scan for
image ids costs nothing measurable.

### Server path speed [M]

Command: `gpu-run bench serve/tests/bench_server.py --weights {ud|ad}`. It starts server and engine in-process
and sends streaming HTTP requests on localhost.
- TTFT is client-side: request sent → first streamed token. It includes the server's JSON handling and, for
  images, the base64 transfer.
- Every prompt is cold. "cached" means a new prompt whose image embeddings come from the cache.

| | UD | AD |
|---|---|---|
| decode, 512-token generations | **37.2** tok/s | 36.0 |
| short text (~25-token prompt), TTFT | **275 ms** (engine side 233–247) | 265 ms |
| image 640×320 (128 tok), TTFT, first seen / cached | 484 / 460 ms (encode 40 ms) | 465 / 446 |
| image 1000×600 (375 tok) | 824 / 733 ms (encode 104 ms) | 798 / 707 |
| photo 3000×3002, 6.5 MB JPEG (4,032 tok) | 7.47 / 4.96 s (encode 2.48 s incl. JPEG decode + resize; prefill 880 tok/s) | 7.31 / 4.81 s |
| decode after the 4,059-position image prompt | 35.2 tok/s | 34.1 |

The server's decode speed equals the CLI bench: UD 37.2 at 512 tokens vs 37.7 for tg128, with the difference
being depth. Two serving costs for large images were found and fixed during this measurement:
1. the engine read stdin through `getline` on a stdio-synced `cin`, one character at a time. That cost about
   600 ms per 8.7 MB request line; it now reads 64 KB blocks;
2. the JSON string parser appended per character; it now appends runs in bulk.

The remaining server overhead for the 6.5 MB photo is about 0.2 s: Python JSON, base64 validation, SHA-256,
and the tokenize RPC. The image bytes still go to the engine twice (tokenize, then generate). That is a possible
future saving of about 0.1 s.

### Vision vs llama.cpp on `main`, both files [M]

Command: `FILE={ad|ud} tools/vision/verify_all.sh`. It runs the vision branch's five cases, 64 greedy tokens each,
effort 0.9.
- "hook": the engine fed llama.cpp's own image embeddings, compared with llama.cpp. For UD, the reference was
  regenerated with llama.cpp (vref) on the UD file.
- "e2e": the engine with its native encoder, end to end.

| Case (image tokens) | AD hook: greedy, KLD | AD e2e greedy | UD hook: greedy, KLD | UD e2e greedy |
|---|---|---|---|---|
| shapes (128) | 64/64, 4.75e-4 | 64/64 | 64/64, 1.02e-3 | 64/64 |
| photo (208) | 64/64, 3.06e-3 | 60/64 | 38/64*, 1.94e-3 | 38/64 |
| terminal (375) | 64/64, 1.26e-3 | 7/64 | 64/64, 1.19e-3 | 7/64 |
| two images (316) | 64/64, 2.31e-3 | 64/64 | 64/64, 2.11e-3 | 50/64 |
| Earth 3000×3002 (4,032) | 24/64*, 2.01e-3 | 11/64 | 29/64*, 1.74e-3 | 11/64 |

- The prompt layout is identical to llama.cpp's in all 10 runs.
- **AD equals the vision branch's table exactly** (the [B] table below).
- \* All divergences are near-ties:
  - AD Earth at step 24: llama.cpp log-probs −0.785 / −0.867;
  - UD photo at step 38: −0.996 / −1.139, where the engine's own two candidates are −1.067 / −1.037;
  - UD Earth at step 29: −0.902 / −0.912.
- The KLD band (1e-3 … 3e-3) is the same as the text path's.

Chat case (`tools/vision/chat_case.sh`, image then a follow-up, effort 0.2, vs llama-server `--mmproj`): **both
answers are token-identical (47 and 51 tokens) on both files.** The UD llama-server reference was generated on
`main` with `FILE=ud tools/vision/server_ref.sh`.

### Server on the real engine [M]

- `engine_vision_check.py` (new), **9/9 on both UD and AD**:
  - the server's prompt layout equals the CLI's for 3 cases;
  - 64 greedy tokens through serve mode equal the CLI's (64/64 ×3);
  - an image turn 2 from the prompt checkpoint equals cold: KLD 0, max |Δlogit| 0, 16/16; prefill 0.19 s vs 0.42 s;
  - cached embeddings equal a fresh encode: max |Δlogit| 0;
  - an image across the 2048 chunk boundary (rows 2017–2144) is answered correctly.
- `engine_reuse_check.py --long`, all paths pass on both files:
  - prompt checkpoint (ring and snapshot): bit-identical to cold;
  - live extension: KLD ~1e-11;
  - decode checkpoint: KLD 2.9e-3 (UD) / 3.6e-3 (AD), top-1 same. Greedy agreement is 6/16 on UD and 16/16 on AD.
    This is the documented decode-path (q8_1) vs prefill (f16) numerics difference, in the KLD class of the serve
    handover's 3.4e-3.
- `e2e_real.py` (UD, the server default): **all 15 checks pass** — chat, stream, multi-turn reuse, cancel, Anthropic,
  completions, tools, stop sequence, overflow, status. **Not run on AD**; the AD server path is covered by
  `engine_vision_check`, `engine_reuse_check` and `bench_server`.
- `check_template.py`: 10/10 identical to llama.cpp. `test_server.py` (mock): 32/32.

### Live tests over the LAN, through the systemd service [M]

These were run from the local machine against `http://192.168.0.84:8080`, on the final code, with the service
started by `orinfer-on` and stopped by `orinfer-off`. The whole service lifetime was held inside one
`gpu-run model` slot. **16/16 pass**:

| Test | Result |
|---|---|
| text completion | "Paris", decode 37.6 tok/s, TTFT 248 ms |
| streaming | client TTFT 0.40 s, 546 chunks, usage chunk |
| image via OpenAI (shapes, 128 tok) | correct description ("Red circle, green triangle, yellow rectangle… ORIN 2048"), `image_tokens` 128 |
| image via Anthropic (photo, 208 tok) | "A vintage New York Times front page… MEN WALK ON MOON" |
| two-turn chat, image in turn 1 | turn 1 TTFT 436 ms (cold, encode 27 ms); **turn 2 prompt_ckpt, 136 of 151 reused, 15 prefilled, `images_encoded` 0, `images_in_reused_prefix` 1, TTFT 212 ms** |
| same chat, changed effort (cold prompt) | **`images_cached` 1, `images_encoded` 0**, encode 0 ms |
| oversized image (10000×8000 px) | 400 "image too large: … 80.0 megapixels; the limit is 50" |
| large photo (3000×3002, 6.5 MB) | accepted, 4,032 tokens (downscaled), correct ("Blue Marble"), TTFT 7.2 s |
| 9 × 4,096-token images > ctx | 400 `context_length_exceeded`, "36908 prompt tokens (36864 of them for images…)" |
| malformed base64 (OpenAI, Anthropic) | 400 "the image data is not valid base64" |
| valid base64, not an image | 400 "cannot decode image" |
| remote URL (OpenAI, Anthropic) | 400 `remote_image_url_disabled`, tells the client to send a `data:` URL |

Script: `serve/tests/e2e_lan.py BASE_URL IMGDIR` (stdlib only; run from any machine; the images are the vision test images
from `/data/orinfer-vision-ref/img`, with the Earth photo saved as `earth.jpg`).

### Web chat, driven in a real browser [M]

The page was exercised in headless Firefox 160 through geckodriver (plain WebDriver), against the service through
an SSH tunnel on localhost. The tunnel is needed because the async clipboard API requires a secure context.
**16/16 pass**:
- the file picker, through WebDriver send-keys on the file input;
- **a real clipboard paste**: a PNG written to the system clipboard, then Ctrl+V;
- drag-and-drop: overlay shown, files attached; a non-image file is refused;
- thumbnails in messages, a lightbox with the full image, stats with image tokens and "(cached)";
- the second turn reuses the prefix;
- after a reload, messages and thumbnails persist and the full images are read back from IndexedDB, and the next
  turn reuses 514 positions.

Script: `serve/tests/webui_test.py BASE_URL IMGDIR OUTDIR` (needs geckodriver on port 4444; run it against
`http://127.0.0.1:PORT` for the clipboard test).

One limitation: drag-and-drop was dispatched as a synthetic `DragEvent` with a real `DataTransfer` holding the
files. That runs the same handlers, but no OS-level drag was performed.

### Server API tests, mock engine [M]

`serve/tests/test_server.py`: **32/32 pass**, both locally and on the Jetson. That is 27 before, minus the old
image-rejection test, plus one image-overflow test and 5 image tests. The image tests cover data URLs, string URLs,
`input_image`, Anthropic blocks and tool results, the cache and reuse counters, streaming usage, and every error
path. `check_template.py`: 10/10 conversations token-identical to llama.cpp.

# Handover: branch `spec` (speculative decoding)

The text below is the spec branch top section as handed over (821cc7b, forked from scratch 38dcc29). Its numbers were
measured on that branch (**[B]**). Re-verification on `main` and the server integration are in the main section above.

### Speculative decoding with the DSpark drafter — state

New files (mergeable onto `main`): `engine/spec_rows.cuh` (verify-row kernels), `engine/drafter.cuh` (DSpark
drafter kernels), `engine/spec_sample.cuh` (GPU sampler + lossless accept/residual), `engine/spec.cuh` (host:
`Verify`, `Drafter`, `Spec`, test/bench/eval modes), `engine/spec_costs.h` (gate cost tables per weights file),
`engine/spec_calib.h` (gate confidence-calibration prior). Edits to existing files are listed under "Touched files".

#### Greedy identity: decided by construction (verify rows use the decode arithmetic)

The chunk path cannot verify rows bit-identically to decode (f16 glue copies, tensor-core attention, f16 BF16 GEMMs,
a different router and expert-sum kernel). Instead of changing decode (which would change `check.sh` numbers and
decode speed), the verify path (`Verify`, `spec_rows.cuh`) runs **decode's arithmetic per row**: same q8_1
activations quantized from f32, same `mv.cuh` tiles and dp4a dots, same reduction trees, same glue helpers, same
split attention; weights are loaded once per call and dotted against every row. Rows read earlier rows' conv inputs
from per-row buffers; the conv ring is written only for accepted rows (`commit(n)`); K/V of rejected rows stay in
the cache but are never read (overwritten when the position is reached again).

`orinfer M vtest` checks it: a greedy trajectory by decode steps, then the same trajectory through verify calls of
random width R (1..8) accepting a random n <= R rows (junk tokens after row n), every accepted row's logits compared
**bit for bit** (memcmp of the 200,058 floats) with the decode step. Measured: 0 differing rows in every run so far
(UD and AD; depth 40 / 256 / 300 / 1,300 incl. past the 1,024 SWA window; random ids and real text; ~600 rows).

#### Verify cost by width (ms per call incl. commit, depth 256, real-text tokens, UD file) [measured]

| R | before (chunk few-row path, random ids) | verify rows v1 | + prepared dots | + 4-warp gate_up | final, depth 256 | final, depth ~0 (calibration) | final, depth 2,000 |
|---|---|---|---|---|---|---|---|
| 1 | 26.8 (decode graph) | 29.8 | 29.9 | — | — | 27.4 | — |
| 2 | 56.5 | 41.3 | 39.8 | 36.7 | 35.9 | 35.5 | 38.9 |
| 3 | — | — | — | — | 44.8 | 43.8 | 50.0 |
| 4 | 70.4 | 67.3 | 60.3 | 54.5 | 53.1 | 51.5 | 59.5 |
| 8 | 111.5 | 143.6 | 118.8 | 111.8 | — | 101.9 | — |

Plain decode step for comparison: 26.4-26.7 ms. A round of k drafts costs draft 4.2 ms + verify(k+1). 
Per-call profile (R = 2, nsys): experts gate_up 10.6 ms + down 5.7 ms (union ~12.9 experts per visit vs 8), attention
projections 4.6 ms, head 2.2 ms, attention 1.7 ms, the rest (glue, controllers, router, conv) ~11 ms. An optional
one-block multi-row attention (`ORINFER_VR_ATTN_M=1`) was 1-3 % slower and stays off.

(Byte floor at 160 GB/s with the measured expert union 12.9 / 20.3 / 30.9 experts per visit: ~31 / ~41 / ~54 ms.)
Why the chunk few-row call was slow (nsys, UD, 2 rows): 160 one-block BF16 GEMMs per call (10.6 ms), a one-block
router (4.9 ms), plus the expert union.

#### Drafter (`drafter.cuh`, `Drafter` in spec.cuh)

Model as in llama.cpp `src/models/dflash.cpp` + `dspark.cpp` (header comment of drafter.cuh): target features =
inputs of visits 5, 23, 41 + final-norm output (taps: `Engine::tok_hook` in the decode graph, `chunk_hook` in the
chunk path, written by the verify glue for verify rows) into a feature ring [2048 positions][4][E]; per drafter layer
a context K/V per committed position (injected lazily before each draft); a block of 8 rows (anchor + 7 masks) through
3 layers; target-head logits of the draft rows; the rnn Markov head chained per draft position. Choices that change
proposals only (never the verified output):
- drafter matvecs on int8 tensor cores (`k_ds_mma`, mma.m16n8k32.s8, weights re-laid out at load so a thread's
  fragments of 2 blocks are one 16-byte load, K split + ordered partial sums); head = a 4-bit copy of the target head
  (`k_ds_q40`, Q4_0-style, made at load); `ORINFER_DRAFT_HEAD8=1` uses the target head instead;
- Markov bias evaluated on the top `ORINFER_DRAFT_NC` (default 2048) base-logit candidates per position, not all 200k;
- one draft graph per number of draft positions k (only k Markov steps).
Draft graph: 6.9 ms (dp4a) -> 4.2 ms (tensor cores) at k = 7 [measured]. Acceptance unchanged within noise
(code, greedy, 3 drafts, 128 tokens: 8-bit head + 4096 cand. 2.51 tok/round; 4-bit head + 2048: 2.37-2.42).

#### Gate (`Spec::pick_width`, macro gate in `Spec::generate`) — deterministic since 2026-11-26

The gate's decisions are a function of the token history, the drafter's confidences, the acceptance outcomes and a
fixed cost table only. No measured time enters a decision, so a seeded request gives the same text on every run and
every server start (checked: `seval --reps`, `stest` part 3; see "Reproducibility").
- Cost table per weights file (`engine/spec_costs.h`, made by `orinfer M scal` under `gpu-run bench`): plain step,
  draft graph (+ injection of one position) and verify of R = 1..8 rows at depths 0 / 256 / 512 / 1k / 2k / 4k / 8k,
  linear in between (costs are not linear in depth: they rise fastest up to the 1,024-position sliding window). The
  file is found by basename (`Spec(eng, drafter, ctx, model_path)`); an unknown file gets the UD table scaled to what
  `calibrate()` measures at depth 0 (fixed for the process). `calibrate()` prints the deviation of today's machine
  from the table (1.5-1.7 % measured) and warns above 5 % (shared GPU / other clocks); the gate stays on the table.
- Per round, after drafting k = cfg.k (3) positions: E_k = 1 + sum_i prod_{j<=i} a_j, a_j = the calibrated acceptance
  of draft j's confidence bin (10 bins, prior = the confidence; separate tables for greedy and sampled drafts; reset
  to the prior at `reset_gate()`, i.e. per request; `ORINFER_GATE_CALKEEP=1` keeps them across requests); verify the
  k maximizing E_k / cost(verify k+1, depth), or a plain step if none beats 1 / cost(plain, depth).
- Macro: EMA (decay 0.85) of the round's modelled throughput vs plain, kept x cost(plain) / (cost(draft) +
  cost(verify R)), or cost(plain) / (cost(draft) + cost(plain)) for a draft the round gate threw away. Drafting pauses
  when the EMA falls below 0.85, or after 3 consecutive thrown-away drafts, for 8 plain steps, doubling (max 256) while
  probes keep losing.
- Why no wall-clock safety net: a mis-calibrated table (GPU shared with another process, different clocks) can only
  make the gate choose suboptimal widths, never wrong tokens, and the table's error is visible at `calibrate()`. A
  timing term would make seeded output depend on load. The old timing-driven gate stays available for A/B only
  (`autow` config in `seval`, `SpecCfg::wallclock_gate`, `ORINFER_GATE_WALLCLOCK=1`).
- Confidence-calibration prior: measured once on 8 held-out prompts (not the eval prompts; `spec_calib.h`, made by
  `seval --dump-cal`), entered as 32 pseudo-observations per bin. The drafter is overconfident (confidence 0.5-0.6:
  31 % of greedy drafts accepted, 0.9-1.0: 85 %). Effect on the same text (UD greedy auto, code / essay / facts):
  prior = confidence 50.44 / 42.61 / 44.81, held-out prior 50.71 / 43.05 / 44.89 tok/s (16 / 128 pseudo-observations:
  within 0.5 % of that).
- Tuning of the deterministic gate (UD greedy, auto, tok/s code / essay / facts): EMA threshold 0.95: 48.3 / 42.3 /
  41.9 (57-121 plain steps: pausing too eagerly); 0.92: 49.9 / 42.1 / 43.4; 0.90: 49.2 / 42.6 / 44.6; 0.85: 50.5 /
  42.7 / 44.9. With 0.85 a run of useless drafts would never pause (their ratio is ~0.85), hence the 3-waste rule:
  cost on the same text 0-0.3 % (waste 0 / 2 / 3 / 5: essay 42.72 / 42.08 / 42.61 / 42.67).

##### Cause of the run-to-run differences of the old gate [measured]

The old gate fed measured round times into its cost table (EMA) and into the macro gate, and kept the confidence
calibration across requests (it was never reset). Both made decisions differ between runs; at T > 0 a different
decision consumes different random numbers, so the text differs too:
- old binary (eb7f1a8), UD code T=1, auto 4 x in one process after `off`, same seed: 4 different texts, 42.87 /
  49.83 / 45.99 / 44.98 tok/s, plain steps 93 / 18 / 43 / 78. The first run matches the coordinator's re-run (42.84,
  93 plain, 21 discarded); the original table's 50.42 ran after the fixed 1 / 2 / 3 configs had trained the carried
  calibration on the same prompt.
- wall-clock alone (calibration reset per run, `autow`): UD code T=1 4 x: 3 identical, the 4th diverged (46.38 x 3 vs
  46.70); UD greedy 2 x: gate decisions differed on all three prompts (tokens identical, as greedy must be), facts
  41.56 vs 43.04 tok/s.
- deterministic gate: every repetition identical in tokens and decisions (below).

#### Results, deterministic gate (eval prompts, 256 new tokens, effort 0.0, `gpu-run bench`) [measured]

`tools/spec_bench.sh {ud|ad} greedy off,auto,autow 2 1` (2 repetitions, same seed) and `... t1 off,auto,autow 1 3`
(seeds 1, 2, 3: three different texts per cell at T=1). tok/s mean [min .. max]; `autow` = the old wall-clock gate
(same calibration prior, per-request reset) for comparison. Logs: `/data/orinfer-spec-ref/spec_table_det2_20261126.txt`.

| file | mode | prompt | off | auto (deterministic) | auto vs off | autow (wall clock) | det. vs autow |
|---|---|---|---|---|---|---|---|
| UD | greedy | code | 37.48 [37.46 .. 37.50] | **50.68** [50.67 .. 50.68] | **+35.2 %** | 51.07 [51.07 .. 51.07] | −0.8 % |
| UD | greedy | essay | 37.50 | **43.00** [43.00 .. 43.00] | +14.7 % | 42.56 [42.53 .. 42.58] | +1.0 % |
| UD | greedy | facts | 37.50 | **44.86** [44.84 .. 44.88] | +19.6 % | 45.26 | −0.9 % |
| UD | T=1 | code | 36.95 [36.89 .. 37.06] | **49.51** [48.12 .. 52.11] | +34.0 % | 46.85 [46.07 .. 47.42] | +5.7 % |
| UD | T=1 | essay | 37.15 [37.13 .. 37.18] | **39.32** [37.89 .. 40.05] | +5.8 % | 39.64 [38.92 .. 40.13] | −0.8 % |
| UD | T=1 | facts | 37.19 [37.18 .. 37.20] | **43.40** [41.92 .. 46.10] | +16.7 % | 43.51 [42.44 .. 44.82] | −0.3 % |
| AD | greedy | code | 36.21 | **49.83** [49.82 .. 49.83] | **+37.6 %** | 50.07 [50.07 .. 50.08] | −0.5 % |
| AD | greedy | essay | 36.20 | **40.98** [40.98 .. 40.99] | +13.2 % | 40.88 | +0.2 % |
| AD | greedy | facts | 36.20 [36.18 .. 36.21] | **42.76** [42.75 .. 42.76] | +18.1 % | 44.08 [44.06 .. 44.10] | −3.0 % |
| AD | T=1 | code | 35.94 [35.93 .. 35.94] | **48.80** [47.48 .. 51.26] | +35.8 % | 46.09 [40.78 .. 49.13] | +5.9 % |
| AD | T=1 | essay | 35.92 | **38.21** [36.55 .. 39.27] | +6.4 % | 38.93 [38.43 .. 39.50] | −1.8 % |
| AD | T=1 | facts | 35.92 | **42.61** [41.08 .. 44.37] | +18.6 % | 42.17 [40.79 .. 44.75] | +1.0 % |

- Greedy repetitions differ only by timing noise (≤ 0.04 tok/s); greedy det. vs autow compares the same text, so the
  deterministic gate costs 0.5-0.9 % on code (UD, AD) and 3.0 % on AD facts, and gains 0.2-1.0 % on essay.
- At T=1 the spread across seeds (different texts) is 3-12 % of the mean; det. vs autow at T=1 compares different
  texts and is within that spread (6-cell mean +1.6 %). Every seed of every auto cell is above `off` (lowest: AD essay
  seed 36.55 vs 35.92).
- The original single-run table (old gate, above) was optimistic by 1-2 % on greedy code (UD 51.42 -> 50.68, AD
  51.86 -> 49.83) because its calibration had been trained by the preceding fixed-width runs on the same prompt; its
  T=1 cells were single samples of a non-reproducible process.

#### Reproducibility (deterministic gate) [measured]

Same prompt + seed + config, gate state reset per run (as per request in a server), compared on tokens and on the
gate's decision sequence (hash printed by `seval`):
- `seval --reps 2`, greedy, both files, configs off / auto: 12 of 12 repeats identical (tokens and decisions).
- `seval --modes t1 --configs auto --seeds 2 --reps 2`, three prompts: UD 6 / 6, AD 6 / 6.
- UD code T=1 auto, 4 repeats in one process: 4 / 4 (43.35-43.36 tok/s).
- `stest` part 3 (same seed twice, auto gate, raw prompt, 64 tokens): UD 8 / 8 seeds, AD 8 / 8.
- for contrast, the wall-clock gate (`autow`): decisions differed in 1 of 3 greedy repeats (UD essay, 2nd table) and
  in 3 of 3 (UD, 1st table); at T=1 1 of 4 repeats gave different text.
The GPU kernels on this path are deterministic (no order-dependent atomics in the results), so a fixed gate is
sufficient.

#### Gate tuning runs of the old (wall-clock) gate (UD, effort 0.9, greedy, 256 tokens; plain 37.5 tok/s) [measured]

| prompt | 1 draft | 2 drafts | auto |
|---|---|---|---|
| code | 43.7 (1.72 tok/round) | 47.5 (2.29) | 50.2 |
| essay | 40.0 (1.58) | 38.2 (1.86) | 40.0 |
| facts | 41.5 (1.63) | 40.2 (1.94) | 42.8-43.9 |

Every greedy speculative run so far is token-identical to the plain run (24 of 24 in these tables).

#### Results of the old (wall-clock) gate, superseded — single runs, not reproducible; see "Results, deterministic gate" [measured]

`tools/spec_bench.sh {ud|ad} {greedy|t1}`; tok/s over the generated tokens (prefill excluded); tok/round = committed
tokens per verify round; `off` = plain decode steps through the same object (GPU argmax / GPU sampler).
T=1: temperature 1, top-k 0, top-p 1, seed 1 (as ninfer-all); speculative and plain runs follow different random
paths, so the T=1 rows compare different texts of the same distribution.

| file | mode | prompt | off | 1 draft | 2 drafts | 3 drafts | **auto** | auto vs off |
|---|---|---|---|---|---|---|---|---|
| UD | greedy | code | 37.44 | 45.66 (1.80) | 47.18 (2.29) | 45.91 (2.59) | **51.42** (2.41) | **+37.3 %** |
| UD | greedy | essay | 37.46 | 38.49 (1.51) | 37.56 (1.82) | 33.86 (1.90) | **42.94** (2.25) | +14.6 % |
| UD | greedy | facts | 37.46 | 42.12 (1.65) | 41.05 (1.98) | 38.97 (2.19) | **45.05** (2.17) | +20.3 % |
| UD | T=1 | code | 37.16 | 43.80 (1.74) | 43.19 (2.12) | 41.55 (2.35) | **50.42** (2.51) | +35.7 % |
| UD | T=1 | essay | 37.14 | 37.16 (1.48) | 34.74 (1.71) | 32.84 (1.87) | **39.69** (1.84) | +6.9 % |
| UD | T=1 | facts | 37.18 | 38.63 (1.53) | 38.57 (1.88) | 35.12 (2.00) | **43.66** (2.24) | +17.4 % |
| AD | greedy | code | 36.29 | 43.91 (1.80) | 45.12 (2.25) | 45.21 (2.61) | **51.86** (2.79) | **+42.9 %** |
| AD | greedy | essay | 36.31 | 37.66 (1.54) | 37.07 (1.83) | 33.31 (1.91) | **40.10** (2.11) | +10.4 % |
| AD | greedy | facts | 36.29 | 40.77 (1.66) | 40.57 (2.00) | 38.49 (2.21) | **44.52** (2.34) | +22.7 % |
| AD | T=1 | code | 36.00 | 40.79 (1.70) | 45.46 (2.29) | 46.80 (2.72) | **45.46** (2.38) | +26.3 % |
| AD | T=1 | essay | 35.97 | 37.38 (1.55) | 37.48 (1.88) | 31.96 (1.87) | **37.07** (1.84) | +3.1 % |
| AD | T=1 | facts | 35.99 | 36.27 (1.51) | 38.24 (1.92) | 36.83 (2.15) | **39.10** (1.92) | +8.6 % |

Reference points: ninfer-all on this board, code greedy 33.6 -> 45.7 (+36 %) [PROFILE.md]. The existing `orinfer
gen` path: greedy 37.5 (UD) / 36.3 (AD) tok/s; at T=1 top-k 0 its CPU sampler (full-vocab logits copy + host
softmax/sort) gives 11.5-11.7 tok/s, so `off` at T=1 (GPU sampler, 26.9 ms/step) is also the faster plain path.

Per-round budget (UD, code, greedy, auto) [measured]: draft graph 4.2 ms (3 layers ~1.9 ms, 4-bit head 1.5 ms, Markov
candidates/steps ~0.6 ms); verify 35.5 / 43.8 / 51.5 ms for 1 / 2 / 3 drafts; host time inside the launch calls
0.03 ms (draft) + 0.03 ms (verify, split launch); plain step inside auto 26.7 ms (= `off`, the feature taps cost
nothing measurable). Why auto beats every fixed width: the gate drafts once (k = 3 positions) and then verifies only
the prefix the confidences support (widths used on UD code: 48 x 1, 25 x 2, 33 x 3 drafts).

Gate behaviour on prose (UD essay greedy, auto): 72 rounds, 94 plain steps, 55 drafts discarded (drafted, then the
gate chose a plain step: 55 x 4.2 ms = 0.23 s of 6.0 s, ~4 %). Every auto cell is above `off` (min +3.1 %, AD essay
T=1). The 1 % prose budget is therefore not consumed; the worst fixed setting (3 drafts on essay) would lose 10-11 %.

#### Greedy identity runs [measured]

`seval` compares every speculative greedy run token for token with the plain (`off`) run of the same prompt:
- bench matrix above, 256 tokens: UD 12 / 12, AD 12 / 12 identical;
- 64 and 512 tokens, configs auto / 1 / 3, three prompts: UD 9 / 9 + 9 / 9, AD 9 / 9 + 9 / 9;
- effort 0.9 (long thinking), 256 tokens, auto / 2: UD 6 / 6, AD 6 / 6.
Total 72 speculative runs, 0 mismatches (plus every earlier tuning run). `vtest` (bit-for-bit logits of verify rows
vs decode steps): 0 differing rows on both files at depths 40-1,300 after every kernel change.

#### Sampling correctness (T > 0) [measured, `orinfer M stest`, UD]

Prompt (raw, broad next-token distribution): "Once upon a time, in a small village by the sea, there lived a".
(1) kernel level: one real verify call; 200,000 accept/residual draws for row 0 with a fixed draft distribution q;
Pearson chi-square goodness of fit of the emitted token against the target p (bins with expected count >= 5, rest
pooled). (2) end to end: generate 6 tokens from the same state with plain steps and with speculative rounds of 3
drafts, N seeds each; two-sample chi-square homogeneity per position and on the pair (position 0, 1).

| setting | (1) q | acceptance | (1) GOF | (2) N per side | (2) per-position p-values | pair |
|---|---|---|---|---|---|---|
| T 1, top-k 0, top-p 1 | uniform over top-64 of p (`--qflat`, forces rejections) | 0.189 (expected 0.188) | chi2 222.5, df 235, p 0.71 | 2,000 | 0.78 0.74 0.64 0.91 0.31 0.81 | p 0.99 |
| T 0.8, top-k 40, top-p 0.95 | the drafter's own q | 0.150 (expected 0.149) | chi2 2.6, df 3, p 0.47 | 1,000 | 0.71 0.93 0.87 0.48 0.94 0.74 | p 0.55 |

No test rejects at 5 %. Power note: (2) detects only gross errors (a per-position total-variation difference of a few
percent); (1) is the sharp test of the accept/residual kernel (236 bins, 200k draws). A chat-formatted prompt was
first tried and is useless for this (the thinking preamble is near-deterministic: 1-4 bins).

#### Regression checks [measured]

- `tools/check.sh` (AD) and `FILE=ud tools/check.sh` with the spec binary (output dirs redirected under
  /data/orinfer-spec-ref/check): every printed number identical to the scratch runs
  (`orinfer-scratch-ref/tmp/r6_check_{ad,ud}.log`), e.g. S2 KLD 1.732e-03 / 1.845e-03, NLL rel +0.244 % / +0.038 %.
- `tools/bench_all.sh` (spec binary): UD tg128 37.74, pp256/1024/2048 581.0 / 861.1 / 920.5; AD tg128 36.54,
  604.2 / 891.7 / 952.9 (scratch today: UD 37.71, 581 / 863 / 921; AD 36.44, 604 / 892 / 952). The decode and chunk
  graphs are unchanged when the hooks are empty (same node count, 530 kernels per token).
- UD pp1024 interleaved A/B under one hold (scratch binary, spec binary, x2): 861.7 / 860.6 / 862.0 / 860.2 tok/s,
  i.e. the spec binary is 0.17 % slower, consistently. The chunk graph is the same by construction (the hook is only
  tested while capturing); cause not identified (candidates: device buffer placement, module size). Not chased.

#### Why 5 verify rows cost 75 ms vs 51 ms for 4 [inferred, not measured]

The row-count templates exist for NR = 2, 4 and 8 (`with_nr`): R = 5..8 all run the NR = 8 kernels (8-row tiles and
accumulators, lower occupancy), and R = 5 pays nearly the full 8-row price (75 -> 102 ms for 5 -> 8 rows is ~9 ms per
row, the same slope as 2 -> 4; the jump at 4 -> 5 is the kernel switch). An NR = 6 variant would fix it; unused while
the gate drafts at most 3.

#### Not checked / open

- Not wired into the HTTP server (by design); multi-turn use (`sp.prefill` with pos0 > 0) is implemented but only
  exercised through single-prompt runs.
- Contexts longer than the feature ring (2,048 positions) and the drafter's context cache (`Spec(.., ctx)`, 4,096 in
  the test modes): proposals would degrade, correctness would not (verification is unconditional). Server must
  construct `Spec` with its own ctx. Speed at depth 8k with speculation not measured.
- `stest` ran on UD only; AD shares every sampling kernel (inferred to behave the same).
- T > 0 speed measured only at T 1 / top-k 0 / top-p 1.
- AGENTS.md (outside the repo) still says DSpark does not pay off on Orin; with this engine it does (table above).

#### Engine-level interface for the resident server (`engine/spec.cuh`)

```cpp
Engine eng(model_gguf, ctx, false);
eng.alloc_prefill(ink::PF_TMAX, 1, false); eng.reset(); eng.capture();      // as today
Spec sp(eng, "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf", ctx, model_gguf);  // once: drafter (~0.5 GB + 4-bit head
                                                                             // copy 0.26 GB), feature ring 75 MB, graphs
sp.calibrate();                       // optional: measures plain / verify / draft costs for the gate (~1.5 s, resets state)
// per request (or per turn: positions continue, sp.prefill(toks, n, pos0) with pos0 = current position)
eng.reset(); sp.reset_gate(); sp.seed(seed);
sp.prefill(toks.data(), n, 0);        // instead of eng.prefill(): same chunk graphs + feature taps, drafter context fed
SpecCfg c;                            // c.mode = SPEC_OFF | SPEC_FIXED | SPEC_AUTO (default); c.k = max drafts (3)
c.temp = 0;                           // or temp > 0 with top_k / top_p (GPU sampler, see spec_sample.cuh)
int pos = n, tok = sp.first_token(c); // greedy argmax or a sample of the prompt's last logits
SpecStats st;
sp.generate(tok, pos, max_new, c, [&](int t) { stream(t); return !is_eog(t); }, st);
// on return: every emitted token has been fed except the last pending one (`tok`), pos = next position
```
- Reproducibility: call `sp.reset_gate()` and `sp.seed(seed)` per request (both before `sp.prefill`); then the same
  prompt + seed + config gives the same tokens on every run and server start. Pass the weights path as the 4th
  constructor argument (`Spec(eng, drafter, ctx, model_path)`) so the gate uses that file's cost table.
- `emit` is called once per committed token, in order, as soon as a round commits (a round commits 1..k+1 tokens);
  returning false stops after that token.
- SPEC_OFF runs plain decode steps (the decode graph with feature taps), so the same object serves both modes; greedy
  output is identical in all modes. Temperature > 0: plain and speculative modes sample from the same distribution
  (`smp::k_dist`), speculative rounds use lossless accept/residual sampling (`smp::k_accept`).
- Positions/conv/KV state are the Engine's; `Spec` keeps `inj_upto` (drafter context) in step with `prefill` /
  `generate`. A server that changes the position by other means must call `sp.reset_gate()` (re-injects lazily only
  from the ring: keep jumps within 2,048 positions or re-prefill through `sp.prefill`).
- CLI: `orinfer M sgen -p TEXT [--spec auto|off|N] [--temp ..]`, `seval` (eval table; `--reps N --seeds S`,
  reproducibility check), `vtest`, `stest`, `scal` (cost table), `bench --vrows 1,2,4 [--text f.i32]`.

#### Touched existing files (for the merge onto `main`)

- `engine/orinfer.cu`: includes (`spec_rows.cuh`, `drafter.cuh`, `spec_sample.cuh`, `<functional>`, `<random>`); two
  `std::function` members on `Engine` (`tok_hook`, `chunk_hook`) and four one-line hook calls (after `k_glue_a` and
  `k_glue_final` in `enqueue_token`, after `k_pf_glue_a` and `k_pf_final` in `enqueue_chunk`); `#include "spec.cuh"`
  before the anonymous namespace closes; six mode dispatch lines in `main` (`vtest`, `sgen`, `stest`, `seval`,
  `scal`, `bench --vrows`). Empty hooks = the decode and chunk graphs are exactly as before.
- `tools/prof_budget.py`: optional `--marker` argument.
- New tools: `tools/{bench_vrows,prof_rows,prof_vrows,spec_bench,spec_gate}.sh`, `tools/{prof_sum,prof_seq}.py`.
- `kernels.cuh`, `prefill.cuh`, `mv.cuh`, `model.*`, `frontend.*`: untouched.


# Prefill tuning (branch `prefill`, worktree `/data/orinfer-prefill`)

Started 2026-11-26 from `main` 1bfd432. Tags: **[M]** measured on this box on this branch, **[I]** inferred.
Profiles, sweeps and scratch files: `/data/orinfer-prefill-ref/` (`prof/`, `sweep_*.log`, `text.i32` = the
16,397 ids of `orinfer-ref/text.ids` as int32; `text.ids` is a whitespace text file, `read_i32` cannot read it).

## How to measure (all new tools, all under `gpu-run`)

    /data/locks/gpu-run bench tools/prof_pp.sh ud TAG [rand|text] ["39 256 1024 2048"]   # nsys, one capture per size
    python3 tools/pp_budget.py /data/orinfer-prefill-ref/prof/TAG_ud_text_256.sqlite 256 [--kernels]  # (after nsys export)
    /data/locks/gpu-run bench tools/pp_sweep.sh ud 39,256,1024,2048 "ENV=a;ENV=b"   # one process per setting, rand + text
    tools/pf_bitcmp.sh {ud|ad} build_base/orinfer build/orinfer   # chunk-path logits bit-identity (S1 forced, S2 700 in 300s)
    ORINFER_PF_EAGER=1 ORINFER_PF_STATS=1 orinfer M bench --pp N --chunk N     # distinct experts per visit (diagnostic)

`bench --pp 39,256,...` (comma list) runs every size in one process (chunk = size), one warm-up + `--reps` timed.

## Interim report (budget before the big changes, and the plan)

### Random ids are not the worst case for expert spread [M]

`ORINFER_PF_STATS`, distinct experts summed over the 48 visits of one chunk (UD file; 128 × 48 = 6,144 max):

| Chunk | random ids | real text (`text.i32` from its start) |
|---|---|---|
| 39 | 2,282 (47.5 per visit) | 2,678 (55.8) |
| 256 | 3,219 (67.1) | 4,704 (98.0) |
| 1,024 | 3,761 (78.4) | 5,479 (114.1) |
| 2,048 | 4,052 (84.4) | 5,864 (122.2) |

Random token ids route into a narrower set of experts than text does, so text is the slower case at every length
(baseline pp39 156 vs 176 tok/s, pp256 487 vs 575). The "~117 experts per visit at 39 tokens" of the earlier
STATUS was inferred from independent uniform picks and is wrong by 2×. Tables below therefore give both.

### Baseline budget (main 1bfd432 = this branch's start; UD file; nsys `--cuda-graph-trace=node`, one chunk)

ms per chunk, random / text. Expert bytes = distinct experts × 4.48 MB (NVFP4 gate_up 2.99 + down 1.49); FLOP
per token: experts 6.11 G, attention-input projections 1.87 G, o-proj 0.68 G, controllers 0.11 G.

| Class | T=39 | T=256 | T=1024 | T=2048 |
|---|---|---|---|---|
| **wall** | 222 / 250 | 445 / 525 | 1191 / 1256 | 2237 / 2282 |
| experts gate_up | 112 / 131 | 205 / 260 | 463 / 505 | 806 / 839 |
| experts down | 56 / 65 | 102 / 128 | 226 / 246 | 388 / 406 |
| experts, effective | 61 / 61 GB/s | 47 / 54 GB/s | 9.0 / 8.3 TFLOP/s | 10.4 / 10.0 TFLOP/s |
| dense attn-in (concat segments) | 17.6 (56 GB/s) | 38.5 | 144 | 290 (13.2 TFLOP/s) |
| o-proj | 5.5 | 13.7 | 50 | 99 (14 TFLOP/s) |
| controller GEMMs | 9.8 | 12.8 | 25 | 48 |
| attention | 2.1 | 10.3 | 62 | 163 |
| glue (glue_a, glue_c, ctrl, router, group, combine, qkv, ring, final) | 14 | 58 | 217 | 438 |
| head (1 row, `k_rows` Q6_K) | 2.1 | 2.1 | 2.1 | 2.1 |

Findings [M unless marked]:
1. **Expert GEMMs were not memory-bound at any length**: 47–61 GB/s at 39–256 tokens against 177. The weight-tile
   dequant was issue-bound on int→float conversions: SASS of `k_gemm<NVFP4>` has one `I2F.U8` per weight
   (the conversion pipe does 16/clk/SM, 1/8 of FP32), `k_gemm<Q8_0>` 0.75 per weight. At T=39 the 64-token tile is
   also >90 % padding (5.6 tokens per job on text), so the tensor-core work is that of a 64-token GEMM anyway.
2. At 1,024–2,048 tokens every GEMM runs at 9–14 TFLOP/s (≈ 25–33 % of the ~42 TFLOP/s f16 tensor peak [I, spec]).
3. Single-block GEMMs: every weight with ≤ 128 rows (BF16 sink/conv projections, the 64-row controller down
   projections) is one block streaming its whole K: 160 launches × 69 µs = 11 ms per chunk at T=39 (5 %).
4. `k_pf_group` is one 128-thread block scanning all 8T ids twice: 0.95 ms per visit at T=2048 (46 ms, 2 %).
5. Router: 4 tokens per block, each block streams the whole 1.2 MB router: 71 ms at T=2048, 10 ms at 256.
6. The glue kernels at T=2048 move f32 [T][2304] arrays through DRAM: `k_pf_ctrl` 1.46 ms per visit against
   ~1.36 ms of DRAM traffic at 177 GB/s, `k_pf_combine` 0.89 vs ~0.96, `glue_a`/`glue_c` within ~1.7× [I, byte
   counts from the kernels' loads and stores]. Little to gain there without changing intermediate precision.
7. Floors [I]: memory-bound chunk = (expert bytes + 1.85 GB dense) / 177 GB/s = 78 ms at T=39 text (68 random),
   130 ms at T=256 text. Compute-bound T=2048 ≈ 9.4 GFLOP/token × 2048 / 42.5 TFLOP/s = 0.45 s (tensor peak; a
   mma.sync kernel with on-the-fly dequant will not reach it).

### Plan, in order of measured payoff

1. Conversion-free f16 dequant of the weight tiles (done, below).
2. Token tile matched to the tokens per job / chunk length (16 / 32 / 64 / 128), so small chunks stop paying for
   64-token tensor-core tiles and large ones dequantize each weight tile half as often.
3. Run the independent small GEMMs (attention-input segments, the 3 controllers) concurrently as graph branches.
4. Parallel `k_pf_group`; register-tiled router.
5. Then re-profile: GEMM efficiency at large T (pipeline depth, cp.async), attention at large T, chunk-size policy.

## Result (final binary, exclusive lock, MAXN; `tools/pp_final.sh`, logs `/data/orinfer-prefill-ref/final_*.log`) [M]

tok/s, one chunk of N tokens (256 @ 8192: 256 tokens after an 8,192-token context). `main` = `build_base/orinfer`
(main 1bfd432) measured in the same session; random ids as in the earlier tables, text = `text.i32` from its start.

| Test | UD main | UD prefill | | AD main | AD prefill | |
|---|---|---|---|---|---|---|
| pp39 random | 178 | **266** | +49 % | 186 | **218** | +17 % |
| pp256 random | 580 | **685** | +18 % | 603 | **628** | +4 % |
| pp1024 random | 863 | **1001** | +16 % | 893 | **960** | +7 % |
| pp2048 random | 921 | **1060** | +15 % | 952 | **1024** | +8 % |
| pp256 @ 8192 random | 571 | **657** | +15 % | 593 | **608** | +3 % |
| pp39 text | 158 | **248** | +57 % | 166 | **203** | +22 % |
| pp256 text | 490 | **613** | +25 % | 512 | **557** | +9 % |
| pp1024 text | 820 | **954** | +16 % | 850 | **913** | +7 % |
| pp2048 text | 899 | **1039** | +16 % | 930 | **1000** | +8 % |
| pp256 @ 8192 text | 451 | **564** | +25 % | 470 | **517** | +10 % |

AD gains less at 256 tokens because its gate_up is Q4_K, whose 32-token tile is the slowest of the formats
(128 registers). Time to first token for a 39-token turn: 247 → 157 ms (text, UD); a 2,048-token paste 2.28 → 1.97 s. Decode unchanged [M, `bench_all.sh dec`]: UD 37.76 tok/s (34.36 @ 8192), AD 36.52 (33.34 @ 8192).

### Budget after (UD, nsys, ms per chunk, random / text; `prof/s4_ud_*`)

| Class | T=39 | T=256 | T=1024 | T=2048 |
|---|---|---|---|---|
| **wall** | 150 / 160 | 379 / 423 | 1055 / 1107 | 1983 / 2028 |
| experts gate_up + down | 105 / 116 | 260 / 304 | 585 / 638 | 1021 / 1063 |
| experts, effective | 97 / 104 GB/s | 55 / 69 GB/s | 10.7 / 9.8 TFLOP/s | 12.3 / 11.8 TFLOP/s |
| dense attn-in (segments overlap on side streams) | 26* | 41 | 140 | 272 (14 TFLOP/s) |
| o-proj | 6.2 | 12.2 | 45 | 89 |
| controller GEMMs | 8.1 | 13.8 | 25 | 54 |
| attention | 2.1 | 10.3 | 62 | 163 |
| glue | 10.5 | 50.6 | 195 | 381 |
| head (1 row) | 2.1 | 2.1 | 2.1 | 2.1 |

\* kernel time summed; with the side streams the attention-input segments run concurrently (busy 171 ms > wall 160 ms
at T=39).

### What each change bought [M]

1. **Conversion-free f16 tile dequant** (8542f74): +23 / +18 / +13 / +12 % at 39 / 256 / 1024 / 2048 (random).
   Bit-identical tiles (above).
2. **Token tile as a template (16 / 32 / 64 / 128) with a per-length policy** (38f489b, policy 3ff5d0d; sweeps
   `sweep_bnx.log`, `sweep_mid.log`, `sweep_pol.log`). The expert job size follows the tile. At 39 tokens the
   16-token tile takes the expert GEMMs from 104 + 50 ms to 80 + 38 ms (text); at ≥ 320 tokens 64 stays best (a
   smaller tile splits an expert's tokens into more jobs, and each job re-reads and re-dequantizes the expert).
   Policy: dense GEMMs 16 below 64 tokens else 64; experts 16 up to 160 tokens, 32 up to 320, else 64.
3. **Parallel `k_pf_group`** (1,024 threads, `__match_any_sync` ranks, per-expert scan; same perm/jobs as before):
   0.95 → 0.07 ms per visit at T=2048 (46 → 3.5 ms per chunk), 108 → 28 µs at 256.
4. **Router as two kernels** (8 tokens × 16 experts register tiles + top-k; same per-dot arithmetic): 4.9 → 1.7,
   10.4 → 7.6, 71 → 66 ms per chunk at 39 / 256 / 2048.
5. **Concurrent small GEMMs** (attention-input segments of other formats and the 3 controllers' GEMMs on side streams,
   joined by events, captured as graph branches; launch order and arithmetic unchanged). A/B with `ORINFER_PF_NOCONC=1` (`sweep_ab.log`):
   pp39 153.8 → 146.7 ms random, 164.3 → 157.2 text (−4.5 %); pp256 −1.7 %; pp2048 unchanged. A/B of the router
   (`ORINFER_PF_ROUTER1=1`): −2 % at 39, −0.7 % at 256, −0.2 % at 2048.
6. **Fragment-direct GEMM `k_gemm_fd`** (e1c397b) for Q8_0 / NVFP4 / IQ4_NL / Q5_0 / Q4_K: raw weight bytes
   global → shared by coalesced `cp.async` into a 4-stage ring, each warp dequantizes its mma A fragments from the
   raw bytes into registers (no f16 A tile, no `ldmatrix` of A), 16-token tiles skip inactive columns. It halves the
   L1/shared-memory traffic that limited `k_gemm` (ncu: l1tex 83 % → 32 %), but it is then issue-bound on the
   dequant itself (≈ 4.3 instructions per weight, 51 % issue utilization). Used only for 16-token tiles, where it
   wins by 3–6 %: `ORINFER_PF_FD=0` costs 148.5 vs 146.7 ms random and
   160.6 vs 157.2 ms text at pp39 (−1.2 / −2.1 %), nothing at ≥ 256 where it is not used.
7. **Graph cache** (3ff5d0d): measured per miss capture 2.1 ms + instantiate 6.3 ms. A miss for a chunk length whose
   class (same token tiles, same kernel sequence) already holds 8 graphs, or with the cache full, updates the class's
   oldest executable graph in place (`cudaGraphExecUpdate`, 1.6 ms) instead of instantiating: a never-seen length
   now costs ≈ 3.7 ms instead of ≈ 8.4 ms once its class is warm (24 distinct lengths: 218 → 182 ms of host time,
   `bench --pp` lists print the split). Updated graphs are bit-identical to fresh ones and to eager runs (checked:
   659 tokens as 330 + 329 with a 1-graph cache).
8. `alloc_prefill` now waits for `dalloc`'s memsets (they run on the legacy stream, the chunk kernels on the
   non-blocking `st`). A kernel launched right after a `dalloc` raced with its zeroing (found when a precomputed
   table came out zero); the existing buffers were not observed to be affected, the sync is one-time.

9. **Register allocation of `k_gemm`** (last commit): launch-bound hints change it a lot. With
   `__launch_bounds__(256, 1)` on every tile the Q4_K 64-token tile took 163 registers (1 block/SM) and AD lost 4–5 %
   at 1024–2048; with no hint the 32-token tiles ran 10 % slower at pp256. The 32-token tile now has its own entry
   point (`k_gemm32`, min-blocks 1), the others none. Same code, bit-identical.

### Tried, did not help [M]

- 128-token tiles in `k_gemm`: 172 registers → 1 block/SM; with `__launch_bounds__(256, 2)` still 845 vs 1060 tok/s
  at pp2048 (random). The default 64 stays.
- `k_gemm_fd` with 32/64-token tiles (also with 2 or 3 stages to fit 2 blocks/SM): 962 vs 1060 at pp2048, 677 vs
  708 at pp256.
- 16-token expert jobs beyond ~160 tokens (more jobs per expert: 497 vs 376 ms at pp256 random).
- Precomputed f16 hi/lo split of the relative-bias table for the attention (removes 4,096 conversions per key tile
  per block): 2,010 vs 2,012 ms at pp2048 text, reverted. The attention is bound by its synchronous K/V tile loads
  (ncu: long-scoreboard stalls dominate, 2 blocks × 4 warps per SM, issue 29 %).

### Floors and what is left (inferred from the measurements above unless marked)

- **Short chunks (≤ 256):** the expert GEMMs reach 97–104 GB/s at 39 tokens and 55–69 GB/s at 256 against a
  177 GB/s DRAM ceiling. The memory floor is 78 ms (text) / 68 ms (random) at 39 and 130 ms at 256 (text), against
  160 / 423 ms. What stands between is the dequant instruction stream [M: ncu, 4.3 instructions per weight, issue
  ~50 %] and, at 256, that an expert's ~21 tokens per visit cost a 64-token tensor-core tile in `k_gemm`.
  A ~1.5× step here would need a dequant at ≤ 2 instructions per weight (not possible with f16 operands and these
  formats' scale layouts as far as I can see; int8 tensor cores would need quantized activations, which changes the
  numerics) or a variable-width A-tile kernel.
- **Long chunks (2048):** GEMMs are 1.38 s of 2.03 s at 11.8–14 TFLOP/s, ~30 % of the 42.5 TFLOP/s f16 peak [spec];
  `k_gemm` is bound by L1/shared-memory wavefronts (ncu: l1tex 78 %). Glue 381 ms is mostly DRAM traffic of f32
  [T][2304] intermediates (k_pf_ctrl and k_pf_combine at their DRAM time). Attention 163 ms (8 %).
- Remaining items each < ~4 %: router at 2048 (66 ms), attention pipelining (est. −50 ms at 2048), controller GEMMs.

### Chunk-size policy [M]

Per-chunk time on text (ms; `sweep_pol.log`): 16 → 102, 39 → 157, 128 → 291, 256 → 420, 384 → 545, 512 → 652,
1024 → 1101, 2048 → 2018. Per token it falls monotonically to 0.99 ms at 2048, and the increment per extra token is
0.88–0.90 ms from 512 up. So for long prompts 2048-token chunks plus the remainder are optimal or equal: 2048 + 16
costs 2018 + 102 ms against 2 × ~1108 for an even split; 3072 costs 3119 either way. No change to the splitting
(engine `prefill()` and `serve.cuh` keep `min(rest, PF_TMAX)`). Chunks larger than 2048 were not tried (PF_TMAX also
sizes the decode SWA ring; est. ≤ 3–5 % from the per-token slope).
Distinct lengths: handled by the graph-cache change (item 7). Nothing in the server changes.

### Image rows

Image rows go through the same chunk kernels; only `k_pf_glue_a` differs (it loads the embedding row instead of the
Q8_0 token row and its norm). Measured with `bench --pp N --seq seq.i32 --emb emb.f32` on the vision cases' llama.cpp
embeddings against text of the same length, same chunking (`tools/pf_img_bench.sh ud`, `img_bench.log`) [M]:

| Prompt | positions (image rows) | image | text |
|---|---|---|---|
| two images | 343 (316) | 503.8 ms | 499.6 ms |
| terminal screenshot | 406 (375) | 557.4 ms | 549.9 ms |
| Earth photo | 4,057 (4,032), chunks 2048 + 2009 | 3,974 ms | 3,981 ms |

Within 1.5 %: image chunks behave like text chunks (their expert spread is evidently similar to text's, not to random
ids'). No separate policy needed.

### Correctness [M]

Every change was checked bit-identical to `main` with `tools/pf_bitcmp.sh` (S1 forced logits through one chunk and
S2's first 700 tokens in chunks of 300; UD after every step, AD after the dequant and the fragment-direct steps).
Final binary (`tools/pf_check.sh`, `tools/check.sh` with `O=/data/orinfer-prefill-ref/check/dec_*`):

| Check | UD | AD | (main / earlier STATUS) |
|---|---|---|---|
| S1 forced, chunk path, per visit vs FP64 | **8.462e-04** | **5.530e-04** | UD 8.5e-4 (bar: not worse) |
| S1 forced, chunk path, per visit vs llama.cpp | 1.339e-02 | 2.123e-02 | |
| S1 forced chunk logits vs llama.cpp | KLD 4.06e-4, top-1 13/13 | KLD 4.65e-4, top-1 13/13 | |
| S2 1,100 tokens, chunks of 512 | KLD 1.500e-3, top-1 99.18 %, NLL +0.237 %, greedy 8/8 | KLD 1.251e-3, top-1 99.00 %, NLL +0.155 %, greedy 8/8 | identical to STATUS |
| S5 3,000 tokens, chunks of 512 | KLD 1.613e-3, NLL −0.180 %, **top-1 98.57 %** | KLD 1.491e-3, NLL +0.119 %, **top-1 98.47 %** | identical (AD: the known miss, unchanged) |
| `tools/check.sh` (decode path) | S1 1.966e-2 / 2.513e-2 FP64; S2 KLD 1.845e-3, top-1 98.73 %, 8/8 | S1 2.029e-2 / 1.282e-2; S2 KLD 1.732e-3, top-1 99.09 %, 8/8 | identical |
| Vision hook (5 cases, llama.cpp's embeddings, prefill 2048) | logits bit-identical to main in all 5 | bit-identical in all 5 | greedy vs llama.cpp as on main (UD 64/38/64/64/29, AD 64/64/64/64/24) |
| Decode `bench_all.sh dec` | 37.76 tok/s, 34.36 @ 8192 | 36.52, 33.34 @ 8192 | 37.7 / 36.4 |

The accumulation order is unchanged everywhere (same mma sequence per output, same f32 sums), so no before/after of
numerics is needed beyond the bit-identity. The final checks above ran on the binary one commit before the last (item 9); that change only alters register
allocation and was re-checked bit-identical on both files with `pf_bitcmp.sh`. The budget-after table is from the
same earlier binary (its pp256 is 1.5 % slower than the final table).

### Not checked

- The server (`serve/`) and its tests were not run on this branch; the server path calls the same `prefill()`.
- AD-file budget (nsys) after the changes; only its timings and correctness.
- `ORINFER_PF_EAGER` and few-row (≤ 8) paths are unchanged code; the few-row path now uses the parallel group kernel
  (same job list, checked only through S1's 13-token chunk, which is not a few-row call).

### Files touched

- `engine/prefill.cuh`: dequant helpers (`u8x4_h`, `s8x4_h`, `fp4x4_h`) and the Q8_0 / Q5_0 / NVFP4 / IQ4_NL stores;
  `k_gemm` templated on the token tile (body `gemm_body`, entry points `k_gemm` / `k_gemm32`); `k_gemm_fd` (new) with `FD<>` traits; `Pre::rp`; `k_pf_router_p` +
  `k_pf_topk` (new; `k_pf_router` kept for A/B); `k_pf_group` rewritten (takes the job size).
- `engine/orinfer.cu` (chunk path only): `alloc_prefill` (`rp`, side streams, final sync), `gemm` / `gemm_fd` /
  `bn_dense` / `bn_exp`, `run_chunk` graph cache, `enqueue_chunk` (side streams, router, group job size),
  `count_experts` diagnostic, `bench --pp` comma lists and `--seq/--emb`. Decode and few-row code untouched.
- New tools: `prof_pp.sh`, `pp_budget.py`, `pp_sweep.sh`, `pp_quick.sh`, `pp_final.sh`, `pf_bitcmp.sh`, `pf_check.sh`,
  `pf_img_bench.sh`. Not touched: `serve.cuh`, `kernels.cuh`, `mv.cuh`, `model.*`, the decode and few-row kernels.
- Switches: `ORINFER_PF_BN`, `ORINFER_PF_BNX` (tiles), `ORINFER_PF_FD` (0 off, 1 all tiles, 4 = 16 only, default),
  `ORINFER_PF_NOCONC`, `ORINFER_PF_ROUTER1`, `ORINFER_PF_NOGUPD`, `ORINFER_PF_GCACHE`, `ORINFER_PF_STATS`.

# Handover: branch `vision` (image input)

The text below is the vision branch's status as handed over. Its numbers were measured on that branch with the
AD file (**[B]**). Re-verification on `main`, on both files, is in "Verified on `main`" above. Its subsection
"For the serve merge" is done: see "Images through the server" above.

## Vision (image input)

Tags: **[M]** measured on this box, **[I]** inferred. Reference files: `/data/orinfer-vision-ref/`
(test images in `img/`, reference runs in `verify/`, `server/`, `chat_*`, FP64 rows in `nat/`).

### How to run

    M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
    # one image (or several: repeat --image; all go before the text, each its own message block)
    ./build/orinfer $M gen --image photo.jpg -p "Describe this image."
    ./build/orinfer $M gen --image a.png --image b.jpg -p "Compare these two images." --n 512
    # cap the image size (tokens); a full-size photo costs ~4,000 tokens otherwise
    ./build/orinfer $M gen --image big.jpg --image-max-tokens 1024 -p "What is in this photo?"
    # chat: --image attaches to the first turn; a line "/image PATH" attaches an image to the next turn
    ./build/orinfer $M chat --image chart.png
    # llama.cpp's own encoder instead of the native one (bit-identical embeddings to llama-server)
    ./build/orinfer $M gen --image photo.jpg -p "..." --vision-encoder mtmd
    # encoder only (no language model load): timing, token count, embeddings dump
    ./build/orinfer $M encode --image photo.jpg --reps 3 [--vision-encoder mtmd] [--out emb.f32]

Each image prints its cost on stderr: `[image F: 3000x3002 px -> 63x64 grid = 4032 tokens, encode 2048 ms]`.
`--mmproj F` overrides the vision weights (default: `mmproj-Inkling-2-Mini-Q8_0.gguf` next to the model).
Formats: whatever stb_image decodes (PNG, JPEG, BMP, GIF, TGA, PSD, HDR, PNM); alpha is dropped.

### What the model sees (= llama.cpp beb9d49 with `--mmproj`)

- **Preprocessing** (llama.cpp `mtmd_image_preprocessor_inkling2v`, ported to `engine/vision.cpp`): no resize
  unless the image padded to the 40-pixel grid exceeds the cap (default 4,096 tokens = 6,553,600 px); then
  `calc_size_preserved_ratio` (aspect kept, floor to the grid) and a Pillow-compatible bicubic downscale
  (transcribed from `img_tool::resize_pillow`). Then pad right/bottom with raw −1, `(x − 127.5) / 127.5`, 20-px
  patches. One image token per 40 × 40 px: 640 × 320 → 128 tokens, 1000 × 600 → 375, 3000 × 3002 → 4,032.
  [M] The engine's resized pixels give llama.cpp bit-identical embeddings (`nat/earth_rs.png`).
- **Cap:** `--image-max-tokens N` = llama-server's `--image-max-tokens N` (same policy). The C++ API also
  takes a per-call cap.
- **Chat format:** every content part is its own message block, as llama-server renders it (template +
  `inkling_split_media` in `common/parsers/inkling.cpp`; the publisher's template emits the same):
  `<|message_user|><|content_image|>[N embedding rows]<|end_message|>` per image, then
  `<|message_user|><|content_text|>TEXT<|end_message|>`, then `<|message_model|>`.
  llama-server leaves that last `<|message_model|>` out of the prompt and the model generates it as its
  first token, so its `prompt_tokens` is ours − 1 and its ids are ours shifted by one [M].
- **Embedding inputs in the language model:** image rows are used raw, **without** `token_embd_norm`
  (`src/models/inkling2.cpp`: "do not normalize raw embeddings input"); positions are consecutive, all
  per-visit KV / conv / loop state is the same as for tokens.

### Design

- **Hook (prefill.cuh, 6 lines):** in the chunk path a token id < 0 means "input embedding row −1−id of
  `Pre::emb`"; `k_pf_glue_a` loads that row instead of the Q8_0 token row + RMSNorm. Everything after the
  embedding is unchanged, so chunking, the few-row path and the decode path work as before.
  `Engine::prefill(..., d_emb)` sets it; `Engine::prefill_seq(mm::Seq)` uploads the rows and calls it.
  Decode never sees images (generated tokens are ids).
- **`engine/mm.h`:** `mm::Seq` = token ids + embedding rows (header-only, no dependencies).
- **`engine/vision.{h,cpp}`:** decode, preprocessing, cap, chat format with image parts, both encoders.
- **`engine/vision_enc.{h,cu}` (native encoder, default):** the inkling2v tower on the GPU from the mmproj
  GGUF: f16 tensor-core GEMMs over the exactly decoded Q8_0 blocks (the prefill GEMM's tiling, with fused
  bias / GELU / layer-scale-residual epilogues), LayerNorm, 2D RoPE, a flash attention for head size 64
  (cp.async double buffering, f32 online softmax), 2 × 2 merge, projector. ~330 MB of weights, scratch
  ~600 MB at 4,096 tokens, grown on first use.
- **mtmd encoder (`--vision-encoder mtmd`):** llama.cpp's libmtmd in-process (unmodified, linked from
  `/data/llama.cpp/build/bin`), handed the tokenizer's vocab-only model.

**Encoder choice (measured):** libmtmd was built first and gives bit-identical embeddings, but it is slow
on big images: 7.08 s for a 4,032-token photo against 4.4 s of language-model prefill for the same
positions. The native tower does it in ~2.0 s and is *more* accurate (below), so it is the default; libmtmd
stays as the exact-parity option.

### Verified against llama.cpp [M]

`tools/vref/vref` (links libllama + libmtmd) dumps llama.cpp's image embeddings, the mixed prompt, greedy
continuation and logits; `tools/vision/verify.sh` runs it, the engine on those embeddings (hook alone) and
the engine end to end; `tools/vision/server_ref.sh` runs llama-server `--mmproj` on the same requests;
`tools/vision/chat_case.sh` the two-turn chat. 64 greedy tokens per case, effort 0.9.

| Case | Image tokens | Prompt | Hook (llama.cpp embeddings): greedy, KLD | E2E mtmd | E2E native | llama-server vs engine (mtmd) |
|---|---|---|---|---|---|---|
| shapes + text, 640×320 PNG | 128 | 154 | 64/64, 4.8e-4 | 64/64 | 64/64 | 53/63 (server vs vref: 53) |
| photo, 640×488 JPEG | 208 | 234 | 64/64, 3.1e-3 | 64/64 | 60/64 | 63/63 |
| terminal screenshot, 1000×600 PNG | 375 | 406 | 64/64, 1.3e-3 | 64/64 | 7/64 | 7/63 (server vs vref: 7) |
| two images (photo + chart) | 316 | 343 | 64/64, 2.3e-3 | 64/64 | 64/64 | 63/63 |
| Earth, 3000×3002 JPEG (resized) | 4,032 | 4,057 | 24/64, 2.0e-3 | 24/64 | 11/64 | 24/63 (server vs vref: 48) |
| chat: chart, then a follow-up | 108 | 136, then 193 | — | both answers whole (47, 51 tokens) | both answers whole | = (context 193 = server 192 + 1) |

- "E2E mtmd" prompts and embeddings are bit-identical to vref's (max |diff| 0). Every divergence seen is a
  near-tie: Earth step 24 llama.cpp log-probs −0.785 / −0.867; terminal step 7 −0.623 / −0.769, where
  llama-server and vref (both llama.cpp, different batching) split the same way. Native Earth step 11:
  llama.cpp −0.898 / −1.174 (its text: "the famous Blue Marble image of Earth" — same content).
- Functional check (effort 0.2, 600 tokens, `demo/`): asked to quote the terminal's error, both encoders
  answer `identifier "tile_k" is undefined`, `engine/vision.cu`, line 212 — exact.
- Logits along the shared prefix (hook): KLD 4.8e-4 … 3.1e-3, top-1 100 % (96 % on Earth's 25 rows), the
  same band as the text path's parity.
- Server divergences vs vref come from llama-server's own numerics (it feeds the last prompt token
  separately), not from the prompt: `prompt_tokens` match (+1) in all cases.

**Native encoder accuracy** (`tools/vision/cmp_emb.py`; FP64 = ninfer-all's `tools/reference/inkling2_vision.py`
over the same mmproj, run read-only):

| Image (tokens) | native vs FP64 | llama.cpp vs FP64 | native vs llama.cpp |
|---|---|---|---|
| shapes (128) | 0.23 % (worst row cos 0.99997) | 3.85 % | 3.85 % |
| terminal (375) | 0.33 % | 4.79 % | 4.81 % |
| Earth at cap 256 (240) | 0.46 % | 5.21 % | 5.23 % |
| Earth at cap 1024 (992) | 0.57 % (cos 0.9992) | 5.59 % (cos 0.884) | 5.58 % |
| Earth (4,032) | — (FP64 too large) | — | 8.66 % |
| photo JPEG (208) | 3.45 %* | 3.95 %* | 3.50 % |

\* the FP64 script decodes JPEG with Pillow, the engine and llama.cpp with stb_image: different pixels.
llama.cpp's error is its q8_1 activation rounding (ninfer-all measured the same 2.7–5 % class). So the native
embeddings differ from llama-server's by 3–9 % relative RMS while being ~10× closer to the exact tower;
greedy text then departs from llama-server's sooner (table above), always at near-ties seen so far.

### Speed [M] (exclusive lock, MAXN)

`tools/vision/bench_vision.sh` (one `gpu-run bench` batch per part; logs `bench_vision.log`, `bench_text.log`).

**Encode** (3 reps, warm; GPU, synchronous, incl. upload/download):

| Image | Tokens | native | mtmd (llama.cpp) | language-model prefill of that prompt (native encode, `gen --n 1`) |
|---|---|---|---|---|
| shapes 640×320 | 128 | **33 ms** | 57 ms (first call 141) | 152 positions in 0.38 s (fixed ~0.2 s overhead dominates) |
| photo 640×488 | 208 | **51 ms** | 97 ms | — |
| terminal 1000×600 | 375 | **90 ms** | 173 ms | 399 positions in 0.65 s = 613 tok/s |
| Earth 3000×3002 | 4,032 | **2.04 s** | 7.08 s | 4,056 positions in 4.40 s = 921 tok/s |
| Earth, `--image-max-tokens 1024` | 992 | **0.28 s** | — | ~1.2 s [I, from pp1024 877 tok/s] |

So the native encoder costs 9–14 % of the language-model prefill for small images and 46 % for a full-size
photo (llama.cpp's would be 160 %). The ViT's full attention over 16,129 patches is quadratic, so the cap is
the lever for big images: 1,024 tokens cut encode 7× and prefill ~4×. Decode after an image is unchanged
(36.2 tok/s on the 600-token demo, 34.0 after the 4,056-position prompt, as for text at that depth).

**Text only, A/B against the pre-vision build (a9ff163) in the same session:**

| Test | vision branch | a9ff163 |
|---|---|---|
| tg128 | 36.97 tok/s | 36.96 tok/s |
| pp256 | 596.2 tok/s | 595.8 tok/s |
| pp2048 | 952.4 tok/s | 957.3 tok/s (−0.5 %, within run-to-run noise seen before) |

`tools/check.sh` (O=/data/orinfer-vision-ref/check): S1 forced 2.029e-2 vs llama.cpp / 1.282e-2 vs FP64,
S2 KLD 1.732e-3, top-1 99.09 %, NLL +0.244 %, S3 greedy 8/8 — identical to the numbers below. Chunk path
S2 (1,100 tokens, chunks of 512): KLD 1.251e-3, top-1 99.00 %, NLL +0.155 %, greedy 8/8 — identical.

### Missing / next

- ~~No per-image cache~~: done on `main` in the server engine (embedding cache keyed by image hash; see the top).
- The encoder is not CUDA-graph captured and not overlapped with prefill (encode, then prefill, serially).
  Overlapping the encode of image k+1 with the prefill of earlier positions is possible [I], not done.
- Native attention is a straightforward FA2 (64 × 64 tiles, 4 warps); not profiled for its share of the
  2.04 s. The FP64 check stops at 992 tokens (numpy memory); at 4,032 only the llama.cpp comparison exists.
- `--raw` does not take images; no WebP (stb_image has none; llama.cpp needs ffmpeg for it).
- ~~`tools/check.sh` calls bare `flock`~~: on `main` it uses `gpu-run model` (scratch's version).

### For the serve merge

The server can call these directly (all in the `orinfer` binary today; `Engine` is in `engine/orinfer.cu`):

    #include "vision.h"   // vis::, pulls in mm.h
    vis::Options o;  o.max_tokens = 0;               // 0 = 4096; o.backend = vis::Backend::MTMD for parity
    vis::init(mmproj_path, o);                         // once, after fe::init(model)
    vis::Image img; std::string err;
    vis::encode_bytes(data, n, img, &err, /*per-call cap*/ 0);   // "these image bytes -> img.rows positions"
    // img.rows, img.grid_x/grid_y, img.src_w/src_h, img.encode_ms, img.emb ([rows][2304] f32, host)
    vis::tokens_for_size(w, h, cap);                   // cost of an image without encoding it
    mm::Seq q;                                         // a mixed prompt
    vis::append_user_turn(q, {{"", &img}, {"What is this?", nullptr}}, first_turn, system, effort, prefix_tok);
    eng.prefill_seq(q, pos, std::min(q.size(), ink::PF_TMAX), nullptr);   // instead of eng.prefill(toks, ...)
    pos += q.size();  // then the decode loop exactly as for text (s.pred / step())

- `vis::Part{text, image}`: an OpenAI `content` array maps 1:1 (`image_url` → decode the data URL or fetch,
  then `encode_bytes`; `text` → text part), in the request's order.
- `prefix_tok`: the previous turn's end-of-generation token when continuing a conversation in place (what
  `chat` does), −1 otherwise. A server that re-renders the whole history each request can build one
  `mm::Seq` from the messages: system/effort first, then per message its blocks; image rows must be
  re-encoded or cached by the caller (embeddings are deterministic for the same bytes and cap).
- `mm::Seq` can also be built by hand: `add_tokens(ids)`, `add_embeddings(rows, n)`.
- Not thread-safe: one encode at a time, on the caller's thread; the encode is synchronous on its own stream.


# Handover: branch `scratch` (engine), leg 6

The text below is the scratch track's status as handed over (2026-11-26, leg 6), lightly edited. Its numbers were
measured on `scratch` (**[B]**). The leg-6 work was:
1. the second weights file `Inkling-2-Mini-UD-IQ4_XS.gguf` (NVFP4 experts) in decode, few-row and prefill, verified
   against llama.cpp and the FP64 reference;
2. prefill chunks and few-row calls as cached CUDA graphs, with the position read from device memory; few-row
   calls (≤ 8 rows) use the decode arithmetic, q8_1 activations and dp4a;
3. prefill tuning: **not started**.

## Shared-machine rules (changed this leg)

Every run that loads a model goes through `/data/locks/gpu-run` (see `/data/locks/README.txt`, UPDATE 2):
- `gpu-run bench <cmd>`: timings you report (exclusive, taken **before** the model loads);
- `gpu-run model <cmd>`: correctness runs, servers;
- `gpu-run build <cmd>`: builds (`make -j6`).

**Do not use `bench --lock`** (it loads, then waits for the lock with 16 GB resident). Batch timings into one
script under a single `gpu-run bench`:

    /data/locks/gpu-run bench tools/bench_all.sh {ad|ud} {dec|pp|rows} [binary]

`tools/check.sh` already uses `gpu-run model`.

## How to run it by hand

Build on the Jetson: `cd /data/orinfer-scratch && /data/locks/gpu-run build make -j6`.
`build/orinfer` links libllama from `/data/llama.cpp/build/bin` for the tokenizer only.
Either weights file works with every command. The loader prints the formats it found.

    M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf        # Q4_K / Q5_0 experts (re-quantized from the release)
    M=/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf      # the publisher's NVFP4 experts, bit-exact
    G="/data/locks/gpu-run model"
    $G ./build/orinfer $M gen -p "Give three tips for writing clear technical documentation."
    $G ./build/orinfer $M gen -p "Write a haiku about Jetson." --temp 0.8 --top-k 40 --top-p 0.95 --seed 7
    $G ./build/orinfer $M chat --effort 0.2
    $G ./build/orinfer $M gen --raw --prompt-file prompt.txt --n 64 --ids

Options:
- `--n` max new tokens (default 1024);
- `--ctx` (default 8192);
- `--effort` the template's thinking effort (default 0.9);
- `--system TEXT`.

The model streams `<|content_thinking|>…`, then `<|message_model|><|content_text|>answer`.

Other modes:
- `run --tokens f.i32 [--n N] [--prefill C] [--gen G] [--logits out] [--dump dir] [--force lldumpdir]`.
  - Without `--logits`, the chunk path computes only the last row's final norm. A `--dump` of the last visit
    then holds only that row; compare dumps from runs with `--logits`.
- `bench --tg 128 [--depth D]`, `bench --pp N --chunk C [--depth D]`, `bench --rows R [--depth 256] [--eager]`.

Environment switches for A/B tests:
- `ORINFER_PF_EAGER=1`: chunk path without graphs;
- `ORINFER_FEW_F16=1`: the earlier f16 skinny few-row kernels;
- `ORINFER_GU_MINB=1|2|3`: register cap of the decode gate_up kernel (default 2);
- `ORINFER_SIMT_ATTN=1`: SIMT chunk attention.

## What exists

| Path | What |
|---|---|
| `engine/mv.cuh` | Weight formats. Each has a dp4a `dot` against q8_1 activations and a `deq32` dequantizer (32 floats, for the f16 prefill GEMMs). Formats: Q8_0, Q4_K, Q5_0 (as before) and NVFP4, Q5_K, Q6_K, IQ4_XS, IQ4_NL, BF16 (new). The tile core (`tile_load` / `tile_dot` / `tile_dotf`) is unchanged. |
| `engine/gguf.h`, `engine/model.{h,cu}` | GGUF reader. Per-tensor device format (`WQ`: format + 4 plane pointers + per-expert scale). One generic relayout kernel moves blocks into planes and never re-quantizes. F32 tensors whose values are exactly bf16 (the loop controllers of the UD file) are stored as BF16; the loader checks every value and refuses otherwise. |
| `engine/kernels.cuh` | Decode kernels. The attention input projection runs as per-format row segments (`k_mv_seg<SET>`, compiled per format set). Head, controllers and experts are templated on the format. Experts apply the per-expert NVFP4 scale in the epilogue. |
| `engine/prefill.cuh` | Chunk path: f16 tensor-core GEMMs over any format (`GW` → `deq32`), attention, glue. Position comes from `*P.dpos` (= `s.pos`); `k_advance` moves it at the end of a chunk. Few-row kernels `k_q8rows` + `k_rows<F,K,RPW,NW,NR>`. |
| `engine/orinfer.cu` | Engine, decode graph, chunk graphs (`run_chunk`, cache keyed by (T, logit rows), ≤ 48 graphs), `rows_call(R)`, `prefill()`, CLI, benches. |
| `tools/check.sh` | Correctness regression. `FILE=ud` selects the UD file and its references; `BIN=` selects the binary. |
| `tools/bench_all.sh`, `tools/prof_dec.sh` | Batched timings and nsys decode budget. Run them under one `gpu-run bench`. |
| `tools/bytes_per_token.py` | Decode weight bytes per token from the GGUF types. |
| `tools/ref/inkling2_ref.py` | FP64 reference. It now applies the per-expert `ffn_*_exps.scale` tensors (gguf-py dequantizes NVFP4 / Q5_K / Q6_K / IQ4 itself). |

## The UD-IQ4_XS file

Formats by role, as the loader reports them:
- experts: NVFP4 + per-expert F32 scale in layers 0–19;
- gate_up: Q5_K (layers 20, 21), Q4_K (22), IQ4_XS (23);
- down: Q5_0 (20–22), IQ4_NL (23);
- attention input projections: Q8_0 ×101 tensors, Q6_K ×18, Q5_K ×1, BF16 ×32 (sink projection everywhere, conv projections on full layers);
- `attn_output` and `token_embd`: Q8_0;
- head: Q6_K;
- loop controllers: F32, exactly bf16, held as BF16.

### Is llama.cpp beb9d49 a valid reference for this file? Yes (measured)

The README warning is that, without PR #32704, the per-expert NVFP4 scales are lost on loop passes 2–3 and
perplexity is ~130 instead of ~7.65.
- **Source:** beb9d49 keys weight scales by tensor pointer (`llama_model::w_scales`, filled for every `<name>.scale` whose
  shape is {n_expert}). The loop passes reuse the same tensor pointers (`post_arch_tensors`), so `build_lora_mm_id`
  scales all three passes.
- **Perplexity:** `llama-perplexity -c 2048` over the 8 chunks of `orinfer-ref/text.txt` gives **UD 3.3391 ± 0.078, AD 3.3383 ± 0.078**.
  Logs are in `/data/orinfer-scratch-ref/nvfp4/`.
- **FP64:** with llama.cpp's routing forced, the extended FP64 reference agrees with llama.cpp on every visit
  (max rel. RMS 1.38e-2, the usual q8_1 level).

Reference dumps for this file (lldump, beb9d49) are in `/data/orinfer-scratch-ref/ud/`:
`s1` (13 tokens), `s2` (1,100), `s3` (1,100 + 8 greedy), `s5` (3,000 in 2 × 1,500), `ref64_s1_forced` (FP64).

### Correctness on the UD file (measured)

| Check | Decode path | Chunk (prefill) path |
|---|---|---|
| S1 forced, per visit vs FP64 | 2.51e-2 (bar 2.5e-2: **marginal miss**, see below) | **8.5e-4** |
| S1 forced, per visit vs llama.cpp | 1.97e-2 (passes) | — |
| S1 forced logits vs llama.cpp | KLD 5.7e-4, top-1 13/13 | — |
| S2, 1,100 tokens | KLD 1.85e-3, top-1 98.73 %, NLL +0.04 % | chunks of 512: KLD 1.50e-3, top-1 99.18 %, NLL +0.24 % |
| S3 greedy (8 tokens) | 8/8 = llama.cpp | 8/8 (prefill 512 + decode) |
| S5, 3,000 tokens (final binary) | KLD 1.81e-3, NLL −0.12 %, **top-1 98.80 %** | chunks of 512: KLD 1.61e-3, NLL −0.18 %, **top-1 98.57 %** |
| Few-row (q8_1 rows), S2 as 8-row calls | KLD 1.94e-3, top-1 99.18 %, NLL +0.09 %, greedy 8/8; chunks of 1 vs 2 bit-identical | |

**The S1 decode-path miss is amplified q8_1 noise, not a format bug.** The value moves with every change of
float summation order: 2.85e-2 in the first build, 2.51e-2 in the final one (vectorized controller dot).
Evidence:
- The chunk path computes every weight through `deq32` with f16 activations and stays ≤ 8.5e-4 vs FP64 at all 48
  visits. That covers every format of this file.
- A debug build (`-DMV_DOTREF`) recomputes each new format's decode `dot()` from `deq32` with the same q8_1
  activation. It is bit-identical to the dp4a path through visit 18. The first difference (4.4e-4) appears at
  visit 19, where a float rounding flips one q8_1 code, and grows to 1.2e-2 by visit 46.
- The loop passes amplify such flips about 30×. That spread equals the gap between the realizations: engine
  2.85e-2, the deq32-dot variant 2.47e-2, llama.cpp 1.38e-2. On the AD file the same check gives engine 1.28e-2
  and llama.cpp 2.16e-2.
- The F32 loop controllers take f32 activations (`k_mvf`, `tile_dotf`) like llama.cpp. With q8_1 activations
  they gave 3.2e-2.
- The free-running checks that matter for output (S2, S3, S5) are in family with the AD file. S5 decode top-1
  (98.80 %) is above the 98.5 % bar.

**Quality note.** These checks measure agreement with a reference that runs the *same file*. They do not measure
quality against the original release. Two facts point the same way, but neither is a quality measurement:
- the NVFP4 expert codes and scales are the publisher's own, losslessly re-laid out
  (`/data/orinfer-weights/NATIVE_WEIGHTS.md`), where the AD file's experts carry 7 % / 4 % extra relative weight error;
- llama.cpp's perplexity on this text is the same for both files (3.339 vs 3.338).

A quality-vs-release measurement would need a forward pass on the native checkpoint (`/data/models/inkling2-mini-orig`) as the reference.

### AD file still passes (measured, `tools/check.sh`)

S1 forced 2.03e-2 vs llama.cpp / 1.28e-2 vs FP64; S2 KLD 1.73e-3, top-1 99.09 %, NLL +0.24 %; S3 8/8. Identical to leg 5
(final binary). S5 (reported every leg): decode KLD 1.83e-3, NLL +0.21 %, **top-1 98.30 %**; prefill (chunks of 512)
KLD 1.49e-3, NLL +0.12 %, **top-1 98.47 %**. Both are unchanged from leg 5, so still the known marginal miss of the
98.5 % bar from near-ties. Few-row (q8_1 rows), S2 as 8-row calls: KLD 1.61e-3, top-1 99.18 %, NLL −0.01 %; chunks of 1 vs 2 bit-identical.

## Speed (measured, exclusive lock, MAXN + jetson_clocks, random token ids)

| Test | AD-Q4_K | UD-IQ4_XS | llama.cpp AD / UD |
|---|---|---|---|
| tg128 | **36.6 tok/s** (27.32 ms) | **37.8 tok/s** (26.43 ms) | 22.8 / 18.5 |
| tg128 @ depth 8192 | 33.4 | 34.4 | 20.2 / — |
| pp39 (one short prompt) | 186.1 tok/s (210 ms) | 178.2 (219 ms) | — |
| pp256 | 603.2 | 580.2 | 298 / 252 |
| pp1024 | 889.0 | 861.7 | 238 / — |
| pp2048 | 949.9 | 919.2 | 169 / — |
| pp256 @ depth 8192 | 590.7 | 572.7 | 125 / — |

### Decode bytes per token (`tools/bytes_per_token.py`)

| Part | AD MB | UD MB |
|---|---|---|
| experts gate_up | 1,146.6 (Q4_K) | 1,051.1 (NVFP4) + 58.4 (Q5_K) + 23.9 (Q4_K) + 22.6 (IQ4_XS) |
| experts down | 700.7 (Q5_0) | 525.5 (NVFP4) + 43.8 (Q5_0) + 11.9 (IQ4_NL) |
| attention in | 1,011.8 | 993.1 |
| attention out | 361.0 | 361.0 |
| head | 489.8 (Q8_0) | 378.1 (Q6_K) |
| controllers | 60.2 (Q8_0) | 113.2 (BF16) |
| router (F32) | 56.6 | 56.6 |
| **total** | **3,826.6** | **3,639.2** (−4.9 %) |

How the totals are built:
- 8 of 128 experts per visit, 48 visits (layers 6–17 three times).
- One expert's gate_up: 2,304 × 2,304 weights. At 4.5 bit (NVFP4 or Q4_K) that is 2.99 MB, so 23.9 MB per visit
  for 8 experts.
- One expert's down: 2,304 × 1,152 weights. NVFP4 at 4.5 bit is 1.49 MB; Q5_0 at 5.5 bit is 1.82 MB.
- So NVFP4 saves 2.65 MB per visit, ×44 visits = 117 MB. The Q6_K head saves 112 MB. The BF16 controllers cost
  53 MB more. Net −187 MB.

Leg 5 measured AD decode at 36.9–37.0. The 36.6 here may be a ~1 % regression or machine noise: four agents
share the box and jtop was running. No A/B was done *(unverified)*.

The depth-8192 decode bench now fills its context through the chunk path. Filling by decode steps held the
exclusive lock for ~12 min.

**Achieved bandwidth:** AD 3.827 GB / 27.32 ms = **140 GB/s**; UD 3.639 GB / 26.43 ms = **138 GB/s** (of ~177 measured peak).

**Weight kernels** (nsys `--cuda-graph-trace=node`, final binary, `tools/prof_dec.sh`; budgets in
`/data/orinfer-scratch-ref/prof/dec_{ud,ad}_final.budget.txt`):

| Kernel | Bytes per call | UD | AD |
|---|---|---|---|
| experts gate_up, 8 experts | 23.9 MB (4.5 bit, both files) | NVFP4 149.7 µs = **160 GB/s** (was 188 µs = 127 GB/s at first) | Q4_K 154.8 µs = 154 GB/s |
| experts down, 8 experts | NVFP4 11.9 MB / Q5_0 14.6 MB | NVFP4 80.5 µs = **148 GB/s** | Q5_0 96.1 µs = 152 GB/s |
| head | Q6_K 378 MB / Q8_0 490 MB | Q6_K 2.155 ms = 175 GB/s | Q8_0 2.795 ms = 175 GB/s |
| attention in (SWA layer, typical) | ~21 MB | 124.6 µs | 124.9 µs |

The remaining UD-only overhead is the BF16 loop controllers: `k_ctrl_gf` takes 43 µs × 24 per token
(the Q8_0 version takes 31 µs).

UD decode history (all measured):
- 29.9 tok/s at first;
- 33.8 after the NVFP4 2-prmt dot and the per-format-set projection kernel;
- 36.4 after the controller fixes (`k_mvf` one warp per block instead of 12 blocks, which had taken 65 µs; a
  short-row group reduction in `tile_dotf`) and the gate_up register cap.

### Few-row calls (`bench --rows R --depth 256`, logits for every row, random tokens)

| Rows | leg 5 (eager, f16 skinny) | graphs + f16 skinny | graphs + q8_1 rows | llama.cpp | ninfer-all port (GPU ms) |
|---|---|---|---|---|---|
| 1 | 56.6 | 27.5 (decode graph) | 27.6 | 44.0 | 29.8 |
| 2 | 73.2 | 70.4 | **48.7** | 64.3 | 41.3 |
| 4 | 108.9 | 106.2 | **61.1** | 87.5 | 59.5 |
| 8 | 180.4 | 178.0 | **99.9** | 133.9 | 95.7 |

Table: AD file. UD file with q8_1 rows: 26.7 / 56.6 / 70.4 / 111.7 ms (earlier, with graphs and f16 skinny
kernels: 31.5 / 99.0 / 136.6 / 206.6). The ninfer-all column is GPU time only. The graphs alone removed almost nothing: the time is GPU time in the skinny kernels
(scalar f32 dequant + FMA per weight, compute-bound). The q8_1 row kernels dot each staged weight chunk against
every row with dp4a, as decode does.

**Expert union on real text** (llama.cpp routing of S2, 1,100 tokens × 48 visits, offline):

| Consecutive rows | Experts/visit, mean (p90) | Independent random tokens |
|---|---|---|
| 1 | 8 | 8 |
| 2 | 12.9 (15) | 15.5 |
| 3 | 16.9 (21) | 22.5 |
| 4 | 20.3 (25) | 29.1 |
| 8 | 30.9 (39) | 51.6 |

### Short prompts: the "0.2 s fixed cost" is weight streaming, not launches

A 39-token prompt (AD) took about 260 ms eager. With the chunk graph it takes 210 ms; capture costs 7.8 ms,
once per distinct chunk length.

The remaining time is expert weight streaming. 39 tokens × 8 picks touch about 117 of 128 experts per visit
(random ids; real text is fewer). That is about 117 × 4.8 MB × 48 ≈ 27 GB per chunk, plus 2 GB of dense
weights. Even at 177 GB/s that is ≥ 160 ms. *(Inferred from the expert-union arithmetic; not profiled per kernel.)*

Lowering it needs faster expert GEMMs for small T (item 3 below), not launch work.

## Prefill design as built (deviations from DESIGN §4)

- **f16 tensor cores, not int8.** Weight tiles (128 rows × 64 k) are dequantized from the blocks into shared
  memory and multiplied by f16 activations (`mma.m16n8k16`, f32 accumulate). New formats dequantize through
  `deq32`. NVFP4 values (E2M1 × UE4M3) are exact in f16. The per-expert scale is applied to the f32 accumulators.
- **Experts:** device grouping → job list; grouped GEMMs gather rows; SiTU epilogue; per-(token, slot) rows
  summed in slot order.
- **Attention:** FA2-style tensor-core kernel with in-kernel relative bias (hi/lo split MMAs), sink, masks.
  SWA KV ring 3,072.
- **Short convs** read earlier chunk tokens from raw-input buffers and older ones from the ring. `k_ring` updates it.
- **Position on the device:**
  - every chunk kernel reads `*P.dpos` (= `s.pos`); the chunk's last kernel adds T;
  - `prefill()` sets the start once (`k_setpos`);
  - a chunk is therefore one cached CUDA graph per (T, logit rows), about 1,060 nodes, capture ≈ 8 ms.
- **Few rows (T ≤ 8):** `k_q8rows` quantizes the f16 inputs to q8_1, and `k_rows` runs the decode formats' dp4a
  dots for all rows on each staged tile.
  - BF16 tensors still go through the GEMM.
  - A row's arithmetic does not depend on the number of rows in the call (2–8).
  - **Caveat:** 1-row `rows_call` uses the decode graph. Its glue quantizes from f32 rather than from the chunk
    path's f16 copies, so a 1-row result is close to, but not bit-identical with, the same row inside a multi-row
    call. That matters for speculative verify. Fixing it means having the chunk path quantize from f32.

## For the serve merge (done)

`main` merged it; see "Merge notes" at the top. The behaviour change that mattered: `prefill_chunk(T, pos0,
tl_first)` writes `pos0` into `s.pos` itself, and chunks are graphs keyed by (T, logit rows).

## Next

1. **Prefill speed on the UD file** (pp256 580 vs AD 603). Profile the NVFP4 GEMM tile dequant
   (`deq32` → f16 per element) against the Q4_K special path; give NVFP4 a direct f16 dequant (`prmt` → half2).
2. **Item 3 of this leg, not started:**
   - a `cp.async` multi-stage pipeline for raw expert weight bytes (pp256 is expert-streaming bound at ~92 GB/s);
   - batch the per-token glue at pp2048 (~21 % of time).
3. **Few rows:**
   - make the chunk path's glue quantize from f32 so 1-row and multi-row results are identical;
   - launch the first graph nodes separately (ninfer-all measured 1.4 → 0.2 ms CPU per verify round).
4. **Router:** F32 weights are exactly bf16 in both files. Storing them as BF16 saves 28 MB/token (0.7 %).
