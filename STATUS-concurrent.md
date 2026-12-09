# concurrent — several sequences through the Qwen4 engine (branch `concurrent`, from `main` 31bc706)

Goal: a small shared server, up to 4 agents at a time, each sending short (~200-token) requests;
aggregate throughput matters more than one request's latency. Everything below is in `engine/qwen4`;
no weight format and no arithmetic changes.

## Design

### Per-sequence state

Everything that a live sequence needs lives in one `Engine::SessionState`:

| field | what it is | size at ctx 32768 |
|---|---|---|
| `gst[NL+1]` | GDN `S` (2 MiB) + conv ring (128 KiB) + speculation stash, per GDN layer | 64 MiB |
| `ast[NL+1]` | attention KV (f16 k/v), raw + pooled indexer keys, per attention layer | 1.01 GiB |
| `rpt` | M-RoPE position of every cache index (16 B), shared by the layers | 512 KiB |
| `dpos`, `drpos` | device ints: cache index / rope position of the next token | 8 B |
| `pring` | PLE conv ring (16 rows x 8192 floats) | 512 KiB |
| `seq` | host token ids (PLE hashing, prefix reuse) | grows with the sequence |
| `rdelta` | rope offset of the next text token (images advance the rope position) | 4 B |
| `graph` | the plain-step CUDA graph captured with this state selected | - |

The engine's own `gst / ast / rpt / seq / rdelta / s.pos / s.rpos / s.pring` stay the working set of
*one* sequence. `Engine::select(i)` swaps that whole working set with session `i`'s slot (the token
vector is swapped, not copied), so every existing path — chunk prefill, plain step, QSA selection,
prefix reuse, sampling — runs unchanged on the selected session. A session's state is a permutation
of slots; `where[]` records which slot holds the session that is not currently loaded.

CUDA graphs bake the state pointers into the launch parameters, so each session gets its own
captured plain-step graph (`capture_agents`, ~1 s once at startup). That keeps the single-sequence
path *literally* the old code: with `--agents 1` the engine never allocates slots and never swaps.

Memory cap: `--agents N` reserves N state sets at `--ctx` (1.09 GiB each at 32768, 0.32 GiB at
8192, 8.1 GiB at 262144). At the default 32768, N = 4 costs 4.4 GiB on top of the ~24 GiB model.
`q4 serve` checks the free device memory before it allocates the extra sets and refuses to start when
`(N-1)` sets + 2 GB would not fit. The practical server configuration for many agents is `--ctx 8192`
(0.32 GiB per session, 1.3 GiB for four), which still holds a 200-token prompt plus 200 generated
tokens several times over.

### Scheduling

* `Server::run_conc` (`q4_serve.cuh`): FIFO admission of `generate` requests into free sessions
  (each request is bound to one session for its whole life), then round-robin rounds over active
  requests. A round gives each request either one prefill slice (`--pf-slice` prompt tokens, default
  128 while other requests are active) or one decode step (one token), so a newly arriving request
  gets its prompt absorbed while the others keep decoding, and decoding is fair: every active
  session advances one token per round.
* Cancellation: `cancel` by id (or an empty id = the current one) marks the request; it ends at the
  next round with `reason: "cancel"`. `status` / `tokenize` / `detokenize` stay immediate.
* The pending queue of the old server is the admission queue: `pending` holds the requests not yet
  bound to a session.
* Single-sequence path: `--agents 1` (default) runs the original `Server::generate` loop untouched.
* `Q4_CONC_DBG=1` prints the scheduler's rounds / prefills / batch sizes to stderr.

### Batched prompt prefill (`--pf-batch 1`, default)

The chunk path now takes the prompt slices of up to RMAX sessions in one pass: the chunk's T rows are the
slices back to back, each with its own `pf::Seg` (row range, cache index, KV / indexer cache, GDN state,
conv ring, PLE ring). Every weight-bound kernel (hc mix, projections, routed / shared experts, output
projection, head) runs once over all T rows, as before; only the state-bound mixers loop over the segments:
`k_pf_ple2` + `k_pf_ple_ring` (per segment's ring), `pfgdn::gdn_chunk` (per segment's S and conv ring) and
`k_pf_ikr` / `k_pf_ikp` / `pfatt::attn_chunk` (per segment's caches and rope table). A single segment
covering the whole chunk is the ordinary single-sequence path: the same kernels with the same arguments, and
`Engine::prefill()` is a one-line wrapper around `pf::run_seg()`.

`Server::round` gives the requests still absorbing their prompts one slice each (`--pf-slice`, 128 while
several are active) and hands up to RMAX of those slices to `Engine::prefill_multi` in one chunk pass
(`--pf-batch 0` restores the old one-slice-per-round path). The completing slices put their last chunk rows
into the head's row buffers (`k_last_parts` into row r) and one `enqueue_head<R>` over those R rows writes
every first-token logits row in one weight pass (it used to be one head pass plus a row copy per slice);
`first_token_at(smp, r)` reads `s.pred[r]`. Each head row is the one-row kernel instance, so first tokens do
not change. A slice that has image rows, or that crosses the QSA selection threshold (2048 positions:
`k_sel_rows`' overflow buffer is global per row), goes alone through the old single-session path, so those
two cases stay exactly as they were. Sessions must be unloaded (in their slots) for the combined pass, as for
`batch_step`.

### Speculation (per session)

The MTP state is per sequence: `SessionState` owns the MTP per-token scratch `sm`, `mact`, `hin` / `hprev`, and
its own graphs — `g_mdraft` / `g_mcatch` and the verify graphs `vgraph[2..4]` (a CUDA graph bakes the state
pointers). `Engine::select()` swaps the scratch with the rest of the working set and makes that session's
graphs current, so `Spec::round` runs unchanged on the selected session. `capture_agents_spec` captures the six
graphs per session after the draft head exists (+3 s at startup for four sessions: 17.7 s to ready vs 14.5 s
with `--spec none`). Each session also has its
own gate (`Spec`: mode, acceptance estimates, counters) and its own sampler; the gate state is reset from
`acc0` at admission, so estimates never carry over between requests.

Whether a request may speculate is decided per request when it is admitted:

* only a request admitted alone (nothing active or pending) with a cold prompt sets `mtp_rows`: its prompt
  fills the MTP rows through the ordinary chunk path (`pf_step` -> `Engine::prefill` with `mtp_prompt`).
  `prefill_multi` does not fill MTP rows; a request that is alone absorbs up to PF_TMAX rows per round, so its
  prompt never goes through the combined path (and a >PF_TMAX prompt's later slices cross the QSA threshold
  and go solo anyway);
* `spec_ok` stays true while it is the only decoder, so one stream on `--agents 4` gets one `Spec::round` per
  scheduler round (1..4 tokens) with the same gate as `--agents 1`;
* any plain step (a batched step with another stream, or a single plain step) clears `spec_ok` for good: a
  plain step does not write the MTP row of its position, so the rows would no longer cover the live sequence,
  and there is no catch-up pass for already-decoded positions. A request that is joined by another one keeps
  decoding, just without drafts.

Verification stays a single-sequence pass (one session, 1..4 rows). A batched round cannot mix rows of
different sessions today: each speculating session contributes 1..D+1 rows (up to 16 for four streams) while
the row kernels are instantiated for RMAX = 4, and the GDN of a verify group runs in spec mode (S unchanged,
row records stashed, `commit` replays the accepted prefix) instead of as independent plain rows. With two or
more streams decoding, the scheduler therefore runs the batched plain step as before.

## Stage 2: one batched step for K sessions

`--batch 1` (default on when `--agents > 1`) runs the decoding requests of a round as one
`Engine::batch_step<R>`: the R-row kernels of the verify path (`k_mv_seg<R>`, `hc_mix<R>`,
`k_ffn_gu<R>`, `k_ffn_dn<R>`, `k_out_comb<R>`, `k_router<R>`, `k_head_r<R>`) with row r taken from a
different session, while attention and GDN run through that row's own `AttState` / `GdnState` / PLE ring /
position (they are not weight-bound, so sharing them buys nothing). GDN is one launch for all rows
(`gdn::k_gdn_rows`, grid y = row, each row the plain `gdn_body` on its own state) and the step's PLE rows are
one `Ple::gather_multi`; attention also runs over all R rows at once (6 launches per layer, `grid.y` = row,
each row with its own `AttState`, position and `Scratch`/`Scratch2`/QSA score buffer).
Weight bytes are read once for all R rows; per-row state traffic grows by R.

Batch mode is off when only one request decodes: that request uses its own graph, or one `Spec::round` when it
may speculate. It is validated by `q4 btest`: every batch row's logits must be byte-identical to the same
session's plain step.

## Measurements

Engine-level harness `tools/q4/serve/bench_conc.py` (the JSON-lines protocol directly, no HTTP): N requests of
the same 200-token slice of `ornith_1024` (the speed prompts), greedy (`temperature` 0, `ignore_eos`), 200
generated tokens each, one warm-up pass first (PLE page cache), `--ctx 8192`, MAXN + `jetson_clocks`, exclusive
GPU (`gpu-run bench`), same build for every row. Aggregate = tokens / (last done - first send); TTFT = first
token - send.

| mode | streams | aggregate tok/s | TTFT s | total s | decode t/s per stream | peak GB |
|---|---|---|---|---|---|---|
| before this change: serial baseline (`--agents 1`, one at a time) | 4 | 44.48 | 0.310 | 4.50 | 47.6 | 24.94 |
| before: single stream | 1 | 44.10 | 0.311 | 4.54 | 47.1 | 24.93 |
| before: concurrent, batched | 2 / 3 / 4 | 60.04 / 72.52 / **81.70** | 0.42 / 0.89 / 1.37 / 1.87 (4) | 6.7 / 8.2 / 9.8 | 21.6-25.1 | 25.82 |
| before: concurrent, time-sliced (`--batch 0`) | 4 | 43.45 | 0.43 / 0.89 / 1.40 / 1.94 | 18.1 | 11.3-12.1 | 25.82 |
| **now**: single stream (`--agents 1`, spec none) | 1 | 44.15 | 0.313 | 4.53 | 47.2 | 24.93 |
| **now**: concurrent (`--agents 2`, batched prefill + decode) | 2 | **67.27** | 0.571 / 0.571 | 5.95 | 37.0 | 25.83 |
| **now**: concurrent (`--agents 4`, spec none) | 4 | **100.61** | 0.820 / 0.820 / 0.820 / 0.820 | 7.95 | 27.9 | 25.82 |
| **now**: 2 streams, `--spec auto` (MTP loaded, both plain) | 2 | 67.91 | 0.571 / 0.571 | 5.89 | 37.4 | 26.66 |
| **now**: 4 streams, `--spec auto` (MTP loaded, all plain) | 4 | **101.32** | 0.820 x4 | 7.90 | 28.1 | 26.65 |
| **now**: single stream with MTP (`--agents 4 --spec auto`, one active stream) | 1 | **56.12** | 0.324 | 3.56 | **61.4** | 26.66 |
| **now**: single stream with MTP (`--agents 1 --spec auto`) | 1 | 55.87 | 0.324 | 3.58 | 61.1 | 25.58 |
| **now**: serial baseline (`--agents 1` over 4 requests, one at a time) | 4 | 44.18 | 0.312 | 4.52 | 47.2 | 24.94 |

* 4 concurrent requests: **100.6 tok/s vs 44.2 serial = 2.28x** aggregate; each stream gets 27.9 t/s.
* 2 streams: 67.3 (was 60.0, +12%).
* TTFT is no longer staggered: the four prompts are absorbed by two shared chunk passes (128 rows each,
  512 and 288 rows), so all four first tokens arrive within 1 ms of each other. With the batched head the
  completing round costs 0.820 s instead of 0.828 s; `--pf-batch 0` restores the old staggering exactly.
* Time slicing alone (`--batch 0`) still does not raise the aggregate: batched steps are the whole gain.
* Peak memory 25.82 GB at ctx 8192 with four sessions (24.93 GB with one); with the MTP block loaded and four
  sessions it is 26.65 GB (the MTP layer's KV cache, +22 MB per session, and the per-session MTP scratch).
* MTP brings one active stream back to **61.4 t/s decode / 56.1 tok/s aggregate** on `--agents 4` (44.15 ->
  56.12), the same as `--agents 1 --spec auto` (61.1 / 55.87) within run-to-run noise (repeated at `--gen 300`:
  57.5 vs 57.3-58.1). Four streams with `--spec auto` are all plain (no request is alone at admission), so
  101.3 is the same computation as 100.6 plus noise.

### The batched step, measured (`q4 btest --time`, ctx 200 depth, 40 steps, per step incl. the host pred copy)

| path | ms/step | note |
|---|---|---|
| plain step of one session | 21.1 | one session, its own graph |
| batch R = 2 | 27.7 | extra 6.7 |
| batch R = 4 | 37.9 | extra 16.7 |
| verify R = 4 (one shared GDN state) | 33.1 | the `main`-branch verify path |

The old "46 ms for 4 rows" was the *round* time while prompt chunks were serialized into it; the pure
batched step was always ~38 ms. Its 17 ms over a one-row step is mostly the weight kernels' own compute for
4 rows (the routed gate/up + down and the projections go from bandwidth-bound to compute-bound: 32 ms of
weight-kernel time at R = 4 vs ~17 ms at R = 1), plus ~4.3 ms of per-row state work:
* GDN: 4 x 30 layers x (2 MiB read + 2 MiB write) = 480 MB/step = **2.7 ms at 180 GB/s — inherent to four
  independent states**, which is why verify R = 4 (one state) is 2 ms cheaper. `k_gdn_rows` (below) merges
  the four per-layer launches into one.
* attention: the 4 rows x 10 layers x 6 kernels used to be 240 launches (~6 us each, all latency); they are
  now 6 launches per layer = 60, one per kernel with `grid.y` = row (`attn_enqueue_rows`: per-row
  `AttState`, position, projection, output and `Scratch`/`Scratch2`/QSA score buffer). The launches were
  already overlapped in the stream, so the measured gain is 0.2-0.3 ms (R = 4: 38.1 -> 37.9; R = 2:
  28.0 -> 27.7), not the 0.5 the launch count suggested.
* PLE: four gathers ~0.24 ms -> `Ple::gather_multi` (one index buffer / hint loop per step).
* Peak VmHWM 25.82 GB at ctx 8192 with 4 sessions (24.93 GB with one): the three extra state sets cost
  ~0.3 GB each at 8192. At the default ctx 32768 it would be 1.09 GB per session (+3.3 GB, ~29 GB total).

Correctness (all on this build):

| check | result |
|---|---|
| `q4 vtest` (the module's own verify-row test) | 27 PASS, 0 FAIL |
| `q4 run --tokens l1024 --n 60 --gen 40 --logits/--pred` vs the `main` binary (31bc706) | logits and pred **byte-identical** |
| `q4 btest --rows 2 / 3 / 4` (batch rows = per-session plain steps) | **IDENTICAL**, 0 mismatches |
| `tools/q4/serve/conc_test.py` (4 streams at once vs one at a time vs `--batch 0` vs `--pf-batch 0`) | **IDENTICAL** token ids per stream |
| `q4 run --prefill 2048 --logits/--pred` vs the `main` binary (31bc706) | logits and pred **byte-identical** (the chunk path with one segment) |
| `q4 spec --check` on this build | IDENTICAL (256 / 256 tokens: plain vs auto) |
| `tools/q4/serve/spec_conc_test.py --n 128` (plain vs `--agents 1 --spec auto` vs the same request four times on `--agents 4 --spec auto`, so all four sessions' MTP state) | **IDENTICAL** token ids for all runs, and the four sessions' speculation counters equal the single-sequence run's (14 rounds / 18 drafted / 9 accepted at `--n 24`) |
| HTTP: 4 chat completions at once (`ORINFER_SLOTS=4`) | all 4 answered; single request text equals the `--agents 1` server |

## What is left

* The batched step is now close to its floor for four *independent* states: 37.9 ms vs 33.1 ms for verify
  R = 4, and 2 of those 4.8 ms are the GDN state traffic that only sharing one state removes. The attention
  rows are merged (60 launches instead of 240), which bought 0.2-0.3 ms; ~0.5 ms of GDN launch/tail is left.
  The weight kernels themselves are compute-bound at R = 4, so they set the floor (~32 ms) and no scheduling
  change reaches verify's 33 ms with four states.
* The completing slices' head passes are merged into one `enqueue_head<R>` (it was one pass plus a D2D row
  copy per slice); that took the completing round's TTFT from 0.828 to 0.820 s in the four-stream benchmark.
* `k_gdn_rows` runs the four independent states in one launch (grid y = row); it is bit-identical to four
  `gdn_enqueue` calls (btest), and `gather_multi` is bit-identical to four gathers.
* QSA selection (depth > 2048) and image rows still force the single-session chunk path; a combined chunk
  that contains either falls back to one slice per round.
* Speculation with several *decoding* streams is not implemented: verification is one session's pass, so the
  four-stream aggregate with `--spec auto` is the plain 101 tok/s. A batched verify would need a row map
  through `batch_step` (row -> session and position within it; GDN in spec mode per session, then a per-session
  `commit`) and RMAX > 4 row instantiations (four streams x up to 4 rows), i.e. re-instantiating the row
  kernels for 5..16 rows and their per-row buffers. Not attempted; the limitation is that only one decoding
  stream can speculate (that stream gets 59.4 t/s instead of 44.2). A request that is joined by another one
  keeps decoding plain; it cannot return to speculating because a plain step leaves no MTP row.
* Prefix reuse across sessions (one shared prefix cache) is not there; each session reuses only its own
  last sequence, as the single-sequence server did.
* Vision in concurrent mode: untested in this branch (the scheduling and image staging are shared with the
  single-sequence path); the image cache is still global.
* A request that reuses a live prefix (`cache: true`) never speculates: its MTP rows for the reused positions
  are not known to be complete, so `q.spec_ok` requires a cold prompt.
