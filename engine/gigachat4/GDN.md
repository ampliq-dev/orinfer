# Gated DeltaNet block (decode path): `gdn.cuh`

GigaChat4 has 24 linear-attention layers, and each decoded token runs them all. The block takes the layer's
concatenated projection (f32, `iface.h` `GDN_PROJ` = qkv 8192 | z 4096 | beta logits 32 | alpha 32). It returns
the 4096-vector that `ssm_out` consumes, as q8_1 (`mv::Act<4096>`) plus an optional f32 copy. The maths follows
`docs/gigachat4-spec.md` §5 (branch `gigachat4-ref`, version of 2026-11-26 23:50). The interface is `iface.h`
on `g4-decode` @ 490740e.

Tags: **[M]** measured on the Jetson (MAXN + `jetson_clocks`), **[I]** inferred.

## API

| Function | What it does |
|---|---|
| `gdn_scratch_bytes()` | 0. The block keeps nothing outside `GdnState` between kernels. |
| `gdn_enqueue(w, st, io, s)` | One token, the `iface.h` contract. Updates `S` in place and writes ring row `pos & 3`. One launch. |
| `gdn_enqueue_rows(w, st, proj, stride, R, pos, q8, f32, s)` | R consecutive tokens in one launch, committed (the prefill-shaped sequential scan). Bit-identical to R calls of `gdn_enqueue`. A second tiny launch writes the ring rows of the last min(R, 4) tokens. |
| `gdn_enqueue_spec(w, st, R_max, proj, stride, R, pos, q8, f32, s)` | R speculative tokens. Outputs every row. `S` and the ring are not modified. Saves the row records to `st.spec`. |
| `gdn_commit(layers, nl, R_max, n_accept, s)` | One launch for all nl layers. Replays the first `*n_accept` stashed rows into `S` in place and writes their raw rows into the ring. n = 0 is a no-op. |
| `gdn_spec_bytes(R_max)` | Stash size per layer: 256 + R_max × 82,432 B. R_max = 8 gives 660 KB per layer, 15.8 MB for 24 layers. |
| `gdn_save` / `gdn_restore` | Checkpoint = `S` + ring (2 MiB + 128 KiB). Plain device copies. A speculative call followed by its commit leaves no pending state, so the copies are always the committed state. Restore at the save position, because ring rows are indexed by `p & 3`. |

Everything takes the position from device memory. Launch shapes are static: 32 blocks × 512 threads, and
commit uses a 32 × nl grid. Nothing synchronises with the host, so every call can be captured in a graph. No
call uses atomics.

## Kernel

One block per value head h: 512 threads, 2 blocks per SM, 64 registers. Each thread owns a 4-column × 8-row
patch of S_h: rows `i = rg + 16m`, columns `4cg..4cg+3`. That is eight float4 of the fixed `[h][i][j]` layout,
loaded with L2 evict-first and no L1 allocation.

Order inside one call:

1. `cp.async` stages the first tile's inputs (≤ 8 rows) in shared memory and waits for them: the head's 384
   pre-conv channels, z, β/α logits, all four ring rows, the conv taps, `ssm_norm`, dt_bias, `ssm_a` and `*pos`.
2. The state loads are issued.
3. The **row records** are built while the state is in flight:
   - the conv of the head's 384 channels (q and k of key head h/2, v of head h), with the history held in
     registers and slid along the rows, then SiLU;
   - the L2 norms, and the 1/√128 scale on q;
   - four warp partials of k·q;
   - β = sigmoid(b) and decay = exp(a · softplus(α + dt_bias)).
4. The core runs per row.
5. The state stores are issued, and the output stage runs while they drain.

Later tiles of a multi-row call stage their inputs the same way. Two measured reasons for this order:

- A register load issued together with the 2 MiB state read waits for most of that read. Under the saturating
  read every other request sits in the queue, so the prologue would wait for the state.
- Register staging instead of shared memory pushed the kernel past its 64-register budget. S alone takes 32
  registers.

The recurrence then reads the record, and nothing else, for each row in order:

```
S_d = decay·S;  ak_j = Σ_i S_d[i][j] k_i;  aq_j = Σ_i S_d[i][j] q_i       (8 private FMAs + xor butterfly over 16 lanes)
δ_j = β (v_j − ak_j);  S[i][j] = S_d[i][j] + k_i δ_j;  o_j = aq_j + δ_j (k·q)
```

`o = S'^T q` is expanded as `S_d^T q + δ (k·q)`, so a row makes one reduction pass over the state instead of
two. The output stage takes the per-head RMS of o, multiplies by `ssm_norm` and by sigmoid(z), multiplies by 2,
and writes q8_1 with llama.cpp `quantize_q8_1` semantics (the engine's `q8_store`).

**Why the paths are bit-identical.** The per-row arithmetic uses only explicit round-to-nearest intrinsics
(`__fmul_rn`, `__fmaf_rn`, `__fadd_rn`, `__fdiv_rn`, `__fsqrt_rn`), so the compiler cannot contract or reorder
them differently in another kernel. The sums in the butterfly come out identical on every lane, because IEEE
addition is commutative. A row's result therefore depends only on its record and the incoming state. The decode
step, the T-row scan, the speculative rows and the commit replay (which reads the stashed bit copies of the
records) all go through the same `gdn_core()`. A future chunk kernel only has to build the same records, with
the same prologue code, and call `gdn_core()`.

**Speculation ("eager replay", DESIGN §5.2 variant agreed with the module owner).** `S` sits at a fixed address,
in one buffer. A verify call reads S and does not store it. It stashes each row's record (32 heads × 392 floats)
and its raw qkv row (8192 floats). The commit replays the accepted rows with `gdn_core()` and writes their raw
rows into the ring in order. Rejected rows never touch S or the ring.

Speculative rows must not write the 4-row ring: row pos+1 lands on the row of pos−3, which a rejection would
still need. The extra cost of this design is one read of S per verify round, about 50 MB over 24 layers. The
alternative was a second S buffer per layer with lazy replay, which the owner and the coordinator declined.

## Accuracy [M]

Reference: `gigachat4_ref.gdn_layer` itself. It is called through column-selector "weights" (`bench/g4_gdn_ref.py`),
so the reference receives exactly the block's input (the projection rows rounded to f32). Called on unrounded
rows, the selector reproduces the reference run's own dumps exactly: `lin_gated` and the final state differ by
0.0 in every layer, which shows that the selector call is the reference function.

Two sets were tested:
- **u24**: the published unit set `orinfer-gref-out/unit/s1`, 24 tokens, state checked after every token.
- **u140**: the reference run `orinfer-gref-out/s1`, 140 tokens, state checked after tokens 0, 1, 2, 9, 69, 139.

Both cover all 24 GDN layers. Commands: `g4_gdn_test unit <dir>`. Measured relative errors:

| | u24 (all layers) | u140 (all layers) | worst layer |
|---|---|---|---|
| output f32, relRMS | 1.32e-7 | 2.14e-7 | 2.95e-7 (u140, layer 13) |
| output f32, max abs | 3.4e-7 (output max 1.8) | 6.8e-7 (output max 2.0) | |
| output q8_1 (what `ssm_out` reads), relRMS | 7.1e-3 | 6.9e-3 | 9.1e-3 |
| state S, relRMS over the checkpoints | 1.57e-7 | 6.1e-7 | t = 139: 1.2e-6 (layer 20) |
| state S, max abs | 1.3e-6 (|S| up to 4.4) | 1.0e-5 | |
| conv ring rows | exact | exact | |

The state error grows with t, from about 1e-7 after token 0 to about 9e-7 after token 139. That is why there is a
long run (below).

**The bar.** Every activation in the block is f32 and every operation is a correctly rounded f32 operation, so
the expected error is a few units of f32 roundoff (u = 6e-8) per token. The measured 2–5 u on the output agrees.
I hold the f32 output to relRMS ≤ 1e-6 and the state to relRMS ≤ 1e-5 over any run length:

- The block's real output is the q8_1 vector, whose quantization error is 7e-3. The f32 arithmetic error sits
  four orders of magnitude below that and cannot change what `ssm_out` sees.
- Any real defect lands orders of magnitude above the bar. A wrong head pairing, conv tap, gate or scale gives
  O(1) errors; f16/bf16 anywhere in the path gives 1e-3 or more.

**Drift.** Command: `g4_gdn_test drift <dir> <case>`. Inputs are i.i.d. Gaussian rows with each channel's mean and
std taken from the layer's real rows. The reference is FP64 over the same f32 inputs.

| Case | Steps | output relRMS (last window) | state relRMS by step |
|---|---|---|---|
| `long`: layer 4, real-statistics rows | 16,384 | 1.08e-6 | 1e-7 @0 → 3.8e-7 @99 → 1.1e-6 @511 → 2.2e-6 @2047 → 2.5e-6 @4095 → 2.3e-6 @8191 → 2.5e-6 @16383 |
| `slow`: layer 28, decays forced to exp(g), g ∈ [−0.01, −0.0005], β ≈ 0.95 (long memory) | 4,096 | 4.6e-7 | 1.3e-7 @0 → 3.1e-7 @99 → 4.2e-7 @1023 → 3.9e-7 @4095 |

The state error grows over the first ~1–2k steps, then stays flat at ≤ 2.5e-6 through 16k steps, a factor 4 below
the bar. The update contracts errors: `S ← decay·(I − β k kᵀ) S + …` shrinks every error component along k by the
factor (1 − β) each step, and k moves around. Roundoff therefore stays bounded instead of accumulating.

The real data itself contains near-1 decays: g reaches −0.0000 in every layer, in u140. [M]

## Speed [M]

Command: `g4_gdn_test bench`, under `gpu-run bench`, MAXN, `jetson_clocks` (CPU min freq 2201600). There are 24
layer states of 2 MiB each, every call works on its own state, and the 24 calls are captured in one graph. The
48 MiB of state is twelve times the 4 MiB L2, so every state read misses.

| | per call | 24 layers |
|---|---|---|
| **decode** (one token, S read + written in place) | **32.2 µs** = 134.8 GB/s on the 4.2 MB of S traffic | **0.77 ms per token** |
| same layer 24× (state L2-resident; not the real case) | 21.5 µs | |
| read-only (speculative call, R = 1, no store) | 23.5 µs | |
| verify R = 2 / 4 / 8: speculative call | 26.4 / 33.0 / 47.2 µs | |
| commit of R = 2 / 4 / 8 rows (one launch, 24 layers) | 26.5 / 26.8 / 34.7 µs per layer | 0.64 / 0.64 / 0.83 ms |
| T-row scan (one layer, T = 64 / 512 / 2048) | 4.02 / 3.70 / 3.66 µs per row | 180 ms per 2048-token chunk |

**What limits decode.** S traffic is 2 × 2.1 MB per call: about 25 µs at 170 GB/s, while a call takes 32 µs. The
rest is latency on one block's critical path, which a call cannot hide:

- staging the inputs (one memory round trip) before the state read starts;
- the 64 KiB read;
- the prologue barriers;
- one row of core (eight dependent FMAs plus a 4-level shuffle tree);
- the store issue;
- the output stage's three reductions, overlapped with the store drain.

With the state hot in L2 a call still takes 21.5 µs, which bounds that latency from above. A bare read+write
kernel with the same one-wave shape (32 blocks × 512 threads, 2 MiB) took about 30 µs. It was measured under the
shared lock, so it is noisy.

The register budget forces this shape: S takes 32 of the 64 registers per thread at 2 blocks per SM, and the
kernel spills 52 B. In the pipeline, the S stores sit in L2 and drain while `ssm_out` streams its weights, so the
cost seen there may be below 32 µs. The DRAM bytes are spent either way. [I]

**What did not help** (exclusive A/B runs, decode per call). In session 1 the first version (inputs read with
plain loads after the state loads were issued) took 32.4 µs. Against that:

| Variant | per call |
|---|---|
| inputs staged with `cp.async`, issued after the state loads | 31.6 µs |
| inputs waited for before the state loads, stores before the output stage | 31.2 µs |
| an L2 evict_first hint on the state stores | 38.3 µs (worse) |

In session 2 the final version took 32.2 µs and the first version 32.4 µs. For decode the variants are equal
within run-to-run noise.

The final version's gain is in the multi-row paths: scan 3.66 instead of 4.20 µs per row, and verify R = 8
47.2 instead of 50.4 µs.

**Speculation overhead.** A verify round costs a speculative call plus a commit. For R = 4 that is
33.0 + 26.8 = 60 µs per layer. Running the same 4 rows committed in one call would take about 32 + 3 × 3.7 ≈ 43 µs
[I]. Eager replay therefore costs about 17 µs per layer, 0.4 ms per verify round over 24 layers: the extra read
of S, as agreed.

**Prefill-shaped scan.** 3.66 µs per row per layer means 180 ms of scan per 2048-token chunk over 24 layers.
DESIGN §4.3 estimated about 0.3 µs per row and about 15 ms. The difference:

- The core alone is issue-bound at roughly 1.4 µs per row. Each row is 32 heads × 16,384 elements × (mul + 3 FMA)
  plus the shuffle trees, on 16 SMs, with only 2 blocks per SM resident.
- The per-row prologue (conv, norms, gates) and the output stage add the rest.

A chunk kernel that builds the row records for all tokens in parallel first, as DESIGN §4.3 step 2 plans, would
leave only core + output in the sequential loop: an estimated 1.5–2 µs per row, i.e. 75–100 ms per 2048-token
chunk [I]. That is still several times the design's estimate, so prefill planning should use these numbers.

## Determinism, replay, chunk equivalence [M]

`g4_gdn_test replay <dir>` runs on layer 4's real inputs. Every check is a memcmp of the f32 outputs, the q8_1
outputs, S and the whole 4-row ring:

- Two runs of 140 tokens are bit-identical. The unit test also runs every layer twice: bit-identical.
- Save at 60, run 50 more, restore: the restored state equals the saved one, and the next 50 tokens repeat bit
  for bit.
- Speculation, for every 1 ≤ k ≤ 8 and 0 ≤ j ≤ k: k speculative rows at position 41, commit j, then 6 plain
  tokens. This matches j plain steps followed by the same 6 tokens, bit for bit, in outputs, S and the whole
  ring. The k speculative outputs equal k plain steps. Commit 0 leaves S and the ring exactly as they were.
- Two rounds back to back (accept 2 of 4, then 3 of 5) equal 5 plain steps.
- T rows in one launch (`gdn_enqueue_rows`) equal T one-token launches, for T = 1…99 from position 0 and from
  37, and for 2,048 rows on synthetic inputs.

## Not checked

- No integration with the pipeline: the projection, `ssm_out` and the norms are the owner's. The q8_1 layout is
  written to the `iface.h` description and the semantics of `kernels.cuh` `q8_store`. Only the dequantized values
  were compared, not consumed by `mv.cuh`.
- Speculation was tested with R_max = 8. `gdn_enqueue_spec` accepts R up to the stash's R_max (≤ 16). Rows
  beyond 8 are untested.
- The microbenchmark uses random weights and inputs. Speed does not depend on values, except denormals, which
  this data does not produce. [I]
- The comparison runs against llama.cpp's GDN outputs that the reference worker is doing; this block was
  checked only against the FP64 reference.

## Files and reproduction

- `engine/gigachat4/gdn.cuh`: the block.
- `bench/g4_gdn_test.cu`: unit, drift, replay and bench commands.
- `bench/g4_gdn_ref.py`: reference data, built with the `gigachat4-ref` worktree's `gigachat4_ref.py`.

```
python bench/g4_gdn_ref.py unit  /data/orinfer-gref-out/unit/s1 OUT/u24     # 24-token unit set
python bench/g4_gdn_ref.py unit  /data/orinfer-gref-out/s1      OUT/u140    # 140-token run
python bench/g4_gdn_ref.py drift /data/orinfer-gref-out/s1 OUT/u140 {real|slow|long} <layer> <N>
nvcc -O3 -arch=sm_87 -std=c++17 -Iengine bench/g4_gdn_test.cu -o build/g4_gdn_test
build/g4_gdn_test unit OUT/u24 ; build/g4_gdn_test unit OUT/u140 ; build/g4_gdn_test replay OUT/u140
build/g4_gdn_test drift OUT/u140 long ; build/g4_gdn_test bench      # bench under gpu-run bench
```

`-DGDN_PROF` records per-block phase timestamps, printed by `g4_gdn_test prof`. Those timings are only
meaningful when no other GPU job runs.
