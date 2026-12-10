# STATUS-iq — IQ-family weights on Qwen4-35B-A3B (Orin sm_87)

Branch `iq-formats` (from main `31bc706`), 2026-12-10. Worktree `/mnt/ssd/orinfer-iq`.
Goal of the branch: find out what it takes to run the GSQ-RCO IQ3_XXS ladder in this engine, and what the
Basalt-style levers buy on Qwen4.

## TL;DR

- The GSQ-RCO IQ3_XXS file is **3.25 bpw over the whole file**, but a *token* reads 2.195 GB at a **5.4-bit
  average**: the dense tensors are Q4_K/Q5_K/Q6_K/Q8_0 and the head is Q6_K. Experts are only 378 MB of it.
- IQ3_XXS is implemented end to end for decode (loader planes, `deq_chunk`/`deq_hash`, `mv::FIQ3XXS`, dispatch,
  prefill generic `deq32`). Dequant is **bit-exact** against llama.cpp on 32,768 real rows (67.1 M values);
  the matvec matches an fp64 reference to 3.3e-7.
- **Speed: IQ3_XXS does not make the matvec faster on Orin.** 32k rows x 2048: Q4_K 0.213 ms / 176.9 GB/s,
  IQ3_XXS 0.215 ms / 119.7 GB/s, 3.17-3.20 ps per weight. The IQ dot is L1/LSU-lookup bound at ~310 G
  weight-values/s, exactly where Q4_K sits at the DRAM bound. IQ2_XXS probes at 88 GB/s / 2.92 ps per weight
  (-11 %). Conclusion: the ladder's byte cut buys ~5-10 % on the expert matvecs, not the 30 % its bit rate
  suggests; the dense tensors are where time is actually spent and saved.
- Effort for the full ladder: ~7 days for the seven formats (IQ3_XXS done in 1) + ~3 days integration, KLD and
  prefill = **~2 weeks**.
- B1 (per-tensor allocation with *existing* formats) is the better value: the current file spends 1.36 GB/token
  on Q8_0 mixer projections, 366 MB on Q8_0 hyper-connections, 134 MB on a Q8_0 shared expert and 417 MB on the
  Q6_K head. Moving the mixer projections and shared expert to IQ4_XS alone gives **2.32 GB/token** for ~3 ms;
  the full 1.85 GB point needs the head/hc too and costs KLD (see B1).
- KV fp8/int8 (B2) saves **1.9 GB** at 131k context and is the only lever with no speed downside (attention at
  131k is < 0.5 ms); draft-vocabulary trimming (B3) saves 0.3-0.5 ms per draft round at some acceptance risk.

## A1. The seven formats

llama.cpp types: IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ1_S 19, IQ3_S 21, IQ2_S 22, IQ1_M 29 (QK_K = 256).

| type | block B | bpw | grid | scales / signs | value |
|---|---|---|---|---|---|
| IQ1_S | 50 | 1.5625 | `iq1s_grid[2048]`, uint64 = 8 int8 in {-1,0,1} | per 32: 8-bit idx low + 3 high bits (`qh[ib]>>3l`), 3-bit scale `(qh>>12)&7`, delta sign bit 15; dl = d*(2*ls+1), delta = ±0.125 | dl*(g+delta) |
| IQ1_M | 56 | 1.75 | same grid, 11-bit idx = qs[l] + 3 bits from qh | 3-bit scales packed in the high nibbles of the 4 scale uint16 (`sc[i]`), d = the packed half; two 16-value half-blocks share a 32-value group | dl1/dl2*(g+delta) |
| IQ2_XXS | 66 | 2.0625 | `iq2xxs_grid[256]`, uint64 = 8 values 0..43 | per 32: 8 B = 4 idx + 4 x 7-bit sign fields + 4-bit scale; db = d*(0.5+ls)*0.25; 8th sign = parity of the 7 | db*g*sign |
| IQ2_XS | 74 | 2.3125 | `iq2xs_grid[512]` | per 32: 4 uint16 = 9-bit idx + 7-bit signs; scales[8] give a 4-bit ls per 16 values; db = d*(0.5+ls)*0.25 | db*g*sign |
| IQ2_S | 82 | 2.5625 | `iq2s_grid[1024]` | 10-bit idx = qs byte + 2 bits of qh; signs are 32 separate bytes after qs; 4-bit scales per 16 | db*g*sign |
| IQ3_XXS | 98 | 3.0625 | `iq3xxs_grid[256]`, uint32 = 4 values from the 8-symbol alphabet {4,12,20,28,36,44,52,62} | per 32: 8 idx bytes + 4 B scale/signs (4 x 7-bit sign + 4-bit ls); db = d*(0.5+ls)*0.5 | db*g*sign |
| IQ3_S | 110 | 3.4375 | `iq3s_grid[512]` | 9-bit idx (qs + 1 bit of qh), 32 separate sign bytes, scales[4]: 4-bit ls per 64 values, db = d*(1+2*ls) | db*g*sign |

Dequant reference: `ggml/src/ggml-quants.c` `dequantize_row_iq3_xxs` (2591), `iq2_xxs` (2504), `iq2_xs` (2532),
`iq2_s` (2559), `iq3_s` (2623), `iq1_s` (2666), `iq1_m` (2691). The grids are in `ggml-common.h` (iq2xxs at 560,
iq2xs 627, iq2s 758, iq3xxs 1017, iq3s 1052, iq1s 1135/1650, ksigns table 509). Note the block prefix: the half
`d` is at offset **0** and `qs` at offset 2, so for IQ3_XXS the 32 scale/sign bytes are at 66, not 64.

How the CUDA side does the dot (`ggml/src/ggml-cuda/vecdotq.cuh`):
- `vec_dot_iq3_xxs_q8_1` (1235): per 32 values, 16 code bytes + one `aux32` from `qs + QK_K/16 + iqs/2`; four
  sign fields expanded with `unpack_ksigns` (`s = v ^ (popcount(v)&1)<<7`, then `*0x01010101`), sign applied
  with `__vcmpne4` + `__vsub4`, grid entries fetched from a `__device__` table, 8 dp4a; the 4-bit scale is
  folded as `sumi = (ls*sumi + sumi/2)/2` (integer 0.5 approximation), then `d * d8`.
- `vec_dot_iq2_xxs_q8_1` (1111) / `iq2_xs` (1146) / `iq2_s` (1187) / `iq3_s` (1274) / `iq1_s` (1316) /
  `iq1_m` (1349) are the same recipe; IQ1_S adds a delta term (`ds.y*delta`), IQ1_M keeps two integer sums and
  two float delta sums per 32 and applies the two 3-bit scales at the end. VDR = 2 for IQ2/IQ3, 1 for IQ1.
- MMQ (`mmq-load-tiles.cuh` 1174/1239/1377) dequantizes whole tiles to int8 with the same lookups and grid
  tables, then uses int8 tensor cores; `dequantize.cuh` has the plain per-block dequantizers for the fallback.

## A2. Mapping onto this engine

What exists today (`engine/qwen4/q4_model.cu`, `engine/core/mv.cuh`, `engine/qwen4/q4_kernels.cuh`,
`q4_pf_gemm.cuh`): GGUF types Q8_0/Q4_K/Q5_0/NVFP4/Q5_K/Q6_K/IQ4_XS/IQ4_NL/BF16/F32(+F8), a block relayout into
planes (`k_relayout`), a dequant reference (`deq_chunk`/`deq_hash`), decode matvecs templated on a format struct
(`mv::FQ8/FQ4K/FQ5K/FQ6K/FIQ4XS/FNV4/FBF16` with `load`/`dot`/`deq32`), and prefill tensor-core GEMMs that
dequantize tiles through the same `deq32` (`pfg::GW<FMT,K>`).

Per new type the work is the same five pieces:
1. `base/gguf.h`: type id + `type_bytes` (block size). Done for all seven.
2. `plane_bytes` (model.h) + `k_relayout` case (q4_model.cu): put the codes, scales/signs and `d` in separate
   planes so the decode dot can read them with wide streaming loads. For a 256-value block the natural planes
   are codes [rows][K/4 .. K/2], meta [rows][budget], d [rows][K/256]. IQ3_XXS: K/4, K/8, K/128.
3. `deq_chunk` + `deq_hash` case (bit-exactness check via `q4 deqcheck` + `tools/q4/deq_hash.py`).
4. `mv::FIQ*` format struct: `load(row, kc)` -> a 32-value chunk; `dot` with the q8_1 activation (dp4a +
   sign trick); `deq32` for the prefill/verify paths. Add to `with_fmt`/`with_fmt_e` (q4.cu), `k_mv_seg`,
   and `GW<FMT,K>` + `gemm_fmt` (prefill).
5. Tests: `deqcheck` vs gguf-py, a `bench/iq*` prototype vs llama.cpp + a Q4_K speed reference, `vtest` and
   `chk.sh` to prove the Q4/Q8 paths unchanged.

Effort per type (one experienced person, this code base):
| type | loader + deq | dot | extra | days |
|---|---|---|---|---|
| IQ3_XXS | .25 | .25 | prefill generic, tests | **1 (done)** |
| IQ2_XXS | .25 | .25 | 8-value grid (u64) | 0.5 |
| IQ2_XS | .25 | .3 | 9-bit idx, 2 scales/32 | 0.75 |
| IQ2_S | .3 | .3 | 10-bit idx, separate signs | 1 |
| IQ3_S | .25 | .3 | 1+2ls scale, 512-grid | 1 |
| IQ1_S | .4 | .4 | 2048x u64 grid (16 KB -> shared memory), delta | 1.5 |
| IQ1_M | .4 | .4 | packed 3-bit scales + 11-bit idx | 1.5 |
| integration | | | loader map for the RCO file, KLD runs, prefill exercise, docs | 3 |
Total **~10 days** (~2 weeks with contention). The Qwen4 file also needs the dense tensors' formats (all already
supported) and the token_embd type (BF16 here, IQ4_NL in the UD file) — no blocker.

## A3. IQ3_XXS prototype (this branch)

Code: `F_IQ3_XXS` end to end in the engine; `bench/iq3test.cu` (llama.cpp reference), `bench/iq2probe.cu`
(IQ2_XXS throughput probe only, not engine support).

Method: take the real `blk.0.ffn_gate_exps.weight` (131072 x 2048, Q4_K) from the UD-Q4_K_XL file, dequantize
32,768 rows with llama.cpp's `dequantize_row_q4_K`, requantize with `quantize_row_iq3_xxs_ref`, run the engine
relayout (`mv::iq3_block_to_planes`) and the engine dequant (`mv::iq3_deq32`), compare with
`dequantize_row_iq3_xxs`.

Results (MAXN + `jetson_clocks`, `gpu-run bench`):
- dequant: **0 / 67,108,864 values differ (bit-exact)**.
- matvec (row 0 vs fp64 dot on llama.cpp-dequantized weights, same q8_1 activation): 0.435232 vs 0.435232,
  rows 0-3 max relative error 3.3e-7.
- speed, 32,768 rows x 2048, 300 reps, same 8-warp kernel shape as `k_mv_seg`:

| format | ms | GB/s | ps / weight |
|---|---|---|---|
| Q4_K | 0.213 | 176.9 | 3.17 |
| IQ3_XXS (1 row/warp) | 0.215 | 119.7 | 3.20 |
| IQ3_XXS (2 rows/warp) | 0.206 | 124.7 | 3.07 |
| IQ3_XXS (grid in shared memory) | 0.220 | 117.0 | 3.28 |
| IQ2_XXS probe (1 / 2 rows/warp) | 0.098 / 0.095 | 87.9 / 90.7 | 2.92 / 2.83 |

Interpretation: all of these run at ~310-350 G weight-values/s. Q4_K is DRAM-bound (177 GB/s); IQ3_XXS is bound
by the table lookups (8 per 32 values) at the same per-weight cost. Shared-memory instead of L1 for the 1 KB grid
does not help, 2 rows/warp helps 5 %. IQ2_XXS (4 lookups per 32 values) is 11 % faster per weight, not 2x.
**The IQ ladder therefore reduces bytes but not the matvec time in proportion**; on this GPU the lookup-based
3-bit dot is not cheaper per weight than Q4_K at the DRAM limit.

Caveats: prefill `deq32` for IQ3_XXS compiles but was not exercised (no IQ3 prefill path was run); the full
ladder was not downloadable (see below).

## A-availability: the IQ3_XXS file is not on the box

`/mnt/ssd/models/qwen4-35b-a3b-iq3xxs/` is **empty**; the 20 GiB 62 % aria2 stream in `downloads.log` is
`Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf` (both Q8_0 splits are the only aria2 jobs running, into
`qwen4-35b-a3b-q8/`). So the prototype used real Q4_K rows requantized with llama.cpp's IQ3_XXS quantizer, which
is the same data path the file would take; loading the real file would additionally need every other type in the
allocation (IQ1_M/IQ2_*/IQ3_S), i.e. the full A2 ladder.

## B1. Per-tensor budget allocation with the formats we already have

Baseline (`q4 bytes`, UD-Q4_K_XL): **3,063.7 MB/token**, 21.2 ms, 47.0 t/s. Where it goes:

| class | MB/token | formats | ~ps/weight | ms |
|---|---|---|---|---|
| mixer projections (qkv, q/k/v, out) | 1367 | Q8_0 1363 + BF16 42 | 6.0 | 7.8 |
| experts (8/256) | 668 | Q4_K 227, Q5_K 277, Q6_K 165 | 3.3 | 3.3 |
| head | 417 | Q6_K | 4.6 | 2.3 |
| hyper-connections | 366 | Q8_0 | 6.0 | 2.1 |
| shared expert | 134 | Q8_0 | 6.0 | 0.8 |
| router | 42 | F32->BF16 | 11.3 | 0.6 |
| PLE / indexer | 68 | BF16 | 11.3 | 0.4 |
| glue (norms, GDN, attention, QSA, combine) | | | | ~4.0 |

Cost model (measured on this box): DRAM bound 177 GB/s = 5.65 ps/B; lookup-bound formats ~3.0-3.3 ps/weight;
Q8_0 1.0625 B/w -> 6.0 ps; Q6_K 0.82 -> 4.6; Q5_K 0.6875 -> 3.9; Q4_K 0.5625 -> 3.25; IQ4_XS 0.531 -> 3.0;
NVFP4 0.5625 -> 3.2. Time of a tensor = weights * max(bytes/w * 5.65 ps, 3.0 ps) + share of glue.

Search: `tools/q4/rco_search.py` parses the GGUF tensor directory (shapes and current types; or an
`rco-allocation` text for the types), splits tensors into (class, current format) groups, computes bytes/token
and ms from the cost model, and greedily applies conversions (Q8_0 -> Q6_K/Q5_K/Q4_K/IQ4_XS/NVFP4, Q6_K -> ...,
Q4_K -> IQ4_XS) until a bytes/token budget is met. The KLD term is a ranking weight per format, not a
measurement: the gate is a real engine run (`tools/q4/klcmp.py` vs the FP64 logits, 3 documents: prose 2k, code
2k, chat 1k, full-vocab KL at T=1), which needs a loader override (format per tensor group from a text file,
requantizing the affected tensors from the Q8_0/BF16 values) -- ~2 days of work plus ~1 h of model runs per
candidate. Measured KLD deltas from Basalt's Inkling-2 suite as the prior: Q8_0 dense ~+0.0004, 4-bit dense
+0.003-0.006 per class, so the 2.6-2.8 GB points below should land at +0.003-0.005 KLD on our 0.010 base.

The tool reproduces the baseline exactly (3060 MB, 21.3 ms vs `q4 bytes` 3064 MB and 21.2 ms measured):

| budget | result MB/token | ms | t/s plain | main conversions |
|---|---|---|---|---|
| 2.8 | 2749 | 19.5 | 51.3 | mixer Q8_0 -> Q6_K |
| 2.6 | 2579 | 18.6 | 53.8 | + mixer Q6_K -> Q5_K |
| 2.3 | 2296 | 17.0 | 58.9 | + hc Q8_0 -> Q6_K, mixer Q5_K -> IQ4_XS |
| 1.85 | 1849 | 14.4 | 69.2 | all dense -> IQ4_XS (head, hc, shared, experts) |

With the MTP ratio measured on this build (72.44 / 45.73 = 1.58x, accept 74.4 %, D auto) the 2.6 GB point is ~85 t/s and the 1.85 GB point ~105-110 t/s; the
owner's 2.6-2.8 GB target is reachable **without any new format**, and the ~3 ms it saves is real because those
tensors are DRAM-bound (Q8_0 6.0 ps/weight -> 3.0-4.6). The floor is ~3.0 ps/weight for the dp4a decode dot:
below ~4 bits, bytes stop buying time.

## B2. KV in fp8 / int8

Where it lives (`q4_cfg.h`, `AttState`): per attention layer (layers 3,7,...,39 plus the MTP block = 11)
`k` and `v` are `half[max_ctx][2][256]`; the QSA indexer keeps `ikr` = raw keys `f32[max_ctx][128]` and `ikp` =
pooled keys `f32[max_ctx/4][128]` (normed + roped). At 131,072 positions:

| buffer | bytes | total (11 layers) |
|---|---|---|
| k + v fp16 | 268.4 MB/layer | 2.95 GB |
| ikr f32 | 67.1 MB/layer | 738 MB |
| ikp f32 | 16.8 MB/layer | 184 MB |
| **total** | | **3.87 GB** |

fp8 (E4M3, unit scale, as Basalt `--kv fp8`): k/v 1.47 GB, indexer 461 MB -> **1.93 GB, saves 1.94 GB**.
int8 (signed codes + one fp16 scale per 64 channels = 1.03 B/value, as Basalt `--kv int8`): k/v 1.55 GB,
indexer 475 MB -> saves ~1.85 GB. At 32k the saving is ~0.48 GB; at 262k ~3.9 GB.

Kernel changes: k/v are written by `attn.cuh` (after k RMSNorm + RoPE, and the v projection); the QK dot and the
AV accumulation read them as half. A per-row fp8/int8 cache means: (1) a quantizing store in the write path
(scale = row amax/127 for int8, or unit-scale E4M3 with the k norm bound for fp8), (2) the attention readers
convert code*scale to float in the dot (a `__half2`-pair decode per 2 values, or stage the row to f16 tiles as
Basalt does for the tensor-core reader), (3) the QSA indexer stores `ikr`/`ikp` in the same format and its
scoring kernel decodes in the dot; `k_sc_tok` scans all pooled keys every row, so at 131k the indexer scan is the
place where fp8 also *saves time* (185 MB/token f32 -> 92 MB). The GDN state (2 MB/layer) stays f32.

KLD cost, from Basalt's Inkling-2 measurements (`docs/precision/inkling2.md`, quality suite): fp8 KV takes mean
KLD 0.00304 -> 0.00452 (+0.0015) and int8 0.00304 -> 0.00343 (+0.0004); the tensor-core int8 reader adds another
+0.00011. On our base (0.010 vs FP64) expect roughly +0.001-0.002 (fp8) / +0.0005 (int8). Basalt also notes the
KV format changes which tokens the drafter proposes but not the target's verification; greedy output equals the
plain path only if the draft head sees the same cache.

## B3. Draft vocabulary

Today (`q4_spec.h`, `Engine::make_draft_head`): the 65,536 best-ranked tokens (`--dh-rank`, Ornith ranking) get
Q6_K rows gathered into a separate head; a draft row runs `k_head_r` over 65,536 rows (110 MB, 0.80 ms measured)
and `k_argmax_map` maps back. The full head is 248,320 rows / 417 MB / 2.86 ms. A draft round also pays a verify
pass (R=2: 26.4 ms) and catch-up (0.44 ms).

A restricted vocabulary V costs V*1680 B of head read; at 32,768 rows 55 MB (~0.45 ms, -0.35), at 16,384 27.5 MB
(~0.27 ms, -0.53). The risk is acceptance: greedy accept needs the true argmax in V. The current 65k list covers
89-92 % on code (STATUS: accept 92 % D=1 full head, 89 % 65k). A 32k list plausibly loses 2-4 points of accept
(~0.2-0.3 tokens/round on code), which costs 0.2-0.3 * 8 ms = 2 ms of verify -- much more than the 0.35 ms saved.
So a *smaller head* is not a speed win by itself; it is a memory win. The better variants are (a) a low-rank /
distilled draft head (e.g. 512-dim hidden) so the read is 4x smaller at the same vocabulary, or (b) Basalt's
scheme: screen the listed rows in a cheap format (NVFP4), rescore the best few on the target head, and keep the
selector's rows resident. On our engine (b) would be: NVFP4 draft head (36 B/64 values = 0.5625 B/w, 4x less
than Q6_K) + rescore the top 64 on a Q6_K slice. Expected: 110 MB -> ~37 MB + 64 rows, ~0.3 ms saved per draft
round with no acceptance change (same ordering as the full Q6_K rows if the NVFP4 screen is conservative).

## B4. Basalt's expert placement does not map to Orin

Basalt's placement (VRAM / RAM / peer, `docs/models/inkling2.md`, `docs/precision/inkling2.md`) exists because a
discrete GPU has its own VRAM: an expert either sits in VRAM (fast, limited), in host RAM (CPU-computed, slow),
or on a peer card (NVLink/PCIe). On the Orin there is **one** 61 GB LPDDR5 pool shared by the CPU and the GPU
(`AGENTS.md`: "память общая для CPU и GPU"), the GPU has no private VRAM, and there is no peer device. So:
- "spill an expert to RAM" is meaningless — it is the same memory, at the same bandwidth, whether the GPU or the
  CPU touches it; the only difference is the compute unit.
- "peer" does not exist (one iGPU).
- What does exist: (a) the 61 GB capacity shared by weights, KV, PLE page cache and the OS; (b) the 4 MB L2 that
  a per-token weight stream cannot keep; (c) the page cache, which holds the mmapped PLE table (11.5 GB) and
  would hold weights only if they were mmapped rather than copied to the arena.
So the Orin analogue of Basalt's placement problem is *capacity*: which tensors are resident (arena/KV) vs paged
from NVMe (never acceptable at 14 GB/s). There is no placement speed tradeoff to exploit.

## Files and commands

- `engine/core/mv.cuh`: `Iq3`, `mv_iq3_grid[256]`, `iq3_dot32`, `iq3_deq32`, `iq3_block_to_planes`,
  `FIQ3XXS<K>`, `HasDeq`.
- `engine/qwen4/q4_model.cu`: `F_IQ3_XXS` relayout (98 -> 64+32+2), `deq_chunk`, `deq_hash`.
- `engine/qwen4/q4.cu`, `q4_kernels.cuh`, `q4_pf_gemm.cuh`: dispatch.
- `base/gguf.h`: type ids 16-29 + block sizes; `base/model.h`: `F_IQ3_XXS`, `plane_bytes`.
- `bench/iq3test.cu`: reference/speed prototype. `bench/iq2probe.cu`: IQ2_XXS throughput probe.
- `tools/q4/rco_search.py`: the B1 search (GGUF directory + cost model + greedy allocation).
- Build: `gpu-run build make -f engine/qwen4/Makefile -j6`; prototype:
  `nvcc -O3 -arch=sm_87 -std=c++17 -DMV_SIDE_EVICT_FIRST -Iengine/qwen4 bench/iq3test.cu -o build/q4/iq3test
  -L/mnt/ssd/ref-qwen4-llama/build/bin -lggml-base` (run with `LD_LIBRARY_PATH`).
- Verification: `q4 vtest` 27 PASS / 0 FAIL, `chk.sh` p24 logits and l1024+256 greedy preds identical, code
  plain text identical (T=0/0.7/1.0); `q4 spec -n 96 --temp 0 --check` (code prompt) IDENTICAL 96/96, plain 45.7
  t/s, auto 72.4 t/s (accept 74.4 %), verify R=2/3/4 25.1/28.8/32.4 ms.
