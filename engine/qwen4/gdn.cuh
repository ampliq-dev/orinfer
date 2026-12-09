// gdn.cuh — Qwen4 Gated DeltaNet block (copy of the Ornith-1.5 block; the only change: output gate sigmoid(z)
// instead of SiLU(z)). Ornith header follows.
//
// gdn.cuh — Ornith-1.5 Gated DeltaNet block, decode path (sm_87). Contract: q4_cfg.h (GdnW, GdnState, GdnIO).
//
// COPIED from engine/gigachat4/gdn.cuh (branch g4-decode 941c8c2, merged from g4-gdn) with the arithmetic kept
// bit for bit. Ornith differs in exactly two places (docs/ornith-spec.md §5, DESIGN-ornith.md §2.1):
//   1. key head of value head h: h & 15 ("tiled" value-head order of the GGUF; GigaChat4: h >> 1). Hence the
//      block that owns (writes the ring / stash entries of) the q and k channels of key head kh is block kh
//      (h < 16), not the even block 2 kh.
//   2. output gate: rms(o) * norm * SiLU(z)  (GigaChat4: * sigmoid(z) * 2), SiLU(z) = z * sigmoid(z) rounded as
//      __fmul_rn(z, sigm(z)).
// Everything else (state layout, conv ring, projection layout, q8_1 output, speculation stash, commit) is unchanged;
// the model width (2048) only enters the projection and ssm_out, which are outside this block.
// Original header follows.
//
// gdn.cuh — GigaChat4 Gated DeltaNet block, decode path (sm_87).
//
// One launch per call, one block per value head (32 blocks x 512 threads, 2 blocks per SM). A block:
//   1. stages the first tile's inputs (<= TILE rows) in shared memory with cp.async and waits for them, then
//      issues the loads of its head's 64 KiB of state S_h into registers (32 floats per thread);
//   2. builds the per-token "row record" in shared memory while the state is in flight: causal conv (4 taps,
//      history from the ring, then slid along the call's own rows) + SiLU of the head's 384 channels (q and k
//      of key head h/2, v of value head h), L2 norms, q scale 1/sqrt(128), k.q partials, beta = sigmoid(b),
//      decay = exp(a * softplus(alpha + dt_bias));
//   3. runs gdn_core() once per row, in order, with the state in registers (no shared memory, no barrier);
//   4. stores S_h back in place (plain calls; issued right after the last core) or not at all (speculative);
//   5. output stage per row: per-head RMSNorm x norm x sigmoid(z) x 2 -> f32 (optional) and q8_1.
// Multi-row calls repeat 1-5 (without the state load / store) per tile of TILE rows.
//
// Thread mapping: warp w, lane l; rg = l & 15 (row group), cg = 2w + (l >> 4) (column group). The thread owns
// S[i][j] for i = rg + 16m (m = 0..7), j = 4cg .. 4cg+3: eight float4 of the iface layout (h, i, j) row-major.
// Column sums over i are 8 private FMAs per column followed by a xor butterfly over the 16 lanes that share
// the columns (offsets 1, 2, 4, 8). IEEE addition is commutative, so all 16 lanes hold bit-identical sums.
//
// Per row (spec §5), with S_d = decay * S:
//   ak_j = sum_i S_d[i][j] k_i;  aq_j = sum_i S_d[i][j] q_i;     (one pass over the state)
//   delta_j = beta (v_j - ak_j);  S[i][j] = S_d[i][j] + k_i delta_j;  o_j = aq_j + delta_j (k.q)
// o = S'^T q expanded as S_d^T q + delta (k.q): one reduction pass per row instead of two.
//
// Bit-identity. Every operation of the per-row arithmetic is an explicit round-to-nearest intrinsic
// (__fmul_rn / __fmaf_rn / __fadd_rn / __fdiv_rn / __fsqrt_rn), so the compiler cannot contract or reorder it
// differently in another kernel or another instantiation. A row's result therefore depends only on the row
// record and the incoming state, never on how many rows the launch has, which tile the row is in, or which
// kernel runs it: decode (1 row), a T-row scan (prefill-shaped), speculative rows and the commit replay all
// produce the same bits.
//
// Speculation (DESIGN §5.2, "eager replay", fixed-address S): gdn_enqueue_spec() runs R rows from S without
// storing S or touching the ring, and saves every row record and raw qkv row in the layer's stash
// (GdnState::spec, gdn_spec_bytes(R_max)). gdn_commit(n) (one launch for all layers) replays the first n
// records into S in place, with the same gdn_core(), and writes those n raw rows into the ring. Rejected rows
// leave no trace. Cost: one extra read of S per verify round.
#pragma once
#include "q4_cfg.h"

#include <cassert>

namespace qw {
namespace gdn {

constexpr int NT = 512;             // threads per block
constexpr int TILE = 8;             // rows staged in shared memory at a time
constexpr int SPEC_RMAX = 16;       // upper bound accepted by gdn_enqueue_spec (stash is sized by the caller)
constexpr int GDN_RMAX = 4;         // independent sequences one gdn_enqueue_multi launch can run (rows of its grid)
// row record (floats): q[128] (l2n / sqrt(128)) | k[128] (l2n) | v[128] | beta | decay | k.q partials[4] | pad 2
constexpr int RQ = 0, RK = 128, RV = 256, RBETA = 384, RDEC = 385, RKQ = 386, ROWF = 392;
constexpr int SPEC_HDR = 256;       // stash header bytes: int pos0, int R
constexpr float INV_SQRT_D = 0.08838834764831845f;  // 1/sqrt(128)
constexpr int Q8_VD = GDN_VD + GDN_VD / 8;          // bytes of one q8_1 output row

// stash layout: header | rec[R_max][32][ROWF] f32 | raw[R_max][8192] f32
__host__ __device__ constexpr size_t spec_rec_off() { return SPEC_HDR; }
__host__ __device__ constexpr size_t spec_raw_off(int rmax) { return SPEC_HDR + (size_t) rmax * GDN_NV * ROWF * 4; }

// state memory policy: the state is touched once per token, nothing reuses it before ~2.3 GB of weights
// have streamed past, so it is loaded evict-first and bypasses L1.
__device__ __forceinline__ float4 ld_state(const float4* p) {
    float4 r;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p), "l"(pol));
    return r;
}
__device__ __forceinline__ void st_state(float4* p, float4 v) { *p = v; }  // an L2 evict_first hint measured slower

// phase timing (debug): -DGDN_PROF records %globaltimer at marks, per block, into g_gdn_prof[block][mark]
#ifdef GDN_PROF
__device__ unsigned long long g_gdn_prof[64][8];
#define GMARK(i) do { if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); g_gdn_prof[blockIdx.x][i] = t_; } } while (0)
#else
#define GMARK(i) do {} while (0)
#endif

// asynchronous global -> shared copies (no registers held while the state loads are in flight)
__device__ __forceinline__ void cp4(void* sdst, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((unsigned) __cvta_generic_to_shared(sdst)), "l"(g));
}
__device__ __forceinline__ void cp16(void* sdst, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned) __cvta_generic_to_shared(sdst)), "l"(g));
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// ------------------------------------------------------------------------------------------ the per-row core
// S: this thread's 8 float4 (rows rg + 16m, columns j0..j0+3). rec: the row record (shared memory).
// o: shared [128] or nullptr (replay); written by the rg == 0 lanes.
__device__ __forceinline__ void gdn_core(float4 (&S)[8], const float* rec, int rg, int j0, float* o) {
    const float dec = rec[RDEC], beta = rec[RBETA];
    float ak[4] = {0.f, 0.f, 0.f, 0.f}, aq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float k = rec[RK + rg + 16 * m], q = rec[RQ + rg + 16 * m];
        float* s = reinterpret_cast<float*>(&S[m]);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s[c] = __fmul_rn(s[c], dec);
            ak[c] = __fmaf_rn(s[c], k, ak[c]);
            aq[c] = __fmaf_rn(s[c], q, aq[c]);
        }
    }
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            ak[c] = __fadd_rn(ak[c], __shfl_xor_sync(0xffffffffu, ak[c], off));
            aq[c] = __fadd_rn(aq[c], __shfl_xor_sync(0xffffffffu, aq[c], off));
        }
    }
    const float4 v4 = *reinterpret_cast<const float4*>(rec + RV + j0);
    const float v[4] = {v4.x, v4.y, v4.z, v4.w};
    float d[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) d[c] = __fmul_rn(beta, __fsub_rn(v[c], ak[c]));
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float k = rec[RK + rg + 16 * m];
        float* s = reinterpret_cast<float*>(&S[m]);
#pragma unroll
        for (int c = 0; c < 4; ++c) s[c] = __fmaf_rn(k, d[c], s[c]);
    }
    if (o != nullptr && rg == 0) {
        const float kq = __fadd_rn(__fadd_rn(rec[RKQ], rec[RKQ + 1]), __fadd_rn(rec[RKQ + 2], rec[RKQ + 3]));
        float4 r;
        r.x = __fmaf_rn(d[0], kq, aq[0]); r.y = __fmaf_rn(d[1], kq, aq[1]);
        r.z = __fmaf_rn(d[2], kq, aq[2]); r.w = __fmaf_rn(d[3], kq, aq[3]);
        *reinterpret_cast<float4*>(o + j0) = r;
    }
}

// ------------------------------------------------------------------------------------------ kernel
enum { M_PLAIN = 0, M_SPEC = 1 };

struct Call {
    const float* proj; int stride;     // rows of GDN_PROJ f32, stride in floats
    int R;                             // rows in this call
    const int* pos;                    // position of row 0
    int8_t* out_q8; float* out_f32;    // per row: q8_bytes(4096) bytes / 4096 floats; out_f32 may be null
    float* S; float* ring;
    GdnW w;
    char* spec;                        // M_SPEC: stash
    int spec_rmax;
};

struct Smem {
    float rec[TILE][ROWF];
    float o[TILE][GDN_D];
    float red[TILE][8];                // q/k sum-of-squares warp partials
    float red3[TILE][4];               // output RMS warp partials
    // per-tile inputs, staged with cp.async (for the first tile before the state loads are issued)
    float4 cw[3 * GDN_D];              // conv taps of the 384 channels
    float xt[TILE][3 * GDN_D];         // the tile's pre-conv inputs of the 384 channels
    float ring[4][3 * GDN_D];          // the four ring rows
    float z[TILE][GDN_D];              // the tile's z of this head
    float nrm[GDN_D];
    float b[TILE], al[TILE], dtb, a;
    int pos;
};

__device__ __forceinline__ void load_S(float4 (&S)[8], const float* base, int rg, int j0) {
#pragma unroll
    for (int m = 0; m < 8; ++m) S[m] = ld_state(reinterpret_cast<const float4*>(base + (rg + 16 * m) * GDN_D + j0));
}
__device__ __forceinline__ void store_S(const float4 (&S)[8], float* base, int rg, int j0) {
#pragma unroll
    for (int m = 0; m < 8; ++m) st_state(reinterpret_cast<float4*>(base + (rg + 16 * m) * GDN_D + j0), S[m]);
}

// cp.async of the inputs of rows [r0, r0 + nr): this block's 384 pre-conv channels, its z, beta and alpha
__device__ __forceinline__ void stage(const Call& c, Smem& sm, int r0, int nr, int h, int ch, int tid) {
    for (int rr = 0; rr < nr; ++rr) {
        const float* pr = c.proj + (size_t) (r0 + rr) * c.stride;
        if (tid < 3 * GDN_D) cp4(&sm.xt[rr][tid], pr + ch);
        else cp4(&sm.z[rr][tid - 3 * GDN_D], pr + GDN_P_Z + h * GDN_D + (tid - 3 * GDN_D));
    }
    if (tid < nr) cp4(&sm.b[tid], c.proj + (size_t) (r0 + tid) * c.stride + GDN_P_BETA + h);
    else if (tid >= 32 && tid - 32 < nr) cp4(&sm.al[tid - 32], c.proj + (size_t) (r0 + tid - 32) * c.stride + GDN_P_ALPHA + h);
}

template <int MODE>
__device__ __forceinline__ void gdn_body(const Call& c) {
    __shared__ __align__(16) Smem sm;
    const int h = blockIdx.x, kh = h & (GDN_NK - 1), tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int rg = l & 15, j0 = 4 * (2 * w + (l >> 4));
    float* Sh = c.S + (size_t) h * GDN_D * GDN_D;
    GMARK(0);
    const int R = c.R, nr0 = min(TILE, R);
    // channel of this thread in the prologue (tid < 384): q / k of key head kh, v of value head h
    const int part = tid >> 7, e = tid & 127;
    const int ch = part == 0 ? kh * GDN_D + e : part == 1 ? GDN_NK * GDN_D + kh * GDN_D + e : 2 * GDN_NK * GDN_D + h * GDN_D + e;
    const bool owner = part == 2 || h < GDN_NK;   // the one block that writes this channel's ring / raw entries
    // The first tile's inputs (and all four ring rows, so that no address depends on *pos) are staged in shared
    // memory and waited for BEFORE the 64 KiB of state is requested: under the saturating 2 MiB state read every
    // other request waits for most of it, so issued together they would hold the prologue until the state is in.
    // Arriving first (~1-2 us on an idle memory system), the prologue's arithmetic overlaps the state read.
    if (tid < 3 * GDN_D) {
        cp16(&sm.cw[tid], c.w.conv + ch * 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) cp4(&sm.ring[k][tid], c.ring + k * GDN_QKV + ch);
    } else if (tid == NT - 1) {
        cp4(&sm.dtb, c.w.dt_bias + h);
        cp4(&sm.a, c.w.a + h);
        cp4(&sm.pos, c.pos);
    }
    if (tid < GDN_D) cp4(&sm.nrm[tid], c.w.norm + tid);
    stage(c, sm, 0, nr0, h, ch, tid);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    float4 S[8];
    load_S(S, Sh, rg, j0);
    const int pos = sm.pos;
    const float4 cw = tid < 3 * GDN_D ? sm.cw[tid] : make_float4(0.f, 0.f, 0.f, 0.f);

    // conv history of the next row to stage: inputs at p-1, p-2, p-3 (zero before the sequence start). Loaded
    // from the ring once, then slid along the call's own rows in registers (no reloads of earlier rows).
    float h1 = 0.f, h2 = 0.f, h3 = 0.f;
    if (tid < 3 * GDN_D) {
        if (pos >= 1) h1 = sm.ring[(pos - 1) & 3][tid];
        if (pos >= 2) h2 = sm.ring[(pos - 2) & 3][tid];
        if (pos >= 3) h3 = sm.ring[(pos - 3) & 3][tid];
    }

    for (int r0 = 0; r0 < R; r0 += TILE) {
        const int nr = min(TILE, R - r0);
        if (r0 > 0) {  // the previous tile's readers of xt / z / b / al are all behind a barrier
            stage(c, sm, r0, nr, h, ch, tid);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_all;" ::: "memory");
            __syncthreads();
        }
        // ---- phase a: conv + SiLU, q/k sums of squares, gates
        if (tid < 3 * GDN_D) {
            for (int rr = 0; rr < nr; ++rr) {
                const int r = r0 + rr, p = pos + r;
                const float x = sm.xt[rr][tid];
                float acc = __fmul_rn(cw.x, h3);
                acc = __fmaf_rn(cw.y, h2, acc);
                acc = __fmaf_rn(cw.z, h1, acc);
                acc = __fmaf_rn(cw.w, x, acc);
                h3 = h2; h2 = h1; h1 = x;
                const float y = __fdiv_rn(acc, __fadd_rn(1.f, expf(-acc)));
                sm.rec[rr][tid] = y;    // RQ/RK/RV are 0/128/256: tid indexes the record directly
                if (part < 2) {
                    const float ss = wsum(__fmul_rn(y, y));
                    if (l == 0) sm.red[rr][w] = ss;
                }
                if (owner) {
                    if (MODE == M_SPEC) {
                        float* raw = reinterpret_cast<float*>(c.spec + spec_raw_off(c.spec_rmax));
                        raw[(size_t) r * GDN_QKV + ch] = x;
                    } else if (R == 1) {
                        c.ring[(p & 3) * GDN_QKV + ch] = x;   // rows p-3..p-1 were read above, by every block
                    }
                }
            }
        } else if (tid - 3 * GDN_D < nr) {
            const int rr = tid - 3 * GDN_D;
            const float b = sm.b[rr];
            const float al = __fadd_rn(sm.al[rr], sm.dtb);
            const float sp = al > 20.f ? al : log1pf(expf(al));
            sm.rec[rr][RBETA] = sigm(b);
            sm.rec[rr][RDEC] = expf(__fmul_rn(sm.a, sp));
        }
        GMARK(1);
        __syncthreads();
        GMARK(2);
        // ---- phase b: L2 norms, k.q partials. Thread group g = tid / 128 takes rows g, g+4; within a group
        // thread e owns q_e and k_e and warp (e / 32) writes k.q partial slot e / 32
        {
            const int g = tid >> 7, e = tid & 127, wg = (tid >> 5) & 3;
            for (int rr = g; rr < nr; rr += 4) {
                const float* rd = sm.red[rr];
                const float sq = __fadd_rn(__fadd_rn(rd[0], rd[1]), __fadd_rn(rd[2], rd[3]));
                const float sk = __fadd_rn(__fadd_rn(rd[4], rd[5]), __fadd_rn(rd[6], rd[7]));
                const float iq = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(sq, EPS)));
                const float ik = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(sk, EPS)));
                const float q = __fmul_rn(__fmul_rn(sm.rec[rr][RQ + e], iq), INV_SQRT_D);
                const float k = __fmul_rn(sm.rec[rr][RK + e], ik);
                sm.rec[rr][RQ + e] = q;
                sm.rec[rr][RK + e] = k;
                const float kq = wsum(__fmul_rn(k, q));
                if (l == 0) sm.rec[rr][RKQ + wg] = kq;
            }
        }
        __syncthreads();
        if (MODE == M_SPEC) {  // stash the row records (bit copies) for the commit replay
            float4* dst = reinterpret_cast<float4*>(c.spec + spec_rec_off());
            for (int idx = tid; idx < nr * (ROWF / 4); idx += NT) {
                const int rr = idx / (ROWF / 4), q4 = idx % (ROWF / 4);
                dst[((size_t) (r0 + rr) * GDN_NV + h) * (ROWF / 4) + q4] = reinterpret_cast<const float4*>(sm.rec[rr])[q4];
            }
        }
        // ---- the recurrence, row after row, state in registers
        GMARK(3);
        for (int rr = 0; rr < nr; ++rr) gdn_core(S, sm.rec[rr], rg, j0, sm.o[rr]);
        // the state is final after the last tile's core: start its stores before the output stage
        if (MODE == M_PLAIN && r0 + TILE >= R) store_S(S, Sh, rg, j0);
        __syncthreads();
        GMARK(4);
        // ---- output: per-head RMSNorm x norm x sigmoid(z) (Qwen4); warps 4q..4q+3 take rows q, q+4
        const int ww = w & 3, j = 32 * ww + l;
        float zr[2] = {0.f, 0.f};   // z of this warp's rows (w >> 2) and (w >> 2) + 4, requested first
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int rr = (w >> 2) + 4 * k;
            if (rr < nr) zr[k] = sm.z[rr][j];
        }
        for (int rr = w >> 2; rr < nr; rr += 4) {
            const float o = sm.o[rr][j];
            const float ss = wsum(__fmul_rn(o, o));
            if (l == 0) sm.red3[rr][ww] = ss;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int rr = (w >> 2) + 4 * k, r = r0 + rr;
            if (rr >= nr) break;
            const float* rd = sm.red3[rr];
            const float ss = __fadd_rn(__fadd_rn(rd[0], rd[1]), __fadd_rn(rd[2], rd[3]));
            const float rs = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.f / GDN_D), EPS)));
            const float y = __fmul_rn(__fmul_rn(__fmul_rn(sm.o[rr][j], rs), sm.nrm[j]), sigm(zr[k]));
            if (c.out_f32) c.out_f32[(size_t) r * GDN_VD + h * GDN_D + j] = y;
            // q8_1 (llama.cpp quantize_q8_1 semantics), group h*4 + ww of the 4096-vector
            int8_t* q8 = c.out_q8 + (size_t) r * Q8_VD;
            const float amax = wmax(fabsf(y));
            const float d = amax / 127.f;
            const int q = amax == 0.f ? 0 : (int) roundf(__fdiv_rn(y, d));
            const float qs = wsum((float) q);
            q8[h * GDN_D + j] = (int8_t) q;
            if (l == 0) reinterpret_cast<half2*>(q8 + GDN_VD)[h * 4 + ww] = __floats2half2_rn(d, d * qs);
        }
        // the next tile's phase a/b barriers separate these reads of sm.o / sm.red3 from their next writes
    }
    GMARK(5);
    if (MODE == M_SPEC && h == 0 && tid == 0) {
        int* hdr = reinterpret_cast<int*>(c.spec);
        hdr[0] = pos; hdr[1] = R;
    }
}

template <int MODE>
__global__ void __launch_bounds__(NT, 2) k_gdn(Call c) { gdn_body<MODE>(c); }

// R independent sequences (their own S, conv ring, position and rows) in one launch: block (h, r) runs value head h
// of row r. Per row the arithmetic is exactly gdn_body's (same kernel code, same state), so the results equal R
// separate gdn_enqueue calls; only the launch count and the tail of each 32-block wave are saved.
struct CallR { Call c[GDN_RMAX]; };
template <int MODE>
__global__ void __launch_bounds__(NT, 2) k_gdn_rows(CallR cr) { gdn_body<MODE>(cr.c[blockIdx.y]); }

// ring rows of the last min(R, 4) rows of a multi-row plain call (a 1-row call writes its row itself)
__global__ void k_gdn_ring(const float* proj, int stride, int R, const int* pos, float* ring) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= GDN_QKV) return;
    const int p0 = *pos;
    for (int r = max(0, R - 4); r < R; ++r) ring[((p0 + r) & 3) * GDN_QKV + ch] = proj[(size_t) r * stride + ch];
}

// commit: replay the first n stashed rows of every listed layer into S (in place) and write their raw rows
// into the ring. grid (32 heads, nl layers).
constexpr int COMMIT_MAXL = 32;
struct CommitP {
    float* S[COMMIT_MAXL];
    float* ring[COMMIT_MAXL];
    const char* spec[COMMIT_MAXL];
    int rmax;
    const int* n;
};
__global__ void __launch_bounds__(NT, 2) k_gdn_commit(CommitP P) {
    __shared__ __align__(16) float rec[TILE][ROWF];
    const int h = blockIdx.x, L = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const char* spec = P.spec[L];
    const int* hdr = reinterpret_cast<const int*>(spec);
    const int n = min(*P.n, hdr[1]), pos0 = hdr[0];
    if (n <= 0) return;
    const int rg = l & 15, j0 = 4 * (2 * w + (l >> 4));
    float* Sh = P.S[L] + (size_t) h * GDN_D * GDN_D;
    float4 S[8];
    load_S(S, Sh, rg, j0);
    const float4* src = reinterpret_cast<const float4*>(spec + spec_rec_off());
    for (int r0 = 0; r0 < n; r0 += TILE) {
        const int nr = min(TILE, n - r0);
        for (int idx = tid; idx < nr * (ROWF / 4); idx += NT) {
            const int rr = idx / (ROWF / 4), q4 = idx % (ROWF / 4);
            reinterpret_cast<float4*>(rec[rr])[q4] = src[((size_t) (r0 + rr) * GDN_NV + h) * (ROWF / 4) + q4];
        }
        __syncthreads();
        for (int rr = 0; rr < nr; ++rr) gdn_core(S, rec[rr], rg, j0, nullptr);
        __syncthreads();
    }
    store_S(S, Sh, rg, j0);
    // ring: this block's channels (v of head h; q and k of key head h if h < 16 (Ornith)), accepted rows in order
    if (tid < 3 * GDN_D) {
        const int part = tid >> 7, e = tid & 127, kh = h & (GDN_NK - 1);
        if (part == 2 || h < GDN_NK) {
            const int ch = part == 0 ? kh * GDN_D + e : part == 1 ? GDN_NK * GDN_D + kh * GDN_D + e : 2 * GDN_NK * GDN_D + h * GDN_D + e;
            const float* raw = reinterpret_cast<const float*>(spec + spec_raw_off(P.rmax));
            for (int r = 0; r < n; ++r) P.ring[L][((pos0 + r) & 3) * GDN_QKV + ch] = raw[(size_t) r * GDN_QKV + ch];
        }
    }
}

inline Call mk_call(const GdnW& w, GdnState& st, const float* proj, int stride, int R, const int* pos, int8_t* q8, float* f32) {
    Call c;
    c.proj = proj; c.stride = stride; c.R = R; c.pos = pos; c.out_q8 = q8; c.out_f32 = f32;
    c.S = st.S; c.ring = st.conv; c.w = w; c.spec = (char*) st.spec; c.spec_rmax = 0;
    return c;
}

}  // namespace gdn

// ========================================================================================== public API
inline size_t gdn_scratch_bytes() { return 0; }   // the block keeps nothing between kernels outside GdnState
inline size_t gdn_spec_bytes(int R_max) { return gdn::spec_raw_off(R_max) + (size_t) R_max * GDN_QKV * 4; }

// one token (q4_cfg.h): state updated in place, ring row (pos & 3) written
inline void gdn_enqueue(const GdnW& w, GdnState& st, const GdnIO& io, cudaStream_t s) {
    gdn::k_gdn<gdn::M_PLAIN><<<GDN_NV, gdn::NT, 0, s>>>(gdn::mk_call(w, st, io.proj, GDN_PROJ, 1, io.pos, io.out_q8, io.out_f32));
}

// R consecutive tokens (positions *pos .. *pos+R-1) in one launch, committed: the prefill-shaped scan. proj and
// the outputs are R rows (proj row stride in floats; outputs packed). Bit-identical to R calls of gdn_enqueue.
inline void gdn_enqueue_rows(const GdnW& w, GdnState& st, const float* proj, int stride, int R, const int* pos,
                             int8_t* out_q8, float* out_f32, cudaStream_t s) {
    gdn::k_gdn<gdn::M_PLAIN><<<GDN_NV, gdn::NT, 0, s>>>(gdn::mk_call(w, st, proj, stride, R, pos, out_q8, out_f32));
    if (R > 1) gdn::k_gdn_ring<<<GDN_QKV / 256, 256, 0, s>>>(proj, stride, R, pos, st.conv);
}

// R independent sequences in one launch (R = 2..GDN_RMAX): each row's own S / ring / position / projection row.
inline void gdn_enqueue_multi(const GdnW& w, GdnState* const* sts, const float* const* projs, int stride, int R,
                              int* const* poss, int8_t* const* oq, float* const* of, cudaStream_t s) {
    assert(R >= 1 && R <= gdn::GDN_RMAX);
    gdn::CallR cr{};
    for (int r = 0; r < R; ++r) cr.c[r] = gdn::mk_call(w, *sts[r], projs[r], stride, 1, poss[r], oq[r], of[r]);
    gdn::k_gdn_rows<gdn::M_PLAIN><<<dim3(GDN_NV, R), gdn::NT, 0, s>>>(cr);
}

// R speculative tokens (R <= R_max of the stash): outputs for every row; S and the ring are not modified; the
// row records go to st.spec. Must be followed by gdn_commit before this layer's next call.
inline void gdn_enqueue_spec(const GdnW& w, GdnState& st, int R_max, const float* proj, int stride, int R,
                             const int* pos, int8_t* out_q8, float* out_f32, cudaStream_t s) {
    assert(st.spec && R >= 1 && R <= R_max && R_max <= gdn::SPEC_RMAX);
    gdn::Call c = gdn::mk_call(w, st, proj, stride, R, pos, out_q8, out_f32);
    c.spec_rmax = R_max;
    gdn::k_gdn<gdn::M_SPEC><<<GDN_NV, gdn::NT, 0, s>>>(c);
}

// commit the first *n_accept (device int, 0..R) rows of the last speculative call of each of the nl layers
// (one launch). n = 0 leaves the layer untouched.
inline void gdn_commit(GdnState* const* layers, int nl, int R_max, const int* n_accept, cudaStream_t s) {
    assert(nl >= 1 && nl <= gdn::COMMIT_MAXL);
    gdn::CommitP P{};
    for (int i = 0; i < nl; ++i) { P.S[i] = layers[i]->S; P.ring[i] = layers[i]->conv; P.spec[i] = (const char*) layers[i]->spec; }
    P.rmax = R_max; P.n = n_accept;
    gdn::k_gdn_commit<<<dim3(GDN_NV, nl), gdn::NT, 0, s>>>(P);
}

// checkpoint = S (2 MiB) + conv ring (128 KiB), plain copies (there is never pending state outside a
// spec -> commit pair). Restore at the same position as the save (ring rows are indexed by p & 3).
constexpr size_t GDN_CKPT_BYTES = GDN_S_BYTES + GDN_CONV_BYTES;
inline void gdn_save(const GdnState& st, void* dst, cudaStream_t s) {
    CK(cudaMemcpyAsync(dst, st.S, GDN_S_BYTES, cudaMemcpyDeviceToDevice, s));
    CK(cudaMemcpyAsync((char*) dst + GDN_S_BYTES, st.conv, GDN_CONV_BYTES, cudaMemcpyDeviceToDevice, s));
}
inline void gdn_restore(GdnState& st, const void* src, cudaStream_t s) {
    CK(cudaMemcpyAsync(st.S, src, GDN_S_BYTES, cudaMemcpyDeviceToDevice, s));
    CK(cudaMemcpyAsync(st.conv, (const char*) src + GDN_S_BYTES, GDN_CONV_BYTES, cudaMemcpyDeviceToDevice, s));
}

}  // namespace qw
