// gdn.cuh — GigaChat4 Gated DeltaNet block, decode path (sm_87). Contract: iface.h (GdnW, GdnState, GdnIO).
//
// One launch per call, one block per value head (32 blocks x 512 threads, 2 blocks per SM). A block:
//   1. issues the loads of its head's 64 KiB of state S_h into registers (32 floats per thread);
//   2. stages the per-token inputs of up to TILE rows in shared memory (the "row record", below): causal conv
//      (4 taps, history from the call's own earlier rows or the [4][8192] ring) + SiLU of the head's 384
//      channels (q and k of key head h/2, v of value head h), L2 norms, q scale 1/sqrt(128), k.q partials,
//      beta = sigmoid(b), decay = exp(a * softplus(alpha + dt_bias));
//   3. runs gdn_core() once per row, in order, with the state in registers (no shared memory, no barrier);
//   4. output stage per row: per-head RMSNorm x norm x sigmoid(z) x 2 -> f32 (optional) and q8_1;
//   5. stores S_h back in place (plain calls) or not at all (speculative calls).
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
#include "iface.h"

#include <cassert>

namespace g4 {
namespace gdn {

constexpr int NT = 512;             // threads per block
constexpr int TILE = 8;             // rows staged in shared memory at a time
constexpr int SPEC_RMAX = 16;       // upper bound accepted by gdn_enqueue_spec (stash is sized by the caller)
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
#ifndef GDN_ST_HINT
#define GDN_ST_HINT 0  // 0: plain store, 1: L2 evict_first, 2: L2 evict_last
#endif
__device__ __forceinline__ float4 ld_state(const float4* p) {
    float4 r;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p), "l"(pol));
    return r;
}
__device__ __forceinline__ void st_state(float4* p, float4 v) {
#if GDN_ST_HINT == 0
    *p = v;
#else
    uint64_t pol;
#if GDN_ST_HINT == 1
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#else
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
                 "f"(v.w), "l"(pol) : "memory");
#endif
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
};

__device__ __forceinline__ void load_S(float4 (&S)[8], const float* base, int rg, int j0) {
#pragma unroll
    for (int m = 0; m < 8; ++m) S[m] = ld_state(reinterpret_cast<const float4*>(base + (rg + 16 * m) * GDN_D + j0));
}
__device__ __forceinline__ void store_S(const float4 (&S)[8], float* base, int rg, int j0) {
#pragma unroll
    for (int m = 0; m < 8; ++m) st_state(reinterpret_cast<float4*>(base + (rg + 16 * m) * GDN_D + j0), S[m]);
}

template <int MODE>
__global__ void __launch_bounds__(NT, 2) k_gdn(Call c) {
    __shared__ __align__(16) Smem sm;
    const int h = blockIdx.x, kh = h >> 1, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int rg = l & 15, j0 = 4 * (2 * w + (l >> 4));
    float* Sh = c.S + (size_t) h * GDN_D * GDN_D;
    float4 S[8];
    load_S(S, Sh, rg, j0);
    const int pos = *c.pos, R = c.R;

    // channel of this thread in the prologue (tid < 384): q / k of key head kh, v of value head h
    const int part = tid >> 7, e = tid & 127;
    const int ch = part == 0 ? kh * GDN_D + e : part == 1 ? GDN_NK * GDN_D + kh * GDN_D + e : 2 * GDN_NK * GDN_D + h * GDN_D + e;
    const bool owner = part == 2 || (h & 1) == 0;   // the one block that writes this channel's ring / raw entries
    float4 cw = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tid < 3 * GDN_D) cw = *reinterpret_cast<const float4*>(c.w.conv + ch * 4);

    for (int r0 = 0; r0 < R; r0 += TILE) {
        const int nr = min(TILE, R - r0);
        // ---- phase a: conv + SiLU, q/k sums of squares, gates
        if (tid < 3 * GDN_D) {
            for (int rr = 0; rr < nr; ++rr) {
                const int r = r0 + rr, p = pos + r;
                const float x = c.proj[(size_t) r * c.stride + ch];
                float hv[3];  // hv[l-1] = input at p - l
#pragma unroll
                for (int lg = 1; lg <= 3; ++lg) {
                    float v = 0.f;
                    if (r - lg >= 0) v = c.proj[(size_t) (r - lg) * c.stride + ch];
                    else if (p - lg >= 0) v = c.ring[((p - lg) & 3) * GDN_QKV + ch];
                    hv[lg - 1] = v;
                }
                float acc = __fmul_rn(cw.x, hv[2]);
                acc = __fmaf_rn(cw.y, hv[1], acc);
                acc = __fmaf_rn(cw.z, hv[0], acc);
                acc = __fmaf_rn(cw.w, x, acc);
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
            const int rr = tid - 3 * GDN_D, r = r0 + rr;
            const float* pr = c.proj + (size_t) r * c.stride;
            const float b = pr[GDN_P_BETA + h], al = __fadd_rn(pr[GDN_P_ALPHA + h], c.w.dt_bias[h]);
            const float sp = al > 20.f ? al : log1pf(expf(al));
            sm.rec[rr][RBETA] = sigm(b);
            sm.rec[rr][RDEC] = expf(__fmul_rn(c.w.a[h], sp));
        }
        __syncthreads();
        // ---- phase b: L2 norms (thread e < 128 owns q_e and k_e), k.q partials
        if (tid < GDN_D) {
            for (int rr = 0; rr < nr; ++rr) {
                const float* rd = sm.red[rr];
                const float sq = __fadd_rn(__fadd_rn(rd[0], rd[1]), __fadd_rn(rd[2], rd[3]));
                const float sk = __fadd_rn(__fadd_rn(rd[4], rd[5]), __fadd_rn(rd[6], rd[7]));
                const float iq = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(sq, EPS)));
                const float ik = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(sk, EPS)));
                const float q = __fmul_rn(__fmul_rn(sm.rec[rr][RQ + tid], iq), INV_SQRT_D);
                const float k = __fmul_rn(sm.rec[rr][RK + tid], ik);
                sm.rec[rr][RQ + tid] = q;
                sm.rec[rr][RK + tid] = k;
                const float kq = wsum(__fmul_rn(k, q));
                if (l == 0) sm.rec[rr][RKQ + w] = kq;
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
        for (int rr = 0; rr < nr; ++rr) gdn_core(S, sm.rec[rr], rg, j0, sm.o[rr]);
        __syncthreads();
        // ---- output: per-head RMSNorm x norm x sigmoid(z) x 2; warps 4q..4q+3 take rows q, q+4
        const int ww = w & 3, j = 32 * ww + l;
        for (int rr = w >> 2; rr < nr; rr += 4) {
            const float o = sm.o[rr][j];
            const float ss = wsum(__fmul_rn(o, o));
            if (l == 0) sm.red3[rr][ww] = ss;
        }
        __syncthreads();
        for (int rr = w >> 2; rr < nr; rr += 4) {
            const int r = r0 + rr;
            const float* rd = sm.red3[rr];
            const float ss = __fadd_rn(__fadd_rn(rd[0], rd[1]), __fadd_rn(rd[2], rd[3]));
            const float rs = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.f / GDN_D), EPS)));
            const float z = c.proj[(size_t) r * c.stride + GDN_P_Z + h * GDN_D + j];
            const float y = __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(sm.o[rr][j], rs), c.w.norm[j]), sigm(z)), 2.f);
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
    if (MODE == M_PLAIN) store_S(S, Sh, rg, j0);
    if (MODE == M_SPEC && h == 0 && tid == 0) {
        int* hdr = reinterpret_cast<int*>(c.spec);
        hdr[0] = pos; hdr[1] = R;
    }
}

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
    // ring: this block's channels (v of head h; q and k of key head h/2 if h is even), accepted rows in order
    if (tid < 3 * GDN_D) {
        const int part = tid >> 7, e = tid & 127, kh = h >> 1;
        if (part == 2 || (h & 1) == 0) {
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

// one token (iface.h): state updated in place, ring row (pos & 3) written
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

}  // namespace g4
