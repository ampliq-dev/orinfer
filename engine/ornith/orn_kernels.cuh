// orn_kernels.cuh — Ornith-1.5 decode kernels outside the two mixers (sm_87, one token). Adapted from
// engine/gigachat4/g4_kernels.cuh (branch g4-decode 941c8c2).
//
// Norms. Ornith has only plain RMSNorm (two per layer + the output norm; spec §4): y = x * rs * w,
// rs = 1/sqrt(mean(x^2) + 1e-6), w = (1 + w_hf) as stored. The kernel that updates the residual stream x (embedding,
// output projection, expert down projection) adds its rows to x itself and writes, per block, the partial sum of
// x_new^2 over its rows ("partials", one float per block). The next norm is a finish kernel (16 blocks of 128
// threads) that sums all partials in a fixed order, then writes q8_1 of y (and its f32 copy when asked). Every
// residual update costs: producer (+ residual + partials) -> finish. (GigaChat4's GatedNorm needed a post- and a
// pre-finish per update.)
#pragma once
#include "orn_model.h"
#include "../core/mv.cuh"

namespace orn {
// pipeline kernels in orn::dec so that their names cannot collide with the mixers' own helpers (gdn.cuh, attn.cuh)
namespace dec {

using namespace ink;  // F_* formats

constexpr int NT_N = 128;          // finish kernels: threads per block = elements per block
constexpr int N_B = E / NT_N;      // 16 blocks for a 2048-vector
constexpr int MAX_PARTS = 512;
constexpr int ACT_E = q8_bytes(E), ACT_V = q8_bytes(GDN_VD), ACT_D = q8_bytes(FF);

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

// q8_1 of one 32-element group held one value per lane (llama.cpp quantize_q8_1: d = amax/127, q = round(v/d))
__device__ __forceinline__ void q8_group(int8_t* dst, int K, int grp, float v) {
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.f;
    const int q = amax == 0.f ? 0 : (int) roundf(v / d);
    const float sum = warp_sum((float) q);
    dst[grp * 32 + (threadIdx.x & 31)] = (int8_t) q;
    if ((threadIdx.x & 31) == 0) reinterpret_cast<half2*>(dst + K)[grp] = __floats2half2_rn(d, d * sum);
}

// ------------------------------------------------------------------------------------------ scratch
struct Scr {
    int *pos, *rpos, *tok, *pred;
    float* x;                 // residual stream [E]
    float *partA, *partB;     // [MAX_PARTS] partial sums of x^2 (A: embedding / FFN down, B: output projection)
    int8_t* actE;             // q8_1 of the normalized E-vector feeding a matvec
    float* xnf;               // f32 of the same (router input, dumps)
    float* proj;              // concatenated projection output [PROJ_MAX]
    int8_t* actV;             // q8_1 [4096] mixer output
    float* vf;                // f32 [4096] mixer output
    float* m;                 // [E] output projection / FFN output (before the residual add; dumps)
    float* logit_r;           // [NEXP + 1] router logits | shared-expert gate logit
    int* ids; float* wts;     // [TOPK], [NSLOT] (slot 8 = sigmoid of the shared-expert gate)
    int* ticket;              // [4] last-block counters (self-resetting)
    int8_t* actD;             // [NSLOT][ACT_D] q8_1 down inputs
    float* actDf;             // [NSLOT][FF] f32 down inputs (FP8 path)
    float* hout;              // [E] output-normed state (MTP input)
    float* logits;            // [VOCAB]
    float* bmax; int* bidx;   // argmax partials
    const int* forced;        // [T][NL][TOPK] forced expert ids by position, or nullptr
    float* dnS;               // [NSLOT][E] per-slot down rows (FP8 path, k_ffn_dn_f8_slots)
};

// block sum (fixed order) of one value per thread, NW warps; result valid in thread 0
template <int NW>
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float sh[NW];
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 0; w < NW; ++w) r += sh[w];
    }
    return r;
}

// ------------------------------------------------------------------------------------------ embedding
// x = token_embd[tok] (Q4_K row, dequantized as ggml does); partials of x^2 -> partA (N_B blocks)
__global__ void __launch_bounds__(NT_N) k_embed(Scr s, WQ emb) {
    const int i = blockIdx.x * NT_N + threadIdx.x;
    const long row = *s.tok;
    const int sb = i / 256, j = (i % 256) / 32, l = i % 32;
    const uint8_t* meta = (const uint8_t*) emb.p[1] + (row * (E / 256) + sb) * 16;
    const uint8_t* qs = (const uint8_t*) emb.p[0] + (row * (E / 256) + sb) * 128 + (j >> 1) * 32;
    const float d = __half2float(*(const half*) meta), dmin = __half2float(*(const half*) (meta + 2));
    int sc, m;
    mv::q4k_sm(j, meta + 4, sc, m);
    const int c = (j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF);
    const float v = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) sc), (float) c), __fmul_rn(dmin, (float) m));
    s.x[i] = v;
    const float p = block_sum<NT_N / 32>(v * v);
    if (threadIdx.x == 0) s.partA[blockIdx.x] = p;
}

// ------------------------------------------------------------------------------------------ RMSNorm finish
// y = x * rs * w with rs from nparts partials of x^2 (summed in the same fixed order by every block) -> q8_1 act
// (+ f32 yf if non-null)
__global__ void __launch_bounds__(NT_N) k_norm(const float* __restrict__ x, const float* __restrict__ parts, int nparts,
                                              const float* __restrict__ w, int8_t* act, float* yf) {
    __shared__ float sh[NT_N / 32];
    __shared__ float rs_sh;
    const int t = threadIdx.x;
    float a = 0.f;
    for (int p = t; p < nparts; p += NT_N) a += __ldcg(parts + p);
    a = warp_sum(a);
    if ((t & 31) == 0) sh[t >> 5] = a;
    __syncthreads();
    if (t == 0) rs_sh = rsqrtf(((sh[0] + sh[1]) + (sh[2] + sh[3])) / (float) E + EPS);
    __syncthreads();
    const int i = blockIdx.x * NT_N + t;
    const float y = x[i] * rs_sh * w[i];
    if (yf) yf[i] = y;
    q8_group(act, E, i / 32, y);
}

// ------------------------------------------------------------------------------------------ projections
// concatenated projection over row segments (formats Q4_K / Q6_K, K = E), one q8_1 activation, f32 out
struct SegP {
    int nseg; int blk0[MAX_SEG + 1]; int row0[MAX_SEG]; WQ w[MAX_SEG];
    const int8_t* a; float* y;
};
constexpr int SEG_NW = 8;
template <class F>
__device__ __forceinline__ void seg_rows(const F& f, int lb, int rows, const int8_t* a, float* __restrict__ y) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int wg = lb * SEG_NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    float out[RPW];
    mv::warp_rows<F, E, RPW>(f, (long) wg * RPW, mv::Act<E>{a}, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i && wg * RPW + i < rows) y[wg * RPW + i] = out[i];
}
__global__ void __launch_bounds__(SEG_NW * 32) k_mv_seg(SegP P) {
    int s = 0;
    while (s + 1 < P.nseg && (int) blockIdx.x >= P.blk0[s + 1]) ++s;
    const WQ& w = P.w[s];
    const int lb = blockIdx.x - P.blk0[s];
    float* y = P.y + P.row0[s];
    if (w.fmt == F_Q4_K) seg_rows(mv::FQ4K<E>::mk(w.p[0], w.p[1], 0, 0), lb, w.rows, P.a, y);
    else if (w.fmt == F_Q8_0) seg_rows(mv::FQ8<E>::mk(w.p[0], w.p[1], 0, 0), lb, w.rows, P.a, y);
    else if (w.fmt == F_Q6_K) seg_rows(mv::FQ6K<E>::mk(w.p[0], w.p[1], w.p[2], w.p[3]), lb, w.rows, P.a, y);
}
inline int seg_blocks(const WQ& w) { const int rpw = mv::rpw_for(E / 32); return (w.rows + SEG_NW * rpw - 1) / (SEG_NW * rpw); }

// rows of a producer: m[r] = v (dumps), x[r] += v; returns this thread's contribution to the partial of x_new^2
// output projection (E rows, K inputs, q8_1 activation): m = W a; x += m; partials of x^2 per block
template <class F, int K, int NW>
__global__ void __launch_bounds__(NW * 32) k_mv_res(F f, const int8_t* a, float* __restrict__ m, float* __restrict__ x, float* parts) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    float out[RPW];
    mv::warp_rows<F, K, RPW>(f, row0, mv::Act<K>{a}, out);
    float p = 0.f;
#pragma unroll
    for (int i = 0; i < RPW; ++i)
        if (lane == i) { m[row0 + i] = out[i]; const float xn = x[row0 + i] + out[i]; x[row0 + i] = xn; p = xn * xn; }
    p = block_sum<NW>(p);
    if (threadIdx.x == 0) parts[blockIdx.x] = p;
}

// Q4_K output projection against an f32 activation (no q8_1 rounding of the input; GigaChat4's k_mv_part_q4kf,
// same chunk arithmetic), with the residual add and partials as k_mv_res
template <int K, int NW>
__global__ void __launch_bounds__(NW * 32) k_mv_res_q4kf(WQ w, const float* __restrict__ xin, float* __restrict__ m, float* __restrict__ x,
                                                         float* parts) {
    constexpr int CPR = K / 32, IT = CPR / 32;
    static_assert(CPR % 32 == 0, "K multiple of 1024");
    __shared__ float xs[K];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * NW + warp;
    const uint8_t* qs = (const uint8_t*) w.p[0];
    const uint8_t* meta = (const uint8_t*) w.p[1];
    int4 c[IT], mm[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int kc = lane + 32 * it;
        c[it] = mv::ldg_stream(reinterpret_cast<const int4*>(qs + (size_t) row * (K / 2)) + kc);
        mm[it] = __ldg(reinterpret_cast<const int4*>(meta + (size_t) row * (K / 256) * 16) + (kc >> 3));
    }
    __shared__ float gs[K / 16];
    for (int i = threadIdx.x; i < K; i += NW * 32) xs[i] = xin[i];
    __syncthreads();
    for (int gi = threadIdx.x; gi < K / 16; gi += NW * 32) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) a += xs[gi * 16 + k];
        gs[gi] = a;
    }
    __syncthreads();
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int kc = lane + 32 * it, sb = kc >> 3, j = (kc & 7) >> 1, h = kc & 1;
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(&mm[it]) + 4;
        int s0, m0, s1, m1;
        mv::q4k_sm(2 * j, sc, s0, m0);
        mv::q4k_sm(2 * j + 1, sc, s1, m1);
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&mm[it].x));
        const int ol = sb * 256 + 64 * j + 16 * h, oh = ol + 32;
        const float4* xl = reinterpret_cast<const float4*>(xs + ol);
        const float4* xh = reinterpret_cast<const float4*>(xs + oh);
        const uint32_t cw[4] = {(uint32_t) c[it].x, (uint32_t) c[it].y, (uint32_t) c[it].z, (uint32_t) c[it].w};
        float dl = 0.f, dh = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 a = xl[q], b = xh[q];
            const uint32_t ww = cw[q];
            dl += (float) (ww & 0xF) * a.x + (float) ((ww >> 8) & 0xF) * a.y + (float) ((ww >> 16) & 0xF) * a.z + (float) ((ww >> 24) & 0xF) * a.w;
            dh += (float) ((ww >> 4) & 0xF) * b.x + (float) ((ww >> 12) & 0xF) * b.y + (float) ((ww >> 20) & 0xF) * b.z + (float) (ww >> 28) * b.w;
        }
        acc += dm.x * ((float) s0 * dl + (float) s1 * dh) - dm.y * ((float) m0 * gs[ol / 16] + (float) m1 * gs[oh / 16]);
    }
    acc = warp_sum(acc);
    float p = 0.f;
    if (lane == 0) { m[row] = acc; const float xn = x[row] + acc; x[row] = xn; p = xn * xn; }
    p = block_sum<NW>(p);
    if (threadIdx.x == 0) parts[blockIdx.x] = p;
}

// The same with R rows per warp and the activation read through L1 (no shared-memory staging): lane kc owns chunk
// kc of every row, so its 32 activation values (and their two 16-value sums for the dmin terms) are loaded once and
// used for R rows. Grid E / (NW * R).
template <int K, int NW, int R>
__global__ void __launch_bounds__(NW * 32) k_mv_res_f32(WQ w, const float* __restrict__ xin, float* __restrict__ m, float* __restrict__ x,
                                                        float* parts) {
    constexpr int CPR = K / 32, IT = CPR / 32;
    static_assert(CPR % 32 == 0, "K multiple of 1024");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * R;
    const uint8_t* qs = (const uint8_t*) w.p[0];
    const uint8_t* meta = (const uint8_t*) w.p[1];
    int4 c[R][IT], mm[R][IT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            const int kc = lane + 32 * it;
            c[r][it] = mv::ldg_stream(reinterpret_cast<const int4*>(qs + (size_t) (row0 + r) * (K / 2)) + kc);
            mm[r][it] = __ldg(reinterpret_cast<const int4*>(meta + (size_t) (row0 + r) * (K / 256) * 16) + (kc >> 3));
        }
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int kc = lane + 32 * it, sb = kc >> 3, j = (kc & 7) >> 1, h = kc & 1;
        const int ol = sb * 256 + 64 * j + 16 * h, oh = ol + 32;
        float4 xl[4], xh[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) { xl[q] = __ldg(reinterpret_cast<const float4*>(xin + ol) + q); xh[q] = __ldg(reinterpret_cast<const float4*>(xin + oh) + q); }
        float gl = 0.f, gh = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) { gl += (xl[q].x + xl[q].y) + (xl[q].z + xl[q].w); gh += (xh[q].x + xh[q].y) + (xh[q].z + xh[q].w); }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(&mm[r][it]) + 4;
            int s0, m0, s1, m1;
            mv::q4k_sm(2 * j, sc, s0, m0);
            mv::q4k_sm(2 * j + 1, sc, s1, m1);
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&mm[r][it].x));
            const uint32_t cw[4] = {(uint32_t) c[r][it].x, (uint32_t) c[r][it].y, (uint32_t) c[r][it].z, (uint32_t) c[r][it].w};
            float dl = 0.f, dh = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t ww = cw[q];
                dl += (float) (ww & 0xF) * xl[q].x + (float) ((ww >> 8) & 0xF) * xl[q].y + (float) ((ww >> 16) & 0xF) * xl[q].z + (float) ((ww >> 24) & 0xF) * xl[q].w;
                dh += (float) ((ww >> 4) & 0xF) * xh[q].x + (float) ((ww >> 12) & 0xF) * xh[q].y + (float) ((ww >> 20) & 0xF) * xh[q].z + (float) (ww >> 28) * xh[q].w;
            }
            acc[r] += dm.x * ((float) s0 * dl + (float) s1 * dh) - dm.y * ((float) m0 * gl + (float) m1 * gh);
        }
    }
    float p = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float a = warp_sum(acc[r]);
        if (lane == r) { m[row0 + r] = a; const float xn = x[row0 + r] + a; x[row0 + r] = xn; p = xn * xn; }
    }
    p = block_sum<NW>(p);
    if (threadIdx.x == 0) parts[blockIdx.x] = p;
}
constexpr int OF_NW = 8, OF_R = 4, OF_BLOCKS = E / (OF_NW * OF_R);   // 64 blocks: partial count of k_mv_res_f32

// ------------------------------------------------------------------------------------------ router
// 256 x 2048 BF16 (exact copy of the F32 tensor) + the shared-expert gate (F32 2048-vector) as row 256, f32
// activation xnf; one warp per row. The last block picks the top 8 by logit (= by softmax probability; ties: lower
// id), weights = softmax over the 8 picked logits (= p_k / sum of the 8 p_k, spec §7), slot 8 = sigmoid(gate logit).
// Forced ids (by position) replace the choice; their weights are computed the same way.
constexpr int RT_NW = 8, RT_ROWS = NEXP + 1, RT_BLOCKS = (RT_ROWS + RT_NW - 1) / RT_NW;
__global__ void __launch_bounds__(RT_NW * 32) k_router(Scr s, const uint16_t* __restrict__ W, const float* __restrict__ shg, int il) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RT_NW + warp;
    if (row < NEXP) {
        const uint4* w = reinterpret_cast<const uint4*>(W + (size_t) row * E);
        constexpr int IT = E / 8 / 32;   // 8 uint4 (64 values) per lane
        uint4 wv[IT];
#pragma unroll
        for (int k = 0; k < IT; ++k) wv[k] = __ldg(w + lane + 32 * k);
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < IT; ++k) {
            const float4* xp = reinterpret_cast<const float4*>(s.xnf + (lane + 32 * k) * 8);
            const float4 x0 = xp[0], x1 = xp[1];
            const uint32_t u[4] = {wv[k].x, wv[k].y, wv[k].z, wv[k].w};
            a += __uint_as_float(u[0] << 16) * x0.x + __uint_as_float(u[0] & 0xFFFF0000u) * x0.y +
                 __uint_as_float(u[1] << 16) * x0.z + __uint_as_float(u[1] & 0xFFFF0000u) * x0.w +
                 __uint_as_float(u[2] << 16) * x1.x + __uint_as_float(u[2] & 0xFFFF0000u) * x1.y +
                 __uint_as_float(u[3] << 16) * x1.z + __uint_as_float(u[3] & 0xFFFF0000u) * x1.w;
        }
        a = warp_sum(a);
        if (lane == 0) s.logit_r[row] = a;
    } else if (row == NEXP) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < E / 4 / 32; ++k) {
            const float4 g = __ldg(reinterpret_cast<const float4*>(shg) + lane + 32 * k);
            const float4 x = reinterpret_cast<const float4*>(s.xnf)[lane + 32 * k];
            a += g.x * x.x + g.y * x.y + g.z * x.z + g.w * x.w;
        }
        a = warp_sum(a);
        if (lane == 0) s.logit_r[row] = a;
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(s.ticket, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (!last || warp) return;
    __threadfence();
    constexpr int PL = NEXP / 32;  // 8 logits per lane
    float lg[PL], sel[PL];
#pragma unroll
    for (int j = 0; j < PL; ++j) { lg[j] = __ldcg(s.logit_r + lane * PL + j); sel[j] = lg[j]; }
    int ids[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY; int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < PL; ++j) if (sel[j] > bv) { bv = sel[j]; bi = lane * PL + j; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        ids[k] = bi;
#pragma unroll
        for (int j = 0; j < PL; ++j) if (lane * PL + j == bi) sel[j] = -INFINITY;
    }
    if (s.forced) {
        const int* f = s.forced + ((size_t) *s.pos * NL + il) * TOPK;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) ids[k] = f[k];
    }
    if (lane == 0) {
        float l8[TOPK], mx = -INFINITY, sum = 0.f;
        for (int k = 0; k < TOPK; ++k) { l8[k] = __ldcg(s.logit_r + ids[k]); mx = fmaxf(mx, l8[k]); }
        for (int k = 0; k < TOPK; ++k) { l8[k] = expf(l8[k] - mx); sum += l8[k]; }
        for (int k = 0; k < TOPK; ++k) { s.ids[k] = ids[k]; s.wts[k] = l8[k] / sum; }
        s.wts[TOPK] = sigm(__ldcg(s.logit_r + NEXP));
        *s.ticket = 0;
    }
}

// ------------------------------------------------------------------------------------------ FFN
// gate/up of NSLOT slots (slot k < TOPK: routed expert ids[k] of the banks; slot TOPK: the shared expert), SwiGLU
// (no clamp), q8_1 of the down input. Block: 16 warps x 2 rows = one q8_1 group of 32 down inputs.
constexpr int GU_NW = 16;
template <class F, int FW>
__global__ void __launch_bounds__(GU_NW * 32, 2) k_ffn_gu(F g, F u, F gs, F us, const int8_t* a, const int* ids, int8_t* actD) {
    constexpr int RPW = 2;
    constexpr int ACT = q8_bytes(FW);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slot = blockIdx.y;
    const bool sh = slot == TOPK;
    const long row0 = (sh ? 0 : (long) ids[slot] * FW) + blockIdx.x * 32 + warp * RPW;
    const F fg = sh ? gs : g;
    const F fu = sh ? us : u;
    mv::Tile<F, RPW> tg, tu;
    mv::tile_load<F, E, RPW>(fg, row0, tg);
    mv::tile_load<F, E, RPW>(fu, row0, tu);
    float og[RPW], ou[RPW];
    mv::tile_dot<F, E, RPW>(fg, tg, mv::Act<E>{a}, og);
    mv::tile_dot<F, E, RPW>(fu, tu, mv::Act<E>{a}, ou);
    __shared__ float v[32];
    if (lane < RPW) v[warp * RPW + lane] = silu(lane ? og[1] : og[0]) * (lane ? ou[1] : ou[0]);
    __syncthreads();
    if (warp == 0) q8_group(actD + slot * ACT, FW, blockIdx.x, v[lane]);
}

// down of NSLOT slots summed in slot order, weighted by wts[slot] (slot 8: the shared expert's sigmoid gate) into
// m[E]; x += m; partials of x^2 per block
template <class F, int FW, int NW>
__global__ void __launch_bounds__(NW * 32) k_ffn_dn(F d, F ds, const int8_t* actD, const int* ids, const float* wts, float* __restrict__ m,
                                                    float* __restrict__ x, float* parts) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    constexpr int ACT = q8_bytes(FW);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    float acc[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) acc[i] = 0.f;
    for (int sl = 0; sl < NSLOT; ++sl) {
        const bool sh = sl == TOPK;
        mv::Tile<F, RPW> t;
        mv::tile_load<F, FW, RPW>(sh ? ds : d, (sh ? 0 : (long) ids[sl] * E) + row0, t);
        float out[RPW];
        mv::tile_dot<F, FW, RPW>(sh ? ds : d, t, mv::Act<FW>{actD + sl * ACT}, out);
        const float wt = wts[sl];
#pragma unroll
        for (int i = 0; i < RPW; ++i) acc[i] += wt * out[i];
    }
    float p = 0.f;
#pragma unroll
    for (int i = 0; i < RPW; ++i)
        if (lane == i) { m[row0 + i] = acc[i]; const float xn = x[row0 + i] + acc[i]; x[row0 + i] = xn; p = xn * xn; }
    p = block_sum<NW>(p);
    if (threadIdx.x == 0) parts[blockIdx.x] = p;
}

// ------------------------------------------------------------------------------------------ head, argmax
constexpr int HEAD_NW = 8;
template <class F>
__global__ void __launch_bounds__(HEAD_NW * 32) k_head(F f, const int8_t* a, float* __restrict__ y) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int row0 = (blockIdx.x * HEAD_NW + (threadIdx.x >> 5)) * RPW;
    if (row0 >= VOCAB) return;
    float out[RPW];
    mv::warp_rows<F, E, RPW>(f, row0, mv::Act<E>{a}, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i)
        if (lane == i && row0 + i < VOCAB) y[row0 + i] = out[i];   // no soft-cap (spec §3)
}

constexpr int AM_BLOCKS = 64;
// greedy argmax over VOCAB (ties: lower id); the last block writes pred and, if feed, tok; advances pos
__global__ void __launch_bounds__(256) k_argmax(Scr s, int feed, int advance) {
    const int per = (VOCAB + AM_BLOCKS - 1) / AM_BLOCKS;
    const int b0 = blockIdx.x * per, b1 = min(b0 + per, VOCAB);
    float bv = -INFINITY; int bi = 1 << 30;
    for (int i = b0 + threadIdx.x; i < b1; i += 256) { const float v = s.logits[i]; if (v > bv) { bv = v; bi = i; } }
    __shared__ float sv[256]; __shared__ int si[256]; __shared__ int last;
    sv[threadIdx.x] = bv; si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if (threadIdx.x < o) {
            const float ov = sv[threadIdx.x + o]; const int oi = si[threadIdx.x + o];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) { sv[threadIdx.x] = ov; si[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { s.bmax[blockIdx.x] = sv[0]; s.bidx[blockIdx.x] = si[0]; }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(s.ticket + 1, 1) == AM_BLOCKS - 1;
    __syncthreads();
    if (!last || threadIdx.x) return;
    __threadfence();
    float v = -INFINITY; int id = 1 << 30;
    for (int b = 0; b < AM_BLOCKS; ++b) {
        const float ov = __ldcg(s.bmax + b); const int oi = __ldcg(s.bidx + b);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    *s.pred = id;
    if (feed) *s.tok = id;
    if (advance) { *s.pos += 1; *s.rpos += 1; }
    s.ticket[1] = 0;
}

// position advance of a prompt step without the head
__global__ void k_advance(int* pos, int* rpos) { *pos += 1; *rpos += 1; }

}  // namespace dec
}  // namespace orn
