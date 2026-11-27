// g4_kernels.cuh — GigaChat4 decode kernels outside the attention blocks (sm_87, one token).
//
// GatedNorm is split across kernels (DESIGN-gigachat4 §2.2): the kernel that produces a vector v writes, per
// block, the partial sums of v^2 and of the 16 gate dots up[r] . (w ⊙ v) over the block's slice of v
// ("partials", 17 floats per block); a finish kernel (20 blocks of 128 threads for d = 2560) sums all partials
// in a fixed order, forms u = silu(rs * dots), computes its slice of g = sigmoid(down · u) and writes
// y = 2 * v * rs * w * g. A post-norm finish adds y to the residual stream and emits the partials of the next
// norm, so every residual update costs: producer (with partials) -> post finish -> pre finish.
#pragma once
#include "g4_model.h"
#include "../core/mv.cuh"

namespace g4 {
// decode-pipeline kernels live in g4::dec so that their names (Scr, warp_sum, silu, ...) cannot collide with the
// attention blocks' own helpers in gdn.cuh / mla.cuh
namespace dec {

using namespace ink;  // F_* formats

constexpr int NP = 17;            // partial floats per block: 16 gate dots + sum of squares
constexpr int GN_T = 128;         // finish kernels: threads per block = elements per block
constexpr int GN_B = E / GN_T;    // 20 blocks for a 2560-vector
constexpr int MAX_PARTS = 512;
constexpr int ACT_E = q8_bytes(E), ACT_V = q8_bytes(GDN_VD), ACT_D = q8_bytes(FF), ACT_D0 = q8_bytes(FF0);

// Decode scheduling options (bit mask). Every option leaves each value bit-identical to the plain sequence (checked
// with g4pf dreg, which runs several masks in one process); they only change what runs concurrently or which kernel
// boundary is removed. Measured (tg128, exclusive, 2026-11-27): none pays. FP8 27.56 ms plain; SIDE +0.29, FIN2 +0.01,
// DNSUM +0.23, SIDE+FIN2+DNSUM +0.40, all + PF (0.5 / 1 / 2 MB) +1.2 to +2.4; Q4_K_M 16.13 plain, SIDE+FIN2 +0.69, all +
// PF +1.0. Default: 0 (the plain sequence). Env G4_OPT=<mask> or g4pf dreg --opts selects others. Candidates for removal.
enum : int {
    OPT_SIDE = 1,     // MoE layers: shared expert (gate/up + down) on a second captured stream beside router + routed experts
    OPT_FIN2 = 2,     // post finish + next pre finish in one kernel (20-block barrier) instead of two launches
    OPT_DNSUM = 4,    // FP8 / Q8_0 MoE down: the last of the nine slot blocks of a row tile does the slot sum + partials
    OPT_PF = 8,       // during compute-bound kernels, a third stream loads the leading bytes of the next weight kernel into L2
    OPT_ALL = 15
};
inline int& g4opt() { static int v = getenv("G4_OPT") ? atoi(getenv("G4_OPT")) : 0; return v; }
// OPT_PF: bytes loaded per gap (KiB) and the L2 policy of those loads (1 = evict_last, 0 = normal)
inline int& g4pf_kb() { static int v = getenv("G4_PF_KB") ? atoi(getenv("G4_PF_KB")) : 1024; return v; }
inline int& g4pf_pol() { static int v = getenv("G4_PF_POL") ? atoi(getenv("G4_PF_POL")) : 1; return v; }

// L2 warm-up of [p, p + n): one 16-byte load per 256 bytes with the 256-byte L2 prefetch size; the values are unused
template <int POL>
__global__ void __launch_bounds__(256) k_l2_pf(const char* __restrict__ p, long n) {
    const long step = (long) gridDim.x * 256 * 256;
    for (long o = ((long) blockIdx.x * 256 + threadIdx.x) * 256; o < n; o += step) {
        int4 v;
        if constexpr (POL == 1) {
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.s32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + o), "l"(pol));
        } else {
            asm volatile("ld.global.L1::no_allocate.L2::256B.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + o));
        }
    }
}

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

// q8_1 of one 32-element group held one value per lane (llama.cpp quantize_q8_1: d = amax/127, q = round(v/d));
// group index grp of a K-vector at dst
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
    int *pos, *tok, *pred;
    float* x;                 // residual stream [E]
    float *partA, *partB;     // [MAX_PARTS][NP]: A from finishes / embedding (GN_B parts), B from producers
    int8_t* actE;             // q8_1 of the normalized E-vector feeding a matvec
    float* xnf;               // f32 of the same (router input, dumps)
    float* proj;              // concatenated projection output [GDN_PROJ]
    int8_t* actV;             // q8_1 [4096] attention block output
    float* vf;                // f32 [4096] attention block output
    float* m;                 // [E] output projection / FFN output (input of a post-norm)
    float* probs;             // [NEXP] router sigmoids
    float* logit_r;           // [NEXP] router logits (dumps)
    int* ids; float* wts;     // [TOPK]
    int* ticket;              // [4] last-block counters (self-resetting)
    int8_t* actD;             // [NSLOT][ACT_D] (or one ACT_D0) q8_1 down inputs
    float* hout;              // [E] output-normed state (MTP input)
    float* logits;            // [VOCAB]
    float* bmax; int* bidx;   // argmax partials
    const int* forced;        // [T][NL][TOPK] forced expert ids by position, or nullptr
    int* ring;                // [max_ctx] argmax by position (host-mapped, device greedy decoding), or nullptr
    float* actDf;             // [NSLOT][FF] (or [FF0]) f32 down inputs (FP8 / BF16 weights, g4_fx.cuh)
    float* dnS;               // [NSLOT][E] f32 per-slot down outputs (k_ffn_dn_slots, g4_fx.cuh)
};

// ------------------------------------------------------------------------------------------ partials
// block reduction of 17 values (GN_T = 128 threads, 4 warps), fixed order; thread t < 17 writes out[t]
__device__ __forceinline__ void block_parts(float (&v)[NP], float* out) {
    __shared__ float sh[4][NP];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int j = 0; j < NP; ++j) v[j] = warp_sum(v[j]);
    if (l == 0) {
#pragma unroll
        for (int j = 0; j < NP; ++j) sh[w][j] = v[j];
    }
    __syncthreads();
    if (threadIdx.x < NP) out[threadIdx.x] = ((sh[0][threadIdx.x] + sh[1][threadIdx.x]) + sh[2][threadIdx.x]) + sh[3][threadIdx.x];
}
// this thread's contribution of element i (value v) to the partials of GatedNorm g
__device__ __forceinline__ void elem_parts(const GNW& g, int i, float v, float (&p)[NP]) {
    const float wv = g.w[i] * v;
#pragma unroll
    for (int r = 0; r < 16; ++r) p[r] = bf2f(g.up[r * g.d + i]) * wv;
    p[16] = v * v;
}

// sum of nparts partials (fixed order, every block computes the same), then rs and u[16]
__device__ __forceinline__ void gn_reduce(const float* __restrict__ parts, int nparts, int d, float& rs, float* u /* shared [16] */) {
    __shared__ float sh[7][NP];
    const int t = threadIdx.x;
    if (t < 7 * NP) {
        const int j = t % NP, c = t / NP;
        float a = 0.f;
#pragma unroll 8
        for (int p = c; p < nparts; p += 7) a += __ldcg(parts + p * NP + j);
        sh[c][j] = a;
    }
    __syncthreads();
    __shared__ float tot[NP];
    if (t < NP) {
        float a = 0.f;
#pragma unroll
        for (int c = 0; c < 7; ++c) a += sh[c][t];
        tot[t] = a;
    }
    __syncthreads();
    rs = rsqrtf(tot[16] / (float) d + EPS);
    if (t < 16) u[t] = silu(rs * tot[t]);
    __syncthreads();
}
// gate value of element i
__device__ __forceinline__ float gn_gate(const GNW& g, int i, const float* u) {
    const uint4* p = reinterpret_cast<const uint4*>(g.down + (size_t) i * 16);
    const uint4 a = p[0], b = p[1];
    const uint32_t wd[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += __uint_as_float(wd[k] << 16) * u[2 * k] + __uint_as_float(wd[k] & 0xFFFF0000u) * u[2 * k + 1];
    return sigm(s);
}

// ------------------------------------------------------------------------------------------ embedding
// x = token_embd[tok] (Q4_K row, dequantized as ggml does); partials of the next GatedNorm
__global__ void __launch_bounds__(GN_T) k_embed(Scr s, WQ emb, GNW next) {
    const int i = blockIdx.x * GN_T + threadIdx.x;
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
    float p[NP];
    elem_parts(next, i, v, p);
    block_parts(p, s.partA + blockIdx.x * NP);
}

// ------------------------------------------------------------------------------------------ GatedNorm finish
// PRE:  y = GN(src) -> q8_1 act (+ f32 yf if non-null)
// POST: x += GN(src); partials of `next` over x -> parts_out (if next.w)
struct GnFin {
    const float* src; const float* parts; int nparts;
    GNW g;
    int8_t* act; float* yf;          // PRE
    float* x; GNW next; float* parts_out; float* yout;  // POST (yout: f32 of GN(src), dumps; may be null)
};
template <bool POST>
__device__ __forceinline__ void gn_fin_body(const GnFin& a) {
    __shared__ float u[16];
    float rs;
    gn_reduce(a.parts, a.nparts, E, rs, u);
    const int i = blockIdx.x * GN_T + threadIdx.x;
    const float v = a.src[i];
    const float y = 2.f * (v * rs * a.g.w[i]) * gn_gate(a.g, i, u);
    if constexpr (!POST) {
        if (a.yf) a.yf[i] = y;
        q8_group(a.act, E, i / 32, y);
    } else {
        if (a.yout) a.yout[i] = y;
        const float xn = a.x[i] + y;
        a.x[i] = xn;
        if (a.next.w) {
            float p[NP];
            elem_parts(a.next, i, xn, p);
            block_parts(p, a.parts_out + blockIdx.x * NP);
        }
    }
}
template <bool POST>
__global__ void __launch_bounds__(GN_T) k_gn_fin(GnFin a) { gn_fin_body<POST>(a); }

// barrier over the nb blocks of a small grid (all resident: nb <= 20 blocks of 128 threads); bar[0] arrivals (reset by
// the last block), bar[1] generation. One use per kernel launch.
__device__ __forceinline__ void grid_bar(int* bar, int nb) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile int* gen = bar + 1;
        const int g0 = *gen;
        __threadfence();
        if (atomicAdd(bar, 1) == nb - 1) {
            atomicExch(bar, 0);
            __threadfence();
            atomicAdd(bar + 1, 1);
        } else {
            while (*gen == g0) __nanosleep(32);
        }
        __threadfence();
    }
    __syncthreads();
}
// OPT_FIN2: post finish a, then (after every block has written its partials of a.next) the pre finish b of the same
// norm, in one launch. Each half is the code of k_gn_fin<true> / k_gn_fin<false>: values identical to two launches.
__global__ void __launch_bounds__(GN_T) k_gn_fin2(GnFin a, GnFin b, int* bar) {
    gn_fin_body<true>(a);
    grid_bar(bar, gridDim.x);
    gn_fin_body<false>(b);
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
    else if (w.fmt == F_Q6_K) seg_rows(mv::FQ6K<E>::mk(w.p[0], w.p[1], w.p[2], w.p[3]), lb, w.rows, P.a, y);
}
inline int seg_blocks(const WQ& w) { const int rpw = mv::rpw_for(E / 32); return (w.rows + SEG_NW * rpw - 1) / (SEG_NW * rpw); }

// dense matvec (E output rows) with the partials of GatedNorm g over the block's rows
template <class F, int K, int NW>
__global__ void __launch_bounds__(NW * 32) k_mv_part(F f, const int8_t* a, float* __restrict__ y, GNW g, float* parts) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    float out[RPW];
    mv::warp_rows<F, K, RPW>(f, row0, mv::Act<K>{a}, out);
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i) y[row0 + i] = out[i];
    __shared__ float sh[NW][NP];
    if (lane < NP) {
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = row0 + i;
            p += lane < 16 ? bf2f(g.up[lane * E + r]) * (g.w[r] * out[i]) : out[i] * out[i];
        }
        sh[warp][lane] = p;
    }
    __syncthreads();
    if (threadIdx.x < NP) {
        float p = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) p += sh[w][threadIdx.x];
        parts[blockIdx.x * NP + threadIdx.x] = p;
    }
}

// Streaming Q4_K matvec with an f32 activation (K = 4096 inputs, R rows per block, 8 warps), partials of GatedNorm g
// per block (nparts = E / R). Split-K inside the block: warp w owns chunks [16w, 16w + 16) of every row, lane l
// chunk 16w + (l & 15) of rows r = 2i + (l >> 4). A lane's 32 activation values stay in registers for all its rows,
// so x is read once per block (E / R blocks x 16 KB) instead of being staged in shared memory per 8 rows. Nibbles
// become floats exactly through the 2^23 mantissa trick (PRMT, no I2F). Fixed reduction order: 16 lanes by
// butterfly, then the 8 warps in order.
// MODE 0: f32 products. MODE 1: the lane's two 16-value groups of x are rounded to int16 with their own absmax scale
// (rel. rounding <= 1.5e-5 of the group maximum, against ~4e-3 for q8_1 over 32 values) and the nibbles are
// multiplied with dp2a: about a quarter of MODE 0's instructions per weight byte.
template <int K, int R, int MODE>
__global__ void __launch_bounds__(256) k_mv_part_q4kf2(WQ w, const float* __restrict__ x, float* __restrict__ y, GNW g, float* parts) {
    constexpr int CPR = K / 32;   // 16-byte chunks per row
    static_assert(CPR == 8 * 16, "K = 4096");
    static_assert(R % 2 == 0 && R <= 256, "R");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, hl = lane >> 4;
    const int kc = warp * 16 + (lane & 15), sb = kc >> 3, j = (kc & 7) >> 1, h = kc & 1;
    const int ol = sb * 256 + 64 * j + 16 * h, oh = ol + 32;
    const int row0 = blockIdx.x * R;
    const uint8_t* qs = (const uint8_t*) w.p[0];
    const uint8_t* meta = (const uint8_t*) w.p[1];
    float xl[16], xh[16];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(x + ol) + q), b = __ldg(reinterpret_cast<const float4*>(x + oh) + q);
        xl[4 * q] = a.x; xl[4 * q + 1] = a.y; xl[4 * q + 2] = a.z; xl[4 * q + 3] = a.w;
        xh[4 * q] = b.x; xh[4 * q + 1] = b.y; xh[4 * q + 2] = b.z; xh[4 * q + 3] = b.w;
    }
    float gl = 0.f, gh = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) { gl += xl[k]; gh += xh[k]; }
    int XL[8], XH[8];
    float slo = 0.f, shi = 0.f;
    if constexpr (MODE == 1) {
        float ml = 0.f, mh = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) { ml = fmaxf(ml, fabsf(xl[k])); mh = fmaxf(mh, fabsf(xh[k])); }
        slo = ml / 32767.f; shi = mh / 32767.f;
        const float il = ml > 0.f ? 32767.f / ml : 0.f, ih = mh > 0.f ? 32767.f / mh : 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int a0 = __float2int_rn(xl[2 * k] * il), a1 = __float2int_rn(xl[2 * k + 1] * il);
            const int b0 = __float2int_rn(xh[2 * k] * ih), b1 = __float2int_rn(xh[2 * k + 1] * ih);
            XL[k] = (a0 & 0xFFFF) | (a1 << 16);
            XH[k] = (b0 & 0xFFFF) | (b1 << 16);
        }
    }
    __shared__ float sh[8][R];
    __shared__ float outs[R];
#pragma unroll 4
    for (int i = 0; i < R / 2; ++i) {
        const int row = row0 + 2 * i + hl;
        const int4 c = mv::ldg_stream(reinterpret_cast<const int4*>(qs + (size_t) row * (K / 2)) + kc);
        const int4 mm = __ldg(reinterpret_cast<const int4*>(meta + ((size_t) row * (K / 256) + sb) * 16));
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(&mm) + 4;
        int s0, m0, s1, m1;
        mv::q4k_sm(2 * j, sc, s0, m0);
        mv::q4k_sm(2 * j + 1, sc, s1, m1);
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&mm.x));
        const uint32_t cw[4] = {(uint32_t) c.x, (uint32_t) c.y, (uint32_t) c.z, (uint32_t) c.w};
        float dl = 0.f, dh = 0.f;
        if constexpr (MODE == 1) {
            int il = 0, ih = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int lo = (int) (cw[q] & 0x0F0F0F0Fu), hi = (int) ((cw[q] >> 4) & 0x0F0F0F0Fu);
                il = __dp2a_lo(XL[2 * q], lo, il); il = __dp2a_hi(XL[2 * q + 1], lo, il);
                ih = __dp2a_lo(XH[2 * q], hi, ih); ih = __dp2a_hi(XH[2 * q + 1], hi, ih);
            }
            dl = slo * (float) il; dh = shi * (float) ih;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t lo = cw[q] & 0x0F0F0F0Fu, hi = (cw[q] >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t sel = 0x7540u | b;   // byte b of the nibbles, then 0x00 0x00 0x4B: 2^23 + n
                    const float vl = __int_as_float(__byte_perm(lo, 0x4B000000u, sel)) - 8388608.f;
                    const float vh = __int_as_float(__byte_perm(hi, 0x4B000000u, sel)) - 8388608.f;
                    dl = fmaf(vl, xl[4 * q + b], dl);
                    dh = fmaf(vh, xh[4 * q + b], dh);
                }
            }
        }
        float acc = dm.x * ((float) s0 * dl + (float) s1 * dh) - dm.y * ((float) m0 * gl + (float) m1 * gh);
#pragma unroll
        for (int o = 8; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if ((lane & 15) == 0) sh[warp][2 * i + hl] = acc;
    }
    __syncthreads();
    if (threadIdx.x < R) {
        float v = 0.f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) v += sh[ww][threadIdx.x];
        y[row0 + threadIdx.x] = v;
        outs[threadIdx.x] = v;
    }
    __syncthreads();
    if (threadIdx.x < NP) {
        const int t = threadIdx.x;
        float p = 0.f;
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            const float o = outs[r];
            p += t < 16 ? bf2f(g.up[t * E + row]) * (g.w[row] * o) : o * o;
        }
        parts[blockIdx.x * NP + t] = p;
    }
}

// Q4_K matvec (E output rows, K inputs) against an f32 activation (no q8_1 rounding of the input), with the
// partials of GatedNorm g. Used for the attention output projections: q8_1 of the MLA block output cost 1.4-1.6e-2
// rel. RMS on attn_out (unit test, layers 11/15) against 6e-3 for the weights alone.
// Chunk kc = 16 qs bytes of superblock kc/8: low nibbles = values 64j+16h+l, high = 64j+32+16h+l (j = (kc&7)/2,
// h = kc&1), scales of sub-blocks 2j / 2j+1 (as mv::FQ4K::dot).
template <int K, int NW>
__global__ void __launch_bounds__(NW * 32) k_mv_part_q4kf(WQ w, const float* __restrict__ x, float* __restrict__ y, GNW g, float* parts) {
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
    __shared__ float gs[K / 16];  // sums of x over 16-value groups (the dmin terms)
    for (int i = threadIdx.x; i < K; i += NW * 32) xs[i] = x[i];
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
            const uint32_t w = cw[q];
            dl += (float) (w & 0xF) * a.x + (float) ((w >> 8) & 0xF) * a.y + (float) ((w >> 16) & 0xF) * a.z + (float) ((w >> 24) & 0xF) * a.w;
            dh += (float) ((w >> 4) & 0xF) * b.x + (float) ((w >> 12) & 0xF) * b.y + (float) ((w >> 20) & 0xF) * b.z + (float) (w >> 28) * b.w;
        }
        acc += dm.x * ((float) s0 * dl + (float) s1 * dh) - dm.y * ((float) m0 * gs[ol / 16] + (float) m1 * gs[oh / 16]);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
    __shared__ float shp[NW][NP];
    if (lane < NP) shp[warp][lane] = lane < 16 ? bf2f(g.up[lane * E + row]) * (g.w[row] * acc) : acc * acc;
    __syncthreads();
    if (threadIdx.x < NP) {
        float p = 0.f;
#pragma unroll
        for (int ww = 0; ww < NW; ++ww) p += shp[ww][threadIdx.x];
        parts[blockIdx.x * NP + threadIdx.x] = p;
    }
}

// ------------------------------------------------------------------------------------------ router
// 192 x 2560 BF16 (exact copy of the F32 tensor), f32 activation; sigmoid; the last block picks the top 8 by
// p + bias (ties: lower id), weights p / (sum + 1e-20) * 2.5. Forced ids (by position) replace the choice.
constexpr int RT_NW = 8, RT_PARTS = 4, RT_ROWS = RT_NW / RT_PARTS, RT_BLOCKS = NEXP / RT_ROWS;
__global__ void __launch_bounds__(RT_NW * 32) k_router(Scr s, const uint16_t* __restrict__ W, const float* __restrict__ bias, int il) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RT_ROWS + warp / RT_PARTS, part = warp % RT_PARTS;
    constexpr int PW = E / RT_PARTS / 8;  // uint4 (8 bf16) per part: 80
    const uint4* w = reinterpret_cast<const uint4*>(W + (size_t) row * E) + part * PW;
    constexpr int IT = (PW + 31) / 32;    // 3 (the last one partial)
    uint4 wv[IT];
#pragma unroll
    for (int k = 0; k < IT; ++k) if (lane + 32 * k < PW) wv[k] = __ldg(w + lane + 32 * k);
    float a = 0.f;
#pragma unroll
    for (int k = 0; k < IT; ++k) {
        if (lane + 32 * k >= PW) continue;
        const float4* xp = reinterpret_cast<const float4*>(s.xnf + (part * PW + lane + 32 * k) * 8);
        const float4 x0 = xp[0], x1 = xp[1];
        const uint32_t u[4] = {wv[k].x, wv[k].y, wv[k].z, wv[k].w};
        a += __uint_as_float(u[0] << 16) * x0.x + __uint_as_float(u[0] & 0xFFFF0000u) * x0.y +
             __uint_as_float(u[1] << 16) * x0.z + __uint_as_float(u[1] & 0xFFFF0000u) * x0.w +
             __uint_as_float(u[2] << 16) * x1.x + __uint_as_float(u[2] & 0xFFFF0000u) * x1.y +
             __uint_as_float(u[3] << 16) * x1.z + __uint_as_float(u[3] & 0xFFFF0000u) * x1.w;
    }
    a = warp_sum(a);
    __shared__ float pr[RT_NW];
    if (lane == 0) pr[warp] = a;
    __syncthreads();
    if (threadIdx.x < RT_ROWS) {
        const float z = ((pr[threadIdx.x * 4] + pr[threadIdx.x * 4 + 1]) + pr[threadIdx.x * 4 + 2]) + pr[threadIdx.x * 4 + 3];
        const int r = blockIdx.x * RT_ROWS + threadIdx.x;
        s.logit_r[r] = z; s.probs[r] = sigm(z);
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(s.ticket, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (!last || warp) return;
    __threadfence();
    float p[6], sel[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) { p[j] = __ldcg(s.probs + lane * 6 + j); sel[j] = p[j] + bias[lane * 6 + j]; }
    int ids[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY; int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < 6; ++j) if (sel[j] > bv) { bv = sel[j]; bi = lane * 6 + j; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        ids[k] = bi;
#pragma unroll
        for (int j = 0; j < 6; ++j) if (lane * 6 + j == bi) sel[j] = -INFINITY;
    }
    if (s.forced) {
        const int* f = s.forced + ((size_t) *s.pos * NL + il) * TOPK;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) ids[k] = f[k];
    }
    if (lane == 0) {
        float w8[TOPK], sum = 0.f;
        for (int k = 0; k < TOPK; ++k) { w8[k] = __ldcg(s.probs + ids[k]); sum += w8[k]; }
        for (int k = 0; k < TOPK; ++k) { s.ids[k] = ids[k]; s.wts[k] = w8[k] / (sum + 1e-20f) * ROUTED_SCALE; }
        *s.ticket = 0;
    }
}

// ------------------------------------------------------------------------------------------ FFN
// gate/up of NS slots (slot k < TOPK: routed expert ids[k] of the banks; slot TOPK: the shared expert; NS = 1:
// the dense FFN), clipped SwiGLU, q8_1 of the down input. Block: 16 warps x 2 activations = one q8_1 group.
constexpr int GU_NW = 16;
template <class F, int FW>
__global__ void __launch_bounds__(GU_NW * 32, 2) k_ffn_gu(F g, F u, F gs, F us, const int8_t* a, const int* ids, int8_t* actD, int y0 = 0) {
    constexpr int RPW = 2;
    static_assert(mv::rpw_for(F::CPR) == RPW, "gate/up: 2 rows per warp");
    constexpr int ACT = q8_bytes(FW);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slot = blockIdx.y + y0;   // OPT_SIDE: shared slot alone (y0 = TOPK) and the routed slots (y = TOPK)
    const bool sh = slot == TOPK;
    const long row0 = (sh || ids == nullptr ? 0 : (long) ids[slot] * FW) + blockIdx.x * 32 + warp * RPW;
    const F fg = sh ? gs : g;
    const F fu = sh ? us : u;
    mv::Tile<F, RPW> tg, tu;
    mv::tile_load<F, E, RPW>(fg, row0, tg);
    mv::tile_load<F, E, RPW>(fu, row0, tu);
    float og[RPW], ou[RPW];
    mv::tile_dot<F, E, RPW>(fg, tg, mv::Act<E>{a}, og);
    mv::tile_dot<F, E, RPW>(fu, tu, mv::Act<E>{a}, ou);
    __shared__ float v[32];
    if (lane < RPW) {
        const float gg = fminf(lane ? og[1] : og[0], SWIGLU_LIM);
        const float uu = fminf(fmaxf(lane ? ou[1] : ou[0], -SWIGLU_LIM), SWIGLU_LIM);
        v[warp * RPW + lane] = silu(gg) * uu;
    }
    __syncthreads();
    if (warp == 0) q8_group(actD + slot * ACT, FW, blockIdx.x, v[lane]);
}

// down of NS slots summed in slot order (routed slots weighted by wts, the shared / dense slot weight 1) into
// m[E]; partials of GatedNorm g over the block's rows
// SPLIT (OPT_SIDE, MoE): 1 = only the shared slot (slot TOPK), its dot into shv[E] (no sum, no partials; side stream);
// 2 = the routed slots 0..TOPK-1, then the shared slot's value from shv in its place at the end of the chain. The
// chain is the same sequence of fmaf as SPLIT 0 (the shared term has weight 1: fmaf(1, v, acc) either way).
template <class F, int FW, int NS, int NW, int SPLIT = 0>
__global__ void __launch_bounds__(NW * 32) k_ffn_dn(F d, F ds, const int8_t* actD, const int* ids, const float* wts, float* __restrict__ m,
                                                    GNW g, float* parts, float* shv = nullptr) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    constexpr int ACT = q8_bytes(FW);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    if constexpr (SPLIT == 1) {
        mv::Tile<F, RPW> t;
        mv::tile_load<F, FW, RPW>(ds, row0, t);
        float out[RPW];
        mv::tile_dot<F, FW, RPW>(ds, t, mv::Act<FW>{actD + TOPK * ACT}, out);
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) shv[row0 + i] = out[i];
        return;
    }
    float acc[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) acc[i] = 0.f;
    constexpr int G = 1;  // slots whose loads are in flight together (3 measured slower: 86 vs 65 us for Q4_K)
    constexpr int NSL = SPLIT == 2 ? TOPK : NS;
    for (int s0 = 0; s0 < NSL; s0 += G) {
        mv::Tile<F, RPW> t[G];
#pragma unroll
        for (int k = 0; k < G; ++k) {
            const int sl = s0 + k;
            const bool sh = NS == 1 || sl == TOPK;
            mv::tile_load<F, FW, RPW>(sh ? ds : d, (sh ? 0 : (long) ids[sl] * E) + row0, t[k]);
        }
#pragma unroll
        for (int k = 0; k < G; ++k) {
            const int sl = s0 + k;
            const bool sh = NS == 1 || sl == TOPK;
            float out[RPW];
            mv::tile_dot<F, FW, RPW>(sh ? ds : d, t[k], mv::Act<FW>{actD + sl * ACT}, out);
            const float wt = sh ? 1.f : wts[sl];
#pragma unroll
            for (int i = 0; i < RPW; ++i) acc[i] += wt * out[i];
        }
    }
    if constexpr (SPLIT == 2) {
#pragma unroll
        for (int i = 0; i < RPW; ++i) acc[i] = __fmaf_rn(1.f, shv[row0 + i], acc[i]);
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i) m[row0 + i] = acc[i];
    __shared__ float sh[NW][NP];
    if (lane < NP) {
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = row0 + i;
            p += lane < 16 ? bf2f(g.up[lane * E + r]) * (g.w[r] * acc[i]) : acc[i] * acc[i];
        }
        sh[warp][lane] = p;
    }
    __syncthreads();
    if (threadIdx.x < NP) {
        float p = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) p += sh[w][threadIdx.x];
        parts[blockIdx.x * NP + threadIdx.x] = p;
    }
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
        if (lane == i && row0 + i < VOCAB) y[row0 + i] = SOFTCAP * tanhf(out[i] / SOFTCAP);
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
    if (s.ring) { s.ring[*s.pos] = id; __threadfence_system(); }
    if (feed) *s.tok = id;
    if (advance) *s.pos += 1;
    s.ticket[1] = 0;
}

// q8_1 + f32 copy of a 4096-vector given in f32 (the attention stubs; one block of 1024 threads, 4 per thread)
__global__ void __launch_bounds__(1024) k_q8_4096(const float* __restrict__ src, int8_t* act, float* vf) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + 1024 * k;
        const float v = src[i];
        if (vf) vf[i] = v;
        q8_group(act, GDN_VD, i / 32, v);
    }
}

}  // namespace dec
}  // namespace g4
