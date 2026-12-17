// q4_kernels.cuh — Qwen4 decode kernels outside the two mixers (sm_87, one token). Adapted from the Ornith module
// (orn_kernels.cuh): projections, router, experts, head and argmax are Ornith's; the residual handling is new.
//
// Hyper-connections. The residual is X [HC][E] (stream-major). Every kernel that adds a block output m to it
// ("combine": output projection, expert down projection) does X_s += m * w_s with w_s = 2 sigmoid(inject_s), and
// writes per block and per stream the partial sum of X_s^2 over its rows ("partials", parts[s * PSTRIDE + block]).
// An "hc mix" then is three kernels:
//   k_hc_norm   per-stream RMSNorm from the partials: xn[s][i] = X_s[i] * rs_s * w[s][i]  -> f32 + q8_1 (K = HCD)
//   k_hc_di     lo = (W_di xn) / HC: HC_LR down rows (+ HC inject rows), f32
//   k_hc_mix    gate = W_up silu(lo[0:HC_LR]); mixed[i] = (1/HC) sum_s xn[s][i] sigmoid(gate[s][i]) -> f32 + q8_1 (K = E)
// The mixed vector feeds the mixer / router / head; inject = lo[HC_LR + s] feeds the next combine.
#pragma once
#include "q4_model.h"
#include "../core/mv.cuh"

// Set by the engine for requests whose maximum position stays below IDX_TOPK: QSA selection is never used, so the
// indexer projection/cache writes can be skipped without changing any dense-attention result.
__device__ int q4_qsa_off = 0;

namespace qw {
// pipeline kernels in qw::dec so that their names cannot collide with the mixers' own helpers (gdn.cuh, attn.cuh)
namespace dec {

using namespace ink;  // F_* formats

constexpr int NT_N = 128;          // finish kernels: threads per block = elements per block
constexpr int N_B = E / NT_N;      // 16 blocks for a 2048-vector
constexpr int PSTRIDE = 512;       // partials per stream (max producer blocks)
constexpr int ACT_E = q8_bytes(E), ACT_V = q8_bytes(GDN_VD), ACT_D = q8_bytes(FF), ACT_N = q8_bytes(HCD), ACT_L = q8_bytes(HC_LR);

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
__global__ void k_prof_stamp(unsigned long long* ts, int i) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        ts[i] = t;
    }
}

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
// Rows: verify passes run R <= RMAX tokens at once; every per-token buffer is allocated RMAX times with the strides
// below (row r of a buffer = base + r * stride). The weight-streaming kernels take R as a template parameter, load each
// weight tile once and run row r's arithmetic exactly as the one-row instance does (R = 1 is the plain decode step).
constexpr int RMAX = 7;
constexpr int S_X = HCD, S_PARTS = HC * PSTRIDE, S_ACTN = ACT_N, S_LO = HC_DI, S_ACTE = ACT_E, S_PROJ = PROJ_MAX,
              S_ACTV = ACT_V, S_ACTD = NSLOT * ACT_D, S_IDS = TOPK, S_WTS = NSLOT;
struct Scr {
    int *pos, *rpos, *tok, *pred;
    float* X;                 // residual streams [HC][E]
    float* parts;             // [HC][PSTRIDE] partial sums of X_s^2 of the last producer
    float* xn;                // [HCD] normed streams (hc mix)
    int8_t* actN;             // q8_1 of xn (K = HCD)
    float* lo;                // [HC_DI] (W_di xn) / HC: down rows | inject rows
    int8_t* actE;             // q8_1 of the mixed E-vector feeding a matvec
    float* xnf;               // f32 of the same (router / indexer / dumps)
    float* proj;              // concatenated projection output [PROJ_MAX]
    float* iproj;             // [IDX_PROJ] indexer projection
    int8_t* actV;             // q8_1 [4096] mixer output
    float* vf;                // f32 [4096] mixer output
    float* m;                 // [E] block output (before the combine; dumps)
    float* logit_r;           // [NEXP + 1] router logits | shared-expert gate logit
    int* ids; float* wts;     // [TOPK], [NSLOT] (slot 8 = sigmoid of the shared-expert gate)
    int* ticket;              // [4] last-block counters (self-resetting)
    int8_t* actD;             // [NSLOT][ACT_D] q8_1 down inputs
    float* logits;            // [VOCAB]
    float* bmax; int* bidx;   // argmax partials
    const int* forced;        // [T][NL][TOPK] forced expert ids by position, or nullptr
    // PLE
    const uint8_t* ple_rows;  // device view of the pinned host rows [PLE_NH][72] of this token
    float* pemb;              // [PLE_IN] dequantized rows
    float* pkv;               // [HCD + E] key | value
    float* pring;             // [PLE_RING][HCD] normed gated values by position (p & 15)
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
    __syncthreads();
    return r;
}

__constant__ int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ------------------------------------------------------------------------------------------ embedding
// X_s = token_embd[tok] for every stream (IQ4_NL row: d * kvalues[code]); partials of X^2 (equal for all streams)
__global__ void __launch_bounds__(NT_N) k_embed(Scr s, WQ emb) {
    const int i = blockIdx.x * NT_N + threadIdx.x;
    const long row = *s.tok;
    const long o = row * (E / 32) + i / 32;
    const int l = i % 32;
    const uint8_t q = ((const uint8_t*) emb.p[0])[o * 16 + (l & 15)];
    const float d = __half2float(((const half*) emb.p[1])[o]);
    const float v = __fmul_rn(d, (float) kIQ4NL[l < 16 ? (q & 0xF) : (q >> 4)]);
#pragma unroll
    for (int st = 0; st < HC; ++st) s.X[st * E + i] = v;
    const float p = block_sum<NT_N / 32>(v * v);
    if (threadIdx.x == 0)
#pragma unroll
        for (int st = 0; st < HC; ++st) s.parts[st * PSTRIDE + blockIdx.x] = p;
}

// same for a Q8_0 token_embd (codes plane [row][E], scales plane [row][E/32])
__global__ void __launch_bounds__(NT_N) k_embed_q8(Scr s, WQ emb) {
    const int i = blockIdx.x * NT_N + threadIdx.x;
    const long row = *s.tok;
    const int b = i >> 5;
    const float d = __half2float(((const half*) emb.p[1])[row * (E / 32) + b]);
    const float v = __fmul_rn(d, (float) ((const int8_t*) emb.p[0])[row * E + i]);
#pragma unroll
    for (int st = 0; st < HC; ++st) s.X[st * E + i] = v;
    const float p = block_sum<NT_N / 32>(v * v);
    if (threadIdx.x == 0)
#pragma unroll
        for (int st = 0; st < HC; ++st) s.parts[st * PSTRIDE + blockIdx.x] = p;
}

// ------------------------------------------------------------------------------------------ hc mix
// per-stream RMSNorm from nparts partials per stream (fixed order) -> xn f32 + q8_1 (K = HCD). Grid HCD / 128.
__global__ void __launch_bounds__(NT_N) k_hc_norm(const float* __restrict__ X, const float* __restrict__ parts, int nparts,
                                                 const float* __restrict__ w, float* __restrict__ xn, int8_t* act) {
    __shared__ float sh[NT_N / 32];
    __shared__ float rs_sh;
    const int t = threadIdx.x;
    const int st = blockIdx.x / (E / NT_N);
    X += blockIdx.y * S_X; parts += blockIdx.y * S_PARTS; xn += blockIdx.y * S_X; act += blockIdx.y * S_ACTN;   // row
    float a = 0.f;
    for (int p = t; p < nparts; p += NT_N) a += __ldcg(parts + st * PSTRIDE + p);
    a = warp_sum(a);
    if ((t & 31) == 0) sh[t >> 5] = a;
    __syncthreads();
    if (t == 0) rs_sh = rsqrtf(((sh[0] + sh[1]) + (sh[2] + sh[3])) / (float) E + EPS);
    __syncthreads();
    const int i = blockIdx.x * NT_N + t;   // = st * E + (i within the stream)
    const float y = X[i] * rs_sh * w[i];
    xn[i] = y;
    q8_group(act, HCD, i / 32, y);
}

// lo[r] = (W_di xn)[r] / HC for ROWS rows (HC_DI with inject, HC_LR for the head mixers); NW warps per block
template <class F, int ROWS, int NW, int R = 1>
__global__ void __launch_bounds__(NW * 32, 4) k_hc_di(F f, const int8_t* act, float* __restrict__ lo) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    if (row0 >= ROWS) return;
    if constexpr (RPW == 1 && R > 1) {
        // One row per warp: stream the row's weight chunks and accumulate all R activations in the same chunk order
        // as tile_dot (bit-identical); holding one weight chunk instead of the whole row lowers register pressure.
        constexpr int ITER = F::CPR / 32;
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
        for (int it = 0; it < ITER; ++it) {
            const int kc = lane + 32 * it;
            typename F::R w;
            f.load(row0, kc, w);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] += f.dot(w, mv::Act<HCD>{act + r * S_ACTN}, kc);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = warp_sum(acc[r]);
            if (lane == 0) lo[r * S_LO + row0] = v * (1.f / HC);
        }
        return;
    }
    mv::Tile<F, RPW> t;
    mv::tile_load<F, HCD, RPW>(f, row0, t);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float out[RPW];
        mv::tile_dot<F, HCD, RPW>(f, t, mv::Act<HCD>{act + r * S_ACTN}, out);
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (lane == i && row0 + i < ROWS) lo[r * S_LO + row0 + i] = out[i] * (1.f / HC);
    }
}
template <class F, int ROWS> constexpr int hc_di_blocks() { constexpr int RPW = mv::rpw_for(F::CPR); return (ROWS + 4 * RPW - 1) / (4 * RPW); }

// gate = W_up silu(lo[0:HC_LR]) (q8_1 activation built per block in shared memory), then for the block's 32 columns
// i: mixed[i] = (sum_s xn[s][i] sigmoid(gate[s * E + i])) / HC -> xnf + q8_1 (K = E). Block = 4 warps (warp s = stream s,
// its 32 rows in one tile), grid E / 32.
// Q8_0 W_up with f32 activations: the q8_1 rounding of silu(lo) (K = 256, 8 groups) alone moves the mixed vector by
// ~1 % against the FP64 reference (measured, layer 0), so this matvec keeps silu(lo) in f32. Same grid / outputs as
// k_hc_mix. Lane l holds codes [8l, 8l + 8) of each of the warp's 32 rows (scale group l / 4).
// int8 code -> exact f32 without a conversion instruction: byte j of w ^ 0x80808080 placed under the exponent of 2^23
// (0x4B0000xx = 2^23 + code + 128), minus 2^23 + 128. Same value as (float) (int8_t) byte j.
__device__ __forceinline__ float s8f(unsigned wx, int j) {
    return __fsub_rn(__uint_as_float(__byte_perm(wx, 0x4B000000u, 0x7540u | (unsigned) j)), 8388736.f);
}
template <int R = 1>  // the R = 1 (plain step) path: faster than the grouped version at one row
__global__ void __launch_bounds__(128) k_hc_mix_f1(const int8_t* __restrict__ codes, const half* __restrict__ scales, const float* __restrict__ lo,
                                                  const float* __restrict__ xn, int8_t* actE, float* xnf) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i0 = blockIdx.x * 32;
    __shared__ float z[R][HC_LR];
    __shared__ float v[R][HC][32];
    for (int k = threadIdx.x; k < R * HC_LR; k += 128) z[k / HC_LR][k % HC_LR] = silu(lo[(k / HC_LR) * S_LO + k % HC_LR]);
    int2 c[32];
    half d[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        const long row = (long) warp * E + i0 + r;
        c[r] = mv::ldg_side(reinterpret_cast<const int2*>(codes + row * HC_LR) + lane);
        d[r] = mv::ldg_side(scales + row * (HC_LR / 32) + (lane >> 2));
    }
    __syncthreads();
#pragma unroll 1
    for (int q = 0; q < R; ++q) {
        float zz[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) zz[j] = z[q][lane * 8 + j];
        float gv = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int w0 = c[r].x, w1 = c[r].y;
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a = fmaf((float) (int8_t) (w0 >> (8 * j)), zz[j], a);
                a = fmaf((float) (int8_t) (w1 >> (8 * j)), zz[4 + j], a);
            }
            a = warp_sum(a * __half2float(d[r]));
            if (lane == r) gv = a;
        }
        v[q][warp][lane] = xn[q * S_X + warp * E + i0 + lane] * sigm(gv);
    }
    __syncthreads();
    if (warp < R) {
        const int q = warp;
        const float mx = (((v[q][0][lane] + v[q][1][lane]) + v[q][2][lane]) + v[q][3][lane]) * (1.f / HC);
        xnf[q * E + i0 + lane] = mx;
        q8_group(actE + q * S_ACTE, E, blockIdx.x, mx);
    }
}

template <int R = 1>
__global__ void __launch_bounds__(128) k_hc_mix_f(const int8_t* __restrict__ codes, const half* __restrict__ scales, const float* __restrict__ lo,
                                                  const float* __restrict__ xn, int8_t* actE, float* xnf) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i0 = blockIdx.x * 32;
    __shared__ float z[R][HC_LR];
    __shared__ float v[R][HC][32];
    for (int k = threadIdx.x; k < R * HC_LR; k += 128) z[k / HC_LR][k % HC_LR] = silu(lo[(k / HC_LR) * S_LO + k % HC_LR]);
    __syncthreads();
    float zz[R][8];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int j = 0; j < 8; ++j) zz[q][j] = z[q][lane * 8 + j];
    float gv[R];
    // rows in groups of 8, loaded group by group (keeps registers low enough for occupancy; the arithmetic per row
    // is identical to loading all 32 rows up front): the 8 codes are converted once and multiplied into every row
    // q's chain (same FMA order), then each q's 8 partials are reduced at once: offsets 16, 8, 4 "transposed"
    // (a lane keeps the rows whose bit matches its lane bit and adds the partner's partial of the same row), then 2,
    // 1 as a butterfly. That is warp_sum's pairing at every level (IEEE addition commutes), so lane l of group
    // l / 8 ends with warp_sum of row l, bit for bit.
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float pv[R][8];
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int r = 8 * g + rr;
            const long row = (long) warp * E + i0 + r;
            const int2 c = mv::ldg_side(reinterpret_cast<const int2*>(codes + row * HC_LR) + lane);
            const half d = mv::ldg_side(scales + row * (HC_LR / 32) + (lane >> 2));
            const unsigned w0 = (unsigned) c.x ^ 0x80808080u, w1 = (unsigned) c.y ^ 0x80808080u;
            float f[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) { f[j] = s8f(w0, j); f[4 + j] = s8f(w1, j); }
            const float dd = __half2float(d);
#pragma unroll
            for (int q = 0; q < R; ++q) {
                float a = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    a = fmaf(f[j], zz[q][j], a);
                    a = fmaf(f[4 + j], zz[q][4 + j], a);
                }
                pv[q][rr] = __fmul_rn(a, dd);
            }
        }
#pragma unroll
        for (int q = 0; q < R; ++q) {
            float* p = pv[q];
#pragma unroll
            for (int o = 16, n = 4; o >= 4; o >>= 1, n >>= 1) {
                const bool up = (lane & o) != 0;
#pragma unroll
                for (int i = 0; i < n; ++i) {
                    const float send = up ? p[i] : p[i + n];
                    const float keep = up ? p[i + n] : p[i];
                    p[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, o));
                }
            }
            p[0] = __fadd_rn(p[0], __shfl_xor_sync(0xffffffffu, p[0], 2));
            p[0] = __fadd_rn(p[0], __shfl_xor_sync(0xffffffffu, p[0], 1));
            const float t = __shfl_sync(0xffffffffu, p[0], 4 * (lane & 7));
            if ((lane >> 3) == g) gv[q] = t;
        }
    }
#pragma unroll
    for (int q = 0; q < R; ++q) v[q][warp][lane] = xn[q * S_X + warp * E + i0 + lane] * sigm(gv[q]);
    __syncthreads();
    for (int q = warp; q < R; q += 4) {   // 4 warps per block: rows 4..RMAX-1 need a second pass
        const float mx = (((v[q][0][lane] + v[q][1][lane]) + v[q][2][lane]) + v[q][3][lane]) * (1.f / HC);
        xnf[q * E + i0 + lane] = mx;
        q8_group(actE + q * S_ACTE, E, blockIdx.x, mx);
    }
}

template <class F>
__global__ void __launch_bounds__(128) k_hc_mix(F f, const float* __restrict__ lo, const float* __restrict__ xn, int8_t* actE, float* xnf) {
    constexpr int RPW = 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i0 = blockIdx.x * 32;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, HC_LR, RPW>(f, (long) warp * E + i0, t);
    __shared__ __align__(16) int8_t a[ACT_L];
    __shared__ float v[HC][32];
#pragma unroll
    for (int g = warp; g < HC_LR / 32; g += 4) q8_group(a, HC_LR, g, silu(lo[g * 32 + lane]));
    __syncthreads();
    float out[RPW];
    mv::tile_dot<F, HC_LR, RPW>(f, t, mv::Act<HC_LR>{a}, out);
    float gv = 0.f;
#pragma unroll
    for (int r = 0; r < RPW; ++r) if (lane == r) gv = out[r];
    v[warp][lane] = xn[warp * E + i0 + lane] * sigm(gv);
    __syncthreads();
    if (warp == 0) {
        const float mx = (((v[0][lane] + v[1][lane]) + v[2][lane]) + v[3][lane]) * (1.f / HC);
        xnf[i0 + lane] = mx;
        q8_group(actE, E, blockIdx.x, mx);
    }
}

// ------------------------------------------------------------------------------------------ hc mix, one launch
// k_hc_norm + k_hc_di + k_hc_mix_f (Q8_0 W_di and W_up) as one kernel: 64 blocks of 5 warps, all resident (4 per SM,
// checked at start), two grid barriers (64-bit arrival counters; every launch adds HCF_NB to each).
//   all:            norm slice b (= k_hc_norm block b, threads 0..127); barrier 1 (before any weight load: a norm whose
//                   loads queue behind a weight stream takes 15+ us)
//   warps 0..3:     W_di row 4b + w -> lo; once the rows have arrived, warp 4 is released; barrier 2; z = silu(lo);
//                   gate dots of the block's 4 x 32 W_up rows (k_hc_mix_f's arithmetic) in 4 groups of 8 rows, each as
//                   soon as its part of the tile is in shared memory
//   warp 4:         inject row 256 + b (blocks 0..3); the W_up tile by cp.async in 4 commit groups (after W_di, so the
//                   lo -> z dependency is resolved while W_up streams)
// then the mix of columns [32b, 32b + 32) -> xnf + q8_1. Every value is computed by the same expressions in the same
// order as the three kernels (bit-identical outputs; k_hc_mix_f1 and k_hc_mix_f agree bit for bit). Plain step only:
// with 2..4 verify rows the gate dots (R times the work) do not hide behind the stream (measured slower).
constexpr int HCF_NB = E / 32, HCF_NW = 5, HCF_MINB = 4;
static_assert(HCF_NB == HCD / NT_N && HCF_NB * 4 == HC_LR && HC_DI - HC_LR <= HCF_NB && NT_N == 128, "hc fused layout");
#ifdef HCF_TRACE
__device__ long long hcf_tr[HCF_NB][8];
#define HCF_T(k) do { if ((threadIdx.x & 31) == 0) hcf_tr[blockIdx.x][k] = clock64(); } while (0)
#else
#define HCF_T(k) do {} while (0)
#endif

__device__ __forceinline__ unsigned long long ld_acq(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
// 16-byte async copy global -> shared, L2 evict-first (the weight streams' policy)
__device__ __forceinline__ void cp16_ef(void* sdst, const void* gsrc) {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    const unsigned s = (unsigned) __cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(s), "l"(gsrc), "l"(pol) : "memory");
}

template <int G> __device__ __forceinline__ void cp_wait_group() { asm volatile("cp.async.wait_group %0;" :: "n"(G) : "memory"); }

template <int ROWS, int R>
__global__ void __launch_bounds__(HCF_NW * 32, HCF_MINB) k_hc_fused(const float* __restrict__ X, const float* __restrict__ parts, int nparts,
        const float* __restrict__ nw, float* xn, int8_t* actN, mv::FQ8<HCD> fdi, float* lo, const int8_t* __restrict__ codes,
        const half* __restrict__ scales, int8_t* actE, float* xnf, unsigned long long* bar) {
    using F = mv::FQ8<HCD>;
    static_assert(mv::rpw_for(F::CPR) == 1, "one di row per warp");
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int i0 = blockIdx.x * 32;
    constexpr bool INJ = ROWS > HC_LR;
    const bool inj = INJ && blockIdx.x < ROWS - HC_LR;
    __shared__ __align__(16) int2 cs[HC][32][32];      // W_up codes: [stream][row][lane] (lane's 8 codes)
    __shared__ __align__(16) half ds[HC][32][8];       // W_up scales: [stream][row][group]
    __shared__ __align__(16) float z[R][HC_LR];        // silu(lo); reused for v after the gate dots
    __shared__ float sh[NT_N / 32];
    __shared__ float rs_sh;
    __shared__ unsigned long long gen_sh;
    // generation of this launch: no barrier can complete before this block arrives, so floor(counter / NB) is it
    if (t == 0) gen_sh = ld_acq(bar) / HCF_NB;
    HCF_T(0);
    // 1. norm slice blockIdx.x of every row (k_hc_norm, threads 0..127), then barrier 1 before any weight load (a norm
    // whose loads queue behind a weight stream takes 15+ us)
    float gv[R];
    mv::Tile<F, 1> tl;
    {
        const int st = blockIdx.x / (E / NT_N);
        const int i = blockIdx.x * NT_N + t;   // valid for t < NT_N
#pragma unroll 1
        for (int y = 0; y < R; ++y) {
            float a = 0.f;
            if (t < NT_N)
                for (int p = t; p < nparts; p += NT_N) a += __ldcg(parts + y * S_PARTS + st * PSTRIDE + p);
            a = warp_sum(a);
            if ((t & 31) == 0 && t < NT_N) sh[t >> 5] = a;
            __syncthreads();
            if (t == 0) rs_sh = rsqrtf(((sh[0] + sh[1]) + (sh[2] + sh[3])) / (float) E + EPS);
            __syncthreads();
            if (t < NT_N) {
                const float yv = X[y * S_X + i] * rs_sh * nw[i];
                xn[y * S_X + i] = yv;
                q8_group(actN + y * S_ACTN, HCD, i / 32, yv);
            }
            __syncthreads();
        }
    }
    const unsigned long long tgt = (gen_sh + 1) * HCF_NB;
    if (t == 0) { __threadfence(); atomicAdd(bar, 1ull); while (ld_acq(bar) < tgt) {} __threadfence(); }
    __syncthreads();
    HCF_T(1);
    if (warp < 4) {
        // 2. W_di row 4b + w: loads issued, then warp 4 may start the W_up tile (W_di first in the memory queue)
        const int drow = blockIdx.x * 4 + warp;
        mv::tile_load<F, HCD, 1>(fdi, drow, tl);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float out[1];
            mv::tile_dot<F, HCD, 1>(fdi, tl, mv::Act<HCD>{actN + r * S_ACTN}, out);
            if (lane == 0) lo[r * S_LO + drow] = out[0] * (1.f / HC);
            if (r == 0) asm volatile("bar.arrive 2, 160;" ::: "memory");   // W_di arrived: warp 4 may start W_up
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        HCF_T(2);
        if (t == 0) { __threadfence(); atomicAdd(bar + 1, 1ull); while (ld_acq(bar + 1) < tgt) {} __threadfence(); }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        HCF_T(3);
        for (int k = t; k < R * HC_LR; k += 128) z[k / HC_LR][k % HC_LR] = silu(__ldcg(lo + (k / HC_LR) * S_LO + k % HC_LR));
        asm volatile("bar.sync 1, 128;" ::: "memory");
        // 3. gate dots (k_hc_mix_f's arithmetic) by groups of 8 rows as the W_up tile arrives
        float zz[R][8];
#pragma unroll
        for (int q = 0; q < R; ++q)
#pragma unroll
            for (int j = 0; j < 8; ++j) zz[q][j] = z[q][lane * 8 + j];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g == 0) asm volatile("bar.sync 3, 160;" ::: "memory");
            if (g == 1) asm volatile("bar.sync 4, 160;" ::: "memory");
            if (g == 2) asm volatile("bar.sync 5, 160;" ::: "memory");
            if (g == 3) asm volatile("bar.sync 6, 160;" ::: "memory");
            float pv[R][8];
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = 8 * g + rr;
                const int2 cr = cs[warp][r][lane];
                const unsigned w0 = (unsigned) cr.x ^ 0x80808080u, w1 = (unsigned) cr.y ^ 0x80808080u;
                float f[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) { f[j] = s8f(w0, j); f[4 + j] = s8f(w1, j); }
                const float dd = __half2float(ds[warp][r][lane >> 2]);
#pragma unroll
                for (int q = 0; q < R; ++q) {
                    float a = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a = fmaf(f[j], zz[q][j], a);
                        a = fmaf(f[4 + j], zz[q][4 + j], a);
                    }
                    pv[q][rr] = __fmul_rn(a, dd);
                }
            }
#pragma unroll
            for (int q = 0; q < R; ++q) {
                float* p = pv[q];
#pragma unroll
                for (int o = 16, n = 4; o >= 4; o >>= 1, n >>= 1) {
                    const bool up = (lane & o) != 0;
#pragma unroll
                    for (int i = 0; i < n; ++i) {
                        const float send = up ? p[i] : p[i + n];
                        const float keep = up ? p[i + n] : p[i];
                        p[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, o));
                    }
                }
                p[0] = __fadd_rn(p[0], __shfl_xor_sync(0xffffffffu, p[0], 2));
                p[0] = __fadd_rn(p[0], __shfl_xor_sync(0xffffffffu, p[0], 1));
                const float tt = __shfl_sync(0xffffffffu, p[0], 4 * (lane & 7));
                if ((lane >> 3) == g) gv[q] = tt;
            }
        }
    } else {
        // warp 4: inject row, then the W_up tile in 4 commit groups (rows 8g..8g+7 of every stream), released group by group
        if (inj) mv::tile_load<F, HCD, 1>(fdi, HC_LR + blockIdx.x, tl);
        asm volatile("bar.sync 2, 160;" ::: "memory");
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int k = 0; k < 16; ++k) {   // 4 streams x 8 rows x 32 int2 = 512 chunks of 16 bytes
                const int j = lane + 32 * k, sw = j >> 7, r = 8 * g + ((j >> 4) & 7), ch = j & 15;
                cp16_ef(reinterpret_cast<char*>(&cs[sw][r][0]) + ch * 16, codes + ((long) sw * E + i0 + r) * HC_LR + ch * 16);
            }
            {   // scales of the group's 32 rows: one 16-byte row each
                const int sw = lane >> 3, r = 8 * g + (lane & 7);
                cp16_ef(&ds[sw][r][0], scales + ((long) sw * E + i0 + r) * (HC_LR / 32));
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        cp_wait_group<3>(); asm volatile("bar.arrive 3, 160;" ::: "memory");
        cp_wait_group<2>(); asm volatile("bar.arrive 4, 160;" ::: "memory");
        cp_wait_group<1>(); asm volatile("bar.arrive 5, 160;" ::: "memory");
        cp_wait_group<0>(); asm volatile("bar.arrive 6, 160;" ::: "memory");
        HCF_T(4);
        if (inj) {
            // actN of every block is complete (barrier 1)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float out[1];
                mv::tile_dot<F, HCD, 1>(fdi, tl, mv::Act<HCD>{actN + r * S_ACTN}, out);
                if (lane == 0) lo[r * S_LO + HC_LR + blockIdx.x] = out[0] * (1.f / HC);
            }
        }
    }
    HCF_T(5);
    __syncthreads();   // z is read; v overlays it
    float (*v)[HC][32] = reinterpret_cast<float (*)[HC][32]>(&z[0][0]);   // R x HC x 32 floats <= R x HC_LR
    if (warp < HC)
#pragma unroll
        for (int q = 0; q < R; ++q) v[q][warp][lane] = __ldcg(xn + q * S_X + warp * E + i0 + lane) * sigm(gv[q]);
    __syncthreads();
    if (warp < R) {
        const int q = warp;
        const float mx = (((v[q][0][lane] + v[q][1][lane]) + v[q][2][lane]) + v[q][3][lane]) * (1.f / HC);
        xnf[q * E + i0 + lane] = mx;
        q8_group(actE + q * S_ACTE, E, blockIdx.x, mx);
    }
    HCF_T(6);
}

// ------------------------------------------------------------------------------------------ combine
// rows of a producer: m[r] = v; X_s[r] += v * 2 sigmoid(inj[s]); per-stream partials of X_s^2 (block sums)
// Fast paths for RPW = 1 and 2: the 4 streams are done in parallel by lanes 0..3 / 0..7 (same expressions and
// same sequential sums over rows and warps as before, bit-identical); no warp_sum over mostly-zero lanes.
template <int NW, int RPW = 1>
__device__ __forceinline__ void combine_rows(float v, int row0, float* __restrict__ m, float* __restrict__ X, const float* inj,
                                             float* parts) {
    __shared__ float sh[HC][NW];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if constexpr (RPW == 1) {
        const float vv = __shfl_sync(0xffffffffu, v, 0);
        if (lane == 0) m[row0] = vv;
        float sq = 0.f;
        if (lane < HC) {
            const float w = 2.f * sigm(inj[lane]);
            const float xn = X[lane * E + row0] + vv * w;
            X[lane * E + row0] = xn;
            sq = xn * xn;
        }
        __syncthreads();
        if (lane < HC) sh[lane][warp] = sq;
        __syncthreads();
        if (threadIdx.x < HC) {
            const int st = threadIdx.x;
            float b = sh[st][0];
#pragma unroll
            for (int w = 1; w < NW; ++w) b += sh[st][w];
            parts[st * PSTRIDE + blockIdx.x] = b;
        }
    } else if constexpr (RPW == 2) {
        const float vv0 = __shfl_sync(0xffffffffu, v, 0);
        const float vv1 = __shfl_sync(0xffffffffu, v, 1);
        if (lane == 0) m[row0] = vv0;
        if (lane == 1) m[row0 + 1] = vv1;
        const int ri = lane >> 2, sti = lane & 3;
        float sq = 0.f;
        if (lane < 2 * HC) {
            const float vv = ri ? vv1 : vv0;
            const float w = 2.f * sigm(inj[sti]);
            const float xn = X[sti * E + row0 + ri] + vv * w;
            X[sti * E + row0 + ri] = xn;
            sq = xn * xn;
        }
        __syncthreads();
        const float sq1 = __shfl_sync(0xffffffffu, sq, (lane & 3) + 4);
        if (lane < HC) sh[lane][warp] = __fadd_rn(sq, sq1);
        __syncthreads();
        if (threadIdx.x < HC) {
            const int st = threadIdx.x;
            float b = sh[st][0];
#pragma unroll
            for (int w = 1; w < NW; ++w) b += sh[st][w];
            parts[st * PSTRIDE + blockIdx.x] = b;
        }
    } else {
        float p[HC];
#pragma unroll
        for (int st = 0; st < HC; ++st) p[st] = 0.f;
        const bool own = lane < RPW;
        if (own) {
            const int row = row0 + lane;
            m[row] = v;
#pragma unroll
            for (int st = 0; st < HC; ++st) {
                const float w = 2.f * sigm(inj[st]);
                const float xn = X[st * E + row] + v * w;
                X[st * E + row] = xn;
                p[st] = xn * xn;
            }
        }
#pragma unroll
        for (int st = 0; st < HC; ++st) p[st] = warp_sum(p[st]);
        __syncthreads();
        if ((threadIdx.x & 31) == 0)
#pragma unroll
            for (int st = 0; st < HC; ++st) sh[st][threadIdx.x >> 5] = p[st];
        __syncthreads();
        if (threadIdx.x == 0)
#pragma unroll
            for (int st = 0; st < HC; ++st) {
                float b = sh[st][0];
#pragma unroll
                for (int w = 1; w < NW; ++w) b += sh[st][w];
                parts[st * PSTRIDE + blockIdx.x] = b;
            }
    }
}

// output projection (E rows, K inputs, q8_1 activation) + combine
template <class F, int K, int NW, int R = 1>
__global__ void __launch_bounds__(NW * 32) k_out_comb(F f, const int8_t* a, const float* inj, float* __restrict__ m, float* __restrict__ X, float* parts) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    static_assert(RPW <= 32, "rows per warp");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, K, RPW>(f, row0, t);
    // all rows' dots first (their activation reads overlap), then the combines
    float v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float out[RPW];
        mv::tile_dot<F, K, RPW>(f, t, mv::Act<K>{a + r * S_ACTV}, out);
        v[r] = 0.f;
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) v[r] = out[i];
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
        combine_rows<NW, RPW>(v[r], row0, m + r * E, X + r * S_X, inj + r * S_LO, parts + r * S_PARTS);
}

// ------------------------------------------------------------------------------------------ projections
// concatenated projection over row segments (formats Q8_0 / Q5_K, K = E), one q8_1 activation, f32 out
struct SegP {
    int nseg; int blk0[MAX_SEG + 1]; int row0[MAX_SEG];
    int rstart[MAX_SEG]; int rcount[MAX_SEG];   // optional row window inside w; rcount=0 means all rows
    WQ w[MAX_SEG];
    const int8_t* a; float* y;
};
constexpr int SEG_NW = 8;
template <class F, int R>
__device__ __forceinline__ void seg_rows(const F& f, int lb, int rows, int rstart, const int8_t* a, float* __restrict__ y) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int wg = lb * SEG_NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, (long) rstart + wg * RPW, t);
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float out[RPW];
        mv::tile_dot<F, E, RPW>(f, t, mv::Act<E>{a + r * S_ACTE}, out);
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (lane == i && wg * RPW + i < rows) y[r * S_PROJ + rstart + wg * RPW + i] = out[i];
    }
}
template <int R = 1>
__global__ void __launch_bounds__(SEG_NW * 32) k_mv_seg(SegP P) {
    int s = 0;
    while (s + 1 < P.nseg && (int) blockIdx.x >= P.blk0[s + 1]) ++s;
    const WQ& w = P.w[s];
    const int lb = blockIdx.x - P.blk0[s];
    const int rows = P.rcount[s] ? P.rcount[s] : w.rows;
    const int rs = P.rcount[s] ? P.rstart[s] : 0;
    float* y = P.y + P.row0[s];
    if (w.fmt == F_Q8_0) seg_rows<mv::FQ8<E>, R>(mv::FQ8<E>::mk(w.p[0], w.p[1], 0, 0), lb, rows, rs, P.a, y);
    else if (w.fmt == F_Q5_K) seg_rows<mv::FQ5K<E>, R>(mv::FQ5K<E>::mk(w.p[0], w.p[1], w.p[2], 0), lb, rows, rs, P.a, y);
    else if (w.fmt == F_Q4_K) seg_rows<mv::FQ4K<E>, R>(mv::FQ4K<E>::mk(w.p[0], w.p[1], 0, 0), lb, rows, rs, P.a, y);
    else if (w.fmt == F_Q6_K) seg_rows<mv::FQ6K<E>, R>(mv::FQ6K<E>::mk(w.p[0], w.p[1], w.p[2], w.p[3]), lb, rows, rs, P.a, y);
}
inline int seg_blocks(const WQ& w) {
    const int cpr = w.fmt == F_Q8_0 ? E / 16 : E / 32;
    const int rpw = mv::rpw_for(cpr);
    return (w.rows + SEG_NW * rpw - 1) / (SEG_NW * rpw);
}

// BF16 matrix (rows x K) times an f32 vector, one warp per row: y[r] = W[r] . x. Grid rows / NW.
template <int K, int NW, int R = 1, bool CHECK_OFF = false>
__global__ void __launch_bounds__(NW * 32) k_mv_bf16(const uint16_t* __restrict__ W, int rows, const float* __restrict__ x, float* __restrict__ y,
                                                     int xs = 0, int ys = 0) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * NW + warp;
    if (CHECK_OFF && q4_qsa_off) return;
    if (row >= rows) return;
    constexpr int IT = K / 8 / 32;
    const uint4* w = reinterpret_cast<const uint4*>(W + (size_t) row * K);
    uint4 wv[IT];
#pragma unroll
    for (int k = 0; k < IT; ++k) { const int4 r = mv::ldg_stream(reinterpret_cast<const int4*>(w) + lane + 32 * k); wv[k] = *reinterpret_cast<const uint4*>(&r); }
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < IT; ++k) {
            const float4* xp = reinterpret_cast<const float4*>(x + r * xs + (lane + 32 * k) * 8);
            const float4 x0 = xp[0], x1 = xp[1];
            const uint32_t u[4] = {wv[k].x, wv[k].y, wv[k].z, wv[k].w};
            a += __uint_as_float(u[0] << 16) * x0.x + __uint_as_float(u[0] & 0xFFFF0000u) * x0.y +
                 __uint_as_float(u[1] << 16) * x0.z + __uint_as_float(u[1] & 0xFFFF0000u) * x0.w +
                 __uint_as_float(u[2] << 16) * x1.x + __uint_as_float(u[2] & 0xFFFF0000u) * x1.y +
                 __uint_as_float(u[3] << 16) * x1.z + __uint_as_float(u[3] & 0xFFFF0000u) * x1.w;
        }
        a = warp_sum(a);
        if (lane == 0) y[r * ys + row] = a;
    }
}

// Q8_0 matrix (rows x K) times an f32 vector, one warp per row: y[r] = W[r] . x. Grid rows / NW.
// codes plane [row][K], scales plane [row][K/32]; lane bit of each 32-value block, deterministic b order.
template <int K, int NW, int R = 1>
__global__ void __launch_bounds__(NW * 32) k_mv_q8(const int8_t* __restrict__ codes, const half* __restrict__ scales, int rows,
                                                   const float* __restrict__ x, float* __restrict__ y, int xs = 0, int ys = 0) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * NW + warp;
    if (row >= rows) return;
    constexpr int NB = K / 32;
    const int8_t* c = codes + (size_t) row * K;
    const half* sc = scales + (size_t) row * NB;
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float a = 0.f;
#pragma unroll 4
        for (int b = 0; b < NB; ++b)
            a = fmaf(__half2float(sc[b]) * (float) c[b * 32 + lane], x[r * xs + b * 32 + lane], a);
        a = warp_sum(a);
        if (lane == 0) y[r * ys + row] = a;
    }
}

// ------------------------------------------------------------------------------------------ router
// 256 x 2048 BF16 (exact copy of the F32 tensor) + the shared-expert gate (F32 2048-vector) as row 256, f32
// activation xnf; one warp per row. The last block picks the top 8 by logit (ties: lower id), weights = softmax over
// the 8 picked logits, slot 8 = sigmoid(gate logit). Forced ids (by position) replace the choice.
constexpr int RT_NW = 8, RT_ROWS = NEXP + 1, RT_BLOCKS = (RT_ROWS + RT_NW - 1) / RT_NW;
// Plain step: one warp per block (RT_ROWS blocks, 32 threads) spreads the 1 MB read over every SM; R > 1 keeps the
// 8-warp shape, because the last block's selection uses one warp per row.
template <int R, int NW = RT_NW> struct RtShape { static constexpr int nw = NW, blocks = (RT_ROWS + NW - 1) / NW; };
// R rows: each warp's weight row is loaded once for all rows; the last block's warp r picks row r's experts
template <int R = 1, int NW = RT_NW>
__global__ void __launch_bounds__(NW * 32) k_router(Scr s, const uint16_t* __restrict__ W, const float* __restrict__ shg, int il) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * NW + warp;
    if (row < NEXP) {
        const uint4* w = reinterpret_cast<const uint4*>(W + (size_t) row * E);
        constexpr int IT = E / 8 / 32;
        uint4 wv[IT];
#pragma unroll
        for (int k = 0; k < IT; ++k) wv[k] = mv::ldg_side(w + lane + 32 * k);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < IT; ++k) {
                const float4* xp = reinterpret_cast<const float4*>(s.xnf + r * E + (lane + 32 * k) * 8);
                const float4 x0 = xp[0], x1 = xp[1];
                const uint32_t u[4] = {wv[k].x, wv[k].y, wv[k].z, wv[k].w};
                a += __uint_as_float(u[0] << 16) * x0.x + __uint_as_float(u[0] & 0xFFFF0000u) * x0.y +
                     __uint_as_float(u[1] << 16) * x0.z + __uint_as_float(u[1] & 0xFFFF0000u) * x0.w +
                     __uint_as_float(u[2] << 16) * x1.x + __uint_as_float(u[2] & 0xFFFF0000u) * x1.y +
                     __uint_as_float(u[3] << 16) * x1.z + __uint_as_float(u[3] & 0xFFFF0000u) * x1.w;
            }
            a = warp_sum(a);
            if (lane == 0) s.logit_r[r * (NEXP + 1) + row] = a;
        }
    } else if (row == NEXP) {
#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < E / 4 / 32; ++k) {
                const float4 g = __ldg(reinterpret_cast<const float4*>(shg) + lane + 32 * k);
                const float4 x = reinterpret_cast<const float4*>(s.xnf + r * E)[lane + 32 * k];
                a += g.x * x.x + g.y * x.y + g.z * x.z + g.w * x.w;
            }
            a = warp_sum(a);
            if (lane == 0) s.logit_r[r * (NEXP + 1) + row] = a;
        }
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(s.ticket, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (!last || warp >= R) return;
    __threadfence();
    if (warp) { s.logit_r += warp * (NEXP + 1); s.ids += warp * S_IDS; s.wts += warp * S_WTS; s.pos += warp; }
    constexpr int PL = NEXP / 32;
    float sel[PL];
#pragma unroll
    for (int j = 0; j < PL; ++j) sel[j] = __ldcg(s.logit_r + lane * PL + j);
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
// gate/up of NSLOT slots (slot k < TOPK: routed expert ids[k] of the banks, format F; slot TOPK: the shared expert,
// format FS), SwiGLU, q8_1 of the down input. Block: 16 warps x 2 rows = one q8_1 group of 32 down inputs.
constexpr int GU_NW = 16;
// Verify rows share experts: the distinct ids of the R rows' slots (in row-major first-occurrence order) are the
// "units"; unit u is loaded once and multiplied with every row that routed to it. Thread t < R * TOPK of warp 0 owns
// slot t; on return ue = id of unit u (or -1 past the last unit), uk[r] = row r's slot of that id (or -1).
template <int R>
__device__ __forceinline__ void expert_unit(const int* __restrict__ ids, int u, int* ue, int* uk) {
    static_assert(R * TOPK <= 56, "two warp halves hold every slot");
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < 32) {
        const int n = R * TOPK;
        if constexpr (R * TOPK <= 32) {
            const int id = lane < n ? ids[(lane / TOPK) * S_IDS + lane % TOPK] : -1;
            bool first = lane < n;
            for (int j = 0; j < n; ++j) {   // an earlier slot with the same id?
                const int o = __shfl_sync(0xffffffffu, id, j);
                if (j < lane && o == id) first = false;
            }
            const unsigned fm = __ballot_sync(0xffffffffu, first);
            const unsigned hit = __ballot_sync(0xffffffffu, first && __popc(fm & ((1u << lane) - 1u)) == u);
            int e = __shfl_sync(0xffffffffu, id, hit ? __ffs(hit) - 1 : 0);
            if (!hit) e = -1;
            if (lane < R) uk[lane] = -1;
            __syncwarp();
            if (lane < n && id == e && e >= 0) uk[lane / TOPK] = lane % TOPK;
            if (lane == 0) *ue = e;
        } else {
            const int l = lane;
            const int id0 = l < n ? ids[(l / TOPK) * S_IDS + l % TOPK] : -1;
            const int id1 = (l + 32) < n ? ids[((l + 32) / TOPK) * S_IDS + (l + 32) % TOPK] : -1;
            bool f0 = l < n, f1 = (l + 32) < n;
            for (int j = 0; j < 32; ++j) {
                const int o0 = __shfl_sync(0xffffffffu, id0, j);
                const int o1 = __shfl_sync(0xffffffffu, id1, j);
                if (j < l && o0 == id0) f0 = false;
                if (o0 == id1) f1 = false;
                if (j < l && o1 == id1) f1 = false;
            }
            const unsigned m0 = __ballot_sync(0xffffffffu, f0), m1 = __ballot_sync(0xffffffffu, f1);
            const int n0 = __popc(m0);
            const int r0 = f0 ? __popc(m0 & ((1u << l) - 1u)) : -1;
            const int r1 = f1 ? n0 + __popc(m1 & ((1u << l) - 1u)) : -1;
            const unsigned h0 = __ballot_sync(0xffffffffu, r0 == u);
            const unsigned h1 = __ballot_sync(0xffffffffu, r1 == u);
            const int src = h0 ? __ffs(h0) - 1 : (h1 ? __ffs(h1) - 1 : 0);
            const int e0 = __shfl_sync(0xffffffffu, id0, src);
            const int e1 = __shfl_sync(0xffffffffu, id1, src);
            const int e = h0 ? e0 : (h1 ? e1 : -1);
            if (lane == 0) *ue = e;
            if (l < R) {
                int sl = -1;
                if (e >= 0)
                    for (int k = 0; k < TOPK; ++k) if (ids[l * S_IDS + k] == e) sl = k;
                uk[l] = sl;
            }
        }
    }
    __syncthreads();
}

// grid (FF / 32, R * TOPK + 1): y < R * TOPK = unit (routed expert), y = R * TOPK the shared expert (all rows)
// Plain step only (R == 1). The shared expert's y slot is scheduled first (largest tile, Q8 vs routed Q4/Q5: LPT),
// and each matrix's tile is loaded right before its dot (one live tile instead of two). Arithmetic unchanged.
template <class F, class FS, int R = 1>
__global__ void __launch_bounds__(GU_NW * 32, 2) k_ffn_gu1(F g, F u, FS gs, FS us, const int8_t* a, const int* ids, int8_t* actD) {
    static_assert(R == 1, "k_ffn_gu1 is the plain step kernel");
    constexpr int RPW = 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slot = blockIdx.y == 0 ? TOPK : (int) blockIdx.y - 1;
    __shared__ float v[32];
    float og[RPW], ou[RPW];
    if (slot == TOPK) {
        if (blockIdx.z) return;
        const long row0 = blockIdx.x * 32 + warp * RPW;
        mv::Tile<FS, RPW> t;
        mv::tile_load<FS, E, RPW>(gs, row0, t);
        mv::tile_dot<FS, E, RPW>(gs, t, mv::Act<E>{a}, og);
        mv::tile_load<FS, E, RPW>(us, row0, t);
        mv::tile_dot<FS, E, RPW>(us, t, mv::Act<E>{a}, ou);
        if (lane < RPW) v[warp * RPW + lane] = silu(og[lane]) * ou[lane];
        __syncthreads();
        if (warp == 0) q8_group(actD + slot * ACT_D, FF, blockIdx.x, v[lane]);
        return;
    }
    a += blockIdx.z * S_ACTE; ids += blockIdx.z * S_IDS; actD += blockIdx.z * S_ACTD;
    const long row0 = (long) ids[slot] * FF + blockIdx.x * 32 + warp * RPW;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(g, row0, t);
    mv::tile_dot<F, E, RPW>(g, t, mv::Act<E>{a}, og);
    mv::tile_load<F, E, RPW>(u, row0, t);
    mv::tile_dot<F, E, RPW>(u, t, mv::Act<E>{a}, ou);
    if (lane < RPW) v[warp * RPW + lane] = silu(og[lane]) * ou[lane];
    __syncthreads();
    if (warp == 0) q8_group(actD + slot * ACT_D, FF, blockIdx.x, v[lane]);
}

template <class F, class FS, int R = 1>
__global__ void __launch_bounds__(GU_NW * 32, R == 1 ? 2 : 1) k_ffn_gu(F g, F u, FS gs, FS us, const int8_t* a, const int* ids, int8_t* actD) {
    constexpr int RPW = 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slot = blockIdx.y;
    __shared__ float v[R][32];
    __shared__ int ue, uk[R];
    float og[RPW], ou[RPW];
    if (slot == R * TOPK) {
        const long row0 = blockIdx.x * 32 + warp * RPW;
        mv::Tile<FS, RPW> tg, tu;
        mv::tile_load<FS, E, RPW>(gs, row0, tg);
        mv::tile_load<FS, E, RPW>(us, row0, tu);
#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            mv::tile_dot<FS, E, RPW>(gs, tg, mv::Act<E>{a + r * S_ACTE}, og);
            mv::tile_dot<FS, E, RPW>(us, tu, mv::Act<E>{a + r * S_ACTE}, ou);
            if (lane < RPW) v[r][warp * RPW + lane] = silu(lane ? og[1] : og[0]) * (lane ? ou[1] : ou[0]);
        }
        __syncthreads();
        if (warp < R) q8_group(actD + warp * S_ACTD + TOPK * ACT_D, FF, blockIdx.x, v[warp][lane]);
        return;
    }
    expert_unit<R>(ids, slot, &ue, uk);
    if (ue < 0) return;
    const long row0 = (long) ue * FF + blockIdx.x * 32 + warp * RPW;
    mv::Tile<F, RPW> tg, tu;
    mv::tile_load<F, E, RPW>(g, row0, tg);
    mv::tile_load<F, E, RPW>(u, row0, tu);
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        if (uk[r] < 0) continue;
        mv::tile_dot<F, E, RPW>(g, tg, mv::Act<E>{a + r * S_ACTE}, og);
        mv::tile_dot<F, E, RPW>(u, tu, mv::Act<E>{a + r * S_ACTE}, ou);
        if (lane < RPW) v[r][warp * RPW + lane] = silu(lane ? og[1] : og[0]) * (lane ? ou[1] : ou[0]);
    }
    __syncthreads();
    if (warp < R && uk[warp] >= 0) q8_group(actD + warp * S_ACTD + uk[warp] * ACT_D, FF, blockIdx.x, v[warp][lane]);
}

#ifndef DN_NB
#define DN_NB 2
#endif
#ifndef DN_MINB
#define DN_MINB 4
#endif
// routed rows per warp of the down matvec: must be a multiple of the shared expert's (the shared tile is
// loaded once per routed row group). Both are 1..2 for the compiled formats; the max also covers mixed
// (file, expert) pairs that are compiled but never selected, e.g. Q8_0 routed with a Q5_K shared expert.
template <class F, class FS>
__host__ __device__ constexpr int dn_rpw() {
    return mv::rpw_for(F::CPR) > mv::rpw_for(FS::CPR) ? mv::rpw_for(F::CPR) : mv::rpw_for(FS::CPR);
}
// down of NSLOT slots summed in slot order, weighted by wts[slot] (slot 8: the shared expert's sigmoid gate) into
// m[E]; combine into X; per-stream partials. R rows: the distinct experts of all rows' slots ("units") are loaded once,
// eight tiles in flight per batch; each (row, slot) product is parked in shared memory, then every row sums its slots in
// slot order exactly as the one-row kernel did.
template <class F, class FS, int NW, int R = 1, int NB = DN_NB, int MINB = DN_MINB, int RPW_ = 0>
__global__ void __launch_bounds__(NW * 32, MINB) k_ffn_dn(F d, FS ds, const int8_t* actD, const int* ids, const float* wts, const float* inj,
                                                          float* __restrict__ m, float* __restrict__ X, float* parts) {
    constexpr int RPW = RPW_ ? RPW_ : dn_rpw<F, FS>();
    constexpr int NS = R * TOPK;
    static_assert(NS <= 56, "two warp halves hold every slot");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    constexpr int RS = mv::rpw_for(FS::CPR);
    static_assert(RPW % RS == 0, "shared-expert rows per warp must divide the routed ones");
    __shared__ int uid[NS], nu;
    __shared__ signed char uk[NS][R];
    __shared__ float res[NW][R][TOPK][RPW];
    mv::Tile<FS, RS> tsh[RPW / RS];   // the shared expert's tiles: loaded once for all rows
#pragma unroll
    for (int k = 0; k < RPW / RS; ++k) mv::tile_load<FS, FF, RS>(ds, row0 + k * RS, tsh[k]);
    if (threadIdx.x < 32) {
        if constexpr (NS <= 32) {
            const int id = lane < NS ? ids[(lane / TOPK) * S_IDS + lane % TOPK] : -1;
            int fl = lane;   // first slot holding this id
            for (int j = NS - 1; j >= 0; --j) {
                const int o = __shfl_sync(0xffffffffu, id, j);
                if (j < lane && o == id) fl = j;
            }
            const unsigned fm = __ballot_sync(0xffffffffu, lane < NS && fl == lane);
            for (int i = lane; i < NS * R; i += 32) (&uk[0][0])[i] = -1;
            __syncwarp();
            if (lane < NS) {
                const int un = __popc(fm & ((1u << fl) - 1u));
                if (fl == lane) uid[un] = id;
                uk[un][lane / TOPK] = (signed char) (lane % TOPK);
            }
            if (lane == 0) nu = __popc(fm);
        } else {
            const int l = lane;
            const int id0 = l < NS ? ids[(l / TOPK) * S_IDS + l % TOPK] : -1;
            const int id1 = (l + 32) < NS ? ids[((l + 32) / TOPK) * S_IDS + (l + 32) % TOPK] : -1;
            int e0 = l, e1 = l + 32;   // earliest slot holding this id
            for (int j = 0; j < 32; ++j) {
                const int o0 = __shfl_sync(0xffffffffu, id0, j);
                const int o1 = __shfl_sync(0xffffffffu, id1, j);
                if (j < l && o0 == id0 && j < e0) e0 = j;
                if (o0 == id1 && j < e1) e1 = j;
                if (j < l && o1 == id1 && 32 + j < e1) e1 = 32 + j;
            }
            const bool f0 = l < NS && e0 == l;
            const bool f1 = (l + 32) < NS && e1 == l + 32;
            const unsigned m0 = __ballot_sync(0xffffffffu, f0);
            const unsigned m1 = __ballot_sync(0xffffffffu, f1);
            const int n0 = __popc(m0);
            auto rank_of = [&](int e) {
                return e < 32 ? __popc(m0 & ((1u << e) - 1u)) : n0 + __popc(m1 & ((1u << (e - 32)) - 1u));
            };
            const int un0 = l < NS ? (f0 ? __popc(m0 & ((1u << l) - 1u)) : rank_of(e0)) : -1;
            const int un1 = (l + 32) < NS ? (f1 ? n0 + __popc(m1 & ((1u << l) - 1u)) : rank_of(e1)) : -1;
            for (int i = l; i < NS * R; i += 32) (&uk[0][0])[i] = -1;
            __syncwarp();
            if (l < NS) {
                if (f0) uid[un0] = id0;
                uk[un0][l / TOPK] = (signed char) (l % TOPK);
            }
            if (l + 32 < NS) {
                if (f1) uid[un1] = id1;
                uk[un1][(l + 32) / TOPK] = (signed char) ((l + 32) % TOPK);
            }
            if (l == 0) nu = n0 + __popc(m1);
        }
    }
    __syncthreads();
    const int U = nu;
#pragma unroll 1
    for (int b0 = 0; b0 < U; b0 += NB) {
        mv::Tile<F, RPW> t[NB];
#pragma unroll
        for (int j = 0; j < NB; ++j)
            if (b0 + j < U) mv::tile_load<F, FF, RPW>(d, (long) uid[b0 + j] * E + row0, t[j]);
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            if (b0 + j >= U) break;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int k = uk[b0 + j][r];
                if (k < 0) continue;
                float out[RPW];
                mv::tile_dot<F, FF, RPW>(d, t[j], mv::Act<FF>{actD + r * S_ACTD + k * ACT_D}, out);
                if (lane == 0)
#pragma unroll
                    for (int i = 0; i < RPW; ++i) res[warp][r][k][i] = out[i];
            }
        }
    }
    __syncwarp();
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const int8_t* actDr = actD + rr * S_ACTD;
        const float* wr = wts + rr * S_WTS;
        float acc[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) acc[i] = 0.f;
#pragma unroll
        for (int sl = 0; sl < TOPK; ++sl) {
            const float wt = wr[sl];
#pragma unroll
            for (int i = 0; i < RPW; ++i) acc[i] += wt * res[warp][rr][sl][i];
        }
        {   // shared expert (its own format: rows per warp may differ; RPW rows as RPW / RS tiles of RS rows)
            const float wt = wr[TOPK];
#pragma unroll
            for (int k = 0; k < RPW / RS; ++k) {
                float out[RS];
                mv::tile_dot<FS, FF, RS>(ds, tsh[k], mv::Act<FF>{actDr + TOPK * ACT_D}, out);
#pragma unroll
                for (int i = 0; i < RS; ++i) acc[k * RS + i] += wt * out[i];
            }
        }
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) v = acc[i];
        combine_rows<NW, RPW>(v, row0, m + rr * E, X + rr * S_X, inj + rr * S_LO, parts + rr * S_PARTS);
    }
}

// ------------------------------------------------------------------------------------------ head, argmax
constexpr int HEAD_NW = 8;
template <class F, int R>
__global__ void __launch_bounds__(HEAD_NW * 32) k_head_r(F f, const int8_t* a, float* __restrict__ y, int nrows = VOCAB) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int row0 = (blockIdx.x * HEAD_NW + (threadIdx.x >> 5)) * RPW;
    if (row0 >= nrows) return;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, row0, t);
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float out[RPW];
        mv::tile_dot<F, E, RPW>(f, t, mv::Act<E>{a + r * S_ACTE}, out);
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (lane == i && row0 + i < nrows) y[(size_t) r * VOCAB + row0 + i] = out[i];
    }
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

// verify pass: row r at position pos[0] + r
__global__ void k_rows_pos(int* pos, int* rpos, int R) {
    const int r = threadIdx.x;
    if (r >= 1 && r < R) { pos[r] = pos[0] + r; rpos[r] = rpos[0] + r; }
}
// position advance of a prompt step without the head
__global__ void k_advance(int* pos, int* rpos) { *pos += 1; *rpos += 1; }

// ------------------------------------------------------------------------------------------ PLE (layer 1)
// rows (pinned host memory: [PLE_NH][72] IQ4_NL or [PLE_NH][136] Q8_0) -> pemb f32 [PLE_IN], value h * 128 + j.
// One block of 256. Q8=false: IQ4_NL blocks of 18 bytes; Q8=true: Q8_0 blocks of 34 bytes (half d + 32 int8).
// rows (pinned host memory: [PLE_NH][72] IQ4_NL or [PLE_NH][136] Q8_0) -> pemb f32 [PLE_IN], value h * 128 + j.
// One block of 256. The 16 rows are contiguous, so block blk = i / 32 runs across them: IQ4_NL 18 bytes per block,
// Q8_0 34 bytes (half d + 32 int8).
template <bool Q8>
__global__ void __launch_bounds__(256) k_ple_emb(const uint8_t* __restrict__ rows, float* __restrict__ pemb) {
    constexpr int BB = Q8 ? 34 : 18;
    for (int i = threadIdx.x; i < PLE_IN; i += 256) {
        const int blk = i / 32, l = i % 32;
        const uint8_t* b = rows + blk * BB;
        const float d = __half2float(__ushort_as_half((uint16_t) (b[0] | (b[1] << 8))));
        if (Q8) { pemb[i] = __fmul_rn(d, (float) (int8_t) b[2 + l]); continue; }
        const uint8_t q = b[2 + (l & 15)];
        pemb[i] = __fmul_rn(d, (float) kIQ4NL[l < 16 ? (q & 0xF) : (q >> 4)]);
    }
}

// key (HCD) | value (E) in pkv -> X_s += gated_s + silu(conv_s) (spec: build_ple). One block of 1024 threads; thread t
// owns channels c = t + 1024 k (k < 8), stream c / E. Writes the normed gated value of this position into the ring
// (row pos & 15) and its per-stream partials of X^2 (one partial per stream).
constexpr int PLE_NT = 1024;   // thread t: elements t and t + 1024 of each of the 4 streams
__global__ void __launch_bounds__(PLE_NT) k_ple_mix(Scr s, PleW w) {
    const int t = threadIdx.x;
    const int pos = *s.pos;
    __shared__ float red[HC][PLE_NT / 32];
    __shared__ float st_v[HC][3];   // per stream: rs of key, rs of X, gate
    // thread t covers element e = t and t + 1024 of each stream (2 x 4 streams = 8 channels)
    float key[HC][2], xq[HC][2], val[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) val[j] = s.pkv[HCD + t + j * PLE_NT];
#pragma unroll
    for (int st = 0; st < HC; ++st)
#pragma unroll
        for (int j = 0; j < 2; ++j) { key[st][j] = s.pkv[st * E + t + j * PLE_NT]; xq[st][j] = s.X[st * E + t + j * PLE_NT]; }
    auto bsum = [&](float v, int st) {   // block sum into red[st][*], result read by all after the barrier
        v = warp_sum(v);
        if ((t & 31) == 0) red[st][t >> 5] = v;
    };
    auto fin = [&](int st) {
        float r = 0.f;
        for (int k = 0; k < PLE_NT / 32; ++k) r += red[st][k];
        return r;
    };
    // rs of key and of X per stream
#pragma unroll
    for (int st = 0; st < HC; ++st) bsum(key[st][0] * key[st][0] + key[st][1] * key[st][1], st);
    __syncthreads();
    if (t < HC) st_v[t][0] = rsqrtf(fin(t) / (float) E + EPS);
    __syncthreads();
#pragma unroll
    for (int st = 0; st < HC; ++st) bsum(xq[st][0] * xq[st][0] + xq[st][1] * xq[st][1], st);
    __syncthreads();
    if (t < HC) st_v[t][1] = rsqrtf(fin(t) / (float) E + EPS);
    __syncthreads();
    // dot of the normed key and query per stream
#pragma unroll
    for (int st = 0; st < HC; ++st) {
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = st * E + t + j * PLE_NT;
            const float kn = key[st][j] * st_v[st][0] * w.norm_key[c];
            const float qn = xq[st][j] * st_v[st][1] * w.norm_query[c];
            d += kn * qn;
        }
        bsum(d, st);
    }
    __syncthreads();
    if (t < HC) {
        const float sc = fin(t) * (1.f / sqrtf((float) E));
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float sg = sc > 0.f ? 1.f : sc < 0.f ? -1.f : 0.f;
        st_v[t][2] = sigm(sg * mag);
    }
    __syncthreads();
    // gated value per stream, its RMSNorm (over E per stream) * norm_conv -> ring; conv; residual
    float gv[HC][2];
#pragma unroll
    for (int st = 0; st < HC; ++st) {
#pragma unroll
        for (int j = 0; j < 2; ++j) gv[st][j] = val[j] * st_v[st][2];
        bsum(gv[st][0] * gv[st][0] + gv[st][1] * gv[st][1], st);
    }
    __syncthreads();
    float rsg[HC];
#pragma unroll
    for (int st = 0; st < HC; ++st) rsg[st] = rsqrtf(fin(st) / (float) E + EPS);
    __syncthreads();
    float* ring = s.pring;
    float px[HC];
#pragma unroll
    for (int st = 0; st < HC; ++st) {
        px[st] = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = st * E + t + j * PLE_NT;
            const float nv = gv[st][j] * rsg[st] * w.norm_conv[c];
            ring[(size_t) (pos & (PLE_RING - 1)) * HCD + c] = nv;
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < PLE_K; ++k) {
                const int back = (PLE_K - 1 - k) * PLE_DIL;
                const float hv = k == PLE_K - 1 ? nv : (pos - back >= 0 ? ring[(size_t) ((pos - back) & (PLE_RING - 1)) * HCD + c] : 0.f);
                acc += w.conv[(size_t) c * PLE_K + k] * hv;
            }
            const float xn = xq[st][j] + (gv[st][j] + silu(acc));
            s.X[c] = xn;
            px[st] += xn * xn;
        }
    }
    __syncthreads();
#pragma unroll
    for (int st = 0; st < HC; ++st) bsum(px[st], st);
    __syncthreads();
    if (t < HC) s.parts[t * PSTRIDE] = fin(t);
}

// ------------------------------------------------------------------------------------------ MTP block input
// MTP entry (token y, trunk hidden H [HC][E]): cat_s = [rms(embd(y)) * enorm ; rms(H_s) * hnorm_s] (K = 2E) -> q8_1,
// one activation per stream (act + s * ACT_2E); eh_proj then maps each to the stream's E-vector.
constexpr int ACT_2E = q8_bytes(2 * E);
template <bool Q8>
__global__ void __launch_bounds__(1024) k_mtp_in(const int* tok, WQ emb, const float* __restrict__ enorm, const float* __restrict__ hnorm,
                                                 const float* __restrict__ H, int8_t* act) {
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    __shared__ float red[1 + HC][32];
    __shared__ float rs[1 + HC];
    const long row = *tok;
    float e[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = t + 1024 * j;
        const long o = row * (E / 32) + i / 32;
        const int li = i % 32;
        if (Q8) e[j] = __fmul_rn(__half2float(((const half*) emb.p[1])[o]), (float) ((const int8_t*) emb.p[0])[row * E + i]);
        else {
            const uint8_t q = ((const uint8_t*) emb.p[0])[o * 16 + (li & 15)];
            e[j] = __fmul_rn(__half2float(((const half*) emb.p[1])[o]), (float) kIQ4NL[li < 16 ? (q & 0xF) : (q >> 4)]);
        }
    }
    float h[HC][2];
#pragma unroll
    for (int st = 0; st < HC; ++st)
#pragma unroll
        for (int j = 0; j < 2; ++j) h[st][j] = H[st * E + t + 1024 * j];
    float v = warp_sum(e[0] * e[0] + e[1] * e[1]);
    if (l == 0) red[0][w] = v;
#pragma unroll
    for (int st = 0; st < HC; ++st) { v = warp_sum(h[st][0] * h[st][0] + h[st][1] * h[st][1]); if (l == 0) red[1 + st][w] = v; }
    __syncthreads();
    if (t <= HC) { float a = 0.f; for (int k = 0; k < 32; ++k) a += red[t][k]; rs[t] = rsqrtf(a / (float) E + EPS); }
    __syncthreads();
    // q8 groups: stream st, group g of 2E / 32 = 128; the embedding half (groups 0..63) is the same for every stream
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = t + 1024 * j, g = i / 32;
        const float en = e[j] * rs[0] * enorm[i];
#pragma unroll
        for (int st = 0; st < HC; ++st) {
            q8_group(act + st * ACT_2E, 2 * E, g, en);
            q8_group(act + st * ACT_2E, 2 * E, E / 32 + g, h[st][j] * rs[1 + st] * hnorm[st * E + i]);
        }
    }
}
// X_s = eh_proj cat_s (E rows, K = 2E) for the 4 streams (tile loaded once) + per-stream partials of X_s^2
template <class F, int NW>
__global__ void __launch_bounds__(NW * 32) k_mtp_eh(F f, const int8_t* act, float* __restrict__ X, float* parts) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, 2 * E, RPW>(f, row0, t);
#pragma unroll 1
    for (int st = 0; st < HC; ++st) {
        float out[RPW];
        mv::tile_dot<F, 2 * E, RPW>(f, t, mv::Act<2 * E>{act + st * ACT_2E}, out);
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) v = out[i];
        if (lane < RPW) X[st * E + row0 + lane] = v;
        const float b = block_sum<NW>(lane < RPW ? v * v : 0.f);
        if (threadIdx.x == 0) parts[st * PSTRIDE + blockIdx.x] = b;
    }
}
// ------------------------------------------------------------------------------------------ draft head
// rows idx[i] of a Q6_K head (planes ql K/2, qh K/4, sc K/16, d K/256 halves per row) -> compact row i
__global__ void k_gather_q6k(WQ src, WQ dst, const int* idx, int n) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const long r = idx[i];
    const int sz[4] = {E / 2, E / 4, E / 16, E / 256 * 2};
    for (int p = 0; p < 4; ++p)
        for (int b = threadIdx.x; b < sz[p]; b += blockDim.x)
            ((uint8_t*) dst.p[p])[(long) i * sz[p] + b] = ((const uint8_t*) src.p[p])[r * sz[p] + b];
}
// rows idx[i] of a Q8_0 head (codes [rows][E] bytes, half scales [rows][E/32]) -> compact row i
__global__ void k_gather_q8(WQ src, WQ dst, const int* idx, int n) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const long r = idx[i];
    const int sz[2] = {E, E / 16};
    for (int p = 0; p < 2; ++p)
        for (int b = threadIdx.x; b < sz[p]; b += blockDim.x)
            ((uint8_t*) dst.p[p])[(long) i * sz[p] + b] = ((const uint8_t*) src.p[p])[r * sz[p] + b];
}
// argmax over the n subset logits (ties: lower subset index) -> token map[i]; pred, tok (feed), pos += 1. One block.
__global__ void __launch_bounds__(1024) k_argmax_map(Scr s, const int* map, int n) {
    float bv = -INFINITY; int bi = 1 << 30;
    for (int i = threadIdx.x; i < n; i += 1024) { const float v = s.logits[i]; if (v > bv) { bv = v; bi = i; } }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[32]; __shared__ int si[32];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 32; ++w) if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        const int id = map[bi];
        *s.pred = id; *s.tok = id; *s.pos += 1; *s.rpos += 1;
    }
}
// ---- one-graph speculative round helpers (q4_spec.h)
// greedy acceptance count from the verify rows' argmax (pred) and the staged tokens [x, d1..dD] (tok):
// n = 1 + number of leading drafts that equal the previous row's prediction; also sets the graph switch value.
__global__ void k_accept_round(Scr s, int D, int* n_out, cudaGraphConditionalHandle handle) {
    if (threadIdx.x) return;
    int n = 1;
    while (n <= D && s.tok[n] == s.pred[n - 1]) ++n;
    *n_out = n;
    cudaGraphSetConditional(handle, (unsigned) n);
}
// draft-chain entry: copy trunk position / hidden into the MTP scratch; the token s.tok is staged by the host.
__global__ void k_draft_prep(int* smpos, int* smrpos, const int* tpos, const int* trpos, const float* src, float* dst) {
    if (threadIdx.x == 0) { smpos[0] = tpos[0]; smrpos[0] = trpos[0]; }
    for (int i = threadIdx.x; i < HCD; i += blockDim.x) dst[i] = src[i];
}
__global__ void k_hin_copy(float* dst, const float* src) {
    for (int i = threadIdx.x; i < HCD; i += blockDim.x) dst[i] = src[i];
}
__global__ void k_save_int(int* dst, const int* src) { if (threadIdx.x == 0) *dst = *src; }
// catch-up entry for chain position k (1..DMAX): MTP row at the old trunk position + k, token tok[k],
// hidden = verify row k-1 (row stride S_X).
__global__ void k_mtp_catch_prep(int* smpos, int* smrpos, int* smtok, const float* trX, const int* tpos,
                                 const int* trpos, const int* ttok, int k, float* dst) {
    if (threadIdx.x == 0) { smpos[0] = tpos[0] + k; smrpos[0] = trpos[0] + k; smtok[0] = ttok[k]; }
    const float* src = trX + (size_t) (k - 1) * S_X;
    for (int i = threadIdx.x; i < HCD; i += blockDim.x) dst[i] = src[i];
}
__global__ void k_round_pos_add(int* pos, int* rpos, const int* n) { *pos += *n; *rpos += *n; }
// log-probability of the drafted token (pred[0]) under the draft head's logits l[0..n): softmax over the table the
// head actually scored (full vocab, or the ranked subset; inv maps global token id -> row, null when full).
__global__ void __launch_bounds__(1024) k_draft_lp(const float* __restrict__ l, int n, const int* __restrict__ inv,
                                                   const int* __restrict__ tok, float* out) {
    __shared__ float sh[32];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 1024) m = fmaxf(m, l[i]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if (lane == 0) sh[wid] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = -INFINITY;
        for (int w = 0; w < 32; ++w) bm = fmaxf(bm, sh[w]);
        sh[0] = bm;
    }
    __syncthreads();
    const float mx = sh[0];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 1024) s += expf(l[i] - mx);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if (lane == 0) sh[wid] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bs = 0.f;
        for (int w = 0; w < 32; ++w) bs += sh[w];
        const int id = tok[0];
        const int idx = inv ? inv[id] : id;
        *out = (idx >= 0 && idx < n) ? (l[idx] - mx) - logf(bs) : -1e30f;
    }
}
__global__ void k_hprev_copy(const float* X, int stride, const int* n, float* hprev) {
    const float* src = X + (size_t) (*n - 1) * stride;
    for (int i = threadIdx.x; i < HCD; i += blockDim.x) hprev[i] = src[i];
}
}  // namespace dec
}  // namespace qw
