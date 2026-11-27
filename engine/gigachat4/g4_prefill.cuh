// g4_prefill.cuh — GigaChat4 chunk path: T prompt tokens at once (included by g4.cu after Engine).
//
//   void g4_prefill(Engine& e, const int* d_toks, int T, bool want_logits, cudaStream_t s)
//
// d_toks: T token ids (device) for positions *e.s.pos .. *e.s.pos + T - 1; returns with *e.s.pos += T. Leaves the
// state T decode steps leave: e.gst[il].S / .conv (GDN), e.mst[il].kv / .ik (MLA caches), and, if want_logits, the
// logits of the last row in e.s.logits. Needs T <= e.max_ctx - pos and T <= PF_TMAX (callers split longer prompts).
// Synchronises the stream once at entry (the position decides the selection path); never touches the decode graphs.
//
// Per layer (PREFILL.md has the full description and the measurements):
//   x[T][E] f32 residual -> GatedNorm (one block per token) -> f16 rows -> concatenated projection (tensor-core GEMM,
//   g4_pf_gemm.cuh) -> GDN: gdn_enqueue_rows (the decode block's T-row scan, bit-identical to T decode steps on
//   the same projection rows) | MLA: g4_pf_mla.cuh -> f16 rows -> output projection GEMM -> post-norm + residual +
//   next pre-norm (one kernel) -> FFN: dense SwiGLU GEMM pair (layer 0) | router + top-8, device grouping, grouped
//   expert GEMMs (gate|up fused with the clamped SwiGLU, down), shared expert GEMMs, slot-order combine fused into
//   the next post-norm.
// The last row's head runs through the decode kernels (out_norm finish + q8_1 + k_head), so the logits of a
// prefilled prompt are computed exactly as the decode step computes them from the same residual row.
#pragma once
#if !defined(G4_GDN_REAL) || !defined(G4_MLA_REAL)
#error "g4_prefill.cuh needs both real attention blocks (G4_GDN_REAL, G4_MLA_REAL)"
#endif
#include <nvtx3/nvToolsExt.h>

#include <functional>
#include <map>

#include "g4_pf_gemm.cuh"
#include "g4_pf_mla.cuh"
#include "g4_pf_gdn.cuh"

namespace g4 {
namespace pf4 {

constexpr int PF_TMAX = 2048;
constexpr int GNT = E / 8;           // 320 threads: 8 consecutive elements per thread (E-wide GatedNorms)
constexpr int GNW_ = GNT / 32;       // 10 warps
constexpr int MLA_PF_G = 64;         // rows per selection group (scores [G][max_ctx] f32)
constexpr int MAXJOBS = 8 * PF_TMAX / 16 + NEXP;
static_assert(GDN_NV * gdn::ROWF <= MLA_QBROWS && GDN_VD <= TOPK * E, "GDN chunk scratch aliases");

struct Buf {
    int tmax = 0, max_ctx = 0;
    float* x;        // [T][E] residual
    half* ah;        // [T][E] f16 normalized GEMM input
    float* af;       // [T][E] f32 normalized (router input)
    float* proj;     // [T][GDN_PROJ] (MLA rows use stride MLA_PROJ)
    float* m;        // [T][E] output projection / dense or shared down output
    float* vf;       // [T][4096]
    half* vh;        // [T][4096]
    int8_t* vq;      // [T][q8_bytes(4096)] (the GDN rows call writes it)
    float* rp;       // [T][NEXP]
    int *ids; float* wts; int *perm, *pidx; int4* jobs; int* njobs; int4* tjobs;
    half* act;       // [max(8T x FF, T x FF0)]
    half* acts;      // [T][FF]
    float* dout;     // [8T][E]; the MLA latent [T][32][512] aliases it
    half* qa;        // [T][1536]
    float* qb;       // [T][14336]
    half* qbh;       // [T][14336] f16 copy
    half* Q;         // [T][32][576]
    half* iq;        // [T][64][128]
    float* iw;       // [T][64]
    float* rope;     // [T][64]
    int* sel;        // [T][2048]
    int* posv;       // [T]: pos0 + i (device; selection groups read their first position here)
    void* mscr;      // decode MLA scratch for MLA_PF_G rows
    mla::Scr ms{};
    size_t bytes = 0;
};

// debug hooks (tests): all-row logits ([T][VOCAB] f32, head on the f16 rows) and per-layer dumps
struct Dbg {
    float* logits_all = nullptr;
    std::function<void(const char* name, int il, const float* dev, int T, int n)> dump;
};
inline Dbg& dbg() { static Dbg d; return d; }
// NVTX range per kernel class (tools/g4/pf_prof.sh assigns each kernel to the range around its launch)
struct Rg { explicit Rg(const char* n) { nvtxRangePushA(n); } ~Rg() { nvtxRangePop(); } };
// GDN path: 0 = g4_pf_gdn.cuh (parallel records + scan + parallel output), 1 = gdn.cuh gdn_enqueue_rows (G4PF_GDN_ROWS=1)
inline int& gdn_mode() { static int m = getenv("G4PF_GDN_ROWS") ? 1 : 0; return m; }

__device__ __forceinline__ float bfw(unsigned u, int j) { return __uint_as_float(j & 1 ? (u & 0xFFFF0000u) : (u << 16)); }

// ---------------------------------------------------------------------------------------------- GatedNorm (E)
// y = 2 * (v * rs * w) * sigmoid(down . silu(rs * (up . (w * v))))   (iface.h GNW; spec §2), one token per block,
// thread i owns elements 8i .. 8i+7. Block sums of the 17 partials in a fixed order.
// NT tokens per block: each weight load serves NT tokens; per token the arithmetic and the reduction order are the
// same whatever NT is (so a token's result does not depend on which tokens share its block). Every floating-point
// operation is an explicit round-to-nearest intrinsic: with plain expressions the compiler contracted the unrolled
// copies of the per-token code differently, so a token's bytes depended on its index in the block (chunks that did not
// start at a multiple of NT gave different results; tools/g4/g4pf unit checks this).
template <int NT>
struct GnSh { float red[GNW_][NT][17]; float tot[NT][17]; float u[NT][16]; };
template <int NT>
__device__ __forceinline__ void gn_apply(const GNW& g, const float (&v)[NT][8], float (&y)[NT][8], GnSh<NT>& sh) {
    const int tid = threadIdx.x, i0 = tid * 8, warp = tid >> 5, lane = tid & 31;
    float w[8];
    {
        const float4 a = *reinterpret_cast<const float4*>(g.w + i0), b = *reinterpret_cast<const float4*>(g.w + i0 + 4);
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    }
    float p[NT][17];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const uint4 u = *reinterpret_cast<const uint4*>(g.up + (size_t) r * E + i0);
        const unsigned uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) a = __fmaf_rn(bfw(uu[j >> 1], j), __fmul_rn(w[j], v[k][j]), a);
            p[k][r] = a;
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) a = __fmaf_rn(v[k][j], v[k][j], a);
        p[k][16] = a;
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
#pragma unroll
        for (int j = 0; j < 17; ++j) p[k][j] = dec::warp_sum(p[k][j]);
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < NT; ++k)
#pragma unroll
            for (int j = 0; j < 17; ++j) sh.red[warp][k][j] = p[k][j];
    }
    __syncthreads();
    if (tid < 17 * NT) {
        const int k = tid / 17, j = tid % 17;
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < GNW_; ++q) a = __fadd_rn(a, sh.red[q][k][j]);
        sh.tot[k][j] = a;
    }
    __syncthreads();
    float rs[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) rs[k] = rsqrtf(__fadd_rn(__fdiv_rn(sh.tot[k][16], (float) E), EPS));
    if (tid < 16 * NT) {
        const int k = tid / 16, r = tid % 16;
        const float z = __fmul_rn(rsqrtf(__fadd_rn(__fdiv_rn(sh.tot[k][16], (float) E), EPS)), sh.tot[k][r]);
        sh.u[k][r] = __fdiv_rn(z, __fadd_rn(1.f, expf(-z)));   // silu
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint4* dp = reinterpret_cast<const uint4*>(g.down + (size_t) (i0 + j) * 16);
        const uint4 a = dp[0], b = dp[1];
        const unsigned wd[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            float s = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                s = __fmaf_rn(__uint_as_float(wd[q] << 16), sh.u[k][2 * q], s);
                s = __fmaf_rn(__uint_as_float(wd[q] & 0xFFFF0000u), sh.u[k][2 * q + 1], s);
            }
            const float gt = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-s)));   // sigmoid
            y[k][j] = __fmul_rn(__fmul_rn(2.f, __fmul_rn(__fmul_rn(v[k][j], rs[k]), w[j])), gt);
        }
    }
    __syncthreads();   // sh is reused by the next call
}
__device__ __forceinline__ void store8h(half* dst, const float (&y)[8]) {
    uint4 o;
    o.x = pfg::pack2(y[0], y[1]); o.y = pfg::pack2(y[2], y[3]); o.z = pfg::pack2(y[4], y[5]); o.w = pfg::pack2(y[6], y[7]);
    *reinterpret_cast<uint4*>(dst) = o;
}
__device__ __forceinline__ void store8f(float* dst, const float (&y)[8]) {
    reinterpret_cast<float4*>(dst)[0] = make_float4(y[0], y[1], y[2], y[3]);
    reinterpret_cast<float4*>(dst)[1] = make_float4(y[4], y[5], y[6], y[7]);
}
__device__ __forceinline__ void load8f(const float* src, float (&y)[8]) {
    const float4 a = reinterpret_cast<const float4*>(src)[0], b = reinterpret_cast<const float4*>(src)[1];
    y[0] = a.x; y[1] = a.y; y[2] = a.z; y[3] = a.w; y[4] = b.x; y[5] = b.y; y[6] = b.z; y[7] = b.w;
}

// embedding (Q4_K row, dequantized as k_embed does) -> x; GatedNorm(attn_norm of layer 0) -> ah
__global__ void __launch_bounds__(GNT) k_embed_gn(const int* toks, WQ emb, GNW g, float* x, half* ah) {
    __shared__ GnSh<1> sh;
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    const long row = toks[t];
    const int sb = i0 / 256, j = (i0 % 256) / 32, l0 = i0 % 32;
    const uint8_t* meta = (const uint8_t*) emb.p[1] + (row * (E / 256) + sb) * 16;
    const uint8_t* qs = (const uint8_t*) emb.p[0] + (row * (E / 256) + sb) * 128 + (j >> 1) * 32;
    const float d = __half2float(*(const half*) meta), dmin = __half2float(*(const half*) (meta + 2));
    int sc, mm;
    mv::q4k_sm(j, meta + 4, sc, mm);
    float v[1][8], y[1][8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int l = l0 + k;
        const int c = (j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF);
        v[0][k] = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) sc), (float) c), __fmul_rn(dmin, (float) mm));
    }
    store8f(x + (size_t) t * E + i0, v[0]);
    gn_apply(g, v, y, sh);
    store8h(ah + (size_t) t * E + i0, y[0]);
}

// BF16 embedding rows (native FP8 file)
__global__ void __launch_bounds__(GNT) k_embed_gn_bf(const int* toks, const uint16_t* __restrict__ emb, GNW g, float* x, half* ah) {
    __shared__ GnSh<1> sh;
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    const uint16_t* r = emb + (long) toks[t] * E + i0;
    float v[1][8], y[1][8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[0][k] = __uint_as_float((unsigned) r[k] << 16);
    store8f(x + (size_t) t * E + i0, v[0]);
    gn_apply(g, v, y, sh);
    store8h(ah + (size_t) t * E + i0, y[0]);
}

// x += GN_post(m'); then GN_next(x) -> ah (f16) and af (f32, optional). m' = m, or for MoE layers the slot-order
// combine of the decode path: ((0 + w0 o0) + ... + w7 o7) + 1 * shared, o_k = dout[pidx[t][k]], shared = m.
template <bool MOE, int NT>
__global__ void __launch_bounds__(GNT) k_gn_post_pre(const float* m, const float* dout, const int* pidx, const float* wts, GNW gpost, GNW gnext,
                                                     float* x, half* ah, float* af, int T) {
    __shared__ GnSh<NT> sh;
    const int t0 = blockIdx.x * NT, i0 = threadIdx.x * 8;
    float v[NT][8], y[NT][8];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const int t = min(t0 + k, T - 1);   // padding tokens of the last block repeat the last row (not stored)
        if constexpr (MOE) {
            int pi[TOPK]; float w[TOPK];
#pragma unroll
            for (int q = 0; q < TOPK; ++q) { pi[q] = pidx[t * TOPK + q]; w[q] = wts[t * TOPK + q]; }
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int q = 0; q < TOPK; ++q) {
                float o[8];
                load8f(dout + (size_t) pi[q] * E + i0, o);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(w[q], o[j], acc[j]);
            }
            float o[8];
            load8f(m + (size_t) t * E + i0, o);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[k][j] = __fadd_rn(acc[j], o[j]);   // shared slot, weight 1
        } else {
            load8f(m + (size_t) t * E + i0, v[k]);
        }
    }
    gn_apply<NT>(gpost, v, y, sh);
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const int t = min(t0 + k, T - 1);
        float xv[8];
        load8f(x + (size_t) t * E + i0, xv);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[k][j] = __fadd_rn(xv[j], y[k][j]);
        if (t0 + k < T) store8f(x + (size_t) t * E + i0, v[k]);
    }
    gn_apply<NT>(gnext, v, y, sh);
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        if (t0 + k >= T) break;
        const int t = t0 + k;
        store8h(ah + (size_t) t * E + i0, y[k]);
        if (af) store8f(af + (size_t) t * E + i0, y[k]);
    }
}
constexpr int GN_TOK = 4;   // tokens per GatedNorm block

// ---------------------------------------------------------------------------------------------- router
// logits = W[e] . af[t] (W bf16 [192][2560], f32 activation), probs = sigmoid. Block: RT_TOK tokens, 8 warps; warp w
// takes experts w, w + 8, ...; lane l sums the 8-value groups l + 32 i in order, then a butterfly.
constexpr int RT_TOK = 4;
__global__ void __launch_bounds__(256) k_router(const float* __restrict__ af, const uint16_t* __restrict__ W, float* rp, int T) {
    __shared__ __align__(16) float xs[RT_TOK][E];
    const int t0 = blockIdx.x * RT_TOK, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nt = min(RT_TOK, T - t0);
    for (int i = threadIdx.x; i < RT_TOK * E / 4; i += 256) {
        const int k = i / (E / 4), c = i % (E / 4);
        reinterpret_cast<float4*>(xs[k])[c] = k < nt ? reinterpret_cast<const float4*>(af + (size_t) (t0 + k) * E)[c] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
    for (int e = warp; e < NEXP; e += 8) {
        const uint4* w = reinterpret_cast<const uint4*>(W + (size_t) e * E);
        float a[RT_TOK] = {};
#pragma unroll 2
        for (int i = 0; i < E / 8 / 32; ++i) {
            const uint4 wv = __ldg(w + lane + 32 * i);
            const unsigned u[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int k = 0; k < RT_TOK; ++k) {
                const float4 x0 = reinterpret_cast<const float4*>(xs[k])[(lane + 32 * i) * 2];
                const float4 x1 = reinterpret_cast<const float4*>(xs[k])[(lane + 32 * i) * 2 + 1];
                a[k] += bfw(u[0], 0) * x0.x + bfw(u[0], 1) * x0.y + bfw(u[1], 0) * x0.z + bfw(u[1], 1) * x0.w +
                        bfw(u[2], 0) * x1.x + bfw(u[2], 1) * x1.y + bfw(u[3], 0) * x1.z + bfw(u[3], 1) * x1.w;
            }
        }
#pragma unroll
        for (int k = 0; k < RT_TOK; ++k) {
            const float z = dec::warp_sum(a[k]);
            if (lane == 0 && k < nt) rp[(size_t) (t0 + k) * NEXP + e] = dec::sigm(z);
        }
    }
}
// register-tiled variant (Inkling's k_pf_router_p shape): block = 8 tokens x 16 experts, warp = 4 experts x 8 tokens;
// lane l sums the 8-value groups l + 32 i in order (fixed order per (token, expert), whatever the tile), butterfly.
constexpr int RPT = 8, RPE = 16;
__global__ void __launch_bounds__(128) k_router_t(const float* __restrict__ af, const uint16_t* __restrict__ W, float* rp, int T) {
    const int t0 = blockIdx.x * RPT, e0 = blockIdx.y * RPE + (threadIdx.x >> 5) * 4, lane = threadIdx.x & 31;
    const int nt = min(RPT, T - t0);
    const float4* x[RPT];
#pragma unroll
    for (int k = 0; k < RPT; ++k) x[k] = reinterpret_cast<const float4*>(af + (size_t) (t0 + min(k, nt - 1)) * E);
    const uint4* w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = reinterpret_cast<const uint4*>(W + (size_t) (e0 + j) * E);
    float a[4][RPT] = {};
#pragma unroll 2
    for (int i = 0; i < E / 8 / 32; ++i) {
        const int g = lane + 32 * i;
        uint4 wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = __ldg(w[j] + g);
#pragma unroll
        for (int k = 0; k < RPT; ++k) {
            const float4 x0 = __ldg(x[k] + 2 * g), x1 = __ldg(x[k] + 2 * g + 1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned u[4] = {wv[j].x, wv[j].y, wv[j].z, wv[j].w};
                // explicit fma chain: a sum of several products leaves the contraction to the compiler, which may
                // differ between the unrolled (j, k) copies
                float t = a[j][k];
                t = __fmaf_rn(bfw(u[0], 0), x0.x, t); t = __fmaf_rn(bfw(u[0], 1), x0.y, t);
                t = __fmaf_rn(bfw(u[1], 0), x0.z, t); t = __fmaf_rn(bfw(u[1], 1), x0.w, t);
                t = __fmaf_rn(bfw(u[2], 0), x1.x, t); t = __fmaf_rn(bfw(u[2], 1), x1.y, t);
                t = __fmaf_rn(bfw(u[3], 0), x1.z, t); t = __fmaf_rn(bfw(u[3], 1), x1.w, t);
                a[j][k] = t;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < RPT; ++k) {
            const float z = dec::warp_sum(a[j][k]);
            if (lane == 0 && k < nt) rp[(size_t) (t0 + k) * NEXP + e0 + j] = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-z)));
        }
}
// top 8 by p + bias (ties: lower id), weights p / (sum + 1e-20) * 2.5; forced ids by absolute position (decode's
// Scr::forced layout [pos][NL][TOPK]); one warp per token
__global__ void __launch_bounds__(256) k_topk8(const float* rp, const float* __restrict__ bias, const int* forced, const int* dpos, int il,
                                               int T, int* ids_out, float* wts_out) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const float* pr = rp + (size_t) t * NEXP;
    float sel[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) sel[j] = pr[lane * 6 + j] + bias[lane * 6 + j];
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
    if (forced) {
        const int* f = forced + ((size_t) (*dpos + t) * NL + il) * TOPK;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) ids[k] = f[k];
    }
    if (lane == 0) {
        float w8[TOPK], sum = 0.f;
        for (int k = 0; k < TOPK; ++k) { w8[k] = pr[ids[k]]; sum += w8[k]; }
        for (int k = 0; k < TOPK; ++k) { ids_out[t * TOPK + k] = ids[k]; wts_out[t * TOPK + k] = w8[k] / (sum + 1e-20f) * ROUTED_SCALE; }
    }
}

// deterministic grouping of (token, slot) pairs by expert (Inkling's k_pf_group with NEXP = 192): pair order
// (token, then slot) within an expert; jobs of <= jb pairs. perm[pos] = token, pidx[t * 8 + k] = pos.
constexpr int GRP_T = 1024;
__global__ void __launch_bounds__(GRP_T) k_group(const int* ids, int T, int jb, int jt, int* perm, int* pidx, int4* jobs, int* njobs, int4* tjobs) {
    // jt > 0: an expert's last jobs remainder of <= jt pairs goes to the tail list tjobs (run with a jt-token tile);
    // njobs[0] = main jobs, njobs[1] = tail jobs. The pair order and positions do not depend on jb / jt.
    __shared__ int cnt[NEXP], run[NEXP];
    __shared__ int wc[GRP_T / 32][NEXP];
    const int n = T * TOPK, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < NEXP) cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += GRP_T) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    if (tid == 0) {
        int a = 0, j = 0, jj = 0;
        for (int x = 0; x < NEXP; ++x) {
            const int c = cnt[x];
            int full = c / jb, rem = c % jb;
            if (rem > 0 && (jt == 0 || rem > jt)) { ++full; rem = 0; }
            for (int q = 0; q < full; ++q) jobs[j + q] = make_int4(x, a + q * jb, min(jb, c - q * jb), 0);
            if (rem > 0) tjobs[jj++] = make_int4(x, a + full * jb, rem, 0);
            run[x] = a; a += c; j += full;
        }
        njobs[0] = j; njobs[1] = jj;
    }
    for (int b = 0; b < n; b += GRP_T) {
        for (int x = tid; x < GRP_T / 32 * NEXP; x += GRP_T) (&wc[0][0])[x] = 0;
        __syncthreads();
        const int i = b + tid;
        const int e = i < n ? ids[i] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        const int rank = __popc(peers & ((1u << lane) - 1u));
        if (e >= 0 && rank == 0) wc[warp][e] = __popc(peers);
        __syncthreads();
        if (tid < NEXP) {
            int base = run[tid];
            for (int w = 0; w < GRP_T / 32; ++w) { const int c = wc[w][tid]; wc[w][tid] = base; base += c; }
            run[tid] = base;
        }
        __syncthreads();
        if (e >= 0) { const int pos = wc[warp][e] + rank; perm[pos] = i / TOPK; pidx[i] = pos; }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------- small kernels
__global__ void k_f2h(const float* __restrict__ a, half* __restrict__ b, long n) {
    const long i = (blockIdx.x * (long) blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    const float4 v = *reinterpret_cast<const float4*>(a + i);
    reinterpret_cast<half2*>(b + i)[0] = __floats2half2_rn(v.x, v.y);
    reinterpret_cast<half2*>(b + i)[1] = __floats2half2_rn(v.z, v.w);
}
__global__ void k_posv(const int* dpos, int T, int* posv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) posv[i] = *dpos + i;
}
__global__ void k_pos_add(int* pos, int n) { *pos += n; }
// out_norm partials of the decode path over x (as k_gn_fin<POST> emits them for the next norm): GN_B blocks of GN_T
__global__ void __launch_bounds__(dec::GN_T) k_last_parts(const float* x, GNW g, float* xdst, float* parts) {
    const int i = blockIdx.x * dec::GN_T + threadIdx.x;
    const float v = x[i];
    xdst[i] = v;
    float p[dec::NP];
    dec::elem_parts(g, i, v, p);
    dec::block_parts(p, parts + blockIdx.x * dec::NP);
}

// ---------------------------------------------------------------------------------------------- buffers
template <class T> static T* pf_alloc(size_t n, size_t& acc) {
    T* p; CK(cudaMalloc(&p, n * sizeof(T))); acc += n * sizeof(T); return p;
}
inline Buf& buf_for(int max_ctx) {
    static std::map<int, Buf*> bufs;
    auto it = bufs.find(max_ctx);
    if (it != bufs.end()) return *it->second;
    Buf* b = new Buf();
    const size_t T = PF_TMAX;
    size_t& a = b->bytes;
    b->tmax = PF_TMAX; b->max_ctx = max_ctx;
    b->x = pf_alloc<float>(T * E, a); b->ah = pf_alloc<half>(T * E, a); b->af = pf_alloc<float>(T * E, a);
    b->proj = pf_alloc<float>(T * GDN_PROJ, a); b->m = pf_alloc<float>(T * E, a);
    b->vf = pf_alloc<float>(T * GDN_VD, a); b->vh = pf_alloc<half>(T * GDN_VD, a); b->vq = pf_alloc<int8_t>(T * q8_bytes(GDN_VD), a);
    b->rp = pf_alloc<float>(T * NEXP, a);
    b->ids = pf_alloc<int>(T * TOPK, a); b->wts = pf_alloc<float>(T * TOPK, a);
    b->perm = pf_alloc<int>(T * TOPK, a); b->pidx = pf_alloc<int>(T * TOPK, a);
    b->jobs = pf_alloc<int4>(MAXJOBS, a); b->njobs = pf_alloc<int>(2, a); b->tjobs = pf_alloc<int4>(NEXP, a);
    b->act = pf_alloc<half>(std::max(T * TOPK * FF, T * FF0), a); b->acts = pf_alloc<half>(T * FF, a);
    b->dout = pf_alloc<float>(std::max(T * TOPK * E, T * MLA_H * MLA_KVR), a);
    b->qa = pf_alloc<half>(T * MLA_QR, a); b->qb = pf_alloc<float>(T * MLA_QBROWS, a); b->qbh = pf_alloc<half>(T * MLA_QBROWS, a);
    b->Q = pf_alloc<half>(T * MLA_H * MLA_KV, a); b->iq = pf_alloc<half>(T * IDX_H * IDX_D, a);
    b->iw = pf_alloc<float>(T * IDX_H, a); b->rope = pf_alloc<float>(T * 64, a);
    b->sel = pf_alloc<int>(T * IDX_TOPK, a); b->posv = pf_alloc<int>(T, a);
    const size_t ms = mla_scratch_bytes_rows(max_ctx, MLA_PF_G);
    b->mscr = pf_alloc<uint8_t>(ms, a);
    mla::scr_layout(max_ctx, MLA_PF_G, (char*) b->mscr, &b->ms);
    CK(cudaFuncSetAttribute(pfm::k_pf_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pfm::AT_SMEM));
    CK(cudaFuncSetAttribute(pfm::k_pf_attn2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pfm::A2_SMEM));
    CK(cudaFuncSetAttribute(mla::k_idx_scan, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) mla::scan_smem(MLA_PF_G)));
    bufs[max_ctx] = b;
    fprintf(stderr, "g4 prefill: scratch %.1f MB for chunks of %d tokens\n", a / 1e6, PF_TMAX);
    return *b;
}

}  // namespace pf4

namespace pf4 {
// The cache rows (MLA latent kv and indexer key) of an MLA layer for T rows at positions *dpos .. *dpos + T - 1, from
// B.ah (GatedNorm(attn_norm) of the rows, f16): the projection GEMMs and the glue that writes the caches, nothing
// after. Used for the MTP block's prompt catch-up (il = MTP_LAYER): a catch-up row only leaves its cache rows behind.
inline void pf_mla_cache_rows(Engine& e, Buf& B, int il, int T, const int* dpos, cudaStream_t s) {
    const Layer& L = e.m.L[il];
    const int ldp = L.proj_rows;
    for (int k = 0; k < L.nproj; ++k) pfg::dense(L.proj[k].w, E, B.ah, E, T, B.proj + L.proj[k].row0, ldp, s);
    const MlaW& W = L.mla_w;
    MlaState& st = e.mst[il];
    pfm::G1C g1{dpos, B.proj, ldp, W.q_a_norm, W.kv_a_norm, W.ik_norm, W.rope_freq, mla::mla_rope_mode(), powf(1e5f, -2.0f / 64.0f),
                st.kv, st.ik, st.max_ctx, B.qa, B.iw, B.rope};
    pfm::k_pf_mla_glue1<<<dim3(mla::G1_NB, T), mla::G1_T, 0, s>>>(g1);
    CK(cudaGetLastError());
}
}  // namespace pf4

// ================================================================================================== entry point
// Chunks with rows beyond 2,048 positions (real selection) are accepted (verified on S5, PREFILL.md); G4PF_NODEEP=1
// or pf4::allow_deep() = false makes g4_prefill_handles() refuse them.
namespace pf4 { inline bool& allow_deep() { static bool a = getenv("G4PF_NODEEP") == nullptr; return a; } }
// what g4_prefill accepts: 1 <= T <= 2048, pos0 + T <= max_ctx, and (unless allow_deep) pos0 + T <= 2048.
// Callers check this first and use the token path otherwise; g4_prefill exits with a message on anything else.
inline bool g4_prefill_handles(const Engine& e, int pos0, int T) {
    if (e.fx && getenv("G4PF_FX_TOKEN")) return false;   // FP8 / BF16 weights: force the token path (tests)
    return T >= 1 && T <= pf4::PF_TMAX && pos0 >= 0 && pos0 + T <= e.max_ctx && (pf4::allow_deep() || pos0 + T <= IDX_TOPK);
}
inline void g4_prefill(Engine& e, const int* d_toks, int T, bool want_logits, cudaStream_t s) {
    using namespace pf4;
    if (T <= 0) return;   // nothing to do; pos unchanged
    if (T > PF_TMAX) { fprintf(stderr, "g4_prefill: T %d > %d\n", T, PF_TMAX); exit(1); }
    Buf& B = buf_for(e.max_ctx);
    int pos0 = 0;
    CK(cudaMemcpyAsync(&pos0, e.s.pos, 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    if (pos0 + T > e.max_ctx) { fprintf(stderr, "g4_prefill: %d + %d positions exceed max_ctx %d\n", pos0, T, e.max_ctx); exit(1); }
    const bool deep = pos0 + T > IDX_TOPK;   // some row attends to a real selection
    if (deep && !allow_deep()) {
        fprintf(stderr, "g4_prefill: rows beyond %d positions (pos %d, T %d) are not enabled (stage 2 unverified); use the token path\n", IDX_TOPK, pos0, T);
        exit(1);
    }
    Dbg& D = dbg();
    auto dump = [&](const char* n, int il, const float* d, int len) { if (D.dump) { CK(cudaStreamSynchronize(s)); D.dump(n, il, d, T, len); } };
    const Model& M = e.m;
    {
    Rg r_("glue");
    k_posv<<<(T + 255) / 256, 256, 0, s>>>(e.s.pos, T, B.posv);
    if (e.fx) k_embed_gn_bf<<<T, GNT, 0, s>>>(d_toks, (const uint16_t*) M.tok_embd.p[0], M.L[0].attn_norm, B.x, B.ah);
    else k_embed_gn<<<T, GNT, 0, s>>>(d_toks, M.tok_embd, M.L[0].attn_norm, B.x, B.ah);
    }
    CK(cudaGetLastError());
    dump("embd", -1, B.x, E);
    for (int il = 0; il < NL; ++il) {
        const Layer& L = M.L[il];
        const int ldp = L.proj_rows;
        { Rg r_("gemm.proj"); for (int k = 0; k < L.nproj; ++k) pfg::dense(L.proj[k].w, E, B.ah, E, T, B.proj + L.proj[k].row0, ldp, s); }
        dump("proj", il, B.proj, ldp);
        if (!L.mla) {
            Rg r_("gdn");
            if (gdn_mode() == 1) {
                gdn_enqueue_rows(L.gdn, e.gst[il], B.proj, ldp, T, e.s.pos, B.vq, B.vf, s);
                CK(cudaGetLastError());
                const long n = (long) T * GDN_VD;
                k_f2h<<<(unsigned) ((n / 4 + 255) / 256), 256, 0, s>>>(B.vf, B.vh, n);
            } else {   // records in B.qb ([T][32][392] <= [T][14336]), raw o in B.dout
                pfgdn::gdn_chunk(L.gdn, e.gst[il], B.proj, ldp, T, e.s.pos, B.qb, B.dout, B.vh, D.dump ? B.vf : nullptr, s);
            }
        } else {
            const MlaW& W = L.mla_w;
            MlaState& st = e.mst[il];
            pfm::G1C g1{e.s.pos, B.proj, ldp, W.q_a_norm, W.kv_a_norm, W.ik_norm, W.rope_freq, mla::mla_rope_mode(), powf(1e5f, -2.0f / 64.0f),
                        st.kv, st.ik, st.max_ctx, B.qa, B.iw, B.rope};
            Rg r_("mla.glue");
            pfm::k_pf_mla_glue1<<<dim3(mla::G1_NB, T), mla::G1_T, 0, s>>>(g1);
            CK(cudaGetLastError());
            const int bn = pfg::bn_dense(T), gx = (T + bn - 1) / bn;
            {   // q_b | iq_b -> f32 rows (+ f16 copy: the absorption GEMM's activation)
                Rg r2_("gemm.qb");
                pfg::GemmP g{};
                g.w = pfg::planes(W.qb_cat); g.M = MLA_QBROWS; g.X = B.qa; g.ldx = MLA_QR; g.T = T; g.Y = B.qb; g.Yh = B.qbh; g.ldy = MLA_QBROWS;
                g.epi = pfg::EPI_F32H; g.shift = pfg::wshift(W.qb_cat, MLA_QR);
                pfg::gemm_any(MLA_QR, W.qb_cat.fmt, g, gx, bn, s);
            }
            {   // q_abs_h = k_b[h] q_nope_h (rows h*512 + c, K = 128; head h reads q_nope at column 192 h), x scale -> Q
                Rg r2_("gemm.kb");
                pfg::GemmP g{};
                g.w = pfg::planes(W.k_b); g.M = MLA_H * MLA_KVR; g.X = B.qbh; g.ldx = MLA_QBROWS; g.T = T; g.xgrp = MLA_KVR; g.xcol = MLA_QHD;
                g.Yh = B.Q; g.ldy = MLA_H * MLA_KV; g.scale = (float) MLA_SCALE; g.ogrp = MLA_KVR; g.ostride = MLA_KV; g.epi = pfg::EPI_H16;
                g.shift = pfg::wshift(W.k_b, MLA_DN);
                pfg::gemm_any(MLA_DN, W.k_b.fmt, g, gx, bn, s);
            }
            pfm::k_pf_qrope<<<T, 256, 0, s>>>(B.qb, B.rope, B.Q, B.iq);
            CK(cudaGetLastError());
            if (deep) {   Rg r2_("mla.select"); // selection for the rows beyond 2048 positions, groups of MLA_PF_G rows (decode kernels)
                const int r_first = std::max(0, IDX_TOPK - pos0);   // first row with pos + 1 > 2048
                for (int g0 = r_first; g0 < T; g0 += MLA_PF_G) {
                    const int G = std::min(MLA_PF_G, T - g0);
                    mla::Scr q = B.ms;
                    q.iq = B.iq + (size_t) g0 * IDX_H * IDX_D; q.iw = B.iw + (size_t) g0 * IDX_H; q.sel = B.sel + (size_t) g0 * IDX_TOPK;
                    CK(cudaMemsetAsync(q.hist1, 0, (size_t) G * 2048 * 4, s));
                    CK(cudaMemsetAsync(q.hist2, 0, (size_t) G * 2048 * 4, s));
                    CK(cudaMemsetAsync(q.tk, 0, (size_t) G * sizeof(mla::TkState), s));
                    mla::ScanP sp{B.posv + g0, st.ik, st.max_ctx, G, nullptr, IDX_TOPK, q};
                    mla::k_idx_scan<<<32, 128, mla::scan_smem(G), s>>>(sp);
                    mla::TkP tp{B.posv + g0, st.max_ctx, nullptr, nullptr, q};
                    mla::k_topk_a<<<dim3(TK_G, G), mla::TK_T, 0, s>>>(tp);
                    mla::k_topk_b<<<dim3(TK_G, G), mla::TK_T, 0, s>>>(tp);
                    mla::k_topk_c<<<dim3(TK_G, G), mla::TK_T, 0, s>>>(tp);
                    CK(cudaGetLastError());
                }
            }
            half* lat = reinterpret_cast<half*>(B.dout);
            Rg r3_("mla.attn");
            // rows with <= 2048 positions: pairs of queries per block (k_pf_attn2) unless G4PF_ATT1; deeper rows:
            // one query per block over its selection list. Both give the same per-row results.
            const int r_sh = std::min(T, std::max(0, IDX_TOPK - pos0));   // rows [0, r_sh) attend to every position
            static const bool att1 = getenv("G4PF_ATT1") != nullptr;
            if (r_sh > 0 && !att1) {
                pfm::At2 a2{e.s.pos, st.kv, B.Q, r_sh, lat};
                pfm::k_pf_attn2<<<(r_sh + 1) / 2, pfm::AT_T, pfm::A2_SMEM, s>>>(a2);
            }
            const int r1 = att1 ? 0 : r_sh;
            if (r1 < T) {
                pfm::AtC ac{e.s.pos, st.kv, B.Q, B.sel, r1, lat};
                pfm::k_pf_attn<<<T - r1, pfm::AT_T, pfm::AT_SMEM, s>>>(ac);
            }
            CK(cudaGetLastError());
            {   // v_b[h] (rows h*128 + d, K = 512) against head h's latent, x sigmoid(gate) -> f16 (+ f32) rows
                Rg r4_("gemm.vb");
                pfg::GemmP g{};
                g.w = pfg::planes(W.v_b); g.M = MLA_H * MLA_DV; g.X = lat; g.ldx = MLA_H * MLA_KVR; g.T = T; g.xgrp = MLA_DV; g.xcol = MLA_KVR;
                g.Yh = B.vh; g.Y = D.dump ? B.vf : nullptr; g.ldy = GDN_VD; g.gate = B.proj + MLA_P_GATE; g.ldg = ldp; g.epi = pfg::EPI_GATE;
                g.shift = pfg::wshift(W.v_b, MLA_KVR);
                pfg::gemm_any(MLA_KVR, W.v_b.fmt, g, gx, bn, s);
            }
        }
        if (D.dump) dump("attn_block", il, B.vf, GDN_VD);
        { Rg r_("gemm.out"); pfg::dense(L.out, GDN_VD, B.vh, GDN_VD, T, B.m, E, s); }
        dump("attn_out", il, B.m, E);
        { Rg r_("norm"); k_gn_post_pre<false, GN_TOK><<<(T + GN_TOK - 1) / GN_TOK, GNT, 0, s>>>(B.m, nullptr, nullptr, nullptr, L.post_attn_norm, L.ffn_norm, B.x, B.ah, L.dense ? nullptr : B.af, T); }
        CK(cudaGetLastError());
        dump("attn_residual", il, B.x, E);
        const GNW& next = il + 1 < NL ? M.L[il + 1].attn_norm : M.out_norm;
        if (L.dense) {
            { Rg r_("gemm.ffn0"); pfg::dense_swiglu(L.gate, L.up, FF0, B.ah, T, B.act, s);
            pfg::dense(L.down, FF0, B.act, FF0, T, B.m, E, s); }
            dump("ffn_out", il, B.m, E);
            { Rg r_("norm"); k_gn_post_pre<false, GN_TOK><<<(T + GN_TOK - 1) / GN_TOK, GNT, 0, s>>>(B.m, nullptr, nullptr, nullptr, L.post_ffw_norm, next, B.x, B.ah, nullptr, T); }
        } else {
            Rg rr_("router");
            k_router_t<<<dim3((T + RPT - 1) / RPT, NEXP / RPE), 128, 0, s>>>(B.af, L.router, B.rp, T);
            k_topk8<<<(T + 7) / 8, 256, 0, s>>>(B.rp, L.exp_b, e.s.forced, e.s.pos, il, T, B.ids, B.wts);
            const int jb = pfg::bn_exp(T), jt = pfg::bn_tail(T) < jb ? pfg::bn_tail(T) : 0;
            k_group<<<1, GRP_T, 0, s>>>(B.ids, T, jb, jt, B.perm, B.pidx, B.jobs, B.njobs, B.tjobs);
            CK(cudaGetLastError());
            const int gx = (T * TOPK + jb - 1) / jb + NEXP;
            {   // routed gate | up (SwiGLU) -> act [pair][FF]
                Rg r_("gemm.exp_gu");
                pfg::GemmP g{};
                g.w = pfg::planes(L.gate); g.u = pfg::planes(L.up); g.dual = 1; g.M = 2 * FF; g.X = B.ah; g.ldx = E; g.gather = B.perm;
                g.jobs = B.jobs; g.njobs = B.njobs; g.rows_per_exp = FF; g.act = B.act; g.ldact = FF; g.epi = pfg::EPI_SWIGLU;
                g.shift = std::min(pfg::wshift(L.gate, E), pfg::wshift(L.up, E));
                pfg::gemm_any(E, L.gate.fmt, g, gx, jb, s);
                if (jt) { g.jobs = B.tjobs; g.njobs = B.njobs + 1; pfg::gemm_any(E, L.gate.fmt, g, NEXP, jt, s); }
            }
            { Rg r_("gemm.sh"); pfg::dense_swiglu(L.sh_gate, L.sh_up, FF, B.ah, T, B.acts, s); }
            {   // routed down -> dout [pair][E]
                Rg r_("gemm.exp_down");
                pfg::GemmP g{};
                g.w = pfg::planes(L.down); g.M = E; g.X = B.act; g.ldx = FF;
                g.jobs = B.jobs; g.njobs = B.njobs; g.rows_per_exp = E; g.Y = B.dout; g.ldy = E; g.epi = pfg::EPI_F32;
                g.shift = pfg::wshift(L.down, FF);
                pfg::gemm_any(FF, L.down.fmt, g, gx, jb, s);
                if (jt) { g.jobs = B.tjobs; g.njobs = B.njobs + 1; pfg::gemm_any(FF, L.down.fmt, g, NEXP, jt, s); }
            }
            { Rg r_("gemm.sh"); pfg::dense(L.sh_down, FF, B.acts, FF, T, B.m, E, s); }
            Rg rn_("norm");
            k_gn_post_pre<true, GN_TOK><<<(T + GN_TOK - 1) / GN_TOK, GNT, 0, s>>>(B.m, B.dout, B.pidx, B.wts, L.post_ffw_norm, next, B.x, B.ah, nullptr, T);
        }
        CK(cudaGetLastError());
        dump("l_out", il, B.x, E);
    }
    if (D.logits_all) {
        Rg r_("head.all");
        pfg::GemmP g{};
        g.w = pfg::planes(M.head); g.M = VOCAB; g.X = B.ah; g.ldx = E; g.T = T; g.Y = D.logits_all; g.ldy = VOCAB; g.epi = pfg::EPI_SOFTCAP;
        g.shift = pfg::wshift(M.head, E);
        const int bn = pfg::bn_dense(T);
        pfg::gemm_any(E, M.head.fmt, g, (T + bn - 1) / bn, bn, s);
    }
    if (want_logits) {   Rg r_("head"); // last row through the decode head: out_norm finish -> q8_1 -> k_head
        k_last_parts<<<dec::GN_B, dec::GN_T, 0, s>>>(B.x + (size_t) (T - 1) * E, M.out_norm, e.s.x, e.s.partA);
        dec::GnFin a{}; a.src = e.s.x; a.parts = e.s.partA; a.nparts = dec::GN_B; a.g = M.out_norm; a.act = e.s.actE; a.yf = e.s.hout;
        dec::k_gn_fin<false><<<dec::GN_B, dec::GN_T, 0, s>>>(a);
        if (e.fx) {
            dec::k_head_bf<<<VOCAB / 16, dec::HD_NW_F * 32, 0, s>>>((const uint16_t*) M.head.p[0], e.s.hout, e.s.logits);
        } else {
            auto f = mv::FQ6K<E>::mk(M.head.p[0], M.head.p[1], M.head.p[2], M.head.p[3]);
            const int rows_per_block = dec::HEAD_NW * mv::rpw_for(E / 32);
            dec::k_head<mv::FQ6K<E>><<<(VOCAB + rows_per_block - 1) / rows_per_block, dec::HEAD_NW * 32, 0, s>>>(f, e.s.actE, e.s.logits);
        }
        CK(cudaGetLastError());
    }
    k_pos_add<<<1, 1, 0, s>>>(e.s.pos, T);
    CK(cudaGetLastError());
}

}  // namespace g4
