// q4_prefill.cuh — Qwen4 chunk path: T prompt tokens at once. Copied from the Ornith module (orn_prefill.cuh) with the
// residual handling replaced by hyper-connections (as in q4_kernels.cuh) and the PLE / indexer steps added.
//
// Per layer, T rows (X [T][HC][E] f32 residual):
//   hc mix:   k_pf_hc_norm (per row and stream RMSNorm -> xn f32 + f16) -> GEMM W_di (K = HCD) -> lo [T][HC_DI]
//             -> k_pf_lo (silu(lo / HC) f16) -> GEMM W_up (K = HC_LR) -> gate [T][HCD] -> k_pf_mix -> ah (f16) / af (f32)
//   mixer:    projection GEMMs from ah; GDN (q4_pf_gdn.cuh) or attention (q4_pf_attn.cuh; rows that see more than
//             IDX_TOPB complete blocks attend through a QSA bitmap from q4_qsa.cuh) + indexer cache rows
//   combine:  output projection GEMM -> m; k_pf_comb: X_s += m * 2 sigmoid(lo[HC_LR + s] / HC)
//   FFN:      hc mix, router / top-8 / grouping / expert GEMMs as Ornith, k_pf_comb<MOE> (slot-order combine)
//   PLE (layer 1, before its hc mix): rows staged by the host -> f16 -> BF16 GEMM key | value -> k_pf_ple1 (gate,
//             normed gated value per row) -> k_pf_ple2 (conv over the chunk rows and the ring, residual) -> ring update
// Every per-row computation depends only on the row's inputs and the state (chunk-size independence).
#pragma once
#include <functional>
#include <type_traits>

#include "q4_kernels.cuh"
#include "q4_pf_gemm.cuh"
#include "q4_pf_gdn.cuh"
#include "q4_pf_attn.cuh"

namespace qw {
namespace pf {

constexpr int PF_TMAX = 2048;
constexpr int RT = 256;                    // row kernels: 256 threads x 8 consecutive elements = one 2048-row
constexpr int MAXJOBS = 8 * PF_TMAX / 16 + NEXP;
static_assert(RT * 8 == E, "row kernels assume E = 2048");
static_assert(GDN_NV * gdn::ROWF <= TOPK * E, "GDN records alias dout");

struct Buf {
    float* X;        // [T][HC][E] residual
    float* xn;       // [T][HCD] normed streams
    half* xnh;       // [T][HCD] f16 of the same (W_di GEMM input)
    float* lo;       // [T][HC_DI] W_di xn (unscaled)
    half* loh;       // [T][HC_LR] f16 silu(lo / HC)
    float* gate;     // [T][HCD] W_up silu(lo / HC)
    half* ah;        // [T][E] f16 mixed (GEMM input)
    float* af;       // [T][E] f32 mixed (router input)
    float* proj;     // [T][PROJ_MAX]
    float* iproj;    // [T][IDX_PROJ]
    float* m;        // [T][E] output projection / shared-expert down
    float* vf;       // [T][4096] f32 mixer output (dumps only)
    half* vh;        // [T][4096] f16 mixer output
    float* graw;     // [T][4096] raw GDN o rows
    half* Q;         // [T][16][256] attention queries
    float* rl;       // [T][NEXP] router logits
    float* shl;      // [T] shared-expert gate logit
    int *ids; float* wts; int *perm, *pidx; int4* jobs; int* njobs; int4* tjobs;
    half* act;       // [8T][FF]
    half* acts;      // [T][FF]
    float* dout;     // [8T][E]; GDN records [T][32][ROWF] alias it
    half* pembh;     // [T][PLE_IN] f16 PLE rows
    float* pkv;      // [T][HCD + E] PLE key | value
    float* pn;       // [T][HCD] PLE normed gated values (conv input)
    float* pg;       // [T][HC] PLE gates
    float* iq;       // [T][IDX_H][IDX_D] normed + roped indexer queries (QSA rows)
    unsigned* bits;  // [T][SEL_WPR] QSA block bitmaps
    half* mtph;      // [T][HC][2E] MTP entries (f16)
    size_t bytes = 0;
};

// what one chunk acts on: the model and the state it updates
constexpr int SEL_WPR = qsa::MAX_SEL_CTX / KPOOL / 32;
struct Ctx {
    int pos0 = 0;                     // host copy of *pos (decides whether the chunk needs the QSA selection)
    const Model* m;
    GdnState* gst; AttState* ast;
    int* pos; int* rpos;              // device scalars: cache index / rope position of the chunk's first row
    const int* forced;                // [pos][NL][TOPK] or nullptr
    bool idx_off = false;             // max position < IDX_TOPK: skip indexer GEMM/cache writes (dense attention only)
};


// ---- optional stage profiler (CUDA events, Q4_PF_PROF=1 --pf-prof): accumulates GPU ms per stage over chunks.
enum ProfStage { PS_PLE_KERNEL = 0, PS_DENSE_PLE, PS_DENSE_HCDI, PS_DENSE_HCUP, PS_DENSE_PROJ, PS_DENSE_OUT,
                 PS_DENSE_SHGU, PS_DENSE_SHDN, PS_DENSE_IDX, PS_ATTN, PS_GDN, PS_EXPERT, PS_ROUTER,
                 PS_OTHER_HC, PS_OTHER_COMB, PS_OTHER_EMBED, PS_OTHER_HEAD, PS_NST };
struct Prof {
    static constexpr int MAXSPAN = 2048;
    bool on = false;
    cudaStream_t stream = nullptr;
    struct Ev { cudaEvent_t a = nullptr, b = nullptr; int st = 0; };
    Ev ev[MAXSPAN];
    int n = 0;
    double acc[PS_NST] = {};
    long calls[PS_NST] = {};
    void reset() {
        n = 0;
        for (int i = 0; i < PS_NST; ++i) { acc[i] = 0; calls[i] = 0; }
    }
    void begin(int st, cudaStream_t s) {
        if (!on) return;
        if (n >= MAXSPAN) { on = false; fprintf(stderr, "pf prof: span overflow\\n"); return; }
        Ev& e = ev[n];
        if (!e.a) { CK(cudaEventCreate(&e.a)); CK(cudaEventCreate(&e.b)); }
        e.st = st; stream = s;
        CK(cudaEventRecord(e.a, s));
        ++n;
    }
    void end(cudaStream_t s) {
        if (!on || n <= 0) return;
        CK(cudaEventRecord(ev[n - 1].b, s));
    }
    void flush() {
        if (!on) return;
        for (int i = 0; i < n; ++i) {
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, ev[i].a, ev[i].b));
            acc[ev[i].st] += ms;
            calls[ev[i].st] += 1;
        }
        n = 0;
    }
    void print(FILE* f = stderr) const {
        static const char* nm[PS_NST] = {"plek", "dple", "hcdi", "hcup", "proj", "out", "shgu", "shdn", "idx",
            "attn", "gdn", "expert", "router", "ohc", "ocomb", "oemb", "ohead"};
        double tot = 0; for (int i = 0; i < PS_NST; ++i) tot += acc[i];
        fprintf(f, "pfprof total %.3f ms:", tot);
        for (int i = 0; i < PS_NST; ++i) fprintf(f, " %s %.3f(%.1f%%,%ld)", nm[i], acc[i], tot > 0 ? 100. * acc[i] / tot : 0., calls[i]);
        fprintf(f, "\\n");
    }
};
inline Prof& prof() { static Prof p; return p; }
inline void prof_init() {
    Prof& p = prof();
    const char* e = getenv("Q4_PF_PROF");
    p.on = e && e[0] && e[0] != '0';
}
struct ProfSpan {
    int st;
    explicit ProfSpan(int s_, cudaStream_t s) : st(s_) { if (prof().on) prof().begin(st, s); }
    ~ProfSpan() { if (prof().on) prof().end(prof().stream); }
};
inline void prof_flush() { if (prof().on) prof().flush(); }
inline void prof_reset() { if (prof().on) { prof().n = 0; for (int i = 0; i < PS_NST; ++i) { prof().acc[i] = 0; prof().calls[i] = 0; } } }

// test hooks: per-layer dumps of T rows, projection override (unit tests feed reference projections)
struct Dbg {
    std::function<void(const char* name, int il, const float* dev, int T, int n)> dump;
    const float* proj_in = nullptr;   // [T][proj_rows] replaces the projection GEMM output when set
};
inline Dbg& dbg() { static Dbg d; return d; }

__device__ __forceinline__ float bfw(unsigned u, int j) { return __uint_as_float(j & 1 ? (u & 0xFFFF0000u) : (u << 16)); }
__device__ __forceinline__ void load8f(const float* src, float (&y)[8]) {
    const float4 a = reinterpret_cast<const float4*>(src)[0], b = reinterpret_cast<const float4*>(src)[1];
    y[0] = a.x; y[1] = a.y; y[2] = a.z; y[3] = a.w; y[4] = b.x; y[5] = b.y; y[6] = b.z; y[7] = b.w;
}
__device__ __forceinline__ void store8f(float* dst, const float (&y)[8]) {
    reinterpret_cast<float4*>(dst)[0] = make_float4(y[0], y[1], y[2], y[3]);
    reinterpret_cast<float4*>(dst)[1] = make_float4(y[4], y[5], y[6], y[7]);
}
__device__ __forceinline__ void store8h(half* dst, const float (&y)[8]) {
    uint4 o;
    o.x = pfg::pack2(y[0], y[1]); o.y = pfg::pack2(y[2], y[3]); o.z = pfg::pack2(y[4], y[5]); o.w = pfg::pack2(y[6], y[7]);
    *reinterpret_cast<uint4*>(dst) = o;
}

// RMSNorm of one row held 8 values per thread (one row per block, explicit rounding): y = v * rs * w
__device__ __forceinline__ void rms8(const float (&v)[8], const float* __restrict__ w, float (&y)[8], float* red) {
    const int tid = threadIdx.x, i0 = tid * 8;
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) a = __fmaf_rn(v[j], v[j], a);
    a = dec::warp_sum(a);
    if ((tid & 31) == 0) red[tid >> 5] = a;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < RT / 32; ++k) tot = __fadd_rn(tot, red[k]);
    const float rs = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float) E), EPS));
    float wv[8];
    load8f(w + i0, wv);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = __fmul_rn(__fmul_rn(v[j], rs), wv[j]);
}

// embedding rows (IQ4_NL, as k_embed; Q8_0 as k_embed_q8) -> X, every stream
template <bool Q8>
__global__ void __launch_bounds__(RT) k_pf_embed(const int* toks, WQ emb, float* X) {
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    const long row = toks[t];
    float v[8];
    if (Q8) {   // codes [row][E], scales half [row][E/32]
        const int8_t* q = (const int8_t*) emb.p[0] + row * E + i0;
        const float d = __half2float(((const half*) emb.p[1])[row * (E / 32) + i0 / 32]);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __fmul_rn(d, (float) q[k]);
    } else {
        const long o = row * (E / 32) + i0 / 32;
        const uint8_t* q = (const uint8_t*) emb.p[0] + o * 16;
        const float d = __half2float(((const half*) emb.p[1])[o]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int l = i0 % 32 + k;
            v[k] = __fmul_rn(d, (float) dec::kIQ4NL[l < 16 ? (q[l] & 0xF) : (q[l - 16] >> 4)]);
        }
    }
#pragma unroll
    for (int st = 0; st < HC; ++st) store8f(X + ((size_t) t * HC + st) * E + i0, v);
}

// image positions: input embedding rows (f32, used raw, as llama.cpp's embd input) replace the token rows, every
// stream. erow[t] = row of emb or -1 (a token row).
__global__ void __launch_bounds__(RT) k_pf_embed_rows(const int* erow, const float* emb, float* X) {
    const int t = blockIdx.x, i0 = threadIdx.x * 8, r = erow[t];
    if (r < 0) return;
    float v[8];
    load8f(emb + (size_t) r * E + i0, v);
#pragma unroll
    for (int st = 0; st < HC; ++st) store8f(X + ((size_t) t * HC + st) * E + i0, v);
}

// per (row, stream) RMSNorm x w[s] -> xn (f32) and xnh (f16). Grid (T, HC).
__global__ void __launch_bounds__(RT) k_pf_hc_norm(const float* X, const float* w, float* xn, half* xnh) {
    __shared__ float red[RT / 32];
    const int t = blockIdx.x, st = blockIdx.y, i0 = threadIdx.x * 8;
    float v[8], y[8];
    load8f(X + ((size_t) t * HC + st) * E + i0, v);
    rms8(v, w + st * E, y, red);
    store8f(xn + (size_t) t * HCD + st * E + i0, y);
    store8h(xnh + (size_t) t * HCD + st * E + i0, y);
}
// silu(lo / HC) of the down rows -> f16
__global__ void __launch_bounds__(HC_LR) k_pf_lo(const float* lo, half* loh) {
    const int t = blockIdx.x, i = threadIdx.x;
    loh[(size_t) t * HC_LR + i] = __float2half_rn(dec::silu(lo[(size_t) t * HC_DI + i] * (1.f / HC)));
}
// mixed = (sum_s xn sigmoid(gate)) / HC -> ah (f16), af (f32)
__global__ void __launch_bounds__(RT) k_pf_mix(const float* xn, const float* gate, half* ah, float* af) {
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    float acc[8], v[HC][8];
#pragma unroll
    for (int st = 0; st < HC; ++st) {
        float a[8], g[8];
        load8f(xn + (size_t) t * HCD + st * E + i0, a);
        load8f(gate + (size_t) t * HCD + st * E + i0, g);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[st][j] = a[j] * dec::sigm(g[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = (((v[0][j] + v[1][j]) + v[2][j]) + v[3][j]) * (1.f / HC);
    store8h(ah + (size_t) t * E + i0, acc);
    store8f(af + (size_t) t * E + i0, acc);
}
// X_s += m' * 2 sigmoid(lo[HC_LR + s] / HC); m' = m, or for the MoE the slot order of k_ffn_dn:
// ((0 + w0 o0) + ... + w7 o7) + w8 shared, o_k = dout[pidx[t][k]], shared = m, w8 = sigmoid gate.
template <bool MOE>
__global__ void __launch_bounds__(RT) k_pf_comb(const float* m, const float* dout, const int* pidx, const float* wts, const float* lo, float* X) {
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    float v[8];
    if constexpr (MOE) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < TOPK; ++q) {
            const float w = wts[t * NSLOT + q];
            float o[8];
            load8f(dout + (size_t) pidx[t * TOPK + q] * E + i0, o);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(w, o[j], acc[j]);
        }
        const float ws = wts[t * NSLOT + TOPK];
        float o[8];
        load8f(m + (size_t) t * E + i0, o);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __fmaf_rn(ws, o[j], acc[j]);
    } else {
        load8f(m + (size_t) t * E + i0, v);
    }
#pragma unroll
    for (int st = 0; st < HC; ++st) {
        const float w = 2.f * dec::sigm(lo[(size_t) t * HC_DI + HC_LR + st] * (1.f / HC));
        float xv[8];
        float* px = X + ((size_t) t * HC + st) * E + i0;
        load8f(px, xv);
#pragma unroll
        for (int j = 0; j < 8; ++j) xv[j] = xv[j] + v[j] * w;
        store8f(px, xv);
    }
}

// ---- PLE over a chunk
// staged rows [T][PLE_NH][72] IQ4_NL or [T][PLE_NH][136] Q8_0 (pinned host memory) -> f16 [T][PLE_IN]
template <bool Q8>
__global__ void __launch_bounds__(256) k_pf_ple_emb(const uint8_t* rows, half* out) {
    constexpr int RB = PLE_HD / 32 * (Q8 ? 34 : 18);   // bytes per row (72 IQ4_NL, 136 Q8_0)
    constexpr int BB = Q8 ? 34 : 18;                   // bytes per 32-value block
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < PLE_IN; i += 256) {
        const uint8_t* b = rows + (size_t) t * PLE_NH * RB + (i / 32) * BB;
        const int l = i % 32;
        const float d = __half2float(__ushort_as_half((uint16_t) (b[0] | (b[1] << 8))));
        if (Q8) { out[(size_t) t * PLE_IN + i] = __float2half_rn(__fmul_rn(d, (float) (int8_t) b[2 + l])); continue; }
        const uint8_t q = b[2 + (l & 15)];
        out[(size_t) t * PLE_IN + i] = __float2half_rn(__fmul_rn(d, (float) dec::kIQ4NL[l < 16 ? (q & 0xF) : (q >> 4)]));
    }
}
// per row: gates g_s (from rms(key_s) * nk . rms(X_s) * nq), normed gated values -> pn, pg. Grid T, block 1024.
__global__ void __launch_bounds__(1024) k_pf_ple1(const float* X, const float* pkv, PleW w, float* pn, float* pg) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float red[HC][32];
    __shared__ float sv[HC][3];
    const float* kv = pkv + (size_t) t * (HCD + E);
    const float* xr = X + (size_t) t * HCD;
    float key[HC][2], xq[HC][2], val[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) val[j] = kv[HCD + tid + j * 1024];
#pragma unroll
    for (int st = 0; st < HC; ++st)
#pragma unroll
        for (int j = 0; j < 2; ++j) { key[st][j] = kv[st * E + tid + j * 1024]; xq[st][j] = xr[st * E + tid + j * 1024]; }
    auto bsum = [&](float v, int st) { v = dec::warp_sum(v); if ((tid & 31) == 0) red[st][tid >> 5] = v; };
    auto fin = [&](int st) { float r = 0.f; for (int k = 0; k < 32; ++k) r += red[st][k]; return r; };
#pragma unroll
    for (int st = 0; st < HC; ++st) bsum(key[st][0] * key[st][0] + key[st][1] * key[st][1], st);
    __syncthreads();
    if (tid < HC) sv[tid][0] = rsqrtf(fin(tid) / (float) E + EPS);
    __syncthreads();
#pragma unroll
    for (int st = 0; st < HC; ++st) bsum(xq[st][0] * xq[st][0] + xq[st][1] * xq[st][1], st);
    __syncthreads();
    if (tid < HC) sv[tid][1] = rsqrtf(fin(tid) / (float) E + EPS);
    __syncthreads();
#pragma unroll
    for (int st = 0; st < HC; ++st) {
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = st * E + tid + j * 1024;
            d += (key[st][j] * sv[st][0] * w.norm_key[c]) * (xq[st][j] * sv[st][1] * w.norm_query[c]);
        }
        bsum(d, st);
    }
    __syncthreads();
    if (tid < HC) {
        const float sc = fin(tid) * (1.f / sqrtf((float) E));
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float sg = sc > 0.f ? 1.f : sc < 0.f ? -1.f : 0.f;
        sv[tid][2] = dec::sigm(sg * mag);
        pg[(size_t) t * HC + tid] = sv[tid][2];
    }
    __syncthreads();
    float gv[HC][2];
#pragma unroll
    for (int st = 0; st < HC; ++st) {
#pragma unroll
        for (int j = 0; j < 2; ++j) gv[st][j] = val[j] * sv[st][2];
        bsum(gv[st][0] * gv[st][0] + gv[st][1] * gv[st][1], st);
    }
    __syncthreads();
#pragma unroll
    for (int st = 0; st < HC; ++st) {
        const float rs = rsqrtf(fin(st) / (float) E + EPS);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = st * E + tid + j * 1024;
            pn[(size_t) t * HCD + c] = gv[st][j] * rs * w.norm_conv[c];
        }
    }
}
// conv (taps from the chunk rows or, before the chunk, from the ring) + residual. Grid (T, HCD / 256).
__global__ void __launch_bounds__(256) k_pf_ple2(const float* pkv, const float* pn, const float* pg, const float* ring, const int* pos0p,
                                                 PleW w, float* X) {
    const int t = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x, st = c / E;
    const int pos0 = *pos0p, p = pos0 + t;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < PLE_K; ++k) {
        const int q = p - (PLE_K - 1 - k) * PLE_DIL;
        float hv = 0.f;
        if (q >= pos0) hv = pn[(size_t) (q - pos0) * HCD + c];
        else if (q >= 0) hv = ring[(size_t) (q & (PLE_RING - 1)) * HCD + c];
        acc += w.conv[(size_t) c * PLE_K + k] * hv;
    }
    const float gv = pkv[(size_t) t * (HCD + E) + HCD + c % E] * pg[(size_t) t * HC + st];
    X[(size_t) t * HCD + c] = X[(size_t) t * HCD + c] + (gv + dec::silu(acc));
}
// the last min(T, PLE_RING) rows of pn -> ring rows (p & 15). Grid (min(T, 16), HCD / 256).
__global__ void __launch_bounds__(256) k_pf_ple_ring(const float* pn, int T, const int* pos0p, float* ring) {
    const int n = min(T, PLE_RING), t = T - n + blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    ring[(size_t) ((*pos0p + t) & (PLE_RING - 1)) * HCD + c] = pn[(size_t) t * HCD + c];
}

// ---- indexer cache over a chunk: raw key rows (k_pf_ikr), then the pooled keys of the blocks the chunk completes
__global__ void __launch_bounds__(IDX_D) k_pf_ikr(const float* iproj, int T, const int* pos0p, float* ikr) {
    const int t = blockIdx.x;
    ikr[(size_t) (*pos0p + t) * IDX_D + threadIdx.x] = iproj[(size_t) t * IDX_PROJ + IDX_H * IDX_D + threadIdx.x];
}
// indexer queries of the chunk rows: RMSNorm x iq_norm, RoPE at the row's (M-)RoPE position. Grid (T, IDX_H).
__global__ void __launch_bounds__(IDX_D) k_pf_iq(AttW w, const float* iproj, const int4* rpt, const int* pos0p, float* iq) {
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    __shared__ float red[IDX_D / 32];
    __shared__ float y[IDX_D];
    __shared__ float cs[ATT_ROT / 2][2];
    const float raw = iproj[(size_t) t * IDX_PROJ + h * IDX_D + tid];
    const float ss = dec::warp_sum(raw * raw);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    if (tid < ATT_ROT / 2) {
        double an = (double) mrope_pos(rpt[*pos0p + t], tid) * w.inv_freq[tid];
        an -= 6.283185307179586 * rint(an / 6.283185307179586);
        double sn, c;
        sincos(an, &sn, &c);
        cs[tid][0] = (float) c; cs[tid][1] = (float) sn;
    }
    __syncthreads();
    const float rs = rsqrtf(((red[0] + red[1]) + (red[2] + red[3])) / (float) IDX_D + EPS);
    y[tid] = raw * rs * w.iq_norm[tid];
    __syncthreads();
    float v = y[tid];
    if (tid < ATT_ROT) {
        const int i = tid & (ATT_ROT / 2 - 1);
        const float c = cs[i][0], sn = cs[i][1];
        v = tid < ATT_ROT / 2 ? y[tid] * c - y[tid + ATT_ROT / 2] * sn : y[tid] * c + y[tid - ATT_ROT / 2] * sn;
    }
    iq[((size_t) t * IDX_H + h) * IDX_D + tid] = v;
}

__global__ void __launch_bounds__(IDX_D) k_pf_ikp(AttW w, AttState st, const int* pos0p) {
    const int pos = *pos0p + blockIdx.x, tid = threadIdx.x;
    if ((pos & (KPOOL - 1)) != KPOOL - 1) return;
    const int p0 = pos - (KPOOL - 1);
    const int4 rp = st.rpt[p0];   // position of the block's first member
    __shared__ float red[IDX_D / 32];
    __shared__ float y[IDX_D];
    __shared__ float cs[ATT_ROT / 2][2];
    float a = 0.f;
    for (int k = 0; k < KPOOL - 1; ++k) a += st.ikr[(size_t) (p0 + k) * IDX_D + tid];
    const float raw = (a + st.ikr[(size_t) pos * IDX_D + tid]) * (1.f / KPOOL);
    const float ss = dec::warp_sum(raw * raw);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    if (tid < ATT_ROT / 2) {
        double an = (double) mrope_pos(rp, tid) * w.inv_freq[tid];
        an -= 6.283185307179586 * rint(an / 6.283185307179586);
        double sn, c;
        sincos(an, &sn, &c);
        cs[tid][0] = (float) c; cs[tid][1] = (float) sn;
    }
    __syncthreads();
    const float rs = rsqrtf(((red[0] + red[1]) + (red[2] + red[3])) / (float) IDX_D + EPS);
    y[tid] = raw * rs * w.ik_norm[tid];
    __syncthreads();
    float v = y[tid];
    if (tid < ATT_ROT) {
        const int i = tid & (ATT_ROT / 2 - 1);
        const float c = cs[i][0], sn = cs[i][1];
        v = tid < ATT_ROT / 2 ? y[tid] * c - y[tid + ATT_ROT / 2] * sn : y[tid] * c + y[tid - ATT_ROT / 2] * sn;
    }
    st.ikp[(size_t) (pos / KPOOL) * IDX_D + tid] = v;
}

template <int FMT>
__global__ void __launch_bounds__(IDX_D) k_pf_ikr_q(const float* iproj, int T, const int* pos0p, uint8_t* codes, float2* scs) {
    __shared__ float red[IDX_D / 32];
    __shared__ uint8_t qsh[IDX_D];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float v = iproj[(size_t) t * IDX_PROJ + IDX_H * IDX_D + tid];
    kvq::store_row<FMT, IDX_D>(v, tid, codes, scs, (long) (*pos0p + t), red, qsh);
}

template <int FMT>
__global__ void __launch_bounds__(IDX_D) k_pf_ikp_q(AttW w, AttState st, const int* pos0p) {
    const int pos = *pos0p + blockIdx.x, tid = threadIdx.x;
    if ((pos & (KPOOL - 1)) != KPOOL - 1) return;
    const int p0 = pos - (KPOOL - 1);
    const int4 rp = st.rpt[p0];
    __shared__ float red[IDX_D / 32];
    __shared__ float y[IDX_D];
    __shared__ float cs[ATT_ROT / 2][2];
    __shared__ uint8_t qsh[IDX_D];
    float a = 0.f;
    for (int k = 0; k < KPOOL; ++k) a += kvq::get_elem(st.q.ikr, st.q.ikrsc, (long) (p0 + k), tid, IDX_D, FMT);
    const float raw = a * (1.f / KPOOL);
    const float ss = dec::warp_sum(raw * raw);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    if (tid < ATT_ROT / 2) {
        double an = (double) mrope_pos(rp, tid) * w.inv_freq[tid];
        an -= 6.283185307179586 * rint(an / 6.283185307179586);
        double sn, c;
        sincos(an, &sn, &c);
        cs[tid][0] = (float) c; cs[tid][1] = (float) sn;
    }
    __syncthreads();
    const float rs = rsqrtf(((red[0] + red[1]) + (red[2] + red[3])) / (float) IDX_D + EPS);
    y[tid] = raw * rs * w.ik_norm[tid];
    __syncthreads();
    float v = y[tid];
    if (tid < ATT_ROT) {
        const int i = tid & (ATT_ROT / 2 - 1);
        const float c = cs[i][0], sn = cs[i][1];
        v = tid < ATT_ROT / 2 ? y[tid] * c - y[tid + ATT_ROT / 2] * sn : y[tid] * c + y[tid - ATT_ROT / 2] * sn;
    }
    kvq::store_row<FMT, IDX_D>(v, tid, st.q.ikp, st.q.ikpsc, (long) (pos / KPOOL), red, qsh);
}

// ---- router: logits = W[e] . af[t] (W bf16 [256][2048], f32 rows). Block 8 tokens x 16 experts, warp 4 experts x 8
// tokens; lane l sums the 8-value groups l + 32 i in order with an explicit fma chain (fixed order per (token,
// expert) whatever the tile), then a butterfly.
constexpr int RPT = 8, RPE = 16;
template <int RPT_, int NW_>
__global__ void __launch_bounds__(NW_ * 32) k_router_t(const float* __restrict__ af, const uint16_t* __restrict__ W, float* rl, int T) {
    constexpr int RPE_ = NW_ * 4;
    const int t0 = blockIdx.x * RPT_, e0 = blockIdx.y * RPE_ + (threadIdx.x >> 5) * 4, lane = threadIdx.x & 31;
    const int nt = min(RPT_, T - t0);
    const float4* x[RPT_];
#pragma unroll
    for (int k = 0; k < RPT_; ++k) x[k] = reinterpret_cast<const float4*>(af + (size_t) (t0 + min(k, nt - 1)) * E);
    const uint4* w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = reinterpret_cast<const uint4*>(W + (size_t) (e0 + j) * E);
    float a[4][RPT_] = {};
#pragma unroll 2
    for (int i = 0; i < E / 8 / 32; ++i) {
        const int g = lane + 32 * i;
        uint4 wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = __ldg(w[j] + g);
#pragma unroll
        for (int k = 0; k < RPT_; ++k) {
            const float4 x0 = __ldg(x[k] + 2 * g), x1 = __ldg(x[k] + 2 * g + 1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned u[4] = {wv[j].x, wv[j].y, wv[j].z, wv[j].w};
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
        for (int k = 0; k < RPT_; ++k) {
            const float z = dec::warp_sum(a[j][k]);
            if (lane == 0 && k < nt) rl[(size_t) (t0 + k) * NEXP + e0 + j] = z;
        }
}
inline void router_t_launch(const float* af, const uint16_t* W, float* rl, int T, cudaStream_t s) {
    k_router_t<8, 4><<<dim3((T + 7) / 8, NEXP / 16), 128, 0, s>>>(af, W, rl, T);
}
// shared-expert gate logit (F32 2048-vector), one warp per token
__global__ void __launch_bounds__(256) k_shgate(const float* __restrict__ af, const float* __restrict__ g, float* shl, int T) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const float4* xr = reinterpret_cast<const float4*>(af + (size_t) t * E);
    float a = 0.f;
#pragma unroll 4
    for (int k = 0; k < E / 4 / 32; ++k) {
        const float4 w = __ldg(reinterpret_cast<const float4*>(g) + lane + 32 * k), x = xr[lane + 32 * k];
        a = __fmaf_rn(w.x, x.x, a); a = __fmaf_rn(w.y, x.y, a); a = __fmaf_rn(w.z, x.z, a); a = __fmaf_rn(w.w, x.w, a);
    }
    a = dec::warp_sum(a);
    if (lane == 0) shl[t] = a;
}
// top 8 of 256 by logit (ties: lower id), weights = softmax over the 8 picked logits (decode k_router), slot 8 =
// sigmoid(shared gate logit); forced ids by absolute position; one warp per token
__global__ void __launch_bounds__(256) k_topk8(const float* rl, const float* shl, const int* forced, const int* dpos, int il, int T,
                                               int* ids_out, float* wts_out) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    constexpr int PL = NEXP / 32;
    const float* lr = rl + (size_t) t * NEXP;
    float sel[PL];
#pragma unroll
    for (int j = 0; j < PL; ++j) sel[j] = lr[lane * PL + j];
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
    if (forced) {
        const int* f = forced + ((size_t) (*dpos + t) * NL + il) * TOPK;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) ids[k] = f[k];
    }
    if (lane == 0) {
        float l8[TOPK], mx = -INFINITY, sum = 0.f;
        for (int k = 0; k < TOPK; ++k) { l8[k] = lr[ids[k]]; mx = fmaxf(mx, l8[k]); }
        for (int k = 0; k < TOPK; ++k) { l8[k] = expf(__fsub_rn(l8[k], mx)); sum = __fadd_rn(sum, l8[k]); }
        for (int k = 0; k < TOPK; ++k) { ids_out[t * TOPK + k] = ids[k]; wts_out[t * NSLOT + k] = __fdiv_rn(l8[k], sum); }
        wts_out[t * NSLOT + TOPK] = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-shl[t])));
    }
}

// deterministic grouping of (token, slot) pairs by expert (g4_prefill.cuh k_group, NEXP = 256): pair order (token,
// then slot) within an expert; jobs of <= jb pairs, an expert's remainder of <= jt pairs in the tail list.
// perm[pos] = token, pidx[t * 8 + k] = pos.
constexpr int GRP_T = 1024;
__global__ void __launch_bounds__(GRP_T) k_group(const int* ids, int T, int jb, int jt, int* perm, int* pidx, int4* jobs, int* njobs, int4* tjobs) {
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

__global__ void k_pos_add(int* pos, int* rpos, int n) { *pos += n; *rpos += n; }
// the last residual row -> decode buffers: X = row, per-stream per-128-element partials of X^2 (as k_embed emits)
__global__ void __launch_bounds__(dec::NT_N) k_last_parts(const float* x, float* xdst, float* parts) {
    const int i = blockIdx.x * dec::NT_N + threadIdx.x;   // grid HCD / 128
    const float v = x[i];
    xdst[i] = v;
    const float p = dec::block_sum<dec::NT_N / 32>(v * v);
    if (threadIdx.x == 0) parts[(blockIdx.x / (E / dec::NT_N)) * dec::PSTRIDE + blockIdx.x % (E / dec::NT_N)] = p;
}

// MTP entries of the chunk rows: row t (position pos0 + t) pairs token toks[t] with the trunk hidden of position
// pos0 + t - 1 (Xtr row t - 1, or hprev for t = 0): out[t][s] = [rms(embd) * enorm ; rms(H_s) * hnorm_s] (f16, 2E).
// Grid T, 1024 threads (as dec::k_mtp_in).
template <bool Q8>
__global__ void __launch_bounds__(1024) k_mtp_in_rows(const int* toks, WQ emb, const float* __restrict__ enorm, const float* __restrict__ hnorm,
                                                      const float* __restrict__ Xtr, const float* __restrict__ hprev, half* out) {
    const int r = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
    __shared__ float red[1 + HC][32];
    __shared__ float rs[1 + HC];
    const long row = toks[r];
    const float* H = r == 0 ? hprev : Xtr + (size_t) (r - 1) * HCD;
    float e[2], h[HC][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = t + 1024 * j;
        const long o = row * (E / 32) + i / 32;
        const int li = i % 32;
        if (Q8) e[j] = __fmul_rn(__half2float(((const half*) emb.p[1])[o]), (float) ((const int8_t*) emb.p[0])[row * E + i]);
        else {
            const uint8_t q = ((const uint8_t*) emb.p[0])[o * 16 + (li & 15)];
            e[j] = __fmul_rn(__half2float(((const half*) emb.p[1])[o]), (float) dec::kIQ4NL[li < 16 ? (q & 0xF) : (q >> 4)]);
        }
#pragma unroll
        for (int st = 0; st < HC; ++st) h[st][j] = H[st * E + i];
    }
    float v = dec::warp_sum(e[0] * e[0] + e[1] * e[1]);
    if (l == 0) red[0][w] = v;
#pragma unroll
    for (int st = 0; st < HC; ++st) { v = dec::warp_sum(h[st][0] * h[st][0] + h[st][1] * h[st][1]); if (l == 0) red[1 + st][w] = v; }
    __syncthreads();
    if (t <= HC) { float a = 0.f; for (int k = 0; k < 32; ++k) a += red[t][k]; rs[t] = rsqrtf(a / (float) E + EPS); }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = t + 1024 * j;
        const half en = __float2half_rn(e[j] * rs[0] * enorm[i]);
#pragma unroll
        for (int st = 0; st < HC; ++st) {
            half* o = out + ((size_t) r * HC + st) * 2 * E;
            o[i] = en;
            o[E + i] = __float2half_rn(h[st][j] * rs[1 + st] * hnorm[st * E + i]);
        }
    }
}

// ---------------------------------------------------------------------------------------------- buffers
template <class T_> static T_* pf_alloc(size_t n, size_t& acc) { T_* p; CK(cudaMalloc(&p, n * sizeof(T_))); acc += n * sizeof(T_); return p; }
inline Buf& buf() {
    static Buf* b = nullptr;
    if (b) return *b;
    b = new Buf();
    const size_t T = PF_TMAX;
    size_t& a = b->bytes;
    b->X = pf_alloc<float>(T * HCD, a); b->xn = pf_alloc<float>(T * HCD, a); b->xnh = pf_alloc<half>(T * HCD, a);
    b->lo = pf_alloc<float>(T * HC_DI, a); b->loh = pf_alloc<half>(T * HC_LR, a); b->gate = pf_alloc<float>(T * HCD, a);
    b->ah = pf_alloc<half>(T * E, a); b->af = pf_alloc<float>(T * E, a);
    b->proj = pf_alloc<float>(T * PROJ_MAX, a); b->iproj = pf_alloc<float>(T * IDX_PROJ, a); b->m = pf_alloc<float>(T * E, a);
    b->vf = pf_alloc<float>(T * GDN_VD, a); b->vh = pf_alloc<half>(T * GDN_VD, a); b->graw = pf_alloc<float>(T * GDN_VD, a);
    b->Q = pf_alloc<half>(T * ATT_H * ATT_D, a);
    b->rl = pf_alloc<float>(T * NEXP, a); b->shl = pf_alloc<float>(T, a);
    b->ids = pf_alloc<int>(T * TOPK, a); b->wts = pf_alloc<float>(T * NSLOT, a);
    b->perm = pf_alloc<int>(T * TOPK, a); b->pidx = pf_alloc<int>(T * TOPK, a);
    b->jobs = pf_alloc<int4>(MAXJOBS, a); b->njobs = pf_alloc<int>(2, a); b->tjobs = pf_alloc<int4>(NEXP, a);
    b->act = pf_alloc<half>(T * TOPK * FF, a); b->acts = pf_alloc<half>(T * FF, a);
    b->dout = pf_alloc<float>(T * TOPK * E, a);
    b->pembh = pf_alloc<half>(T * PLE_IN, a); b->pkv = pf_alloc<float>(T * (HCD + E), a);
    b->pn = pf_alloc<float>(T * HCD, a); b->pg = pf_alloc<float>(T * HC, a);
    b->iq = pf_alloc<float>(T * IDX_H * IDX_D, a); b->bits = pf_alloc<unsigned>(T * SEL_WPR, a);
    b->mtph = pf_alloc<half>(T * HC * 2 * E, a);
    CK(cudaDeviceSynchronize());
    fprintf(stderr, "q4 prefill: scratch %.1f MB for chunks of %d tokens\n", a / 1e6, PF_TMAX);
    return *b;
}

// what the host adds for the PLE: the staged rows of the chunk (device view of pinned memory) and the ring
struct PleIO { const uint8_t* rows; float* ring; bool q8 = false; };

// hc mix of the T rows of B.X -> B.ah / B.af (mixed), B.lo (down | inject, unscaled)
inline void hc_mix(Buf& B, const HcW& h, int T, int di_rows, cudaStream_t s) {
    { ProfSpan ps(PS_OTHER_HC, s); k_pf_hc_norm<<<dim3(T, HC), RT, 0, s>>>(B.X, h.norm, B.xn, B.xnh); }
    { ProfSpan ps(PS_DENSE_HCDI, s); pfg::dense(h.di, HCD, B.xnh, HCD, T, B.lo, HC_DI, s); }
    (void) di_rows;
    { ProfSpan ps(PS_OTHER_HC, s); k_pf_lo<<<T, HC_LR, 0, s>>>(B.lo, B.loh); }
    static const bool hcmix_fuse = !(getenv("Q4_HCMIX") && atoi(getenv("Q4_HCMIX")) == 0);
    if (hcmix_fuse && T >= 64 && pfg::pd_find(h.up, HC_LR)) {
        { ProfSpan ps(PS_DENSE_HCUP, s); pfg::dense_hcmix(h.up, B.loh, T, B.xn, B.ah, B.af, s); }
    } else {
        { ProfSpan ps(PS_DENSE_HCUP, s); pfg::dense(h.up, HC_LR, B.loh, HC_LR, T, B.gate, HCD, s); }
        { ProfSpan ps(PS_OTHER_HC, s); k_pf_mix<<<T, RT, 0, s>>>(B.xn, B.gate, B.ah, B.af); }
    }
    CK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------- one layer
inline void layer(const Ctx& c, Buf& B, int il, int T, const PleIO& pio, cudaStream_t s) {
    const Model& M = *c.m;
    const Layer& L = M.L[il];
    const int ldp = L.proj_rows;
    Dbg& D = dbg();
    auto dump = [&](const char* n, const float* d, int len) { if (D.dump) { CK(cudaStreamSynchronize(s)); D.dump(n, il, d, T, len); } };
    if (il == PLE_LAYER) {
        {
            ProfSpan ps(PS_PLE_KERNEL, s);
            if (pio.q8) k_pf_ple_emb<true><<<T, 256, 0, s>>>(pio.rows, B.pembh);
            else k_pf_ple_emb<false><<<T, 256, 0, s>>>(pio.rows, B.pembh);
        }
        { ProfSpan ps(PS_DENSE_PLE, s); pfg::dense(M.ple.kv, PLE_IN, B.pembh, PLE_IN, T, B.pkv, HCD + E, s); }
        {
            ProfSpan ps(PS_PLE_KERNEL, s);
            k_pf_ple1<<<T, 1024, 0, s>>>(B.X, B.pkv, M.ple, B.pn, B.pg);
            k_pf_ple2<<<dim3(T, HCD / 256), 256, 0, s>>>(B.pkv, B.pn, B.pg, pio.ring, c.pos, M.ple, B.X);
            k_pf_ple_ring<<<dim3(std::min(T, PLE_RING), HCD / 256), 256, 0, s>>>(B.pn, T, c.pos, pio.ring);
            CK(cudaGetLastError());
        }
        dump("ple_out", B.X, HCD);
    }
    dump("l_in", B.X, HCD);
    hc_mix(B, L.hca, T, HC_DI, s);
    dump("attn_in", B.af, E);
    { ProfSpan ps(PS_DENSE_PROJ, s);
      for (int k = 0; k < L.nproj; ++k) pfg::dense(L.proj[k].w, E, B.ah, E, T, B.proj + L.proj[k].row0, ldp, s);
    }
    if (D.proj_in) CK(cudaMemcpyAsync(B.proj, D.proj_in, (size_t) T * ldp * 4, cudaMemcpyDeviceToDevice, s));
    float* vf = D.dump ? B.vf : nullptr;
    if (!L.attn) { ProfSpan ps(PS_GDN, s); pfgdn::gdn_chunk(L.gdn, c.gst[il], B.proj, ldp, T, c.pos, B.dout, B.graw, B.vh, vf, s); }
    else {
        AttState& as = c.ast[il];
        if (!c.idx_off) {
            { ProfSpan ps(PS_DENSE_IDX, s); pfg::dense(L.idx, E, B.ah, E, T, B.iproj, IDX_PROJ, s); }
            if (as.idx_fmt == 0) {
                k_pf_ikr<<<T, IDX_D, 0, s>>>(B.iproj, T, c.pos, as.ikr);
                k_pf_ikp<<<T, IDX_D, 0, s>>>(L.att, as, c.pos);
            } else {
                auto go_idx = [&](auto tag) {
                    constexpr int F = decltype(tag)::value;
                    k_pf_ikr_q<F><<<T, IDX_D, 0, s>>>(B.iproj, T, c.pos, as.q.ikr, as.q.ikrsc);
                    k_pf_ikp_q<F><<<T, IDX_D, 0, s>>>(L.att, as, c.pos);
                };
                switch (as.idx_fmt) {
                    case KV_FP8: go_idx(std::integral_constant<int, KV_FP8>{}); break;
                    case KV_I8: go_idx(std::integral_constant<int, KV_I8>{}); break;
                    case KV_Q3: go_idx(std::integral_constant<int, KV_Q3>{}); break;
                    case KV_Q2: go_idx(std::integral_constant<int, KV_Q2>{}); break;
                    case KV_Q4: go_idx(std::integral_constant<int, KV_Q4>{}); break;
                    default: fprintf(stderr, "bad idx_fmt %d\n", as.idx_fmt); exit(1);
                }
            }
        }
        ProfSpan ps(PS_ATTN, s);
        const bool sel = !c.idx_off && (c.pos0 + T) / KPOOL > IDX_TOPB;   // the last row sees more than IDX_TOPB blocks
        if (sel) {
            static bool attr = false;
            if (!attr && as.idx_fmt == 0) { CK(cudaFuncSetAttribute(qsa::k_sel_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) qsa::sel_smem(qsa::MAX_SEL_CTX))); attr = true; }
            k_pf_iq<<<dim3(T, IDX_H), IDX_D, 0, s>>>(L.att, B.iproj, as.rpt, c.pos, B.iq);
            if (as.idx_fmt == 0) {
                qsa::k_sel_rows<<<T, qsa::SEL_T, qsa::sel_smem(as.max_ctx), s>>>(B.iq, as.ikp, c.pos, SEL_WPR, B.bits, qsa::ovf(), qsa::ovf_stride());
            } else {
                auto go_sel = [&](auto tag) {
                    constexpr int F = decltype(tag)::value;
                    static bool a = false;
                    if (!a) { CK(cudaFuncSetAttribute(qsa::k_sel_rows_q<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) qsa::sel_smem(qsa::MAX_SEL_CTX))); a = true; }
                    qsa::k_sel_rows_q<F><<<T, qsa::SEL_T, qsa::sel_smem(as.max_ctx), s>>>(B.iq, as.q.ikp, as.q.ikpsc, c.pos, SEL_WPR, B.bits, qsa::ovf(), qsa::ovf_stride());
                };
                switch (as.idx_fmt) {
                    case KV_FP8: go_sel(std::integral_constant<int, KV_FP8>{}); break;
                    case KV_I8: go_sel(std::integral_constant<int, KV_I8>{}); break;
                    case KV_Q3: go_sel(std::integral_constant<int, KV_Q3>{}); break;
                    case KV_Q2: go_sel(std::integral_constant<int, KV_Q2>{}); break;
                    case KV_Q4: go_sel(std::integral_constant<int, KV_Q4>{}); break;
                    default: fprintf(stderr, "bad idx_fmt %d\n", as.idx_fmt); exit(1);
                }
            }
            CK(cudaGetLastError());
        }
        pfatt::attn_chunk(L.att, as, B.proj, ldp, T, c.pos, c.rpos, B.Q, B.vh, vf, s, sel ? B.bits : nullptr, SEL_WPR);
    }
    dump("mix_out", B.vf, GDN_VD);
    { ProfSpan ps(PS_DENSE_OUT, s); pfg::dense(L.out, GDN_VD, B.vh, GDN_VD, T, B.m, E, s); }
    dump("attn_out", B.m, E);
    { ProfSpan ps(PS_OTHER_COMB, s); k_pf_comb<false><<<T, RT, 0, s>>>(B.m, nullptr, nullptr, nullptr, B.lo, B.X); }
    CK(cudaGetLastError());
    hc_mix(B, L.hcf, T, HC_DI, s);
    dump("ffn_in", B.af, E);
    {
        ProfSpan ps(PS_ROUTER, s);
        router_t_launch(B.af, L.router, B.rl, T, s);
        k_shgate<<<(T + 7) / 8, 256, 0, s>>>(B.af, L.sh_gate_inp, B.shl, T);
        k_topk8<<<(T + 7) / 8, 256, 0, s>>>(B.rl, B.shl, c.forced, c.pos, il, T, B.ids, B.wts);
        CK(cudaGetLastError());
    }
    dump("router_logits", B.rl, NEXP);
    const int jb = pfg::bn_exp(T), jt = pfg::bn_tail(T) < jb ? pfg::bn_tail(T) : 0;
    { ProfSpan ps(PS_ROUTER, s); k_group<<<1, GRP_T, 0, s>>>(B.ids, T, jb, jt, B.perm, B.pidx, B.jobs, B.njobs, B.tjobs); }
    CK(cudaGetLastError());
    const int gx = (T * TOPK + jb - 1) / jb + NEXP;
    {   // routed gate | up (SwiGLU) -> act [pair][FF]
        ProfSpan ps(PS_EXPERT, s);
        pfg::GemmP g{};
        g.w = pfg::planes(L.gate); g.u = pfg::planes(L.up); g.dual = 1; g.M = 2 * FF; g.X = B.ah; g.ldx = E; g.gather = B.perm;
        g.jobs = B.jobs; g.njobs = B.njobs; g.rows_per_exp = FF; g.act = B.act; g.ldact = FF; g.epi = pfg::EPI_SWIGLU;
        g.shift = std::min(pfg::wshift(L.gate, E), pfg::wshift(L.up, E));
        g.nrows = T;
        const int8_t* qc = nullptr; const float* qs = nullptr; const float* qu = nullptr;
        if (pfg::pf_int8_fmt(L.gate.fmt) && pfg::pf_int8_prepare(B.ah, E, T, E, s, &qc, &qs, &qu)) { g.xq = qc; g.xqs = qs; g.xqsum = qu; }
        pfg::gemm_any(E, L.gate.fmt, g, gx, jb, s);
        if (jt) { g.jobs = B.tjobs; g.njobs = B.njobs + 1; pfg::gemm_any(E, L.gate.fmt, g, NEXP, jt, s); }
    }
    { ProfSpan ps(PS_DENSE_SHGU, s); pfg::dense_swiglu(L.sh_gate, L.sh_up, FF, B.ah, T, B.acts, s); }
    {   // routed down -> dout [pair][E]
        ProfSpan ps(PS_EXPERT, s);
        pfg::GemmP g{};
        g.w = pfg::planes(L.down); g.M = E; g.X = B.act; g.ldx = FF;
        g.jobs = B.jobs; g.njobs = B.njobs; g.rows_per_exp = E; g.Y = B.dout; g.ldy = E; g.epi = pfg::EPI_F32;
        g.shift = pfg::wshift(L.down, FF);
        g.nrows = T * TOPK;
        const int8_t* qc = nullptr; const float* qs = nullptr; const float* qu = nullptr;
        if (pfg::pf_int8_fmt(L.down.fmt) && pfg::pf_int8_prepare(B.act, FF, T * TOPK, FF, s, &qc, &qs, &qu)) { g.xq = qc; g.xqs = qs; g.xqsum = qu; }
        pfg::gemm_any(FF, L.down.fmt, g, gx, jb, s);
        if (jt) { g.jobs = B.tjobs; g.njobs = B.njobs + 1; pfg::gemm_any(FF, L.down.fmt, g, NEXP, jt, s); }
    }
    { ProfSpan ps(PS_DENSE_SHDN, s); pfg::dense(L.sh_down, FF, B.acts, FF, T, B.m, E, s); }
    { ProfSpan ps(PS_OTHER_COMB, s); k_pf_comb<true><<<T, RT, 0, s>>>(B.m, B.dout, B.pidx, B.wts, B.lo, B.X); }
    CK(cudaGetLastError());
    dump("l_out", B.X, HCD);
}

// embedding + all layers over T rows at positions *c.pos ..; B.X holds the residual rows afterwards. Positions are
// not advanced (the caller does that after the head). d_erow / d_emb (optional): image rows. The rope positions of
// the rows are read from the AttState table rpt (the caller fills rpt[pos0 .. pos0 + T) first).
inline void run(const Ctx& c, const int* d_toks, int T, const PleIO& pio, cudaStream_t s, const int* d_erow = nullptr,
                const float* d_emb = nullptr) {
    prof_init();
    Buf& B = buf();
    const Model& M = *c.m;
    { ProfSpan ps(PS_OTHER_EMBED, s);
      if (M.tok_embd.fmt == ink::F_Q8_0) k_pf_embed<true><<<T, RT, 0, s>>>(d_toks, M.tok_embd, B.X);
      else k_pf_embed<false><<<T, RT, 0, s>>>(d_toks, M.tok_embd, B.X);
      if (d_erow) k_pf_embed_rows<<<T, RT, 0, s>>>(d_erow, d_emb, B.X);
      CK(cudaGetLastError());
    }
    for (int il = 0; il < NL; ++il) layer(c, B, il, T, pio, s);
}

}  // namespace pf
}  // namespace qw
