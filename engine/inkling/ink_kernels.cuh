// ink_kernels.cuh — decode (T=1) kernels for Inkling-2-Mini on sm_87.
//
// "Glue" kernels are a single block of GT = 768 threads (24 warps); thread t owns elements t, t+768, t+1536
// of a 2304-vector, so a warp owns whole 32-element q8_1 groups. Everything per-token that is not a weight
// stream (depth mixing, norms, clips, short convolutions, loop controllers' elementwise part, quantization)
// runs in these, chained by the matvec / attention / router kernels.
#pragma once
#include "ink_model.h"
#include "../core/mv.cuh"

namespace ink {

constexpr int GT = 768;

// phase timing for glue kernels (debug): -DGLUE_PROF records %globaltimer at marks into g_prof
#ifdef GLUE_PROF
__device__ unsigned long long g_prof[32];
#define PMARK(i) do { if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); g_prof[i] = t_; } } while (0)
#else
#define PMARK(i) do {} while (0)
#endif
constexpr int NSPLIT = 16;          // attention key splits
constexpr int PART = 2 + HD;        // m, l, acc[128]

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

// block sum of N values over GT threads, deterministic; sh >= 25*N floats
template <int N>
__device__ __forceinline__ void bsum(float (&v)[N], float* sh) {
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    __syncthreads();
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) sh[i * 24 + w] = v[i];
    }
    __syncthreads();
    for (int i = w; i < N; i += 24) {  // warp i reduces value i
        float r = l < 24 ? sh[i * 24 + l] : 0.f;
        r = warp_sum(r);
        if (l == 0) sh[24 * N + i] = r;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = sh[24 * N + i];
}
__device__ __forceinline__ float bsum1(float v, float* sh) { float a[1] = {v}; bsum<1>(a, sh); return a[0]; }

// v (3 per thread) -> v * rsqrt(mean(v^2) + eps) [* w]
__device__ __forceinline__ void rms3(float (&v)[3], float* sh, const float* w = nullptr) {
    const float ss = bsum1(v[0] * v[0] + v[1] * v[1] + v[2] * v[2], sh);
    const float r = rsqrtf(ss / E + EPS);
#pragma unroll
    for (int k = 0; k < 3; ++k) v[k] *= r * (w ? w[threadIdx.x + GT * k] : 1.f);
}
__device__ __forceinline__ void load3(float (&v)[3], const float* p) {
#pragma unroll
    for (int k = 0; k < 3; ++k) v[k] = p[threadIdx.x + GT * k];
}
__device__ __forceinline__ void store3(float* p, const float (&v)[3]) {
#pragma unroll
    for (int k = 0; k < 3; ++k) p[threadIdx.x + GT * k] = v[k];
}

// quantize element (threadIdx.x + GT*k) of a K-vector into q8_1 (llama.cpp quantize_q8_1 semantics)
__device__ __forceinline__ void q8_store(int8_t* dst, int K, int k, float v) {
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.f;
    const int q = amax == 0.f ? 0 : (int) roundf(v / d);
    const float sum = warp_sum((float) q);
    const int i = threadIdx.x + GT * k;
    dst[i] = (int8_t) q;
    if ((threadIdx.x & 31) == 0) reinterpret_cast<half2*>(dst + K)[i / 32] = __floats2half2_rn(d, d * sum);
}
__device__ __forceinline__ void q8_store3(int8_t* dst, const float (&v)[3]) {
#pragma unroll
    for (int k = 0; k < 3; ++k) q8_store(dst, E, k, v[k]);
}

// depth attention: states = S global normalized vectors + one normalized vector in registers (self);
// NQ queries [NQ][E]; out[q] = sum_s softmax_s(states_s . query_q / sqrt(E)) * states_s
template <int NQ>
__device__ __forceinline__ void depth_mix(const float* const* st, int S, const float (&self)[3], const float* query,
                                          float (&out)[NQ][3], float* sh) {
    constexpr int MS = 5;
    float sv[MS][3];
    for (int s = 0; s < MS; ++s) {
#pragma unroll
        for (int k = 0; k < 3; ++k) sv[s][k] = 0.f;
    }
#pragma unroll
    for (int s = 0; s < MS - 1; ++s)
        if (s < S) load3(sv[s], st[s]);
    // self goes at index S; keep register indexing static
    float qv[NQ][3];
#pragma unroll
    for (int q = 0; q < NQ; ++q) load3(qv[q], query + q * E);
    float d[MS * NQ];
#pragma unroll
    for (int s = 0; s < MS; ++s) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < 3; ++k) a += (s == S ? self[k] : sv[s][k]) * qv[q][k];
            d[s * NQ + q] = a;
        }
    }
    bsum<MS * NQ>(d, sh);
    const float sc = rsqrtf((float) E);
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float mx = -INFINITY;
#pragma unroll
        for (int s = 0; s < MS; ++s) if (s <= S) mx = fmaxf(mx, d[s * NQ + q] * sc);
        float p[MS], den = 0.f;
#pragma unroll
        for (int s = 0; s < MS; ++s) { p[s] = s <= S ? __expf(d[s * NQ + q] * sc - mx) : 0.f; den += p[s]; }
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float a = 0.f;
#pragma unroll
            for (int s = 0; s < MS; ++s) a += p[s] * (s == S ? self[k] : sv[s][k]);
            out[q][k] = a / den;
        }
    }
}

// one step of a causal short convolution for channel c. The history is a ring of 4 inputs per slot,
// [4][C_TOT], entry (pos & 3) holds the input at pos: the step reads pos-1..pos-3 and writes pos, so blocks
// that only read (write = false) never race with the one writer. st = slot base + channel offset.
constexpr int CONV_RING = 4;
__device__ __forceinline__ float conv_step(float x, const float* w4, float* st, int c, float (&win)[4], int pos, bool write = true) {
    const float h0 = st[((pos - 3) & 3) * C_TOT + c], h1 = st[((pos - 2) & 3) * C_TOT + c], h2 = st[((pos - 1) & 3) * C_TOT + c];
    if (write) st[(pos & 3) * C_TOT + c] = x;
    win[0] = x; win[1] = h2; win[2] = h1; win[3] = h0;  // window by lag
    return w4[c * 4 + 0] * h0 + w4[c * 4 + 1] * h1 + w4[c * 4 + 2] * h2 + w4[c * 4 + 3] * x;
}

// ------------------------------------------------------------------------------------------ scratch
struct Scr {
    float *cur, *inpsa, *ffn_inp, *prelude;
    float *nb;      // [6][E] normalized blocks: B0, B6, B12 p0..2, B18
    float *po;      // [2][E] normalized pass outputs (loop bank_out)
    float *in4;     // [4][E] loop: pre-control inputs q, k, v, ffn
    float *msg;     // [4][E]
    float *ctl;     // [4][E] controller outputs
    int8_t *actA;   // [3] q8_1 E
    int8_t *actO;   // q8_1 3072
    int8_t *actX;   // q8_1 E
    int8_t *actC;   // [4] q8_1 4608
    float *ctlf;    // [4][4608] the same controller inputs in f32 (BF16 controller weights take f32 activations)
    float *proj;    // concat projection out (<= 8672)
    float *qf, *rf, *sinks;
    float *part;    // [NSPLIT][H][PART]
    float *oout, *xf, *cd;
    float *probs; int *ids; float *wts; int *ticket;
    int8_t *actD; float *dn; // [8] q8_1 FF, [8][E]
    int8_t *actH; float *resnorm; float *logits;
    float *dump;    // [NSLOT][E] l_out per slot (debug) or nullptr
    float *conv;    // [NSLOT][CONV_RING][C_TOT]
    int *pos, *tok, *pred;
    int *forced;    // [NSLOT][8] or nullptr
    float *bmax; int *bidx;  // argmax partials
};

constexpr int ACT_E = E + E / 8, ACT_O = QD + QD / 8, ACT_C = 2 * E + 2 * E / 8;

// ------------------------------------------------------------------------------------------ glue A
struct GlueA {
    // finish the previous visit's FFN (expert sum, post-conv, residual)
    int prev; const float* prev_conv_w; int prev_slot;
    int embed; const uint8_t* tok_embd; const float* tok_norm;
    int save_prelude;    // cur is the prelude output: keep it
    int pass_reset;      // po_out = rms(cur); cur = prelude
    float* po_out;
    float* push_nb;      // store rms(cur) (the block this visit starts) or nullptr
    int nblk; const float* blk[4];
    const float* query; int nq;  // attention res query: 0 (layer 0), 1 (SWA), 3 (full)
    int swa, looped;
    const float* bank_nb; const float* bank_out_nb; const float* msg_query;
    const float* norm_w[3];
};

__device__ void finish_ffn(const Scr& s, const float* conv_w, int slot) {
    float y[3];
    float w8[TOPK];
#pragma unroll
    for (int e = 0; e < TOPK; ++e) w8[e] = s.wts[e];
    float* st = s.conv + (size_t) slot * CONV_RING * C_TOT + 2 * KVD + E;
    const int pos = *s.pos;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = threadIdx.x + GT * k;
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < TOPK; ++e) a += w8[e] * s.dn[e * E + i];
        float win[4];
        const float o = conv_step(a, conv_w, st, i, win, pos);
        y[k] = s.ffn_inp[i] + (a + o) * rsqrtf(5.f);
    }
    store3(s.cur, y);
    if (s.dump) store3(s.dump + (size_t) slot * E, y);
}

__global__ void __launch_bounds__(GT) k_glue_a(Scr s, GlueA g) {
    __shared__ float sh[25 * 20];
    PMARK(0);
    if (g.prev) { finish_ffn(s, g.prev_conv_w, g.prev_slot); __syncthreads(); }
    PMARK(1);
    float c[3];
    if (g.embed) {
        const int tok = *s.tok;
        const uint8_t* row = g.tok_embd + (size_t) tok * (E / 32) * 34;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = threadIdx.x + GT * k;
            const uint8_t* b = row + (i / 32) * 34;
            c[k] = __half2float(*reinterpret_cast<const half*>(b)) * (float) (int8_t) b[2 + i % 32];
        }
        rms3(c, sh, g.tok_norm);
    } else {
        load3(c, s.cur);
    }
    if (g.pass_reset) {
        float t[3] = {c[0], c[1], c[2]};
        rms3(t, sh);
        store3(g.po_out, t);
        load3(c, s.prelude);
    }
    if (g.save_prelude) store3(s.prelude, c);
    store3(s.inpsa, c);
    PMARK(2);
    float cn[3] = {c[0], c[1], c[2]};
    rms3(cn, sh);
    PMARK(3);
    if (g.push_nb) store3(g.push_nb, cn);
    float in[3][3];
    if (g.nq == 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) in[j][k] = c[k];
    } else if (g.nq == 1) {
        float o[1][3];
        depth_mix<1>(g.blk, g.nblk, cn, g.query, o, sh);
#pragma unroll
        for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) in[j][k] = o[0][k];
    } else {
        depth_mix<3>(g.blk, g.nblk, cn, g.query, in, sh);
    }
    PMARK(4);
    if (g.looped) {
        float bo[3]; load3(bo, g.bank_out_nb);
        float m[4][3];
        const float* bank[1] = {g.bank_nb};
        depth_mix<4>(bank, 1, bo, g.msg_query, m, sh);
#pragma unroll
        for (int j = 0; j < 4; ++j) store3(s.msg + j * E, m[j]);
        float x[3][3], ss[6];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
#pragma unroll
            for (int k = 0; k < 3; ++k) x[j][k] = in[g.swa ? 0 : j][k];
            store3(s.in4 + j * E, x[j]);
            ss[j] = x[j][0] * x[j][0] + x[j][1] * x[j][1] + x[j][2] * x[j][2];
            ss[3 + j] = m[j][0] * m[j][0] + m[j][1] * m[j][1] + m[j][2] * m[j][2];
        }
        bsum<6>(ss, sh);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float rx = rsqrtf(ss[j] / E + EPS), rm = rsqrtf(ss[3 + j] / E + EPS);
            int8_t* a = s.actC + j * ACT_C;
#pragma unroll
            for (int k = 0; k < 3; ++k) { q8_store(a, 2 * E, k, x[j][k] * rx); q8_store(a, 2 * E, k + 3, m[j][k] * rm); }
            float* cf = s.ctlf + j * 2 * E + threadIdx.x;
#pragma unroll
            for (int k = 0; k < 3; ++k) { cf[GT * k] = x[j][k] * rx; cf[GT * (k + 3)] = m[j][k] * rm; }
        }
    } else {
        const int nin = g.swa ? 1 : 3;
        for (int j = 0; j < nin; ++j) {
            float x[3] = {in[j][0], in[j][1], in[j][2]};
            rms3(x, sh, g.norm_w[j]);
            PMARK(5 + 2 * j);
            q8_store3(s.actA + j * ACT_E, x);
            PMARK(6 + 2 * j);
        }
    }
}

// loop visits: controller outputs -> attention input norms
__global__ void __launch_bounds__(GT) k_glue_a2(Scr s, const float* w0, const float* w1, const float* w2) {
    __shared__ float sh[25];
    const float* w[3] = {w0, w1, w2};
    for (int j = 0; j < 3; ++j) {
        float x[3]; load3(x, s.ctl + j * E);
        rms3(x, sh, w[j]);
        q8_store3(s.actA + j * ACT_E, x);
    }
}

// ------------------------------------------------------------------------------------------ matvecs
// dense matvec over up to 3 row segments with different q8_1 activations; f32 out
template <class F, int K, int RPW, int NW>
__global__ void __launch_bounds__(NW * 32) k_mv(F f, int rows, int seg1, int seg2, const int8_t* a0, const int8_t* a1,
                                                const int8_t* a2, float* __restrict__ y) {
    const int wg = blockIdx.x * NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    const int row0 = wg * RPW;
    const int8_t* a = row0 < seg1 ? a0 : (row0 < seg2 ? a1 : a2);
    float out[RPW];
    mv::warp_rows<F, K, RPW>(f, row0, mv::Act<K>{a}, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i) y[row0 + i] = out[i];
}

// concatenated attention input projection as row segments, each with its own format and q8_1 activation.
// Blocks [blk0[s], blk0[s+1]) belong to segment s. ALLQ8 compiles only the Q8_0 path (both files' common case:
// keeps the register budget of the all-Q8_0 kernel).
struct SegP {
    int nseg; int blk0[MAX_SEG + 1]; int row0[MAX_SEG]; int act[MAX_SEG]; WQ w[MAX_SEG];
    const int8_t* a[3]; float* y;
};
template <class F, int NW>
__device__ __forceinline__ void seg_rows(const F& f, int lb, int rows, const int8_t* a, float* __restrict__ y) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int wg = lb * NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    float out[RPW];
    mv::warp_rows<F, E, RPW>(f, (long) wg * RPW, mv::Act<E>{a}, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i) y[wg * RPW + i] = out[i];
}
// BF16 rows (a few dozen per layer): one row per warp, no load batching (keeps registers low)
template <int K, int NW>
__device__ __forceinline__ void seg_rows_bf16(const mv::FBF16<K>& f, int lb, int rows, const int8_t* a, float* __restrict__ y) {
    const int wg = lb * NW + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    constexpr int RPWB = mv::rpw_for(K / 32);  // block geometry is shared with the batched formats
    for (int rr = 0; rr < RPWB; ++rr) {
        const int row = wg * RPWB + rr;
        if (row >= rows) return;
        float acc = 0.f;
        for (int kc = lane; kc < K / 32; kc += 32) {
            typename mv::FBF16<K>::R r;
            f.load(row, kc, r);
            acc += f.dot(r, mv::Act<K>{a}, kc);
        }
        acc = warp_sum(acc);
        if (lane == 0) y[row] = acc;
    }
}
inline int seg_rpw(int fmt, int K) { return fmt == F_Q8_0 ? mv::rpw_for(K / 16) : mv::rpw_for(K / 32); }

// SET: bit mask (1 << Fmt) of the formats compiled in; the host picks the smallest variant that covers a layer
// (the register budget is the max over the compiled formats; BF16 rows use the light one-row-per-warp path)
template <int NW, unsigned SET>
__global__ void __launch_bounds__(NW * 32) k_mv_seg(SegP P) {
    int s = 0;
    while (s + 1 < P.nseg && (int) blockIdx.x >= P.blk0[s + 1]) ++s;
    const WQ& w = P.w[s];
    const int lb = blockIdx.x - P.blk0[s];
    const int8_t* a = P.a[P.act[s]];
    float* y = P.y + P.row0[s];
    if constexpr ((SET & (1u << F_Q8_0)) != 0) if (w.fmt == F_Q8_0) { seg_rows<mv::FQ8<E>, NW>(mv::FQ8<E>::mk(w.p[0], w.p[1], 0, 0), lb, w.rows, a, y); return; }
    if constexpr ((SET & (1u << F_Q6_K)) != 0) if (w.fmt == F_Q6_K) { seg_rows<mv::FQ6K<E>, NW>(mv::FQ6K<E>::mk(w.p[0], w.p[1], w.p[2], w.p[3]), lb, w.rows, a, y); return; }
    if constexpr ((SET & (1u << F_Q5_K)) != 0) if (w.fmt == F_Q5_K) { seg_rows<mv::FQ5K<E>, NW>(mv::FQ5K<E>::mk(w.p[0], w.p[1], w.p[2], 0), lb, w.rows, a, y); return; }
    if constexpr ((SET & (1u << F_BF16)) != 0) if (w.fmt == F_BF16) { seg_rows_bf16<E, NW>(mv::FBF16<E>::mk(w.p[0], 0, 0, 0), lb, w.rows, a, y); return; }
}
constexpr unsigned SEG_Q8 = 1u << F_Q8_0, SEG_Q8B = SEG_Q8 | (1u << F_BF16), SEG_Q8B6 = SEG_Q8B | (1u << F_Q6_K),
                   SEG_ALL = SEG_Q8B6 | (1u << F_Q5_K);

// dense matvec with f32 activations (BF16 weights: loop controllers), up to 3 row segments
template <class F, int K, int RPW, int NW>
__global__ void __launch_bounds__(NW * 32) k_mvf(F f, int rows, int seg1, int seg2, const float* a0, const float* a1, const float* a2,
                                                 float* __restrict__ y) {
    const int wg = blockIdx.x * NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    const int row0 = wg * RPW;
    const float* a = row0 < seg1 ? a0 : (row0 < seg2 ? a1 : a2);
    mv::Tile<F, RPW> t;
    mv::tile_load<F, K, RPW>(f, row0, t);
    float out[RPW];
    mv::tile_dotf<F, K, RPW>(f, t, a, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i) y[row0 + i] = out[i];
}

// head: softcapped logits for rows < VOCAB
template <class F, int NW>
__global__ void __launch_bounds__(NW * 32) k_head(F f, const int8_t* a, float* __restrict__ y) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int wg = blockIdx.x * NW + (threadIdx.x >> 5);
    if (wg * RPW >= VOCAB_ROWS) return;
    const int row0 = wg * RPW;
    float out[RPW];
    mv::warp_rows<F, E, RPW>(f, row0, mv::Act<E>{a}, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i)
        if (lane == i && row0 + i < VOCAB) y[row0 + i] = SOFTCAP * tanhf(out[i] / SOFTCAP);
}

// loop controller gain/forget (K = 64): controllers c0 .. c0+nc-1; activation = q8_1 of cd[c*64 .. +64]
// quantized in the prologue; epilogue ctl[c][i] = x - tanh(f) x + tanh(g) msg.
// The last block then RMS-normalizes the controller outputs (weights w[j]) and quantizes them:
// attention controllers (c0 = 0) -> actA[j]; FFN controller (c0 = 3) -> xf and actX.
template <class F, int NW, int GPW>
__global__ void __launch_bounds__(NW * 32) k_ctrl_gf(F f, int c0, int nc, Scr s, const float* w0, const float* w1,
                                                     const float* w2) {
    constexpr int RPW = mv::rpw_for(F::CPR), AB = 80;  // 64 + 8, padded to 16 B
    __shared__ __align__(16) int8_t act[4][AB];
    __shared__ __align__(16) float actf[4][CTRL_R];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int t = warp; t < nc * 2; t += NW) {  // 2 groups of 32 per controller
        const int c = t >> 1, gidx = t & 1;
        const float v = s.cd[(c0 + c) * CTRL_R + gidx * 32 + lane];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.f;
        const int q = amax == 0.f ? 0 : (int) roundf(v / d);
        const float sum = warp_sum((float) q);
        act[c][gidx * 32 + lane] = (int8_t) q;
        actf[c][gidx * 32 + lane] = v;
        if (lane == 0) reinterpret_cast<half2*>(&act[c][CTRL_R])[gidx] = __floats2half2_rn(d, d * sum);
    }
    __syncthreads();
    // each warp owns GPW row groups of RPW rows, strided by the grid; all loads issued before any dot
    mv::Tile<F, RPW> t[GPW];
    const int nwarps = gridDim.x * NW;
    const int wg0 = blockIdx.x * NW + warp;
#pragma unroll
    for (int gi = 0; gi < GPW; ++gi) {
        const int row0 = (wg0 + gi * nwarps) * RPW;
        if (row0 < nc * 2 * E) mv::tile_load<F, CTRL_R, RPW>(f, (long) c0 * 2 * E + row0, t[gi]);
    }
#pragma unroll
    for (int gi = 0; gi < GPW; ++gi) {
        const int row0 = (wg0 + gi * nwarps) * RPW;  // relative to controller c0
        if (row0 >= nc * 2 * E) break;
        const int c = row0 / (2 * E);
        float out[RPW];
        if constexpr (mv::F32Act<F>::value) mv::tile_dotf<F, CTRL_R, RPW>(f, t[gi], actf[c], out);
        else mv::tile_dot<F, CTRL_R, RPW>(f, t[gi], mv::Act<CTRL_R>{act[c]}, out);
        const int ch0 = (row0 % (2 * E)) / 2;
#pragma unroll
        for (int j = 0; j < RPW / 2; ++j) {
            if (lane == j) {
                const int cc = c0 + c, i = ch0 + j;
                const float x = s.in4[cc * E + i], m = s.msg[cc * E + i];
                s.ctl[cc * E + i] = x - tanhf(out[2 * j + 1]) * x + tanhf(out[2 * j]) * m;
            }
        }
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(s.ticket + 2, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    static_assert(NW * 32 == GT, "last block runs the GT-thread glue helpers");
    __shared__ float sh[25 * 3];
    const float* ws[3] = {w0, w1, w2};
    float x[3][3], ss[3] = {0.f, 0.f, 0.f};
    for (int j = 0; j < nc; ++j) {
#pragma unroll
        for (int k = 0; k < 3; ++k) { x[j][k] = __ldcg(s.ctl + (c0 + j) * E + threadIdx.x + GT * k); ss[j] += x[j][k] * x[j][k]; }
    }
    bsum<3>(ss, sh);  // all controllers in one block reduction
    for (int j = 0; j < nc; ++j) {
        const float r = rsqrtf(ss[j] / E + EPS);
        float y[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) y[k] = x[j][k] * r * ws[j][threadIdx.x + GT * k];
        if (c0 == 3) { store3(s.xf, y); q8_store3(s.actX, y); }
        else q8_store3(s.actA + j * ACT_E, y);
    }
    if (threadIdx.x == 0) s.ticket[2] = 0;
}

// experts gate_up (Q4_K), 8 selected experts, SiTU epilogue. A block of 16 warps produces 32 consecutive
// activations (one q8_1 group) and writes them quantized: actD[slot] = q8_1 of the down input (FF).
constexpr int ACT_D = FF + FF / 8;
constexpr int GU_NW = 16;
template <class F, int MINB = 1>
__global__ void __launch_bounds__(GU_NW * 32, MINB) k_exp_gu(F f, const int8_t* a, const int* ids, int8_t* actD, const float* es) {
    constexpr int RPW = 4;
    static_assert(mv::rpw_for(F::CPR) == 4, "gate_up rows are [g g u u] per warp");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * GU_NW + warp;
    const int ex = ids[blockIdx.y];
    const long row0 = (long) ex * 2 * FF + wg * RPW;
    float out[RPW];
    mv::warp_rows<F, E, RPW>(f, row0, mv::Act<E>{a}, out);
    __shared__ float v[32];
    if (lane < 2) {
        const float sc = es ? es[ex] : 1.f;
        const float g = sc * (lane ? out[1] : out[0]), u = sc * (lane ? out[3] : out[2]);
        v[2 * warp + lane] = SITU_B * tanhf(g / SITU_B) / (1.f + __expf(-g)) * SITU_LB * tanhf(u / SITU_LB);
    }
    __syncthreads();
    if (warp == 0) {
        const float x = v[lane];
        const float amax = warp_max(fabsf(x));
        const float d = amax / 127.f;
        const int q = amax == 0.f ? 0 : (int) roundf(x / d);
        const float sum = warp_sum((float) q);
        int8_t* dst = actD + blockIdx.y * ACT_D;
        dst[blockIdx.x * 32 + lane] = (int8_t) q;
        if (lane == 0) reinterpret_cast<half2*>(dst + FF)[blockIdx.x] = __floats2half2_rn(d, d * sum);
    }
}

// experts down (Q5_0): activation actD[slot] (q8_1); out dn[slot][E]
template <class F, int NW>
__global__ void __launch_bounds__(NW * 32) k_exp_dn(F f, const int* ids, const int8_t* actD, float* dn, const float* es) {
    constexpr int RPW = 8;
    static_assert(mv::rpw_for(F::CPR) == 8, "down: 8 rows per warp");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * NW + warp;
    if (wg * RPW >= E) return;
    const int ex = ids[blockIdx.y];
    const long row0 = (long) ex * E + wg * RPW;
    float out[RPW];
    mv::warp_rows<F, FF, RPW>(f, row0, mv::Act<FF>{actD + blockIdx.y * ACT_D}, out);
    const float sc = es ? es[ex] : 1.f;
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i) dn[blockIdx.y * E + wg * RPW + i] = sc * out[i];
}

// router: 128 x 2304 F32, sigmoid; the last block picks top-8 (by prob + bias) and normalizes weights.
// 3 warps per row (768 columns each), 2 rows per block of 6 warps.
constexpr int ROUTER_BLOCKS = NEXP / 2;
__global__ void __launch_bounds__(192) k_router(const float* __restrict__ W, const float* __restrict__ bias, Scr s, int slot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 2 + warp / 3, part = warp % 3;
    const float4* w = reinterpret_cast<const float4*>(W + (size_t) row * E + part * 768);
    const float4* x = reinterpret_cast<const float4*>(s.xf + part * 768);
    float4 wv[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) wv[i] = __ldg(w + lane + 32 * i);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        const float4 xv = x[lane + 32 * i];
        a += wv[i].x * xv.x + wv[i].y * xv.y + wv[i].z * xv.z + wv[i].w * xv.w;
    }
    a = warp_sum(a);
    __shared__ float pr[6];
    if (lane == 0) pr[warp] = a;
    __syncthreads();
    if (threadIdx.x < 2) {
        const float z = pr[threadIdx.x * 3] + pr[threadIdx.x * 3 + 1] + pr[threadIdx.x * 3 + 2];
        s.probs[blockIdx.x * 2 + threadIdx.x] = 1.f / (1.f + __expf(-z));
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(s.ticket, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (!last || warp) return;
    __threadfence();
    float p[4], sel[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { p[j] = __ldcg(s.probs + lane * 4 + j); sel[j] = p[j] + bias[lane * 4 + j]; }
    int ids[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY; int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (sel[j] > bv) { bv = sel[j]; bi = lane * 4 + j; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        ids[k] = bi;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (lane * 4 + j == bi) sel[j] = -INFINITY;
    }
    if (s.forced) {
#pragma unroll
        for (int k = 0; k < TOPK; ++k) ids[k] = s.forced[slot * TOPK + k];
    }
    if (lane == 0) {
        float w8[TOPK], sum = 0.f;
        for (int k = 0; k < TOPK; ++k) { w8[k] = __ldcg(s.probs + ids[k]); sum += w8[k]; }
        for (int k = 0; k < TOPK; ++k) { s.ids[k] = ids[k]; s.wts[k] = w8[k] / (sum + 1e-20f) * W_SCALE; }
        *s.ticket = 0;
    }
}

// ------------------------------------------------------------------------------------------ attention
struct AttnL {
    half *K, *V;      // cache of this slot: [cap][KVD]
    const float* table;  // [(EXT+1)][16], row EXT zero
    const float* q_clip; const float* rel_clip; const float* k_conv; const float* v_conv;
    int swa, slot, kconv, vconv, v_off;  // cat offsets
};

// Decode attention, fused with the projection epilogue. Block = (kv head, split), 4 warps.
// Prologue (every block): warps 0-2 build query head kvh*3+w (clip, tau, 1/sqrt(d)) and its R row and sink;
// warp 3 builds the current K (short conv + dynamic taps, clip) and V (short conv, rms) of this kv head.
// Split 0 also writes K/V to the cache and the conv inputs to the ring. Cached keys [first, pos) are
// split across blocks; split 0 warp 0 adds the current key from shared memory.
// bias(i, j) = R_i . table[min(i - j, EXT)] - sink_i; zero sink logit in the final merge.
__global__ void __launch_bounds__(128) k_attn(Scr s, AttnL a) {
    const int kvh = blockIdx.x, sp = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = *s.pos;
    __shared__ __align__(16) float sq[3][HD], skc[HD], svc[HD];
    __shared__ float sr[3][NREL], ssk[3];
    const float scale = rsqrtf((float) HD);
    if (warp < 3) {
        const float tau = a.swa ? 1.f : 1.f + LOG_ALPHA * logf(fmaxf(1.f, (pos + 1.f) / LOG_FLOOR));
        const int h = kvh * 3 + warp;
        float4 q = reinterpret_cast<const float4*>(s.proj + CAT_Q + h * HD)[lane];
        const float4 cs = reinterpret_cast<const float4*>(a.q_clip + h * HD)[lane];
        q.x *= cs.x; q.y *= cs.y; q.z *= cs.z; q.w *= cs.w;
        const float n = sqrtf(warp_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w));
        const float f = QK_CLIP / fmaxf(n, QK_CLIP) * tau * scale;
        q.x *= f; q.y *= f; q.z *= f; q.w *= f;
        reinterpret_cast<float4*>(sq[warp])[lane] = q;
        float r = lane < NREL ? s.proj[CAT_R + h * NREL + lane] * a.rel_clip[h * NREL + lane] : 0.f;
        const float rn = sqrtf(warp_sum(r * r));
        r = r * (REL_CLIP / fmaxf(rn, REL_CLIP)) * tau;
        if (lane < NREL) sr[warp][lane] = r;
        if (lane == 0) ssk[warp] = s.proj[CAT_S + h];
    } else {
        const int kslot = a.swa ? pos % SWA_RING : pos;
        float* st = s.conv + (size_t) a.slot * CONV_RING * C_TOT;
        const bool wr = sp == 0;
#pragma unroll
        for (int isv = 0; isv < 2; ++isv) {
            const int base = isv ? a.v_off : CAT_K;
            const float* w4 = isv ? a.v_conv : a.k_conv;
            float* sst = st + (isv ? KVD : 0);
            float dyn[4] = {0.f, 0.f, 0.f, 0.f};
            if (!a.swa) {
                const int dp = isv ? a.vconv : a.kconv;
#pragma unroll
                for (int l = 0; l < 4; ++l) dyn[l] = s.proj[dp + kvh * 4 + l];
            }
            float v[4], ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = kvh * HD + lane * 4 + i;
                const float x = s.proj[base + c];
                float win[4];
                float o = conv_step(x, w4, sst, c, win, pos, wr);
                if (!a.swa) o += win[0] * dyn[0] + win[1] * dyn[1] + win[2] * dyn[2] + win[3] * dyn[3];
                v[i] = (x + o) * (a.swa ? rsqrtf(5.f) : (1.f / 3.f));
                ss += v[i] * v[i];
            }
            ss = warp_sum(ss);
            const float f = isv ? rsqrtf(ss / HD + EPS) : QK_CLIP / fmaxf(sqrtf(ss), QK_CLIP);
            // the cache holds F16; use the F16-rounded value for the current key too (as a later read would)
            const half2 h01 = __floats2half2_rn(v[0] * f, v[1] * f), h23 = __floats2half2_rn(v[2] * f, v[3] * f);
            float* dsm = isv ? svc : skc;
            const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
            dsm[lane * 4 + 0] = f01.x; dsm[lane * 4 + 1] = f01.y; dsm[lane * 4 + 2] = f23.x; dsm[lane * 4 + 3] = f23.y;
            if (wr) {
                half2* dst = reinterpret_cast<half2*>((isv ? a.V : a.K) + (size_t) kslot * KVD + kvh * HD + lane * 4);
                dst[0] = h01; dst[1] = h23;
            }
        }
    }
    __syncthreads();
    const int first = a.swa ? max(0, pos - (NSWA - 1)) : 0;
    const int n = pos - first;  // cached keys
    const int chunk = (n + NSPLIT - 1) / NSPLIT;
    const int j0 = first + sp * chunk, j1 = min(j0 + chunk, pos);
    float q[3][4], R[3], sink[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const float4 qv = reinterpret_cast<const float4*>(sq[h])[lane];
        q[h][0] = qv.x; q[h][1] = qv.y; q[h][2] = qv.z; q[h][3] = qv.w;
        R[h] = lane < NREL ? sr[h][lane] : 0.f;
        sink[h] = ssk[h];
    }
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0.f, 0.f, 0.f}, acc[3][4] = {};
    auto visit_key = [&](float2 k01, float2 k23, float2 v01, float2 v23, int dist) {
        const float t = lane < NREL ? a.table[dist * NREL + lane] : 0.f;
        float sc[3];
#pragma unroll
        for (int h = 0; h < 3; ++h)
            sc[h] = warp_sum(q[h][0] * k01.x + q[h][1] * k01.y + q[h][2] * k23.x + q[h][3] * k23.y + R[h] * t) - sink[h];
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            const float mn = fmaxf(m[h], sc[h]);
            const float corr = __expf(m[h] - mn), p = __expf(sc[h] - mn);
            l[h] = l[h] * corr + p;
            acc[h][0] = acc[h][0] * corr + p * v01.x; acc[h][1] = acc[h][1] * corr + p * v01.y;
            acc[h][2] = acc[h][2] * corr + p * v23.x; acc[h][3] = acc[h][3] * corr + p * v23.y;
            m[h] = mn;
        }
    };
    if (sp == 0 && warp == 0) {
        const float4 kv = reinterpret_cast<const float4*>(skc)[lane], vv = reinterpret_cast<const float4*>(svc)[lane];
        visit_key(make_float2(kv.x, kv.y), make_float2(kv.z, kv.w), make_float2(vv.x, vv.y), make_float2(vv.z, vv.w), 0);
    }
    for (int j = j0 + warp; j < j1; j += 4) {
        const int slot = a.swa ? j % SWA_RING : j;
        const half2* kp = reinterpret_cast<const half2*>(a.K + (size_t) slot * KVD + kvh * HD + lane * 4);
        const half2* vp = reinterpret_cast<const half2*>(a.V + (size_t) slot * KVD + kvh * HD + lane * 4);
        visit_key(__half22float2(kp[0]), __half22float2(kp[1]), __half22float2(vp[0]), __half22float2(vp[1]), min(pos - j, EXT));
    }
    __shared__ float sm[4][3], sl[4][3], sa[4][3][HD];
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < 3; ++h) { sm[warp][h] = m[h]; sl[warp][h] = l[h]; }
    }
#pragma unroll
    for (int h = 0; h < 3; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) sa[warp][h][lane * 4 + i] = acc[h][i];
    }
    __syncthreads();
    const int d = threadIdx.x;
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, sm[w][h]);
        float L = 0.f, A = 0.f;
        if (M > -INFINITY) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float f = sm[w][h] > -INFINITY ? __expf(sm[w][h] - M) : 0.f;
                L += sl[w][h] * f; A += sa[w][h][d] * f;
            }
        }
        float* out = s.part + ((size_t) sp * H + kvh * 3 + h) * PART;
        if (d == 0) { out[0] = M; out[1] = L; }
        out[2 + d] = A;
    }
    // the last split of this kv head merges all splits with the zero sink, applies sigmoid(gate) and
    // quantizes its 3 heads for the o-projection (q8_1 groups never cross heads)
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(s.ticket + 4 + kvh, 1) == NSPLIT - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const int hh = kvh * 3 + h, i = hh * HD + d;
        float M = 0.f;  // zero sink logit
        float mp[NSPLIT];
#pragma unroll
        for (int p = 0; p < NSPLIT; ++p) { mp[p] = __ldcg(s.part + ((size_t) p * H + hh) * PART); M = fmaxf(M, mp[p]); }
        float L = __expf(-M), A = 0.f;
#pragma unroll
        for (int p = 0; p < NSPLIT; ++p) {
            if (mp[p] > -INFINITY) {
                const float* pp = s.part + ((size_t) p * H + hh) * PART;
                const float f = __expf(mp[p] - M);
                L += __ldcg(pp + 1) * f; A += __ldcg(pp + 2 + d) * f;
            }
        }
        const float g = s.proj[CAT_G + i];
        const float o = A / L / (1.f + __expf(-g));
        const float amax = warp_max(fabsf(o));
        const float dq = amax / 127.f;
        const int q = amax == 0.f ? 0 : (int) roundf(o / dq);
        const float sum = warp_sum((float) q);
        s.actO[i] = (int8_t) q;
        if (lane == 0) reinterpret_cast<half2*>(s.actO + QD)[i / 32] = __floats2half2_rn(dq, dq * sum);
    }
    if (threadIdx.x == 0) s.ticket[4 + kvh] = 0;
}

// ------------------------------------------------------------------------------------------ glue C
struct GlueC {
    const float* post_conv_w; int slot; int push;
    int nblk; const float* blk[4];
    const float* query; const float* ffn_norm; int looped;
};

__global__ void __launch_bounds__(GT) k_glue_c(Scr s, GlueC g) {
    __shared__ float sh[25 * 5];
    float c[3];
    float* st = s.conv + (size_t) g.slot * CONV_RING * C_TOT + 2 * KVD;
    const int pos = *s.pos;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = threadIdx.x + GT * k;
        const float x = s.oout[i];
        float win[4];
        const float o = conv_step(x, g.post_conv_w, st, i, win, pos);
        const float att = (x + o) * rsqrtf(5.f);
        c[k] = g.push ? att : s.inpsa[i] + att;
    }
    store3(s.ffn_inp, c);
    float cn[3] = {c[0], c[1], c[2]};
    rms3(cn, sh);
    float xm[1][3];
    depth_mix<1>(g.blk, g.nblk, cn, g.query, xm, sh);
    if (g.looped) {
        store3(s.in4 + 3 * E, xm[0]);
        float x[3] = {xm[0][0], xm[0][1], xm[0][2]}, mm[3];
        load3(mm, s.msg + 3 * E);
        rms3(x, sh); rms3(mm, sh);
        int8_t* a = s.actC + 3 * ACT_C;
#pragma unroll
        for (int k = 0; k < 3; ++k) { q8_store(a, 2 * E, k, x[k]); q8_store(a, 2 * E, k + 3, mm[k]); }
        float* cf = s.ctlf + 3 * 2 * E + threadIdx.x;
#pragma unroll
        for (int k = 0; k < 3; ++k) { cf[GT * k] = x[k]; cf[GT * (k + 3)] = mm[k]; }
    } else {
        float x[3] = {xm[0][0], xm[0][1], xm[0][2]};
        rms3(x, sh, g.ffn_norm);
        store3(s.xf, x);
        q8_store3(s.actX, x);
    }
}

__global__ void __launch_bounds__(GT) k_glue_c2(Scr s, const float* ffn_norm) {
    __shared__ float sh[25];
    float x[3]; load3(x, s.ctl + 3 * E);
    rms3(x, sh, ffn_norm);
    store3(s.xf, x);
    q8_store3(s.actX, x);
}

// ------------------------------------------------------------------------------------------ output
struct GlueF {
    const float* prev_conv_w; int prev_slot;
    const float* blk[4]; const float* query; const float* norm;
};
__global__ void __launch_bounds__(GT) k_glue_final(Scr s, GlueF g) {
    __shared__ float sh[25 * 5];
    finish_ffn(s, g.prev_conv_w, g.prev_slot);
    __syncthreads();
    float c[3]; load3(c, s.cur);
    rms3(c, sh);
    float x[1][3];
    depth_mix<1>(g.blk, 4, c, g.query, x, sh);
    float y[3] = {x[0][0], x[0][1], x[0][2]};
    rms3(y, sh, g.norm);
    store3(s.resnorm, y);
    q8_store3(s.actH, y);
}

// L2 prefetch of up to 3 address ranges (fire-and-forget, 128 B lines); runs on a parallel graph branch
// while a single-block glue kernel works, so the next matvec finds its first rows in L2.
constexpr int PF_N = 24;
struct Pf { const char* p[PF_N]; unsigned n[PF_N]; };
__global__ void __launch_bounds__(512) k_prefetch(Pf a) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x, nth = gridDim.x * blockDim.x;
    for (int r = 0; r < PF_N; ++r)
        for (unsigned off = tid * 128u; off < a.n[r]; off += nth * 128u)
            asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a.p[r] + off));
}

// greedy argmax over VOCAB; last block writes pred/tok and advances pos
constexpr int AM_BLOCKS = 64;
__global__ void __launch_bounds__(256) k_argmax(Scr s, int advance) {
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
    *s.pred = id; *s.tok = id;
    if (advance) *s.pos += 1;
    s.ticket[1] = 0;
}

}  // namespace ink
