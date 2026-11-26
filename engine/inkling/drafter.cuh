// drafter.cuh — DSpark drafter kernels (publisher's Inkling-2-Mini MTP head, GGUF dspark-*.gguf, arch "dflash").
//
// Model (llama.cpp src/models/dflash.cpp + dspark.cpp, verified against conversion/inkling2.py):
// - context: target features of every committed position = inputs of visits 5, 23, 41 and the final norm output;
//   per drafter layer l: m = rms(sum_t ctx_mix[l][t] * f_t) * ctx_norm[l]; K = k_ctx_norm(Wk_ctx m) roped at the
//   position, V = Wv_ctx m, into the drafter KV cache. f_rnn (Markov context) = rms(sum_t markov_mix[t] f_t) *
//   markov_ctx_norm of the last committed position.
// - block of 8 rows at positions pos0..pos0+7: row 0 = rms(tok_embd[anchor]) * tok_norm (anchor = last committed
//   token, not yet in the target), rows 1..7 = mask embedding. 3 layers: RMS pre-norm attention (q/k head norms,
//   NeoX RoPE base 1e6, non-causal over the context keys plus the 8 block keys; layers 0 and 2 see the 1024 context
//   positions before the anchor) and a SwiGLU FFN. Output norm -> hidden h_i.
// - Markov head (rnn_hidden), position i = 1..k drafts token pos0 + i:
//   base_i = target head(h_i) (raw); joint = [state, w1[prev], h_i, f_rnn] -> joint_proj (+b) = [gate | cand | mk];
//   state = cand' + sigmoid(gate) * (state - cand'), cand' = tanh(cand); bias = w2 . tanh(mk) + w2_b;
//   logits_i = 30 tanh((base_i + bias) / 30); draft_i = argmax (greedy) or a draw from softmax(top64 / T); prev = draft_i.
//   Here the bias is evaluated only on the top NC candidates of base_i (the w2 rows of the whole vocabulary are
//   102 MB per step); that changes which tokens are proposed, never the verified output.
#pragma once
#include "ink_kernels.cuh"
#include "ink_verify.cuh"
#include "../core/gguf.h"
#include <type_traits>

namespace ink {
namespace ds {

constexpr int B = 8, KMAX = 7, NL = 3, DH = 24, DKV = 8, DHD = 128, DQ = 3072, DKVD = 1024, DFF = 9216;
constexpr int QKV_ROWS = DQ + 2 * DKVD, CTX_ROWS = 2 * DKVD;
constexpr int RANK = 256, NJ = 3 * RANK, JIN = 2 * RANK + 2 * E;
constexpr int NC = 4096, NCMAX = 8192;
constexpr int SWA_W = 1024;
constexpr int NSPL = 8;          // context key splits in the block attention
constexpr int ACT_DQ = DQ + DQ / 8, ACT_FF = DFF + DFF / 8;
constexpr float DEPS = 1e-6f;

// per-row arena of the block forward (row stride rs bytes)
struct BRow {
    float* x;       // [E] residual
    int8_t* act;    // [ACT_E] q8_1 of the normed layer input
    float* qkv;     // [QKV_ROWS]
    float* q;       // [DQ] normed, roped queries
    int8_t* aact;   // [ACT_DQ] q8_1 attention output
    float* o;       // [E] o-proj / down out
    float* gu;      // [2 DFF]
    int8_t* fact;   // [ACT_FF]
    float* hid;     // [E] final norm out
    int8_t* hact;   // [ACT_E]
};
template <class T> __device__ __forceinline__ T* rp(T* p, int r, long rs) { return (T*) ((char*) p + (long) r * rs); }

struct DLayer {
    const float *attn_norm, *q_norm, *k_norm, *ffn_norm, *k_ctx_norm, *ctx_mix, *ctx_norm;
    const int8_t* qkv_c; const half* qkv_s;     // [QKV_ROWS][E]
    const int8_t* o_c; const half* o_s;         // [E][DQ]
    const int8_t* gu_c; const half* gu_s;       // [2 DFF][E] gate rows then up rows
    const int8_t* dn_c; const half* dn_s;       // [E][DFF]
    half *K, *V;                                // context cache [cap][DKVD]
};


// drafter head: a 4-bit copy of the target head (symmetric, 32-value blocks, half scale: value = d * (q - 8)), code
// byte j of a chunk = value j | value j+16 << 4. Requantized from the target head at load; drafting only.
__host__ __device__ __forceinline__ long q8i_addr(long row, int K, int kb, int b) { return row * K + (long) (kb >> 1) * 64 + (b >> 3) * 16 + (kb & 1) * 8 + (b & 7); }
__host__ __device__ __forceinline__ long q4i_addr(long row, int K, int kb, int j) { return row * (K / 2) + (long) (kb >> 2) * 64 + (j >> 2) * 16 + (kb & 3) * 4 + (j & 3); }
// rows of the target head -> FQ40 (one warp per (row, chunk)); src deq: 32 floats of chunk kc of row
template <class F>
__global__ void k_ds_q40(F f, int rows, uint8_t* qs, half* d) {
    const long w = (blockIdx.x * (long) blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= (long) rows * (E / 32)) return;
    const long row = w / (E / 32); const int kc = (int) (w % (E / 32));
    float x;
    {
        if constexpr (std::is_same<F, mv::FQ8<E>>::value) {
            const int8_t c = f.codes[row * E + kc * 32 + lane];
            x = __half2float(f.scales[row * (E / 32) + kc]) * (float) c;
        } else {
            typename F::R r; f.template load<false>(row, kc, r);
            float v[32]; F::deq32(r, kc, v);
            x = 0.f;
#pragma unroll
            for (int j = 0; j < 32; ++j) if (j == lane) x = v[j];
        }
    }
    // llama.cpp quantize_row_q4_0: d = max / -8 (max = the value of largest magnitude), q = round(x / d + 8.5) clamp 15
    float amax = fabsf(x), mx = x;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, amax, o), om = __shfl_xor_sync(0xffffffffu, mx, o);
        if (oa > amax) { amax = oa; mx = om; }
    }
    const float dd = mx / -8.f, id = dd != 0.f ? 1.f / dd : 0.f;
    const int q = min(15, (int) (x * id + 8.5f));
    const int qo = __shfl_down_sync(0xffffffffu, q, 16);
    if (lane < 16) qs[q4i_addr(row, E, kc, lane)] = (uint8_t) (q | (qo << 4));
    if (lane == 0) d[row * (E / 32) + kc] = __float2half(dd);
}



// ------------------------------------------------------------------------------------------ int8 tensor-core matvec
// Drafter matvecs (proposals only, no bit-identity requirement): Y[n][m] = W[m] . A[n] for up to 8 q8_1 activation
// rows on mma.m16n8k32.s8 (M = 16 weight rows, N = 8 activation rows, K = one 32-value quant block; per block the
// int32 result is scaled by d_w[m] * d_a[n] and accumulated in f32). One warp per 16 rows, 4 warps per block, the
// K blocks split over gridDim.y (partials y0 + split * ys, summed by the consumer in split order).
// Weight layouts (built at load), so that one 16-byte load gives a thread its fragment data of several blocks:
//   WF 0 (Q8_0i): row-major, per pair of blocks 64 bytes = 4 x 16 B, part t = (block 0 bytes 8t..8t+7, block 1 bytes
//                 8t..8t+7); the MMA k order inside a block is permuted the same way on the activation side.
//   WF 1 (Q4i):   per quad of blocks 64 bytes = 4 x 16 B, part t = code bytes 4t..4t+3 of blocks 0..3 (byte j = value j
//                 | value j+16 << 4, value = d * (q - 8)).
// Scales: half [row][K/32].
__device__ __forceinline__ void mma_s8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int WF, int K>
__global__ void __launch_bounds__(128) k_ds_mma(const void* __restrict__ wq, const half* __restrict__ wd, int M, const int8_t* __restrict__ a0, long ars,
                                               int nr, float* __restrict__ y0, long yrs, long ys) {
    constexpr int KB = K / 32, G = WF == 0 ? 2 : 4;  // blocks per 16-byte load
    const int warp = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int m0 = warp * 16;
    if (m0 >= M) return;
    const int g = lane >> 2, tg = lane & 3;
    const int ngr = KB / G, per = (ngr + gridDim.y - 1) / gridDim.y;
    const int q0 = blockIdx.y * per, q1 = min(ngr, q0 + per);
    const int8_t* an = a0 + (long) (g < nr ? g : 0) * ars;
    const half2* d0 = reinterpret_cast<const half2*>(a0 + (long) (2 * tg < nr ? 2 * tg : 0) * ars + K);
    const half2* d1 = reinterpret_cast<const half2*>(a0 + (long) (2 * tg + 1 < nr ? 2 * tg + 1 : 0) * ars + K);
    const long r0 = m0 + g, r1 = m0 + g + 8;
    const int4* w0 = reinterpret_cast<const int4*>((const int8_t*) wq + (WF == 0 ? r0 * K : r0 * (K / 2))) + tg;
    const int4* w1 = reinterpret_cast<const int4*>((const int8_t*) wq + (WF == 0 ? r1 * K : r1 * (K / 2))) + tg;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
    for (int q = q0; q < q1; ++q) {
        const int4 x0 = mv::ldg_stream(w0 + q * 4), x1 = mv::ldg_stream(w1 + q * 4);
        const int u0[4] = {x0.x, x0.y, x0.z, x0.w}, u1[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int kb = q * G + h;
            unsigned a[4], b0, b1;
            if (WF == 0) {
                a[0] = u0[2 * h]; a[2] = u0[2 * h + 1]; a[1] = u1[2 * h]; a[3] = u1[2 * h + 1];
                const uint2 bb = *reinterpret_cast<const uint2*>(an + kb * 32 + 8 * tg);
                b0 = bb.x; b1 = bb.y;
            } else {
                a[0] = __vsub4((unsigned) u0[h] & 0x0F0F0F0Fu, 0x08080808u); a[2] = __vsub4(((unsigned) u0[h] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                a[1] = __vsub4((unsigned) u1[h] & 0x0F0F0F0Fu, 0x08080808u); a[3] = __vsub4(((unsigned) u1[h] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                b0 = *reinterpret_cast<const unsigned*>(an + kb * 32 + 4 * tg);
                b1 = *reinterpret_cast<const unsigned*>(an + kb * 32 + 16 + 4 * tg);
            }
            int c[4] = {0, 0, 0, 0};
            mma_s8(c, a, b0, b1);
            const float dw0 = __half2float(__ldg(wd + r0 * KB + kb)), dw1 = __half2float(__ldg(wd + r1 * KB + kb));
            const float da0 = __low2float(d0[kb]), da1 = __low2float(d1[kb]);
            acc[0] += (float) c[0] * dw0 * da0; acc[1] += (float) c[1] * dw0 * da1;
            acc[2] += (float) c[2] * dw1 * da0; acc[3] += (float) c[3] * dw1 * da1;
        }
    }
    float* y = y0 + blockIdx.y * ys;
    if (2 * tg < nr) { y[(long) (2 * tg) * yrs + r0] = acc[0]; y[(long) (2 * tg) * yrs + r1] = acc[2]; }
    if (2 * tg + 1 < nr) { y[(long) (2 * tg + 1) * yrs + r0] = acc[1]; y[(long) (2 * tg + 1) * yrs + r1] = acc[3]; }
}
// dst[n][m] = sum over splits s (in order) of part[s][n][m]; grid (.., rows)
__global__ void k_ds_sum(const float* part, long prs, long ps, int S, int M, float* dst, long drs) {
    const int n = blockIdx.y;
    for (int m = blockIdx.x * blockDim.x + threadIdx.x; m < M; m += gridDim.x * blockDim.x) {
        float v = part[(long) n * prs + m];
        for (int s = 1; s < S; ++s) v += part[s * ps + (long) n * prs + m];
        dst[(long) n * drs + m] = v;
    }
}

// ------------------------------------------------------------------------------------------ helpers
__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float((unsigned) u << 16); }

// NeoX RoPE of a head held as dims (l, l+32, l+64, l+96) in lane l: pairs (l, l+64), (l+32, l+96)
__device__ __forceinline__ void rope4(float (&v)[4], int lane, int pos) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int d = lane + 32 * p;  // 0..63
        const float th = (float) pos * exp2f(-(float) d / 64.f * 19.931568569324174f);  // base^(-d/64), log2(1e6)
        float sn, cs; sincosf(th, &sn, &cs);
        const float a = v[p], b = v[p + 2];
        v[p] = a * cs - b * sn; v[p + 2] = a * sn + b * cs;
    }
}
// rms over the 4 x 32 lane values of a head, times w[dim]
__device__ __forceinline__ void head_norm(float (&v)[4], int lane, const float* w) {
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    ss = warp_sum(ss);
    const float r = rsqrtf(ss / DHD + DEPS);
#pragma unroll
    for (int p = 0; p < 4; ++p) v[p] *= r * (w ? w[lane + 32 * p] : 1.f);
}

// ------------------------------------------------------------------------------------------ context injection
// rows i < n at positions base + i: per layer the q8_1 of rms(mix) * ctx_norm into act[l] (row stride rs);
// the Markov mix of the last row into frnn
struct InjP {
    const float* feat; int base, n;
    const float* mix[NL]; const float* norm[NL]; const float* mmix; const float* mnorm;
    int8_t* act; long rs; float* frnn;
};
__global__ void __launch_bounds__(GT) k_ds_mix(InjP P) {
    __shared__ float sh[25];
    const int i = blockIdx.x;
    const float* f = P.feat + (size_t) ((P.base + i) % vr::NRING) * vr::NTAP * E;
    float t[vr::NTAP][3];
#pragma unroll
    for (int a = 0; a < vr::NTAP; ++a) load3(t[a], f + a * E);
    int8_t* act = rp(P.act, i, P.rs);
    for (int l = 0; l <= NL; ++l) {
        if (l == NL && i != P.n - 1) break;
        const float* w = l < NL ? P.mix[l] : P.mmix;
        float m[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) m[k] = w[0] * t[0][k] + w[1] * t[1][k] + w[2] * t[2][k] + w[3] * t[3][k];
        rms3(m, sh, l < NL ? P.norm[l] : P.mnorm);
        if (l < NL) q8_store3(act + l * ACT_E, m);
        else store3(P.frnn, m);
    }
}
// K (head norm, RoPE) / V of the context rows -> cache. grid (n, NL), 16 warps: 8 K heads then 8 V heads
struct CtxP { const float* kv; long rs; int base; half* K[NL]; half* V[NL]; const float* kn[NL]; };
__global__ void __launch_bounds__(512) k_ds_ctx_store(CtxP P) {
    const int i = blockIdx.x, l = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = P.base + i;
    const float* y = rp(P.kv, i, P.rs) + l * CTX_ROWS;
    const bool isv = warp >= DKV;
    const int h = isv ? warp - DKV : warp;
    float v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = y[(isv ? DKVD : 0) + h * DHD + lane + 32 * p];
    if (!isv) { head_norm(v, lane, P.kn[l]); rope4(v, lane, pos); }
    half* dst = (isv ? P.V[l] : P.K[l]) + (size_t) pos * DKVD + h * DHD;
#pragma unroll
    for (int p = 0; p < 4; ++p) dst[lane + 32 * p] = __float2half(v[p]);
}

// ------------------------------------------------------------------------------------------ block forward
struct BP {
    BRow r; long rs;
    const int* anchor; const int* pos0;
    const uint8_t* tok_embd; const float* tok_norm; const uint16_t* mask;  // mask [7][E] bf16
    const float* norm;       // norm applied to produce act (first layer's attn_norm)
};
// x = block input; act = q8(rms(x) * norm)
__global__ void __launch_bounds__(GT) k_ds_embed(BP P) {
    __shared__ float sh[25];
    const int r = blockIdx.x;
    float c[3];
    if (r == 0) {
        const uint8_t* row = P.tok_embd + (size_t) *P.anchor * (E / 32) * 34;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = threadIdx.x + GT * k;
            const uint8_t* b = row + (i / 32) * 34;
            c[k] = __half2float(*reinterpret_cast<const half*>(b)) * (float) (int8_t) b[2 + i % 32];
        }
        rms3(c, sh, P.tok_norm);
    } else {
#pragma unroll
        for (int k = 0; k < 3; ++k) c[k] = bf16f(P.mask[(size_t) (r - 1) * E + threadIdx.x + GT * k]);
    }
    store3(rp(P.r.x, r, P.rs), c);
    rms3(c, sh, P.norm);
    q8_store3(rp(P.r.act, r, P.rs), c);
}
// x += delta; act = q8(rms(x) * norm); hid = that normed value if out_hid
__global__ void __launch_bounds__(GT) k_ds_resid(BP P, const float* delta_row0, int out_hid) {
    __shared__ float sh[25];
    const int r = blockIdx.x;
    float c[3], d[3];
    float* x = rp(P.r.x, r, P.rs);
    load3(c, x); load3(d, rp(delta_row0, r, P.rs));
#pragma unroll
    for (int k = 0; k < 3; ++k) c[k] += d[k];
    store3(x, c);
    rms3(c, sh, P.norm);
    if (out_hid) { store3(rp(P.r.hid, r, P.rs), c); q8_store3(rp(P.r.hact, r, P.rs), c); }
    else q8_store3(rp(P.r.act, r, P.rs), c);
}
// q/k head norms + RoPE; block K/V (f16) into bk/bv [B][DKVD]. grid B, 32 warps: 24 q heads, 8 k heads (+ v)
__global__ void __launch_bounds__(1024) k_ds_qk(BP P, const float* qn, const float* kn, half* bk, half* bv) {
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = *P.pos0 + r;
    const float* y = rp(P.r.qkv, r, P.rs);
    float v[4];
    if (warp < DH) {
#pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = y[warp * DHD + lane + 32 * p];
        head_norm(v, lane, qn); rope4(v, lane, pos);
        float* q = rp(P.r.q, r, P.rs) + warp * DHD;
#pragma unroll
        for (int p = 0; p < 4; ++p) q[lane + 32 * p] = v[p];
    } else {
        const int h = warp - DH;
#pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = y[DQ + h * DHD + lane + 32 * p];
        head_norm(v, lane, kn); rope4(v, lane, pos);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            bk[(size_t) r * DKVD + h * DHD + lane + 32 * p] = __float2half(v[p]);
            bv[(size_t) r * DKVD + h * DHD + lane + 32 * p] = __float2half(y[DQ + DKVD + h * DHD + lane + 32 * p]);
        }
    }
}
// attention: grid (DKV, NSPL), 8 warps = 8 rows, each warp its row's 3 heads of the group. Keys: context
// [lo, pos0) split NSPL ways, plus the 8 block keys in split 0. Partials -> part[sp][r][h][2 + DHD]
constexpr int DPART = 2 + DHD;
__global__ void __launch_bounds__(256) k_ds_attn(BP P, const half* K, const half* V, const half* bk, const half* bv, int swa, float* part) {
    const int kvh = blockIdx.x, sp = blockIdx.y, r = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = *P.pos0;
    const int lo = swa ? max(0, pos0 - SWA_W) : 0;
    const int n = pos0 - lo, chunk = (n + NSPL - 1) / NSPL;
    const int j0 = lo + sp * chunk, j1 = min(j0 + chunk, pos0);
    const float scale = rsqrtf((float) DHD);
    float q[3][4];
    const float* qr = rp(P.r.q, r, P.rs);
#pragma unroll
    for (int h = 0; h < 3; ++h)
#pragma unroll
        for (int p = 0; p < 4; ++p) q[h][p] = qr[(kvh * 3 + h) * DHD + lane + 32 * p] * scale;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0.f, 0.f, 0.f}, acc[3][4] = {};
    auto visit = [&](const half* kp, const half* vp) {
        float k[4], v[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) { k[p] = __half2float(kp[lane + 32 * p]); v[p] = __half2float(vp[lane + 32 * p]); }
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            const float s = warp_sum(q[h][0] * k[0] + q[h][1] * k[1] + q[h][2] * k[2] + q[h][3] * k[3]);
            const float mn = fmaxf(m[h], s), corr = __expf(m[h] - mn), pr = __expf(s - mn);
            l[h] = l[h] * corr + pr;
#pragma unroll
            for (int p = 0; p < 4; ++p) acc[h][p] = acc[h][p] * corr + pr * v[p];
            m[h] = mn;
        }
    };
    for (int j = j0; j < j1; ++j) visit(K + (size_t) j * DKVD + kvh * DHD, V + (size_t) j * DKVD + kvh * DHD);
    if (sp == 0)
        for (int j = 0; j < B; ++j) visit(bk + (size_t) j * DKVD + kvh * DHD, bv + (size_t) j * DKVD + kvh * DHD);
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        float* o = part + (((size_t) sp * B + r) * DH + kvh * 3 + h) * DPART;
        if (lane == 0) { o[0] = m[h]; o[1] = l[h]; }
#pragma unroll
        for (int p = 0; p < 4; ++p) o[2 + lane + 32 * p] = acc[h][p];
    }
}
// Attention on the tensor cores (flash-attention style; replaces k_ds_attn, which walked each split's keys one by one
// per warp and was latency-bound: ~30 ms at 128k for 0.54 GB). Per kv head the 24 queries (8 rows x 3 heads, f16,
// pre-scaled) form two m16 tiles; keys are staged in shared memory in tiles of FA_TK (cp.async, double-buffered) and
// processed 16 at a time: S = Q K^T and O += P V by mma.m16n8k16 (f32 accumulate), online softmax in f32. Warp w: query
// tile w & 1, key stream w >> 1 (keys 16 s .. 16 s + 15 of every tile). The context [lo, pos0) is split into
// fa_nspl(n) parts so that a deep context still fills the GPU; split 0 also takes the 8 block keys. Partials
// -> part[sp][r][h][2 + DHD] as before (m, l, unnormalized acc); k_ds_fa_merge merges the fa_nspl(n) splits.
// Numerics differ from k_ds_attn in rounding (f16 q and p, another summation order): proposals only.
constexpr int FA_TK = 64, FA_LD = DHD + 8, FA_NSPL = 128, FA_KPB = 128;   // keys per tile, smem row (halves), max splits, min keys per split
__host__ __device__ __forceinline__ int fa_lo(int pos0, int swa) { return swa ? max(0, pos0 - SWA_W) : 0; }
__host__ __device__ __forceinline__ int fa_nspl(int n) { return max(1, min(FA_NSPL, (n + FA_KPB - 1) / FA_KPB)); }
constexpr size_t FA_SMEM = (size_t) 2 * 2 * FA_TK * FA_LD * sizeof(half);   // [buf][K|V][FA_TK][FA_LD]; Q and the merge reuse it
__device__ __forceinline__ void fa_cp16(void* dst, const void* src, bool ok = true) {   // !ok: 16 zero bytes
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void fa_ldm4(unsigned* r, const half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void fa_ldm4t(unsigned* r, const half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void fa_mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned fa_pack(float x, float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const unsigned*>(&h);
}
__global__ void __launch_bounds__(256) k_ds_fa(BP P, const half* K, const half* V, const half* bk, const half* bv, int swa, float* part) {
    extern __shared__ __align__(16) char fsm[];
    half* tiles = reinterpret_cast<half*>(fsm);
    const int kvh = blockIdx.x, sp = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = *P.pos0, lo = fa_lo(pos0, swa), n = pos0 - lo, nspl = fa_nspl(n);
    if (sp >= nspl) return;
    const int chunk = (n + nspl - 1) / nspl;
    const int j0 = min(lo + sp * chunk, pos0), j1 = min(j0 + chunk, pos0);
    const int nctx = j1 - j0, nkeys = nctx + (sp == 0 ? B : 0);   // virtual keys: context, then (split 0) the block keys
    const int mt = warp & 1, ks = warp >> 1, g = lane >> 2, t4 = lane & 3;
    // Q (24 queries, row-major [32][FA_LD], rows 24..31 zero) into the tile area, then A fragments into registers
    {
        const float scale = rsqrtf((float) DHD);
        for (int i = threadIdx.x; i < 32 * (DHD / 2); i += 256) {
            const int qi = i / (DHD / 2), d2 = (i % (DHD / 2)) * 2;
            float2 v = make_float2(0.f, 0.f);
            if (qi < 3 * B) {
                const float* qr = rp(P.r.q, qi / 3, P.rs) + (kvh * 3 + qi % 3) * DHD + d2;
                v = make_float2(qr[0] * scale, qr[1] * scale);
            }
            *reinterpret_cast<half2*>(tiles + qi * FA_LD + d2) = __floats2half2_rn(v.x, v.y);
        }
    }
    __syncthreads();
    unsigned qa[DHD / 16][4];
#pragma unroll
    for (int kk = 0; kk < DHD / 16; ++kk) {
        const int mi = lane >> 3;
        fa_ldm4(qa[kk], tiles + (16 * mt + (lane & 7) + (mi & 1) * 8) * FA_LD + 16 * kk + (mi >> 1) * 8);
    }
    __syncthreads();
    auto load_tile = [&](int v0, int b) {
        half* dk = tiles + (size_t) b * 2 * FA_TK * FA_LD;
        half* dv = dk + FA_TK * FA_LD;
        for (int c = threadIdx.x; c < FA_TK * 16 * 2; c += 256) {
            const int isv = c >= FA_TK * 16, cc = isv ? c - FA_TK * 16 : c, key = cc >> 4, part16 = cc & 15;
            const int v = v0 + key;
            // keys past the end are zero-filled: their p is 0, and stale shared memory could hold NaN / Inf (0 * Inf)
            const half* src = v >= nkeys ? bk : v < nctx ? (isv ? V : K) + (size_t) (j0 + v) * DKVD : (isv ? bv : bk) + (size_t) (v - nctx) * DKVD;
            fa_cp16((isv ? dv : dk) + key * FA_LD + part16 * 8, src + kvh * DHD + part16 * 8, v < nkeys);
        }
        asm volatile("cp.async.commit_group;");
    };
    float o[DHD / 8][4];
#pragma unroll
    for (int i = 0; i < DHD / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;   // rows g, g + 8 of this warp's query tile
    const int ntile = (nkeys + FA_TK - 1) / FA_TK;
    if (ntile > 0) load_tile(0, 0);
    for (int it = 0; it < ntile; ++it) {
        if (it + 1 < ntile) { load_tile((it + 1) * FA_TK, (it + 1) & 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        const int kb = it * FA_TK + 16 * ks;   // first virtual key of this warp's 16
        if (kb < nkeys) {
            const half* tk = tiles + (size_t) (it & 1) * 2 * FA_TK * FA_LD + 16 * ks * FA_LD;
            const half* tv = tk + FA_TK * FA_LD;
            float s[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < DHD / 16; ++kk) {
                unsigned b[4];
                const int mi = lane >> 3;
                fa_ldm4(b, tk + ((mi >> 1) * 8 + (lane & 7)) * FA_LD + 16 * kk + (mi & 1) * 8);
                fa_mma(s[0], qa[kk], b[0], b[1]);
                fa_mma(s[1], qa[kk], b[2], b[3]);
            }
            // mask keys beyond the range; online softmax per row
            float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    if (kb + nt * 8 + 2 * t4 + c >= nkeys) { s[nt][c] = -INFINITY; s[nt][2 + c] = -INFINITY; }
                    mx0 = fmaxf(mx0, s[nt][c]); mx1 = fmaxf(mx1, s[nt][2 + c]);
                }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);   // > -inf: the warp's first key is valid
            const float c0 = __expf(m0 - n0), c1 = __expf(m1 - n1);
            m0 = n0; m1 = n1;
            float p[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) { p[nt][c] = __expf(s[nt][c] - n0); p[nt][2 + c] = __expf(s[nt][2 + c] - n1); }
            l0 = l0 * c0 + p[0][0] + p[0][1] + p[1][0] + p[1][1];
            l1 = l1 * c1 + p[0][2] + p[0][3] + p[1][2] + p[1][3];
#pragma unroll
            for (int i = 0; i < DHD / 8; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
            const unsigned pa[4] = {fa_pack(p[0][0], p[0][1]), fa_pack(p[0][2], p[0][3]), fa_pack(p[1][0], p[1][1]), fa_pack(p[1][2], p[1][3])};
#pragma unroll
            for (int nt = 0; nt < DHD / 8; nt += 2) {
                unsigned b[4];
                const int mi = lane >> 3;
                fa_ldm4t(b, tv + ((mi & 1) * 8 + (lane & 7)) * FA_LD + 8 * nt + (mi >> 1) * 8);
                fa_mma(o[nt], pa, b[0], b[1]);
                fa_mma(o[nt + 1], pa, b[2], b[3]);
            }
        }
        __syncthreads();
    }
    // merge the 4 key streams of each query tile through shared memory (tile area is free now)
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float* mb = reinterpret_cast<float*>(fsm);   // [8 warps][16 rows][2 + DHD]
    float* w = mb + (size_t) warp * 16 * (2 + DHD);
    if (t4 == 0) { w[g * (2 + DHD)] = m0; w[g * (2 + DHD) + 1] = l0; w[(g + 8) * (2 + DHD)] = m1; w[(g + 8) * (2 + DHD) + 1] = l1; }
#pragma unroll
    for (int nt = 0; nt < DHD / 8; ++nt) {
        const int d = nt * 8 + 2 * t4;
        w[g * (2 + DHD) + 2 + d] = o[nt][0]; w[g * (2 + DHD) + 3 + d] = o[nt][1];
        w[(g + 8) * (2 + DHD) + 2 + d] = o[nt][2]; w[(g + 8) * (2 + DHD) + 3 + d] = o[nt][3];
    }
    __syncthreads();
    // 24 queries x (2 + DHD) values, 256 threads
    for (int i = threadIdx.x; i < 3 * B * (2 + DHD); i += 256) {
        const int qi = i / (2 + DHD), e = i % (2 + DHD), tq = qi >> 4, row = qi & 15;
        float ms[4], M = -INFINITY;
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
            // streams without any valid key keep m = -inf
            ms[s4] = mb[(size_t) ((s4 * 2 + tq) * 16 + row) * (2 + DHD)];
            M = fmaxf(M, ms[s4]);
        }
        float acc = 0.f;
        if (e == 0) acc = M;
        else {
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4)
                if (ms[s4] > -INFINITY) acc += mb[(size_t) ((s4 * 2 + tq) * 16 + row) * (2 + DHD) + e] * __expf(ms[s4] - M);
        }
        part[(((size_t) sp * B + qi / 3) * DH + kvh * 3 + qi % 3) * DPART + e] = acc;
    }
}
// merge the fa_nspl splits of k_ds_fa -> q8_1 attention output per row. grid B, GT threads (4 values each)
__global__ void __launch_bounds__(GT) k_ds_fa_merge(BP P, const float* part, int swa) {
    const int r = blockIdx.x;
    const int pos0 = *P.pos0, nspl = fa_nspl(pos0 - fa_lo(pos0, swa));
    float o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + GT * k, h = i / DHD, d = i % DHD;
        float M = -INFINITY;
        for (int sp = 0; sp < nspl; ++sp) M = fmaxf(M, part[(((size_t) sp * B + r) * DH + h) * DPART]);
        float L = 0.f, A = 0.f;
        for (int sp = 0; sp < nspl; ++sp) {
            const float* pp = part + (((size_t) sp * B + r) * DH + h) * DPART;
            if (pp[0] > -INFINITY) { const float f = __expf(pp[0] - M); L += pp[1] * f; A += pp[2 + d] * f; }
        }
        o[k] = A / L;
    }
    int8_t* dst = rp(P.r.aact, r, P.rs);
#pragma unroll
    for (int k = 0; k < 4; ++k) q8_store(dst, DQ, k, o[k]);
}
// merge the splits -> q8_1 attention output per row. grid B, GT threads (4 values each)
__global__ void __launch_bounds__(GT) k_ds_attn_merge(BP P, const float* part) {
    const int r = blockIdx.x;
    float o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + GT * k, h = i / DHD, d = i % DHD;
        float M = -INFINITY;
        for (int sp = 0; sp < NSPL; ++sp) M = fmaxf(M, part[(((size_t) sp * B + r) * DH + h) * DPART]);
        float L = 0.f, A = 0.f;
        for (int sp = 0; sp < NSPL; ++sp) {
            const float* pp = part + (((size_t) sp * B + r) * DH + h) * DPART;
            if (pp[0] > -INFINITY) { const float f = __expf(pp[0] - M); L += pp[1] * f; A += pp[2 + d] * f; }
        }
        o[k] = A / L;
    }
    int8_t* dst = rp(P.r.aact, r, P.rs);
#pragma unroll
    for (int k = 0; k < 4; ++k) q8_store(dst, DQ, k, o[k]);
}
// SwiGLU: silu(gate) * up -> q8_1 [DFF]. grid B, GT threads (12 values each)
__global__ void __launch_bounds__(GT) k_ds_silu(BP P) {
    const int r = blockIdx.x;
    const float* gu = rp(P.r.gu, r, P.rs);
    int8_t* dst = rp(P.r.fact, r, P.rs);
#pragma unroll
    for (int k = 0; k < DFF / GT; ++k) {
        const int i = threadIdx.x + GT * k;
        const float g = gu[i], u = gu[DFF + i];
        q8_store(dst, DFF, k, g / (1.f + __expf(-g)) * u);
    }
}

// ------------------------------------------------------------------------------------------ head + Markov
// raw head logits of block rows 1..KMAX: base[r-1][VOCAB_ROWS]
template <class F, int NW>
__global__ void __launch_bounds__(NW * 32) k_ds_head(F f, BP P, float* base) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int wg = blockIdx.x * NW + (threadIdx.x >> 5);
    if (wg * RPW >= VOCAB_ROWS) return;
    const int row0 = wg * RPW;
    const int8_t* ar[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) ar[r] = rp(P.r.hact, r < KMAX ? r + 1 : KMAX, P.rs);
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, row0, t);
    float out[RPW][8];
    vr::tile_dot_rows<F, E, RPW, 8>(f, t, ar, KMAX, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < KMAX; ++r)
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) base[(size_t) r * VOCAB_ROWS + row0 + i] = out[i][r];
}
// the static part of the joint projection: js[i][j] = b[j] + jp[j][512:] . [h_{i+1}, f_rnn]; one warp per j
__global__ void __launch_bounds__(256) k_ds_jst(BP P, const uint16_t* jp, const float* jb, const float* frnn, float* js) {
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= NJ) return;
    const uint16_t* w = jp + (size_t) j * JIN + 2 * RANK;
    float a[KMAX] = {};
    for (int c = lane * 8; c < 2 * E; c += 256) {
        const uint4 u = *reinterpret_cast<const uint4*>(w + c);
        const unsigned uw[4] = {u.x, u.y, u.z, u.w};
        float wf[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) { wf[2 * q] = __uint_as_float(uw[q] << 16); wf[2 * q + 1] = __uint_as_float(uw[q] & 0xFFFF0000u); }
        if (c >= E) {
            const float* x = frnn + (c - E);
            float s = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) s += wf[q] * x[q];
#pragma unroll
            for (int r = 0; r < KMAX; ++r) a[r] += s;
        } else {
#pragma unroll
            for (int r = 0; r < KMAX; ++r) {
                const float* x = rp(P.r.hid, r + 1, P.rs) + c;
                float s = 0.f;
#pragma unroll
                for (int q = 0; q < 8; ++q) s += wf[q] * x[q];
                a[r] += s;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < KMAX; ++r) {
        const float v = warp_sum(a[r]);
        if (lane == 0) js[r * NJ + j] = v + jb[j];
    }
}
// candidates: the (at least) NC largest raw logits of each draft row, by a 2-level radix histogram on the
// order-preserving key; grid KMAX, 1024 threads. cand[r][NCMAX], ncand[r]
__device__ __forceinline__ unsigned fkey(float f) { const unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
// candidates: the (at least) nct largest raw logits of each draft row; histogram of 4096 value bins of width 1/32
// over [-64, 64) (clamped), refined by a second pass inside the boundary bin when it is crowded. grid KMAX, 1024
__device__ __forceinline__ int vbin(float x) { return min(4095, max(0, (int) ((x + 64.f) * 32.f))); }
__global__ void __launch_bounds__(1024) k_ds_topc(const float* base, int* cand, int* ncand, int nct) {
    const int r = blockIdx.x;
    const float* x = base + (size_t) r * VOCAB_ROWS;
    __shared__ int hist[4096];
    __shared__ int bsel, above, cnt;
    __shared__ float lo_v;
    for (int i = threadIdx.x; i < 4096; i += 1024) hist[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < VOCAB; i += 1024) atomicAdd(&hist[vbin(x[i])], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int c = 0, b = 4095;
        for (; b > 0; --b) { if (c + hist[b] >= nct) break; c += hist[b]; }
        bsel = b; above = c;
    }
    __syncthreads();
    const int b0 = bsel;
    float thr = b0 == 0 ? -INFINITY : (b0 / 32.f - 64.f);
    if (above + hist[b0] > NCMAX && b0 > 0 && b0 < 4095) {  // refine: 4096 sub-bins of the boundary bin
        const int a0 = above;
        __syncthreads();
        for (int i = threadIdx.x; i < 4096; i += 1024) hist[i] = 0;
        __syncthreads();
        const float base_v = b0 / 32.f - 64.f;
        for (int i = threadIdx.x; i < VOCAB; i += 1024) if (vbin(x[i]) == b0) atomicAdd(&hist[min(4095, max(0, (int) ((x[i] - base_v) * 32.f * 4096.f)))], 1);
        __syncthreads();
        if (threadIdx.x == 0) {
            int c = a0, b = 4095;
            for (; b > 0; --b) { if (c + hist[b] >= nct) break; c += hist[b]; }
            lo_v = base_v + b / (32.f * 4096.f);
        }
        __syncthreads();
        thr = lo_v;
    }
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < VOCAB; i += 1024)
        if (x[i] >= thr) { const int p = atomicAdd(&cnt, 1); if (p < NCMAX) cand[r * NCMAX + p] = i; }
    __syncthreads();
    if (threadIdx.x == 0) ncand[r] = min(cnt, NCMAX);
}

// Markov step i (0-based draft index): a) dynamic joint part + state update; b) candidate scores + pick.
struct MkP {
    const uint16_t* jp; const float* js; const uint16_t* w1; const uint16_t* w2; const float* w2b;
    const float* base; const int* cand; const int* ncand;
    float* state; float* mk; float* jd; int* ticket;
    float* score;            // [NCMAX]
    const int* anchor; int* draft; float* conf;   // draft[KMAX], conf[KMAX]
    const float* u;          // [KMAX] uniforms for sampled drafting
    const float* itemp;      // device: 1 / temperature, 0 = greedy drafting
    int* qid; float* qp;     // [KMAX][64] the distribution each sampled draft was drawn from
};
__global__ void __launch_bounds__(256) k_ds_step_a(MkP P, int i) {
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int prev = i == 0 ? *P.anchor : P.draft[i - 1];
    if (j < NJ) {
        const uint16_t* w = P.jp + (size_t) j * JIN;
        const uint16_t* w1 = P.w1 + (size_t) prev * RANK;
        float s = 0.f;
        for (int c = lane; c < 2 * RANK; c += 32) {
            const float x = c < RANK ? (i == 0 ? 0.f : P.state[c]) : bf16f(w1[c - RANK]);
            s += bf16f(w[c]) * x;
        }
        s = warp_sum(s);
        if (lane == 0) P.jd[j] = s + P.js[i * NJ + j];
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(P.ticket, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int c = threadIdx.x;  // 256 = RANK
    const float g = 1.f / (1.f + __expf(-__ldcg(P.jd + c))), cd = tanhf(__ldcg(P.jd + RANK + c));
    const float st = i == 0 ? 0.f : P.state[c];
    P.state[c] = cd + g * (st - cd);
    P.mk[c] = tanhf(__ldcg(P.jd + 2 * RANK + c));
    if (c == 0) *P.ticket = 0;
}
__global__ void __launch_bounds__(256) k_ds_step_b(MkP P, int i) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nc = P.ncand[i];
    float mk[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) mk[q] = P.mk[lane * 8 + q];
    for (int k = blockIdx.x * 8 + warp; k < nc; k += gridDim.x * 8) {
        const int t = P.cand[i * NCMAX + k];
        const uint4 u = *reinterpret_cast<const uint4*>(P.w2 + (size_t) t * RANK + lane * 8);
        const unsigned uw[4] = {u.x, u.y, u.z, u.w};
        float s = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) s += __uint_as_float(uw[q] << 16) * mk[2 * q] + __uint_as_float(uw[q] & 0xFFFF0000u) * mk[2 * q + 1];
        s = warp_sum(s);
        if (lane == 0) P.score[k] = SOFTCAP * tanhf((P.base[(size_t) i * VOCAB_ROWS + t] + s + P.w2b[t]) / SOFTCAP);
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(P.ticket + 1, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float it = *P.itemp;
    if (it > 0.f) {  // sampled: q = softmax(top64(score) * it), draw with u[i] (llama.cpp's DSpark draw)
        __shared__ int hist[4096];
        __shared__ unsigned long long keys[256];
        __shared__ unsigned thr; __shared__ int cnt;
        for (int k = threadIdx.x; k < 4096; k += 256) hist[k] = 0;
        __syncthreads();
        for (int k = threadIdx.x; k < nc; k += 256) atomicAdd(&hist[fkey(__ldcg(P.score + k)) >> 20], 1);
        __syncthreads();
        if (threadIdx.x == 0) {
            int c = 0, b = 4095;
            for (; b > 0; --b) { if (c + hist[b] >= 64) break; c += hist[b]; }
            thr = (unsigned) b << 20; cnt = c;
        }
        __syncthreads();
        const unsigned bh = thr >> 20;
        if (cnt + hist[bh] > 256) {
            const int above = cnt;
            __syncthreads();
            for (int k = threadIdx.x; k < 4096; k += 256) hist[k] = 0;
            __syncthreads();
            for (int k = threadIdx.x; k < nc; k += 256) { const unsigned key = fkey(__ldcg(P.score + k)); if ((key >> 20) == bh) atomicAdd(&hist[(key >> 8) & 4095], 1); }
            __syncthreads();
            if (threadIdx.x == 0) {
                int c = above, b = 4095;
                for (; b > 0; --b) { if (c + hist[b] >= 64) break; c += hist[b]; }
                thr = (bh << 20) | ((unsigned) b << 8);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) cnt = 0;
        keys[threadIdx.x] = 0ull;
        __syncthreads();
        const unsigned t0 = thr;
        for (int k = threadIdx.x; k < nc; k += 256) {
            const unsigned key = fkey(__ldcg(P.score + k));
            if (key >= t0) { const int p = atomicAdd(&cnt, 1); if (p < 256) keys[p] = ((unsigned long long) key << 32) | (0xFFFFFFFFu - (unsigned) P.cand[i * NCMAX + k]); }
        }
        __syncthreads();
        for (int size = 2; size <= 256; size <<= 1)
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                if (threadIdx.x < 128) {
                    const int a = 2 * threadIdx.x - (threadIdx.x & (stride - 1)), b = a + stride;
                    const bool desc = (a & size) == 0;
                    const unsigned long long x = keys[a], y = keys[b];
                    if ((x < y) == desc) { keys[a] = y; keys[b] = x; }
                }
                __syncthreads();
            }
        if (threadIdx.x == 0) {
            const int n = min(64, min(cnt, 256));
            float vals[64]; int ids[64];
            for (int j = 0; j < n; ++j) {
                const unsigned key = (unsigned) (keys[j] >> 32);
                const unsigned ub = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
                vals[j] = __uint_as_float(ub); ids[j] = (int) (0xFFFFFFFFu - (unsigned) (keys[j] & 0xFFFFFFFFu));
            }
            float z = 0.f;
            for (int j = 0; j < n; ++j) z += __expf((vals[j] - vals[0]) * it);
            const float u = P.u[i];
            for (int j = 0; j < 64; ++j) {
                P.qid[i * 64 + j] = j < n ? ids[j] : -1;
                P.qp[i * 64 + j] = j < n ? __expf((vals[j] - vals[0]) * it) / z : 0.f;
            }
            // the first j with cumsum > u (the last one if rounding leaves none)
            float cum = 0.f; int pick = n - 1;
            for (int j = 0; j < n; ++j) { cum += P.qp[i * 64 + j]; if (cum > u) { pick = j; break; } }
            P.draft[i] = ids[pick]; P.conf[i] = P.qp[i * 64 + pick];
            P.ticket[1] = 0;
        }
        return;
    }
    // greedy: argmax (lowest token id on ties); confidence = its softmax probability over the candidates
    __shared__ float sv[256]; __shared__ int si[256]; __shared__ float ssum[256];
    float bv = -INFINITY; int bt = 1 << 30;
    for (int k = threadIdx.x; k < nc; k += 256) {
        const float v = __ldcg(P.score + k); const int t = P.cand[i * NCMAX + k];
        if (v > bv || (v == bv && t < bt)) { bv = v; bt = t; }
    }
    sv[threadIdx.x] = bv; si[threadIdx.x] = bt;
    __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if (threadIdx.x < o) {
            const float ov = sv[threadIdx.x + o]; const int ot = si[threadIdx.x + o];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && ot < si[threadIdx.x])) { sv[threadIdx.x] = ov; si[threadIdx.x] = ot; }
        }
        __syncthreads();
    }
    const float mx = sv[0];
    float se = 0.f;
    for (int k = threadIdx.x; k < nc; k += 256) se += __expf(__ldcg(P.score + k) - mx);
    ssum[threadIdx.x] = se;
    __syncthreads();
    for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) ssum[threadIdx.x] += ssum[threadIdx.x + o]; __syncthreads(); }
    if (threadIdx.x == 0) {
        P.draft[i] = si[0];
        P.conf[i] = 1.f / ssum[0];
        P.ticket[1] = 0;
    }
}

}  // namespace ds
}  // namespace ink
