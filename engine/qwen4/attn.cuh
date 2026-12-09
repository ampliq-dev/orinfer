// attn.cuh — Qwen4 attention mixer = the Ornith-1.5 mixer + the QSA indexer cache (k_idx_pre). Ornith header:
// attn.cuh — Ornith-1.5 full-attention mixer, decode path (sm_87). Contract: q4_cfg.h (AttW, AttState, AttIO).
// Math: docs/ornith-spec.md §6 (branch ornith).
//
//   qg = proj[0:8192] (per head h: q_h = rows [512h, 512h+256), gate_h = rows [512h+256, 512h+512));
//   k = proj[8192:8704] (2 heads x 256), v = proj[8704:9216]
//   q_h = rms(q_h) * q_norm,  k_j = rms(k_j) * k_norm             (eps 1e-6, over 256, weights 1 + w as stored)
//   RoPE (NEOX pairs (i, i+32), i < 32) on dims 0..63 with angle_i = p * theta^(-2i/64), theta = 1e7; dims 64.. pass
//   o_h = softmax_s(q_h . k_{h/8}(s) / 16) v_{h/8}(s) over the cached positions s <= pos
//   out = concat_h(o_h) * sigmoid(gate)  -> q8_1 (4096) + f32
//
// Two launches per call:
//   k_att_pre  (18 blocks x 256): 16 query heads -> normed + roped q (f32, scaled by 1/16, scratch); 2 KV heads ->
//              normed + roped k and v rows written to the f16 cache at index pos.
//   k_att      (NSPLIT x 2 blocks x 256): block (s, j) runs the 8 query heads of KV head j (one warp each) over
//              its chunk of the positions [0, pos] with an online softmax, reading each K/V row once per block
//              (8 warps hit the same row; L1). The last block of each KV head (ticket) merges the NSPLIT partial
//              results in split order (deterministic), applies the gate and writes f32 + q8_1.
// RoPE angles: p * f_i formed in FP64 (integer position times the FP64 frequency) and range-reduced in FP64 before
// a float sincos, so the rotation is exact to float rounding at any position (spec §6.1 recommends this; the
// publisher and llama.cpp use float32 products, ~1e-2 rad off in the fastest pairs at 262k).
#pragma once
#include "q4_cfg.h"
#include "q4_qsa.cuh"

namespace qw {
namespace att {

constexpr int NT = 256;
constexpr int NSPLIT = 16;   // position chunks per KV head (32 blocks for 16 SMs at any depth)

struct __align__(16) Scratch {  // device scratch shared by all attention layers (one runs at a time); 16-byte
                                // aligned so that Scratch2 (po writes as float4 in k_att3) starts aligned
    float q[ATT_H][ATT_D];               // normed, roped, scaled query
    float po[ATT_KV][NSPLIT][ATT_G][ATT_D];   // partial outputs (unnormalised)
    float pm[ATT_KV][NSPLIT][ATT_G];     // partial max
    float pl[ATT_KV][NSPLIT][ATT_G];     // partial sum of exp
    int ticket[ATT_KV];
    int nsel;                            // QSA: number of positions in list, -1 = dense (all positions <= pos)
    int list[IDX_TOPB * KPOOL + KPOOL];  // QSA: selected positions, ascending
};

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// block: 256 threads, thread t = dim t of one head vector
__global__ void __launch_bounds__(NT) k_att_pre(AttW w, AttState st, const int* pos_p, const int* rpos_p, const float* __restrict__ proj,
                                                Scratch* sc) {
    const int b = blockIdx.x, t = threadIdx.x;
    const bool isq = b < ATT_H;
    const int j = b - ATT_H;   // KV head (k blocks)
    const float raw = isq ? proj[ATT_P_Q + b * 2 * ATT_D + t] : proj[ATT_P_K + j * ATT_D + t];
    __shared__ float red[NT / 32];
    __shared__ float y[ATT_D];
    __shared__ float cs[ATT_ROT / 2][2];
    const float ss = wsum(raw * raw);
    if ((t & 31) == 0) red[t >> 5] = ss;
    const int rpos = *rpos_p;
    if (t < ATT_ROT / 2) {
        double a = (double) rpos * w.inv_freq[t];
        a -= 6.283185307179586 * rint(a / 6.283185307179586);
        double s, c;
        sincos(a, &s, &c);
        cs[t][0] = (float) c; cs[t][1] = (float) s;
    }
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < NT / 32; ++k) tot += red[k];
    const float rs = rsqrtf(tot / (float) ATT_D + EPS);
    y[t] = raw * rs * (isq ? w.q_norm[t] : w.k_norm[t]);
    __syncthreads();
    float v = y[t];
    if (t < ATT_ROT) {
        const int i = t & (ATT_ROT / 2 - 1);
        const float c = cs[i][0], s = cs[i][1];
        v = t < ATT_ROT / 2 ? y[t] * c - y[t + ATT_ROT / 2] * s : y[t] * c + y[t - ATT_ROT / 2] * s;
    }
    if (isq) {
        sc->q[b][t] = v * 0.0625f;   // 1/sqrt(256), exact
    } else {
        const size_t row = ((size_t) *pos_p * ATT_KV + j) * ATT_D + t;
        st.k[row] = __float2half_rn(v);
        st.v[row] = __float2half_rn(proj[ATT_P_V + j * ATT_D + t]);
    }
}

// QSA indexer, per token (REF.md): blocks 0..3 = indexer query heads -> rope(rms(q_h) * iq_norm) (scratch iq);
// block 4 = raw key -> cache row pos (no norm, no rope); when pos closes a block of KPOOL positions (pos % 4 == 3),
// also the pooled key of that block: rope(rms(mean of its 4 raw keys) * ik_norm, position of its first member).
__global__ void __launch_bounds__(IDX_D) k_idx_pre(AttW w, AttState st, const int* pos_p, const int* rpos_p, const float* __restrict__ ip,
                                                   float* __restrict__ iq) {
    const int b = blockIdx.x, t = threadIdx.x;
    const int pos = *pos_p, rpos = *rpos_p;
    __shared__ float red[IDX_D / 32];
    __shared__ float y[IDX_D];
    __shared__ float cs[ATT_ROT / 2][2];
    float raw;
    int4 rp;
    if (b < IDX_H) { raw = ip[b * IDX_D + t]; rp = make_int4(rpos, rpos, rpos, 0); }
    else {
        const float kr = ip[IDX_H * IDX_D + t];
        st.ikr[(size_t) pos * IDX_D + t] = kr;
        if (t == 0) st.rpt[pos] = make_int4(rpos, rpos, rpos, 0);   // a decoded token is text
        if ((pos & (KPOOL - 1)) != KPOOL - 1) return;
        const int p0 = pos - (KPOOL - 1);
        float a = 0.f;
        for (int k = 0; k < KPOOL - 1; ++k) a += st.ikr[(size_t) (p0 + k) * IDX_D + t];
        raw = (a + kr) * (1.f / KPOOL);
        rp = st.rpt[p0];   // the block's first member (an image row keeps its 2D position)
    }
    const float ss = wsum(raw * raw);
    if ((t & 31) == 0) red[t >> 5] = ss;
    if (t < ATT_ROT / 2) {
        double a = (double) mrope_pos(rp, t) * w.inv_freq[t];
        a -= 6.283185307179586 * rint(a / 6.283185307179586);
        double sn, c;
        sincos(a, &sn, &c);
        cs[t][0] = (float) c; cs[t][1] = (float) sn;
    }
    __syncthreads();
    const float tot = (red[0] + red[1]) + (red[2] + red[3]);
    const float rs = rsqrtf(tot / (float) IDX_D + EPS);
    y[t] = raw * rs * (b < IDX_H ? w.iq_norm[t] : w.ik_norm[t]);
    __syncthreads();
    float v = y[t];
    if (t < ATT_ROT) {
        const int i = t & (ATT_ROT / 2 - 1);
        const float c = cs[i][0], sn = cs[i][1];
        v = t < ATT_ROT / 2 ? y[t] * c - y[t + ATT_ROT / 2] * sn : y[t] * c + y[t - ATT_ROT / 2] * sn;
    }
    if (b < IDX_H) iq[b * IDX_D + t] = v;
    else st.ikp[(size_t) (pos / KPOOL) * IDX_D + t] = v;
}

// q8_1 of one 32-group held one value per lane
__device__ __forceinline__ void q8g(int8_t* dst, int K, int grp, float v) {
    const float amax = wmax(fabsf(v));
    const float d = amax / 127.f;
    const int q = amax == 0.f ? 0 : (int) roundf(v / d);
    const float sum = wsum((float) q);
    dst[grp * 32 + (threadIdx.x & 31)] = (int8_t) q;
    if ((threadIdx.x & 31) == 0) reinterpret_cast<half2*>(dst + K)[grp] = __floats2half2_rn(d, d * sum);
}

__global__ void __launch_bounds__(NT) k_att(AttState st, const int* pos_p, const float* __restrict__ proj, Scratch* sc, int8_t* out_q8,
                                            float* out_f32) {
    const int s = blockIdx.x, j = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int h = j * ATT_G + w;
    const int n = *pos_p + 1;
    const int per = (n + NSPLIT - 1) / NSPLIT;
    const int p0 = s * per, p1 = min(n, p0 + per);
    float q[8];
    {
        const float4* qp = reinterpret_cast<const float4*>(sc->q[h] + l * 8);
        const float4 a = qp[0], b = qp[1];
        q[0] = a.x; q[1] = a.y; q[2] = a.z; q[3] = a.w; q[4] = b.x; q[5] = b.y; q[6] = b.z; q[7] = b.w;
    }
    float m = -INFINITY, lsum = 0.f, o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int p = p0; p < p1; ++p) {
        const size_t row = ((size_t) p * ATT_KV + j) * ATT_D + l * 8;
        const uint4 kr = mv::ldg_side(reinterpret_cast<const uint4*>(st.k + row));
        const uint4 vr = mv::ldg_side(reinterpret_cast<const uint4*>(st.v + row));
        const half2* kh = reinterpret_cast<const half2*>(&kr);
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(kh[i]); d += q[2 * i] * f.x + q[2 * i + 1] * f.y; }
        d = wsum(d);
        const float mn = fmaxf(m, d);
        const float corr = expf(m - mn), e = expf(d - mn);
        lsum = lsum * corr + e;
        const half2* vh = reinterpret_cast<const half2*>(&vr);
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(vh[i]); o[2 * i] = o[2 * i] * corr + e * f.x; o[2 * i + 1] = o[2 * i + 1] * corr + e * f.y; }
        m = mn;
    }
    {
        float4* op = reinterpret_cast<float4*>(sc->po[j][s][w] + l * 8);
        op[0] = make_float4(o[0], o[1], o[2], o[3]); op[1] = make_float4(o[4], o[5], o[6], o[7]);
        if (l == 0) { sc->pm[j][s][w] = m; sc->pl[j][s][w] = lsum; }
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&sc->ticket[j], 1) == NSPLIT - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // merge: thread t = dim t; loop over the 8 heads of this KV head; splits in order
    const int t = threadIdx.x;
    for (int hh = 0; hh < ATT_G; ++hh) {
        float M = -INFINITY;
        for (int k = 0; k < NSPLIT; ++k) M = fmaxf(M, __ldcg(&sc->pm[j][k][hh]));
        float L = 0.f, O = 0.f;
        for (int k = 0; k < NSPLIT; ++k) {
            const float mk = __ldcg(&sc->pm[j][k][hh]);
            if (mk == -INFINITY) continue;
            const float f = expf(mk - M);
            L += f * __ldcg(&sc->pl[j][k][hh]);
            O += f * __ldcg(&sc->po[j][k][hh][t]);
        }
        const int hq = j * ATT_G + hh;
        const float g = proj[ATT_P_Q + hq * 2 * ATT_D + ATT_D + t];
        const float y = (O / L) * (1.f / (1.f + expf(-g)));
        const int i = hq * ATT_D + t;
        if (out_f32) out_f32[i] = y;
        q8g(out_q8, ATT_OD, i / 32, y);
    }
    if (t == 0) sc->ticket[j] = 0;
}

// ------------------------------------------------------------------------------------------ v2 (depth)
// k_att2 (NS2 x 2 blocks x 128): block (s, j) takes the chunk s of the positions of KV head j; its 4 warps take
// every 4th position of the chunk, and a warp computes all 8 query heads of the KV head for each of its positions
// (q of the 8 heads in registers, lane = 8 dims), so a K/V row is read once per block. Scores: 8 dot partials per
// lane, reduce-scatter over the warp (xor 16, 8, 4 halve the set, xor 2, 1 finish), then 8 broadcasts. The 4 warp
// states are merged in shared memory (fixed order) into one partial per block; k_att_merge (16 blocks, one per query
// head) merges the NS2 partials in split order, applies the gate and writes f32 + q8_1.
constexpr int NS2 = 64, NT2 = 128, NW2 = NT2 / 32;
struct Scratch2 {
    float po[ATT_KV][NS2][ATT_G][ATT_D];
    float pm[ATT_KV][NS2][ATT_G];
    float pl[ATT_KV][NS2][ATT_G];
};

__device__ __forceinline__ void kv_dots(const float (&q)[ATT_G][8], const uint4& kr, float (&s)[ATT_G]) {
    float k[8];
    const half2* kh = reinterpret_cast<const half2*>(&kr);
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(kh[i]); k[2 * i] = f.x; k[2 * i + 1] = f.y; }
    float d[ATT_G];
#pragma unroll
    for (int h = 0; h < ATT_G; ++h) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += q[h][i] * k[i];
        d[h] = a;
    }
    // reduce-scatter: after xor 16 / 8 / 4 the lane holds the partial of head (lane >> 2) & 7 over 8 lanes
    const int l = threadIdx.x & 31;
    const bool b4 = l & 16, b3 = l & 8, b2 = l & 4;
    float e4[4], e2[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float send = b4 ? d[j] : d[j + 4], keep = b4 ? d[j + 4] : d[j];
        e4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float send = b3 ? e4[j] : e4[j + 2], keep = b3 ? e4[j + 2] : e4[j];
        e2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    float e1;
    {
        const float send = b2 ? e2[0] : e2[1], keep = b2 ? e2[1] : e2[0];
        e1 = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    }
    e1 += __shfl_xor_sync(0xffffffffu, e1, 2);
    e1 += __shfl_xor_sync(0xffffffffu, e1, 1);
#pragma unroll
    for (int h = 0; h < ATT_G; ++h) s[h] = __shfl_sync(0xffffffffu, e1, 4 * h);
}

__global__ void __launch_bounds__(NT2, 3) k_att2(AttState st, const int* pos_p, const Scratch* sc, Scratch2* s2) {
    const int s = blockIdx.x, j = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int n = *pos_p + 1;
    const int per = (n + NS2 - 1) / NS2;
    const int p0 = s * per, p1 = min(n, p0 + per);
    float q[ATT_G][8];
#pragma unroll
    for (int h = 0; h < ATT_G; ++h) {
        const float4* qp = reinterpret_cast<const float4*>(sc->q[j * ATT_G + h] + l * 8);
        const float4 a = qp[0], b = qp[1];
        q[h][0] = a.x; q[h][1] = a.y; q[h][2] = a.z; q[h][3] = a.w; q[h][4] = b.x; q[h][5] = b.y; q[h][6] = b.z; q[h][7] = b.w;
    }
    float m[ATT_G], ls[ATT_G], o[ATT_G][8];
#pragma unroll
    for (int h = 0; h < ATT_G; ++h) {
        m[h] = -INFINITY; ls[h] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[h][i] = 0.f;
    }
    // Software pipelining: the K/V row of the next position is issued before the current one is consumed, so every
    // warp holds two rows in flight instead of one (the kernel is memory-latency bound at depth: 8 warps/SM with a
    // single row in flight reach ~92 GB/s of the 178 the box can do). The last iteration reads the last row of the
    // chunk again (its result is discarded): p < p1 always holds for the first one.
    const int last = p1 - 1;
    const int pA = min(p0 + w + NW2, last);
    uint4 kr = mv::ldg_side(reinterpret_cast<const uint4*>(st.k + ((size_t) (p0 + w) * ATT_KV + j) * ATT_D + l * 8));
    uint4 vr = mv::ldg_side(reinterpret_cast<const uint4*>(st.v + ((size_t) (p0 + w) * ATT_KV + j) * ATT_D + l * 8));
    uint4 jr = mv::ldg_side(reinterpret_cast<const uint4*>(st.k + ((size_t) pA * ATT_KV + j) * ATT_D + l * 8));
    uint4 jv = mv::ldg_side(reinterpret_cast<const uint4*>(st.v + ((size_t) pA * ATT_KV + j) * ATT_D + l * 8));
    for (int p = p0 + w; p < p1; p += NW2) {
        const int pn = min(p + NW2, last);
        const size_t row = ((size_t) pn * ATT_KV + j) * ATT_D + l * 8;
        const uint4 nk = mv::ldg_side(reinterpret_cast<const uint4*>(st.k + row));
        const uint4 nv = mv::ldg_side(reinterpret_cast<const uint4*>(st.v + row));
        float sc8[ATT_G];
        kv_dots(q, kr, sc8);
        float v[8];
        const half2* vh = reinterpret_cast<const half2*>(&vr);
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(vh[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }
#pragma unroll
        for (int h = 0; h < ATT_G; ++h) {
            // Online softmax: the running max moves only on a new record score, so the accumulator rescale is
            // skipped while sc8 <= m. The branch is uniform in the warp and almost always taken (it saves 8 FMA
            // and one exp per head and position).
            if (sc8[h] > m[h]) {
                const float corr = __expf(m[h] - sc8[h]);
                ls[h] *= corr;
#pragma unroll
                for (int i = 0; i < 8; ++i) o[h][i] *= corr;
                m[h] = sc8[h];
            }
            const float e = __expf(sc8[h] - m[h]);
            ls[h] += e;
#pragma unroll
            for (int i = 0; i < 8; ++i) o[h][i] = fmaf(e, v[i], o[h][i]);
        }
        kr = nk; vr = nv;
    }
    // merge the 4 warps (fixed order) in shared memory
    __shared__ float so[NW2][ATT_G][ATT_D];
    __shared__ float sm_[NW2][ATT_G], sl[NW2][ATT_G];
#pragma unroll
    for (int h = 0; h < ATT_G; ++h) {
        float4* op = reinterpret_cast<float4*>(so[w][h] + l * 8);
        op[0] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]); op[1] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
    }
    if (l < ATT_G) { sm_[w][l] = m[l]; sl[w][l] = ls[l]; }
    __syncthreads();
    const int t = threadIdx.x;
    for (int h = 0; h < ATT_G; ++h) {
        float M = -INFINITY;
#pragma unroll
        for (int k = 0; k < NW2; ++k) M = fmaxf(M, sm_[k][h]);
        float L = 0.f, O0 = 0.f, O1 = 0.f;
#pragma unroll
        for (int k = 0; k < NW2; ++k) {
            if (sm_[k][h] == -INFINITY) continue;
            const float f = __expf(sm_[k][h] - M);
            L += f * sl[k][h]; O0 += f * so[k][h][t]; O1 += f * so[k][h][t + NT2];
        }
        s2->po[j][s][h][t] = O0; s2->po[j][s][h][t + NT2] = O1;
        if (t == 0) { s2->pm[j][s][h] = M; s2->pl[j][s][h] = L; }
    }
}

// ------------------------------------------------------------------------------------------ v3 (depth, 4 heads/warp)
// k_att3 (64 blocks x 128 = 4 warps): warp w takes KV head j = w/2 and its query heads h0 = (w%2)*4 .. h0+3. The four
// warps walk the same positions of the split together, so the block reads the whole 1 KB of a position (K and V of both
// KV heads) at once, and the two warps that share a KV head read the same row (one DRAM fetch, the second hits L1).
// Eight query heads per warp needed 128 registers just for q and o (2 blocks/SM, one row in flight, ~92 GB/s at depth);
// four heads per warp halves that, and the K/V row of the next two positions is issued before the current one is
// consumed. Partials go straight to Scratch2 (each head belongs to exactly one warp, no cross-warp merge).
constexpr int NW3 = 4, NT3 = 128;
__device__ __forceinline__ void kv_dots4(const float (&q)[4][8], const uint4& kr, float (&s)[4]) {
    float k[8];
    const half2* kh = reinterpret_cast<const half2*>(&kr);
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(kh[i]); k[2 * i] = f.x; k[2 * i + 1] = f.y; }
    float d[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += q[h][i] * k[i];
        d[h] = a;
    }
    // reduce-scatter as in kv_dots (8 heads): after xor 16 / 8 the lane holds the partial of head (lane >> 3) & 3 over 8
    // lanes; xor 4 / 2 / 1 sum those 8 lanes; the head is broadcast from lane 8h.
    const int l = threadIdx.x & 31;
    const bool b4 = l & 16, b3 = l & 8;
    float e16[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float send = b4 ? d[i] : d[i + 2], keep = b4 ? d[i + 2] : d[i];
        e16[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
    float e8;
    {
        const float send = b3 ? e16[0] : e16[1], keep = b3 ? e16[1] : e16[0];
        e8 = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    e8 += __shfl_xor_sync(0xffffffffu, e8, 4);
    e8 += __shfl_xor_sync(0xffffffffu, e8, 2);
    e8 += __shfl_xor_sync(0xffffffffu, e8, 1);
#pragma unroll
    for (int h = 0; h < 4; ++h) s[h] = __shfl_sync(0xffffffffu, e8, 8 * h);
}

__global__ void __launch_bounds__(NT3) k_att3(AttState st, const int* pos_p, const Scratch* sc, Scratch2* s2, bool qsa) {
    const int s = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int j = w >> 1, h0 = (w & 1) * 4;
    const int ns = qsa ? sc->nsel : -1;
    const int* lst = ns >= 0 ? sc->list : nullptr;   // QSA: index i -> position lst[i]
    const int n = ns >= 0 ? ns : *pos_p + 1;
    auto P = [&](int i) { return lst ? lst[i] : i; };
    const int per = (n + NS2 - 1) / NS2;
    const int p0 = s * per, p1 = min(n, p0 + per);
    float q[4][8];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4* qp = reinterpret_cast<const float4*>(sc->q[j * ATT_G + h0 + h] + l * 8);
        const float4 a = qp[0], b = qp[1];
        q[h][0] = a.x; q[h][1] = a.y; q[h][2] = a.z; q[h][3] = a.w; q[h][4] = b.x; q[h][5] = b.y; q[h][6] = b.z; q[h][7] = b.w;
    }
    float m[4], ls[4], o[4][8];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        m[h] = -INFINITY; ls[h] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[h][i] = 0.f;
    }
    if (p0 < p1) {   // two rows in flight; the tail re-reads the last row (its result is discarded)
        const int last = p1 - 1, pA = min(p0 + 1, last);
        uint4 kr = mv::ldg_side(reinterpret_cast<const uint4*>(st.k + ((size_t) P(p0) * ATT_KV + j) * ATT_D + l * 8));
        uint4 vr = mv::ldg_side(reinterpret_cast<const uint4*>(st.v + ((size_t) P(p0) * ATT_KV + j) * ATT_D + l * 8));
        uint4 jr = mv::ldg_side(reinterpret_cast<const uint4*>(st.k + ((size_t) P(pA) * ATT_KV + j) * ATT_D + l * 8));
        uint4 jv = mv::ldg_side(reinterpret_cast<const uint4*>(st.v + ((size_t) P(pA) * ATT_KV + j) * ATT_D + l * 8));
        for (int p = p0; p < p1; ++p) {
            const int pn = min(p + 2, last);
            const size_t row = ((size_t) P(pn) * ATT_KV + j) * ATT_D + l * 8;
            const uint4 nk = mv::ldg_side(reinterpret_cast<const uint4*>(st.k + row));
            const uint4 nv = mv::ldg_side(reinterpret_cast<const uint4*>(st.v + row));
            float sc4[4];
            kv_dots4(q, kr, sc4);
            float v[8];
            const half2* vh = reinterpret_cast<const half2*>(&vr);
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(vh[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                if (sc4[h] > m[h]) {
                    const float corr = __expf(m[h] - sc4[h]);
                    ls[h] *= corr;
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[h][i] *= corr;
                    m[h] = sc4[h];
                }
                const float e = __expf(sc4[h] - m[h]);
                ls[h] += e;
#pragma unroll
                for (int i = 0; i < 8; ++i) o[h][i] = fmaf(e, v[i], o[h][i]);
            }
            kr = jr; vr = jv; jr = nk; jv = nv;
        }
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float4* op = reinterpret_cast<float4*>(s2->po[j][s][h0 + h] + l * 8);
        op[0] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        op[1] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
        if (l == 0) { s2->pm[j][s][h0 + h] = m[h]; s2->pl[j][s][h0 + h] = ls[h]; }
    }
}

__global__ void __launch_bounds__(ATT_D) k_att_merge(const Scratch2* s2, const float* __restrict__ proj, int8_t* out_q8, float* out_f32) {
    const int hq = blockIdx.x, j = hq / ATT_G, hh = hq % ATT_G, t = threadIdx.x;
    float M = -INFINITY;
    for (int k = 0; k < NS2; ++k) M = fmaxf(M, s2->pm[j][k][hh]);
    float L = 0.f, O = 0.f;
    for (int k = 0; k < NS2; ++k) {
        const float mk = s2->pm[j][k][hh];
        if (mk == -INFINITY) continue;
        const float f = __expf(mk - M);
        L += f * s2->pl[j][k][hh];
        O += f * s2->po[j][k][hh][t];
    }
    const float g = proj[ATT_P_Q + hq * 2 * ATT_D + ATT_D + t];
    const float y = (O / L) * (1.f / (1.f + expf(-g)));
    const int i = hq * ATT_D + t;
    if (out_f32) out_f32[i] = y;
    q8g(out_q8, ATT_OD, i / 32, y);
}

}  // namespace att

// ---- batched attention of independent rows (concurrent mode): the 2..4 rows of one batched decode step
// Every kernel below takes grid.y = row and that row's own AttState / position / projection / output / scratch, so one
// launch per kernel replaces one launch per row (a batched step of 4 rows went from 24 to 6 launches per layer). Per row
// the arithmetic is exactly the single-row instance's: the bodies are the ones above with the row's arguments selected.
constexpr int ATT_ROWS = 4;   // row capacity of these kernels (Engine::RMAX)
struct AttRows {
    AttState st[ATT_ROWS];
    const int* pos[ATT_ROWS];
    const int* rpos[ATT_ROWS];
    const float* proj[ATT_ROWS];
    const float* iproj[ATT_ROWS];
    float* iq[ATT_ROWS];
    int8_t* out_q8[ATT_ROWS];
    float* out_f32[ATT_ROWS];
    att::Scratch* sc[ATT_ROWS];
    att::Scratch2* s2[ATT_ROWS];
    float* gsc[ATT_ROWS];   // QSA score buffer of the row (qsa::MAX_SEL_CTX / KPOOL floats)
};

namespace att {

// k_idx_pre, one row per grid.y
__global__ void __launch_bounds__(IDX_D) k_idx_pre_r(AttW w, AttRows R) {
    const int row = blockIdx.y, b = blockIdx.x, t = threadIdx.x;
    const AttState st = R.st[row];
    const float* __restrict__ ip = R.iproj[row];
    float* __restrict__ iq = R.iq[row];
    const int pos = *R.pos[row], rpos = *R.rpos[row];
    __shared__ float red[IDX_D / 32];
    __shared__ float y[IDX_D];
    __shared__ float cs[ATT_ROT / 2][2];
    float raw;
    int4 rp;
    if (b < IDX_H) { raw = ip[b * IDX_D + t]; rp = make_int4(rpos, rpos, rpos, 0); }
    else {
        const float kr = ip[IDX_H * IDX_D + t];
        st.ikr[(size_t) pos * IDX_D + t] = kr;
        if (t == 0) st.rpt[pos] = make_int4(rpos, rpos, rpos, 0);
        if ((pos & (KPOOL - 1)) != KPOOL - 1) return;
        const int p0 = pos - (KPOOL - 1);
        float a = 0.f;
        for (int k = 0; k < KPOOL - 1; ++k) a += st.ikr[(size_t) (p0 + k) * IDX_D + t];
        raw = (a + kr) * (1.f / KPOOL);
        rp = st.rpt[p0];
    }
    const float ss = wsum(raw * raw);
    if ((t & 31) == 0) red[t >> 5] = ss;
    if (t < ATT_ROT / 2) {
        double a = (double) mrope_pos(rp, t) * w.inv_freq[t];
        a -= 6.283185307179586 * rint(a / 6.283185307179586);
        double sn, c;
        sincos(a, &sn, &c);
        cs[t][0] = (float) c; cs[t][1] = (float) sn;
    }
    __syncthreads();
    const float tot = (red[0] + red[1]) + (red[2] + red[3]);
    const float rs = rsqrtf(tot / (float) IDX_D + EPS);
    y[t] = raw * rs * (b < IDX_H ? w.iq_norm[t] : w.ik_norm[t]);
    __syncthreads();
    float v = y[t];
    if (t < ATT_ROT) {
        const int i = t & (ATT_ROT / 2 - 1);
        const float c = cs[i][0], sn = cs[i][1];
        v = t < ATT_ROT / 2 ? y[t] * c - y[t + ATT_ROT / 2] * sn : y[t] * c + y[t - ATT_ROT / 2] * sn;
    }
    if (b < IDX_H) iq[b * IDX_D + t] = v;
    else st.ikp[(size_t) (pos / KPOOL) * IDX_D + t] = v;
}

// k_att_pre, one row per grid.y
__global__ void __launch_bounds__(NT) k_att_pre_r(AttW w, AttRows R) {
    const int row = blockIdx.y, b = blockIdx.x, t = threadIdx.x;
    const AttState st = R.st[row];
    Scratch* sc = R.sc[row];
    const float* __restrict__ proj = R.proj[row];
    const int* pos_p = R.pos[row];
    const int* rpos_p = R.rpos[row];
    const bool isq = b < ATT_H;
    const int j = b - ATT_H;   // KV head (k blocks)
    const float raw = isq ? proj[ATT_P_Q + b * 2 * ATT_D + t] : proj[ATT_P_K + j * ATT_D + t];
    __shared__ float red[NT / 32];
    __shared__ float y[ATT_D];
    __shared__ float cs[ATT_ROT / 2][2];
    const float ss = wsum(raw * raw);
    if ((t & 31) == 0) red[t >> 5] = ss;
    const int rpos = *rpos_p;
    if (t < ATT_ROT / 2) {
        double a = (double) rpos * w.inv_freq[t];
        a -= 6.283185307179586 * rint(a / 6.283185307179586);
        double s, c;
        sincos(a, &s, &c);
        cs[t][0] = (float) c; cs[t][1] = (float) s;
    }
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < NT / 32; ++k) tot += red[k];
    const float rs = rsqrtf(tot / (float) ATT_D + EPS);
    y[t] = raw * rs * (isq ? w.q_norm[t] : w.k_norm[t]);
    __syncthreads();
    float v = y[t];
    if (t < ATT_ROT) {
        const int i = t & (ATT_ROT / 2 - 1);
        const float c = cs[i][0], s = cs[i][1];
        v = t < ATT_ROT / 2 ? y[t] * c - y[t + ATT_ROT / 2] * s : y[t] * c + y[t - ATT_ROT / 2] * s;
    }
    if (isq) {
        sc->q[b][t] = v * 0.0625f;
    } else {
        const size_t row_ = ((size_t) *pos_p * ATT_KV + j) * ATT_D + t;
        st.k[row_] = __float2half_rn(v);
        st.v[row_] = __float2half_rn(proj[ATT_P_V + j * ATT_D + t]);
    }
}

// k_att3, one row per grid.y (row x split)
__global__ void __launch_bounds__(NT3) k_att3_r(AttRows R, bool qsa) {
    const int row = blockIdx.y, s = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const AttState st = R.st[row];
    const Scratch* sc = R.sc[row];
    Scratch2* s2 = R.s2[row];
    const int* pos_p = R.pos[row];
    const int j = w >> 1, h0 = (w & 1) * 4;
    const int ns = qsa ? sc->nsel : -1;
    const int* lst = ns >= 0 ? sc->list : nullptr;
    const int n = ns >= 0 ? ns : *pos_p + 1;
    auto P = [&](int i) { return lst ? lst[i] : i; };
    const int per = (n + NS2 - 1) / NS2;
    const int p0 = s * per, p1 = min(n, p0 + per);
    float q[4][8];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4* qp = reinterpret_cast<const float4*>(sc->q[j * ATT_G + h0 + h] + l * 8);
        const float4 a = qp[0], b = qp[1];
        q[h][0] = a.x; q[h][1] = a.y; q[h][2] = a.z; q[h][3] = a.w; q[h][4] = b.x; q[h][5] = b.y; q[h][6] = b.z; q[h][7] = b.w;
    }
    float m[4], ls[4], o[4][8];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        m[h] = -INFINITY; ls[h] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[h][i] = 0.f;
    }
    if (p0 < p1) {
        const int last = p1 - 1, pA = min(p0 + 1, last);
        uint4 kr = mv::ldg_side(reinterpret_cast<const uint4*>(st.k + ((size_t) P(p0) * ATT_KV + j) * ATT_D + l * 8));
        uint4 vr = mv::ldg_side(reinterpret_cast<const uint4*>(st.v + ((size_t) P(p0) * ATT_KV + j) * ATT_D + l * 8));
        uint4 jr = mv::ldg_side(reinterpret_cast<const uint4*>(st.k + ((size_t) P(pA) * ATT_KV + j) * ATT_D + l * 8));
        uint4 jv = mv::ldg_side(reinterpret_cast<const uint4*>(st.v + ((size_t) P(pA) * ATT_KV + j) * ATT_D + l * 8));
        for (int p = p0; p < p1; ++p) {
            const int pn = min(p + 2, last);
            const size_t row_ = ((size_t) P(pn) * ATT_KV + j) * ATT_D + l * 8;
            const uint4 nk = mv::ldg_side(reinterpret_cast<const uint4*>(st.k + row_));
            const uint4 nv = mv::ldg_side(reinterpret_cast<const uint4*>(st.v + row_));
            float sc4[4];
            kv_dots4(q, kr, sc4);
            float v[8];
            const half2* vh = reinterpret_cast<const half2*>(&vr);
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(vh[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                if (sc4[h] > m[h]) {
                    const float corr = __expf(m[h] - sc4[h]);
                    ls[h] *= corr;
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[h][i] *= corr;
                    m[h] = sc4[h];
                }
                const float e = __expf(sc4[h] - m[h]);
                ls[h] += e;
#pragma unroll
                for (int i = 0; i < 8; ++i) o[h][i] = fmaf(e, v[i], o[h][i]);
            }
            kr = jr; vr = jv; jr = nk; jv = nv;
        }
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float4* op = reinterpret_cast<float4*>(s2->po[j][s][h0 + h] + l * 8);
        op[0] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        op[1] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
        if (l == 0) { s2->pm[j][s][h0 + h] = m[h]; s2->pl[j][s][h0 + h] = ls[h]; }
    }
}

// k_att_merge, one row per grid.y
__global__ void __launch_bounds__(ATT_D) k_att_merge_r(AttRows R) {
    const int row = blockIdx.y, hq = blockIdx.x, t = threadIdx.x;
    const Scratch2* s2 = R.s2[row];
    const float* __restrict__ proj = R.proj[row];
    int8_t* out_q8 = R.out_q8[row];
    float* out_f32 = R.out_f32[row];
    const int j = hq / ATT_G, hh = hq % ATT_G;
    float M = -INFINITY;
    for (int k = 0; k < NS2; ++k) M = fmaxf(M, s2->pm[j][k][hh]);
    float L = 0.f, O = 0.f;
    for (int k = 0; k < NS2; ++k) {
        const float mk = s2->pm[j][k][hh];
        if (mk == -INFINITY) continue;
        const float f = __expf(mk - M);
        L += f * s2->pl[j][k][hh];
        O += f * s2->po[j][k][hh][t];
    }
    const float g = proj[ATT_P_Q + hq * 2 * ATT_D + ATT_D + t];
    const float y = (O / L) * (1.f / (1.f + expf(-g)));
    const int i = hq * ATT_D + t;
    if (out_f32) out_f32[i] = y;
    q8g(out_q8, ATT_OD, i / 32, y);
}

}  // namespace att

namespace qsa {

// k_sc_tok, one row per grid.y (per-row query, pooled keys, position and score buffer)
__global__ void __launch_bounds__(256) k_sc_tok_r(AttRows R) {
    const int row = blockIdx.y;
    const int nvis = (*R.pos[row] + 1) / KPOOL;
    if (nvis <= IDX_TOPB) return;
    float* gsc = R.gsc[row];
    scores8(R.iq[row], R.st[row].ikp, nvis, Sc{gsc, gsc + SMEM_SC}, blockIdx.x * 8 + (threadIdx.x >> 5), TOK_SC_B * 8);
}

// k_sel_tok, one row per grid.y
__global__ void __launch_bounds__(SEL_T) k_sel_tok_r(AttRows R) {
    const int row = blockIdx.y;
    float* gsc = R.gsc[row];
    const Sc sc{gsc, gsc + SMEM_SC};
    const int p = *R.pos[row], nvis = (p + 1) / KPOOL;
    int* list = R.sc[row]->list;
    int* nsel = &R.sc[row]->nsel;
    if (nvis <= IDX_TOPB) { if (threadIdx.x == 0) *nsel = -1; return; }
    unsigned thr; int above;
    kth(sc, nvis, IDX_TOPB, thr, above);
    select_pass(sc, nvis, thr, IDX_TOPB - above, [&](int b, int r) {
#pragma unroll
        for (int k = 0; k < KPOOL; ++k) list[r * KPOOL + k] = b * KPOOL + k;
    });
    const int ntail = p - KPOOL * nvis + 1;
    if (threadIdx.x < ntail) list[IDX_TOPB * KPOOL + threadIdx.x] = KPOOL * nvis + threadIdx.x;
    if (threadIdx.x == 0) *nsel = IDX_TOPB * KPOOL + ntail;
}

}  // namespace qsa

// default 3 (k_att3 + k_att_merge): 4 query heads per warp, both KV heads per block, two positions prefetched (~depth
// speed). 2: the 8-heads-per-warp kernel (same results as v1 to rounding, rel. 2.2e-7 per token), --att 2.
// 1: k_att (ticket merge), --att 1.
inline int& attn_version() { static int v = 3; return v; }
inline size_t attn_scratch_bytes() { return sizeof(att::Scratch) + sizeof(att::Scratch2); }

inline void attn_enqueue(const AttW& w, AttState& st, const AttIO& io, cudaStream_t s) {
    att::Scratch* sc = (att::Scratch*) io.scratch;
    if (io.iproj) {
        att::k_idx_pre<<<IDX_H + 1, IDX_D, 0, s>>>(w, st, io.pos, io.rpos, io.iproj, io.iq);
        qsa::k_sc_tok<<<qsa::TOK_SC_B, 256, 0, s>>>(io.iq, st.ikp, io.pos, qsa::tok_sc());
        qsa::k_sel_tok<<<1, qsa::SEL_T, 0, s>>>(qsa::tok_sc(), io.pos, sc->list, &sc->nsel);
    }
    att::k_att_pre<<<ATT_H + ATT_KV, att::NT, 0, s>>>(w, st, io.pos, io.rpos, io.proj, sc);
    if (attn_version() == 1) {   // versions 1 and 2: dense only (no QSA selection)
        att::k_att<<<dim3(att::NSPLIT, ATT_KV), att::NT, 0, s>>>(st, io.pos, io.proj, sc, io.out_q8, io.out_f32);
        return;
    }
    att::Scratch2* s2 = (att::Scratch2*) ((char*) io.scratch + sizeof(att::Scratch));
    if (attn_version() == 3) att::k_att3<<<att::NS2, att::NT3, 0, s>>>(st, io.pos, sc, s2, io.iproj != nullptr);
    else att::k_att2<<<dim3(att::NS2, ATT_KV), att::NT2, 0, s>>>(st, io.pos, sc, s2);
    att::k_att_merge<<<ATT_H, ATT_D, 0, s>>>(s2, io.proj, io.out_q8, io.out_f32);
}

// n <= ATT_ROWS independent rows, one launch per kernel instead of one per row. Only the default attention version
// (3) has row-batched kernels; the caller falls back to attn_enqueue per row otherwise.
inline void attn_enqueue_rows(const AttW& w, const AttRows& R, int n, cudaStream_t s) {
    if (attn_version() != 3) { fprintf(stderr, "attn_enqueue_rows: attention version %d has no row-batched kernels\n", attn_version()); exit(1); }
    att::k_idx_pre_r<<<dim3(IDX_H + 1, n), IDX_D, 0, s>>>(w, R);
    qsa::k_sc_tok_r<<<dim3(qsa::TOK_SC_B, n), 256, 0, s>>>(R);
    qsa::k_sel_tok_r<<<dim3(1, n), qsa::SEL_T, 0, s>>>(R);
    att::k_att_pre_r<<<dim3(ATT_H + ATT_KV, n), att::NT, 0, s>>>(w, R);
    att::k_att3_r<<<dim3(att::NS2, n), att::NT3, 0, s>>>(R, true);
    att::k_att_merge_r<<<dim3(ATT_H, n), ATT_D, 0, s>>>(R);
}

}  // namespace qw
