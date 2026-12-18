// m5_dh.cuh — low-bit draft head screen for the MTP step (4-bit E2M1/F16 side table for a BF16
// head, 2-bit E8M0 table for an FP8 head, built on the device; the exact draft token is always a
// rescored head row, mapped back from the candidate slot).
#pragma once
#include "m5_cfg.h"

namespace m5dh {
using namespace m5;
__device__ __forceinline__ float m5dh_f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0u) { const float v = (float) m * (1.f / 16777216.f); return s ? -v : v; }
    return __uint_as_float((s << 31) | ((e + 112u) << 23) | (m << 13));
}
__device__ __forceinline__ uint16_t m5dh_f32_to_f16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u, exp = (u >> 23) & 0xffu, mant = u & 0x7fffffu;
    if (exp == 255u) return (uint16_t) (sign | 0x7c00u);
    int e = (int) exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        const uint32_t mm = mant | 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        return (uint16_t) (sign | ((mm + (1u << (shift - 1))) >> shift));
    }
    uint32_t h = ((uint32_t) e << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}



__device__ __forceinline__ float dh_e2m1(unsigned c) {
    const unsigned m = c & 7u, s = (c >> 3) & 1u;
    float v;
    switch (m) {
        case 0: v = 0.f; break;
        case 1: v = 0.5f; break;
        case 2: v = 1.f; break;
        case 3: v = 1.5f; break;
        case 4: v = 2.f; break;
        case 5: v = 3.f; break;
        case 6: v = 4.f; break;
        default: v = 6.f; break;
    }
    return s ? -v : v;
}
constexpr int DH_CAND = 512;   // exact rescore candidate count

__device__ __forceinline__ float e8m0v(unsigned e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(e << 23);
}

// Quantise BF16 head rows [rows][E] to 2-bit codes (0:+1,1:+3,2:-1,3:-3) per 16-value block with an E8M0
// scale; codes: [rows][E/4] bytes (one uint32 per 16 values), scales: [rows][E/16] bytes.
__global__ void __launch_bounds__(256) k_dh_build2(const uint16_t* __restrict__ W, long rows,
                                                   uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = (long) blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const uint16_t* wr = W + (size_t) row * E;
    uint32_t* crow = reinterpret_cast<uint32_t*>(codes + (size_t) row * (E / 4));
    uint8_t* srow = scales + (size_t) row * (E / 16);
    constexpr int NB = E / 16;
    for (int kc = lane; kc < NB; kc += 32) {
        const uint4 a = *reinterpret_cast<const uint4*>(wr + kc * 16);
        const uint4 b = *reinterpret_cast<const uint4*>(wr + kc * 16 + 8);
        const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float v[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[2 * i] = __uint_as_float((u[i] & 0xFFFFu) << 16);
            v[2 * i + 1] = __uint_as_float(u[i] & 0xFFFF0000u);
        }
        float am = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[i]));
        unsigned e = 0;
        float sc;
        if (am > 0.f) {
            const float x = am / 3.f;
            int ex; frexpf(x, &ex);
            const float m = ldexpf(1.f, ex - 1);
            int ce = (x > m) ? ex : (ex - 1);
            // ceil(log2(x)) = ce
            int ee = 127 + ce;
            if (ee < 0) ee = 0;
            if (ee > 254) ee = 254;
            e = (unsigned) ee;
            sc = e8m0v(e);
        } else { sc = 0.f; }
        uint32_t pack = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned mag = (fabsf(v[i]) >= 2.f * sc) ? 1u : 0u;
            const unsigned c = mag | (v[i] < 0.f ? 2u : 0u);
            pack |= c << (2 * i);
        }
        crow[kc] = pack;
        srow[kc] = (uint8_t) e;
    }
}

// Approximate logits for all rows: y[row] = dot(h, 2-bit row).
__global__ void __launch_bounds__(256) k_dh_screen2(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                                    const float* __restrict__ h, float* __restrict__ y, long rows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = (long) blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const uint32_t* crow = reinterpret_cast<const uint32_t*>(codes + (size_t) row * (E / 4));
    const uint8_t* srow = scales + (size_t) row * (E / 16);
    constexpr int NB = E / 16;
    float acc = 0.f;
    for (int kc = lane; kc < NB; kc += 32) {
        const uint32_t cw = crow[kc];
        float s = 0.f;
        const float* hp = h + kc * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned c = (cw >> (2 * j)) & 3u;
            const float mag = (c & 1u) ? 3.f : 1.f;
            const float lev = (c & 2u) ? -mag : mag;
            s = fmaf(lev, hp[j], s);
        }
        acc = fmaf(e8m0v(srow[kc]), s, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

__device__ __forceinline__ float mv_f16_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0u) { const float v = (float) m * (1.f / 16777216.f); return s ? -v : v; }
    return __uint_as_float((s << 31) | ((e + 112u) << 23) | (m << 13));
}

__device__ __forceinline__ float mv_e4m3_f32(unsigned b) {
    const unsigned s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
    const float vn = __uint_as_float((s << 31) | ((e + 120u) << 23) | (m << 20));
    const float vs = (float) m * (1.f / 512.f);
    const float v = (e == 0u) ? vs : vn;
    return s ? -v : v;
}

// FP8 head variant: build the 2-bit side table from E4M3 codes/E8M0 block scales.
__global__ void __launch_bounds__(256) k_dh_build2_fp8(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ wscales,
                                                       long rows, uint8_t* __restrict__ ocodes, uint8_t* __restrict__ oscales) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = (long) blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const uint8_t* cr = codes + (size_t) row * E;
    const uint16_t* sr = wscales + (size_t) row * (E / 32);
    uint32_t* ocr = reinterpret_cast<uint32_t*>(ocodes + (size_t) row * (E / 4));
    uint8_t* osr = oscales + (size_t) row * (E / 16);
    constexpr int NB16 = E / 16;
    for (int kc = lane; kc < NB16; kc += 32) {
        const float wsc = mv_f16_f32(sr[kc >> 1]);
        const uint4 a = *reinterpret_cast<const uint4*>(cr + kc * 16);
        const uint32_t u[4] = {a.x, a.y, a.z, a.w};
        float v[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = u[i];
            v[4 * i + 0] = mv_e4m3_f32(w & 0xFFu) * wsc;
            v[4 * i + 1] = mv_e4m3_f32((w >> 8) & 0xFFu) * wsc;
            v[4 * i + 2] = mv_e4m3_f32((w >> 16) & 0xFFu) * wsc;
            v[4 * i + 3] = mv_e4m3_f32(w >> 24) * wsc;
        }
        float am = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[i]));
        unsigned e = 0; float sc;
        if (am > 0.f) {
            const float x = am / 3.f;
            int ex; frexpf(x, &ex);
            const float m = ldexpf(1.f, ex - 1);
            int ce = (x > m) ? ex : (ex - 1);
            int ee = 127 + ce;
            if (ee < 0) ee = 0;
            if (ee > 254) ee = 254;
            e = (unsigned) ee; sc = e8m0v(e);
        } else sc = 0.f;
        uint32_t pack = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned mag = (fabsf(v[i]) >= 2.f * sc) ? 1u : 0u;
            const unsigned c = mag | (v[i] < 0.f ? 2u : 0u);
            pack |= c << (2 * i);
        }
        ocr[kc] = pack;
        osr[kc] = (uint8_t) e;
    }
}

__global__ void __launch_bounds__(256) k_dh_rescore_fp8(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ wscales,
                                                        const float* __restrict__ h, const int* __restrict__ cand,
                                                        int ncand, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= ncand) return;
    const int row = cand[i];
    const uint8_t* cr = codes + (size_t) row * E;
    const uint16_t* sr = wscales + (size_t) row * (E / 32);
    float acc = 0.f;
    for (int kc = lane; kc < E / 32; kc += 32) {
        const uint4 c0 = *reinterpret_cast<const uint4*>(cr + kc * 32);
        const uint4 c1 = *reinterpret_cast<const uint4*>(cr + kc * 32 + 16);
        const uint32_t u[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float sc = mv_f16_f32(sr[kc]);
        const float4* xp = reinterpret_cast<const float4*>(h + kc * 32);
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = u[j];
            const float4 xv = xp[j];
            s = fmaf(mv_e4m3_f32(w & 0xFFu), xv.x, s);
            s = fmaf(mv_e4m3_f32((w >> 8) & 0xFFu), xv.y, s);
            s = fmaf(mv_e4m3_f32((w >> 16) & 0xFFu), xv.z, s);
            s = fmaf(mv_e4m3_f32(w >> 24), xv.w, s);
        }
        acc = fmaf(sc, s, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[i] = acc;
}

// 4-bit E2M1 screen side table for BF16 head: 16 values -> 8 code bytes + F16 scale (optimal maxabs/6).
template <int EL>
__device__ __forceinline__ unsigned dh_e2m1c(float v, float E) {
    const float t = fabsf(v) / E;
    unsigned k;
    if (t < 0.25f) k = 0; else if (t < 0.75f) k = 1; else if (t < 1.25f) k = 2; else if (t < 1.75f) k = 3;
    else if (t < 2.5f) k = 4; else if (t < 3.5f) k = 5; else if (t < 5.0f) k = 6; else k = 7;
    return k | (v < 0.f ? 8u : 0u);
}
__global__ void __launch_bounds__(256) k_dh_build4(const uint16_t* __restrict__ W, long rows,
                                                   uint8_t* __restrict__ codes, uint16_t* __restrict__ scales) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = (long) blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const uint16_t* wr = W + (size_t) row * E;
    uint8_t* cr = codes + (size_t) row * (E / 2);
    uint16_t* sr = scales + (size_t) row * (E / 16);
    constexpr int NB = E / 16;
    for (int kc = lane; kc < NB; kc += 32) {
        const uint4 a = *reinterpret_cast<const uint4*>(wr + kc * 16);
        const uint4 b = *reinterpret_cast<const uint4*>(wr + kc * 16 + 8);
        const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float v[16]; float am = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[2 * i] = __uint_as_float((u[i] & 0xFFFFu) << 16);
            v[2 * i + 1] = __uint_as_float(u[i] & 0xFFFF0000u);
            am = fmaxf(am, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
        }
        float sc = am / 6.f;
        uint16_t s16 = m5dh_f32_to_f16(sc);
        sr[kc] = s16;
        const float scq = m5dh_f16_to_f32(s16);
        unsigned short hw[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned c0 = dh_e2m1c<0>(v[4 * g + 0], scq);
            const unsigned c1 = dh_e2m1c<0>(v[4 * g + 1], scq);
            const unsigned c2 = dh_e2m1c<0>(v[4 * g + 2], scq);
            const unsigned c3 = dh_e2m1c<0>(v[4 * g + 3], scq);
            hw[g] = (unsigned short) (c0 | (c1 << 4) | (c2 << 8) | (c3 << 12));
        }
        uint32_t lo = (uint32_t) hw[0] | ((uint32_t) hw[1] << 16);
        uint32_t hi = (uint32_t) hw[2] | ((uint32_t) hw[3] << 16);
        *reinterpret_cast<uint32_t*>(cr + kc * 8) = lo;
        *reinterpret_cast<uint32_t*>(cr + kc * 8 + 4) = hi;
    }
}

__global__ void __launch_bounds__(256) k_dh_screen4(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                                    const float* __restrict__ h, float* __restrict__ y, long rows) {
    __shared__ float s_lut[16];
    __shared__ float s_h[(E / 16) * 17];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = dh_e2m1(threadIdx.x);
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const int kc = i >> 4, j = i & 15;
        s_h[kc * 17 + j] = h[i];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = (long) blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const uint8_t* cr = codes + (size_t) row * (E / 2);
    const uint16_t* sr = scales + (size_t) row * (E / 16);
    constexpr int NB = E / 16;
    float acc = 0.f;
    for (int kc = lane; kc < NB; kc += 32) {
        const uint2 cw = *reinterpret_cast<const uint2*>(cr + kc * 8);
        const uint32_t u[2] = {cw.x, cw.y};
        const float sc = m5dh_f16_to_f32(sr[kc]);
        const float* hp = s_h + kc * 17;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t w = u[i];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned nib = (w >> (4 * j)) & 15u;
                const int idx = i * 8 + j;
                s = fmaf(s_lut[nib], hp[idx], s);
            }
        }
        acc = fmaf(sc, s, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

__global__ void k_argmax_cand(const float* __restrict__ v, const int* __restrict__ idx, int n, int* __restrict__ out) {
    const int tid = threadIdx.x;
    float best = -INFINITY; int bi = n;
    for (int i = tid; i < n; i += blockDim.x) {
        const float x = v[i];
        if (x > best) { best = x; bi = i; }
    }
    __shared__ float wv[8];
    __shared__ int wi[8];
    const int lane = tid & 31, warp = tid >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) { wv[warp] = best; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float bv = wv[0]; int bix = wi[0];
        for (int w = 1; w < 8; ++w) if (wv[w] > bv || (wv[w] == bv && wi[w] < bix)) { bv = wv[w]; bix = wi[w]; }
        *out = (bix < n) ? idx[bix] : -1;
    }
}

// Top-K selection by score of n floats (ties: lower index), selected indices sorted ascending.
__global__ void k_topk_generic(const float* __restrict__ sc, int n, int topk, int* __restrict__ sel) {
    const int tid = threadIdx.x;
    __shared__ int hist[16];
    __shared__ uint32_t s_base;
    __shared__ int s_rem, s_gt;
    __shared__ int gt_scan[256], eq_scan[256];
    if (tid == 0) { s_base = 0; s_rem = topk; s_gt = 0; }
    __syncthreads();
    for (int pass = 7; pass >= 0; --pass) {
        const int shift = pass * 4;
        if (tid < 16) hist[tid] = 0;
        __syncthreads();
        const uint32_t high_mask = (shift + 4 >= 32) ? 0u : (~0u << (shift + 4));
        const uint32_t base = s_base;
        for (int j = tid; j < n; j += blockDim.x) {
            const uint32_t key = (__float_as_uint(sc[j]) & 0x80000000u) ? ~__float_as_uint(sc[j]) : (__float_as_uint(sc[j]) ^ 0x80000000u);
            if ((key & high_mask) == (base & high_mask)) atomicAdd(&hist[(key >> shift) & 15u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, chosen = 0, rem = s_rem;
            for (int d = 15; d >= 0; --d) {
                if (acc + hist[d] >= rem) { chosen = d; s_gt += acc; s_rem = rem - acc; break; }
                acc += hist[d];
            }
            s_base |= ((uint32_t) chosen) << shift;
        }
        __syncthreads();
    }
    const uint32_t thr = s_base;
    const int eq_budget = topk - s_gt;
    int out_count = 0, eq_seen = 0;
    for (int base_j = 0; base_j < n; base_j += 256) {
        const int j = base_j + tid;
        int is_gt = 0, is_eq = 0;
        if (j < n) {
            const uint32_t u = __float_as_uint(sc[j]);
            const uint32_t key = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
            is_gt = key > thr;
            is_eq = key == thr;
        }
        gt_scan[tid] = is_gt;
        eq_scan[tid] = is_eq;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const int g = gt_scan[tid] + (tid >= off ? gt_scan[tid - off] : 0);
            const int e = eq_scan[tid] + (tid >= off ? eq_scan[tid - off] : 0);
            __syncthreads();
            gt_scan[tid] = g;
            eq_scan[tid] = e;
            __syncthreads();
        }
        const int gt_before = is_gt ? gt_scan[tid] - 1 : gt_scan[tid];
        const int eq_before = is_eq ? eq_scan[tid] - 1 : eq_scan[tid];
        const int eq_avail = eq_budget > eq_seen ? eq_budget - eq_seen : 0;
        const bool selected = is_gt || (is_eq && eq_before < eq_avail);
        if (selected) {
            const int sel_eq_before = eq_before < eq_avail ? eq_before : eq_avail;
            sel[out_count + gt_before + sel_eq_before] = j;
        }
        __syncthreads();
        const int cgt = gt_scan[255], ceq = eq_scan[255];
        const int eq_selected = eq_seen + ceq > eq_budget ? (eq_budget > eq_seen ? eq_budget - eq_seen : 0) : ceq;
        out_count += cgt + eq_selected;
        eq_seen += ceq;
        __syncthreads();
    }
}

// Exact BF16 logits for the candidate rows.
__global__ void __launch_bounds__(256) k_dh_rescore(const uint16_t* __restrict__ W, const float* __restrict__ h,
                                                    const int* __restrict__ cand, int ncand, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= ncand) return;
    const uint16_t* wr = W + (size_t) cand[i] * E;
    float acc = 0.f;
    const int nch = E / 16;
    for (int kc = lane; kc < nch; kc += 32) {
        const uint4* wp = reinterpret_cast<const uint4*>(wr + kc * 16);
        const uint4 a0 = wp[0], a1 = wp[1];
        const uint32_t u[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float4* xp = reinterpret_cast<const float4*>(h + kc * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float xv[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                              x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float w0 = __uint_as_float((u[k] & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(u[k] & 0xFFFF0000u);
            s = fmaf(w0, xv[2 * k], s);
            s = fmaf(w1, xv[2 * k + 1], s);
        }
        acc += s;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[i] = acc;
}

}  // namespace m5dh
