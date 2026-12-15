// q4_kvq.cuh — compressed KV + indexer cache formats (opt-in; the default F16 path is untouched).
//
// Formats:
//   KV_FP8 (1): E4M3 codes, one scale per row (per position, per KV head for K/V; per raw/pooled key row).
//   KV_I8  (2): int8 symmetric codes, one scale per row.
//   KV_Q4  (5): 4-bit uniform codes, one (min, step) per 32-value block (blockwise asymmetric).
//   KV_Q3  (3): 3-bit uniform codes, one (min, step) per 32-value block (blockwise asymmetric).
//   KV_Q2  (4): 2-bit uniform codes, one (min, step) per 32-value block.
// Codes and scales are written by the attention/indexer write kernels (quantize on write) and decoded inline by
// the attention / QSA / prefill kernels (no uncompressed copy is kept). The layout of one cache row:
//   F16:  2*N bytes (in AttState.k / v / ikr / ikp)
//   FP8:  N bytes + 8-byte scale
//   I8:   N bytes + 8-byte scale
//   Q4:   N/2 bytes + (N/32)*8-byte (min, step) scales
//   Q3:   ceil(3N/8) bytes + (N/32)*8-byte (min, step) scales
//   Q2:   N/4 bytes + (N/32)*8-byte (min, step) scales
// N is 256 for K/V rows and 128 for indexer raw/pooled key rows. The code buffers are allocated with 16 bytes of
// slack so the vector loads may read a few bytes past the last row without touching invalid memory.
#pragma once
#include "q4_cfg.h"
#include "../core/mv.cuh"
#include <cuda_fp8.h>

namespace qw {
namespace kvq {

constexpr int BM = 32;   // low-bit block size (one warp of rows / one decode-lane group)

__host__ __device__ inline size_t code_bytes(int N, int fmt) {
    if (fmt == KV_FP8 || fmt == KV_I8) return N;
    if (fmt == KV_Q3) return (size_t) N * 3 / 8;
    if (fmt == KV_Q2) return N / 4;
    if (fmt == KV_Q4) return N / 2;
    return (size_t) N * 2;   // F16 (not used by the compressed helpers)
}
__host__ __device__ inline int scale_n(int N, int fmt) {
    return (fmt == KV_Q3 || fmt == KV_Q2 || fmt == KV_Q4) ? N / BM : 1;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t c) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3);
    return __half2float(__ushort_as_half(h.x));
}
__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint8_t enc_code(int fmt, float x, float2 sc) {
    if (fmt == KV_FP8) return sc.x > 0.f ? f32_to_e4m3(x / sc.x) : 0;
    if (fmt == KV_I8) {
        if (sc.x <= 0.f) return 0;
        int q = __float2int_rn(x / sc.x);
        q = max(-127, min(127, q));
        return (uint8_t) (int8_t) q;
    }
    const int L = fmt == KV_Q3 ? 8 : fmt == KV_Q2 ? 4 : 16;
    if (sc.x <= 0.f) return 0;
    int q = __float2int_rn((x - sc.y) / sc.x);
    q = max(0, min(L - 1, q));
    return (uint8_t) q;
}
__device__ __forceinline__ float dec_code(int fmt, int code, float2 sc) {
    if (fmt == KV_FP8) return sc.x > 0.f ? e4m3_to_f32((uint8_t) code) * sc.x : 0.f;
    if (fmt == KV_I8) return (float) (int8_t) code * sc.x;
    return sc.y + (float) code * sc.x;
}

// ---- quantize + store one row of N values held one value per thread (blockDim == N)
// red: shared float[N/32]; qsh: shared uint8_t[N] (used by Q2/Q3). Every thread of the block must call this.
template <int FMT, int N>
__device__ __forceinline__ void store_row(float x, int tid, uint8_t* codes, float2* sarr, long row, float* red, uint8_t* qsh) {
    if constexpr (FMT == KV_FP8 || FMT == KV_I8) {
        float amax = fabsf(x);
#pragma unroll
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if ((tid & 31) == 0) red[tid >> 5] = amax;
        __syncthreads();
        float mx = 0.f;
        for (int k = 0; k < N / 32; ++k) mx = fmaxf(mx, red[k]);
        const float sc = mx > 0.f ? mx / (FMT == KV_FP8 ? 448.f : 127.f) : 0.f;
        const float2 s = make_float2(sc, 0.f);
        codes[row * N + tid] = enc_code(FMT, x, s);
        if (tid == 0) sarr[row] = s;
        __syncthreads();
    } else {
        const int w = tid >> 5, lane = tid & 31;
        const int nb = N / BM;
        const int L = FMT == KV_Q3 ? 8 : FMT == KV_Q2 ? 4 : 16;
        float mn = x, mx = x;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        const float step = mx > mn ? (mx - mn) / (float) (L - 1) : 0.f;
        const float2 s = make_float2(step, mn);
        if (lane == 0) sarr[row * nb + w] = s;
        const uint8_t q = enc_code(FMT, x, s);
        qsh[tid] = q;
        __syncthreads();
        const int cb = (FMT == KV_Q3) ? N * 3 / 8 : (FMT == KV_Q2) ? N / 4 : N / 2;
        uint8_t* dst = codes + row * (size_t) cb;
        for (int b = tid; b < cb; b += N) {
            unsigned out = 0;
            if constexpr (FMT == KV_Q2) {
                out = (unsigned) qsh[4 * b] | ((unsigned) qsh[4 * b + 1] << 2) | ((unsigned) qsh[4 * b + 2] << 4) | ((unsigned) qsh[4 * b + 3] << 6);
            } else if constexpr (FMT == KV_Q4) {
                out = (unsigned) qsh[2 * b] | ((unsigned) qsh[2 * b + 1] << 4);
            } else {
                const int base = 8 * b;
                for (int i = (base) / 3; i < N && 3 * i < base + 8; ++i) {
                    const int bp = 3 * i - base;
                    const unsigned c = qsh[i];
                    if (bp >= 0) out |= c << bp;
                    else out |= c >> (-bp);
                }
            }
            dst[b] = (uint8_t) (out & 0xFFu);
        }
        __syncthreads();
    }
}

// ---- scalar decode of one element
__device__ __forceinline__ float get_elem(const uint8_t* codes, const float2* sarr, long row, int dim, int N, int fmt) {
    const size_t cb = code_bytes(N, fmt);
    const uint8_t* c = codes + row * cb;
    const float2* s = sarr + row * scale_n(N, fmt);
    if (fmt == KV_FP8) return dec_code(fmt, c[dim], s[0]);
    if (fmt == KV_I8) return dec_code(fmt, c[dim], s[0]);
    if (fmt == KV_Q2) {
        const int b = dim >> 2;
        return dec_code(fmt, (c[b] >> (2 * (dim & 3))) & 3, s[dim / BM]);
    } else if (fmt == KV_Q4) {
        const int b = dim >> 1;
        return dec_code(fmt, (c[b] >> (4 * (dim & 1))) & 15, s[dim / BM]);
    } else {
        const int bit = 3 * dim, b = bit >> 3, sh = bit & 7;
        const unsigned w = (unsigned) c[b] | ((unsigned) c[b + 1] << 8);
        return dec_code(fmt, (w >> sh) & 7, s[dim / BM]);
    }
}

// ---- vector decode of 8 consecutive elements starting at i0 (multiple of 8)
__device__ __forceinline__ void load8(int fmt, const uint8_t* codes, const float2* sarr, long row, int i0, int N, float out[8]) {
    const size_t cb = code_bytes(N, fmt);
    const uint8_t* c = codes + row * cb;
    const float2* s = sarr + row * scale_n(N, fmt);
    if (fmt == KV_FP8) {
        const float2 sc = s[0];
        const uint8_t* p = c + i0;
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = dec_code(fmt, p[k], sc);
    } else if (fmt == KV_I8) {
        const float2 sc = s[0];
        const uint8_t* p = c + i0;
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = dec_code(fmt, p[k], sc);
    } else if (fmt == KV_Q2) {
        const int b = i0 >> 2;
        const unsigned w = (unsigned) c[b] | ((unsigned) c[b + 1] << 8);
        const float2 sc = s[i0 / BM];
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = dec_code(fmt, (w >> (2 * k)) & 3, sc);
    } else if (fmt == KV_Q4) {
        const int b = i0 >> 1;
        const unsigned w = (unsigned) c[b] | ((unsigned) c[b + 1] << 8) | ((unsigned) c[b + 2] << 16) | ((unsigned) c[b + 3] << 24);
        const float2 sc = s[i0 / BM];
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = dec_code(fmt, (w >> (4 * k)) & 15, sc);
    } else {
        const int b = (i0 / 8) * 3;
        const unsigned w = (unsigned) c[b] | ((unsigned) c[b + 1] << 8) | ((unsigned) c[b + 2] << 16);
        const float2 sc = s[i0 / BM];
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = dec_code(fmt, (w >> (3 * k)) & 7, sc);
    }
}

// ---- vector decode of 4 consecutive elements starting at i0 = 4*lane (QSA pooled-key scan)
__device__ __forceinline__ void load4(int fmt, const uint8_t* codes, const float2* sarr, long row, int i0, int N, float out[4]) {
    const size_t cb = code_bytes(N, fmt);
    const uint8_t* c = codes + row * cb;
    const float2* s = sarr + row * scale_n(N, fmt);
    if (fmt == KV_FP8 || fmt == KV_I8) {
        const float2 sc = s[0];
        const uint8_t* p = c + i0;
#pragma unroll
        for (int k = 0; k < 4; ++k) out[k] = dec_code(fmt, p[k], sc);
    } else if (fmt == KV_Q2) {
        const unsigned w = c[i0 >> 2];
        const float2 sc = s[i0 / BM];
#pragma unroll
        for (int k = 0; k < 4; ++k) out[k] = dec_code(fmt, (w >> (2 * k)) & 3, sc);
    } else if (fmt == KV_Q4) {
        const int b = i0 >> 1;
        const unsigned w = (unsigned) c[b] | ((unsigned) c[b + 1] << 8);
        const float2 sc = s[i0 / BM];
#pragma unroll
        for (int k = 0; k < 4; ++k) out[k] = dec_code(fmt, (w >> (4 * k)) & 15, sc);
    } else {
        const int bit = 3 * i0, b = bit >> 3, sh = bit & 7;
        const unsigned w = (unsigned) c[b] | ((unsigned) c[b + 1] << 8);
        const float2 sc = s[i0 / BM];
#pragma unroll
        for (int k = 0; k < 4; ++k) out[k] = dec_code(fmt, (w >> (sh + 3 * k)) & 7, sc);
    }
}

// ---- raw 8-value packed fetch (decode attention software pipeline): raw + scale kept in registers
struct Pack8 {
    uint32_t a = 0, b = 0;
    float2 sc = {0.f, 0.f};
};
template <int FMT>
__device__ __forceinline__ Pack8 fetch8(const uint8_t* codes, const float2* sarr, long row, int i0, int N) {
    Pack8 p;
    const size_t cb = code_bytes(N, FMT);
    const uint8_t* c = codes + row * cb;
    const float2* s = sarr + row * scale_n(N, FMT);
    if constexpr (FMT == KV_FP8 || FMT == KV_I8) {
        const uint2 raw = mv::ldg_side(reinterpret_cast<const uint2*>(c + i0));
        p.a = raw.x; p.b = raw.y;
        p.sc = mv::ldg_side(s);
    } else if constexpr (FMT == KV_Q2) {
        const unsigned short raw = mv::ldg_side(reinterpret_cast<const unsigned short*>(c + (i0 >> 2)));
        p.a = raw;
        p.sc = mv::ldg_side(s + i0 / BM);
    } else if constexpr (FMT == KV_Q4) {
        p.a = mv::ldg_side(reinterpret_cast<const unsigned*>(c + (i0 >> 1)));
        p.sc = mv::ldg_side(s + i0 / BM);
    } else {
        const int b = (i0 / 8) * 3;
        const unsigned raw = (unsigned) __ldg(c + b) | ((unsigned) __ldg(c + b + 1) << 8) | ((unsigned) __ldg(c + b + 2) << 16);
        p.a = raw;
        p.sc = mv::ldg_side(s + i0 / BM);
    }
    return p;
}
template <int FMT>
__device__ __forceinline__ void deq8(const Pack8& p, float out[8]) {
    if constexpr (FMT == KV_FP8) {
        const uint32_t w[2] = {p.a, p.b};
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = dec_code(FMT, (w[k >> 2] >> (8 * (k & 3))) & 255, p.sc);
    } else if constexpr (FMT == KV_I8) {
        const uint32_t w[2] = {p.a, p.b};
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = dec_code(FMT, (w[k >> 2] >> (8 * (k & 3))) & 255, p.sc);
    } else if constexpr (FMT == KV_Q2) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = dec_code(FMT, (p.a >> (2 * k)) & 3, p.sc);
    } else if constexpr (FMT == KV_Q4) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = dec_code(FMT, (p.a >> (4 * k)) & 15, p.sc);
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = dec_code(FMT, (p.a >> (3 * k)) & 7, p.sc);
    }
}

}  // namespace kvq
}  // namespace qw
