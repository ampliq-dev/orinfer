// mv.cuh — decode (T=1) matvec kernels for the three GGUF block formats of Inkling-2-Mini, sm_87 only.
//
// Device weight layouts ("planes"; every quantized value and scale is bit-identical to the GGUF block):
//   Q8_0 : codes int8 [rows][K]            scales half [rows][K/32]
//   Q4_K : qs   u8   [rows][K/256][128]    meta 16 B [rows][K/256] = {half d, half dmin, u8 scales[12]}
//   Q5_0 : qs   u8   [rows][K/32][16]      qh u32 [rows][K/32]        d half [rows][K/32]
// An expert bank is the same with rows = n_expert * rows_per_expert.
//
// Activation (global or shared memory; read with generic loads): llama.cpp-style q8_1, one buffer per vector: int8 qs[K], then half2 ds[K/32] = (d, d*sum(q)).
//
// Work split: a warp owns RPW consecutive rows. Its RPW*CPR 16-byte chunks (CPR = chunks per row) are dealt
// to lanes round-robin, so one warp load instruction reads 512 contiguous bytes; RPW is chosen so that
// RPW*CPR is a multiple of 32 (no ragged tail). All ITER loads of a lane are issued before any math.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace mv {

__device__ __forceinline__ int dp4a(int a, int b, int c) { return __dp4a(a, b, c); }

// weight stream: bypass L1, mark evict-first in L2 so streaming does not flush the small per-token data
#ifndef MV_NO_EVICT_FIRST
__device__ __forceinline__ int4 ldg_stream(const int4* p) {
    int4 r;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.s32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}
#else
__device__ __forceinline__ int4 ldg_stream(const int4* p) {
    int4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
#endif

// q8_1 activation view
template <int K>
struct Act {
    const int8_t* qs;
    __device__ __forceinline__ const half2* ds() const { return reinterpret_cast<const half2*>(qs + K); }
    static constexpr int bytes() { return K + K / 8; }
};

// ----------------------------------------------------------------------------------------------- Q8_0
template <int K>
struct FQ8 {
    static constexpr int CPR = K / 16;  // 16 codes per chunk
    struct R { int4 c; half s; };
    const int8_t* codes; const half* scales;
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldg_stream(reinterpret_cast<const int4*>(codes + row * K) + kc);
        r.s = __ldg(scales + row * (K / 32) + (kc >> 1));
    }
    __device__ __forceinline__ float dot(const R& r, Act<K> a, int kc) const {
        const int4 x = reinterpret_cast<const int4*>(a.qs)[kc];
        int s = dp4a(r.c.x, x.x, 0); s = dp4a(r.c.y, x.y, s); s = dp4a(r.c.z, x.z, s); s = dp4a(r.c.w, x.w, s);
        const float d8 = __low2float(a.ds()[kc >> 1]);
        return __half2float(r.s) * d8 * (float) s;
    }
};

// ----------------------------------------------------------------------------------------------- Q4_K
__device__ __forceinline__ void q4k_sm(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <int K>
struct FQ4K {
    static constexpr int NSB = K / 256;
    static constexpr int CPR = K / 32;  // 16 B of qs = 32 values per chunk
    struct R { int4 c; int4 m; };
    const uint8_t* qs; const uint8_t* meta;
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldg_stream(reinterpret_cast<const int4*>(qs + row * (K / 2)) + kc);
        r.m = __ldg(reinterpret_cast<const int4*>(meta + row * NSB * 16) + (kc >> 3));
    }
    __device__ __forceinline__ float dot(const R& r, Act<K> a, int kc) const {
        const int sb = kc >> 3, g = (kc & 7) >> 1, h = kc & 1;
        // 6-bit scale/min of sub-blocks 2g and 2g+1, extracted with shifts (a dynamic byte index would
        // force the meta into local memory). t = j & 3; a/b/c = byte t of scales[0..3]/[4..7]/[8..11].
        int sc0, m0, sc1, m1;
        {
            const unsigned A = (unsigned) r.m.y, B = (unsigned) r.m.z, C = (unsigned) r.m.w;
            const int t0 = (2 * g) & 3, sh0 = 8 * t0, sh1 = sh0 + 8;
            const unsigned a0 = (A >> sh0) & 0xFF, b0 = (B >> sh0) & 0xFF, c0 = (C >> sh0) & 0xFF;
            const unsigned a1 = (A >> sh1) & 0xFF, b1 = (B >> sh1) & 0xFF, c1 = (C >> sh1) & 0xFF;
            const bool lo = g < 2;
            sc0 = lo ? (a0 & 63) : ((c0 & 0xF) | ((a0 >> 6) << 4));
            m0  = lo ? (b0 & 63) : ((c0 >> 4) | ((b0 >> 6) << 4));
            sc1 = lo ? (a1 & 63) : ((c1 & 0xF) | ((a1 >> 6) << 4));
            m1  = lo ? (b1 & 63) : ((c1 >> 4) | ((b1 >> 6) << 4));
        }
        const half2 dm = *reinterpret_cast<const half2*>(&r.m.x);
        const int blo = sb * 8 + 2 * g;  // q8_1 block of the low nibbles; the high nibbles are blo+1
        const int4* ap = reinterpret_cast<const int4*>(a.qs + blo * 32 + h * 16);
        const int4 xl = ap[0], xh = ap[2];
        const int w[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
        const int al[4] = {xl.x, xl.y, xl.z, xl.w}, ah[4] = {xh.x, xh.y, xh.z, xh.w};
        int dl = 0, dh = 0, sl = 0, sh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dl = dp4a(w[i] & 0x0F0F0F0F, al[i], dl);
            dh = dp4a((w[i] >> 4) & 0x0F0F0F0F, ah[i], dh);
            sl = dp4a(0x01010101, al[i], sl);
            sh = dp4a(0x01010101, ah[i], sh);
        }
        const float d8l = __low2float(a.ds()[blo]), d8h = __low2float(a.ds()[blo + 1]);
        const float2 dmf = __half22float2(dm);
        return dmf.x * (d8l * (float) (dl * sc0) + d8h * (float) (dh * sc1)) -
               dmf.y * (d8l * (float) (sl * m0) + d8h * (float) (sh * m1));
    }
};

// ----------------------------------------------------------------------------------------------- Q5_0
template <int K>
struct FQ50 {
    static constexpr int CPR = K / 32;  // one 32-value block per chunk
    struct R { int4 c; uint32_t h; half d; };
    const uint8_t* qs; const uint32_t* qh; const half* d;
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldg_stream(reinterpret_cast<const int4*>(qs + row * (K / 2)) + kc);
        r.h = __ldg(qh + row * CPR + kc);
        r.d = __ldg(d + row * CPR + kc);
    }
    __device__ __forceinline__ float dot(const R& r, Act<K> a, int kc) const {
        const int4* ap = reinterpret_cast<const int4*>(a.qs + kc * 32);
        const int4 x0 = ap[0], x1 = ap[1];
        const int w[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
        const int lo[4] = {x0.x, x0.y, x0.z, x0.w}, hi[4] = {x1.x, x1.y, x1.z, x1.w};
        int s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int vh0 = r.h >> (4 * i), vh1 = r.h >> (16 + 4 * i);
            int v0 = w[i] & 0x0F0F0F0F;
            v0 |= (vh0 << 4) & 0x00000010; v0 |= (vh0 << 11) & 0x00001000;
            v0 |= (vh0 << 18) & 0x00100000; v0 |= (vh0 << 25) & 0x10000000;
            int v1 = (w[i] >> 4) & 0x0F0F0F0F;
            v1 |= (vh1 << 4) & 0x00000010; v1 |= (vh1 << 11) & 0x00001000;
            v1 |= (vh1 << 18) & 0x00100000; v1 |= (vh1 << 25) & 0x10000000;
            s = dp4a(v0, lo[i], s);
            s = dp4a(v1, hi[i], s);
        }
        const float2 ds = __half22float2(a.ds()[kc]);
        return __half2float(r.d) * (ds.x * (float) s - 16.f * ds.y);
    }
};

// ----------------------------------------------------------------------------------------------- core
// Split into a load phase and a dot phase so a kernel can do prologue work (e.g. quantize its activation
// into shared memory) while the weight loads are in flight.
template <class F, int RPW>
struct Tile {
    static constexpr int CPR = F::CPR, TOT = RPW * CPR, ITER = TOT / 32;
    static_assert(TOT % 32 == 0, "RPW*CPR must be a multiple of 32");
    typename F::R r[ITER];
};

template <class F, int K, int RPW>
__device__ __forceinline__ void tile_load(const F& f, long row0, Tile<F, RPW>& t) {
    constexpr int CPR = F::CPR;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int it = 0; it < Tile<F, RPW>::ITER; ++it) {
        const int c = lane + 32 * it;
        f.load(row0 + c / CPR, c % CPR, t.r[it]);
    }
}

// result for local row r in out[r], valid in all lanes after the butterfly
template <class F, int K, int RPW>
__device__ __forceinline__ void tile_dot(const F& f, const Tile<F, RPW>& t, Act<K> a, float (&out)[RPW]) {
    constexpr int CPR = F::CPR;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i) out[i] = 0.f;
#pragma unroll
    for (int it = 0; it < Tile<F, RPW>::ITER; ++it) {
        const int c = lane + 32 * it;
        const float v = f.dot(t.r[it], a, c % CPR);
        const int rl = c / CPR;
        // across the warp, iteration it touches only rows [lo, hi] (compile-time)
        const int lo = (32 * it) / CPR, hi = (32 * it + 31) / CPR;
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (i >= lo && i <= hi) out[i] += (rl == i) ? v : 0.f;
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
#pragma unroll
        for (int o = 16; o; o >>= 1) out[i] += __shfl_xor_sync(0xffffffffu, out[i], o);
    }
}

template <class F, int K, int RPW>
__device__ __forceinline__ void warp_rows(const F& f, long row0, Act<K> a, float (&out)[RPW]) {
    Tile<F, RPW> t;
    tile_load<F, K, RPW>(f, row0, t);
    tile_dot<F, K, RPW>(f, t, a, out);
}

}  // namespace mv
