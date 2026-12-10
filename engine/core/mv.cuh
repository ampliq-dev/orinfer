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
#include <cstring>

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
// 8-byte variant (IQ3_XXS grid codes: 8 B per 32 values)
__device__ __forceinline__ uint2 ldg_stream2(const uint2* p) {
    uint2 r;
#ifndef MV_NO_EVICT_FIRST
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
#else
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
#endif
    return r;
}
template <bool S> __device__ __forceinline__ uint2 ldw2(const uint2* p) { return S ? ldg_stream2(p) : __ldg(p); }

// side loads of a weight stream (scales, high bits, block metadata): read once per token like the codes. With
// MV_SIDE_EVICT_FIRST they take the codes' policy (no L1 allocation, evict-first in L2) instead of a plain __ldg, so
// they do not leave normal-priority lines in L2 that slow the following weight streams.
template <class T>
__device__ __forceinline__ T ldg_side(const T* p) {
#ifdef MV_SIDE_EVICT_FIRST
    static_assert(sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16, "load size");
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    T r;
    if constexpr (sizeof(T) == 2) {
        unsigned short v;
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
        memcpy(&r, &v, 2);
    } else if constexpr (sizeof(T) == 4) {
        unsigned v;
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
        memcpy(&r, &v, 4);
    } else if constexpr (sizeof(T) == 8) {
        uint2 v;
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
        memcpy(&r, &v, 8);
    } else {
        uint4 v;
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
        memcpy(&r, &v, 16);
    }
    return r;
#else
    return __ldg(p);
#endif
}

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
    __host__ __device__ static FQ8 mk(const void* a, const void* b, const void*, const void*) { return {(const int8_t*) a, (const half*) b}; }
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldg_stream(reinterpret_cast<const int4*>(codes + row * K) + kc);
        r.s = ldg_side(scales + row * (K / 32) + (kc >> 1));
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
    __host__ __device__ static FQ4K mk(const void* a, const void* b, const void*, const void*) { return {(const uint8_t*) a, (const uint8_t*) b}; }
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldg_stream(reinterpret_cast<const int4*>(qs + row * (K / 2)) + kc);
        r.m = ldg_side(reinterpret_cast<const int4*>(meta + row * NSB * 16) + (kc >> 3));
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
    __host__ __device__ static FQ50 mk(const void* a, const void* b, const void* c, const void*) { return {(const uint8_t*) a, (const uint32_t*) b, (const half*) c}; }
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldg_stream(reinterpret_cast<const int4*>(qs + row * (K / 2)) + kc);
        r.h = ldg_side(qh + row * CPR + kc);
        r.d = ldg_side(d + row * CPR + kc);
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

// =============================================================================================== formats of the
// second weights file (UD-IQ4_XS: NVFP4 experts, Q5_K / Q6_K / IQ4_XS / IQ4_NL / BF16 tensors).
// Common shape: a chunk is 32 CONTIGUOUS values [32 kc, 32 kc + 32) = one q8_1 block (CPR = K/32), its 16
// code bytes hold value j in the low nibble of byte j and value j+16 in the high nibble (the loader moves
// the GGUF nibbles there; codes and scales stay bit-identical). Each format also has deq32(): the 32 values
// as floats (used by the few-row and the tensor-core prefill paths).
//   NVFP4 : qs [rows][K/2]   sc u8 [rows][K/16] (UE4M3, one per 16 values; value = kv_fp4[code] * ue4m3)
//   IQ4_NL: qs [rows][K/2]   d half [rows][K/32]
//   IQ4_XS: qs [rows][K/2]   meta 8 B [rows][K/256] = {half d, u16 scales_h, u8 scales_l[4]}
//   Q5_K  : qs [rows][K/2]   qh u32 [rows][K/32] (bit j = 5th bit of value j)   meta 16 B [rows][K/256] (as Q4_K)
//   Q6_K  : ql [rows][K/2]   qh [rows][K/4]: per chunk 2 x u32, value 4i+k (+16 in the 2nd) has its 2 high
//           bits at bit 8k+2i;  sc i8 [rows][K/16];  d half [rows][K/256]
//   BF16  : w u16 [rows][K]
// (The per-expert F32 scale of the NVFP4 experts is applied by the kernels' epilogues.)

__host__ __device__ constexpr unsigned pk4(int a, int b, int c, int d) {
    return (unsigned) (uint8_t) a | ((unsigned) (uint8_t) b << 8) | ((unsigned) (uint8_t) c << 16) | ((unsigned) (uint8_t) d << 24);
}
// kvalues_fp4 (doubled E2M1) and kvalues_iq4nl as 4 x 4 int8
#define MV_LUT_FP4 pk4(0, 1, 2, 3), pk4(4, 6, 8, 12), pk4(0, -1, -2, -3), pk4(-4, -6, -8, -12)
#define MV_LUT_NL pk4(-127, -104, -83, -65), pk4(-49, -35, -22, -10), pk4(1, 13, 25, 38), pk4(53, 69, 89, 113)

// q: 4 bytes, each a 4-bit index in its low nibble -> 4 int8 table values
__device__ __forceinline__ int lut16(unsigned q, unsigned t0, unsigned t1, unsigned t2, unsigned t3) {
    const unsigned sel = (q & 0x07u) | ((q >> 4) & 0x70u) | ((q >> 8) & 0x700u) | ((q >> 12) & 0x7000u);
    const unsigned lo = __byte_perm(t0, t1, sel), hi = __byte_perm(t2, t3, sel);
    const unsigned m = ((q & 0x08080808u) >> 3) * 0xFFu;
    return (int) ((lo & ~m) | (hi & m));
}
__device__ __forceinline__ float lut_val(int idx, unsigned t0, unsigned t1, unsigned t2, unsigned t3) {
    const unsigned t = idx < 4 ? t0 : idx < 8 ? t1 : idx < 12 ? t2 : t3;
    return (float) (int8_t) ((t >> (8 * (idx & 3))) & 0xFF);
}
// UE4M3 block scale as ggml decodes it (ggml_ue4m3_to_fp32, including its factor 0.5)
__device__ __forceinline__ float ue4m3(unsigned x) {
    x &= 0x7Fu;
    if (x == 0x7Fu) return 0.f;
    const unsigned e = x >> 3, m = x & 7u;
    return e ? __uint_as_float(((e + 119u) << 23) | (m << 20)) : (float) m * 0x1p-10f;
}
__device__ __forceinline__ int4 ldg_plain(const int4* p) { return __ldg(p); }
template <bool S> __device__ __forceinline__ int4 ldw(const int4* p) { return S ? ldg_stream(p) : ldg_plain(p); }

// 32 values of a chunk from 16 code bytes (byte j = value j | value j+16 << 4) through a 16-entry int8 table
// (lut16: 2 prmt per 4 values), times scales (s0: values 0..15, s1: 16..31)
__device__ __forceinline__ void deq_lut(const int4& c, float s0, float s1, unsigned t0, unsigned t1, unsigned t2, unsigned t3, float (&w)[32]) {
    const unsigned cw[4] = {(unsigned) c.x, (unsigned) c.y, (unsigned) c.z, (unsigned) c.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int lo = lut16(cw[i] & 0x0F0F0F0Fu, t0, t1, t2, t3), hi = lut16((cw[i] >> 4) & 0x0F0F0F0Fu, t0, t1, t2, t3);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[4 * i + k] = s0 * (float) (int8_t) ((lo >> (8 * k)) & 0xFF);
            w[16 + 4 * i + k] = s1 * (float) (int8_t) ((hi >> (8 * k)) & 0xFF);
        }
    }
}

// ----------------------------------------------------------------------------------------------- NVFP4
// Code layout (the loader's, different from the other formats): word i of a chunk holds the codes of values
// 4i..4i+3 in its low half-word (nibble k = value 4i+k) and of values 16+4i..16+4i+3 in its high half-word.
// A half-word is then directly a prmt selector for 4 values. prmt treats selector bit 3 as "replicate the
// sign of the byte": with a magnitude table (all bytes < 128) negative codes (bit 3 set) give 0, so
//   pos = prmt(mag, sel)          magnitudes of the positive codes, 0 for the negative ones
//   all = prmt(mag, sel & 0x7777) all magnitudes;  neg = all ^ pos
//   sum = dp4a(pos, x) - dp4a(neg, x)
#define MV_MAG_FP4 pk4(0, 1, 2, 3), pk4(4, 6, 8, 12)
// raw PTX prmt (default mode honours selector bit 3; the __byte_perm intrinsic masks it to 3 bits)
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned c) {
    unsigned d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ void fp4_dot(unsigned sel, int x, int& sp, int& sn) {
    const unsigned pos = prmt(MV_MAG_FP4, sel), all = prmt(MV_MAG_FP4, sel & 0x7777u);
    sp = dp4a((int) pos, x, sp); sn = dp4a((int) (all ^ pos), x, sn);
}
template <int K>
struct FNV4 {
    static constexpr int CPR = K / 32;
    struct R { int4 c; unsigned s; };
    const uint8_t* qs; const uint8_t* sc;
    __host__ __device__ static FNV4 mk(const void* a, const void* b, const void*, const void*) { return {(const uint8_t*) a, (const uint8_t*) b}; }
    template <bool S = true>
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldw<S>(reinterpret_cast<const int4*>(qs + row * (K / 2)) + kc);
        r.s = ldg_side(reinterpret_cast<const unsigned short*>(sc + row * (K / 16)) + kc);
    }
    __device__ __forceinline__ float dot(const R& r, Act<K> a, int kc) const {
        const int4* ap = reinterpret_cast<const int4*>(a.qs + kc * 32);
        const int4 x0 = ap[0], x1 = ap[1];
        const unsigned w[4] = {(unsigned) r.c.x, (unsigned) r.c.y, (unsigned) r.c.z, (unsigned) r.c.w};
        const int lo[4] = {x0.x, x0.y, x0.z, x0.w}, hi[4] = {x1.x, x1.y, x1.z, x1.w};
        int p0 = 0, n0 = 0, p1 = 0, n1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { fp4_dot(w[i], lo[i], p0, n0); fp4_dot(w[i] >> 16, hi[i], p1, n1); }
        return __low2float(a.ds()[kc]) * (ue4m3(r.s & 0xFF) * (float) (p0 - n0) + ue4m3(r.s >> 8) * (float) (p1 - n1));
    }
    static __device__ __forceinline__ void deq32(const R& r, int, float (&w)[32]) {
        const float s0 = ue4m3(r.s & 0xFF), s1 = ue4m3(r.s >> 8);
        const unsigned c[4] = {(unsigned) r.c.x, (unsigned) r.c.y, (unsigned) r.c.z, (unsigned) r.c.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {  // h = 0: values 4i.., h = 1: values 16+4i..
                const unsigned sel = c[i] >> (16 * h);
                const unsigned pos = prmt(MV_MAG_FP4, sel), neg = prmt(MV_MAG_FP4, sel & 0x7777u) ^ pos;
                const float sc = h ? s1 : s0;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    w[16 * h + 4 * i + k] = sc * ((float) ((pos >> (8 * k)) & 0xFF) - (float) ((neg >> (8 * k)) & 0xFF));
            }
    }
};

// ----------------------------------------------------------------------------------------------- IQ4_NL
template <int K>
struct FIQ4NL {
    static constexpr int CPR = K / 32;
    struct R { int4 c; half d; };
    const uint8_t* qs; const half* d;
    __host__ __device__ static FIQ4NL mk(const void* a, const void* b, const void*, const void*) { return {(const uint8_t*) a, (const half*) b}; }
    template <bool S = true>
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldw<S>(reinterpret_cast<const int4*>(qs + row * (K / 2)) + kc);
        r.d = ldg_side(d + row * CPR + kc);
    }
    __device__ __forceinline__ float dot(const R& r, Act<K> a, int kc) const {
        const int4* ap = reinterpret_cast<const int4*>(a.qs + kc * 32);
        const int4 x0 = ap[0], x1 = ap[1];
        const int w[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
        const int lo[4] = {x0.x, x0.y, x0.z, x0.w}, hi[4] = {x1.x, x1.y, x1.z, x1.w};
        int s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s = dp4a(lut16((unsigned) w[i] & 0x0F0F0F0Fu, MV_LUT_NL), lo[i], s);
            s = dp4a(lut16(((unsigned) w[i] >> 4) & 0x0F0F0F0Fu, MV_LUT_NL), hi[i], s);
        }
        return __half2float(r.d) * __low2float(a.ds()[kc]) * (float) s;
    }
    static __device__ __forceinline__ void deq32(const R& r, int, float (&w)[32]) { const float d = __half2float(r.d); deq_lut(r.c, d, d, MV_LUT_NL, w); }
};

// ----------------------------------------------------------------------------------------------- IQ4_XS
template <int K>
struct FIQ4XS {
    static constexpr int CPR = K / 32;
    struct R { int4 c; uint2 m; };
    const uint8_t* qs; const uint8_t* meta;
    __host__ __device__ static FIQ4XS mk(const void* a, const void* b, const void*, const void*) { return {(const uint8_t*) a, (const uint8_t*) b}; }
    template <bool S = true>
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldw<S>(reinterpret_cast<const int4*>(qs + row * (K / 2)) + kc);
        r.m = ldg_side(reinterpret_cast<const uint2*>(meta + row * (K / 256) * 8) + (kc >> 3));
    }
    static __device__ __forceinline__ float scale(const R& r, int kc) {
        const int ib = kc & 7;
        const unsigned sh = r.m.x >> 16, sl = r.m.y;
        const int ls = (int) (((sl >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4));
        return __half2float(__ushort_as_half((unsigned short) (r.m.x & 0xFFFF))) * (float) (ls - 32);
    }
    __device__ __forceinline__ float dot(const R& r, Act<K> a, int kc) const {
        const int4* ap = reinterpret_cast<const int4*>(a.qs + kc * 32);
        const int4 x0 = ap[0], x1 = ap[1];
        const int w[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
        const int lo[4] = {x0.x, x0.y, x0.z, x0.w}, hi[4] = {x1.x, x1.y, x1.z, x1.w};
        int s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s = dp4a(lut16((unsigned) w[i] & 0x0F0F0F0Fu, MV_LUT_NL), lo[i], s);
            s = dp4a(lut16(((unsigned) w[i] >> 4) & 0x0F0F0F0Fu, MV_LUT_NL), hi[i], s);
        }
        return scale(r, kc) * __low2float(a.ds()[kc]) * (float) s;
    }
    static __device__ __forceinline__ void deq32(const R& r, int kc, float (&w)[32]) { const float d = scale(r, kc); deq_lut(r.c, d, d, MV_LUT_NL, w); }
};

// ----------------------------------------------------------------------------------------------- Q5_K
template <int K>
struct FQ5K {
    static constexpr int CPR = K / 32;
    struct R { int4 c; unsigned h; int4 m; };
    const uint8_t* qs; const uint32_t* qh; const uint8_t* meta;
    __host__ __device__ static FQ5K mk(const void* a, const void* b, const void* c, const void*) { return {(const uint8_t*) a, (const uint32_t*) b, (const uint8_t*) c}; }
    template <bool S = true>
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldw<S>(reinterpret_cast<const int4*>(qs + row * (K / 2)) + kc);
        r.h = ldg_side(qh + row * CPR + kc);
        r.m = ldg_side(reinterpret_cast<const int4*>(meta + row * (K / 256) * 16) + (kc >> 3));
    }
    // 6-bit scale and min of sub-block j (get_scale_min_k4) from the 12 scale bytes in m.y, m.z, m.w
    static __device__ __forceinline__ void scmin(const R& r, int kc, float& d, float& mn) {
        const int j = kc & 7;
        const unsigned A = (unsigned) r.m.y, B = (unsigned) r.m.z, C = (unsigned) r.m.w;
        const int sh = 8 * (j & 3);
        const unsigned a = (A >> sh) & 0xFF, b = (B >> sh) & 0xFF, c = (C >> sh) & 0xFF;
        const int sc = j < 4 ? (int) (a & 63) : (int) ((c & 0xF) | ((a >> 6) << 4));
        const int m = j < 4 ? (int) (b & 63) : (int) ((c >> 4) | ((b >> 6) << 4));
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&r.m.x));
        d = dm.x * (float) sc; mn = dm.y * (float) m;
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
        float d, mn; scmin(r, kc, d, mn);
        const float2 ds = __half22float2(a.ds()[kc]);
        return d * ds.x * (float) s - mn * ds.y;
    }
    static __device__ __forceinline__ void deq32(const R& r, int kc, float (&w)[32]) {
        float d, mn; scmin(r, kc, d, mn);
        const int cw[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int b = (cw[j >> 2] >> (8 * (j & 3))) & 0xFF;
            w[j] = d * (float) ((b & 0xF) | (((r.h >> j) & 1) << 4)) - mn;
            w[j + 16] = d * (float) ((b >> 4) | (((r.h >> (j + 16)) & 1) << 4)) - mn;
        }
    }
};

// ----------------------------------------------------------------------------------------------- Q6_K
template <int K>
struct FQ6K {
    static constexpr int CPR = K / 32;
    struct R { int4 c; uint2 h; unsigned s; half d; };
    const uint8_t* ql; const uint8_t* qh; const int8_t* sc; const half* d;
    __host__ __device__ static FQ6K mk(const void* a, const void* b, const void* c, const void* e) { return {(const uint8_t*) a, (const uint8_t*) b, (const int8_t*) c, (const half*) e}; }
    template <bool S = true>
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        r.c = ldw<S>(reinterpret_cast<const int4*>(ql + row * (K / 2)) + kc);
        r.h = ldg_side(reinterpret_cast<const uint2*>(qh + row * (K / 4)) + kc);
        r.s = ldg_side(reinterpret_cast<const unsigned short*>(sc + row * (K / 16)) + kc);
        r.d = ldg_side(d + row * (K / 256) + (kc >> 3));
    }
    static __device__ __forceinline__ void codes(const R& r, int i, int& v0, int& v1) {  // int8 values 4i.. and 16+4i..
        const unsigned w = (i == 0 ? r.c.x : i == 1 ? r.c.y : i == 2 ? r.c.z : r.c.w);
        const unsigned u0 = (w & 0x0F0F0F0Fu) | (((r.h.x >> (2 * i)) & 0x03030303u) << 4);
        const unsigned u1 = ((w >> 4) & 0x0F0F0F0Fu) | (((r.h.y >> (2 * i)) & 0x03030303u) << 4);
        v0 = (int) __vsub4(u0, 0x20202020u); v1 = (int) __vsub4(u1, 0x20202020u);
    }
    __device__ __forceinline__ float dot(const R& r, Act<K> a, int kc) const {
        const int4* ap = reinterpret_cast<const int4*>(a.qs + kc * 32);
        const int4 x0 = ap[0], x1 = ap[1];
        const int lo[4] = {x0.x, x0.y, x0.z, x0.w}, hi[4] = {x1.x, x1.y, x1.z, x1.w};
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int v0, v1; codes(r, i, v0, v1);
            s0 = dp4a(v0, lo[i], s0); s1 = dp4a(v1, hi[i], s1);
        }
        const int sc0 = (int8_t) (r.s & 0xFF), sc1 = (int8_t) ((r.s >> 8) & 0xFF);
        return __half2float(r.d) * __low2float(a.ds()[kc]) * (float) (sc0 * s0 + sc1 * s1);
    }
    static __device__ __forceinline__ void deq32(const R& r, int, float (&w)[32]) {
        const float d = __half2float(r.d);
        const float d0 = d * (float) (int8_t) (r.s & 0xFF), d1 = d * (float) (int8_t) ((r.s >> 8) & 0xFF);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int v0, v1; codes(r, i, v0, v1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                w[4 * i + k] = d0 * (float) (int8_t) ((v0 >> (8 * k)) & 0xFF);
                w[16 + 4 * i + k] = d1 * (float) (int8_t) ((v1 >> (8 * k)) & 0xFF);
            }
        }
    }
};

// ----------------------------------------------------------------------------------------------- BF16
template <int K>
struct FBF16 {
    static constexpr int CPR = K / 32;
    struct R { int4 c[4]; };
    const uint16_t* w;
    __host__ __device__ static FBF16 mk(const void* a, const void*, const void*, const void*) { return {(const uint16_t*) a}; }
    template <bool S = true>
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        const int4* p = reinterpret_cast<const int4*>(w + row * K + kc * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) r.c[i] = ldw<S>(p + i);
    }
    static __device__ __forceinline__ float bf(const R& r, int j) {
        const int4& q = r.c[j >> 3];
        const unsigned u = (unsigned) ((j & 7) < 2 ? q.x : (j & 7) < 4 ? q.y : (j & 7) < 6 ? q.z : q.w);
        return __uint_as_float((j & 1) ? (u & 0xFFFF0000u) : (u << 16));
    }
    __device__ __forceinline__ float dotf(const R& r, const float* x, int kc) const {  // f32 activation (16 B aligned)
        const float4* xp = reinterpret_cast<const float4*>(x + kc * 32);
        float s = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float4 v = xp[q];
            s += bf(r, 4 * q) * v.x + bf(r, 4 * q + 1) * v.y + bf(r, 4 * q + 2) * v.z + bf(r, 4 * q + 3) * v.w;
        }
        return s;
    }
    __device__ __forceinline__ float dot(const R& r, Act<K> a, int kc) const {
        const int8_t* x = a.qs + kc * 32;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 32; ++j) s += bf(r, j) * (float) x[j];
        return __low2float(a.ds()[kc]) * s;
    }
    static __device__ __forceinline__ void deq32(const R& r, int, float (&w)[32]) {
#pragma unroll
        for (int j = 0; j < 32; ++j) w[j] = bf(r, j);
    }
};

// ----------------------------------------------------------------------------------------------- IQ3_XXS
// GGUF block (256 values, 98 B): half d | qs[64] grid codes | qs[64..96] scales_and_signs (4 B per 32 values:
// four 7-bit sign fields | 4-bit scale). iq3xxs_grid[] is 256 entries of 4 values (0..62, the 8-symbol alphabet
// {4,12,20,28,36,44,52,62}); value = d * (0.5 + ls) * 0.5 * grid * sign, the 8th sign of a field = parity of the
// 7 bits (ggml's unpack_ksigns). Device planes: codes [rows][K/4] (8 B per 32 values), meta [rows][K/8] (4 B per
// 32 values), d half [rows][K/256]. deq is bit-identical to llama.cpp's dequantize_row_iq3_xxs.
struct Iq3 { uint2 c; unsigned m; half d; };   // codes | scale+signs | block scale of one 32-value chunk
static __device__ unsigned mv_iq3_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};
__device__ __forceinline__ unsigned iq3g(unsigned idx) { return __ldg(&mv_iq3_grid[idx]); }
// 4 bytes of grid values -> per-byte sign flip (sign bit j of `sg` for value j; bytes < 128)
__device__ __forceinline__ int iq3_signed(unsigned g, unsigned sg, unsigned sel) {
    const int m = (int) __vcmpne4((int) (sg & sel), 0);
    return (int) __vsub4(g ^ (unsigned) m, (unsigned) m);
}
// the 7-bit sign field -> 8 sign bits: the 8th is the parity of the 7 (ggml ksigns / unpack_ksigns)
__device__ __forceinline__ unsigned iq3_signs(unsigned v) { return (v ^ ((__popc(v) & 1u) << 7)); }

// g = the 256-entry grid: global (iq3g, L1) or a block's shared-memory copy (the faster variant)
template <bool SM>
__device__ __forceinline__ float iq3_dot32_g(const Iq3& r, const int8_t* aqs, const half2* ads, int kc, const unsigned* g) {
    const int4* ap = reinterpret_cast<const int4*>(aqs + kc * 32);
    const int4 x0 = ap[0], x1 = ap[1];
    const int xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    int s = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned v = (r.m >> (7 * l)) & 127u;
        const unsigned sg = iq3_signs(v) * 0x01010101u;
        const unsigned cb = (l < 2 ? r.c.x : r.c.y) >> (16 * (l & 1));
        const unsigned g1 = SM ? g[cb & 0xFF] : iq3g(cb & 0xFF), g2 = SM ? g[(cb >> 8) & 0xFF] : iq3g((cb >> 8) & 0xFF);
        s = dp4a(iq3_signed(g1, sg, 0x08040201u), xw[2 * l], s);
        s = dp4a(iq3_signed(g2, sg, 0x80402010u), xw[2 * l + 1], s);
    }
    const float db = __half2float(r.d) * (0.5f + (float) (r.m >> 28)) * 0.5f;
    return db * __low2float(ads[kc]) * (float) s;
}
__device__ __forceinline__ float iq3_dot32(const Iq3& r, const int8_t* aqs, const half2* ads, int kc) {
    return iq3_dot32_g<false>(r, aqs, ads, kc, nullptr);
}
// the 32 values as floats, same operation order as ggml's dequantize_row_iq3_xxs (each value db * grid, then the sign)
__device__ __forceinline__ void iq3_deq32(const Iq3& r, float (&w)[32]) {
    const float db = __half2float(r.d) * (0.5f + (float) (r.m >> 28)) * 0.5f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned sg = iq3_signs((r.m >> (7 * l)) & 127u);
        const unsigned cb = (l < 2 ? r.c.x : r.c.y) >> (16 * (l & 1));
        const unsigned g1 = iq3g(cb & 0xFF), g2 = iq3g((cb >> 8) & 0xFF);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v1 = db * (float) (int) ((g1 >> (8 * j)) & 0xFF);
            const float v2 = db * (float) (int) ((g2 >> (8 * j)) & 0xFF);
            w[8 * l + j] = (sg >> j) & 1u ? -v1 : v1;
            w[8 * l + j + 4] = (sg >> (j + 4)) & 1u ? -v2 : v2;
        }
    }
}

// one GGUF block_iq3_xxs (98 B: half d | 64 code bytes | 32 scale/sign bytes) -> planes of one block
__device__ __forceinline__ void iq3_block_to_planes(const uint8_t* s, uint8_t* codes, uint8_t* meta, half* d) {
    // block_iq3_xxs: half d | uint8_t qs[96] = 64 code bytes | 32 scale/sign bytes. 98 B, so only 2-byte
    // alignment is guaranteed: copy through locals.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 v;
        memcpy(&v, s + 2 + j * 8, 8);
        *reinterpret_cast<uint2*>(codes + j * 8) = v;
        unsigned m;
        memcpy(&m, s + 66 + j * 4, 4);
        *reinterpret_cast<unsigned*>(meta + j * 4) = m;
    }
    uint16_t h;
    memcpy(&h, s, 2);
    *d = __ushort_as_half(h);
}

template <int K>
struct FIQ3XXS {
    static constexpr int CPR = K / 32;  // 32 values per chunk (8 code bytes + 4 scale/sign bytes)
    using R = Iq3;
    const uint8_t* codes; const uint8_t* meta; const half* d;
    __host__ __device__ static FIQ3XXS mk(const void* a, const void* b, const void* c, const void*) {
        return {(const uint8_t*) a, (const uint8_t*) b, (const half*) c};
    }
    template <bool S = true>
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        const uint2* p = reinterpret_cast<const uint2*>(codes + row * (K / 4)) + kc;
        r.c = ldw2<S>(p);
        r.m = ldg_side(reinterpret_cast<const unsigned*>(meta + row * (K / 8)) + kc);
        r.d = ldg_side(d + row * (K / 256) + (kc >> 3));
    }
    __device__ __forceinline__ float dot(const R& r, Act<K> a, int kc) const { return iq3_dot32(r, a.qs, a.ds(), kc); }
    static __device__ __forceinline__ void deq32(const R& r, int, float (&w)[32]) { iq3_deq32(r, w); }
};
// debug (-DMV_DOTREF): the decode dot of the formats with deq32 recomputed from deq32 and the same q8_1 activation
template <class F> struct HasDeq { static constexpr bool value = false; };
template <int K> struct HasDeq<FNV4<K>> { static constexpr bool value = true; };
template <int K> struct HasDeq<FIQ4NL<K>> { static constexpr bool value = true; };
template <int K> struct HasDeq<FIQ4XS<K>> { static constexpr bool value = true; };
template <int K> struct HasDeq<FQ5K<K>> { static constexpr bool value = true; };
template <int K> struct HasDeq<FQ6K<K>> { static constexpr bool value = true; };
template <int K> struct HasDeq<FBF16<K>> { static constexpr bool value = true; };
template <int K> struct HasDeq<FIQ3XXS<K>> { static constexpr bool value = true; };
template <class F, int K>
__device__ __forceinline__ float dot_ref(const typename F::R& r, Act<K> a, int kc) {
    float w[32];
    F::deq32(r, kc, w);
    const int8_t* x = a.qs + kc * 32;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) s += w[j] * (float) x[j];
    return __low2float(a.ds()[kc]) * s;
}

// formats that take f32 activations (dotf) where the caller has them
template <class F> struct F32Act { static constexpr bool value = false; };
template <int K> struct F32Act<FBF16<K>> { static constexpr bool value = true; };

// rows per warp so that RPW * CPR is a multiple of 32
__host__ __device__ constexpr int rpw_for(int cpr) { return cpr % 32 == 0 ? 1 : cpr % 16 == 0 ? 2 : cpr % 8 == 0 ? 4 : cpr % 4 == 0 ? 8 : 16; }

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
#ifdef MV_DOTREF
        float v;
        if constexpr (HasDeq<F>::value) v = dot_ref<F, K>(t.r[it], a, c % CPR); else v = f.dot(t.r[it], a, c % CPR);
#else
        const float v = f.dot(t.r[it], a, c % CPR);
#endif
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

// as tile_dot, with an f32 activation x[K] (formats with dotf)
template <class F, int K, int RPW>
__device__ __forceinline__ void tile_dotf(const F& f, const Tile<F, RPW>& t, const float* x, float (&out)[RPW]) {
    constexpr int CPR = F::CPR;
    const int lane = threadIdx.x & 31;
    if constexpr (CPR < 32 && 32 % CPR == 0) {  // short rows: a row's chunks sit in CPR consecutive lanes
#pragma unroll
        for (int it = 0; it < Tile<F, RPW>::ITER; ++it) {
            float v = f.dotf(t.r[it], x, (lane + 32 * it) % CPR);
#pragma unroll
            for (int o = CPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#pragma unroll
            for (int j = 0; j < 32 / CPR; ++j) {
                const int i = it * (32 / CPR) + j;
                if (i < RPW) out[i] = __shfl_sync(0xffffffffu, v, j * CPR);
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i) out[i] = 0.f;
#pragma unroll
    for (int it = 0; it < Tile<F, RPW>::ITER; ++it) {
        const int c = lane + 32 * it;
        const float v = f.dotf(t.r[it], x, c % CPR);
        const int rl = c / CPR;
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
