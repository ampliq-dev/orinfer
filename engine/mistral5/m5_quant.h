// m5_quant.h — host FP8 E4M3 block quantisation helpers (32-value blocks, power-of-two E8M0 scale).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace m5q {

inline float e8m0_to_f32(uint8_t e) {
    if (e == 0) { uint32_t u = 0x00400000u; float f; memcpy(&f, &u, 4); return f; }
    uint32_t u = (uint32_t) e << 23; float f; memcpy(&f, &u, 4); return f;
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) { const float v = (float) m * (1.f / 16777216.f); return s ? -v : v; }
    const uint32_t bits = (s << 31) | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &bits, 4); return f;
}
inline uint16_t f32_to_f16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u, exp = (u >> 23) & 0xffu, mant = u & 0x7fffffu;
    if (exp == 255u) return (uint16_t) (sign | 0x7c00u | (mant ? 0x200u : 0u));
    int e = (int) exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        uint32_t mm = mant | 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = (mm + (1u << (shift - 1))) >> shift;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) e << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

inline float fp8_decode(uint8_t b) {
    const unsigned s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
    if (e == 0) { const float v = (float) m * (1.f / 512.f); return s ? -v : v; }
    const uint32_t bits = (s << 31) | ((e + 120u) << 23) | (m << 20);
    float f; memcpy(&f, &bits, 4); return f;
}

inline uint8_t fp8_encode(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    const uint8_t sign = (uint8_t) ((u >> 24) & 0x80u);
    const float a = fabsf(x);
    if (!(a == a) || a >= 448.f) return (uint8_t) (sign | 0x7eu);
    if (a == 0.f) return sign;
    int expo; const float m = frexpf(a, &expo);   // a = m * 2^expo, m in [0.5,1)
    (void) m;
    const int e = expo - 1;                        // floor(log2(a))
    if (e < -6) {
        int q = (int) lrintf(a * 512.f);
        if (q >= 8) return (uint8_t) (sign | 0x08u);
        if (q < 0) q = 0;
        return (uint8_t) (sign | (uint8_t) q);
    }
    const float scaled = ldexpf(a, -e);            // [1,2)
    int mant = (int) lrintf((scaled - 1.f) * 8.f);
    int biased = e + 7;
    if (mant == 8) { mant = 0; ++biased; }
    if (biased >= 16) return (uint8_t) (sign | 0x7eu);
    return (uint8_t) (sign | (biased << 3) | mant);
}

// scale = smallest power of two >= maxabs/448 (E8M0 exponent); maxabs==0 -> exponent 0
inline uint8_t block_scale_e8m0(float maxabs) {
    if (!(maxabs > 0.f)) return 0;
    const float x = maxabs / 448.f;
    int ex; const float m = frexpf(x, &ex);
    const int ce = (m == 0.5f) ? (ex - 1) : ex;
    int e = 127 + ce;
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return (uint8_t) e;
}

}  // namespace m5q
