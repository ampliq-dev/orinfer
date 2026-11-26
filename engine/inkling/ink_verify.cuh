// ink_verify.cuh — multi-row verify path (R <= 8 consecutive tokens of one sequence) for speculative decoding.
//
// Every row is computed with exactly the decode kernels' arithmetic (ink_kernels.cuh): the same q8_1 activations
// quantized from f32, the same mv.cuh tile loads and dp4a dots, the same reduction trees, the same glue code,
// the same split attention. A weight tile is loaded once per call and dotted against each row's activation, so
// a row's result is bit-identical to the decode step of the same token at the same position (tested by
// `orinfer M vtest`). That is what makes greedy speculative output identical to plain greedy decode.
//
// Differences from decode, none of which touch a row's arithmetic:
// - short convolutions read the inputs of earlier rows of the call from their per-row buffers, older ones from
//   the conv ring; the ring is NOT written during the call (k_vr_commit writes the accepted rows afterwards);
// - K/V of all rows are written to the cache first (k_vr_kv), then attention runs per row (k_vr_attn) and reads
//   its own key from the cache (the decode kernel uses the same f16-rounded value from shared memory);
// - experts: the union of the rows' routed experts is built once (last router block); each expert's tiles are
//   loaded once and dotted against every (row, slot) that picked it;
// - s.pos is not advanced by the call (commit advances it by the number of accepted rows).
#pragma once
#include "ink_kernels.cuh"

namespace ink {
namespace vr {

constexpr int RMAX = 8;
constexpr int UMAX = RMAX * TOPK;  // expert-union entries
constexpr int NRING = 2048;        // feature ring rows (position mod NRING)
constexpr int NTAP = 4;            // DSpark target taps: inputs of visits 5, 23, 41 and the final norm output

// per-row scratch: one arena per row with identical layout; row r = row 0 + r * rs bytes
struct VP {
    Scr b;          // row 0 scratch; b.conv / b.pos are the engine's shared conv ring / position
    long rs;        // row stride (bytes)
    float* yraw;    // row 0 [E]: expert sum (raw input of the FFN-out conv)
    float* gub;     // row 0 [TOPK][FF]: SiTU values before quantization (k_vr_gu2)
    float* raw;     // [RMAX][NSLOT][C_TOT] raw conv inputs per row and slot (ring layout), for the commit
    const int* tok; // [RMAX] tokens of the call
    float* feat;    // [NRING][NTAP][E] feature ring or nullptr
    int* uexp; int* ucnt; int* upair; int* nu;  // expert union: [UMAX], [UMAX], [UMAX][RMAX] = row * TOPK + slot, [1]
    int R;          // rows in this call
    int xmin;       // > 0: attention ranges of at least xmin cached keys (row 0) go to k_vr_attn_x, shorter ones to
                    // k_vr_attn (both are launched; each returns at once for the other's calls)
};

template <class T> __device__ __forceinline__ T* rsh(T* p, long o) { return p ? (T*) ((char*) p + o) : p; }

__device__ __forceinline__ Scr rowS(const VP& V, int r) {
    Scr s = V.b;
    const long o = (long) r * V.rs;
#define VR_SH(f) s.f = rsh(s.f, o)
    VR_SH(cur); VR_SH(inpsa); VR_SH(ffn_inp); VR_SH(prelude); VR_SH(nb); VR_SH(po); VR_SH(in4); VR_SH(msg); VR_SH(ctl);
    VR_SH(actA); VR_SH(actO); VR_SH(actX); VR_SH(actC); VR_SH(ctlf); VR_SH(proj); VR_SH(qf); VR_SH(rf); VR_SH(sinks);
    VR_SH(part); VR_SH(oout); VR_SH(xf); VR_SH(cd); VR_SH(probs); VR_SH(ids); VR_SH(wts); VR_SH(ticket); VR_SH(actD);
    VR_SH(dn); VR_SH(actH); VR_SH(resnorm); VR_SH(logits); VR_SH(pred); VR_SH(bmax); VR_SH(bidx);
#undef VR_SH
    s.tok = const_cast<int*>(V.tok) + r;
    return s;
}

// conv input at lag l (1..3) for row r: an earlier row of the call (src0 = row 0 buffer, rsf = row stride in
// floats, idx = element) or the ring (part base, channel c) for positions before the call
__device__ __forceinline__ float hx(const float* src0, long rsf, long idx, int r, int l, const float* ring, int pos0, int c) {
    const int rr = r - l;
    return rr >= 0 ? src0[rr * rsf + idx] : ring[((pos0 + rr) & 3) * C_TOT + c];
}
// the value of decode's conv_step (h0 = lag 3, h1 = lag 2, h2 = lag 1), same expression
__device__ __forceinline__ float conv_val(float x, float h0, float h1, float h2, const float* w4, int c) {
    return w4[c * 4 + 0] * h0 + w4[c * 4 + 1] * h1 + w4[c * 4 + 2] * h2 + w4[c * 4 + 3] * x;
}


// ------------------------------------------------------------------------------------------ prepared dots
// PD<F>: f.dot(r, a, kc) split into prep(r, kc) (weight decoding, once per chunk) and dot(p, a, kc) (per activation
// row). The integer sums are the same exact integers (signed int8 weight words, dp4a), the float expression is
// token for token the format's own, so dot(prep(r, kc), a, kc) == f.dot(r, a, kc) bit for bit.
template <class F> struct PD {
    using P = typename F::R;
    static __device__ __forceinline__ P prep(const F&, const typename F::R& r, int) { return r; }
    template <int K> static __device__ __forceinline__ float dot(const F& f, const P& p, mv::Act<K> a, int kc) { return f.dot(p, a, kc); }
};
template <int K0> struct PD<mv::FNV4<K0>> {
    struct P { int w[8]; float s0, s1; };
    static __device__ __forceinline__ P prep(const mv::FNV4<K0>&, const typename mv::FNV4<K0>::R& r, int) {
        P p;
        const unsigned w[4] = {(unsigned) r.c.x, (unsigned) r.c.y, (unsigned) r.c.z, (unsigned) r.c.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned sel = w[i] >> (16 * h);
                const unsigned pos = mv::prmt(mv::pk4(0, 1, 2, 3), mv::pk4(4, 6, 8, 12), sel), neg = mv::prmt(mv::pk4(0, 1, 2, 3), mv::pk4(4, 6, 8, 12), sel & 0x7777u) ^ pos;
                p.w[4 * h + i] = (int) __vsub4(pos, neg);
            }
        p.s0 = mv::ue4m3(r.s & 0xFF); p.s1 = mv::ue4m3(r.s >> 8);
        return p;
    }
    template <int K> static __device__ __forceinline__ float dot(const mv::FNV4<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int4* ap = reinterpret_cast<const int4*>(a.qs + kc * 32);
        const int4 x0 = ap[0], x1 = ap[1];
        const int lo[4] = {x0.x, x0.y, x0.z, x0.w}, hi[4] = {x1.x, x1.y, x1.z, x1.w};
        int i0 = 0, i1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { i0 = __dp4a(p.w[i], lo[i], i0); i1 = __dp4a(p.w[4 + i], hi[i], i1); }
        return __low2float(a.ds()[kc]) * (p.s0 * (float) i0 + p.s1 * (float) i1);
    }
};
template <int K0> struct PD<mv::FQ4K<K0>> {
    struct P { int wl[4], wh[4]; int sc0, m0, sc1, m1; float dx, dy; };
    static __device__ __forceinline__ P prep(const mv::FQ4K<K0>&, const typename mv::FQ4K<K0>::R& r, int kc) {
        P p;
        const int g = (kc & 7) >> 1;
        const unsigned A = (unsigned) r.m.y, B = (unsigned) r.m.z, C = (unsigned) r.m.w;
        const int t0 = (2 * g) & 3, sh0 = 8 * t0, sh1 = sh0 + 8;
        const unsigned a0 = (A >> sh0) & 0xFF, b0 = (B >> sh0) & 0xFF, c0 = (C >> sh0) & 0xFF;
        const unsigned a1 = (A >> sh1) & 0xFF, b1 = (B >> sh1) & 0xFF, c1 = (C >> sh1) & 0xFF;
        const bool lo = g < 2;
        p.sc0 = lo ? (a0 & 63) : ((c0 & 0xF) | ((a0 >> 6) << 4));
        p.m0  = lo ? (b0 & 63) : ((c0 >> 4) | ((b0 >> 6) << 4));
        p.sc1 = lo ? (a1 & 63) : ((c1 & 0xF) | ((a1 >> 6) << 4));
        p.m1  = lo ? (b1 & 63) : ((c1 >> 4) | ((b1 >> 6) << 4));
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&r.m.x));
        p.dx = dmf.x; p.dy = dmf.y;
        const int w[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) { p.wl[i] = w[i] & 0x0F0F0F0F; p.wh[i] = (w[i] >> 4) & 0x0F0F0F0F; }
        return p;
    }
    template <int K> static __device__ __forceinline__ float dot(const mv::FQ4K<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int sb = kc >> 3, g = (kc & 7) >> 1, h = kc & 1;
        const int blo = sb * 8 + 2 * g;
        const int4* ap = reinterpret_cast<const int4*>(a.qs + blo * 32 + h * 16);
        const int4 xl = ap[0], xh = ap[2];
        const int al[4] = {xl.x, xl.y, xl.z, xl.w}, ah[4] = {xh.x, xh.y, xh.z, xh.w};
        int dl = 0, dh = 0, sl = 0, sh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dl = __dp4a(p.wl[i], al[i], dl); dh = __dp4a(p.wh[i], ah[i], dh);
            sl = __dp4a(0x01010101, al[i], sl); sh = __dp4a(0x01010101, ah[i], sh);
        }
        const float d8l = __low2float(a.ds()[blo]), d8h = __low2float(a.ds()[blo + 1]);
        return p.dx * (d8l * (float) (dl * p.sc0) + d8h * (float) (dh * p.sc1)) -
               p.dy * (d8l * (float) (sl * p.m0) + d8h * (float) (sh * p.m1));
    }
};
// 5-bit formats: the 32 values as 8 words of unsigned bytes 0..31
__device__ __forceinline__ void q5_words(const int4& c, unsigned h, int (&v)[8]) {
    const int w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int vh0 = h >> (4 * i), vh1 = h >> (16 + 4 * i);
        int v0 = w[i] & 0x0F0F0F0F;
        v0 |= (vh0 << 4) & 0x00000010; v0 |= (vh0 << 11) & 0x00001000;
        v0 |= (vh0 << 18) & 0x00100000; v0 |= (vh0 << 25) & 0x10000000;
        int v1 = (w[i] >> 4) & 0x0F0F0F0F;
        v1 |= (vh1 << 4) & 0x00000010; v1 |= (vh1 << 11) & 0x00001000;
        v1 |= (vh1 << 18) & 0x00100000; v1 |= (vh1 << 25) & 0x10000000;
        v[i] = v0; v[4 + i] = v1;
    }
}
__device__ __forceinline__ int dot8(const int (&v)[8], const int8_t* x) {
    const int4* ap = reinterpret_cast<const int4*>(x);
    const int4 x0 = ap[0], x1 = ap[1];
    const int lo[4] = {x0.x, x0.y, x0.z, x0.w}, hi[4] = {x1.x, x1.y, x1.z, x1.w};
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { s = __dp4a(v[i], lo[i], s); s = __dp4a(v[4 + i], hi[i], s); }
    return s;
}
template <int K0> struct PD<mv::FQ50<K0>> {
    struct P { int v[8]; float d; };
    static __device__ __forceinline__ P prep(const mv::FQ50<K0>&, const typename mv::FQ50<K0>::R& r, int) { P p; q5_words(r.c, r.h, p.v); p.d = __half2float(r.d); return p; }
    template <int K> static __device__ __forceinline__ float dot(const mv::FQ50<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int s = dot8(p.v, a.qs + kc * 32);
        const float2 ds = __half22float2(a.ds()[kc]);
        return p.d * (ds.x * (float) s - 16.f * ds.y);
    }
};
template <int K0> struct PD<mv::FQ5K<K0>> {
    struct P { int v[8]; float d, mn; };
    static __device__ __forceinline__ P prep(const mv::FQ5K<K0>&, const typename mv::FQ5K<K0>::R& r, int kc) { P p; q5_words(r.c, r.h, p.v); mv::FQ5K<K0>::scmin(r, kc, p.d, p.mn); return p; }
    template <int K> static __device__ __forceinline__ float dot(const mv::FQ5K<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int s = dot8(p.v, a.qs + kc * 32);
        const float2 ds = __half22float2(a.ds()[kc]);
        return p.d * ds.x * (float) s - p.mn * ds.y;
    }
};
__device__ __forceinline__ void nl_words(const int4& c, int (&v)[8]) {
    const int w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = mv::lut16((unsigned) w[i] & 0x0F0F0F0Fu, mv::pk4(-127, -104, -83, -65), mv::pk4(-49, -35, -22, -10), mv::pk4(1, 13, 25, 38), mv::pk4(53, 69, 89, 113)); v[4 + i] = mv::lut16(((unsigned) w[i] >> 4) & 0x0F0F0F0Fu, mv::pk4(-127, -104, -83, -65), mv::pk4(-49, -35, -22, -10), mv::pk4(1, 13, 25, 38), mv::pk4(53, 69, 89, 113)); }
}
template <int K0> struct PD<mv::FIQ4NL<K0>> {
    struct P { int v[8]; float d; };
    static __device__ __forceinline__ P prep(const mv::FIQ4NL<K0>&, const typename mv::FIQ4NL<K0>::R& r, int) { P p; nl_words(r.c, p.v); p.d = __half2float(r.d); return p; }
    template <int K> static __device__ __forceinline__ float dot(const mv::FIQ4NL<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int s = dot8(p.v, a.qs + kc * 32);
        return p.d * __low2float(a.ds()[kc]) * (float) s;
    }
};
template <int K0> struct PD<mv::FIQ4XS<K0>> {
    struct P { int v[8]; float d; };
    static __device__ __forceinline__ P prep(const mv::FIQ4XS<K0>&, const typename mv::FIQ4XS<K0>::R& r, int kc) { P p; nl_words(r.c, p.v); p.d = mv::FIQ4XS<K0>::scale(r, kc); return p; }
    template <int K> static __device__ __forceinline__ float dot(const mv::FIQ4XS<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int s = dot8(p.v, a.qs + kc * 32);
        return p.d * __low2float(a.ds()[kc]) * (float) s;
    }
};
template <int K0> struct PD<mv::FQ6K<K0>> {
    struct P { int v[8]; int sc0, sc1; float d; };
    static __device__ __forceinline__ P prep(const mv::FQ6K<K0>&, const typename mv::FQ6K<K0>::R& r, int) {
        P p;
#pragma unroll
        for (int i = 0; i < 4; ++i) mv::FQ6K<K0>::codes(r, i, p.v[i], p.v[4 + i]);
        p.sc0 = (int8_t) (r.s & 0xFF); p.sc1 = (int8_t) ((r.s >> 8) & 0xFF); p.d = __half2float(r.d);
        return p;
    }
    template <int K> static __device__ __forceinline__ float dot(const mv::FQ6K<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int4* ap = reinterpret_cast<const int4*>(a.qs + kc * 32);
        const int4 x0 = ap[0], x1 = ap[1];
        const int lo[4] = {x0.x, x0.y, x0.z, x0.w}, hi[4] = {x1.x, x1.y, x1.z, x1.w};
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { s0 = __dp4a(p.v[i], lo[i], s0); s1 = __dp4a(p.v[4 + i], hi[i], s1); }
        return p.d * __low2float(a.ds()[kc]) * (float) (p.sc0 * s0 + p.sc1 * s1);
    }
};

// mv::tile_dot / tile_dotf for NR activations at once (the first nr used), chunk loop outside, row loop inside:
// each chunk's registers die after its dots (the tile need not stay resident), and row r accumulates exactly as
// tile_dot does (same chunk order, same masked adds, same butterfly), so its result is bit-identical
template <class F, int K, int RPW, int NR>
__device__ __forceinline__ void tile_dot_rows(const F& f, const mv::Tile<F, RPW>& t, const int8_t* const (&a)[NR], int nr, float (&out)[RPW][NR]) {
    constexpr int CPR = F::CPR;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r) out[i][r] = 0.f;
#pragma unroll
    for (int it = 0; it < mv::Tile<F, RPW>::ITER; ++it) {
        const int c = lane + 32 * it;
        const int rl = c / CPR;
        const int lo = (32 * it) / CPR, hi = (32 * it + 31) / CPR;
        const typename PD<F>::P pp = PD<F>::prep(f, t.r[it], c % CPR);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r < nr) {
                const float v = PD<F>::template dot<K>(f, pp, mv::Act<K>{a[r]}, c % CPR);
#pragma unroll
                for (int i = 0; i < RPW; ++i)
                    if (i >= lo && i <= hi) out[i][r] += (rl == i) ? v : 0.f;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r < nr) {
#pragma unroll
                for (int o = 16; o; o >>= 1) out[i][r] += __shfl_xor_sync(0xffffffffu, out[i][r], o);
            }
        }
}
template <class F, int K, int RPW, int NR>
__device__ __forceinline__ void tile_dotf_rows(const F& f, const mv::Tile<F, RPW>& t, const float* const (&x)[NR], int nr, float (&out)[RPW][NR]) {
    constexpr int CPR = F::CPR;
    const int lane = threadIdx.x & 31;
    if constexpr (CPR < 32 && 32 % CPR == 0) {
#pragma unroll
        for (int it = 0; it < mv::Tile<F, RPW>::ITER; ++it) {
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                if (r < nr) {
                    float v = f.dotf(t.r[it], x[r], (lane + 32 * it) % CPR);
#pragma unroll
                    for (int o = CPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#pragma unroll
                    for (int j = 0; j < 32 / CPR; ++j) {
                        const int i = it * (32 / CPR) + j;
                        if (i < RPW) out[i][r] = __shfl_sync(0xffffffffu, v, j * CPR);
                    }
                }
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r) out[i][r] = 0.f;
#pragma unroll
    for (int it = 0; it < mv::Tile<F, RPW>::ITER; ++it) {
        const int c = lane + 32 * it;
        const int rl = c / CPR;
        const int lo = (32 * it) / CPR, hi = (32 * it + 31) / CPR;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r < nr) {
                const float v = f.dotf(t.r[it], x[r], c % CPR);
#pragma unroll
                for (int i = 0; i < RPW; ++i)
                    if (i >= lo && i <= hi) out[i][r] += (rl == i) ? v : 0.f;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r < nr) {
#pragma unroll
                for (int o = 16; o; o >>= 1) out[i][r] += __shfl_xor_sync(0xffffffffu, out[i][r], o);
            }
        }
}

// ------------------------------------------------------------------------------------------ glue
// expert sum of the previous visit (decode's finish_ffn first half), per row: yraw and the raw ring value
__global__ void __launch_bounds__(GT) k_vr_combine(VP V, int slot) {
    const int r = blockIdx.x;
    const Scr s = rowS(V, r);
    float w8[TOPK];
#pragma unroll
    for (int e = 0; e < TOPK; ++e) w8[e] = s.wts[e];
    float* yr = rsh(V.yraw, (long) r * V.rs);
    float* rw = V.raw + ((size_t) r * NSLOT + slot) * C_TOT + 2 * KVD + E;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = threadIdx.x + GT * k;
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < TOPK; ++e) a += w8[e] * s.dn[e * E + i];
        yr[i] = a; rw[i] = a;
    }
}

__device__ void vr_finish_ffn(const VP& V, const Scr& s, int r, int pos0, const float* conv_w, int slot) {
    float y[3];
    const float* ring = V.b.conv + (size_t) slot * CONV_RING * C_TOT + 2 * KVD + E;
    const float* yr = rsh(V.yraw, (long) r * V.rs);
    const long rsf = V.rs / 4;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = threadIdx.x + GT * k;
        const float a = yr[i];
        const float o = conv_val(a, hx(V.yraw, rsf, i, r, 3, ring, pos0, i), hx(V.yraw, rsf, i, r, 2, ring, pos0, i),
                                 hx(V.yraw, rsf, i, r, 1, ring, pos0, i), conv_w, i);
        y[k] = s.ffn_inp[i] + (a + o) * rsqrtf(5.f);
    }
    store3(s.cur, y);
}

// k_glue_a per row (grid = rows). GlueA's per-token pointers are row-0 pointers, shifted here.
// tap >= 0: store the visit input (= l_out of the previous visit) as DSpark target feature `tap`
__global__ void __launch_bounds__(GT) k_vr_glue_a(VP V, GlueA g, int tap) {
    __shared__ float sh[25 * 20];
    const int r = blockIdx.x;
    const Scr s = rowS(V, r);
    const long ro = (long) r * V.rs;
    const int pos0 = *V.b.pos;
    if (g.prev) { vr_finish_ffn(V, s, r, pos0, g.prev_conv_w, g.prev_slot); __syncthreads(); }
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
    if (tap >= 0 && V.feat) store3(V.feat + ((size_t) ((pos0 + r) % NRING) * NTAP + tap) * E, c);
    if (g.pass_reset) {
        float t[3] = {c[0], c[1], c[2]};
        rms3(t, sh);
        store3(rsh(g.po_out, ro), t);
        load3(c, s.prelude);
    }
    if (g.save_prelude) store3(s.prelude, c);
    store3(s.inpsa, c);
    float cn[3] = {c[0], c[1], c[2]};
    rms3(cn, sh);
    if (g.push_nb) store3(rsh(g.push_nb, ro), cn);
    const float* blk[4];
    for (int i = 0; i < 4; ++i) blk[i] = i < g.nblk ? rsh(g.blk[i], ro) : nullptr;
    float in[3][3];
    if (g.nq == 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) in[j][k] = c[k];
    } else if (g.nq == 1) {
        float o[1][3];
        depth_mix<1>(blk, g.nblk, cn, g.query, o, sh);
#pragma unroll
        for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) in[j][k] = o[0][k];
    } else {
        depth_mix<3>(blk, g.nblk, cn, g.query, in, sh);
    }
    if (g.looped) {
        float bo[3]; load3(bo, rsh(g.bank_out_nb, ro));
        float m[4][3];
        const float* bank[1] = {rsh(g.bank_nb, ro)};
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
            q8_store3(s.actA + j * ACT_E, x);
        }
    }
}

__global__ void __launch_bounds__(GT) k_vr_glue_c(VP V, GlueC g) {
    __shared__ float sh[25 * 5];
    const int r = blockIdx.x;
    const Scr s = rowS(V, r);
    const long ro = (long) r * V.rs;
    const int pos0 = *V.b.pos;
    float c[3];
    const float* ring = V.b.conv + (size_t) g.slot * CONV_RING * C_TOT + 2 * KVD;
    float* rw = V.raw + ((size_t) r * NSLOT + g.slot) * C_TOT + 2 * KVD;
    const long rsf = V.rs / 4;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = threadIdx.x + GT * k;
        const float x = s.oout[i];
        rw[i] = x;
        const float o = conv_val(x, hx(V.b.oout, rsf, i, r, 3, ring, pos0, i), hx(V.b.oout, rsf, i, r, 2, ring, pos0, i),
                                 hx(V.b.oout, rsf, i, r, 1, ring, pos0, i), g.post_conv_w, i);
        const float att = (x + o) * rsqrtf(5.f);
        c[k] = g.push ? att : s.inpsa[i] + att;
    }
    store3(s.ffn_inp, c);
    float cn[3] = {c[0], c[1], c[2]};
    rms3(cn, sh);
    const float* blk[4];
    for (int i = 0; i < 4; ++i) blk[i] = i < g.nblk ? rsh(g.blk[i], ro) : nullptr;
    float xm[1][3];
    depth_mix<1>(blk, g.nblk, cn, g.query, xm, sh);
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

// last visit's FFN finish (after k_vr_combine) + output mix + norm; feature tap 3 = final norm output
__global__ void __launch_bounds__(GT) k_vr_final(VP V, GlueF g) {
    __shared__ float sh[25 * 5];
    const int r = blockIdx.x;
    const Scr s = rowS(V, r);
    const long ro = (long) r * V.rs;
    const int pos0 = *V.b.pos;
    vr_finish_ffn(V, s, r, pos0, g.prev_conv_w, g.prev_slot);
    __syncthreads();
    float c[3]; load3(c, s.cur);
    rms3(c, sh);
    const float* blk[4];
    for (int i = 0; i < 4; ++i) blk[i] = rsh(g.blk[i], ro);
    float x[1][3];
    depth_mix<1>(blk, 4, c, g.query, x, sh);
    float y[3] = {x[0][0], x[0][1], x[0][2]};
    rms3(y, sh, g.norm);
    store3(s.resnorm, y);
    q8_store3(s.actH, y);
    if (V.feat) store3(V.feat + ((size_t) ((pos0 + r) % NRING) * NTAP + 3) * E, y);
}

// ------------------------------------------------------------------------------------------ matvecs
// k_mv for R rows: row r's activation / output = the row-0 pointers + r * rs (NR >= R rows compiled in)
template <class F, int K, int RPW, int NW, int NR>
__global__ void __launch_bounds__(NW * 32) k_vr_mv(F f, int rows, int seg1, int seg2, const int8_t* a0, const int8_t* a1,
                                                   const int8_t* a2, float* y, long rs, int R) {
    const int wg = blockIdx.x * NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    const int row0 = wg * RPW;
    const int8_t* a = row0 < seg1 ? a0 : (row0 < seg2 ? a1 : a2);
    const int8_t* ar[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) ar[r] = a + (long) r * rs;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, K, RPW>(f, row0, t);
    float out[RPW][NR];
    tile_dot_rows<F, K, RPW, NR>(f, t, ar, R, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (r >= R) break;
        float* yr = rsh(y, (long) r * rs);
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) yr[row0 + i] = out[i][r];
    }
}

// k_mvf for R rows (f32 activations, BF16 weights)
template <class F, int K, int RPW, int NW, int NR>
__global__ void __launch_bounds__(NW * 32) k_vr_mvf(F f, int rows, int seg1, int seg2, const float* a0, const float* a1,
                                                    const float* a2, float* y, long rs, int R) {
    const int wg = blockIdx.x * NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    const int row0 = wg * RPW;
    const float* a = row0 < seg1 ? a0 : (row0 < seg2 ? a1 : a2);
    const float* ar[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) ar[r] = rsh(a, (long) r * rs);
    mv::Tile<F, RPW> t;
    mv::tile_load<F, K, RPW>(f, row0, t);
    float out[RPW][NR];
    tile_dotf_rows<F, K, RPW, NR>(f, t, ar, R, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (r >= R) break;
        float* yr = rsh(y, (long) r * rs);
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) yr[row0 + i] = out[i][r];
    }
}

// k_mvf with one warp per row of the call (block = R warps, same weight tile per warp, decode's tile_dotf)
template <class F, int K, int RPW>
__global__ void __launch_bounds__(RMAX * 32) k_vr_mvf_w(F f, int rows, int seg1, int seg2, const float* a0, const float* a1,
                                                       const float* a2, float* y, long rs) {
    const int r = threadIdx.x >> 5;
    const int row0 = blockIdx.x * RPW;
    if (row0 >= rows) return;
    const float* a = rsh(row0 < seg1 ? a0 : (row0 < seg2 ? a1 : a2), (long) r * rs);
    mv::Tile<F, RPW> t;
    mv::tile_load<F, K, RPW>(f, row0, t);
    float out[RPW];
    mv::tile_dotf<F, K, RPW>(f, t, a, out);
    const int lane = threadIdx.x & 31;
    float* yr = rsh(y, (long) r * rs);
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i) yr[row0 + i] = out[i];
}

// attention input projection (k_mv_seg) for R rows
template <class F, int NW, int NR>
__device__ __forceinline__ void vr_seg_rows(const F& f, int lb, int rows, const int8_t* a, float* __restrict__ y, long rs, int R) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int wg = lb * NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    const int8_t* ar[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) ar[r] = a + (long) r * rs;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, (long) wg * RPW, t);
    float out[RPW][NR];
    tile_dot_rows<F, E, RPW, NR>(f, t, ar, R, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (r >= R) break;
        float* yr = rsh(y, (long) r * rs);
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) yr[wg * RPW + i] = out[i][r];
    }
}
template <int K, int NW, int NR>
__device__ __forceinline__ void vr_seg_rows_bf16(const mv::FBF16<K>& f, int lb, int rows, const int8_t* a, float* __restrict__ y, long rs, int R) {
    const int wg = lb * NW + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    constexpr int RPWB = mv::rpw_for(K / 32);
    for (int rr = 0; rr < RPWB; ++rr) {
        const int row = wg * RPWB + rr;
        if (row >= rows) return;
        float acc[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) acc[r] = 0.f;
        for (int kc = lane; kc < K / 32; kc += 32) {
            typename mv::FBF16<K>::R w;
            f.load(row, kc, w);
#pragma unroll
            for (int r = 0; r < NR; ++r)
                if (r < R) acc[r] += f.dot(w, mv::Act<K>{a + (long) r * rs}, kc);
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r >= R) break;
            const float v = warp_sum(acc[r]);
            if (lane == 0) rsh(y, (long) r * rs)[row] = v;
        }
    }
}
template <int NW, unsigned SET, int NR>
__global__ void __launch_bounds__(NW * 32) k_vr_seg(SegP P, long rs, int R) {
    int s = 0;
    while (s + 1 < P.nseg && (int) blockIdx.x >= P.blk0[s + 1]) ++s;
    const WQ& w = P.w[s];
    const int lb = blockIdx.x - P.blk0[s];
    const int8_t* a = P.a[P.act[s]];
    float* y = P.y + P.row0[s];
    if constexpr ((SET & (1u << F_Q8_0)) != 0) if (w.fmt == F_Q8_0) { vr_seg_rows<mv::FQ8<E>, NW, NR>(mv::FQ8<E>::mk(w.p[0], w.p[1], 0, 0), lb, w.rows, a, y, rs, R); return; }
    if constexpr ((SET & (1u << F_Q6_K)) != 0) if (w.fmt == F_Q6_K) { vr_seg_rows<mv::FQ6K<E>, NW, NR>(mv::FQ6K<E>::mk(w.p[0], w.p[1], w.p[2], w.p[3]), lb, w.rows, a, y, rs, R); return; }
    if constexpr ((SET & (1u << F_Q5_K)) != 0) if (w.fmt == F_Q5_K) { vr_seg_rows<mv::FQ5K<E>, NW, NR>(mv::FQ5K<E>::mk(w.p[0], w.p[1], w.p[2], 0), lb, w.rows, a, y, rs, R); return; }
    if constexpr ((SET & (1u << F_BF16)) != 0) if (w.fmt == F_BF16) { vr_seg_rows_bf16<E, NW, NR>(mv::FBF16<E>::mk(w.p[0], 0, 0, 0), lb, w.rows, a, y, rs, R); return; }
}

// loop controller gain/forget (k_ctrl_gf) for R rows
template <class F, int NW, int GPW, int NR>
__global__ void __launch_bounds__(NW * 32) k_vr_ctrl_gf(F f, int c0, int nc, VP V, const float* w0, const float* w1, const float* w2) {
    constexpr int RPW = mv::rpw_for(F::CPR), AB = 80;
    __shared__ __align__(16) int8_t act[RMAX][4][AB];
    __shared__ __align__(16) float actf[RMAX][4][CTRL_R];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int R = V.R;
    for (int t = warp; t < R * nc * 2; t += NW) {
        const int r = t / (nc * 2), tt = t % (nc * 2);
        const int c = tt >> 1, gidx = tt & 1;
        const Scr s = rowS(V, r);
        const float v = s.cd[(c0 + c) * CTRL_R + gidx * 32 + lane];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.f;
        const int q = amax == 0.f ? 0 : (int) roundf(v / d);
        const float sum = warp_sum((float) q);
        act[r][c][gidx * 32 + lane] = (int8_t) q;
        actf[r][c][gidx * 32 + lane] = v;
        if (lane == 0) reinterpret_cast<half2*>(&act[r][c][CTRL_R])[gidx] = __floats2half2_rn(d, d * sum);
    }
    __syncthreads();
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
        const int row0 = (wg0 + gi * nwarps) * RPW;
        if (row0 >= nc * 2 * E) break;
        const int c = row0 / (2 * E);
        const int ch0 = (row0 % (2 * E)) / 2;
        #pragma unroll 1
        for (int r = 0; r < R; ++r) {  // the tile is one chunk per lane here: keep it resident
            const Scr s = rowS(V, r);
            float out[RPW];
            if constexpr (mv::F32Act<F>::value) mv::tile_dotf<F, CTRL_R, RPW>(f, t[gi], actf[r][c], out);
            else mv::tile_dot<F, CTRL_R, RPW>(f, t[gi], mv::Act<CTRL_R>{act[r][c]}, out);
#pragma unroll
            for (int j = 0; j < RPW / 2; ++j) {
                if (lane == j) {
                    const int cc = c0 + c, i = ch0 + j;
                    const float x = s.in4[cc * E + i], m = s.msg[cc * E + i];
                    s.ctl[cc * E + i] = x - tanhf(out[2 * j + 1]) * x + tanhf(out[2 * j]) * m;
                }
            }
        }
    }
}
// controller outputs -> RMS norm (weights w[j]) -> q8_1 (decode k_ctrl_gf's last block), one block per row
__global__ void __launch_bounds__(GT) k_vr_ctrl_fin(VP V, int c0, int nc, const float* w0, const float* w1, const float* w2) {
    __shared__ float sh[25 * 3];
    const float* ws[3] = {w0, w1, w2};
    const Scr s = rowS(V, blockIdx.x);
    float x[3][3], ss[3] = {0.f, 0.f, 0.f};
    for (int j = 0; j < nc; ++j) {
#pragma unroll
        for (int k = 0; k < 3; ++k) { x[j][k] = __ldcg(s.ctl + (c0 + j) * E + threadIdx.x + GT * k); ss[j] += x[j][k] * x[j][k]; }
    }
    bsum<3>(ss, sh);
    for (int j = 0; j < nc; ++j) {
        const float rr = rsqrtf(ss[j] / E + EPS);
        float y[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) y[k] = x[j][k] * rr * ws[j][threadIdx.x + GT * k];
        if (c0 == 3) { store3(s.xf, y); q8_store3(s.actX, y); }
        else q8_store3(s.actA + j * ACT_E, y);
    }
}

// ------------------------------------------------------------------------------------------ router + union
// k_router for R rows: weights loaded once per warp; the last block picks each row's top-8 (decode's code) and
// builds the expert union (first-appearance order over rows, then slots)
__global__ void __launch_bounds__(192) k_vr_router(const float* __restrict__ W, const float* __restrict__ bias, VP V) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 2 + warp / 3, part = warp % 3;
    const float4* w = reinterpret_cast<const float4*>(W + (size_t) row * E + part * 768);
    float4 wv[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) wv[i] = __ldg(w + lane + 32 * i);
    __shared__ float pr[RMAX][6];
    const int R = V.R;
    for (int r = 0; r < R; ++r) {
        const Scr s = rowS(V, r);
        const float4* x = reinterpret_cast<const float4*>(s.xf + part * 768);
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const float4 xv = x[lane + 32 * i];
            a += wv[i].x * xv.x + wv[i].y * xv.y + wv[i].z * xv.z + wv[i].w * xv.w;
        }
        a = warp_sum(a);
        if (lane == 0) pr[r][warp] = a;
    }
    __syncthreads();
    if (threadIdx.x < 2 * R) {
        const int r = threadIdx.x >> 1, j = threadIdx.x & 1;
        const Scr s = rowS(V, r);
        const float z = pr[r][j * 3] + pr[r][j * 3 + 1] + pr[r][j * 3 + 2];
        s.probs[blockIdx.x * 2 + j] = 1.f / (1.f + __expf(-z));
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(V.b.ticket, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    __shared__ int sids[RMAX][TOPK];
    for (int r = warp; r < R; r += 6) {
        const Scr s = rowS(V, r);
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
        if (lane == 0) {
            float w8[TOPK], sum = 0.f;
            for (int k = 0; k < TOPK; ++k) { w8[k] = __ldcg(s.probs + ids[k]); sum += w8[k]; }
            for (int k = 0; k < TOPK; ++k) { s.ids[k] = ids[k]; s.wts[k] = w8[k] / (sum + 1e-20f) * W_SCALE; sids[r][k] = ids[k]; }
        }
    }
    __shared__ int slot_of[NEXP], nus;
    for (int e = threadIdx.x; e < NEXP; e += 192) slot_of[e] = 0;
    if (threadIdx.x == 0) nus = 0;
    __syncthreads();
    if (threadIdx.x < R * TOPK) slot_of[sids[threadIdx.x / TOPK][threadIdx.x % TOPK]] = 1;
    __syncthreads();
    for (int e = threadIdx.x; e < NEXP; e += 192)
        if (slot_of[e]) { const int u = atomicAdd(&nus, 1); V.uexp[u] = e; V.ucnt[u] = 0; slot_of[e] = u; }
    __syncthreads();
    if (threadIdx.x < R * TOPK) {
        const int r = threadIdx.x / TOPK, k = threadIdx.x % TOPK, u = slot_of[sids[r][k]];
        const int p = atomicAdd(&V.ucnt[u], 1);
        V.upair[u * RMAX + p] = r * TOPK + k;
    }
    if (threadIdx.x == 0) { *V.nu = nus; V.b.ticket[0] = 0; }
}

// ------------------------------------------------------------------------------------------ experts
// gate_up: block (32-activation group, union entry u); tiles loaded once, dotted for every (row, slot) of u
template <class F, int MINB, int NR>
__global__ void __launch_bounds__(GU_NW * 32, MINB) k_vr_gu(F f, const int8_t* __restrict__ actX0, int8_t* actD0, long rs, const int* __restrict__ uexp,
                                                           const int* __restrict__ ucnt, const int* __restrict__ upair, const int* __restrict__ nu,
                                                           const float* es) {
    constexpr int RPW = 4;
    static_assert(mv::rpw_for(F::CPR) == 4, "gate_up rows are [g g u u] per warp");
    const int u = blockIdx.y;
    if (u >= *nu) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * GU_NW + warp;
    const int ex = uexp[u], np = ucnt[u];
    const long row0 = (long) ex * 2 * FF + wg * RPW;
    const int8_t* ar[NR];
#pragma unroll
    for (int p = 0; p < NR; ++p) ar[p] = actX0 + (long) (upair[u * RMAX + (p < np ? p : 0)] / TOPK) * rs;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, row0, t);
    float out[RPW][NR];
    tile_dot_rows<F, E, RPW, NR>(f, t, ar, np, out);
    __shared__ float v[NR][32];
    const float sc = es ? es[ex] : 1.f;
#pragma unroll
    for (int p = 0; p < NR; ++p) {
        if (p >= np) break;
        if (lane < 2) {
            const float g = sc * (lane ? out[1][p] : out[0][p]), uu = sc * (lane ? out[3][p] : out[2][p]);
            v[p][2 * warp + lane] = SITU_B * tanhf(g / SITU_B) / (1.f + __expf(-g)) * SITU_LB * tanhf(uu / SITU_LB);
        }
    }
    __syncthreads();
    for (int p = warp; p < np; p += GU_NW) {
        const int pr = upair[u * RMAX + p], r = pr / TOPK, slot = pr % TOPK;
        const float x = v[p][lane];
        const float amax = warp_max(fabsf(x));
        const float d = amax / 127.f;
        const int q = amax == 0.f ? 0 : (int) roundf(x / d);
        const float sum = warp_sum((float) q);
        int8_t* dst = actD0 + (long) r * rs + slot * ACT_D;
        dst[blockIdx.x * 32 + lane] = (int8_t) q;
        if (lane == 0) reinterpret_cast<half2*>(dst + FF)[blockIdx.x] = __floats2half2_rn(d, d * sum);
    }
}

// gate_up with small blocks: NW warps (2 activations each) per block, SiTU values in f32 to gub[row][slot][FF];
// k_vr_q8act then quantizes each 32-group exactly as k_exp_gu's warp 0 does
template <class F, int NW, int NR>
__global__ void __launch_bounds__(NW * 32) k_vr_gu2(F f, const int8_t* __restrict__ actX0, float* gub0, long rs, const int* __restrict__ uexp,
                                                    const int* __restrict__ ucnt, const int* __restrict__ upair, const int* __restrict__ nu,
                                                    const float* es) {
    constexpr int RPW = 4;
    static_assert(mv::rpw_for(F::CPR) == 4, "gate_up rows are [g g u u] per warp");
    const int u = blockIdx.y;
    if (u >= *nu) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * NW + warp;
    const int ex = uexp[u], np = ucnt[u];
    const long row0 = (long) ex * 2 * FF + wg * RPW;
    const int8_t* ar[NR];
#pragma unroll
    for (int p = 0; p < NR; ++p) ar[p] = actX0 + (long) (upair[u * RMAX + (p < np ? p : 0)] / TOPK) * rs;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, row0, t);
    float out[RPW][NR];
    tile_dot_rows<F, E, RPW, NR>(f, t, ar, np, out);
    const float sc = es ? es[ex] : 1.f;
#pragma unroll
    for (int p = 0; p < NR; ++p) {
        if (p >= np) break;
        if (lane < 2) {
            const int pr = upair[u * RMAX + p];
            const float g = sc * (lane ? out[1][p] : out[0][p]), uu = sc * (lane ? out[3][p] : out[2][p]);
            gub0[(long) (pr / TOPK) * (rs / 4) + (pr % TOPK) * FF + 2 * wg + lane] =
                SITU_B * tanhf(g / SITU_B) / (1.f + __expf(-g)) * SITU_LB * tanhf(uu / SITU_LB);
        }
    }
}
// grid (FF / 32, R * TOPK), 32 threads
__global__ void __launch_bounds__(32) k_vr_q8act(const float* gub0, int8_t* actD0, long rs) {
    const int r = blockIdx.y / TOPK, slot = blockIdx.y % TOPK, lane = threadIdx.x;
    const float x = gub0[(long) r * (rs / 4) + slot * FF + blockIdx.x * 32 + lane];
    const float amax = warp_max(fabsf(x));
    const float d = amax / 127.f;
    const int q = amax == 0.f ? 0 : (int) roundf(x / d);
    const float sum = warp_sum((float) q);
    int8_t* dst = actD0 + (long) r * rs + slot * ACT_D;
    dst[blockIdx.x * 32 + lane] = (int8_t) q;
    if (lane == 0) reinterpret_cast<half2*>(dst + FF)[blockIdx.x] = __floats2half2_rn(d, d * sum);
}

template <class F, int NW, int NR>
__global__ void __launch_bounds__(NW * 32) k_vr_dn(F f, const int8_t* __restrict__ actD0, float* dn0, long rs, const int* __restrict__ uexp,
                                                   const int* __restrict__ ucnt, const int* __restrict__ upair, const int* __restrict__ nu, const float* es) {
    constexpr int RPW = 8;
    static_assert(mv::rpw_for(F::CPR) == 8, "down: 8 rows per warp");
    const int u = blockIdx.y;
    if (u >= *nu) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * NW + warp;
    if (wg * RPW >= E) return;
    const int ex = uexp[u], np = ucnt[u];
    const long row0 = (long) ex * E + wg * RPW;
    const int8_t* ar[NR];
#pragma unroll
    for (int p = 0; p < NR; ++p) { const int pr = upair[u * RMAX + (p < np ? p : 0)]; ar[p] = actD0 + (long) (pr / TOPK) * rs + (pr % TOPK) * ACT_D; }
    mv::Tile<F, RPW> t;
    mv::tile_load<F, FF, RPW>(f, row0, t);
    float out[RPW][NR];
    tile_dot_rows<F, FF, RPW, NR>(f, t, ar, np, out);
    const float sc = es ? es[ex] : 1.f;
#pragma unroll
    for (int p = 0; p < NR; ++p) {
        if (p >= np) break;
        const int pr = upair[u * RMAX + p];
        float* d = dn0 + (long) (pr / TOPK) * (rs / 4) + (pr % TOPK) * E + wg * RPW;
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) d[i] = sc * out[i][p];
    }
}

// ------------------------------------------------------------------------------------------ attention
// K and V of every row (decode k_attn's warp-3 prologue): conv over earlier rows / the ring, dynamic taps,
// clip / rms, f16 into the cache at the row's position; the raw inputs into V.raw. grid (HKV, R), 32 threads
__global__ void __launch_bounds__(32) k_vr_kv(VP V, AttnL a) {
    const int kvh = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    const Scr s = rowS(V, r);
    const int pos0 = *V.b.pos, pos = pos0 + r;
    const int kslot = a.swa ? pos % SWA_RING : pos;
    const float* st = V.b.conv + (size_t) a.slot * CONV_RING * C_TOT;
    float* rw = V.raw + ((size_t) r * NSLOT + a.slot) * C_TOT;
    const long rsf = V.rs / 4;
#pragma unroll
    for (int isv = 0; isv < 2; ++isv) {
        const int base = isv ? a.v_off : CAT_K;
        const float* w4 = isv ? a.v_conv : a.k_conv;
        const float* sst = st + (isv ? KVD : 0);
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
            rw[(isv ? KVD : 0) + c] = x;
            const float h0 = hx(V.b.proj, rsf, base + c, r, 3, sst, pos0, c), h1 = hx(V.b.proj, rsf, base + c, r, 2, sst, pos0, c),
                        h2 = hx(V.b.proj, rsf, base + c, r, 1, sst, pos0, c);
            float win[4];
            float o = conv_val(x, h0, h1, h2, w4, c);
            win[0] = x; win[1] = h2; win[2] = h1; win[3] = h0;
            if (!a.swa) o += win[0] * dyn[0] + win[1] * dyn[1] + win[2] * dyn[2] + win[3] * dyn[3];
            v[i] = (x + o) * (a.swa ? rsqrtf(5.f) : (1.f / 3.f));
            ss += v[i] * v[i];
        }
        ss = warp_sum(ss);
        const float f = isv ? rsqrtf(ss / HD + EPS) : QK_CLIP / fmaxf(sqrtf(ss), QK_CLIP);
        const half2 h01 = __floats2half2_rn(v[0] * f, v[1] * f), h23 = __floats2half2_rn(v[2] * f, v[3] * f);
        half2* dst = reinterpret_cast<half2*>((isv ? a.V : a.K) + (size_t) kslot * KVD + kvh * HD + lane * 4);
        dst[0] = h01; dst[1] = h23;
    }
}

// the last split of kv head kvh for one row: merge the splits with the zero sink, gate, quantize
__device__ __forceinline__ void vr_attn_merge(const Scr& s, int kvh) {
    const int lane = threadIdx.x & 31, d = threadIdx.x;
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const int hh = kvh * 3 + h, i = hh * HD + d;
        float M = 0.f;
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
}


// decode k_attn for row r of the call; the current key / value come from the cache (k_vr_kv). MERGE: the last split
// merges here (one row per block); else the caller merges (all rows in one block)
template <bool MERGE>
__device__ __forceinline__ void vr_attn_row(const VP& V, const AttnL& a, int r) {
    const int kvh = blockIdx.x, sp = blockIdx.y;
    const Scr s = rowS(V, r);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = *V.b.pos + r;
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
        float rr = lane < NREL ? s.proj[CAT_R + h * NREL + lane] * a.rel_clip[h * NREL + lane] : 0.f;
        const float rn = sqrtf(warp_sum(rr * rr));
        rr = rr * (REL_CLIP / fmaxf(rn, REL_CLIP)) * tau;
        if (lane < NREL) sr[warp][lane] = rr;
        if (lane == 0) ssk[warp] = s.proj[CAT_S + h];
    } else {
        const int kslot = a.swa ? pos % SWA_RING : pos;
        const half2* kp = reinterpret_cast<const half2*>(a.K + (size_t) kslot * KVD + kvh * HD + lane * 4);
        const half2* vp = reinterpret_cast<const half2*>(a.V + (size_t) kslot * KVD + kvh * HD + lane * 4);
        const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]), v01 = __half22float2(vp[0]), v23 = __half22float2(vp[1]);
        skc[lane * 4 + 0] = k01.x; skc[lane * 4 + 1] = k01.y; skc[lane * 4 + 2] = k23.x; skc[lane * 4 + 3] = k23.y;
        svc[lane * 4 + 0] = v01.x; svc[lane * 4 + 1] = v01.y; svc[lane * 4 + 2] = v23.x; svc[lane * 4 + 3] = v23.y;
    }
    __syncthreads();
    const int first = a.swa ? max(0, pos - (NSWA - 1)) : 0;
    const int n = pos - first;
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
    if constexpr (!MERGE) { __syncthreads(); return; }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(s.ticket + 4 + kvh, 1) == NSPLIT - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    vr_attn_merge(s, kvh);
    if (threadIdx.x == 0) s.ticket[4 + kvh] = 0;
}

// cached keys row 0 of the call attends to (k_vr_attn / k_vr_attn_x choice, block-uniform)
__device__ __forceinline__ int vr_nkeys(const VP& V, const AttnL& a) { const int p = *V.b.pos; return a.swa ? min(p, NSWA - 1) : p; }
__global__ void __launch_bounds__(128) k_vr_attn(VP V, AttnL a) {   // grid (HKV, NSPLIT, R)
    if (V.xmin > 0 && vr_nkeys(V, a) >= V.xmin) return;
    vr_attn_row<true>(V, a, blockIdx.z);
}
// all rows of the call in one block per (kv head, split): later rows find the keys in L1. grid (HKV, NSPLIT)
__global__ void __launch_bounds__(128) k_vr_attn_m(VP V, AttnL a) {
    for (int r = 0; r < V.R; ++r) vr_attn_row<false>(V, a, r);
    __shared__ int lastm;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) lastm = atomicAdd(V.b.ticket + 4 + blockIdx.x, 1) == NSPLIT - 1;
    __syncthreads();
    if (!lastm) return;
    __threadfence();
    for (int r = 0; r < V.R; ++r) vr_attn_merge(rowS(V, r), blockIdx.x);
    if (threadIdx.x == 0) V.b.ticket[4 + blockIdx.x] = 0;
}

// Shared-read attention: one block per (kv head, split) for all R rows of the call, 4 warps per row (block 128 R).
// Warp w of row r is decode k_attn's warp w of the block (kvh, sp) of that row's own decode step: the same split
// bounds (from the row's position), the same keys in the same order (j0_r + w, + 4, ...), the same per-key
// arithmetic (visit_key copied from k_attn), the same 4-warp merge and the same last-split merge, so a row's result
// is bit-identical to its decode step. What changes is only where a key comes from: the block stages the union of the
// rows' key ranges for this split through shared memory in tiles of TK keys (cp.async, double-buffered), so a key is
// read from DRAM once per call instead of once per row. grid (HKV, NSPLIT), block 128 R, dynamic smem attn_s_smem(R).
constexpr int TK = 32;   // keys per tile
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(a), "l"(src));
}
struct alignas(16) AttnSm {   // per-row prologue values (16-byte multiple: float4 access, tiles after it)
    float sq[3][HD], skc[HD], svc[HD], sr[3][NREL], ssk[3];
};
__host__ __device__ constexpr size_t attn_s_tiles() { return (size_t) 2 * 2 * TK * HD * sizeof(half); }   // [buf][K|V][TK][HD]
__host__ __device__ constexpr size_t attn_s_merge(int R) { return (size_t) R * (4 * 3 * 2 + 4 * 3 * HD) * sizeof(float); }
__host__ __device__ constexpr size_t attn_s_smem(int R) {
    return (size_t) R * sizeof(AttnSm) + (attn_s_tiles() > attn_s_merge(R) ? attn_s_tiles() : attn_s_merge(R));
}
// vr_attn_merge with the thread index d (0..127) of the row's warp group
__device__ __forceinline__ void vr_attn_merge_d(const Scr& s, int kvh, int d) {
    const int lane = d & 31;
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const int hh = kvh * 3 + h, i = hh * HD + d;
        float M = 0.f;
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
}
template <int NR>
__global__ void __launch_bounds__(128 * NR) k_vr_attn_s(VP V, AttnL a) {
    extern __shared__ __align__(16) char smraw[];
    const int kvh = blockIdx.x, sp = blockIdx.y;
    const int R = V.R, r = threadIdx.x >> 7, t = threadIdx.x & 127;
    const int warp = t >> 5, lane = threadIdx.x & 31;
    AttnSm* rs = reinterpret_cast<AttnSm*>(smraw);
    AttnSm& S = rs[r];
    half* tiles = reinterpret_cast<half*>(smraw + R * sizeof(AttnSm));
    const Scr s = rowS(V, r);
    const int pos0 = *V.b.pos, pos = pos0 + r;
    const float scale = rsqrtf((float) HD);
    // prologue of row r (vr_attn_row)
    if (warp < 3) {
        const float tau = a.swa ? 1.f : 1.f + LOG_ALPHA * logf(fmaxf(1.f, (pos + 1.f) / LOG_FLOOR));
        const int h = kvh * 3 + warp;
        float4 q = reinterpret_cast<const float4*>(s.proj + CAT_Q + h * HD)[lane];
        const float4 cs = reinterpret_cast<const float4*>(a.q_clip + h * HD)[lane];
        q.x *= cs.x; q.y *= cs.y; q.z *= cs.z; q.w *= cs.w;
        const float n = sqrtf(warp_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w));
        const float f = QK_CLIP / fmaxf(n, QK_CLIP) * tau * scale;
        q.x *= f; q.y *= f; q.z *= f; q.w *= f;
        reinterpret_cast<float4*>(S.sq[warp])[lane] = q;
        float rr = lane < NREL ? s.proj[CAT_R + h * NREL + lane] * a.rel_clip[h * NREL + lane] : 0.f;
        const float rn = sqrtf(warp_sum(rr * rr));
        rr = rr * (REL_CLIP / fmaxf(rn, REL_CLIP)) * tau;
        if (lane < NREL) S.sr[warp][lane] = rr;
        if (lane == 0) S.ssk[warp] = s.proj[CAT_S + h];
    } else {
        const int kslot = a.swa ? pos % SWA_RING : pos;
        const half2* kp = reinterpret_cast<const half2*>(a.K + (size_t) kslot * KVD + kvh * HD + lane * 4);
        const half2* vp = reinterpret_cast<const half2*>(a.V + (size_t) kslot * KVD + kvh * HD + lane * 4);
        const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]), v01 = __half22float2(vp[0]), v23 = __half22float2(vp[1]);
        S.skc[lane * 4 + 0] = k01.x; S.skc[lane * 4 + 1] = k01.y; S.skc[lane * 4 + 2] = k23.x; S.skc[lane * 4 + 3] = k23.y;
        S.svc[lane * 4 + 0] = v01.x; S.svc[lane * 4 + 1] = v01.y; S.svc[lane * 4 + 2] = v23.x; S.svc[lane * 4 + 3] = v23.y;
    }
    // this row's split bounds (decode k_attn at position pos) and the union over the rows (block-uniform)
    auto bounds = [&](int p, int& j0, int& j1) {
        const int first = a.swa ? max(0, p - (NSWA - 1)) : 0;
        const int n = p - first;
        const int chunk = (n + NSPLIT - 1) / NSPLIT;
        j0 = first + sp * chunk; j1 = min(j0 + chunk, p);
    };
    int j0, j1;
    bounds(pos, j0, j1);
    int lo = 1 << 30, hi = 0;
    for (int rr = 0; rr < R; ++rr) { int b0, b1; bounds(pos0 + rr, b0, b1); if (b0 < b1) { lo = min(lo, b0); hi = max(hi, b1); } }
    // tile loader: keys [k0, k0 + TK) of this kv head (K and V, 256 B each) into buffer b; 16 B per thread step
    auto load_tile = [&](int k0, int b) {
        half* dk = tiles + (size_t) b * 2 * TK * HD;
        half* dv = dk + TK * HD;
        for (int c = threadIdx.x; c < TK * 16 * 2; c += 128 * R) {
            const int isv = c >= TK * 16, cc = isv ? c - TK * 16 : c, key = cc >> 4, part = cc & 15;
            const int j = k0 + key;
            if (j < hi) {
                const int slot = a.swa ? j % SWA_RING : j;
                cp16((isv ? dv : dk) + key * HD + part * 8, (isv ? a.V : a.K) + (size_t) slot * KVD + kvh * HD + part * 8);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    const int ntile = hi > lo ? (hi - lo + TK - 1) / TK : 0;
    if (ntile > 0) load_tile(lo, 0);
    __syncthreads();
    float q[3][4], Rq[3], sink[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const float4 qv = reinterpret_cast<const float4*>(S.sq[h])[lane];
        q[h][0] = qv.x; q[h][1] = qv.y; q[h][2] = qv.z; q[h][3] = qv.w;
        Rq[h] = lane < NREL ? S.sr[h][lane] : 0.f;
        sink[h] = S.ssk[h];
    }
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0.f, 0.f, 0.f}, acc[3][4] = {};
    float (&R_)[3] = Rq;
    auto visit_key = [&](float2 k01, float2 k23, float2 v01, float2 v23, int dist) {
        const float tt = lane < NREL ? a.table[dist * NREL + lane] : 0.f;
        float sc[3];
#pragma unroll
        for (int h = 0; h < 3; ++h)
            sc[h] = warp_sum(q[h][0] * k01.x + q[h][1] * k01.y + q[h][2] * k23.x + q[h][3] * k23.y + R_[h] * tt) - sink[h];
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
        const float4 kv = reinterpret_cast<const float4*>(S.skc)[lane], vv = reinterpret_cast<const float4*>(S.svc)[lane];
        visit_key(make_float2(kv.x, kv.y), make_float2(kv.z, kv.w), make_float2(vv.x, vv.y), make_float2(vv.z, vv.w), 0);
    }
    int j = j0 + warp;   // this warp's next key
    for (int it = 0; it < ntile; ++it) {
        const int k0 = lo + it * TK;
        if (it + 1 < ntile) { load_tile(k0 + TK, (it + 1) & 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        const half* tk = tiles + (size_t) (it & 1) * 2 * TK * HD;
        const half* tv = tk + TK * HD;
        const int jend = min(j1, k0 + TK);
        for (; j < jend; j += 4) {
            const half2* kp = reinterpret_cast<const half2*>(tk + (j - k0) * HD + lane * 4);
            const half2* vp = reinterpret_cast<const half2*>(tv + (j - k0) * HD + lane * 4);
            visit_key(__half22float2(kp[0]), __half22float2(kp[1]), __half22float2(vp[0]), __half22float2(vp[1]), min(pos - j, EXT));
        }
        __syncthreads();
    }
    // 4-warp merge of row r (k_attn), buffers in the tile area (free now)
    float* mb = reinterpret_cast<float*>(tiles) + (size_t) r * (4 * 3 * 2 + 4 * 3 * HD);
    float (*sm)[3] = reinterpret_cast<float (*)[3]>(mb);
    float (*sl)[3] = reinterpret_cast<float (*)[3]>(mb + 12);
    float (*sa)[3][HD] = reinterpret_cast<float (*)[3][HD]>(mb + 24);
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
    const int d = t;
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
    __shared__ int lastm;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) lastm = atomicAdd(V.b.ticket + 4 + kvh, 1) == NSPLIT - 1;
    __syncthreads();
    if (!lastm) return;
    __threadfence();
    vr_attn_merge_d(s, kvh, d);
    if (threadIdx.x == 0) V.b.ticket[4 + kvh] = 0;
}

// Shared-read attention with the decode arithmetic reorganised (k_vr_attn_x). k_vr_attn_s keeps the decode kernel's
// instruction stream per row, and that stream, not DRAM, is what a row costs: per key and row each of the 32 lanes
// runs three butterfly sums (15 shuffles) and six exponentials whose results are warp-uniform. Here every value of
// the decode recurrence is computed exactly as decode computes it, but each only once:
// - scores (phase A): one lane per key computes, for the 3 heads of its row, the 32 per-lane partials of decode's dot
//   product (dims 4i..4i+3: fma(q0, k0, q1 k1), then fma q2 k2, q3 k3, then fma(R, t); R = t = 0 for i >= 16, as in
//   k_attn's SASS) and adds them in the butterfly's tree order (pairs i, i + 16, then + 8, + 4, + 2, + 1; float
//   addition is commutative, so this is the value every lane of the butterfly ends with), minus the sink;
// - per decode warp (chain w of row r, keys j0_r + w + 4 i), phase B: the running maxima of the chain's keys in this
//   tile by a lane scan (max is exact, so any order gives the same values), then corr_i = __expf(m_{i-1} - m_i) and
//   p_i = __expf(s_i - m_i) once per key (lane i), then the l / acc recurrence key by key in the chain's order with
//   decode's operations (l = fma(corr, l, p), acc d = fma(v d, p, corr acc d), 4 dims per lane as in k_attn).
// The current key (dist 0, split 0, warp 0) goes through k_attn's visit code first, and the 4-warp and split merges are
// k_attn's. K and V tiles of XT keys stay f16 in shared memory (converted exactly when used) and are loaded by
// cp.async: K of the next tile while phase B runs, V of the next tile while phase A runs. Phase A: the 4 warps of a row,
// two per 32 keys, each half of the tree. (A software-pipelined variant, phase A of tile i with phase B of tile i - 1
// and one barrier per iteration, measured 4-6 % slower.) grid (HKV, NSPLIT), block 128 R, dynamic smem attn_x_smem(R).
constexpr int XT = 64, XLK = HD + 8;   // keys per tile; K row stride in halves (16-byte rows, conflict-free 16-byte reads)
__host__ __device__ constexpr size_t attn_x_tile(int R) {
    return (size_t) XT * XLK * 2 + (size_t) XT * HD * 2 + (size_t) R * 3 * XT * 4 + (size_t) R * 4 * 3 * (XT / 4) * 8;   // K, V, S, CP
}
__host__ __device__ constexpr size_t attn_x_smem(int R) {
    return (size_t) R * sizeof(AttnSm) + (attn_x_tile(R) > attn_s_merge(R) ? attn_x_tile(R) : attn_s_merge(R));
}
template <int NR>
__global__ void __launch_bounds__(128 * NR, NR == 2 ? 4 : NR == 4 ? 2 : 1) k_vr_attn_x(VP V, AttnL a) {
    if (vr_nkeys(V, a) < V.xmin) return;
    extern __shared__ __align__(16) char smraw[];
    const int kvh = blockIdx.x, sp = blockIdx.y;
    const int R = V.R, r = threadIdx.x >> 7, t = threadIdx.x & 127;
    const int warp = t >> 5, lane = threadIdx.x & 31;
    AttnSm* rs = reinterpret_cast<AttnSm*>(smraw);
    AttnSm& S = rs[r];
    char* area = smraw + R * sizeof(AttnSm);
    half* Kt = reinterpret_cast<half*>(area);                    // [XT][XLK]
    half* Vt = Kt + XT * XLK;                                    // [XT][HD]
    float* Sc = reinterpret_cast<float*>(Vt + XT * HD);          // [R][3][XT]
    float2* CP = reinterpret_cast<float2*>(Sc + R * 3 * XT);     // [R][4][3][XT / 4]
    const Scr s = rowS(V, r);
    const int pos0 = *V.b.pos, pos = pos0 + r;
    const float scale = rsqrtf((float) HD);
    if (warp < 3) {   // prologue of row r (k_attn)
        const float tau = a.swa ? 1.f : 1.f + LOG_ALPHA * logf(fmaxf(1.f, (pos + 1.f) / LOG_FLOOR));
        const int h = kvh * 3 + warp;
        float4 q = reinterpret_cast<const float4*>(s.proj + CAT_Q + h * HD)[lane];
        const float4 cs = reinterpret_cast<const float4*>(a.q_clip + h * HD)[lane];
        q.x *= cs.x; q.y *= cs.y; q.z *= cs.z; q.w *= cs.w;
        const float n = sqrtf(warp_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w));
        const float f = QK_CLIP / fmaxf(n, QK_CLIP) * tau * scale;
        q.x *= f; q.y *= f; q.z *= f; q.w *= f;
        reinterpret_cast<float4*>(S.sq[warp])[lane] = q;
        float rr = lane < NREL ? s.proj[CAT_R + h * NREL + lane] * a.rel_clip[h * NREL + lane] : 0.f;
        const float rn = sqrtf(warp_sum(rr * rr));
        rr = rr * (REL_CLIP / fmaxf(rn, REL_CLIP)) * tau;
        if (lane < NREL) S.sr[warp][lane] = rr;
        if (lane == 0) S.ssk[warp] = s.proj[CAT_S + h];
    } else {
        const int kslot = a.swa ? pos % SWA_RING : pos;
        const half2* kp = reinterpret_cast<const half2*>(a.K + (size_t) kslot * KVD + kvh * HD + lane * 4);
        const half2* vp = reinterpret_cast<const half2*>(a.V + (size_t) kslot * KVD + kvh * HD + lane * 4);
        const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]), v01 = __half22float2(vp[0]), v23 = __half22float2(vp[1]);
        S.skc[lane * 4 + 0] = k01.x; S.skc[lane * 4 + 1] = k01.y; S.skc[lane * 4 + 2] = k23.x; S.skc[lane * 4 + 3] = k23.y;
        S.svc[lane * 4 + 0] = v01.x; S.svc[lane * 4 + 1] = v01.y; S.svc[lane * 4 + 2] = v23.x; S.svc[lane * 4 + 3] = v23.y;
    }
    auto bounds = [&](int p, int& j0, int& j1) {
        const int first = a.swa ? max(0, p - (NSWA - 1)) : 0;
        const int n = p - first;
        const int chunk = (n + NSPLIT - 1) / NSPLIT;
        j0 = first + sp * chunk; j1 = min(j0 + chunk, p);
    };
    int j0, j1;
    bounds(pos, j0, j1);
    int lo = 1 << 30, hi = 0;
    for (int rr = 0; rr < R; ++rr) { int b0, b1; bounds(pos0 + rr, b0, b1); if (b0 < b1) { lo = min(lo, b0); hi = max(hi, b1); } }
    const int ntile = hi > lo ? (hi - lo + XT - 1) / XT : 0;
    // K or V rows of tile keys [k0, k0 + XT) of this kv head into shared memory (16-byte pieces), one commit group
    auto load = [&](int k0, bool isv) {
        for (int c = threadIdx.x; c < XT * 16; c += 128 * R) {
            const int key = c >> 4, part = c & 15, j = k0 + key;
            if (j < hi) {
                const int slot = a.swa ? j % SWA_RING : j;
                cp16((isv ? Vt + key * HD : Kt + key * XLK) + part * 8, (isv ? a.V : a.K) + (size_t) slot * KVD + kvh * HD + part * 8);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    if (ntile > 0) { load(lo, false); load(lo, true); }
    __syncthreads();
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0.f, 0.f, 0.f}, acc[3][4] = {};
    if (sp == 0 && warp == 0) {   // the current key: k_attn's visit code (operation order from its SASS)
        float q[3][4], Rq[3], sink[3];
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            const float4 qv = reinterpret_cast<const float4*>(S.sq[h])[lane];
            q[h][0] = qv.x; q[h][1] = qv.y; q[h][2] = qv.z; q[h][3] = qv.w;
            Rq[h] = lane < NREL ? S.sr[h][lane] : 0.f;
            sink[h] = S.ssk[h];
        }
        const float4 kv = reinterpret_cast<const float4*>(S.skc)[lane], vv = reinterpret_cast<const float4*>(S.svc)[lane];
        const float2 k01 = make_float2(kv.x, kv.y), k23 = make_float2(kv.z, kv.w), v01 = make_float2(vv.x, vv.y), v23 = make_float2(vv.z, vv.w);
        const float tt = lane < NREL ? a.table[0 * NREL + lane] : 0.f;
        float sc[3];
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            float pp = __fmul_rn(q[h][1], k01.y);
            pp = __fmaf_rn(q[h][0], k01.x, pp); pp = __fmaf_rn(q[h][2], k23.x, pp); pp = __fmaf_rn(q[h][3], k23.y, pp);
            pp = __fmaf_rn(Rq[h], tt, pp);
            sc[h] = __fsub_rn(warp_sum(pp), sink[h]);
        }
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            const float mn = fmaxf(m[h], sc[h]);
            const float corr = __expf(__fsub_rn(m[h], mn)), p = __expf(__fsub_rn(sc[h], mn));
            l[h] = __fmaf_rn(l[h], corr, p);
            acc[h][0] = __fmaf_rn(p, v01.x, __fmul_rn(acc[h][0], corr)); acc[h][1] = __fmaf_rn(p, v01.y, __fmul_rn(acc[h][1], corr));
            acc[h][2] = __fmaf_rn(p, v23.x, __fmul_rn(acc[h][2], corr)); acc[h][3] = __fmaf_rn(p, v23.y, __fmul_rn(acc[h][3], corr));
            m[h] = mn;
        }
    }
    int jc = j0 + warp;   // this chain's next key
    for (int it = 0; it < ntile; ++it) {
        const int k0 = lo + it * XT;
        asm volatile("cp.async.wait_group 1;");   // K of this tile (V may still be in flight)
        __syncthreads();
        // phase A: the 4 warps of row r; lane = key k0 + 32 (warp >> 1) + lane, warp & 1 = which half of the tree
        // (D_0: parts with even index, D_1: odd), the 3 heads; the score is (D_0 + D_1) - sink
        float dsum[3];
        const int kk = (warp >> 1) * 32 + lane, ja = k0 + kk;
        const bool act = ja >= j0 && ja < j1;
        if (act) {
            const int dist = min(pos - ja, EXT);
            const half* kr = Kt + kk * XLK;
            const float* tb = a.table + dist * NREL;
            // parts c and c + 16 of the 3 heads; then the butterfly's tree, depth first
            auto A3 = [&](int c, float* o) {
                const half2* k2 = reinterpret_cast<const half2*>(kr + 4 * c);
                const half2* k2b = reinterpret_cast<const half2*>(kr + 4 * (c + 16));
                const float2 ka = __half22float2(k2[0]), kb = __half22float2(k2[1]);
                const float2 kc = __half22float2(k2b[0]), kd = __half22float2(k2b[1]);
                const float tc = __ldg(tb + c);
#pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float4 q4 = reinterpret_cast<const float4*>(S.sq[h])[c];
                    const float4 q5 = reinterpret_cast<const float4*>(S.sq[h])[c + 16];
                    float p0 = __fmul_rn(q4.y, ka.y);
                    p0 = __fmaf_rn(q4.x, ka.x, p0); p0 = __fmaf_rn(q4.z, kb.x, p0); p0 = __fmaf_rn(q4.w, kb.y, p0);
                    p0 = __fmaf_rn(S.sr[h][c], tc, p0);
                    float p1 = __fmul_rn(q5.y, kc.y);
                    p1 = __fmaf_rn(q5.x, kc.x, p1); p1 = __fmaf_rn(q5.z, kd.x, p1); p1 = __fmaf_rn(q5.w, kd.y, p1);
                    p1 = __fadd_rn(p1, 0.f);   // fma(R = 0, t = 0, .) of lanes >= 16
                    o[h] = __fadd_rn(p0, p1);
                }
            };
            auto B3 = [&](int c, float* o) { float x[3], y[3]; A3(c, x); A3(c + 8, y); for (int h = 0; h < 3; ++h) o[h] = __fadd_rn(x[h], y[h]); };
            auto C3 = [&](int c, float* o) { float x[3], y[3]; B3(c, x); B3(c + 4, y); for (int h = 0; h < 3; ++h) o[h] = __fadd_rn(x[h], y[h]); };
            float x[3], y[3];
            const int half_ = warp & 1;
            C3(half_, x); C3(half_ + 2, y);
#pragma unroll
            for (int h = 0; h < 3; ++h) dsum[h] = __fadd_rn(x[h], y[h]);
            if (half_) {
#pragma unroll
                for (int h = 0; h < 3; ++h) Sc[(r * 3 + h) * XT + kk] = dsum[h];
            }
        }
        __syncthreads();
        if (act && !(warp & 1)) {
#pragma unroll
            for (int h = 0; h < 3; ++h) Sc[(r * 3 + h) * XT + kk] = __fsub_rn(__fadd_rn(dsum[h], Sc[(r * 3 + h) * XT + kk]), S.ssk[h]);
        }
        __syncthreads();
        if (it + 1 < ntile) load(k0 + XT, false);   // K of the next tile while phase B runs
        else asm volatile("cp.async.commit_group;");   // (empty group: the wait below must cover this tile's V)
        asm volatile("cp.async.wait_group 1;");   // V of this tile
        __syncthreads();
        // phase B: chain `warp` of row r: keys jc, jc + 4, ... inside this tile and the row's range
        const int jend = min(j1, k0 + XT);
        const int nk = jc < jend ? (jend - jc + 3) / 4 : 0;
        if (nk > 0) {
            float2* cp = CP + ((r * 4 + warp) * 3) * (XT / 4);
#pragma unroll
            for (int h = 0; h < 3; ++h) {
                const float sv = lane < nk ? Sc[(r * 3 + h) * XT + (jc - k0) + 4 * lane] : -INFINITY;
                float mx = sv;
#pragma unroll
                for (int o = 1; o < XT / 4; o <<= 1) { const float u = __shfl_up_sync(0xffffffffu, mx, o); if (lane >= o) mx = fmaxf(mx, u); }
                mx = fmaxf(m[h], mx);
                float mprev = __shfl_up_sync(0xffffffffu, mx, 1);
                if (lane == 0) mprev = m[h];
                if (lane < nk) cp[h * (XT / 4) + lane] = make_float2(__expf(__fsub_rn(mprev, mx)), __expf(__fsub_rn(sv, mx)));
                m[h] = __shfl_sync(0xffffffffu, mx, nk - 1);
            }
            __syncwarp();
            for (int i = 0; i < nk; ++i) {
                const half2* vp = reinterpret_cast<const half2*>(Vt + (jc - k0 + 4 * i) * HD + lane * 4);
                const float2 v01 = __half22float2(vp[0]), v23 = __half22float2(vp[1]);
#pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float2 c2 = cp[h * (XT / 4) + i];
                    const float corr = c2.x, p = c2.y;
                    l[h] = __fmaf_rn(l[h], corr, p);   // k_attn's SASS: l = fma(corr, l, p), acc = fma(v, p, corr acc)
                    acc[h][0] = __fmaf_rn(p, v01.x, __fmul_rn(acc[h][0], corr)); acc[h][1] = __fmaf_rn(p, v01.y, __fmul_rn(acc[h][1], corr));
                    acc[h][2] = __fmaf_rn(p, v23.x, __fmul_rn(acc[h][2], corr)); acc[h][3] = __fmaf_rn(p, v23.y, __fmul_rn(acc[h][3], corr));
                }
            }
            jc += 4 * nk;
        }
        __syncthreads();
        if (it + 1 < ntile) load(k0 + XT, true);    // V of the next tile while phase A runs
        else asm volatile("cp.async.commit_group;");
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    // 4-warp merge of row r (k_attn), buffers in the tile area (free now)
    float* mb = reinterpret_cast<float*>(area) + (size_t) r * (4 * 3 * 2 + 4 * 3 * HD);
    float (*sm)[3] = reinterpret_cast<float (*)[3]>(mb);
    float (*sl)[3] = reinterpret_cast<float (*)[3]>(mb + 12);
    float (*sa)[3][HD] = reinterpret_cast<float (*)[3][HD]>(mb + 24);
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
    const int d = t;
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
    __shared__ int lastx;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) lastx = atomicAdd(V.b.ticket + 4 + kvh, 1) == NSPLIT - 1;
    __syncthreads();
    if (!lastx) return;
    __threadfence();
    vr_attn_merge_d(s, kvh, d);
    if (threadIdx.x == 0) V.b.ticket[4 + kvh] = 0;
}

// ------------------------------------------------------------------------------------------ head, argmax, commit
template <class F, int NW, int NR>
__global__ void __launch_bounds__(NW * 32) k_vr_head(F f, VP V) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int wg = blockIdx.x * NW + (threadIdx.x >> 5);
    if (wg * RPW >= VOCAB_ROWS) return;
    const int row0 = wg * RPW;
    const int8_t* ar[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) ar[r] = V.b.actH + (long) r * V.rs;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, row0, t);
    float out[RPW][NR];
    tile_dot_rows<F, E, RPW, NR>(f, t, ar, V.R, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (r >= V.R) break;
        float* lg = rsh(V.b.logits, (long) r * V.rs);
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (lane == i && row0 + i < VOCAB) lg[row0 + i] = SOFTCAP * tanhf(out[i][r] / SOFTCAP);
    }
}

// greedy argmax per row (decode k_argmax without the position advance); grid (AM_BLOCKS, R)
__global__ void __launch_bounds__(256) k_vr_argmax(VP V) {
    const int r = blockIdx.y;
    const Scr s = rowS(V, r);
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
    *s.pred = id;
    s.ticket[1] = 0;
}

// accepted rows 0..n-1: the last (up to) 3 rows' raw conv inputs into the ring, s.pos += n
__global__ void k_vr_commit(VP V, int n) {
    const int pos0 = *V.b.pos;
    const int r = n - 1 - blockIdx.y;  // grid (.., 3, NSLOT)
    const int slot = blockIdx.z;
    if (r >= 0) {
        float* dst = V.b.conv + ((size_t) slot * CONV_RING + ((pos0 + r) & 3)) * C_TOT;
        const float* src = V.raw + ((size_t) r * NSLOT + slot) * C_TOT;
        for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < C_TOT; c += gridDim.x * blockDim.x) dst[c] = src[c];
    }
}

// DSpark feature taps of the decode graph (plain steps): src [E] -> ring row of the current position
__global__ void k_tap(const float* __restrict__ src, float* feat, const int* pos, int tap) {
    float* d = feat + ((size_t) (*pos % NRING) * NTAP + tap) * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) d[i] = src[i];
}
// chunk path taps: src rows [T][E] (position pos0 + t) -> ring
__global__ void k_tap_rows(const float* __restrict__ src, int T, float* feat, const int* pos, int tap) {
    const int t = blockIdx.x;
    float* d = feat + ((size_t) ((*pos + t) % NRING) * NTAP + tap) * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) d[i] = src[(size_t) t * E + i];
}

}  // namespace vr
}  // namespace ink
