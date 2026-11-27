// q8f.cuh — Q8_0 weight matvec for 1..4 tokens with F32 activations on the tensor cores (sm_80+), the Q8_0
// counterpart of fp8.cuh's mv_block_f8 (same block contract, reduction order and activation split).
//
// Q8_0 (relayouted by the loader): codes int8 [rows][K], scales half [rows][K / 32]; w = d * q.
// - 64-column units. Lane t4 of a row loads 8 codes of each 32-column group of the unit (cols 8 t4 .. 8 t4 + 7 and
//   32 + 8 t4 .. 32 + 8 t4 + 7), so the two mma k16 steps of a group take all their k values from that group: each
//   group is accumulated in a fresh fragment and added with its row scales (acc = fma(d, part, acc)), which applies
//   the scale exactly once per group in f32. Codes enter the mma exactly (int8 -> f16 by the 0x6400 bias trick).
// - Activations: f16 hi + lo (SPLIT 2, x = hi + lo + O(2^-22 |x|)) or plain f16 (SPLIT 1), as fp8.cuh.
// - Split-K over NW warps, fixed-order reduction in shared memory: deterministic; a token's result does not depend
//   on NT or the other tokens.
#pragma once
#include "fp8.cuh"

namespace wq8 {

struct Q8W {
    const int8_t* q = nullptr;
    const half* d = nullptr;
};

__device__ __forceinline__ int2 ld_stream2(const void* p) {
    int2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.s32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
// 4 int8 codes (bytes b0..b3 of w) -> f16 pairs lo = (b0, b2), hi = (b1, b3), exact
__device__ __forceinline__ void i8x4_h2(unsigned w, unsigned& lo, unsigned& hi) {
    const unsigned u = w ^ 0x80808080u;   // q + 128 in 0..255
    const half2 off = __float2half2_rn(1152.f);
    lo = wf8::h2_bits(__hsub2(wf8::bits_h2(__byte_perm(u, 0x64646464u, 0x4240)), off));
    hi = wf8::h2_bits(__hsub2(wf8::bits_h2(__byte_perm(u, 0x64646464u, 0x4341)), off));
}

// RT tiles of 16 rows (tile rt: rows [row0[rt], +16) of wt[rt]) for NT tokens; out[r * NT + t]. Requirements:
// K % 64 == 0; red [NW * RT * 16 * 8] floats, out [RT * 16 * NT].
template <int K, int NW, int RT, int NT, int SPLIT>
__device__ __forceinline__ void mv_block_q8(const Q8W* wt, const long* row0, const float* X, long ldx, float* red, float* out) {
    static_assert(K % 64 == 0, "Q8_0 matvec: K multiple of 64");
    static_assert((SPLIT == 1 || SPLIT == 2) && NT >= 1 && NT * SPLIT <= 8, "Q8_0 matvec: NT * SPLIT <= 8");
    constexpr int KU = K / 64;
    constexpr int KUW = (KU + NW - 1) / NW;
    constexpr int PD = KUW < (4 / RT) ? KUW : (4 / RT);
    static_assert(PD >= 1, "RT <= 4");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int tok = min(g / SPLIT, NT - 1), part = g % SPLIT;
    const float* xt = X + (long) tok * ldx + 8 * t4;

    float acc[RT][4];
#pragma unroll
    for (int i = 0; i < RT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

    for (int u0 = 0; u0 < KUW; u0 += PD) {
        int2 wr[PD][RT][2][2];      // [unit][row tile][group][row g / g + 8]
        unsigned sd[PD][RT][2];     // half2 (group 0, group 1) scales of rows g / g + 8
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (u0 + i < KUW && ku < KU) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const long r = row0[rt] + g + 8 * rr;
                        const int8_t* p = wt[rt].q + r * K + ku * 64 + 8 * t4;
                        wr[i][rt][0][rr] = ld_stream2(p);
                        wr[i][rt][1][rr] = ld_stream2(p + 32);
                        sd[i][rt][rr] = __ldg(reinterpret_cast<const unsigned*>(wt[rt].d + r * (K / 32) + 2 * ku));
                    }
            }
        }
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (!(u0 + i < KUW && ku < KU)) continue;
#pragma unroll
            for (int G = 0; G < 2; ++G) {
                const float4* xp = reinterpret_cast<const float4*>(xt + ku * 64 + 32 * G);
                const float4 f0 = xp[0], f1 = xp[1];
                const float v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
                unsigned b0[2], b1[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    b0[j] = SPLIT == 1 ? wf8::h2_bits(__floats2half2_rn(v[4 * j], v[4 * j + 2])) : wf8::split_h2(v[4 * j], v[4 * j + 2], part);
                    b1[j] = SPLIT == 1 ? wf8::h2_bits(__floats2half2_rn(v[4 * j + 1], v[4 * j + 3])) : wf8::split_h2(v[4 * j + 1], v[4 * j + 3], part);
                }
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    float cb[4] = {0.f, 0.f, 0.f, 0.f};
                    const int2 A = wr[i][rt][G][0], B = wr[i][rt][G][1];
                    const unsigned wa[2] = {(unsigned) A.x, (unsigned) A.y}, wb[2] = {(unsigned) B.x, (unsigned) B.y};
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        unsigned la, ha, lb, hb;
                        i8x4_h2(wa[j], la, ha);
                        i8x4_h2(wb[j], lb, hb);
                        wf8::mma_f16(cb, la, lb, ha, hb, b0[j], b1[j]);
                    }
                    const float2 da = __half22float2(wf8::bits_h2(sd[i][rt][0])), db = __half22float2(wf8::bits_h2(sd[i][rt][1]));
                    const float sa = G ? da.y : da.x, sb = G ? db.y : db.x;
                    acc[rt][0] = __fmaf_rn(sa, cb[0], acc[rt][0]);
                    acc[rt][1] = __fmaf_rn(sa, cb[1], acc[rt][1]);
                    acc[rt][2] = __fmaf_rn(sb, cb[2], acc[rt][2]);
                    acc[rt][3] = __fmaf_rn(sb, cb[3], acc[rt][3]);
                }
            }
        }
    }
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        float* rw = red + ((warp * RT + rt) * 16) * 8;
        rw[g * 8 + 2 * t4] = acc[rt][0];
        rw[g * 8 + 2 * t4 + 1] = acc[rt][1];
        rw[(g + 8) * 8 + 2 * t4] = acc[rt][2];
        rw[(g + 8) * 8 + 2 * t4 + 1] = acc[rt][3];
    }
    __syncthreads();
    for (int o = threadIdx.x; o < RT * 16 * NT; o += NW * 32) {
        const int r = o / NT, t = o % NT;
        float s = 0.f;
        for (int wi = 0; wi < NW; ++wi) {
            const float* p = red + (wi * RT * 16 + r) * 8 + t * SPLIT;
            s = __fadd_rn(s, SPLIT == 2 ? __fadd_rn(p[0], p[1]) : p[0]);
        }
        out[o] = s;
    }
    __syncthreads();
}
template <int K, int NW, int RT, int NT, int SPLIT>
__device__ __forceinline__ void mv_block_q8(const Q8W& w, long row0, const float* X, long ldx, float* red, float* out) {
    Q8W wt[RT]; long r0[RT];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) { wt[rt] = w; r0[rt] = row0 + 16 * rt; }
    mv_block_q8<K, NW, RT, NT, SPLIT>(wt, r0, X, ldx, red, out);
}
template <int K, int NW, int RT, int NT, int SPLIT>
__global__ void __launch_bounds__(NW * 32) k_mv_q8(Q8W w, const float* __restrict__ X, long ldx, float* __restrict__ Y, long ldy) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, RT>()];
    __shared__ float out[RT * 16 * NT];
    const long row0 = (long) blockIdx.x * RT * 16;
    mv_block_q8<K, NW, RT, NT, SPLIT>(w, row0, X, ldx, red, out);
    for (int o = threadIdx.x; o < RT * 16 * NT; o += NW * 32) Y[(long) (o % NT) * ldy + row0 + o / NT] = out[o];
}

}  // namespace wq8
