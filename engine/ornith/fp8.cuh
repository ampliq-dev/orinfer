// Copied unchanged from engine/gigachat4/fp8.cuh at g4-decode 65ddf14 (shared FP8 / BF16 weight kernels).
// fp8.cuh — FP8 E4M3 and BF16 weight kernels for decode matvecs (1..8 tokens) and chunk-GEMM tile dequantization,
// sm_80+ (written and measured on sm_87, Jetson AGX Orin). Self-contained: CUDA headers only, no engine types.
//
// Weights: row-major [N rows][K inputs], rows = output features (GGUF ne0 = K). An expert bank is the same with
// N = n_expert * rows_per_expert (rows_per_expert a multiple of the scale block height).
//
// FP8 weight = OCP E4M3FN code byte (bias 7, subnormal M * 2^-9, max 448; 0x7F / 0xFF = NaN are not supported and
// must be rejected by the loader) times a scale. Scale schemes (template parameter SC):
//   SC_BLK   F32 scale per Br x Bc block, Br a multiple of 16 and Bc = 128 (GigaChat4: 128 x 128, publisher's
//            weight_scale_inv, a multiplier); s[(r / Br) * lds + c / 128], lds = K / 128 (or the file's stride).
//   SC_ROW   one scale per output row, BF16 bits (Ornith: weight_scale [out, 1]); s[r].
//   SC_ROWF  one scale per output row, F32; s[r].
//   SC_MX    UE8M0 exponent byte per 1 x 32 block (MXFP8; Inkling experts L20-23): w = e4m3 * 2^(e - 127);
//            e[r * lds + c / 32], lds = K / 32. Applied exactly inside the decode (f16 is exact for
//            e4m3 * 2^(e-127+B) when 105 <= e + B - ... see mx_ok()); B = mx_bias (result scaled by 2^-B).
//   SC_NONE  no scale (raw codes; tests).
//
// Decode matvec (k_mv / mv_block_f8 / mv_block_bf16): y[t][r] = sum_c w[r][c] * x[t][c], x in F32.
//   - Tensor cores (mma.m16n8k16, f32 accumulate). A warp computes 16 rows; the 8 mma columns carry the
//     activation of NT tokens split into SPLIT parts: FP8 kernel: f16 hi + f16 lo (x = hi + lo + O(2^-22 |x|)),
//     NT <= 4 (SPLIT 2) or plain f16, NT <= 8 (SPLIT 1); BF16 kernel: bf16 hi + mid + lo (24 bits, NT <= 2) or
//     hi + lo (16 bits, NT <= 4). Weights enter the mma exactly: E4M3 -> f16 by a shift (value * 2^-8, the 2^8
//     goes into the scale), BF16 as is. So the only rounding beyond the f32 accumulation is the activation split.
//   - A column of an mma output depends only on its own A rows, B column and C element, and every row and token
//     runs the same instruction sequence: the result of a token does not depend on NT or on the other tokens.
//   - Split-K over the NW warps of a block (warp w takes k-units w, w + NW, ...), reduced in shared memory in
//     a fixed order: deterministic. SC_BLK: per k-unit (128 columns) a fresh accumulator is scaled and added
//     with an explicit __fmaf_rn; per-row scales are applied once at the end (__fmul_rn).
//   - Weight loads: 16 B per lane, L1 no-allocate, L2 evict-first; all loads of a group of PD k-units are
//     issued before their math.
//
// k-permutation: the dot product does not depend on the order of k, so each lane feeds the mma with its own
// 16 contiguous weight bytes (cols 16*t4 .. 16*t4+15 of a 64-column step, t4 = lane & 3, rows g = lane >> 2 and
// g + 8); the activation fragment uses the same permutation. For FP8 the 4 bytes of a word are split into
// (b0, b2) and (b1, b3) f16 pairs (two masks and a shift per pair, no PRMT).
//
// Chunk GEMM (f16 tensor cores): f8x32_to_h / bf16x32_to_h dequantize 32 consecutive weights of a row to f16 as
// f16(w * m) with m = scale * 2^shift (f32 multiply, one f16 rounding); the GEMM multiplies its f32 result by
// 2^-shift. gemm_shift() picks a shift that keeps every product of a tensor in the f16 normal range.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace wf8 {

enum { SC_BLK = 0, SC_ROW = 1, SC_ROWF = 2, SC_MX = 3, SC_NONE = 4 };

// an FP8 matrix (or expert bank): codes, scale plane, scale row stride (elements), MX exponent bias B
struct F8W {
    const uint8_t* q = nullptr;
    const void* s = nullptr;
    long lds = 0;
    int br = 128;     // SC_BLK block height (multiple of 16)
    int mx_bias = 0;  // SC_MX: weights enter the mma as e4m3 * 2^(e - 127 + B); result * 2^-B
};
struct BFW {
    const uint16_t* w = nullptr;
};

// ------------------------------------------------------------------------------------------------ primitives
__device__ __forceinline__ int4 ld_stream(const void* p) {
    int4 r;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.s32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}

// 4 E4M3 codes (bytes b0..b3 of q) -> f16 pairs lo = (b0, b2), hi = (b1, b3), each value = e4m3 * 2^-8 exactly
// (normal and subnormal codes; sign kept). E4M3 bits s eeee mmm -> f16 bits s 0eeee mmm 0000000.
__device__ __forceinline__ void e4m3x4_h2(unsigned q, unsigned& lo, unsigned& hi) {
    hi = (q & 0x80008000u) | ((q & 0x7F007F00u) >> 1);
    const unsigned t = q << 8;
    lo = (t & 0x80008000u) | ((t & 0x7F007F00u) >> 1);
}

__device__ __forceinline__ void mma_f16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned h2_bits(half2 h) { return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ half2 bits_h2(unsigned u) { return *reinterpret_cast<half2*>(&u); }
__device__ __forceinline__ unsigned b2_bits(__nv_bfloat162 h) { return *reinterpret_cast<unsigned*>(&h); }

// f16 part p of the pair (a, b): p = 0 -> rn(a), p = 1 -> rn(a - rn(a)) (the residual is exact in f32)
__device__ __forceinline__ unsigned split_h2(float a, float b, int p) {
    const half2 hi = __floats2half2_rn(a, b);
    if (p == 0) return h2_bits(hi);
    const float2 f = __half22float2(hi);
    return h2_bits(__floats2half2_rn(__fsub_rn(a, f.x), __fsub_rn(b, f.y)));
}
// bf16 part p (0 hi, 1 mid, 2 lo) of the pair (a, b)
__device__ __forceinline__ unsigned split_b2(float a, float b, int p) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    for (int i = 0; i < p; ++i) {
        a = __fsub_rn(a, __low2float(h));
        b = __fsub_rn(b, __high2float(h));
        h = __floats2bfloat162_rn(a, b);
    }
    return b2_bits(h);
}

// ------------------------------------------------------------------------------------------------ scales
template <int SC>
__device__ __forceinline__ float blk_scale(const F8W& w, long r, int ku) {  // SC_BLK: (row block, 128-col unit)
    return reinterpret_cast<const float*>(w.s)[(r / w.br) * w.lds + ku];
}
template <int SC>
__device__ __forceinline__ float row_scale(const F8W& w, long r) {
    if constexpr (SC == SC_ROW) return __uint_as_float((unsigned) reinterpret_cast<const uint16_t*>(w.s)[r] << 16);
    else if constexpr (SC == SC_ROWF) return reinterpret_cast<const float*>(w.s)[r];
    else if constexpr (SC == SC_MX) return exp2f((float) -w.mx_bias);
    else return 1.f;
}
// SC_MX: f16x2 factor 2^(e - 119 + B) applied to e4m3 * 2^-8 (exact while the factor is an f16 normal number,
// i.e. 105 <= e + B <= 134, and the products stay below 65504; host check: mx_ok)
__device__ __forceinline__ unsigned mx_factor(unsigned e, int bias) {
    const unsigned x = (e + (unsigned) bias - 119u + 15u) << 10;  // f16 exponent field
    return x | (x << 16);
}
inline bool mx_ok(int emin, int emax, int bias) { return emin + bias >= 105 && emax + bias <= 134 && 448.0 * std::ldexp(1.0, emax - 127 + bias) < 65504.0; }

// ------------------------------------------------------------------------------------------------ FP8 block
// One block computes RT tiles of 16 rows for NT tokens over the full K (split-K over NW warps). Tile rt is rows
// [row0[rt], row0[rt] + 16) of matrix wt[rt] (one matrix: see the overload below; two: e.g. gate and up of an expert).
// X: f32 [NT][ldx], 16-byte aligned rows, global or shared memory (generic loads). On return (after a __syncthreads)
// out[r * NT + t] holds local row r (tile r / 16), token t, for every thread. Shared memory: red [NW * RT * 16 * 8]
// floats, out [RT * 16 * NT]. Requirements: K % 128 == 0; rows exist; SC_BLK: br % 16 == 0 and row0 % 16 == 0.
template <int K, int NW, int RT, int NT, int SPLIT, int SC>
__device__ __forceinline__ void mv_block_f8(const F8W* wt, const long* row0, const float* X, long ldx, float* red, float* out) {
    static_assert(K % 128 == 0, "FP8 matvec: K multiple of 128");
    static_assert(SPLIT == 1 || SPLIT == 2, "FP8 matvec: SPLIT 1 or 2");
    static_assert(NT >= 1 && NT * SPLIT <= 8, "FP8 matvec: NT * SPLIT <= 8");
    constexpr int KU = K / 128;                       // k-units (128 columns = one SC_BLK column block)
    constexpr int KUW = (KU + NW - 1) / NW;           // units per warp
    constexpr int PD = KUW < (4 / RT) ? KUW : (4 / RT);  // units in flight per warp (<= 64 registers of weights)
    static_assert(PD >= 1, "RT <= 4");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int tok = min(g / SPLIT, NT - 1), part = g % SPLIT;
    const float* xt = X + (long) tok * ldx + 16 * t4;

    float acc[RT][4];
#pragma unroll
    for (int i = 0; i < RT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

    for (int u0 = 0; u0 < KUW; u0 += PD) {
        int4 wr[PD][RT][2][2];  // [unit][row tile][64-col half][row g / g + 8]
        unsigned ex[PD][RT][2][2];
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (u0 + i < KUW && ku < KU) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            const long r = row0[rt] + g + 8 * rr;
                            const int c = ku * 128 + h * 64 + 16 * t4;
                            wr[i][rt][h][rr] = ld_stream(wt[rt].q + r * K + c);
                            if constexpr (SC == SC_MX) ex[i][rt][h][rr] = __ldg(reinterpret_cast<const uint8_t*>(wt[rt].s) + r * wt[rt].lds + c / 32);
                        }
            }
        }
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (!(u0 + i < KUW && ku < KU)) continue;
            float cb[RT][4];
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) cb[rt][0] = cb[rt][1] = cb[rt][2] = cb[rt][3] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float4* xp = reinterpret_cast<const float4*>(xt + ku * 128 + h * 64);
                float v[16];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 f = xp[q];
                    v[4 * q] = f.x; v[4 * q + 1] = f.y; v[4 * q + 2] = f.z; v[4 * q + 3] = f.w;
                }
                unsigned b0[4], b1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    b0[j] = SPLIT == 1 ? h2_bits(__floats2half2_rn(v[4 * j], v[4 * j + 2])) : split_h2(v[4 * j], v[4 * j + 2], part);
                    b1[j] = SPLIT == 1 ? h2_bits(__floats2half2_rn(v[4 * j + 1], v[4 * j + 3])) : split_h2(v[4 * j + 1], v[4 * j + 3], part);
                }
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    const int4 A = wr[i][rt][h][0], B = wr[i][rt][h][1];
                    const unsigned wa[4] = {(unsigned) A.x, (unsigned) A.y, (unsigned) A.z, (unsigned) A.w};
                    const unsigned wb[4] = {(unsigned) B.x, (unsigned) B.y, (unsigned) B.z, (unsigned) B.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        unsigned la, ha, lb, hb;
                        e4m3x4_h2(wa[j], la, ha);
                        e4m3x4_h2(wb[j], lb, hb);
                        if constexpr (SC == SC_MX) {
                            const half2 fa = bits_h2(mx_factor(ex[i][rt][h][0], wt[rt].mx_bias));
                            const half2 fb = bits_h2(mx_factor(ex[i][rt][h][1], wt[rt].mx_bias));
                            la = h2_bits(__hmul2(bits_h2(la), fa)); ha = h2_bits(__hmul2(bits_h2(ha), fa));
                            lb = h2_bits(__hmul2(bits_h2(lb), fb)); hb = h2_bits(__hmul2(bits_h2(hb), fb));
                        }
                        if constexpr (SC == SC_BLK) mma_f16(cb[rt], la, lb, ha, hb, b0[j], b1[j]);
                        else mma_f16(acc[rt], la, lb, ha, hb, b0[j], b1[j]);
                    }
                }
            }
            if constexpr (SC == SC_BLK) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    const float s = __fmul_rn(blk_scale<SC>(wt[rt], row0[rt], ku), 256.f);
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[rt][e] = __fmaf_rn(s, cb[rt][e], acc[rt][e]);
                }
            }
        }
    }
    // per warp: C fragment -> red[warp][row][col]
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
        if constexpr (SC == SC_BLK || SC == SC_NONE) out[o] = SC == SC_NONE ? __fmul_rn(s, 256.f) : s;
        else if constexpr (SC == SC_MX) out[o] = __fmul_rn(s, row_scale<SC>(wt[r / 16], 0));
        else out[o] = __fmul_rn(s, __fmul_rn(row_scale<SC>(wt[r / 16], row0[r / 16] + r % 16), 256.f));
    }
    __syncthreads();
}
// one matrix, RT consecutive tiles from row0
template <int K, int NW, int RT, int NT, int SPLIT, int SC>
__device__ __forceinline__ void mv_block_f8(const F8W& w, long row0, const float* X, long ldx, float* red, float* out) {
    F8W wt[RT]; long r0[RT];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) { wt[rt] = w; r0[rt] = row0 + 16 * rt; }
    mv_block_f8<K, NW, RT, NT, SPLIT, SC>(wt, r0, X, ldx, red, out);
}

// ------------------------------------------------------------------------------------------------ BF16 block
// As mv_block_f8 for BF16 weights (64-column units, 128 B per row per unit). SPLIT 3: x = hi + mid + lo in bf16
// (24 bits), NT <= 2; SPLIT 2: 16 bits, NT <= 4. Requirements: K % 64 == 0, row0 + 16 RT <= N.
template <int K, int NW, int RT, int NT, int SPLIT>
__device__ __forceinline__ void mv_block_bf16(const BFW* wt, const long* row0, const float* X, long ldx, float* red, float* out) {
    static_assert(K % 64 == 0, "BF16 matvec: K multiple of 64");
    static_assert(SPLIT >= 1 && SPLIT <= 3 && NT >= 1 && NT * SPLIT <= 8, "BF16 matvec: NT * SPLIT <= 8");
    constexpr int KU = K / 64;
    constexpr int KUW = (KU + NW - 1) / NW;
    constexpr int PD = KUW < (4 / RT) ? KUW : (4 / RT);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int tok = min(g / SPLIT, NT - 1), part = g % SPLIT;
    const float* xt = X + (long) tok * ldx + 8 * t4;

    float acc[RT][4];
#pragma unroll
    for (int i = 0; i < RT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

    for (int u0 = 0; u0 < KUW; u0 += PD) {
        int4 wr[PD][RT][2][2];
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (u0 + i < KUW && ku < KU) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int rr = 0; rr < 2; ++rr)
                            wr[i][rt][h][rr] = ld_stream(wt[rt].w + (row0[rt] + g + 8 * rr) * K + ku * 64 + h * 32 + 8 * t4);
            }
        }
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (!(u0 + i < KUW && ku < KU)) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float4* xp = reinterpret_cast<const float4*>(xt + ku * 64 + h * 32);
                const float4 f0 = xp[0], f1 = xp[1];
                const unsigned b00 = split_b2(f0.x, f0.y, part), b01 = split_b2(f0.z, f0.w, part);
                const unsigned b10 = split_b2(f1.x, f1.y, part), b11 = split_b2(f1.z, f1.w, part);
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    const int4 A = wr[i][rt][h][0], B = wr[i][rt][h][1];
                    mma_bf16(acc[rt], (unsigned) A.x, (unsigned) B.x, (unsigned) A.y, (unsigned) B.y, b00, b01);
                    mma_bf16(acc[rt], (unsigned) A.z, (unsigned) B.z, (unsigned) A.w, (unsigned) B.w, b10, b11);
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
            float v = p[0];
            if (SPLIT >= 2) v = __fadd_rn(v, p[1]);
            if (SPLIT >= 3) v = __fadd_rn(v, p[2]);
            s = __fadd_rn(s, v);
        }
        out[o] = s;
    }
    __syncthreads();
}
template <int K, int NW, int RT, int NT, int SPLIT>
__device__ __forceinline__ void mv_block_bf16(const BFW& w, long row0, const float* X, long ldx, float* red, float* out) {
    BFW wt[RT]; long r0[RT];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) { wt[rt] = w; r0[rt] = row0 + 16 * rt; }
    mv_block_bf16<K, NW, RT, NT, SPLIT>(wt, r0, X, ldx, red, out);
}

template <int NW, int RT> __host__ __device__ constexpr int red_floats() { return NW * RT * 16 * 8; }

// ------------------------------------------------------------------------------------------------ plain kernels
// y[t * ldy + r] = sum_c w[r][c] x[t * ldx + c]; grid = N / (16 RT) blocks of NW warps
template <int K, int NW, int RT, int NT, int SPLIT, int SC>
__global__ void __launch_bounds__(NW * 32) k_mv_f8(F8W w, const float* __restrict__ X, long ldx, float* __restrict__ Y, long ldy) {
    __shared__ __align__(16) float red[red_floats<NW, RT>()];
    __shared__ float out[RT * 16 * NT];
    const long row0 = (long) blockIdx.x * RT * 16;
    mv_block_f8<K, NW, RT, NT, SPLIT, SC>(w, row0, X, ldx, red, out);
    for (int o = threadIdx.x; o < RT * 16 * NT; o += NW * 32) Y[(long) (o % NT) * ldy + row0 + o / NT] = out[o];
}
template <int K, int NW, int RT, int NT, int SPLIT>
__global__ void __launch_bounds__(NW * 32) k_mv_bf16(BFW w, const float* __restrict__ X, long ldx, float* __restrict__ Y, long ldy) {
    __shared__ __align__(16) float red[red_floats<NW, RT>()];
    __shared__ float out[RT * 16 * NT];
    const long row0 = (long) blockIdx.x * RT * 16;
    mv_block_bf16<K, NW, RT, NT, SPLIT>(w, row0, X, ldx, red, out);
    for (int o = threadIdx.x; o < RT * 16 * NT; o += NW * 32) Y[(long) (o % NT) * ldy + row0 + o / NT] = out[o];
}

// ------------------------------------------------------------------------------------------------ GEMM tiles
// 32 consecutive E4M3 codes (a: cols 0..15, b: 16..31 of one row) -> dst[0..31] = f16(e4m3 * m), m = scale * 2^shift
// (SC_MX: m = 2^(e - 127 + shift)). dst 16-byte aligned (shared memory).
__device__ __forceinline__ void f8x32_to_h(const int4& a, const int4& b, float m, half* dst) {
    const unsigned q[8] = {(unsigned) a.x, (unsigned) a.y, (unsigned) a.z, (unsigned) a.w, (unsigned) b.x, (unsigned) b.y, (unsigned) b.z, (unsigned) b.w};
    const float m8 = __fmul_rn(m, 256.f);
    unsigned o[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned lo, hi;
        e4m3x4_h2(q[i], lo, hi);
        const float2 l = __half22float2(bits_h2(lo)), h = __half22float2(bits_h2(hi));  // (b0, b2), (b1, b3)
        o[2 * i] = h2_bits(__floats2half2_rn(__fmul_rn(l.x, m8), __fmul_rn(h.x, m8)));
        o[2 * i + 1] = h2_bits(__floats2half2_rn(__fmul_rn(l.y, m8), __fmul_rn(h.y, m8)));
    }
    int4* d4 = reinterpret_cast<int4*>(dst);
#pragma unroll
    for (int i = 0; i < 4; ++i) d4[i] = make_int4((int) o[4 * i], (int) o[4 * i + 1], (int) o[4 * i + 2], (int) o[4 * i + 3]);
}
// 32 consecutive BF16 weights (4 x int4) -> dst[0..31] = f16(w * m), m = 2^shift (exact inside the f16 normal range)
__device__ __forceinline__ void bf16x32_to_h(const int4 (&a)[4], float m, half* dst) {
    int4* d4 = reinterpret_cast<int4*>(dst);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned u[4] = {(unsigned) a[i].x, (unsigned) a[i].y, (unsigned) a[i].z, (unsigned) a[i].w};
        unsigned o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            o[j] = h2_bits(__floats2half2_rn(__fmul_rn(__uint_as_float(u[j] << 16), m), __fmul_rn(__uint_as_float(u[j] & 0xFFFF0000u), m)));
        d4[i] = make_int4((int) o[0], (int) o[1], (int) o[2], (int) o[3]);
    }
}
// shift for the GEMM tile dequantization of a tensor whose |w| lies in [wmin_nz, wmax]: the largest shift with
// wmax * 2^shift <= 16384 (headroom for f16); returns false (with the shift anyway) if wmin_nz * 2^shift falls
// below the f16 normal range (those weights then round to f16 subnormals: absolute error <= 2^-25 * 2^-shift)
inline bool gemm_shift(double wmax, double wmin_nz, int& shift) {
    shift = (int) std::floor(std::log2(16384.0 / wmax));
    return wmin_nz * std::ldexp(1.0, shift) >= std::ldexp(1.0, -14);
}

// host reference decode of one E4M3 code (formula, independent of the bit trick)
inline double e4m3_ref(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return s ? -v : v;
}

}  // namespace wf8
