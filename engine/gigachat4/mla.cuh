// mla.cuh — GigaChat4 sparse MLA + lightning indexer + top-k: decode kernels (sm_87).
//
// Contract: iface.h (mla_scratch_bytes, mla_enqueue). One call = one layer, R >= 1 consecutive query rows at
// positions pos, pos+1, ..., pos+R-1 (mla_enqueue = R 1; mla_enqueue_rows for verify, R <= MLA_RMAX). Every row's
// result is bit-identical to what the one-row call at that position produces (same kernels, same per-row
// arithmetic; rows only share loads). Static launch shapes for a given R, no host synchronisation, position from
// device memory.
//
// Kernels per call (all on the caller's stream):
//   1 k_mla_glue1  q_a GatedNorm (* alpha_q) -> q8_1;  kv_a GatedNorm (* alpha_kv) -> kv cache c;  k_rope (interleaved
//                  rope) -> kv cache;  indexer key rms*w + NEOX rope -> ik cache;  iw / sqrt(8192);  rope cos/sin table
//                  (convention: mla_rope_mode);  clears this call's histograms and tickets (scratch needs no initialisation)
//   2 k_mla_qb     q_b | iq_b (14336 x 1536, Q4_K, dp4a against q8_1 of the q latent), weights read once for all rows
//   3 k_mla_glue2  q_abs_h = k_b[h] q_nope_h (Q5_0 rows, f32 activation), rope of q_rope (interleaved) and of iq (NEOX),
//                  attention scale folded into the f16 query rows [q_abs | q_rope] (576), f16 indexer queries
//   4 k_idx_scan   tensor-core scores of the 64 indexer heads against every cached key (mma m16n8k16 f16 -> f32),
//                  ReLU * iw, sum over heads in a fixed order; persistent grid, 64-key tiles at absolute positions;
//                  also the 2048-bin histogram of the top 11 bits of the score keys (pass 1 of the radix select)
//   5 k_topk_a     pass 2 (bits 20..10) over the bin that holds the 2048th largest score
//   6 k_topk_b     pass 3 (bits 9..0), exact threshold key T, number of ties at T to take (lowest positions first),
//                  per-block output offsets (last block)
//   7 k_topk_c     ascending-position list of the 2048 selected positions (or 0..n-1 when n <= 2048, or the forced list)
//   8 k_mla_attn   per (row, split of 128 selected positions): gather [c | k_rope] rows (cp.async), S = Q K^T and O = P V on
//                  tensor cores (f16 in, f32 accumulate), f32 online softmax; partial (m, l, O[32][512]) per split
//   9 k_mla_out    per (row, head): merge the 16 splits in fixed order, v_b[h] (Q4_K, f32 activation), * sigmoid(gate),
//                  f32 + q8_1 out
// For n = pos + 1 <= 2048 kernels 4-6 return at once (every position is attended: the spec's min(2048, n) rule).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "iface.h"
#include "../core/mv.cuh"
#include "fp8.cuh"
#include "q8f.cuh"

namespace g4 {

constexpr int MLA_RMAX = 8;                                   // verify rows per call
constexpr int MLA_QBROWS = MLA_H * MLA_QHD + IDX_H * IDX_D;   // 6144 + 8192 = 14336
constexpr int MLA_NSPLIT = 16, MLA_SPLIT = IDX_TOPK / MLA_NSPLIT;   // 16 splits x 128 selected positions
constexpr int TK_G = 16;                                      // top-k blocks per row
constexpr int SCAN_TILE = 64, SCAN_STAGES = 3, SCAN_LDK = IDX_D + 8;   // keys per tile; smem row stride (halves)
constexpr double MLA_ALPHA_Q = 1.2909944487358056;            // sqrt(2560/1536)
constexpr double MLA_ALPHA_KV = 2.2360679774997896;           // sqrt(2560/512)
// scale = 192^-1/2 * mscale^2, mscale = 0.1 ln 32 + 1 (spec §6: 0.130860799963)
constexpr double MLA_MSCALE = 1.3465735902799727;
constexpr double MLA_SCALE = 0.07216878364870322 * MLA_MSCALE * MLA_MSCALE;
constexpr double IDX_WSCALE = 0.011048543456039806;           // 1/sqrt(64*128)

namespace mla {

// ------------------------------------------------------------------------------------------ scratch layout
struct TkState {      // per row
    unsigned b1, above1, b2, above2, T, need;
    int ticket, pad;
    unsigned gt21[TK_G];
    int base[TK_G], eqbase[TK_G];
};
struct Scr {
    int8_t* qa_q8;     // [R][q8_bytes(1536)]
    float* qb;         // [R][14336]  q (32 x 192) | iq (64 x 128)
    half* Q;           // [R][32][576] scaled [q_abs | q_rope]
    half* iq;          // [R][64][128]
    float* iw;         // [R][64]
    float* rope;       // [R][32][2] cos, sin
    float* scores;     // [R][max_ctx]
    unsigned* hist1;   // [R][2048]
    unsigned* hist2;   // [R][2048]
    unsigned* hist3;   // [R][TK_G][1024]
    TkState* tk;       // [R]
    int* sel;          // [R][2048]
    float* pm;         // [R][NSPLIT][32]
    float* pl;         // [R][NSPLIT][32]
    float* po;         // [R][NSPLIT][32][512]
    float* qa_f;       // [R][1536] f32 of the q latent (FP8 weights: q_b | iq_b take f32 activations)
};
__host__ __device__ inline size_t al256(size_t x) { return (x + 255) & ~(size_t) 255; }
inline size_t scr_layout(int max_ctx, int R, char* base, Scr* s) {
    size_t o = 0;
    auto take = [&](size_t bytes) { char* p = base ? base + o : nullptr; o += al256(bytes); return p; };
    Scr t;
    t.qa_q8 = (int8_t*) take((size_t) R * q8_bytes(MLA_QR));
    t.qb = (float*) take((size_t) R * MLA_QBROWS * 4);
    t.Q = (half*) take((size_t) R * MLA_H * MLA_KV * 2);
    t.iq = (half*) take((size_t) R * IDX_H * IDX_D * 2);
    t.iw = (float*) take((size_t) R * IDX_H * 4);
    t.rope = (float*) take((size_t) R * 64 * 4);
    t.scores = (float*) take((size_t) R * max_ctx * 4);
    t.hist1 = (unsigned*) take((size_t) R * 2048 * 4);
    t.hist2 = (unsigned*) take((size_t) R * 2048 * 4);
    t.hist3 = (unsigned*) take((size_t) R * TK_G * 1024 * 4);
    t.tk = (TkState*) take((size_t) R * sizeof(TkState));
    t.sel = (int*) take((size_t) R * IDX_TOPK * 4);
    t.pm = (float*) take((size_t) R * MLA_NSPLIT * MLA_H * 4);
    t.pl = (float*) take((size_t) R * MLA_NSPLIT * MLA_H * 4);
    t.po = (float*) take((size_t) R * MLA_NSPLIT * MLA_H * MLA_KVR * 4);
    t.qa_f = (float*) take((size_t) R * MLA_QR * 4);
    if (s) *s = t;
    return o;
}

// ------------------------------------------------------------------------------------------ helpers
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
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((unsigned) b << 16); }
// deterministic block sum (blockDim.x = NT, multiple of 32); every thread gets the result
template <int NT>
__device__ __forceinline__ float bsum(float v, float* sh) {
    v = wsum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) s += sh[i];
    return s;
}
// llama.cpp quantize_q8_1 of one 32-group held one value per lane; group index gi
__device__ __forceinline__ void q8_group(int8_t* dst, int K, int gi, float v) {
    const float amax = wmax(fabsf(v));
    const float d = amax / 127.f;
    const int q = amax == 0.f ? 0 : (int) roundf(v / d);
    const float sum = wsum((float) q);
    const int lane = threadIdx.x & 31;
    dst[gi * 32 + lane] = (int8_t) q;
    if (lane == 0) reinterpret_cast<half2*>(dst + K)[gi] = __floats2half2_rn(d, d * sum);
}
// exact float of byte k of w (0..255) minus off, without an int->float conversion (I2F is 1/8 rate on sm_87):
// the byte becomes the low mantissa bits of 2^23
template <int K> __device__ __forceinline__ float bytef(unsigned w, float off) {
    return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7540 | K)) - (8388608.f + off);
}
// score -> unsigned key with the same order (larger score = larger key); -0 counts as +0
__device__ __forceinline__ unsigned fkey(float s) {
    unsigned u = __float_as_uint(s);
    if ((u << 1) == 0) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], const half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 16-byte async copy global -> shared; src_bytes 0 = zero fill
__device__ __forceinline__ void cp16(void* sdst, const void* gsrc, int src_bytes) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gsrc), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// ------------------------------------------------------------------------------------------ 1: glue1
// RoPE angle convention (the one switch; spec §6.1). Default 0 = "hf32", the publisher's code: float32
// frequencies, angle = float32(float32(p) * f32), float32 cos/sin rounded to BF16 (the model dtype). The publisher's
// float32 frequencies are not the float32 rounding of the FP64 ones (13 of 32 differ by 1-2 ulp: they come from
// float32 arithmetic on the config constants), so they are the fixed table HF32_FREQ below, generated with the
// float32 emulation of transformers' _compute_yarn_parameters in tools/ref/gigachat4_ref.py (INV_FREQ32; theta 1e5,
// factor 32, original 32768, beta 32/1, ramp 14..24). 1 = "f64": FP64 frequencies from MlaW::rope_freq, FP64 angle,
// reduced mod 2 pi in FP64, f32 sincos of the reduced angle (the FP64 reference's default). 2 = "ggml32" (llama.cpp
// CUDA): extrap = float32(p) * powf(powf(1e5, -2/64), i), YaRN blend on the float32 angles, cosf/sinf.
inline int& mla_rope_mode() { static int m = 0; return m; }
static __constant__ unsigned HF32_FREQ[32] = {
    0x3f800000, 0x3f32a506, 0x3ef953cf, 0x3eadfcff, 0x3e72d423, 0x3e297409, 0x3dec7fd6, 0x3da50956, 0x3d6655c2, 0x3d20bc1d, 0x3ce054d2,
    0x3c9c8b97, 0x3c5a7bf2, 0x3c187705, 0x3bd4ca15, 0x3b861b1b, 0x3b2716f7, 0x3acd2e2d, 0x3a77416b, 0x3a1140aa, 0x39a4a2cf, 0x39309e6f,
    0x38ac4f8e, 0x3808f1bc, 0x36ba7753, 0x36821f2b, 0x36359b1b, 0x35fd75d4, 0x35b0df52, 0x3576da96, 0x352c431d, 0x34f06b6d};
__device__ __forceinline__ void rope_cs(int mode, int pos, int i, const double* f64, float theta_scale, float& cn, float& sn) {
    if (mode == 0) {
        const float a = __fmul_rn((float) pos, __uint_as_float(HF32_FREQ[i]));
        cn = __bfloat162float(__float2bfloat16_rn(cosf(a)));
        sn = __bfloat162float(__float2bfloat16_rn(sinf(a)));
    } else if (mode == 1) {
        // FP64 angle, reduced mod 2 pi in FP64 (error ~1e-11 rad at 1M positions), f32 sincos of the reduced angle
        const double a = (double) pos * f64[i];
        const double k = rint(a * 0.15915494309189535);
        const float rr = (float) fma(-k, 6.283185307179586, a);
        sincosf(rr, &sn, &cn);
    } else {
        const float extrap = __fmul_rn((float) pos, powf(theta_scale, (float) i));
        const float interp = __fmul_rn(1.f / 32.f, extrap);
        const float y = ((float) i - 14.f) / 10.f;
        const float mix = 1.f - fminf(1.f, fmaxf(0.f, y));
        const float a = interp * (1.f - mix) + extrap * mix;
        const float ms = (1.f / (1.f + 0.1f * logf(32.f))) * (1.f + 0.1f * logf(32.f));
        cn = cosf(a) * ms; sn = sinf(a) * ms;
    }
}
struct G1P {
    const int* pos; const float* proj; GNW qn, kvn; const float* ik_norm; const double* freq; int rope_mode; float theta_scale;
    half* kv; half* ik; int max_ctx; Scr s;
};
constexpr int G1_T = 256, G1_QB = MLA_QR / 128, G1_KB = MLA_KVR / 128, G1_NB = G1_QB + G1_KB + 1;

// GatedNorm of a D-vector x; this block finishes elements [e0, e0+128): out(i) = 2*y_i*g_i*alpha
template <int D>
__device__ __forceinline__ float gn_block(const float* x, const GNW& w, int e0, float alpha, float* sh) {
    float* ys = sh;            // [D]
    float* us = sh + D;        // [16]
    float* red = sh + D + 16;  // [8]
    const int tid = threadIdx.x;
    float ss = 0.f;
    for (int i = tid; i < D; i += G1_T) { const float v = x[i]; ys[i] = v; ss += v * v; }
    ss = bsum<G1_T>(ss, red);
    const float rs = rsqrtf(ss / (float) D + EPS);
    for (int i = tid; i < D; i += G1_T) ys[i] = ys[i] * rs * w.w[i];
    __syncthreads();
    {   // u_r = silu(up_r . y): 16 threads per row r, 16-byte loads of 8 bf16, fixed order
        const int r = tid >> 4, sub = tid & 15;
        float a = 0.f;
        for (int c = sub; c < D / 8; c += 16) {
            const int4 u = __ldg(reinterpret_cast<const int4*>(w.up + (size_t) r * D) + c);
            const unsigned uw[4] = {(unsigned) u.x, (unsigned) u.y, (unsigned) u.z, (unsigned) u.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a = fmaf(__uint_as_float(uw[j] << 16), ys[c * 8 + 2 * j], a);
                a = fmaf(__uint_as_float(uw[j] & 0xFFFF0000u), ys[c * 8 + 2 * j + 1], a);
            }
        }
#pragma unroll
        for (int o = 8; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (sub == 0) us[r] = a / (1.f + expf(-a));   // silu
    }
    __syncthreads();
    float out = 0.f;
    if (tid < 128) {
        const int i = e0 + tid;
        const int4* dp = reinterpret_cast<const int4*>(w.down + (size_t) i * 16);
        const int4 d0 = __ldg(dp), d1 = __ldg(dp + 1);
        const unsigned dw[8] = {(unsigned) d0.x, (unsigned) d0.y, (unsigned) d0.z, (unsigned) d0.w,
                                (unsigned) d1.x, (unsigned) d1.y, (unsigned) d1.z, (unsigned) d1.w};
        float z = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            z = fmaf(__uint_as_float(dw[k] << 16), us[2 * k], z);
            z = fmaf(__uint_as_float(dw[k] & 0xFFFF0000u), us[2 * k + 1], z);
        }
        const float g = 1.f / (1.f + expf(-z));
        out = 2.f * ys[i] * g * alpha;
    }
    return out;
}

__global__ void __launch_bounds__(G1_T) k_mla_glue1(G1P p) {
    __shared__ float sh[MLA_QR + 16 + 8 + 256];
    const int r = blockIdx.y, b = blockIdx.x, tid = threadIdx.x;
    const int pos = *p.pos + r;
    const float* x = p.proj + (size_t) r * MLA_PROJ;
    // clear this call's top-k histograms / ticket of row r (slices over the blocks)
    {
        unsigned* h1 = p.s.hist1 + (size_t) r * 2048;
        unsigned* h2 = p.s.hist2 + (size_t) r * 2048;
        for (int i = b * G1_T + tid; i < 4096; i += G1_NB * G1_T) (i < 2048 ? h1[i] : h2[i - 2048]) = 0u;
        if (b == 0 && tid == 0) p.s.tk[r].ticket = 0;
    }
    const bool wr = pos < p.max_ctx;
    if (b < G1_QB) {
        const float v = gn_block<MLA_QR>(x + MLA_P_QA, p.qn, b * 128, (float) MLA_ALPHA_Q, sh);
        if (tid < 128) {
            q8_group(p.s.qa_q8 + (size_t) r * q8_bytes(MLA_QR), MLA_QR, b * 4 + (tid >> 5), v);
            p.s.qa_f[(size_t) r * MLA_QR + b * 128 + tid] = v;
        }
        return;
    }
    if (b < G1_QB + G1_KB) {
        const int e0 = (b - G1_QB) * 128;
        const float v = gn_block<MLA_KVR>(x + MLA_P_KVA, p.kvn, e0, (float) MLA_ALPHA_KV, sh);
        if (tid < 128 && wr) p.kv[(size_t) pos * MLA_KV + e0 + tid] = __float2half_rn(v);
        return;
    }
    // misc block: rope table, k_rope, indexer key, iw
    float* cs = sh;  // [32][2]
    if (tid < 32) {
        float cn, sn;
        rope_cs(p.rope_mode, pos, tid, p.freq, p.theta_scale, cn, sn);
        cs[2 * tid] = cn; cs[2 * tid + 1] = sn;
        p.s.rope[(size_t) r * 64 + 2 * tid] = cn;
        p.s.rope[(size_t) r * 64 + 2 * tid + 1] = sn;
    }
    __syncthreads();
    if (tid < 32) {  // k_rope: interleaved pairs (2i, 2i+1)
        const float a = x[MLA_P_KVA + MLA_KVR + 2 * tid], bb = x[MLA_P_KVA + MLA_KVR + 2 * tid + 1];
        const float c = cs[2 * tid], s = cs[2 * tid + 1];
        if (wr) {
            p.kv[(size_t) pos * MLA_KV + MLA_KVR + 2 * tid] = __float2half_rn(a * c - bb * s);
            p.kv[(size_t) pos * MLA_KV + MLA_KVR + 2 * tid + 1] = __float2half_rn(a * s + bb * c);
        }
    }
    if (tid < IDX_H) p.s.iw[(size_t) r * IDX_H + tid] = x[MLA_P_IW + tid] * (float) IDX_WSCALE;
    // indexer key: rms * w over 128 (threads 0..127), NEOX rope on dims 0..63
    float* ys = sh + 64;
    float v = tid < IDX_D ? x[MLA_P_IK + tid] : 0.f;
    const float ss = bsum<G1_T>(v * v, sh + 64 + 128);
    const float rs = rsqrtf(ss / (float) IDX_D + EPS);
    if (tid < IDX_D) ys[tid] = v * rs * p.ik_norm[tid];
    __syncthreads();
    if (tid < IDX_D && wr) {
        float o;
        if (tid < 32) o = ys[tid] * cs[2 * tid] - ys[tid + 32] * cs[2 * tid + 1];
        else if (tid < 64) o = ys[tid] * cs[2 * (tid - 32)] + ys[tid - 32] * cs[2 * (tid - 32) + 1];
        else o = ys[tid];
        p.ik[(size_t) pos * IDX_D + tid] = __float2half_rn(o);
    }
}

// ------------------------------------------------------------------------------------------ 2: q_b | iq_b
constexpr int QB_NW = 8;
__global__ void __launch_bounds__(QB_NW * 32) k_mla_qb(const uint8_t* qs, const uint8_t* meta, const int8_t* act, int R, float* out) {
    using F = mv::FQ4K<MLA_QR>;
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int wg = blockIdx.x * QB_NW + (threadIdx.x >> 5);
    if (wg * RPW >= MLA_QBROWS) return;
    const long row0 = (long) wg * RPW;
    const F f{qs, meta};
    mv::Tile<F, RPW> t;
    mv::tile_load<F, MLA_QR, RPW>(f, row0, t);
    const int lane = threadIdx.x & 31;
    for (int r = 0; r < R; ++r) {
        float o[RPW];
        mv::tile_dot<F, MLA_QR, RPW>(f, t, mv::Act<MLA_QR>{act + (size_t) r * q8_bytes(MLA_QR)}, o);
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) out[(size_t) r * MLA_QBROWS + row0 + i] = o[i];
    }
}

// ------------------------------------------------------------------------------------------ 3: glue2
struct G2P { const uint8_t* kb_qs; const uint32_t* kb_qh; const half* kb_d; Scr s; int abs_done; };  // abs_done: Q[c] written by k_mla_abs_f8
constexpr int G2_NB = MLA_H * 4 + IDX_H / 8;  // 128 absorption blocks + 8 indexer-query blocks

__global__ void __launch_bounds__(128) k_mla_glue2(G2P p) {
    const int r = blockIdx.y, b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* qb = p.s.qb + (size_t) r * MLA_QBROWS;
    const float* cs = p.s.rope + (size_t) r * 64;
    const float sc = (float) MLA_SCALE;
    if (b < MLA_H * 4) {
        const int h = b >> 2, qtr = b & 3;
        __shared__ float qn[4 * 33];
        half* Q = p.s.Q + ((size_t) r * MLA_H + h) * MLA_KV;
        if (p.abs_done) {   // FP8 weights: only the q_rope part here
            if (qtr == 0 && tid < 32) {
                const float a = qb[h * MLA_QHD + MLA_DN + 2 * tid], bb = qb[h * MLA_QHD + MLA_DN + 2 * tid + 1];
                const float c = cs[2 * tid], s = cs[2 * tid + 1];
                Q[MLA_KVR + 2 * tid] = __float2half_rn((a * c - bb * s) * sc);
                Q[MLA_KVR + 2 * tid + 1] = __float2half_rn((a * s + bb * c) * sc);
            }
            return;
        }
        const int chunk = lane & 3;
        int4 q[4]; uint32_t qh[4]; float d[4];
#pragma unroll
        for (int ps = 0; ps < 4; ++ps) {   // weight loads first: they do not depend on the activation
            const long row = (long) h * MLA_KVR + qtr * 128 + ps * 32 + warp * 8 + (lane >> 2);
            q[ps] = __ldg(reinterpret_cast<const int4*>(p.kb_qs + row * 64) + chunk);
            qh[ps] = __ldg(p.kb_qh + row * 4 + chunk);
            d[ps] = __half2float(__ldg(p.kb_d + row * 4 + chunk));
        }
        qn[(tid >> 5) * 33 + (tid & 31)] = qb[h * MLA_QHD + tid];   // padded: the 4 chunks sit in different banks
        __syncthreads();
        const float* xa = qn + chunk * 33;
#pragma unroll
        for (int ps = 0; ps < 4; ++ps) {
            const int c = qtr * 128 + ps * 32 + warp * 8 + (lane >> 2);
            const uint32_t w[4] = {(uint32_t) q[ps].x, (uint32_t) q[ps].y, (uint32_t) q[ps].z, (uint32_t) q[ps].w};
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // values 4i..4i+3: low nibbles | 5th bit (qh bit 4i+k)
                const uint32_t vh = qh[ps] >> (4 * i);
                const uint32_t v = (w[i] & 0x0F0F0F0Fu) | ((vh << 4) & 0x10u) | ((vh << 11) & 0x1000u) | ((vh << 18) & 0x100000u) | ((vh << 25) & 0x10000000u);
                acc = fmaf(bytef<0>(v, 16.f), xa[4 * i + 0], acc);
                acc = fmaf(bytef<1>(v, 16.f), xa[4 * i + 1], acc);
                acc = fmaf(bytef<2>(v, 16.f), xa[4 * i + 2], acc);
                acc = fmaf(bytef<3>(v, 16.f), xa[4 * i + 3], acc);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // values 16+4i..: high nibbles | qh bit 16+4i+k
                const uint32_t vh = qh[ps] >> (16 + 4 * i);
                const uint32_t v = ((w[i] >> 4) & 0x0F0F0F0Fu) | ((vh << 4) & 0x10u) | ((vh << 11) & 0x1000u) | ((vh << 18) & 0x100000u) | ((vh << 25) & 0x10000000u);
                acc = fmaf(bytef<0>(v, 16.f), xa[16 + 4 * i + 0], acc);
                acc = fmaf(bytef<1>(v, 16.f), xa[16 + 4 * i + 1], acc);
                acc = fmaf(bytef<2>(v, 16.f), xa[16 + 4 * i + 2], acc);
                acc = fmaf(bytef<3>(v, 16.f), xa[16 + 4 * i + 3], acc);
            }
            float sv = acc * d[ps];
            sv += __shfl_xor_sync(0xffffffffu, sv, 1);
            sv += __shfl_xor_sync(0xffffffffu, sv, 2);
            if (chunk == 0) Q[c] = __float2half_rn(sv * sc);
        }
        if (qtr == 0 && tid < 32) {  // q_rope, interleaved pairs
            const float a = qb[h * MLA_QHD + MLA_DN + 2 * tid], bb = qb[h * MLA_QHD + MLA_DN + 2 * tid + 1];
            const float c = cs[2 * tid], s = cs[2 * tid + 1];
            Q[MLA_KVR + 2 * tid] = __float2half_rn((a * c - bb * s) * sc);
            Q[MLA_KVR + 2 * tid + 1] = __float2half_rn((a * s + bb * c) * sc);
        }
        return;
    }
    // indexer queries: heads j0 .. j0+7, NEOX rope on dims 0..63
    const int j0 = (b - MLA_H * 4) * 8;
    for (int idx = tid; idx < 8 * 64; idx += 128) {
        const int j = j0 + idx / 64, e = idx % 64;
        const float* q = qb + MLA_H * MLA_QHD + j * IDX_D;
        half* o = p.s.iq + ((size_t) r * IDX_H + j) * IDX_D;
        if (e < 32) {
            const float a = q[e], bb = q[e + 32], c = cs[2 * e], s = cs[2 * e + 1];
            o[e] = __float2half_rn(a * c - bb * s);
            o[e + 32] = __float2half_rn(bb * c + a * s);
        } else {
            const int d0 = 64 + (e - 32) * 2;
            o[d0] = __float2half_rn(q[d0]);
            o[d0 + 1] = __float2half_rn(q[d0 + 1]);
        }
    }
}

// ------------------------------------------------------------------------------------------ 4: indexer scan
// Block = 4 warps; warp w owns indexer heads 16w..16w+15. Persistent grid over 64-key tiles at absolute positions
// (tile t = keys [64 t, 64 t + 64)), cp.async ring of SCAN_STAGES tiles; rows past the largest position of the call
// are zero-filled. All rows of a call share each key tile: for every row the warp runs the same instruction
// sequence on the same fragments (its A fragments: the row's 16 heads, loaded once when R = 1, per tile otherwise),
// and a row's scores are written for its keys <= pos_r only (an mma output column does not depend on the other
// columns of its tile: bench/g4_mla_test.cu tile).
constexpr size_t SCAN_SMEM_TILE = (size_t) SCAN_TILE * SCAN_LDK * 2;
inline size_t scan_smem(int R) { return SCAN_STAGES * SCAN_SMEM_TILE + (size_t) R * 4 * SCAN_TILE * 4; }
struct ScanP { const int* pos; const half* ik; int max_ctx; int R; const int* force; int thr; Scr s; };
// rows with pos + 1 > threshold are scored (IDX_TOPK; tests set 0 to score every row)
inline int& mla_scan_threshold() { static int t = IDX_TOPK; return t; }
// tests: when set, mla_enqueue_rows records ev[j] before kernel j (9 kernels) and ev[9] after the last
inline cudaEvent_t* g_stage_events = nullptr;

__device__ __forceinline__ void scan_afrag(const half* iq, int r, int w, unsigned (&a)[8][4], float& iw0, float& iw1, const float* iwp) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const half* q = iq + ((size_t) r * IDX_H + 16 * w) * IDX_D;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        a[k][0] = __ldg(reinterpret_cast<const unsigned*>(q + gid * IDX_D + 16 * k + 2 * tig));
        a[k][1] = __ldg(reinterpret_cast<const unsigned*>(q + (gid + 8) * IDX_D + 16 * k + 2 * tig));
        a[k][2] = __ldg(reinterpret_cast<const unsigned*>(q + gid * IDX_D + 16 * k + 8 + 2 * tig));
        a[k][3] = __ldg(reinterpret_cast<const unsigned*>(q + (gid + 8) * IDX_D + 16 * k + 8 + 2 * tig));
    }
    iw0 = __ldg(iwp + (size_t) r * IDX_H + 16 * w + gid);
    iw1 = __ldg(iwp + (size_t) r * IDX_H + 16 * w + gid + 8);
}

__global__ void __launch_bounds__(128) k_idx_scan(ScanP p) {
    extern __shared__ __align__(16) unsigned char smem[];
    if (p.force) return;
    const int pos0 = *p.pos, R = p.R;
    const int maxpos = min(pos0 + R - 1, p.max_ctx - 1);
    if (maxpos + 1 <= p.thr) return;   // no row needs a selection
    const int nt = (maxpos + SCAN_TILE) / SCAN_TILE;
    const int cnt = nt > (int) blockIdx.x ? (nt - 1 - (int) blockIdx.x) / (int) gridDim.x + 1 : 0;
    if (cnt == 0) return;
    half* Ks = reinterpret_cast<half*>(smem);
    float* part = reinterpret_cast<float*>(smem + SCAN_STAGES * SCAN_SMEM_TILE);   // [R][4][64]
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    unsigned a[8][4];
    float iw0, iw1;
    if (R == 1) scan_afrag(p.s.iq, 0, w, a, iw0, iw1, p.s.iw);
    auto load = [&](int i, int stage) {
        const int t = (int) blockIdx.x + i * (int) gridDim.x;
        half* dst = Ks + (size_t) stage * SCAN_TILE * SCAN_LDK;
#pragma unroll
        for (int c = tid; c < SCAN_TILE * 16; c += 128) {
            const int row = c >> 4, ch = c & 15, kp = t * SCAN_TILE + row;
            const bool ok = kp <= maxpos;
            cp16(dst + row * SCAN_LDK + ch * 8, p.ik + (size_t) (ok ? kp : 0) * IDX_D + ch * 8, ok ? 16 : 0);
        }
    };
#pragma unroll
    for (int s = 0; s < SCAN_STAGES - 1; ++s) { if (s < cnt) load(s, s); cp_commit(); }
    for (int i = 0; i < cnt; ++i) {
        if (i + SCAN_STAGES - 1 < cnt) load(i + SCAN_STAGES - 1, (i + SCAN_STAGES - 1) % SCAN_STAGES);
        cp_commit();
        cp_wait<SCAN_STAGES - 1>();
        __syncthreads();
        const int t = (int) blockIdx.x + i * (int) gridDim.x;
        const half* T = Ks + (size_t) (i % SCAN_STAGES) * SCAN_TILE * SCAN_LDK;
        for (int r = 0; r < R; ++r) {
            if (pos0 + r + 1 <= p.thr) continue;
            if (R > 1) scan_afrag(p.s.iq, r, w, a, iw0, iw1, p.s.iw);
            float d[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
#pragma unroll
            for (int np = 0; np < 4; ++np) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    unsigned bq[4];
                    ldsm_x4(bq, T + (np * 16 + (lane & 7) + (lane >> 4) * 8) * SCAN_LDK + k * 16 + ((lane >> 3) & 1) * 8);
                    mma16816(d[2 * np], a[k], bq[0], bq[1]);
                    mma16816(d[2 * np + 1], a[k], bq[2], bq[3]);
                }
            }
            // ReLU * iw for the thread's two heads, then the 8 head pairs of the warp (butterfly over gid)
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float s = fmaf(fmaxf(d[j][2 + c], 0.f), iw1, fmaxf(d[j][c], 0.f) * iw0);
                    s += __shfl_xor_sync(0xffffffffu, s, 4);
                    s += __shfl_xor_sync(0xffffffffu, s, 8);
                    s += __shfl_xor_sync(0xffffffffu, s, 16);
                    if (gid == 0) part[(r * 4 + w) * SCAN_TILE + j * 8 + tig * 2 + c] = s;
                }
        }
        __syncthreads();
        for (int e = tid; e < R * SCAN_TILE; e += 128) {
            const int rr = e / SCAN_TILE, key = e % SCAN_TILE, kp = t * SCAN_TILE + key, pr = pos0 + rr;
            if (pr + 1 > p.thr && kp <= pr) {
                const float* pp = part + rr * 4 * SCAN_TILE + key;
                const float sc = ((pp[0] + pp[SCAN_TILE]) + pp[2 * SCAN_TILE]) + pp[3 * SCAN_TILE];
                p.s.scores[(size_t) rr * p.max_ctx + kp] = sc;
                atomicAdd(p.s.hist1 + (size_t) rr * 2048 + (fkey(sc) >> 21), 1u);
            }
        }
        // part and the stage refilled next are rewritten only after the next iteration's __syncthreads
    }
    cp_wait<0>();
}

// ------------------------------------------------------------------------------------------ 5-7: top-k
constexpr int TK_T = 512;
struct TkP { const int* pos; int max_ctx; const int* force; int* sel_out; Scr s; };

// exclusive block scan of one int per thread (TK_T threads); returns the exclusive prefix, *tot = block total
__device__ __forceinline__ int bscan(int v, int* sh, int* tot) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) sh[warp] = x;
    __syncthreads();
    int base = 0, all = 0;
#pragma unroll
    for (int i = 0; i < TK_T / 32; ++i) { const int t = sh[i]; base += i < warp ? t : 0; all += t; }
    *tot = all;
    return base + x - v;
}
// bin b of a histogram h[NB] (descending order of bins) such that above(b) < target <= above(b) + h[b],
// above(b) = sum of bins > b. Requires sum(h) >= target. Result in *bin, *above (all threads).
template <int NB>
__device__ __forceinline__ void find_bin(const unsigned* h, unsigned target, int* sh, unsigned* bin, unsigned* above) {
    constexpr int PER = NB / TK_T;
    const int tid = threadIdx.x;
    unsigned loc = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) loc += h[NB - 1 - (tid * PER + j)];
    int tot;
    const unsigned before = (unsigned) bscan((int) loc, sh, &tot);
    __shared__ unsigned rb[2];
    unsigned acc = before;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int b = NB - 1 - (tid * PER + j);
        const unsigned c = h[b];
        if (acc < target && acc + c >= target) { rb[0] = (unsigned) b; rb[1] = acc; }
        acc += c;
    }
    __syncthreads();
    *bin = rb[0]; *above = rb[1];
    __syncthreads();
}
__device__ __forceinline__ void slice_of(int n, int g, int& i0, int& i1) {
    const int L = (n + TK_G - 1) / TK_G;
    i0 = min(n, g * L); i1 = min(n, i0 + L);
}

__global__ void __launch_bounds__(TK_T) k_topk_a(TkP p) {
    const int r = blockIdx.y, g = blockIdx.x, tid = threadIdx.x;
    const int n = *p.pos + r + 1;
    if (p.force || n <= IDX_TOPK || n > p.max_ctx) return;
    __shared__ unsigned h[2048];
    __shared__ int sh[TK_T / 32];
    const unsigned* h1 = p.s.hist1 + (size_t) r * 2048;
    for (int i = tid; i < 2048; i += TK_T) h[i] = h1[i];
    __syncthreads();
    unsigned b1, above1;
    find_bin<2048>(h, IDX_TOPK, sh, &b1, &above1);
    for (int i = tid; i < 2048; i += TK_T) h[i] = 0;
    __syncthreads();
    int i0, i1;
    slice_of(n, g, i0, i1);
    const float* sc = p.s.scores + (size_t) r * p.max_ctx;
    for (int i = i0 + tid; i < i1; i += TK_T) {
        const unsigned k = fkey(sc[i]);
        if ((k >> 21) == b1) atomicAdd(&h[(k >> 10) & 2047], 1u);
    }
    __syncthreads();
    unsigned* h2 = p.s.hist2 + (size_t) r * 2048;
    for (int i = tid; i < 2048; i += TK_T) if (h[i]) atomicAdd(h2 + i, h[i]);
    if (g == 0 && tid == 0) { p.s.tk[r].b1 = b1; p.s.tk[r].above1 = above1; }
}

__global__ void __launch_bounds__(TK_T) k_topk_b(TkP p) {
    const int r = blockIdx.y, g = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n = *p.pos + r + 1;
    if (p.force || n <= IDX_TOPK || n > p.max_ctx) return;
    __shared__ unsigned h[2048];
    __shared__ int sh[TK_T / 32];
    __shared__ int last;
    TkState& st = p.s.tk[r];
    const unsigned b1 = st.b1, above1 = st.above1;
    const unsigned* h2 = p.s.hist2 + (size_t) r * 2048;
    for (int i = tid; i < 2048; i += TK_T) h[i] = h2[i];
    __syncthreads();
    unsigned b2, above2;
    find_bin<2048>(h, IDX_TOPK - above1, sh, &b2, &above2);
    const unsigned p21 = (b1 << 11) | b2;
    for (int i = tid; i < 1024; i += TK_T) h[i] = 0;
    __syncthreads();
    int i0, i1;
    slice_of(n, g, i0, i1);
    const float* sc = p.s.scores + (size_t) r * p.max_ctx;
    int gt = 0;
    for (int i = i0 + tid; i < i1; i += TK_T) {
        const unsigned k = fkey(sc[i]), k21 = k >> 10;
        if (k21 > p21) ++gt;
        else if (k21 == p21) atomicAdd(&h[k & 1023], 1u);
    }
    int gtot;
    bscan(gt, sh, &gtot);
    unsigned* h3 = p.s.hist3 + ((size_t) r * TK_G + g) * 1024;
    for (int i = tid; i < 1024; i += TK_T) h3[i] = h[i];
    if (tid == 0) st.gt21[g] = (unsigned) gtot;
    if (g == 0 && tid == 0) { st.b2 = b2; st.above2 = above2; }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&st.ticket, 1) == TK_G - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // last block: total pass-3 histogram, threshold, ties, per-block offsets
    const unsigned* H3 = p.s.hist3 + (size_t) r * TK_G * 1024;
    for (int i = tid; i < 1024; i += TK_T) {
        unsigned s = 0;
        for (int gg = 0; gg < TK_G; ++gg) s += __ldcg(H3 + gg * 1024 + i);
        h[i] = s;
    }
    __syncthreads();
    unsigned b3, above3;
    find_bin<1024>(h, IDX_TOPK - above1 - above2, sh, &b3, &above3);
    const unsigned need = IDX_TOPK - above1 - above2 - above3;
    __shared__ unsigned gtT[TK_G], eqT[TK_G];
    if (warp < TK_G) {   // TK_T / 32 == TK_G warps: warp gg sums the bins above b3 of block gg
        const int gg = warp;
        unsigned s = 0;
        for (int i = (int) b3 + 1 + lane; i < 1024; i += 32) s += __ldcg(H3 + gg * 1024 + i);
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) { gtT[gg] = __ldcg(&st.gt21[gg]) + s; eqT[gg] = __ldcg(H3 + gg * 1024 + b3); }
    }
    __syncthreads();
    if (tid == 0) {
        unsigned acc = 0, eacc = 0;
        for (int gg = 0; gg < TK_G; ++gg) {
            st.base[gg] = (int) acc; st.eqbase[gg] = (int) eacc;
            const unsigned take = eacc >= need ? 0u : min(eqT[gg], need - eacc);
            acc += gtT[gg] + take; eacc += eqT[gg];
        }
        st.T = (p21 << 10) | b3; st.need = need;
        st.ticket = 0;
    }
}
static_assert(TK_T / 32 == TK_G, "k_topk_b last block: one warp per top-k block");

__global__ void __launch_bounds__(TK_T) k_topk_c(TkP p) {
    const int r = blockIdx.y, g = blockIdx.x, tid = threadIdx.x;
    const int n = *p.pos + r + 1;
    int* out = p.s.sel + (size_t) r * IDX_TOPK;
    int* so = p.sel_out ? p.sel_out + (size_t) r * IDX_TOPK : nullptr;
    constexpr int PER = IDX_TOPK / TK_G;  // 128 list entries per block for the copy paths
    if (p.force || n <= IDX_TOPK || n > p.max_ctx) {
        for (int i = g * PER + tid; i < (g + 1) * PER; i += TK_T) {
            const int v = p.force ? p.force[(size_t) r * IDX_TOPK + i] : (i < n ? i : -1);
            out[i] = v;
            if (so) so[i] = v;
        }
        return;
    }
    __shared__ int sh[TK_T / 32];
    const TkState& st = p.s.tk[r];
    const unsigned T = st.T, need = st.need;
    int rs = st.base[g], re = st.eqbase[g];
    int i0, i1;
    slice_of(n, g, i0, i1);
    const float* sc = p.s.scores + (size_t) r * p.max_ctx;
    constexpr int EPT = 4;   // consecutive elements per thread per chunk
    for (int c0 = i0; c0 < i1; c0 += TK_T * EPT) {
        const int ib = c0 + tid * EPT;
        unsigned k[EPT]; int ne = 0;
#pragma unroll
        for (int e = 0; e < EPT; ++e) { const int i = ib + e; k[e] = i < i1 ? fkey(sc[i]) : 0u; ne += (i < i1 && k[e] == T) ? 1 : 0; }
        int etot, stot;
        const int eex = bscan(ne, sh, &etot);
        bool sl[EPT]; int ns = 0, er = re + eex;
#pragma unroll
        for (int e = 0; e < EPT; ++e) {
            const int i = ib + e;
            const bool eqk = i < i1 && k[e] == T;
            sl[e] = (i < i1 && k[e] > T) || (eqk && (unsigned) er < need);
            er += eqk ? 1 : 0;
            ns += sl[e] ? 1 : 0;
        }
        int o = rs + bscan(ns, sh, &stot);
#pragma unroll
        for (int e = 0; e < EPT; ++e)
            if (sl[e]) { out[o] = ib + e; if (so) so[o] = ib + e; ++o; }
        rs += stot; re += etot;
    }
}

// ------------------------------------------------------------------------------------------ 8: attention
constexpr int AT_T = 256, AT_TILE = 32, AT_STAGES = 3, AT_LD = MLA_KV + 8, AT_LDP = AT_TILE + 8;
constexpr int AT_NT = MLA_SPLIT / AT_TILE;  // 4 tiles per split
constexpr size_t AT_SMEM = (size_t) MLA_H * AT_LD * 2 + (size_t) AT_STAGES * AT_TILE * AT_LD * 2 +
                           (size_t) MLA_H * (AT_TILE + 1) * 4 + (size_t) MLA_H * AT_LDP * 2 + MLA_SPLIT * 4 + MLA_H * 4;
struct AtP { const int* pos; const half* kv; Scr s; };

__global__ void __launch_bounds__(AT_T) k_mla_attn(AtP p) {
    extern __shared__ __align__(16) unsigned char smem[];
    half* Qs = reinterpret_cast<half*>(smem);                    // [32][AT_LD]
    half* Ks = Qs + MLA_H * AT_LD;                               // [STAGES][32][AT_LD]
    float* Ss = reinterpret_cast<float*>(Ks + AT_STAGES * AT_TILE * AT_LD);   // [32][33]
    half* Ps = reinterpret_cast<half*>(Ss + MLA_H * (AT_TILE + 1));            // [32][AT_LDP]
    int* sidx = reinterpret_cast<int*>(Ps + MLA_H * AT_LDP);    // [128]
    float* corr = reinterpret_cast<float*>(sidx + MLA_SPLIT);    // [32]
    const int r = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int* sel = p.s.sel + (size_t) r * IDX_TOPK + sp * MLA_SPLIT;
    if (tid < MLA_SPLIT) sidx[tid] = sel[tid];
    __syncthreads();
    // number of tiles holding at least one selected entry (entries may be -1 anywhere for forced lists)
    int ntl = 0;
    for (int t = 0; t < AT_NT; ++t) {
        bool any = false;
        for (int i = 0; i < AT_TILE; ++i) any |= sidx[t * AT_TILE + i] >= 0;
        if (any) ntl = t + 1;
    }
    float* pm = p.s.pm + ((size_t) r * MLA_NSPLIT + sp) * MLA_H;
    float* pl = p.s.pl + ((size_t) r * MLA_NSPLIT + sp) * MLA_H;
    float* po = p.s.po + ((size_t) r * MLA_NSPLIT + sp) * MLA_H * MLA_KVR;
    if (ntl == 0) {
        if (tid < MLA_H) { pm[tid] = -INFINITY; pl[tid] = 0.f; }
        return;   // the merge skips splits with m = -inf (their O is never read)
    }
    {   // Q -> smem (first cp.async group, together with tile 0)
        const half* Q = p.s.Q + (size_t) r * MLA_H * MLA_KV;
        for (int c = tid; c < MLA_H * (MLA_KV / 8); c += AT_T) {
            const int h = c / (MLA_KV / 8), ch = c % (MLA_KV / 8);
            cp16(Qs + h * AT_LD + ch * 8, Q + h * MLA_KV + ch * 8, 16);
        }
    }
    auto load = [&](int t, int stage) {
        half* dst = Ks + (size_t) stage * AT_TILE * AT_LD;
        for (int c = tid; c < AT_TILE * (MLA_KV / 8); c += AT_T) {
            const int row = c / (MLA_KV / 8), ch = c % (MLA_KV / 8);
            const int kp = sidx[t * AT_TILE + row];
            cp16(dst + row * AT_LD + ch * 8, p.kv + (size_t) (kp >= 0 ? kp : 0) * MLA_KV + ch * 8, kp >= 0 ? 16 : 0);
        }
    };
#pragma unroll
    for (int s = 0; s < AT_STAGES - 1; ++s) { if (s < ntl) load(s, s); cp_commit(); }
    float o[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int j = 0; j < 8; ++j) o[mt][j][0] = o[mt][j][1] = o[mt][j][2] = o[mt][j][3] = 0.f;
    float m_[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, l_[4] = {0.f, 0.f, 0.f, 0.f};  // heads 4 warp + j
    const int qmt = warp & 1, qnt = warp >> 1;   // QK: this warp's m-tile (16 heads) and n-tile (8 keys)
    for (int t = 0; t < ntl; ++t) {
        if (t + AT_STAGES - 1 < ntl) load(t + AT_STAGES - 1, (t + AT_STAGES - 1) % AT_STAGES);
        cp_commit();
        cp_wait<AT_STAGES - 1>();
        __syncthreads();
        const half* Kt = Ks + (size_t) (t % AT_STAGES) * AT_TILE * AT_LD;
        {   // S = Q K^T: 16 heads x 8 keys per warp, K = 576 in 36 steps of 16 (fixed order)
            float d[4][4] = {};
#pragma unroll 3
            for (int k = 0; k < MLA_KV / 16; k += 4) {   // 4 accumulators (k mod 4), summed in fixed order below
#pragma unroll
                for (int kk = 0; kk < 4; kk += 2) {
                    unsigned a0[4], a1[4], bq[4];
                    ldsm_x4(a0, Qs + (qmt * 16 + (lane & 15)) * AT_LD + (k + kk) * 16 + (lane >> 4) * 8);
                    ldsm_x4(a1, Qs + (qmt * 16 + (lane & 15)) * AT_LD + (k + kk + 1) * 16 + (lane >> 4) * 8);
                    ldsm_x4(bq, Kt + (qnt * 8 + (lane & 7)) * AT_LD + (k + kk) * 16 + (lane >> 3) * 8);
                    mma16816(d[kk], a0, bq[0], bq[1]);
                    mma16816(d[kk + 1], a1, bq[2], bq[3]);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) d[0][e] = (d[0][e] + d[1][e]) + (d[2][e] + d[3][e]);
            const int h0 = qmt * 16 + gid, c0 = qnt * 8 + tig * 2;
            Ss[h0 * (AT_TILE + 1) + c0] = d[0][0]; Ss[h0 * (AT_TILE + 1) + c0 + 1] = d[0][1];
            Ss[(h0 + 8) * (AT_TILE + 1) + c0] = d[0][2]; Ss[(h0 + 8) * (AT_TILE + 1) + c0 + 1] = d[0][3];
        }
        __syncthreads();
        {   // online softmax, warp w: heads 4w .. 4w+3, lane = key of the tile
            const bool valid = sidx[t * AT_TILE + lane] >= 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int h = warp * 4 + j;
                const float s = valid ? Ss[h * (AT_TILE + 1) + lane] : -INFINITY;
                const float mx = wmax(s);
                const float mn = fmaxf(m_[j], mx);
                const float cf = mn == -INFINITY ? 1.f : __expf(m_[j] - mn);
                const half ph = __float2half_rn(valid ? __expf(s - mn) : 0.f);
                Ps[h * AT_LDP + lane] = ph;
                l_[j] = l_[j] * cf + wsum(__half2float(ph));
                m_[j] = mn;
                if (lane == 0) corr[h] = cf;
            }
        }
        __syncthreads();
        {   // O = O * corr + P V: warp w owns latent columns [64 w, 64 w + 64), both m-tiles
            float cr[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) { cr[mt][0] = corr[mt * 16 + gid]; cr[mt][1] = corr[mt * 16 + gid + 8]; }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o[mt][j][0] *= cr[mt][0]; o[mt][j][1] *= cr[mt][0];
                    o[mt][j][2] *= cr[mt][1]; o[mt][j][3] *= cr[mt][1];
                }
#pragma unroll
            for (int kk = 0; kk < AT_TILE / 16; ++kk) {
                unsigned pa[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) ldsm_x4(pa[mt], Ps + (mt * 16 + (lane & 15)) * AT_LDP + kk * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int dp = 0; dp < 4; ++dp) {
                    unsigned vb[4];
                    ldsm_x4_t(vb, Kt + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * AT_LD + warp * 64 + dp * 16 + (lane >> 4) * 8);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma16816(o[mt][2 * dp], pa[mt], vb[0], vb[1]);
                        mma16816(o[mt][2 * dp + 1], pa[mt], vb[2], vb[3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { pm[warp * 4 + j] = m_[j]; pl[warp * 4 + j] = l_[j]; }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = warp * 64 + j * 8 + tig * 2, h = mt * 16 + gid;
            *reinterpret_cast<float2*>(po + (size_t) h * MLA_KVR + c) = make_float2(o[mt][j][0], o[mt][j][1]);
            *reinterpret_cast<float2*>(po + (size_t) (h + 8) * MLA_KVR + c) = make_float2(o[mt][j][2], o[mt][j][3]);
        }
}

// ------------------------------------------------------------------------------------------ 9: merge + v_b + gate
struct OutP { const float* proj; const uint8_t* vb_qs; const uint8_t* vb_meta; int8_t* out_q8; float* out_f32; Scr s; };

// block (h, quarter): merges head h's 16 splits (every quarter block redundantly, same order), then 32 rows of
// v_b[h] (d = 32 quarter .. +32, one q8_1 group)
#ifndef OUT_Q
#define OUT_Q 1
#endif
constexpr int OUT_ROWS = MLA_DV / OUT_Q, OUT_IT = OUT_ROWS / 16;   // rows per block, row pairs per warp
__global__ void __launch_bounds__(256) k_mla_out(OutP p) {
    const int h = blockIdx.x / OUT_Q, qt = blockIdx.x % OUT_Q, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float lat[MLA_KVR + MLA_KVR / 16];   // padded: index i + i/16 (conflict-free chunk reads)
    __shared__ float gsum[MLA_KVR / 16];            // sums of 16-value groups
    __shared__ float fs[MLA_NSPLIT];
    __shared__ float invL;
    __shared__ float ov[OUT_ROWS];
    const float* pm = p.s.pm + (size_t) r * MLA_NSPLIT * MLA_H;
    const float* pl = p.s.pl + (size_t) r * MLA_NSPLIT * MLA_H;
    const float* po = p.s.po + (size_t) r * MLA_NSPLIT * MLA_H * MLA_KVR;
    // v_b rows of this block: loads issued first (independent of the merge)
    const int half_ = lane >> 4, kc = lane & 15;
    const int sb = kc >> 3, gq = (kc & 7) >> 1, hq = kc & 1;
    int4 q[OUT_IT], mt[OUT_IT];
#pragma unroll
    for (int it = 0; it < OUT_IT; ++it) {
        const long row = (long) h * MLA_DV + qt * OUT_ROWS + warp * (2 * OUT_IT) + it * 2 + half_;
        q[it] = __ldg(reinterpret_cast<const int4*>(p.vb_qs + row * (MLA_KVR / 2)) + kc);
        mt[it] = __ldg(reinterpret_cast<const int4*>(p.vb_meta + row * 2 * 16) + sb);
    }
    if (warp == 0) {   // split weights: lanes 0..15 load in parallel, fixed-order max / sum by shuffles
        const float m = lane < MLA_NSPLIT ? __ldcg(pm + lane * MLA_H + h) : -INFINITY;
        const float l = lane < MLA_NSPLIT ? __ldcg(pl + lane * MLA_H + h) : 0.f;
        float M = m;
#pragma unroll
        for (int o = 8; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        const float f = m == -INFINITY ? 0.f : __expf(m - M);
        float L = 0.f;
#pragma unroll
        for (int s = 0; s < MLA_NSPLIT; ++s) L += __shfl_sync(0xffffffffu, l * f, s);
        if (lane < MLA_NSPLIT) fs[lane] = f;
        if (lane == 0) invL = 1.f / L;
    }
    __syncthreads();
#pragma unroll
    for (int cc = 0; cc < MLA_KVR / 256; ++cc) {
        const int c = tid + 256 * cc;
        float v[MLA_NSPLIT];
#pragma unroll
        for (int s = 0; s < MLA_NSPLIT; ++s) v[s] = fs[s] != 0.f ? __ldcg(po + ((size_t) s * MLA_H + h) * MLA_KVR + c) : 0.f;
        float a = 0.f;
#pragma unroll
        for (int s = 0; s < MLA_NSPLIT; ++s) if (fs[s] != 0.f) a += v[s] * fs[s];
        lat[c + c / 16] = a * invL;
    }
    __syncthreads();
    if (tid < MLA_KVR / 16) {
        float g = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) g += lat[tid * 17 + j];
        gsum[tid] = g;
    }
    __syncthreads();
    // 16 lanes per row (one 32-value chunk each), 2 rows per warp, 8 warps x 2 steps = 32 rows
#pragma unroll
    for (int it = 0; it < OUT_IT; ++it) {
        const int dl_ = warp * (2 * OUT_IT) + it * 2 + half_;
        const unsigned A = (unsigned) mt[it].y, B = (unsigned) mt[it].z, C = (unsigned) mt[it].w;
        // 6-bit scale/min of sub-blocks 2gq, 2gq+1 (get_scale_min_k4) from scales[12] = bytes of A, B, C
        auto byte = [](unsigned w, int i) { return (w >> (8 * i)) & 0xFFu; };
        auto sm = [&](int j, int& d, int& m) {
            const unsigned qj = j < 4 ? byte(A, j) : byte(B, j - 4);          // scales[j]
            const unsigned qj4 = j < 4 ? byte(B, j) : byte(C, j - 4);         // scales[j + 4]
            const unsigned qjm4 = j < 4 ? 0u : byte(A, j - 4);                // scales[j - 4]
            if (j < 4) { d = (int) (qj & 63); m = (int) (qj4 & 63); }
            else { d = (int) ((qj4 & 0xF) | ((qjm4 >> 6) << 4)); m = (int) ((qj4 >> 4) | ((qj >> 6) << 4)); }
        };
        int sc0, m0, sc1, m1;
        sm(2 * gq, sc0, m0);
        sm(2 * gq + 1, sc1, m1);
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&mt[it].x));
        const float dl = dm.x * (float) sc0, ml = dm.y * (float) m0, dh = dm.x * (float) sc1, mh = dm.y * (float) m1;
        // value = d*sc*q - dmin*m:  sum_j value_j x_j = d*sc * sum_j q_j x_j - dmin*m * sum_j x_j (group sums)
        const int base = sb * 256 + gq * 64 + hq * 16;   // low nibbles: values base + j; high nibbles: base + 32 + j
        const float* xl = lat + base + base / 16;
        const float* xh = lat + (base + 32) + (base + 32) / 16;
        const uint32_t w[4] = {(uint32_t) q[it].x, (uint32_t) q[it].y, (uint32_t) q[it].z, (uint32_t) q[it].w};
        float sl = 0.f, sh_ = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = w[i] & 0x0F0F0F0Fu, hi = (w[i] >> 4) & 0x0F0F0F0Fu;
            sl = fmaf(bytef<0>(lo, 0.f), xl[4 * i + 0], sl); sl = fmaf(bytef<1>(lo, 0.f), xl[4 * i + 1], sl);
            sl = fmaf(bytef<2>(lo, 0.f), xl[4 * i + 2], sl); sl = fmaf(bytef<3>(lo, 0.f), xl[4 * i + 3], sl);
            sh_ = fmaf(bytef<0>(hi, 0.f), xh[4 * i + 0], sh_); sh_ = fmaf(bytef<1>(hi, 0.f), xh[4 * i + 1], sh_);
            sh_ = fmaf(bytef<2>(hi, 0.f), xh[4 * i + 2], sh_); sh_ = fmaf(bytef<3>(hi, 0.f), xh[4 * i + 3], sh_);
        }
        float acc = dl * sl - ml * gsum[base / 16];
        acc = fmaf(dh, sh_, acc) - mh * gsum[(base + 32) / 16];
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (kc == 0) ov[dl_] = acc;
    }
    __syncthreads();
    if (tid < OUT_ROWS) {
        const int d = h * MLA_DV + qt * OUT_ROWS + tid;
        const float g = p.proj[(size_t) r * MLA_PROJ + MLA_P_GATE + d];
        const float v = ov[tid] / (1.f + expf(-g));
        if (p.out_f32) p.out_f32[(size_t) r * (MLA_H * MLA_DV) + d] = v;
        q8_group(p.out_q8 + (size_t) r * q8_bytes(MLA_H * MLA_DV), MLA_H * MLA_DV, (h * MLA_DV + qt * OUT_ROWS) / 32 + (tid >> 5), v);
    }
}

// ------------------------------------------------------------------------------------------ FP8 weights (fp8.cuh)
// 2f: q_b | iq_b (14336 x 1536 FP8), f32 q latent; 16 rows per block, rows of a call share nothing but the code
constexpr int QB_NW_F = 6;
template <bool Q8>
__global__ void __launch_bounds__(QB_NW_F * 32) k_mla_qb_f8(wf8::F8W w, wq8::Q8W wq, const float* qa, int R, float* out) {
    __shared__ __align__(16) float red[wf8::red_floats<QB_NW_F, 1>()];
    __shared__ float o[16];
    const long row0 = (long) blockIdx.x * 16;
    for (int r = 0; r < R; ++r) {
        if constexpr (Q8) wq8::mv_block_q8<MLA_QR, QB_NW_F, 1, 1, 2>(wq, row0, qa + (size_t) r * MLA_QR, 0, red, o);
        else wf8::mv_block_f8<MLA_QR, QB_NW_F, 1, 1, 2, wf8::SC_BLK>(w, row0, qa + (size_t) r * MLA_QR, 0, red, o);
        if (threadIdx.x < 16) out[(size_t) r * MLA_QBROWS + row0 + threadIdx.x] = o[threadIdx.x];
    }
}
// 3f: q_abs_h[c] = k_b[h][c] . q_nope_h (FP8 k_b, rows h * 512 + c, K = 128), scaled to f16 into Q; 64 rows per block
template <bool Q8>
__global__ void __launch_bounds__(32) k_mla_abs_f8(wf8::F8W w, wq8::Q8W wq, Scr s) {
    __shared__ __align__(16) float red[wf8::red_floats<1, 4>()];
    __shared__ float o[64];
    const int r = blockIdx.y;
    const int row0 = blockIdx.x * 64, h = row0 / MLA_KVR, c0 = row0 % MLA_KVR;
    if constexpr (Q8) wq8::mv_block_q8<MLA_DN, 1, 4, 1, 2>(wq, row0, s.qb + (size_t) r * MLA_QBROWS + h * MLA_QHD, 0, red, o);
    else wf8::mv_block_f8<MLA_DN, 1, 4, 1, 2, wf8::SC_BLK>(w, row0, s.qb + (size_t) r * MLA_QBROWS + h * MLA_QHD, 0, red, o);
    half* Q = s.Q + ((size_t) r * MLA_H + h) * MLA_KV;
    for (int i = threadIdx.x; i < 64; i += 32) Q[c0 + i] = __float2half_rn(o[i] * (float) MLA_SCALE);
}
// 9f: per (head, half, row): merge the 16 splits (as k_mla_out), 64 rows of v_b[h] (FP8, K = 512, f32 latent),
// * sigmoid(gate), f32 + q8_1 out
template <bool Q8>
__global__ void __launch_bounds__(128) k_mla_out_f8(OutP p, wf8::F8W w, wq8::Q8W wq) {
    const int h = blockIdx.x >> 1, hf = blockIdx.x & 1, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) float lat[MLA_KVR];
    __shared__ __align__(16) float red[wf8::red_floats<4, 4>()];
    __shared__ float ov[64];
    __shared__ float fs[MLA_NSPLIT];
    __shared__ float invL;
    const float* pm = p.s.pm + (size_t) r * MLA_NSPLIT * MLA_H;
    const float* pl = p.s.pl + (size_t) r * MLA_NSPLIT * MLA_H;
    const float* po = p.s.po + (size_t) r * MLA_NSPLIT * MLA_H * MLA_KVR;
    if (warp == 0) {
        const float m = lane < MLA_NSPLIT ? __ldcg(pm + lane * MLA_H + h) : -INFINITY;
        const float l = lane < MLA_NSPLIT ? __ldcg(pl + lane * MLA_H + h) : 0.f;
        float M = m;
#pragma unroll
        for (int o = 8; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        const float f = m == -INFINITY ? 0.f : __expf(m - M);
        float L = 0.f;
#pragma unroll
        for (int s = 0; s < MLA_NSPLIT; ++s) L += __shfl_sync(0xffffffffu, l * f, s);
        if (lane < MLA_NSPLIT) fs[lane] = f;
        if (lane == 0) invL = 1.f / L;
    }
    __syncthreads();
#pragma unroll
    for (int cc = 0; cc < MLA_KVR / 128; ++cc) {
        const int c = tid + 128 * cc;
        float a = 0.f;
#pragma unroll
        for (int s = 0; s < MLA_NSPLIT; ++s) if (fs[s] != 0.f) a = __fmaf_rn(__ldcg(po + ((size_t) s * MLA_H + h) * MLA_KVR + c), fs[s], a);
        lat[c] = a * invL;
    }
    __syncthreads();
    const int d0 = h * MLA_DV + hf * 64;
    if constexpr (Q8) wq8::mv_block_q8<MLA_KVR, 4, 4, 1, 2>(wq, d0, lat, 0, red, ov);
    else wf8::mv_block_f8<MLA_KVR, 4, 4, 1, 2, wf8::SC_BLK>(w, d0, lat, 0, red, ov);
    if (tid < 64) {
        const int d = d0 + tid;
        const float g = p.proj[(size_t) r * MLA_PROJ + MLA_P_GATE + d];
        const float v = ov[tid] / (1.f + expf(-g));
        if (p.out_f32) p.out_f32[(size_t) r * (MLA_H * MLA_DV) + d] = v;
        q8_group(p.out_q8 + (size_t) r * q8_bytes(MLA_H * MLA_DV), MLA_H * MLA_DV, d0 / 32 + (tid >> 5), v);
    }
}
inline wf8::F8W f8w_h(const ink::WQ& w, int K) { wf8::F8W f; f.q = (const uint8_t*) w.p[0]; f.s = w.p[1]; f.lds = K / 128; f.br = 128; return f; }
inline wq8::Q8W q8w_h(const ink::WQ& w) { return wq8::Q8W{(const int8_t*) w.p[0], (const half*) w.p[1]}; }

}  // namespace mla

// ------------------------------------------------------------------------------------------ host side
inline size_t mla_scratch_bytes_rows(int max_ctx, int R) { return mla::scr_layout(max_ctx, R, nullptr, nullptr); }
inline size_t mla_scratch_bytes(int max_ctx) { return mla_scratch_bytes_rows(max_ctx, MLA_RMAX); }

// R consecutive rows at positions *pos .. *pos + R - 1. io.proj [R][MLA_PROJ], io.out_q8 [R][q8_bytes(4096)],
// io.out_f32 [R][4096] or null, io.force_sel / io.sel_out [R][2048] or null; scratch sized for >= R rows.
inline void mla_enqueue_rows(const MlaW& w, MlaState& st, const MlaIO& io, int R, cudaStream_t s) {
    using namespace mla;
    const bool q8 = w.qb_cat.fmt == ink::F_Q8_0 && w.k_b.fmt == ink::F_Q8_0 && w.v_b.fmt == ink::F_Q8_0;
    const bool f8 = q8 || (w.qb_cat.fmt == F_F8 && w.k_b.fmt == F_F8 && w.v_b.fmt == F_F8);   // f32-activation kernels
    if (R < 1 || R > MLA_RMAX || (!f8 && (w.qb_cat.fmt != ink::F_Q4_K || w.k_b.fmt != ink::F_Q5_0 || w.v_b.fmt != ink::F_Q4_K)) ||
        w.q_a_norm.d != MLA_QR || w.kv_a_norm.d != MLA_KVR) {
        fprintf(stderr, "mla_enqueue: unsupported R %d or weight formats (qb %d, k_b %d, v_b %d)\n", R, w.qb_cat.fmt, w.k_b.fmt, w.v_b.fmt);
        exit(1);
    }
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_mla_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) AT_SMEM);
        cudaFuncSetAttribute(k_idx_scan, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) scan_smem(MLA_RMAX));
        attr = true;
    }
    mla::Scr sc;
    scr_layout(st.max_ctx, R, (char*) io.scratch, &sc);
    G1P g1{io.pos, io.proj, w.q_a_norm, w.kv_a_norm, w.ik_norm, w.rope_freq, mla_rope_mode(), powf(1e5f, -2.0f / 64.0f), st.kv, st.ik, st.max_ctx, sc};
    if (g_stage_events) cudaEventRecord(g_stage_events[0], s);
    k_mla_glue1<<<dim3(G1_NB, R), G1_T, 0, s>>>(g1);
    constexpr int qb_blocks = (MLA_QBROWS / mv::rpw_for(MLA_QR / 32) + QB_NW - 1) / QB_NW;
    if (g_stage_events) cudaEventRecord(g_stage_events[1], s);
    G2P g2{(const uint8_t*) w.k_b.p[0], (const uint32_t*) w.k_b.p[1], (const half*) w.k_b.p[2], sc, 0};
    if (f8) {
        if (q8) {
            k_mla_qb_f8<true><<<MLA_QBROWS / 16, QB_NW_F * 32, 0, s>>>(wf8::F8W{}, q8w_h(w.qb_cat), sc.qa_f, R, sc.qb);
            k_mla_abs_f8<true><<<dim3(MLA_H * MLA_KVR / 64, R), 32, 0, s>>>(wf8::F8W{}, q8w_h(w.k_b), sc);
        } else {
            k_mla_qb_f8<false><<<MLA_QBROWS / 16, QB_NW_F * 32, 0, s>>>(f8w_h(w.qb_cat, MLA_QR), wq8::Q8W{}, sc.qa_f, R, sc.qb);
            k_mla_abs_f8<false><<<dim3(MLA_H * MLA_KVR / 64, R), 32, 0, s>>>(f8w_h(w.k_b, MLA_DN), wq8::Q8W{}, sc);
        }
        g2.abs_done = 1;
    } else {
        k_mla_qb<<<qb_blocks, QB_NW * 32, 0, s>>>((const uint8_t*) w.qb_cat.p[0], (const uint8_t*) w.qb_cat.p[1], sc.qa_q8, R, sc.qb);
    }
    if (g_stage_events) cudaEventRecord(g_stage_events[2], s);
    k_mla_glue2<<<dim3(G2_NB, R), 128, 0, s>>>(g2);
    ScanP sp{io.pos, st.ik, st.max_ctx, R, io.force_sel, mla_scan_threshold(), sc};
    const int scan_grid = R == 1 ? 48 : 32;
    if (g_stage_events) cudaEventRecord(g_stage_events[3], s);
    k_idx_scan<<<scan_grid, 128, scan_smem(R), s>>>(sp);
    TkP tp{io.pos, st.max_ctx, io.force_sel, io.sel_out, sc};
    if (g_stage_events) cudaEventRecord(g_stage_events[4], s);
    k_topk_a<<<dim3(TK_G, R), TK_T, 0, s>>>(tp);
    if (g_stage_events) cudaEventRecord(g_stage_events[5], s);
    k_topk_b<<<dim3(TK_G, R), TK_T, 0, s>>>(tp);
    if (g_stage_events) cudaEventRecord(g_stage_events[6], s);
    k_topk_c<<<dim3(TK_G, R), TK_T, 0, s>>>(tp);
    AtP ap{io.pos, st.kv, sc};
    if (g_stage_events) cudaEventRecord(g_stage_events[7], s);
    k_mla_attn<<<dim3(R, MLA_NSPLIT), AT_T, AT_SMEM, s>>>(ap);
    OutP op{io.proj, (const uint8_t*) w.v_b.p[0], (const uint8_t*) w.v_b.p[1], io.out_q8, io.out_f32, sc};
    if (g_stage_events) cudaEventRecord(g_stage_events[8], s);
    if (q8) k_mla_out_f8<true><<<dim3(MLA_H * 2, R), 128, 0, s>>>(op, wf8::F8W{}, q8w_h(w.v_b));
    else if (f8) k_mla_out_f8<false><<<dim3(MLA_H * 2, R), 128, 0, s>>>(op, f8w_h(w.v_b, MLA_KVR), wq8::Q8W{});
    else k_mla_out<<<dim3(MLA_H * OUT_Q, R), 256, 0, s>>>(op);
    if (g_stage_events) cudaEventRecord(g_stage_events[9], s);
}

inline void mla_enqueue(const MlaW& w, MlaState& st, const MlaIO& io, cudaStream_t s) { mla_enqueue_rows(w, st, io, 1, s); }

}  // namespace g4
