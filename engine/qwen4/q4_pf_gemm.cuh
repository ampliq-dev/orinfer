// q4_pf_gemm.cuh — Ornith-1.5 chunk (prefill) weight GEMMs on the f16 tensor cores (sm_87).
//
// COPIED from engine/gigachat4/g4_pf_gemm.cuh (branch g4-decode c6c5821): main loop, tile shapes, staging, f16 weight
// dequantization and the mma sequence per output unchanged. Ornith changes:
//   - namespace qw::pfg; compiled K values E (2048), GDN_VD (4096), FF (512);
//   - EPI_SWIGLU is the plain SwiGLU of the decode path (k_ffn_gu: silu(g) * u, no clamp); no soft-capped head epilogue;
//   - F_F8 tiles use one F32 scale per weight row (the native file's orinfer.fp8.block_rows = 1, block_cols = 0)
//     instead of GigaChat4's 128 x 128 block scales.
// Original header follows.
//
// g4_pf_gemm.cuh — GigaChat4 chunk (prefill) weight GEMMs on the f16 tensor cores (sm_87).
//
// The GEMM cores are the Inkling chunk path's (engine/prefill.cuh: gemm_body = k_gemm / k_gemm32, k_gemm_fd),
// copied here because their epilogues and constants are hard-wired to Inkling (E, FF, SiTU, VOCAB). The main loop,
// the tile shapes, the staging, the f16 weight dequantization and the mma sequence per output are unchanged:
//   - a block computes BM = 128 weight rows x BN_ (16 / 32 / 64) tokens; 8 warps; mma.m16n8k16 f16 -> f32;
//   - weight tiles of 128 rows x 64 k are dequantized from the GGUF blocks (bit-exact codes) to f16 in shared
//     memory (k_gemm), or straight into A fragments from raw bytes staged with cp.async (k_gemm_fd, Q4_K, used for
//     16-token tiles as in Inkling);
//   - every output element is one f32 accumulator chain over k in order (k-tile by k-tile, 4 k16 steps each), so a
//     token's result does not depend on the token tile, the kernel variant or the other tokens of its tile (an mma
//     output element depends only on its own A row, B column and C element: bench/g4_mla_test.cu tile).
// Changes against the Inkling copy:
//   - weight planes: Q4_K (special path) and Q6_K (mv.cuh deq32 path) only, the formats of this model's GEMMs;
//   - "dual" weights for the gated FFNs: gate and up are two separate banks; tile row r takes the gate row
//     (r & 8) == 0 or the up row (r & 8) != 0 of output row (m0 / 2) + (r >> 4) * 8 + (r & 7), so the thread that holds
//     a gate value in acc[..][0..1] holds the matching up value in acc[..][2..3];
//   - epilogues: EPI_F32 (f32 rows), EPI_SWIGLU (clamped SwiGLU of the dual pair -> f16 rows), EPI_SOFTCAP (head).
//   - native FP8 file: F_F8 (E4M3 codes, 128 x 128 F32 block scales) and F_BF16 weight tiles, dequantized by fp8.cuh
//     (f8x32_to_h / bf16x32_to_h) to f16(w * 2^shift) (FP8: f16(code * scale * 2^shift), one rounding); the
//     accumulators are multiplied by 2^-shift before the epilogue. shift per tensor (wshift(): the largest with
//     max |w| * 2^shift <= 16384; dual GEMMs use the smaller shift of gate and up).
#pragma once
#include <map>
#include <utility>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "q4_model.h"
#include "../core/mv.cuh"
#include "fp8.cuh"

namespace qw {
namespace pfg {

using namespace ink;  // F_* formats

constexpr int BM = 128, BK = 64, LDS = BK + 8;  // smem row stride in halves (144 B: ldmatrix conflict-free)
constexpr int GT_ = 256;                        // GEMM threads (8 warps)
constexpr size_t gemm_smem(int bn) { return 2 * (BM + bn) * LDS * sizeof(half); }
enum { EPI_F32 = 0, EPI_SWIGLU = 1, EPI_F32H = 3, EPI_H16 = 4, EPI_GATE = 5 };
// EPI_F32H: f32 rows Y and an f16 copy Yh (same ld). EPI_H16: Yh[n][col(m)] = f16(scale v), col(m) = (m / ogrp) * ostride
// + m % ogrp (ogrp 0: m). EPI_GATE: Yh[n][m] = f16(v sigmoid(gate[n][m])) (+ f32 Y if non-null).

struct Planes { const void *p0, *p1, *p2, *p3; };
struct GemmP {
    Planes w;                  // weight planes (dual: gate)
    Planes u;                  // dual: up planes
    int dual;
    long row0;                 // first weight row of this GEMM (row offset into the planes)
    int M;                     // rows computed (dual: 2 x output rows)
    const half* X; int ldx;    // activation rows [n][K]
    const int* gather;         // row index per n (grouped gate_up) or nullptr
    int T;                     // dense: number of activation rows
    float* Y; int ldy;         // f32 out [n][m] (EPI_F32 / EPI_SOFTCAP)
    half* act; int ldact;      // EPI_SWIGLU out [n][M/2]
    const int4* jobs; const int* njobs; int rows_per_exp;  // grouped: job = {expert, p0, count, -}
    int epi;
    half* Yh; float scale; int ogrp, ostride;     // EPI_F32H / EPI_H16 / EPI_GATE
    const float* gate; int ldg;                  // EPI_GATE
    int xgrp, xcol;            // per-head activations: rows [g xgrp, (g+1) xgrp) read X columns from g xcol (0: off)
    int shift;                 // F_F8 / F_BF16 tiles: weights enter as f16(w * 2^shift); results x 2^-shift (0: none)
};

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned*>(&h);
}

// SwiGLU of the decode path (q4_kernels.cuh k_ffn_gu: silu(g) * u, silu(x) = x / (1 + exp(-x)), no clamp)
__device__ __forceinline__ float swiglu(float g, float u) { return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))), u); }

// tile row r of the block starting at weight row m0 -> weight row (within the GEMM) and plane set
__device__ __forceinline__ long tile_row(const GemmP& p, int m0, int r, bool& up) {
    if (p.dual) {
        up = (r & 8) != 0;
        const int v = (m0 >> 1) + (r >> 4) * 8 + (r & 7);
        return min(v, (p.M >> 1) - 1);
    }
    up = false;
    return min(m0 + r, p.M - 1);
}

// raw weight data one thread stages for its (row, 32-value half) of a k-tile (Q4_K)
struct WRaw { int4 a, b; int4 m; unsigned h; half d; };
// unsigned bytes of u -> f16 pairs (1024 + byte) - off, times d (Inkling's conversion-free dequant; exact codes)
__device__ __forceinline__ unsigned h2u(half2 h) { return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ half2 u2h(unsigned u) { return *reinterpret_cast<half2*>(&u); }
__device__ __forceinline__ void u8x4_h(unsigned u, half2 off, half2 d, unsigned& o0, unsigned& o1) {
    o0 = h2u(__hmul2(__hsub2(u2h(__byte_perm(u, 0x64646464u, 0x4140)), off), d));
    o1 = h2u(__hmul2(__hsub2(u2h(__byte_perm(u, 0x64646464u, 0x4342)), off), d));
}

struct WF8 { int4 a, b; float s; };   // 32 E4M3 codes + the block scale
struct WBF { int4 a[4]; };            // 32 BF16 values
struct WQ8 { int4 a, b; half d; };    // 32 Q8_0 codes + the block scale (loader relayout: codes plane, scales plane)
template <int FMT, int K> struct GW { using R = WRaw; static constexpr bool generic = false; };
template <int K> struct GW<F_Q5_K, K> { using F = mv::FQ5K<K>; using R = typename F::R; static constexpr bool generic = true; };
template <int K> struct GW<F_Q6_K, K> { using F = mv::FQ6K<K>; using R = typename F::R; static constexpr bool generic = true; };
template <int K> struct GW<F_IQ3_XXS, K> { using F = mv::FIQ3XXS<K>; using R = typename F::R; static constexpr bool generic = true; };
template <int K> struct GW<F_F8, K> { using R = WF8; static constexpr bool generic = false; };
template <int K> struct GW<F_BF16, K> { using R = WBF; static constexpr bool generic = false; };
template <int K> struct GW<F_Q8_0, K> { using R = WQ8; static constexpr bool generic = false; };

template <int FMT, int K>
__device__ __forceinline__ void w_load2(const Planes& w, long row, int kt, int part, typename GW<FMT, K>::R& r) {
    if constexpr (GW<FMT, K>::generic) {
        GW<FMT, K>::F::mk(w.p0, w.p1, w.p2, w.p3).template load<false>(row, kt * 2 + part, r);
    } else if constexpr (FMT == F_Q5_0) {
        const long b = row * (K / 32) + kt * 2 + part;
        r.a = __ldg(reinterpret_cast<const int4*>((const uint8_t*) w.p0 + b * 16));
        r.h = __ldg((const unsigned*) w.p1 + b);
        r.d = __ldg((const half*) w.p2 + b);
    } else if constexpr (FMT == F_F8) {   // codes [row][K], one F32 scale per row (Ornith native file)
        static_assert(K % 128 == 0, "FP8 GEMM: K % 128");
        const int4* q = reinterpret_cast<const int4*>((const uint8_t*) w.p0 + row * K + kt * 64 + part * 32);
        r.a = __ldg(q); r.b = __ldg(q + 1);
        r.s = __ldg((const float*) w.p1 + row);
    } else if constexpr (FMT == F_Q8_0) {
        const int4* q = reinterpret_cast<const int4*>((const int8_t*) w.p0 + row * K + kt * 64 + part * 32);
        r.a = __ldg(q); r.b = __ldg(q + 1);
        r.d = __ldg((const half*) w.p1 + row * (K / 32) + kt * 2 + part);
    } else if constexpr (FMT == F_BF16) {
        const int4* q = reinterpret_cast<const int4*>((const uint16_t*) w.p0 + row * K + kt * 64 + part * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) r.a[i] = __ldg(q + i);
    } else {
        static_assert(FMT == F_Q4_K, "GEMM formats: Q4_K, Q6_K, Q5_0, F8, BF16");
        const int sb = kt >> 2, g = kt & 3;
        const int4* q = reinterpret_cast<const int4*>((const uint8_t*) w.p0 + row * (K / 2) + sb * 128 + g * 32);
        r.a = __ldg(q); r.b = __ldg(q + 1);
        r.m = __ldg(reinterpret_cast<const int4*>((const uint8_t*) w.p1 + (row * (K / 256) + sb) * 16));
    }
}
template <int FMT, int K>
__device__ __forceinline__ void w_store2(const typename GW<FMT, K>::R& r, int kt, int part, half* dst, float wm) {
    if constexpr (FMT == F_F8) {
        wf8::f8x32_to_h(r.a, r.b, __fmul_rn(r.s, wm), dst);
    } else if constexpr (FMT == F_BF16) {
        wf8::bf16x32_to_h(r.a, wm, dst);
    } else if constexpr (FMT == F_Q8_0) {   // f16(q * d * 2^shift), one rounding
        const float m = __fmul_rn(__half2float(r.d), wm);
        const int w[8] = {r.a.x, r.a.y, r.a.z, r.a.w, r.b.x, r.b.y, r.b.z, r.b.w};
        unsigned o[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v = w[i];
            o[2 * i] = pack2(__fmul_rn((float) (int8_t) (v & 0xFF), m), __fmul_rn((float) (int8_t) ((v >> 8) & 0xFF), m));
            o[2 * i + 1] = pack2(__fmul_rn((float) (int8_t) ((v >> 16) & 0xFF), m), __fmul_rn((float) (int8_t) ((v >> 24) & 0xFF), m));
        }
        int4* d4 = reinterpret_cast<int4*>(dst);
#pragma unroll
        for (int i = 0; i < 4; ++i) d4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    } else if constexpr (GW<FMT, K>::generic) {
        float w[32];
        GW<FMT, K>::F::deq32(r, kt * 2 + part, w);
        int4* d4 = reinterpret_cast<int4*>(dst);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            d4[i] = make_int4(pack2(w[8 * i], w[8 * i + 1]), pack2(w[8 * i + 2], w[8 * i + 3]), pack2(w[8 * i + 4], w[8 * i + 5]), pack2(w[8 * i + 6], w[8 * i + 7]));
    } else if constexpr (FMT == F_Q5_0) {   // Inkling's Q5_0 tile store
        unsigned o[16];
        const half2 d = __half2half2(r.d), off = __float2half2_rn(1040.f);  // (1024 + q) - 1040 = q - 16
        const unsigned w[4] = {(unsigned) r.a.x, (unsigned) r.a.y, (unsigned) r.a.z, (unsigned) r.a.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned hl = (((r.h >> (4 * i)) & 0xFu) * 0x02040810u) & 0x10101010u;
            const unsigned hh = (((r.h >> (16 + 4 * i)) & 0xFu) * 0x02040810u) & 0x10101010u;
            u8x4_h((w[i] & 0x0F0F0F0Fu) | hl, off, d, o[2 * i], o[2 * i + 1]);
            u8x4_h(((w[i] >> 4) & 0x0F0F0F0Fu) | hh, off, d, o[8 + 2 * i], o[8 + 2 * i + 1]);
        }
        int4* d4 = reinterpret_cast<int4*>(dst);
#pragma unroll
        for (int i = 0; i < 4; ++i) d4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    } else {
        unsigned o[16];
        const int g = kt & 3, j = 2 * g + part;  // sub-block
        const unsigned A = (unsigned) r.m.y, B = (unsigned) r.m.z, C = (unsigned) r.m.w;
        const int sh = 8 * (j & 3);
        const unsigned a = (A >> sh) & 0xFF, b = (B >> sh) & 0xFF, c = (C >> sh) & 0xFF;
        const int sc = j < 4 ? (a & 63) : ((c & 0xF) | ((a >> 6) << 4));
        const int mn = j < 4 ? (b & 63) : ((c >> 4) | ((b >> 6) << 4));
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&r.m.x));
        const float d = dm.x * sc, m = dm.y * mn;
        const int w[8] = {r.a.x, r.a.y, r.a.z, r.a.w, r.b.x, r.b.y, r.b.z, r.b.w};
        const int s = part * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned v = ((unsigned) w[i] >> s) & 0x0F0F0F0Fu;
            o[2 * i] = pack2(d * (float) (v & 0xFF) - m, d * (float) ((v >> 8) & 0xFF) - m);
            o[2 * i + 1] = pack2(d * (float) ((v >> 16) & 0xFF) - m, d * (float) (v >> 24) - m);
        }
        int4* d4 = reinterpret_cast<int4*>(dst);
#pragma unroll
        for (int i = 0; i < 4; ++i) d4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    }
}

// epilogue of one accumulator quad: rows m (hf = 0) and m + 8 (hf = 1) of the tile at token columns n, n + 1
__device__ __forceinline__ void epi_quad(const GemmP& p, int m0, int rloc, int n, int cnt, int outp0, const float (&a)[4]) {
    if (p.epi == EPI_SWIGLU) {
        // rloc = tile row of the gate value (multiple-of-16 base + gid); up value = rloc + 8 (same thread: a[2], a[3])
        const int i = (m0 >> 1) + (rloc >> 4) * 8 + (rloc & 7);
        if (i >= (p.M >> 1)) return;
#pragma unroll
        for (int c = 0; c < 2; ++c)
            if (n + c < cnt) p.act[(long) (outp0 + n + c) * p.ldact + i] = __float2half(swiglu(a[c], a[2 + c]));
        return;
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const int m = m0 + rloc + hf * 8;
        if (m >= p.M) continue;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            if (n + c >= cnt) continue;
            const float v = a[2 * hf + c];
            const long t = outp0 + n + c;
            if (p.epi == EPI_H16) {
                const int col = p.ogrp ? (m / p.ogrp) * p.ostride + m % p.ogrp : m;
                p.Yh[t * p.ldy + col] = __float2half_rn(v * p.scale);
            } else if (p.epi == EPI_GATE) {
                const float g = p.gate[t * p.ldg + m];
                const float y = v / (1.f + expf(-g));
                if (p.Y) p.Y[t * p.ldy + m] = y;
                p.Yh[t * p.ldy + m] = __float2half_rn(y);
            } else {
                p.Y[t * p.ldy + m] = v;
                if (p.epi == EPI_F32H) p.Yh[t * p.ldy + m] = __float2half_rn(v);
            }
        }
    }
}

// Block = BM weight rows x BN_ tokens; 8 warps as WARPS_M x WARPS_N, warp tile (16 MT) x (8 NT).
template <int FMT, int K, int BN_>
__device__ __forceinline__ void gemm_body(const GemmP& p) {
    constexpr int WARPS_M = BN_ == 16 ? 8 : 4, WARPS_N = 8 / WARPS_M;
    constexpr int MT = BM / WARPS_M / 16, NT = BN_ / WARPS_N / 8;
    static_assert(NT % 2 == 0, "B fragments are loaded 16 tokens at a time");
    constexpr int APT = BN_ * 8 / GT_ > 0 ? BN_ * 8 / GT_ : 1;  // int4 (8 halves) of activations per staging thread
    constexpr int ATH = 8 / APT;                                // staging threads per activation row
    extern __shared__ __align__(16) half sm[];
    half* As = sm;                      // [2][BM][LDS]
    half* Bs = sm + 2 * BM * LDS;       // [2][BN_][LDS]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    long wrow0 = p.row0; int n0, cnt, outp0;
    if (p.jobs) {
        if ((int) blockIdx.x >= *p.njobs) return;
        const int4 j = p.jobs[blockIdx.x];
        wrow0 += (long) j.x * p.rows_per_exp; n0 = j.y; cnt = j.z; outp0 = j.y;
    } else {
        n0 = blockIdx.x * BN_; cnt = min(BN_, p.T - n0); outp0 = n0;
    }
    const int m0 = blockIdx.y * BM;
    // weight staging: row tid>>1, half tid&1
    const int wr = tid >> 1, wpart = tid & 1;
    bool wup;
    const long wrow = wrow0 + tile_row(p, m0, wr, wup);
    const Planes wpl = wup ? p.u : p.w;
    const float wmul = ldexpf(1.f, p.shift);
    // activation staging: row tid / ATH, APT int4 at (tid % ATH) * APT * 8 halves
    const int ar = tid / ATH, aq = tid % ATH;
    const bool astage = ar < BN_;
    const half* arow = nullptr;
    if (astage && ar < cnt) {
        const int src = p.gather ? p.gather[n0 + ar] : n0 + ar;
        arow = p.X + (long) src * p.ldx + aq * APT * 8 + (p.xgrp ? (long) (m0 / p.xgrp) * p.xcol : 0);
    }
    constexpr int KT = K / BK;
    typename GW<FMT, K>::R w[2]; int4 x[2][APT];
#pragma unroll
    for (int a = 0; a < APT; ++a) x[0][a] = x[1][a] = make_int4(0, 0, 0, 0);
    auto load = [&](int kt, int sidx) {
        w_load2<FMT, K>(wpl, wrow, kt, wpart, w[sidx]);
        if (arow) {
            const int4* s4 = reinterpret_cast<const int4*>(arow + kt * BK);
#pragma unroll
            for (int a = 0; a < APT; ++a) x[sidx][a] = __ldg(s4 + a);
        }
    };
    auto store = [&](int kt, int buf, int sidx) {
        w_store2<FMT, K>(w[sidx], kt, wpart, As + (buf * BM + wr) * LDS + wpart * 32, wmul);
        if (astage) {
            int4* d = reinterpret_cast<int4*>(Bs + (buf * BN_ + ar) * LDS + aq * APT * 8);
#pragma unroll
            for (int a = 0; a < APT; ++a) d[a] = x[sidx][a];
        }
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    auto compute = [&](int buf) {
        const half* A = As + buf * BM * LDS;
        const half* B = Bs + buf * BN_ * LDS;
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; ++k16) {
            unsigned a[MT][4], b[NT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) ldsm_x4(a[mt], A + (wm * MT * 16 + mt * 16 + (lane & 15)) * LDS + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                unsigned r[4];
                ldsm_x4(r, B + (wn * NT * 8 + np * 16 + (lane & 7) + (lane >> 4) * 8) * LDS + k16 * 16 + ((lane >> 3) & 1) * 8);
                b[2 * np][0] = r[0]; b[2 * np][1] = r[1]; b[2 * np + 1][0] = r[2]; b[2 * np + 1][1] = r[3];
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) mma16816(acc[mt][nt], a[mt], b[nt][0], b[nt][1]);
        }
    };
    load(0, 0);
    if (KT > 1) load(1, 1);
    store(0, 0, 0);
    __syncthreads();
    for (int kt = 0; kt < KT; kt += 2) {
        if (kt + 2 < KT) load(kt + 2, 0);
        compute(0);
        if (kt + 1 < KT) store(kt + 1, 1, 1);
        __syncthreads();
        if (kt + 1 >= KT) break;
        if (kt + 3 < KT) load(kt + 3, 1);
        compute(1);
        if (kt + 2 < KT) store(kt + 2, 0, 0);
        __syncthreads();
    }
    const int gid = lane >> 2, tig = lane & 3;
    if (p.shift) {   // undo the tile scaling (a power of two)
        const float inv = ldexpf(1.f, -p.shift);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][nt][c] = __fmul_rn(acc[mt][nt][c], inv);
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            epi_quad(p, m0, wm * MT * 16 + mt * 16 + gid, wn * NT * 8 + nt * 8 + tig * 2, cnt, outp0, acc[mt][nt]);
}
template <int FMT, int K, int BN_>
__global__ void __launch_bounds__(GT_) k_gemm(GemmP p) { gemm_body<FMT, K, BN_>(p); }
template <int FMT, int K>
__global__ void __launch_bounds__(GT_, 1) k_gemm32(GemmP p) { gemm_body<FMT, K, 32>(p); }

// ------------------------------------------------------------------------------------------ fragment-direct (Q4_K)
// Inkling's k_gemm_fd reduced to Q4_K: raw weight bytes go global -> shared with coalesced cp.async (NS-stage ring);
// each warp dequantizes its mma A fragments from the raw bytes into registers; the f16 weight values and the mma
// sequence per output are the same as k_gemm's, so results are identical. Used for 16-token tiles.
constexpr int FD_T = 256;
constexpr int FD_KS = 128, FD_RS = 80;  // k values per stage; raw row stride (64 code bytes + 16 meta bytes)
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ unsigned nib4(const uint8_t* blk, int h, int tig) {
    const int w0 = tig >> 1, p = (tig & 1) * 2;
    const unsigned W0 = *reinterpret_cast<const unsigned*>(blk + w0 * 4), W1 = *reinterpret_cast<const unsigned*>(blk + w0 * 4 + 8);
    return (__byte_perm(W0, W1, p | ((p + 1) << 4) | ((p + 4) << 8) | ((p + 5) << 12)) >> (4 * h)) & 0x0F0F0F0Fu;
}
__device__ __forceinline__ void fd_frag_q4k(const uint8_t* row, int q, int tig, unsigned (&f)[2], int st) {
    // stage = 2 k-tiles of 64 values = 32 code bytes each (low nibbles: values 0..31 of the tile, high: 32..63)
    const int g = q >> 2, qq = q & 3, nh = qq >> 1, j = 2 * (2 * (st & 1) + g) + nh;  // sub-block in the super-block
    const unsigned u = nib4(row + g * 32 + 16 * (qq & 1), nh, tig);
    const unsigned A = *reinterpret_cast<const unsigned*>(row + 64 + 4), B = *reinterpret_cast<const unsigned*>(row + 64 + 8),
                   C = *reinterpret_cast<const unsigned*>(row + 64 + 12);
    const int sh = 8 * (j & 3);
    const unsigned a = (A >> sh) & 0xFF, b = (B >> sh) & 0xFF, cc = (C >> sh) & 0xFF;
    const int sc = j < 4 ? (a & 63) : ((cc & 0xF) | ((a >> 6) << 4));
    const int mn = j < 4 ? (b & 63) : ((cc >> 4) | ((b >> 6) << 4));
    const float2 dm = __half22float2(*reinterpret_cast<const half2*>(row + 64));
    const float d = dm.x * sc, m = dm.y * mn;
    f[0] = pack2(d * (float) (u & 0xFF) - m, d * (float) ((u >> 8) & 0xFF) - m);
    f[1] = pack2(d * (float) ((u >> 16) & 0xFF) - m, d * (float) (u >> 24) - m);
}

template <int K, int BN_, int NS = 4>
__global__ void __launch_bounds__(FD_T) k_gemm_fd(GemmP p) {
    constexpr int KS = FD_KS, RS = FD_RS, NST = K / KS, NQ = KS / 16;
    static_assert(K % KS == 0, "fd: K % 128");
    constexpr int LDB = KS + 8;
    constexpr int RAW = BM * RS, ACT = BN_ * LDB * 2;
    constexpr int NT = BN_ / 8;
    extern __shared__ __align__(16) unsigned char fsm_[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    long wrow0 = p.row0; int n0, cnt, outp0;
    if (p.jobs) {
        if ((int) blockIdx.x >= *p.njobs) return;
        const int4 j = p.jobs[blockIdx.x];
        wrow0 += (long) j.x * p.rows_per_exp; n0 = j.y; cnt = j.z; outp0 = j.y;
    } else {
        n0 = blockIdx.x * BN_; cnt = min(BN_, p.T - n0); outp0 = n0;
    }
    const int m0 = blockIdx.y * BM;
    constexpr long QROW = K / 2;  // code bytes per weight row
    // code pieces: rows (tid >> 2) + 64 j, piece tid & 3; meta: row tid (< BM)
    const uint8_t* qsrc[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        bool up;
        const long r = wrow0 + tile_row(p, m0, (tid >> 2) + 64 * j, up);
        qsrc[j] = (const uint8_t*) (up ? p.u.p0 : p.w.p0) + r * QROW + (tid & 3) * 16;
    }
    const uint8_t* ssrc = nullptr;
    if (tid < BM) {
        bool up;
        const long r = wrow0 + tile_row(p, m0, tid, up);
        ssrc = (const uint8_t*) (up ? p.u.p1 : p.w.p1) + r * (K / 16);
    }
    constexpr int APR = KS / 8;
    constexpr int ACH = BN_ * APR / FD_T > 0 ? BN_ * APR / FD_T : 1;
    const long xoff = p.xgrp ? (long) (m0 / p.xgrp) * p.xcol : 0;
    int arow[ACH];
#pragma unroll
    for (int j = 0; j < ACH; ++j) {
        const int r = (tid + FD_T * j) / APR;
        arow[j] = r < cnt && tid + FD_T * j < BN_ * APR ? (p.gather ? p.gather[n0 + r] : n0 + r) : -1;
    }
    auto issue = [&](int st, int buf) {
        if (st < NST) {
            unsigned char* raw = fsm_ + buf * (RAW + ACT);
#pragma unroll
            for (int j = 0; j < 2; ++j) cp_async16(raw + ((tid >> 2) + 64 * j) * RS + (tid & 3) * 16, qsrc[j] + st * 64, true);
            if (tid < BM) cp_async16(raw + tid * RS + 64, ssrc + 16L * (st >> 1), true);
            unsigned char* act = raw + RAW;
#pragma unroll
            for (int j = 0; j < ACH; ++j) {
                const int id = tid + FD_T * j, r = id / APR, pc = id % APR;
                if (id < BN_ * APR)
                    cp_async16(act + (r * LDB + pc * 8) * 2, p.X + (long) max(arow[j], 0) * p.ldx + pc * 8 + st * KS + xoff, arow[j] >= 0);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[NT][4];
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[b][c] = 0.f;
    const int nact = (cnt + 15) >> 4;
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) issue(s, s);
    for (int st = 0; st < NST; ++st) {
        asm volatile("cp.async.wait_group %0;" ::"n"(NS - 2));
        __syncthreads();
        issue(st + NS - 1, (st + NS - 1) % NS);
        const unsigned char* raw = fsm_ + (st % NS) * (RAW + ACT);
        const half* B = reinterpret_cast<const half*>(raw + RAW);
        const uint8_t* r0 = raw + (warp * 16 + gid) * RS;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            unsigned a[4], f0[2], f1[2];
            fd_frag_q4k(r0, q, tig, f0, st);
            fd_frag_q4k(r0 + 8 * RS, q, tig, f1, st);
            a[0] = f0[0]; a[1] = f1[0]; a[2] = f0[1]; a[3] = f1[1];
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                if (np < nact) {
                    unsigned r[4];
                    ldsm_x4(r, B + (np * 16 + (lane & 7) + (lane >> 4) * 8) * LDB + q * 16 + ((lane >> 3) & 1) * 8);
                    mma16816(acc[2 * np], a, r[0], r[1]); mma16816(acc[2 * np + 1], a, r[2], r[3]);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if ((nt >> 1) >= nact) continue;
        epi_quad(p, m0, warp * 16 + gid, nt * 8 + tig * 2, cnt, outp0, acc[nt]);
    }
}
template <int K, int BN_, int NS = 4>
constexpr size_t fd_smem() { return (size_t) NS * (BM * FD_RS + BN_ * (FD_KS + 8) * 2); }
constexpr int fd_ns(int bn) { return bn == 64 ? 2 : 4; }

// ------------------------------------------------------------------------------------------ host launch
// token tiles (Inkling's measured policy, DESIGN §4.1): dense 16 below 64 tokens, else 64; experts 16 up to 160
// tokens, 32 up to 320, else 64 (overridable for sweeps: G4PF_BN, G4PF_BNX)
inline int bn_dense(int T) {
    static const int o = getenv("ORNPF_BN") ? atoi(getenv("ORNPF_BN")) : 0;
    if (o) return o;
    return T < 64 ? 16 : 64;
}
inline int bn_exp(int T) {
    static const int o = getenv("ORNPF_BNX") ? atoi(getenv("ORNPF_BNX")) : 0;
    if (o) return o;
    return T <= 160 ? 16 : T <= 320 ? 32 : 64;
}
// tail tile of the expert jobs: an expert's remainder of <= bn_tail tokens runs in a launch with that token tile
// instead of a mostly empty bn_exp tile (0 = off; G4PF_TAIL overrides)
inline int bn_tail(int T) {
    static const int o = getenv("ORNPF_TAIL") ? atoi(getenv("ORNPF_TAIL")) : -1;
    if (o >= 0) return o;
    const int jb = bn_exp(T);   // measured (tools/g4/pf_bench.sh tail): 32 for 64-token jobs, 16 for 32-token jobs, +0.5-1.5 %
    return jb == 64 ? 32 : jb == 32 ? 16 : 0;
}
inline int& pf_fd_mode() { static int m = getenv("ORNPF_FD") ? atoi(getenv("ORNPF_FD")) : 1; return m; }  // 1: FD for 16-token Q4_K tiles

template <int FMT, int K>
void gemm_attr() {
    static bool done = false;
    if (done) return;
    CK(cudaFuncSetAttribute(k_gemm<FMT, K, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_smem(16)));
    CK(cudaFuncSetAttribute(k_gemm32<FMT, K>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_smem(32)));
    CK(cudaFuncSetAttribute(k_gemm<FMT, K, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_smem(64)));
    if constexpr (FMT == F_Q4_K) {
        CK(cudaFuncSetAttribute(k_gemm_fd<K, 16, fd_ns(16)>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) fd_smem<K, 16, fd_ns(16)>()));
    }
    done = true;
}
template <int FMT, int K>
void gemm_launch(const GemmP& g, int gx, int bn, cudaStream_t s) {
    gemm_attr<FMT, K>();
    dim3 grid(gx, (g.M + BM - 1) / BM);
    if constexpr (FMT == F_Q4_K) {
        if (bn == 16 && pf_fd_mode() == 1) { k_gemm_fd<K, 16, fd_ns(16)><<<grid, FD_T, fd_smem<K, 16, fd_ns(16)>(), s>>>(g); CK(cudaGetLastError()); return; }
    }
    if (bn == 16) k_gemm<FMT, K, 16><<<grid, GT_, gemm_smem(16), s>>>(g);
    else if (bn == 32) k_gemm32<FMT, K><<<grid, GT_, gemm_smem(32), s>>>(g);
    else k_gemm<FMT, K, 64><<<grid, GT_, gemm_smem(64), s>>>(g);
    CK(cudaGetLastError());
}
// Qwen4 file: formats compiled per K (E: experts gate/up Q4_K / Q5_K, dense Q8_0, MTP Q5_K, PLE / indexer BF16;
// GDN_VD, HCD, HC_LR: Q8_0 / Q5_K; FF: experts down Q5_K / Q6_K, shared Q8_0 / Q5_K)
template <int K>
void gemm_fmt(int fmt, const GemmP& g, int gx, int bn, cudaStream_t s) {
    constexpr bool kE = K == E, kF = K == FF;
    if (fmt == F_Q8_0) gemm_launch<F_Q8_0, K>(g, gx, bn, s);
    else if (fmt == F_Q5_K) gemm_launch<F_Q5_K, K>(g, gx, bn, s);
    else if (fmt == F_Q4_K && kE) { if constexpr (kE) gemm_launch<F_Q4_K, K>(g, gx, bn, s); }
    else if (fmt == F_Q6_K && (kE || kF)) { if constexpr (kE || kF) gemm_launch<F_Q6_K, K>(g, gx, bn, s); }
    else if (fmt == F_BF16 && kE) { if constexpr (kE) gemm_launch<F_BF16, K>(g, gx, bn, s); }
    else if (fmt == F_IQ3_XXS && (kE || kF)) { if constexpr (kE || kF) gemm_launch<F_IQ3_XXS, K>(g, gx, bn, s); }
    else { fprintf(stderr, "q4 prefill GEMM: format %d not compiled for K %d\n", fmt, K); exit(1); }
}
// runtime K -> compiled K
inline void gemm_any(int K, int fmt, const GemmP& g, int gx, int bn, cudaStream_t s) {
    switch (K) {
        case E: gemm_fmt<E>(fmt, g, gx, bn, s); break;
        case GDN_VD: gemm_fmt<GDN_VD>(fmt, g, gx, bn, s); break;
        case FF: gemm_fmt<FF>(fmt, g, gx, bn, s); break;
        case HCD: gemm_fmt<HCD>(fmt, g, gx, bn, s); break;
        case HC_LR: gemm_fmt<HC_LR>(fmt, g, gx, bn, s); break;
        default: fprintf(stderr, "orn prefill GEMM: K %d not compiled\n", K); exit(1);
    }
}
inline Planes planes(const WQ& w) { return Planes{w.p[0], w.p[1], w.p[2], w.p[3]}; }

// range of |w| over an F_F8 / F_BF16 tensor of w.rows x K (max, smallest nonzero), as f32 bits
__global__ void k_wrange(const uint8_t* q, const float* sc, const uint16_t* bf, const int8_t* q8, const half* d8, long n, int K, unsigned* out) {
    unsigned mx = 0u, mn = 0x7f800000u;
    for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        float v;
        if (q8) {
            v = (float) q8[i] * __half2float(d8[i / 32]);   // codes [rows][K], scales [rows][K / 32]: flat index / 32
        } else if (q) {
            const long r = i / K;   // one scale per row
            const int cb = q[i], e = (cb >> 3) & 15, mm = cb & 7;
            v = (e == 0 ? ldexpf((float) mm, -9) : ldexpf(1.f + mm / 8.f, e - 7)) * sc[r];
        } else {
            v = __uint_as_float((unsigned) bf[i] << 16);
        }
        const unsigned u = __float_as_uint(fabsf(v));
        mx = max(mx, u);
        if (u) mn = min(mn, u);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) { mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o)); mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o)); }
    if ((threadIdx.x & 31) == 0) { atomicMax(out, mx); atomicMin(out + 1, mn); }
}
// GEMM tile shift of a weight tensor (0 for the 4-bit formats); computed once per tensor view (synchronizes)
inline int wshift(const WQ& w, int K) {
    if (w.fmt != F_F8 && w.fmt != F_BF16 && w.fmt != F_Q8_0) return 0;
    static std::map<std::pair<const void*, int>, int> cache;
    const auto key = std::make_pair(w.p[0], w.rows);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    unsigned* d; CK(cudaMalloc(&d, 8));
    const unsigned init[2] = {0u, 0x7f800000u};
    CK(cudaMemcpy(d, init, 8, cudaMemcpyHostToDevice));
    const long n = (long) w.rows * K;
    k_wrange<<<1024, 256>>>(w.fmt == F_F8 ? (const uint8_t*) w.p[0] : nullptr, (const float*) w.p[1],
                            w.fmt == F_BF16 ? (const uint16_t*) w.p[0] : nullptr, w.fmt == F_Q8_0 ? (const int8_t*) w.p[0] : nullptr,
                            (const half*) w.p[1], n, K, d);
    CK(cudaGetLastError());
    unsigned h[2]; CK(cudaMemcpy(h, d, 8, cudaMemcpyDeviceToHost)); CK(cudaFree(d));
    float mx, mn; memcpy(&mx, &h[0], 4); memcpy(&mn, &h[1], 4);
    int sh = 0;
    const bool normal = wf8::gemm_shift(mx, mn, sh);
    if (getenv("ORNPF_SHIFTLOG") || !normal)
        fprintf(stderr, "orn prefill: %s tensor %d x %d: |w| in [%.3g, %.3g], shift %d%s\n", w.fmt == F_F8 ? "F8" : w.fmt == F_Q8_0 ? "Q8_0" : "BF16", w.rows, K, mn, mx, sh,
                normal ? "" : " (smallest weights fall below the f16 normal range)");
    cache[key] = sh;
    return sh;
}

// Y[t][ycol + m] = W[m] . X[t] for m < w.rows (dense)
inline void dense(const WQ& w, int K, const half* X, int ldx, int T, float* Y, int ldy, cudaStream_t s, int epi = EPI_F32) {
    GemmP g{};
    g.w = planes(w); g.M = w.rows; g.X = X; g.ldx = ldx; g.T = T; g.Y = Y; g.ldy = ldy; g.epi = epi; g.shift = wshift(w, K);
    const int bn = bn_dense(T);
    gemm_any(K, w.fmt, g, (T + bn - 1) / bn, bn, s);
}
// act[t][i] = swiglu(gate[i] . X[t], up[i] . X[t]) for i < FW (dense)
inline void dense_swiglu(const WQ& gate, const WQ& up, int FW, const half* X, int T, half* act, cudaStream_t s) {
    if (gate.fmt != up.fmt) { fprintf(stderr, "orn prefill: gate/up formats differ\n"); exit(1); }
    GemmP g{};
    g.w = planes(gate); g.u = planes(up); g.dual = 1; g.M = 2 * FW; g.X = X; g.ldx = E; g.T = T; g.act = act; g.ldact = FW; g.epi = EPI_SWIGLU;
    g.shift = std::min(wshift(gate, E), wshift(up, E));
    const int bn = bn_dense(T);
    gemm_any(E, gate.fmt, g, (T + bn - 1) / bn, bn, s);
}

}  // namespace pfg
}  // namespace qw
