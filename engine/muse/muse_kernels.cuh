// muse_kernels.cuh — CUDA kernels for Muse Glimmer 1.5 30B (text) + DFlash2 drafter, sm_87.
// Own implementation for this module; the Q4_K fragment-direct GEMM follows the tile/pipeline layout of
// engine/qwen4/q4_pf_gemm.cuh (same repository), adapted to raw (interleaved) GGUF Q4_K blocks.
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "muse_cfg.h"

namespace muse {

// ------------------------------------------------------------------------------------------------ helpers
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_bf(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned pack2_bf(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float((uint32_t) v << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
    return (uint16_t) (__float_as_uint(v) >> 16);
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }

// ------------------------------------------------------------------------------------------------ Q4_K GEMM (f16 tensor cores)
// Raw GGUF Q4_K layout: 144-byte blocks (half d, half dmin, uint8 scales[12], uint8 qs[128]) per 256 values.
// A 128-k stage copies 64 code bytes + the block's 16 meta bytes into an 80-byte shared row (same layout as
// engine/qwen4 q4_pf_gemm fd rows). K must be a multiple of 128.
constexpr int Q4BM = 128, Q4KS = 128, Q4RS = 80, Q4FD_T = 256;
constexpr int Q4LDB = Q4KS + 8;

struct GQ4 {
    const uint8_t* W;      // raw GGUF tensor (rows of (K/256)*144 bytes)
    int M;                 // weight rows
    const half* X;         // [T][ldx] f16 activations
    int ldx;
    int T;
    float* Y;              // [T][ldy] f32 (row-major token rows)
    int ldy;
    int epi;               // 0: f32, 1: Muse logits (scale + tanh softcap)
};

__device__ __forceinline__ unsigned nimble4(const uint8_t* blk, int h, int tig) {
    const int w0 = tig >> 1, p = (tig & 1) * 2;
    const unsigned W0 = *reinterpret_cast<const unsigned*>(blk + w0 * 4);
    const unsigned W1 = *reinterpret_cast<const unsigned*>(blk + w0 * 4 + 8);
    return (__byte_perm(W0, W1, p | ((p + 1) << 4) | ((p + 4) << 8) | ((p + 5) << 12)) >> (4 * h)) & 0x0F0F0F0Fu;
}
// q: 16-k chunk index in the 128-k stage (0..7), st: absolute 128-k stage, row: staged 80-byte row
__device__ __forceinline__ void fd_frag_q4k(const uint8_t* row, int q, int tig, unsigned (&f)[2], int st) {
    const int g = q >> 2, qq = q & 3, nh = qq >> 1;
    const int j = 2 * (2 * (st & 1) + g) + nh;
    const unsigned u = nimble4(row + g * 32 + 16 * (qq & 1), nh, tig);
    const unsigned A = *reinterpret_cast<const unsigned*>(row + 64 + 4);
    const unsigned B = *reinterpret_cast<const unsigned*>(row + 64 + 8);
    const unsigned C = *reinterpret_cast<const unsigned*>(row + 64 + 12);
    const int sh = 8 * (j & 3);
    const unsigned a = (A >> sh) & 0xFF, b = (B >> sh) & 0xFF, cc = (C >> sh) & 0xFF;
    const int sc = j < 4 ? (a & 63) : ((cc & 0xF) | ((a >> 6) << 4));
    const int mn = j < 4 ? (b & 63) : ((cc >> 4) | ((b >> 6) << 4));
    const float2 dm = __half22float2(*reinterpret_cast<const half2*>(row + 64));
    const float d = dm.x * sc, m = dm.y * mn;
    f[0] = pack2(d * (float) (u & 0xFF) - m, d * (float) ((u >> 8) & 0xFF) - m);
    f[1] = pack2(d * (float) ((u >> 16) & 0xFF) - m, d * (float) (u >> 24) - m);
}

template <int BN_, int NS>
inline constexpr size_t q4_smem() {
    constexpr int RAW = Q4BM * Q4RS;
    constexpr int ACT = BN_ * Q4LDB * 2;
    return (size_t) NS * (RAW + ACT);
}

template <int K, int BN_, int NS>
__global__ void __launch_bounds__(Q4FD_T) k_gemm_q4k(GQ4 p) {
    constexpr int KS = Q4KS, RS = Q4RS;
    constexpr int NST = K / KS, NQ = KS / 16;
    static_assert(K % KS == 0, "q4k gemm: K % 128");
    constexpr int LDB = Q4LDB;
    constexpr int RAW = Q4BM * RS, ACT = BN_ * LDB * 2;
    constexpr int NT = BN_ / 8;
    constexpr long ROWB = (long) (K / 256) * 144;
    extern __shared__ __align__(16) unsigned char fsm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int n0 = blockIdx.x * BN_, cnt = min(BN_, p.T - n0);
    if (cnt <= 0) return;
    const int m0 = blockIdx.y * Q4BM;
    // two code rows per thread (rows tid>>2 and +64), meta row tid (<128)
    const uint8_t* rowq[2];
    const uint8_t* rowm = nullptr;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int r = (tid >> 2) + 64 * j;
        const int mr = min(m0 + r, p.M - 1);
        rowq[j] = p.W + (long) mr * ROWB;
    }
    if (tid < Q4BM) {
        const int mr = min(m0 + tid, p.M - 1);
        rowm = p.W + (long) mr * ROWB;
    }
    constexpr int APR = KS / 8;                 // 16 pieces of 8 halves per token row
    constexpr int ACH = BN_ * APR / Q4FD_T > 0 ? BN_ * APR / Q4FD_T : 1;
    constexpr int NFILL = (BN_ * APR + Q4FD_T - 1) / Q4FD_T;
    (void) ACH; (void) NFILL;
    auto issue = [&](int st, int buf) {
        if (st < NST) {
            unsigned char* raw = fsm + buf * (RAW + ACT);
            const int sb = st >> 1, hf = st & 1;
            const long boff = (long) sb * 144 + 16 + hf * 64 + (tid & 3) * 16;
#pragma unroll
            for (int j = 0; j < 2; ++j)
                cp16(raw + ((tid >> 2) + 64 * j) * RS + (tid & 3) * 16, rowq[j] + boff, true);
            if (tid < Q4BM)
                cp16(raw + tid * RS + 64, rowm + (long) sb * 144, true);
            unsigned char* act = raw + RAW;
            constexpr int NACT_T = (BN_ * APR + Q4FD_T - 1) / Q4FD_T;
#pragma unroll
            for (int j = 0; j < NACT_T; ++j) {
                const int id = tid + Q4FD_T * j;
                if (id < BN_ * APR) {
                    const int r = id / APR, pc = id % APR;
                    const int src_row = (r < cnt) ? (n0 + r) : 0;
                    const int local_ok = r < cnt;
                    cp16(act + (r * LDB + pc * 8) * 2,
                         p.X + (long) src_row * p.ldx + pc * 8 + st * KS,
                         local_ok);
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[NT][4];
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[b][c] = 0.f;
    const int nact = (cnt + 15) >> 4;
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) issue(s, s);
#pragma unroll 1
    for (int st = 0; st < NST; ++st) {
        asm volatile("cp.async.wait_group %0;" ::"n"(NS - 2));
        __syncthreads();
        issue(st + NS - 1, (st + NS - 1) % NS);
        const unsigned char* raw = fsm + (st % NS) * (RAW + ACT);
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
                    mma16816(acc[2 * np], a, r[0], r[1]);
                    mma16816(acc[2 * np + 1], a, r[2], r[3]);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    // epilogue: rows m0 + warp*16 + gid (+8), tokens n0 + nt*8 + tig*2 (+1)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int nt_local = nt >> 1;   // 16-token group
        if (nt_local >= nact) continue;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int m = m0 + warp * 16 + gid + hf * 8;
            if (m >= p.M) continue;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tl = nt * 8 + tig * 2 + c;
                if (tl >= cnt) continue;
                float v = acc[nt][2 * hf + c];
                if (p.epi == 1) {
                    v = __fmul_rn(v, LOGIT_SCALE);
                    v = v / LOGIT_CAP;
                    v = tanhf(v);
                    v = __fmul_rn(v, LOGIT_CAP);
                }
                p.Y[(size_t) (n0 + tl) * p.ldy + m] = v;
            }
        }
    }
}

template <int K, int BN, int NS>
inline void launch_gemm_q4k(const GQ4& p, cudaStream_t st) {
    if (p.T <= 0) return;
    const int gx = (p.T + BN - 1) / BN;
    const int gy = (p.M + Q4BM - 1) / Q4BM;
    k_gemm_q4k<K, BN, NS><<<dim3(gx, gy), Q4FD_T, q4_smem<BN, NS>(), st>>>(p);
}
template <int K>
inline void gemm_q4k(const GQ4& p, int bn, cudaStream_t st) {
    if (bn <= 16)      launch_gemm_q4k<K, 16, 4>(p, st);
    else if (bn <= 64) launch_gemm_q4k<K, 64, 2>(p, st);
    else               launch_gemm_q4k<K, 128, 2>(p, st);
}
inline void set_q4k_attrs() {
    cudaFuncSetAttribute(k_gemm_q4k<4096, 16, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<16, 4>());
    cudaFuncSetAttribute(k_gemm_q4k<6656, 16, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<16, 4>());
    cudaFuncSetAttribute(k_gemm_q4k<19968, 16, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<16, 4>());
    cudaFuncSetAttribute(k_gemm_q4k<33280, 16, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<16, 4>());
    cudaFuncSetAttribute(k_gemm_q4k<4096, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<64, 2>());
    cudaFuncSetAttribute(k_gemm_q4k<6656, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<64, 2>());
    cudaFuncSetAttribute(k_gemm_q4k<19968, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<64, 2>());
    cudaFuncSetAttribute(k_gemm_q4k<33280, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<64, 2>());
    cudaFuncSetAttribute(k_gemm_q4k<4096, 128, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<128, 2>());
    cudaFuncSetAttribute(k_gemm_q4k<6656, 128, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<128, 2>());
    cudaFuncSetAttribute(k_gemm_q4k<19968, 128, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<128, 2>());
    cudaFuncSetAttribute(k_gemm_q4k<33280, 128, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4_smem<128, 2>());
}

// ------------------------------------------------------------------------------------------------ BF16 GEMM (f16/bf16 tensor cores)
// Weight rows BF16 [M][K], activations BF16 [T][K] -> f32 [T][M]. BN=32, BM=128, BK=64, 2-stage cp.async.
constexpr int BFBM = 128, BFBK = 64, BFLDS = 72;
template <int BN_>
__global__ void __launch_bounds__(256) k_gemm_bf16(const uint16_t* __restrict__ W, const uint16_t* __restrict__ X,
                                                   int ldx, float* __restrict__ Y, int ldy, int K, int rows, int T) {
    constexpr int GT = 256, WARPS_M = 4, WARPS_N = 2, MT = 2, NT = BN_ / (WARPS_N * 8);
    static_assert(NT % 2 == 0, "bf16 gemm: BN >= 32, multiple of 32");
    constexpr int RPASS = GT / 8, WPT = (BFBM + RPASS - 1) / RPASS, BPT = (BN_ + RPASS - 1) / RPASS;
    extern __shared__ __align__(16) uint16_t sm[];
    uint16_t* As = sm;
    uint16_t* Bs = sm + 2 * BFBM * BFLDS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    const int n0 = blockIdx.x * BN_, m0 = blockIdx.y * BFBM;
    const int cnt = min(BN_, T - n0);
    if (cnt <= 0) return;
    const int wchunk = tid & 7;
    const uint16_t* wsrc[WPT];
    bool wok[WPT];
#pragma unroll
    for (int j = 0; j < WPT; ++j) {
        const int r = (tid >> 3) + j * RPASS;
        if (r < BFBM) {
            const int rr = min(m0 + r, rows - 1);
            wok[j] = (m0 + r) < rows;
            wsrc[j] = W + (size_t) rr * K + wchunk * 8;
        } else { wok[j] = false; wsrc[j] = W; }
    }
    const uint16_t* bsrc[BPT];
    bool bok[BPT];
#pragma unroll
    for (int j = 0; j < BPT; ++j) {
        const int r = (tid >> 3) + j * RPASS;
        if (r < BN_) {
            const bool ok = r < cnt;
            bok[j] = ok;
            bsrc[j] = X + (size_t) (ok ? (n0 + r) : 0) * ldx + wchunk * 8;
        } else { bok[j] = false; bsrc[j] = X; }
    }
    const int KT = K / BFBK;
    auto issue = [&](int kt, int buf) {
        uint16_t* Ad = As + (size_t) buf * BFBM * BFLDS;
        uint16_t* Bd = Bs + (size_t) buf * BN_ * BFLDS;
#pragma unroll
        for (int j = 0; j < WPT; ++j)
            if (wsrc[j]) cp16(Ad + ((tid >> 3) + j * RPASS) * BFLDS + wchunk * 8, wsrc[j] + kt * BFBK, wok[j]);
#pragma unroll
        for (int j = 0; j < BPT; ++j)
            if (bsrc[j]) cp16(Bd + ((tid >> 3) + j * RPASS) * BFLDS + wchunk * 8, bsrc[j] + kt * BFBK, bok[j]);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    auto compute = [&](int buf) {
        const uint16_t* A = As + (size_t) buf * BFBM * BFLDS;
        const uint16_t* B = Bs + (size_t) buf * BN_ * BFLDS;
#pragma unroll
        for (int k16 = 0; k16 < BFBK / 16; ++k16) {
            unsigned a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm_x4(a[mt], A + (wm * MT * 16 + mt * 16 + (lane & 15)) * BFLDS + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                unsigned r[4];
                ldsm_x4(r, B + (wn * NT * 8 + np * 16 + (lane & 7) + (lane >> 4) * 8) * BFLDS +
                             k16 * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma16816_bf(acc[mt][2 * np], a[mt], r[0], r[1]);
                    mma16816_bf(acc[mt][2 * np + 1], a[mt], r[2], r[3]);
                }
            }
        }
    };
    issue(0, 0);
    if (KT > 1) issue(1, 1);
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        if (kt + 1 < KT) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        compute(kt & 1);
        __syncthreads();
        if (kt + 2 < KT) issue(kt + 2, kt & 1);
    }
    const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int rloc = wm * MT * 16 + mt * 16 + gid;
            const int nloc = wn * NT * 8 + nt * 8 + tig * 2;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int m = m0 + rloc + hf * 8;
                if (m >= rows) continue;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0 + nloc + c;
                    if (n >= T) continue;
                    Y[(size_t) n * ldy + m] = acc[mt][nt][2 * hf + c];
                }
            }
        }
}

inline void gemm_bf16(const uint16_t* W, const uint16_t* X, int ldx, float* Y, int ldy, int K, int rows, int T,
                      cudaStream_t st, int bn = 32) {
    if (T <= 0) return;
    if (bn == 64) {
        const int gx = (T + 63) / 64, gy = (rows + BFBM - 1) / BFBM;
        k_gemm_bf16<64><<<dim3(gx, gy), 256, 2 * (BFBM + 64) * BFLDS * 2, st>>>(W, X, ldx, Y, ldy, K, rows, T);
    } else {
        const int gx = (T + 31) / 32, gy = (rows + BFBM - 1) / BFBM;
        k_gemm_bf16<32><<<dim3(gx, gy), 256, 2 * (BFBM + 32) * BFLDS * 2, st>>>(W, X, ldx, Y, ldy, K, rows, T);
    }
}
inline void set_bf16_attrs() {
    cudaFuncSetAttribute(k_gemm_bf16<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * (BFBM + 32) * BFLDS * 2);
    cudaFuncSetAttribute(k_gemm_bf16<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * (BFBM + 64) * BFLDS * 2);
}

// ------------------------------------------------------------------------------------------------ embedding
__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, int& sc, int& mn) {
    if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// row dequant of Q4_K token embedding; optional RMS norm (no scale weight). draft: row0 anchor, rest mask.
__global__ void __launch_bounds__(256) k_embed_q4k(const uint8_t* emb, const int* toks, int T, float* out,
                                                   int normalize, float eps, const int* d_anchor, int mask_tok,
                                                   int use_anchor) {
    constexpr int ROWB = (E / 256) * 144;
    __shared__ uint8_t sraw[ROWB];
    __shared__ float stmp[E];
    const int row = blockIdx.x, tid = threadIdx.x;
    int tok = use_anchor ? (row == 0 ? *d_anchor : mask_tok) : toks[row];
    const uint8_t* src = emb + (long) tok * ROWB;
    for (int i = tid; i < ROWB / 16; i += 256)
        reinterpret_cast<int4*>(sraw)[i] = reinterpret_cast<const int4*>(src)[i];
    __syncthreads();
    float ss = 0.f;
    for (int e = tid; e < E; e += 256) {
        const int b = e >> 8, w = e & 255, s = w >> 5, l = w & 31;
        const int g = s >> 1, hf = s & 1;
        const uint8_t* blk = sraw + b * 144;
        const float d = __half2float(*reinterpret_cast<const half*>(blk));
        const float dm = __half2float(*reinterpret_cast<const half*>(blk + 2));
        int sc, mn; get_scale_min_k4(s, blk + 4, sc, mn);
        const uint8_t byte = blk[16 + g * 32 + l];
        const int nib = hf ? (byte >> 4) : (byte & 15);
        const float v = (d * sc) * (float) nib - (dm * mn);
        stmp[e] = v;
        ss += v * v;
    }
    float tot = warp_sum(ss);
    __shared__ float wsum_[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) wsum_[warp] = tot;
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < 8; ++i) sum += wsum_[i];
    const float rs = normalize ? rsqrtf(sum / (float) E + eps) : 1.f;
    float* dst = out + (size_t) row * E;
    for (int e = tid; e < E; e += 256) dst[e] = normalize ? stmp[e] * rs : stmp[e];
}

// ------------------------------------------------------------------------------------------------ norms / elementwise
// out f32 / f16 / bf16 (nullable) = rmsnorm(x, w, eps) [T][K]
__global__ void __launch_bounds__(512) k_rmsnorm_multi(const float* __restrict__ X, int ldx, const float* __restrict__ w,
                                                       float eps, int K, int T, float* __restrict__ Yf,
                                                       half* __restrict__ Yh, uint16_t* __restrict__ Yb, int ldy) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* x = X + (size_t) row * ldx;
    float ss = 0.f;
    for (int e = tid; e < K; e += 512) {
        const float v = x[e];
        ss += v * v;
    }
    float tot = warp_sum(ss);
    __shared__ float wv[16];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) wv[warp] = tot;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < 16; ++i) s += wv[i];
        wv[0] = rsqrtf(s / (float) K + eps);
    }
    __syncthreads();
    const float rs = wv[0];
    for (int e = tid; e < K; e += 512) {
        const float v = (w == nullptr ? x[e] : (x[e] * rs) * w[e]);
        if (Yf) Yf[(size_t) row * ldy + e] = v;
        if (Yh) Yh[(size_t) row * ldy + e] = __float2half_rn(v);
        if (Yb) Yb[(size_t) row * ldy + e] = f32_to_bf16(v);
    }
}
// x += rmsnorm(y, w, eps) (post norm + residual)
__global__ void __launch_bounds__(512) k_postnorm_add(const float* __restrict__ Y, int ldy, const float* __restrict__ w,
                                                      float eps, int K, float* __restrict__ X) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* y = Y + (size_t) row * ldy;
    float ss = 0.f;
    for (int e = tid; e < K; e += 512) {
        const float v = y[e];
        ss += v * v;
    }
    float tot = warp_sum(ss);
    __shared__ float wv[16];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) wv[warp] = tot;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < 16; ++i) s += wv[i];
        wv[0] = rsqrtf(s / (float) K + eps);
    }
    __syncthreads();
    const float rs = wv[0];
    float* x = X + (size_t) row * K;
    for (int e = tid; e < K; e += 512) x[e] += (y[e] * rs) * w[e];
}
// SwiGLU f32 -> f16 [T][FF]
__global__ void __launch_bounds__(512) k_swiglu_half(const float* __restrict__ G, const float* __restrict__ U,
                                                     int K, int T, half* __restrict__ O) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* g = G + (size_t) row * K;
    const float* u = U + (size_t) row * K;
    half* o = O + (size_t) row * K;
    for (int e = tid; e < K; e += 512) {
        const float gv = g[e];
        o[e] = __float2half_rn((gv / (1.f + expf(-gv))) * u[e]);
    }
}
// copy x rows to feature ring: feat[((pos+row)%FRING)*5*E + tap*E + e]
__global__ void __launch_bounds__(512) k_tap_copy(const float* __restrict__ X, int T, const int* d_pos, int tap, float* __restrict__ feat) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int pos = *d_pos + row;
    const float4* src = reinterpret_cast<const float4*>(X + (size_t) row * E);
    float4* dst = reinterpret_cast<float4*>(feat + ((size_t) (pos % FRING) * NTAP + tap) * E);
    for (int i = tid; i < E / 4; i += 512) dst[i] = src[i];
}

// ------------------------------------------------------------------------------------------------ argmax / top-k
__global__ void __launch_bounds__(1024) k_argmax_rows(const float* __restrict__ L, int stride, int nrows, int* out) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* x = L + (size_t) row * stride;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = tid; i < stride; i += 1024) {
        const float v = x[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    __shared__ float wv[32]; __shared__ int wi[32];
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 32 ? wv[lane] : -INFINITY;
        bi = lane < 32 ? wi[lane] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out[row] = bi;
    }
}
// sorted top-K (descending, ties lower id), consumes logits (chosen entries set to -inf) if consume=1
__global__ void __launch_bounds__(1024) k_topk_rows(float* __restrict__ L, int stride, int nrows, int K,
                                                    int* __restrict__ ids, float* __restrict__ vals, int consume) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* x = L + (size_t) row * stride;
    __shared__ float wv[32]; __shared__ int wi[32];
    __shared__ float gv; __shared__ int gi;
    for (int t = 0; t < K; ++t) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int i = tid; i < stride; i += 1024) {
            const float v = x[i];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float v = lane < 32 ? wv[lane] : -INFINITY;
            int id = lane < 32 ? wi[lane] : 0x7fffffff;
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, o);
                const int oi = __shfl_down_sync(0xffffffffu, id, o);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            if (lane == 0) { gv = v; gi = id; }
        }
        __syncthreads();
        if (tid == 0) {
            ids[row * K + t] = gi;
            vals[row * K + t] = gv;
            if (consume && gi < stride && gi >= 0) x[gi] = -INFINITY;
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------ qk prep
struct PrepQ {
    const float* q;      // [T][nh*hd] f32
    const float* qn;     // [hd] f32
    half* out;           // [T][nh*hd] half
    const int* d_pos;    // device start position
    const double* invf;  // [64] double rope inv freq
    int T;
    int nh;
    int hd;
    int do_rope;
};
__global__ void __launch_bounds__(128) k_prep_q(PrepQ p) {
    const int row = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    __shared__ float red[4];
    __shared__ float sy[128];
    __shared__ float cs[64][2];
    const int lane = tid & 31, warp = tid >> 5;
    const float* x = p.q + ((size_t) row * p.nh + head) * p.hd;
    const float v = x[tid];
    float ss = warp_sum(v * v);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid < 64 && p.do_rope) {
        const double a = (double) (*p.d_pos + row) * p.invf[tid];
        double s, c;
        sincos(a, &s, &c);
        cs[tid][0] = (float) c; cs[tid][1] = (float) s;
    }
    float tot = 0.f;
    for (int i = 0; i < 4; ++i) tot += red[i];
    const float rs = rsqrtf(tot / (float) p.hd + RMS_EPS);
    sy[tid] = (v * rs) * p.qn[tid];
    __syncthreads();
    half* o = p.out + ((size_t) row * p.nh + head) * p.hd;
    if (p.do_rope == 1) {
        if (tid < 64) {
            const float a = sy[2 * tid], b = sy[2 * tid + 1];
            const float c = cs[tid][0], s = cs[tid][1];
            o[2 * tid] = __float2half_rn(a * c - b * s);
            o[2 * tid + 1] = __float2half_rn(a * s + b * c);
        }
    } else if (p.do_rope == 2) {
        if (tid < 64) {
            const float a = sy[tid], b = sy[tid + 64];
            const float c = cs[tid][0], s = cs[tid][1];
            o[tid] = __float2half_rn(a * c - b * s);
            o[tid + 64] = __float2half_rn(a * s + b * c);
        }
    } else {
        o[tid] = __float2half_rn(sy[tid]);
    }
}
struct PrepKV {
    const float* k;      // [T][nkv*hd]
    const float* v;
    const float* kn;     // [hd]
    half* K;             // staging [nkv][stage_stride][hd] or ring [nkv][cap][hd]
    half* V;
    const int* d_pos;    // unused when base != nullptr
    const int* base;     // device start position pointer (alternative to d_pos)
    int base_val;        // host base when >= 0
    const double* invf;
    int T;
    int nkv;
    int hd;
    int do_rope;
    int stage_stride;    // rows per kv plane
    int ring;            // write at (pos % stage_stride) instead of row
};
__global__ void __launch_bounds__(128) k_prep_kv(PrepKV p) {
    const int row = blockIdx.x, kv = blockIdx.y, tid = threadIdx.x;
    __shared__ float red[4];
    __shared__ float sy[128];
    __shared__ float cs[64][2];
    const int lane = tid & 31, warp = tid >> 5;
    const int pos = p.base_val >= 0 ? p.base_val + row : *p.d_pos + row;
    const float* x = p.k + ((size_t) row * p.nkv + kv) * p.hd;
    const float v = x[tid];
    float ss = warp_sum(v * v);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid < 64 && p.do_rope) {
        const double a = (double) pos * p.invf[tid];
        double s, c;
        sincos(a, &s, &c);
        cs[tid][0] = (float) c; cs[tid][1] = (float) s;
    }
    float tot = 0.f;
    for (int i = 0; i < 4; ++i) tot += red[i];
    const float rs = rsqrtf(tot / (float) p.hd + RMS_EPS);
    sy[tid] = (v * rs) * p.kn[tid];
    __syncthreads();
    const int dst_row = p.ring ? (pos % p.stage_stride) : row;
    half* o = p.K + ((size_t) kv * p.stage_stride + dst_row) * p.hd;
    const float* vv = p.v + ((size_t) row * p.nkv + kv) * p.hd;
    half* ov = p.V + ((size_t) kv * p.stage_stride + dst_row) * p.hd;
    if (p.do_rope == 1) {
        if (tid < 64) {
            const float a = sy[2 * tid], b = sy[2 * tid + 1];
            const float c = cs[tid][0], s = cs[tid][1];
            o[2 * tid] = __float2half_rn(a * c - b * s);
            o[2 * tid + 1] = __float2half_rn(a * s + b * c);
            ov[2 * tid] = __float2half_rn(vv[2 * tid]);
            ov[2 * tid + 1] = __float2half_rn(vv[2 * tid + 1]);
        }
    } else if (p.do_rope == 2) {
        if (tid < 64) {
            const float a = sy[tid], b = sy[tid + 64];
            const float c = cs[tid][0], s = cs[tid][1];
            o[tid] = __float2half_rn(a * c - b * s);
            o[tid + 64] = __float2half_rn(a * s + b * c);
            ov[tid] = __float2half_rn(vv[tid]);
            ov[tid + 64] = __float2half_rn(vv[tid + 64]);
        }
    } else {
        o[tid] = __float2half_rn(sy[tid]);
        ov[tid] = __float2half_rn(vv[tid]);
    }
}

// ------------------------------------------------------------------------------------------------ target flash attention (f16 tensor cores)
constexpr int ATT_LDQ = HD + 8;
constexpr int ATT_QROWS = BQ * 16;   // one warp = one token x 16 heads of a kv head
constexpr size_t attn_smem_bytes() {
    return (size_t) (ATT_QROWS * ATT_LDQ + 2 * 2 * FK * ATT_LDQ) * sizeof(half);
}
struct AttnP {
    const half* Q;       // [T][NH][HD] half
    const half* Kc;      // cache [NKV][cap][HD] half
    const half* Vc;
    const half* Ks;      // staging [NKV][Tmax][HD] half
    const half* Vs;
    const float* gate;   // [T][DQ] f32
    half* out;           // [T][DQ] half (S == 1)
    float* part;         // [S][T][NH][2+HD] floats (S > 1)
    const int* pos;      // device start pos
    int T;
    int cap;             // cache positions per kv plane (ctx_cap or WIN)
    int stage_stride;    // Tmax
    int local;           // 1: sliding window
    int S;               // splits
};
__global__ void __launch_bounds__(256) k_attn_flash(AttnP p) {
    extern __shared__ __align__(16) half asm_[];
    half* Qs = asm_;                                  // [QROWS][LDQ]
    half* KV = asm_ + ATT_QROWS * ATT_LDQ;            // [2][K,V][FK][LDQ]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int t0 = blockIdx.x * BQ, j = blockIdx.y, s = blockIdx.z;
    const int nq = min(BQ, p.T - t0);
    if (nq <= 0) return;
    const int pos0 = *p.pos;
    const int plast = pos0 + t0 + nq - 1;
    // Q tile: row index = local_token * 16 + headlocal
    for (int i = tid; i < ATT_QROWS * (HD / 8); i += 256) {
        const int R = i / (HD / 8), c = (i % (HD / 8)) * 8;
        const int tl = R >> 4, hh = R & 15;
        int4 val = make_int4(0, 0, 0, 0);
        if (tl < nq) val = *reinterpret_cast<const int4*>(p.Q + ((size_t) (t0 + tl) * NH + j * 16 + hh) * HD + c);
        *reinterpret_cast<int4*>(Qs + R * ATT_LDQ + c) = val;
    }
    const half* Kc_j = p.Kc + (size_t) j * p.cap * HD;
    const half* Vc_j = p.Vc + (size_t) j * p.cap * HD;
    const half* Ks_j = p.Ks + (size_t) j * p.stage_stride * HD;
    const half* Vs_j = p.Vs + (size_t) j * p.stage_stride * HD;
    const int kp0_pos = pos0;
    auto issue = [&](int tile, int buf) {
        half* Kd = KV + (size_t) buf * 2 * FK * ATT_LDQ;
        half* Vd = Kd + FK * ATT_LDQ;
        const int kbase = tile * FK;
        for (int i = tid; i < FK * (HD / 8); i += 256) {
            const int key = i / (HD / 8), c = (i % (HD / 8)) * 8;
            const int kp = kbase + key;
            const half* ks; const half* vs; bool ok;
            if (kp < kp0_pos) {
                const int slot = p.local ? (kp % WIN) : kp;
                ks = Kc_j + (size_t) slot * HD + c;
                vs = Vc_j + (size_t) slot * HD + c;
                ok = true;
            } else {
                const int row = kp - kp0_pos;
                ok = kp <= plast && row < p.T;
                const int rr = (ok && row >= 0) ? row : 0;
                ks = Ks_j + (size_t) rr * HD + c;
                vs = Vs_j + (size_t) rr * HD + c;
            }
            cp16(Kd + key * ATT_LDQ + c, ks, ok);
            cp16(Vd + key * ATT_LDQ + c, vs, ok);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const int wpos = pos0 + t0 + warp;
    const bool rvalid = warp < nq;
    float o[HD / 8][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < HD / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    int t_start = 0;
    if (p.local) {
        const int wstart = pos0 + t0 - WIN + 1;
        t_start = (wstart > 0 ? wstart : 0) / FK;
    }
    const int ntile = plast / FK + 1;
    int cur = t_start + ((s - (t_start % p.S) + p.S) % p.S);
    if (cur < ntile) issue(cur, 0);
    int iter = 0;
    while (cur < ntile) {
        const int nx = cur + p.S;
        const int buf = iter & 1;
        if (nx < ntile) {
            issue(nx, buf ^ 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const half* Ks = KV + (size_t) buf * 2 * FK * ATT_LDQ;
        const half* Vs = Ks + FK * ATT_LDQ;
        const int j0 = cur * FK;
        float sc[FK / 8][4];
#pragma unroll
        for (int i = 0; i < FK / 8; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
        for (int k16 = 0; k16 < HD / 16; ++k16) {
            unsigned a[4];
            ldsm_x4(a, Qs + (warp * 16 + (lane & 15)) * ATT_LDQ + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < FK / 16; ++np) {
                unsigned r[4];
                ldsm_x4(r, Ks + (np * 16 + (lane & 7) + (lane >> 4) * 8) * ATT_LDQ + k16 * 16 + ((lane >> 3) & 1) * 8);
                mma16816(sc[2 * np], a, r[0], r[1]);
                mma16816(sc[2 * np + 1], a, r[2], r[3]);
            }
        }
        // causal / sliding window mask; both row halves are the same token (two heads)
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < FK / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int hr = e >> 1;
                const int kp = j0 + nt * 8 + tig * 2 + (e & 1);
                bool ok = rvalid && kp <= wpos && (!p.local || (wpos - kp < WIN));
                const float v = ok ? sc[nt][e] * 0.08838834764831845f : -INFINITY;
                sc[nt][e] = v;
                mx[hr] = fmaxf(mx[hr], v);
            }
        float corr[2];
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 1));
            mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 2));
            const float mn = fmaxf(m[hr], mx[hr]);
            corr[hr] = (mn == m[hr]) ? 1.f : (m[hr] == -INFINITY ? 0.f : __expf(m[hr] - mn));
            m[hr] = mn;
        }
        float rs_[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < FK / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int hr = e >> 1;
                const float pv = sc[nt][e] == -INFINITY ? 0.f : __expf(sc[nt][e] - m[hr]);
                sc[nt][e] = pv;
                rs_[hr] = __fadd_rn(rs_[hr], pv);
            }
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            rs_[hr] = __fadd_rn(rs_[hr], __shfl_xor_sync(0xffffffffu, rs_[hr], 1));
            rs_[hr] = __fadd_rn(rs_[hr], __shfl_xor_sync(0xffffffffu, rs_[hr], 2));
            l[hr] = __fmaf_rn(l[hr], corr[hr], rs_[hr]);
        }
        if (corr[0] != 1.f || corr[1] != 1.f) {
#pragma unroll
            for (int i = 0; i < HD / 8; ++i) {
                o[i][0] = __fmul_rn(o[i][0], corr[0]); o[i][1] = __fmul_rn(o[i][1], corr[0]);
                o[i][2] = __fmul_rn(o[i][2], corr[1]); o[i][3] = __fmul_rn(o[i][3], corr[1]);
            }
        }
#pragma unroll
        for (int kk = 0; kk < FK / 16; ++kk) {
            const unsigned a[4] = {pack2(sc[2 * kk][0], sc[2 * kk][1]), pack2(sc[2 * kk][2], sc[2 * kk][3]),
                                   pack2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
            for (int dp = 0; dp < HD / 16; ++dp) {
                unsigned r[4];
                ldsm_x4_t(r, Vs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * ATT_LDQ + dp * 16 + (lane >> 4) * 8);
                mma16816(o[2 * dp], a, r[0], r[1]);
                mma16816(o[2 * dp + 1], a, r[2], r[3]);
            }
        }
        __syncthreads();
        cur = nx;
        ++iter;
    }
    if (!rvalid) return;
    const int row = t0 + warp;
    if (p.S == 1) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int head = j * 16 + gid + hr * 8;
            const float inv = __fdiv_rn(1.f, l[hr]);
#pragma unroll
            for (int dt = 0; dt < HD / 8; ++dt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int d = dt * 8 + tig * 2 + c;
                    const size_t idx = ((size_t) row * NH + head) * HD + d;
                    const float g = p.gate[idx];
                    p.out[idx] = __float2half_rn(__fmul_rn(__fmul_rn(o[dt][2 * hr + c], inv), sigmoidf_(g)));
                }
        }
    } else {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int head = j * 16 + gid + hr * 8;
            float* pp = p.part + (((size_t) s * p.T + row) * NH + head) * (2 + HD);
            if (tig == 0) { pp[0] = m[hr]; pp[1] = l[hr]; }
#pragma unroll
            for (int dt = 0; dt < HD / 8; ++dt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int d = dt * 8 + tig * 2 + c;
                    pp[2 + d] = o[dt][2 * hr + c];
                }
        }
    }
}
struct MergeP {
    const float* part;
    const float* gate;
    half* out;
    int T;
    int S;
};
__global__ void __launch_bounds__(1024) k_attn_merge(MergeP p) {
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int head = warp;
    if (head >= NH) return;
    float M = -INFINITY;
    for (int s = 0; s < p.S; ++s) {
        const float* pp = p.part + (((size_t) s * p.T + row) * NH + head) * (2 + HD);
        M = fmaxf(M, pp[0]);
    }
    float L = 0.f, A[4] = {0.f, 0.f, 0.f, 0.f};
    if (M > -INFINITY) {
        for (int s = 0; s < p.S; ++s) {
            const float* pp = p.part + (((size_t) s * p.T + row) * NH + head) * (2 + HD);
            const float mm = pp[0];
            if (mm == -INFINITY) continue;
            const float f = __expf(mm - M);
            L += pp[1] * f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int d = lane + 32 * q;
                A[q] += pp[2 + d] * f;
            }
        }
    }
    const float inv = L > 0.f ? __fdiv_rn(1.f, L) : 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int d = lane + 32 * q;
        const size_t idx = ((size_t) row * NH + head) * HD + d;
        const float g = p.gate[idx];
        p.out[idx] = __float2half_rn(__fmul_rn(__fmul_rn(A[q], inv), sigmoidf_(g)));
    }
}

// ------------------------------------------------------------------------------------------------ drafter attention (CUDA cores)
struct DraftAttnP {
    const half* Q;       // [B][DF_NH][HD]
    const half* Kc;      // [DF_NKV][WIN][HD] ring
    const half* Vc;
    const half* Ks;      // [DF_NKV][B][HD] block staging
    const half* Vs;
    half* out;           // [B][DF_NH][HD]
    const int* d_pos0;
};
__global__ void __launch_bounds__(128) k_draft_attn(DraftAttnP p) {
    const int row = blockIdx.x, j = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = j * 4 + warp;
    const int pos0 = *p.d_pos0;
    const int pos = pos0 + row;
    const int lo = max(0, pos - DF_WIN + 1);
    const float scale = rsqrtf((float) HD);
    const int dims[4] = {lane, lane + 32, lane + 64, lane + 96};
    float q[4];
#pragma unroll
    for (int qq = 0; qq < 4; ++qq)
        q[qq] = __half2float(p.Q[((size_t) row * DF_NH + head) * HD + dims[qq]]);
    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    const half* kc = p.Kc + (size_t) j * DF_WIN * HD;
    const half* vc = p.Vc + (size_t) j * DF_WIN * HD;
    const half* ks = p.Ks + (size_t) j * DF_B * HD;
    const half* vs = p.Vs + (size_t) j * DF_B * HD;
    auto visit = [&](const half* kp, const half* vp) {
        float k[4], v[4], dot = 0.f;
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            k[qq] = __half2float(kp[dims[qq]]);
            v[qq] = __half2float(vp[dims[qq]]);
            dot += q[qq] * k[qq];
        }
        dot = warp_sum(dot) * scale;
        if (m == -INFINITY) {
            m = dot; l = 1.f;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) acc[qq] = v[qq];
        } else {
            const float mn = fmaxf(m, dot);
            const float corr = __expf(m - mn), pr = __expf(dot - mn);
            l = l * corr + pr;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) acc[qq] = acc[qq] * corr + pr * v[qq];
            m = mn;
        }
    };
    for (int jk = lo; jk < pos0; ++jk) {
        const int slot = jk % DF_WIN;
        visit(kc + (size_t) slot * HD, vc + (size_t) slot * HD);
    }
#pragma unroll
    for (int b = 0; b < DF_B; ++b) visit(ks + (size_t) b * HD, vs + (size_t) b * HD);
    const float inv = __fdiv_rn(1.f, l);
    half* o = p.out + ((size_t) row * DF_NH + head) * HD;
#pragma unroll
    for (int qq = 0; qq < 4; ++qq) o[dims[qq]] = __float2half_rn(acc[qq] * inv);
}

// ------------------------------------------------------------------------------------------------ drafter conv
struct ConvP {
    const float* y;      // [B][E] f32
    const float* dyn;    // [B][1664] f32
    const float* base;   // [2 sides][2 taps][E] f32
    const float* res;    // [B][E] f32 (mode 1)
    float* out_f32;      // mode 1
    half* out_h;         // mode 0
    int side;
    int mode;            // 0: f32->f16, 1: conv + residual -> f32
};
__global__ void __launch_bounds__(512) k_conv(ConvP p) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* yr = p.y + (size_t) r * E;
    const float* yp = r > 0 ? p.y + (size_t) (r - 1) * E : nullptr;
    const float* dyn = p.dyn + (size_t) r * DF_CONV_ROWS + p.side * 2 * DF_NG;
    const float* b0 = p.base + (size_t) (p.side * 2 + 0) * E;
    const float* b1 = p.base + (size_t) (p.side * 2 + 1) * E;
    half* oh = p.out_h ? p.out_h + (size_t) r * E : nullptr;
    float* of = p.out_f32 ? p.out_f32 + (size_t) r * E : nullptr;
    const float* rr = p.res ? p.res + (size_t) r * E : nullptr;
    for (int c = tid; c < E; c += 512) {
        const int g = c >> 4;
        const float w0 = b0[c] + dyn[g];
        const float w1 = b1[c] + dyn[DF_NG + g];
        float v = w0 * yr[c];
        if (r > 0) v += w1 * yp[c];
        if (p.mode == 0) oh[c] = __float2half_rn(v);
        else of[c] = rr[c] + v;
    }
}

// ------------------------------------------------------------------------------------------------ drafter DFlash2 selector lattice
struct LatticeP {
    const uint16_t* prev;  // [VOCAB][RANK] bf16
    const uint16_t* next;  // [VOCAB][RANK] bf16
    const float* hp;       // [KMAX][RANK]
    const int* cand;       // [KMAX][TOPK]
    const float* unary;    // [KMAX][TOPK]
    const int* d_anchor;
    float* scores;         // [KMAX][TOPK pred][TOPK cand]
};
__global__ void __launch_bounds__(512) k_lattice(LatticeP p) {
    const int row = blockIdx.x >> 4;       // 0..14
    const int pred = blockIdx.x & 15;      // predecessor candidate index
    const int c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (c >= DF_TOPK) return;
    const int pred_id = row == 0 ? *p.d_anchor : p.cand[(row - 1) * DF_TOPK + pred];
    const int cand_id = p.cand[row * DF_TOPK + c];
    const uint16_t* pv = p.prev + (size_t) pred_id * DF_RANK;
    const uint16_t* nv = p.next + (size_t) cand_id * DF_RANK;
    const float* hp = p.hp + (size_t) row * DF_RANK;
    float sum = 0.f;
    for (int j = lane; j < DF_RANK; j += 32) {
        const float pr = bf16_to_f32(pv[j]);
        const float nx = bf16_to_f32(nv[j]);
        sum += nx * (pr * hp[j]);
    }
    sum = warp_sum(sum);
    if (lane == 0)
        p.scores[(row * DF_TOPK + pred) * DF_TOPK + c] = p.unary[row * DF_TOPK + c] + sum;
}


// pack feature ring rows [base, base+m) into f16 fc activations [m][DF_FC_K]
__global__ void __launch_bounds__(1024) k_pack_feat(const float* __restrict__ feat, int base, int m, half* __restrict__ act) {
    const int row = blockIdx.x, tid = threadIdx.x;
    if (row >= m) return;
    const int slot = (base + row) % FRING;
    const float* src = feat + (size_t) slot * NTAP * E;
    half* dst = act + (size_t) row * DF_FC_K;
    for (int k = tid; k < DF_FC_K; k += 1024) dst[k] = __float2half_rn(src[k]);
}


// ------------------------------------------------------------------------------------------------ Q4_K DP4A decode/verify GEMV
// Activations: q8 per row, codes [T][K] int8 + float2 (da, da*sum_q) per 32-value group.
__global__ void __launch_bounds__(256) k_quant_half_act(const half* __restrict__ X, int ldx, int K, int T,
                                                        int8_t* __restrict__ q, float2* __restrict__ ds16,
                                                        float* __restrict__ s32, float* __restrict__ u32) {
    const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (row >= T) return;
    const half* x = X + (size_t) row * ldx;
    const int ng = K / 32;
    for (int g = warp; g < ng; g += 8) {
        const float v = __half2float(x[g * 32 + lane]);
        const float amax = warp_max(fabsf(v));
        const float d = amax > 0.f ? amax / 127.f : 0.f;
        const float id = d > 0.f ? 1.f / d : 0.f;
        int qv = (int) rintf(v * id);
        qv = max(-127, min(127, qv));
        q[(size_t) row * K + g * 32 + lane] = (int8_t) qv;
        float s16 = (float) qv;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, o);
        if (lane == 0) ds16[(size_t) row * (K / 16) + g * 2] = make_float2(d, d * s16);
        if (lane == 16) ds16[(size_t) row * (K / 16) + g * 2 + 1] = make_float2(d, d * s16);
        const float s32v = s16 + __shfl_xor_sync(0xffffffffu, s16, 16);
        if (lane == 0) {
            if (s32) s32[(size_t) row * ng + g] = d;
            if (u32) u32[(size_t) row * ng + g] = s32v;
        }
    }
}
struct GQ4A {
    const uint8_t* W;      // raw GGUF Q4_K rows
    int M;
    const int8_t* Xq;      // [T][K]
    const float2* Xds;     // [T][K/16] (da, da*sum of the 16-value half)
    int T;
    float* Y; int ldy;
    int epi;
};
__device__ __forceinline__ void q4k_sm_bits(int j, unsigned A, unsigned B, unsigned C, int& sc, int& mn) {
    if (j < 4) {
        sc = (int) ((A >> (8 * j)) & 63u);
        mn = (int) ((B >> (8 * j)) & 63u);
    } else {
        const int jj = j - 4;
        sc = (int) (((C >> (8 * jj)) & 0xFu) | (((A >> (8 * jj) >> 6) & 3u) << 4));
        mn = (int) (((C >> (8 * jj) >> 4) & 0xFu) | (((B >> (8 * jj) >> 6) & 3u) << 4));
    }
}
// Block: 8 warps, each warp computes NR=4 output rows against T activation rows.
// Activation tile: Ktile = 1024 values (4 Q4_K superblocks) staged in shared memory.
// Lane l owns chunk l (16 code bytes = 32 weights) of each 1024-k tile; the tile loop stages R*1024 q8
// bytes plus R*32 float2 scales. Per-row arithmetic is independent of T: verify rows are bit-identical
// to plain decode rows.
constexpr int DQ4_KT = 1024, DQ4_WARPS = 8;
template <int K, int T, int DQ4_NR>
__global__ void __launch_bounds__(256) k_gemm_q4k_dp4a(GQ4A p) {
    static_assert(K % 256 == 0, "dp4a gemm: K % 256");
    __shared__ __align__(16) int8_t sq[RMAX][DQ4_KT];      // [r]: xl blocks [32][16], then xh blocks [32][16]
    __shared__ __align__(16) float4 sds[RMAX][32];          // [r][lane] = (dsl.x, dsl.y, dsh.x, dsh.y)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.x * (DQ4_WARPS * DQ4_NR) + warp * DQ4_NR;
    constexpr long ROWB = (long) (K / 256) * 144;
    constexpr int NG16 = K / 16;
    const int nkt = (K + DQ4_KT - 1) / DQ4_KT;
    float acc[DQ4_NR][T];
#pragma unroll
    for (int j = 0; j < DQ4_NR; ++j)
#pragma unroll
        for (int r = 0; r < T; ++r) acc[j][r] = 0.f;
    for (int kt = 0; kt < nkt; ++kt) {
        const int kbase = kt * DQ4_KT;
        const int KT = min(DQ4_KT, K - kbase);
        // stage activation tile into the lane-major conflict-free layout
        {
            const int lc = lane & 7, g = lc >> 1, h = lc & 1;
            const int sbl = lane >> 3;
            const int gl = sbl * 8 + 2 * g, gh = gl + 1;
            const int lb16 = gl * 2 + h, hb16 = gh * 2 + h;
            const int l16 = lane * 16;
            for (int idx = tid; idx < T * 32; idx += 256) {
                const int r = idx >> 5, ln = idx & 31;
                if (ln * 32 < KT) {
                    const int ilc = ln & 7, ig = ilc >> 1, ih = ilc & 1, isbl = ln >> 3;
                    const int igl = isbl * 8 + 2 * ig, igh = igl + 1;
                    const int kl = kbase + igl * 32 + ih * 16;
                    const int kh = kbase + igh * 32 + ih * 16;
                    const int4 xl = *reinterpret_cast<const int4*>(p.Xq + (size_t) r * K + kl);
                    const int4 xh = *reinterpret_cast<const int4*>(p.Xq + (size_t) r * K + kh);
                    *reinterpret_cast<int4*>(&sq[r][ln * 16]) = xl;
                    *reinterpret_cast<int4*>(&sq[r][512 + ln * 16]) = xh;
                    const float2 dl = p.Xds[(size_t) r * NG16 + (kbase / 16 + igl * 2 + ih)];
                    const float2 dh = p.Xds[(size_t) r * NG16 + (kbase / 16 + igh * 2 + ih)];
                    sds[r][ln] = make_float4(dl.x, dl.y, dh.x, dh.y);
                }
            }
            (void) lc; (void) g; (void) h; (void) sbl; (void) gl; (void) gh; (void) lb16; (void) hb16; (void) l16;
        }
        __syncthreads();
        const int lc = lane & 7, g = lc >> 1, h = lc & 1;
        const int sbl = lane >> 3;
        const bool active = (lane * 32) < KT;
        int4 cd[DQ4_NR]; int4 mt[DQ4_NR];
        long rowbase[DQ4_NR];
#pragma unroll
        for (int j = 0; j < DQ4_NR; ++j) {
            const int m = min(m0 + j, p.M - 1);
            rowbase[j] = (long) m * ROWB;
            cd[j] = make_int4(0, 0, 0, 0);
            mt[j] = make_int4(0, 0, 0, 0);
            if (active) {
                const int sbg = kt * 4 + sbl;
                const uint8_t* rp = p.W + rowbase[j] + (long) sbg * 144;
                cd[j] = __ldg(reinterpret_cast<const int4*>(rp + 16 + lc * 16));
                mt[j] = __ldg(reinterpret_cast<const int4*>(rp));
            }
        }
        if (active) {
            int wlo[DQ4_NR][4], whi[DQ4_NR][4];
            float ws0a[DQ4_NR], wm0a[DQ4_NR], ws1a[DQ4_NR], wm1a[DQ4_NR];
            bool valid[DQ4_NR];
#pragma unroll
            for (int j = 0; j < DQ4_NR; ++j) {
                const unsigned A = (unsigned) mt[j].y, B = (unsigned) mt[j].z, C = (unsigned) mt[j].w;
                int sc0, mn0, sc1, mn1;
                q4k_sm_bits(2 * g, A, B, C, sc0, mn0);
                q4k_sm_bits(2 * g + 1, A, B, C, sc1, mn1);
                const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&mt[j].x));
                ws0a[j] = dm.x * (float) sc0; wm0a[j] = dm.y * (float) mn0;
                ws1a[j] = dm.x * (float) sc1; wm1a[j] = dm.y * (float) mn1;
                const int w[4] = {cd[j].x, cd[j].y, cd[j].z, cd[j].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wlo[j][i] = w[i] & 0x0F0F0F0F;
                    whi[j][i] = (w[i] >> 4) & 0x0F0F0F0F;
                }
                valid[j] = (m0 + j) < p.M;
            }
#pragma unroll
            for (int r = 0; r < T; ++r) {
                const int4 xl = *reinterpret_cast<const int4*>(&sq[r][lane * 16]);
                const int4 xh = *reinterpret_cast<const int4*>(&sq[r][512 + lane * 16]);
                const float4 ds4 = sds[r][lane];
                const float2 dsl = make_float2(ds4.x, ds4.y), dsh = make_float2(ds4.z, ds4.w);
                const int al[4] = {xl.x, xl.y, xl.z, xl.w};
                const int ah[4] = {xh.x, xh.y, xh.z, xh.w};
#pragma unroll
                for (int j = 0; j < DQ4_NR; ++j) {
                    if (valid[j]) {
                        int dl = 0, dh = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            dl = __dp4a(wlo[j][i], al[i], dl);
                            dh = __dp4a(whi[j][i], ah[i], dh);
                        }
                        const float c = ((float) dl * dsl.x) * ws0a[j] - dsl.y * wm0a[j] +
                                        ((float) dh * dsh.x) * ws1a[j] - dsh.y * wm1a[j];
                        acc[j][r] += c;
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < DQ4_NR; ++j)
#pragma unroll
        for (int r = 0; r < T; ++r) {
            float v = acc[j][r];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[j][r] = v;
        }
#pragma unroll
    for (int j = 0; j < DQ4_NR; ++j) {
        if (lane == j) {
            const int m = m0 + j;
            if (m < p.M) {
#pragma unroll
                for (int r = 0; r < T; ++r) {
                    float v = acc[j][r];
                    if (p.epi == 1) {
                        v = __fmul_rn(v, LOGIT_SCALE);
                        v = v / LOGIT_CAP;
                        v = tanhf(v);
                        v = __fmul_rn(v, LOGIT_CAP);
                    }
                    p.Y[(size_t) r * p.ldy + m] = v;
                }
            }
        }
    }
}
template <int K, int T>
inline void launch_gemm_q4k_a(const GQ4A& p, cudaStream_t st) {
    constexpr int DQ4_NR = T <= 2 ? 4 : 2;
    if (p.T <= 0) return;
    const int rows_per_block = DQ4_WARPS * DQ4_NR;
    const int gx = (p.M + rows_per_block - 1) / rows_per_block;
    k_gemm_q4k_dp4a<K, T, DQ4_NR><<<gx, 256, 0, st>>>(p);
}
template <int K>
inline void gemm_q4k_a(const GQ4A& p, cudaStream_t st) {
    switch (p.T) {
        case 1: launch_gemm_q4k_a<K, 1>(p, st); break;
        case 2: launch_gemm_q4k_a<K, 2>(p, st); break;
        case 3: launch_gemm_q4k_a<K, 3>(p, st); break;
        case 4: launch_gemm_q4k_a<K, 4>(p, st); break;
        case 5: launch_gemm_q4k_a<K, 5>(p, st); break;
        case 6: launch_gemm_q4k_a<K, 6>(p, st); break;
        case 7: launch_gemm_q4k_a<K, 7>(p, st); break;
        case 8: launch_gemm_q4k_a<K, 8>(p, st); break;
        case 9: launch_gemm_q4k_a<K, 9>(p, st); break;
        case 10: launch_gemm_q4k_a<K, 10>(p, st); break;
        case 11: launch_gemm_q4k_a<K, 11>(p, st); break;
        case 12: launch_gemm_q4k_a<K, 12>(p, st); break;
        case 13: launch_gemm_q4k_a<K, 13>(p, st); break;
        case 14: launch_gemm_q4k_a<K, 14>(p, st); break;
        case 15: launch_gemm_q4k_a<K, 15>(p, st); break;
        case 16: launch_gemm_q4k_a<K, 16>(p, st); break;
        default: fprintf(stderr, "gemm_q4k_a: bad T %d\n", p.T); exit(1);
    }
}
inline void quant_act(const half* X, int ldx, int K, int T, int8_t* q, float2* ds, float* s32, float* u32,
                      cudaStream_t st) {
    k_quant_half_act<<<T, 256, 0, st>>>(X, ldx, K, T, q, ds, s32, u32);
}


// ------------------------------------------------------------------------------------------------ Q4_K int8 tensor-core dense GEMM
// mma.m16n8k32 s8xs8->s32 per 32-value group, scale/min correction in the f32 epilogue. Weight tiles are
// the same staged 80-byte rows as the f16 FD kernel; activations are q8 codes plus per-32-group float scale
// and sum. Column arithmetic is independent of BN/T, so R=1 and R=16 are bit-identical.
struct GQ4I {
    const uint8_t* W;      // raw GGUF Q4_K rows
    int M;
    const int8_t* Xq;      // [T][K] q8 codes
    const float* Xs;       // [T][K/32] activation scales
    const float* Xu;       // [T][K/32] activation code sums
    int T;
    float* Y; int ldy;
    int epi;
};
__device__ __forceinline__ void mma_i8(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void i8w_q4k(const uint8_t* row, int st, int gl, int tig,
                                        unsigned& alo, unsigned& ahi, float& wsc, float& wmn) {
    const int off = (gl >> 1) * 32, nib = gl & 1;
    const unsigned w0 = *reinterpret_cast<const unsigned*>(row + off + 4 * tig);
    const unsigned w1 = *reinterpret_cast<const unsigned*>(row + off + 16 + 4 * tig);
    alo = (w0 >> (4 * nib)) & 0x0F0F0F0Fu;
    ahi = (w1 >> (4 * nib)) & 0x0F0F0F0Fu;
    const int j = ((st & 1) * 4) + gl;
    const int4 mm = *reinterpret_cast<const int4*>(row + 64);
    const unsigned A = (unsigned) mm.y, B = (unsigned) mm.z, C = (unsigned) mm.w;
    const int sh = 8 * (j & 3);
    const unsigned a = (A >> sh) & 0xFF, b = (B >> sh) & 0xFF, cc = (C >> sh) & 0xFF;
    const int sc = j < 4 ? (int) (a & 63) : (int) ((cc & 0xF) | ((a >> 6) << 4));
    const int mni = j < 4 ? (int) (b & 63) : (int) ((cc >> 4) | ((b >> 6) << 4));
    const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&mm.x));
    wsc = dm.x * (float) sc;
    wmn = dm.y * (float) mni;
}
template <int BN_, int NS>
inline constexpr size_t i8q_smem() {
    constexpr int RAW = Q4BM * Q4RS;
    constexpr int ACT = BN_ * 144;
    return (size_t) NS * (RAW + ACT + 2 * BN_ * 16);
}
template <int K, int BN_, int NS = 3>
__global__ void __launch_bounds__(256) k_gemm_q4k_i8(GQ4I p) {
    constexpr int KS = 128, RS = 80, LDS = 144, NST = K / KS;
    static_assert(K % KS == 0, "q4k i8 gemm: K % 128");
    constexpr int RAW = Q4BM * RS, ACT = BN_ * LDS, SCS = BN_ * 16;
    constexpr int STAGE = RAW + ACT + 2 * SCS;
    constexpr int NT = BN_ / 8;
    constexpr long ROWB = (long) (K / 256) * 144;
    extern __shared__ __align__(16) unsigned char ism[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int n0 = blockIdx.x * BN_, cnt = min(BN_, p.T - n0);
    if (cnt <= 0) return;
    const int m0 = blockIdx.y * Q4BM;
    const uint8_t* rowq[2];
    const uint8_t* rowm = nullptr;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int r = (tid >> 2) + 64 * j;
        rowq[j] = p.W + (long) min(m0 + r, p.M - 1) * ROWB;
    }
    if (tid < Q4BM) rowm = p.W + (long) min(m0 + tid, p.M - 1) * ROWB;
    auto issue = [&](int st, int buf) {
        if (st < NST) {
            unsigned char* raw = ism + buf * STAGE;
            const int sb = st >> 1, hf = st & 1;
            const long boff = (long) sb * 144 + 16 + hf * 64 + (tid & 3) * 16;
#pragma unroll
            for (int j = 0; j < 2; ++j)
                cp16(raw + ((tid >> 2) + 64 * j) * RS + (tid & 3) * 16, rowq[j] + boff, true);
            if (tid < Q4BM) cp16(raw + tid * RS + 64, rowm + (long) sb * 144, true);
            unsigned char* act = raw + RAW;
            if (tid < BN_ * 8) {
                const int r = tid >> 3, ch = tid & 7;
                const bool ok = r < cnt;
                const int sr = ok ? (n0 + r) : 0;
                cp16(act + r * LDS + ch * 16, p.Xq + (long) sr * K + st * 128 + ch * 16, ok);
            }
            if (tid < BN_) {
                const bool ok = tid < cnt;
                const int sr = ok ? (n0 + tid) : 0;
                float* asc = reinterpret_cast<float*>(raw + RAW + ACT);
                float* asu = reinterpret_cast<float*>(asc + BN_ * 4);
                cp16(asc + tid * 4, p.Xs + (long) sr * (K / 32) + st * 4, ok);
                cp16(asu + tid * 4, p.Xu + (long) sr * (K / 32) + st * 4, ok);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[NT][4];
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[b][c] = 0.f;
    issue(0, 0);
    if (NS > 1) issue(1, 1);
#pragma unroll 1
    for (int st = 0; st < NST; ++st) {
        asm volatile("cp.async.wait_group %0;" ::"n"(NS - 2));
        __syncthreads();
        issue(st + NS - 1, (st + NS - 1) % NS);
        const unsigned char* raw = ism + (st % NS) * STAGE;
        const unsigned char* r0 = raw + (warp * 16 + gid) * RS;
        const unsigned char* r1 = r0 + 8 * RS;
        const unsigned char* act = raw + RAW;
        const float* asc = reinterpret_cast<const float*>(raw + RAW + ACT);
        const float* asu = reinterpret_cast<const float*>(raw + RAW + ACT + SCS);
#pragma unroll
        for (int gl = 0; gl < 4; ++gl) {
            unsigned alo0, ahi0, alo1, ahi1;
            float wsc0, wmn0, wsc1, wmn1;
            i8w_q4k(r0, st, gl, tig, alo0, ahi0, wsc0, wmn0);
            i8w_q4k(r1, st, gl, tig, alo1, ahi1, wsc1, wmn1);
            const unsigned a[4] = {alo0, alo1, ahi0, ahi1};
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int brow = nt * 8 + gid;
                const unsigned char* rb = act + brow * LDS + gl * 32;
                const unsigned b0 = *reinterpret_cast<const unsigned*>(rb + 4 * tig);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(rb + 16 + 4 * tig);
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                const float da0 = asc[t0 * 4 + gl], da1 = asc[t1 * 4 + gl];
                const float sq0 = asu[t0 * 4 + gl], sq1 = asu[t1 * 4 + gl];
                int iv[4] = {0, 0, 0, 0};
                mma_i8(iv, a, b0, b1);
                const float alpha00 = wsc0 * da0, alpha01 = wsc0 * da1;
                const float alpha10 = wsc1 * da0, alpha11 = wsc1 * da1;
                const float beta00 = wmn0 * da0 * sq0, beta01 = wmn0 * da1 * sq1;
                const float beta10 = wmn1 * da0 * sq0, beta11 = wmn1 * da1 * sq1;
                acc[nt][0] = __fsub_rn(__fmaf_rn((float) iv[0], alpha00, acc[nt][0]), beta00);
                acc[nt][1] = __fsub_rn(__fmaf_rn((float) iv[1], alpha01, acc[nt][1]), beta01);
                acc[nt][2] = __fsub_rn(__fmaf_rn((float) iv[2], alpha10, acc[nt][2]), beta10);
                acc[nt][3] = __fsub_rn(__fmaf_rn((float) iv[3], alpha11, acc[nt][3]), beta11);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int m = m0 + warp * 16 + gid + hf * 8;
            if (m >= p.M) continue;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tl = nt * 8 + tig * 2 + c;
                if (tl >= cnt) continue;
                float v = acc[nt][2 * hf + c];
                if (p.epi == 1) {
                    v = __fmul_rn(v, LOGIT_SCALE);
                    v = v / LOGIT_CAP;
                    v = tanhf(v);
                    v = __fmul_rn(v, LOGIT_CAP);
                }
                p.Y[(size_t) (n0 + tl) * p.ldy + m] = v;
            }
        }
    }
}
template <int K, int BN_>
inline void launch_gemm_q4k_i8(const GQ4I& p, cudaStream_t st) {
    constexpr int NS = 3;
    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(k_gemm_q4k_i8<K, BN_, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) i8q_smem<BN_, NS>());
        init = true;
    }
    const int gx = (p.T + BN_ - 1) / BN_;
    const int gy = (p.M + Q4BM - 1) / Q4BM;
    k_gemm_q4k_i8<K, BN_, NS><<<dim3(gx, gy), 256, i8q_smem<BN_, NS>(), st>>>(p);
}
template <int K>
inline void gemm_q4k_i8(const GQ4I& p, int bn, cudaStream_t st) {
    if (bn <= 8) launch_gemm_q4k_i8<K, 8>(p, st);
    else launch_gemm_q4k_i8<K, 16>(p, st);
}

// ------------------------------------------------------------------------------------------------ KV commit
struct KVCommitP {
    const half* Ks; const half* Vs;   // [NL][NKV][stage_stride][HD]
    half* Kg; half* Vg;               // [NGLB][NKV][ctx_cap][HD]
    half* Kl; half* Vl;               // [NLOC][NKV][WIN][HD]
    int stage_stride;
    int ctx_cap;
    int pos0;
    int kept;
};
__global__ void __launch_bounds__(128) k_kv_commit(KVCommitP p) {
    const int row = blockIdx.x, il = blockIdx.y, kv = blockIdx.z, d = threadIdx.x;
    if (row >= p.kept || d >= HD) return;
    const size_t src = (((size_t) il * NKV + kv) * p.stage_stride + row) * HD + d;
    const int pos = p.pos0 + row;
    if (is_local_layer(il)) {
        const int li = local_idx(il), slot = pos % WIN;
        const size_t dst = (((size_t) li * NKV + kv) * WIN + slot) * HD + d;
        p.Kl[dst] = p.Ks[src]; p.Vl[dst] = p.Vs[src];
    } else {
        const int gi = global_idx(il), slot = pos;
        const size_t dst = (((size_t) gi * NKV + kv) * p.ctx_cap + slot) * HD + d;
        p.Kg[dst] = p.Ks[src]; p.Vg[dst] = p.Vs[src];
    }
}

} // namespace muse
