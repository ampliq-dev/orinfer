// q4_pf_int8.cuh — opt-in int8×int8 tensor-core prefill GEMMs (--prefill-int8), sm_87.
// Weights stay in their model planes (Q8_0 codes/scales; experts Q4_K/Q5_K/Q6_K raw bytes); activations are
// quantized per 32-value group to int8 with per-group scales; mma.sync m16n8k32 s8×s8→s32 computes each k32
// group and the epilogue applies the per-group scale (and min/zero-point correction for Q4/Q5_K).
// The default path is untouched; this path is approximate and behind Q4_PREFILL_INT8 / --prefill-int8.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace qw { namespace pfg {

inline bool pf_int8_enabled() {
    static const bool on = [] { const char* e = getenv("Q4_PREFILL_INT8"); return e && e[0] == '1'; }();
    return on;
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(a), "l"(src));
}
__device__ __forceinline__ void mma_i8(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float i8_warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float i8_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// per-row, per-32-group symmetric int8 quantization of a f16 activation matrix [rows][ldx] -> codes [rows][K] +
// float scales and float sums of codes [rows][K/32] (warp per group; one block per row).
__global__ void __launch_bounds__(256) k_i8_quant(const half* __restrict__ X, int ldx, int K, int8_t* __restrict__ codes,
                                                 float* __restrict__ scales, float* __restrict__ sums) {
    const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int G = K / 32;
    const half* xr = X + (size_t) row * ldx;
    int8_t* qr = codes + (size_t) row * K;
    for (int g = warp; g < G; g += 8) {
        const float v = __half2float(xr[(size_t) g * 32 + lane]);
        const float amax = i8_warp_max(fabsf(v));
        const float d = amax / 127.f;
        int q = 0;
        if (amax != 0.f) {
            int qi = (int) roundf(__fdiv_rn(v, d));
            q = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        }
        qr[(size_t) g * 32 + lane] = (int8_t) q;
        const float s = i8_warp_sum((float) q);
        if (lane == 0) {
            scales[(size_t) row * G + g] = d;
            sums[(size_t) row * G + g] = s;
        }
    }
}

struct I8Scratch {
    int8_t* codes = nullptr; float* scales = nullptr; float* sums = nullptr;
    size_t cap_vals = 0, cap_groups = 0;
};
inline I8Scratch& i8_scratch() { static I8Scratch s; return s; }
inline bool i8_ensure(size_t vals, size_t groups) {
    I8Scratch& s = i8_scratch();
    if (vals > s.cap_vals) {
        const size_t nv = vals > (size_t) 4096 * 8192 ? vals : (size_t) 4096 * 8192;
        size_t ng = groups > nv / 32 ? groups : nv / 32;
        CK(cudaMalloc(&s.codes, nv));
        CK(cudaMalloc(&s.scales, ng * sizeof(float)));
        CK(cudaMalloc(&s.sums, ng * sizeof(float)));
        s.cap_vals = nv; s.cap_groups = ng;
    }
    return groups <= s.cap_groups;
}

struct I8P {
    const int8_t* wc; const half* ws;      // weight codes [M][K], scales [M][K/32]
    const int8_t* xc; const float* xs;     // activation codes [T][K], scales [T][K/32]
    int M, T, ldy; float* Y;
};

// Dense int8 GEMM: block 128 rows x 128 tokens, 8 warps as 4x2 (warp 32 rows x 64 tokens), k-stage 128 values
// (4 k32 groups), cp.async double buffering of int8 codes and activation scales.
template <int K>
__global__ void __launch_bounds__(256, 2) k_gemm_i8(I8P p) {
    constexpr int BM_ = 128, BN_ = 64, BK = 128, LDS = 144, NST = K / BK;
    static_assert(K % BK == 0, "int8 GEMM K % 128");
    constexpr int NW = 8, GT = 256, WARPS_M = 4, WARPS_N = 2, MT = 2, NT = 4;
    constexpr int RPASS = GT / 8, WPT = BM_ / RPASS, BPT = BN_ / RPASS;
    constexpr int ASZ = BM_ * LDS, BSZ = BN_ * LDS, ASCSZ = BN_ * 4 * (int) sizeof(float);
    constexpr int STAGE_BYTES = ASZ + BSZ + ASCSZ;
    extern __shared__ __align__(16) unsigned char ism[];
    unsigned char* As = ism;                                         // [2][BM][LDS]
    unsigned char* Bs = ism + 2 * ASZ;                               // [2][BN][LDS]
    float* ASC = reinterpret_cast<float*>(ism + 2 * ASZ + 2 * BSZ);  // [2][BN][4]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M, gid = lane >> 2, tig = lane & 3;
    const int n0 = blockIdx.x * BN_, m0 = blockIdx.y * BM_;
    const int cnt = min(BN_, p.T - n0);
    const int G = K / 32;
    auto issue = [&](int st, int buf) {
        unsigned char* Asb = As + (size_t) buf * ASZ;
        unsigned char* Bsb = Bs + (size_t) buf * BSZ;
        float* ascb = ASC + (size_t) buf * BN_ * 4;
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int id = tid + GT * j, r = id >> 3, ch = id & 7;
            const long m = min(m0 + r, p.M - 1);
            cp_async16(Asb + r * LDS + ch * 16, p.wc + m * K + st * BK + ch * 16, true);
        }
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            const int id = tid + GT * j, r = id >> 3, ch = id & 7;
            const bool ok = r < cnt;
            const long t = ok ? n0 + r : n0;
            cp_async16(Bsb + r * LDS + ch * 16, p.xc + t * K + st * BK + ch * 16, ok);
        }
        if (tid < BN_) {
            const bool ok = tid < cnt;
            const long t = ok ? n0 + tid : n0;
            cp_async16(ascb + tid * 4, p.xs + t * G + st * 4, ok);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    issue(0, 0);
    if (NST > 1) issue(1, 1);
#pragma unroll 1
    for (int st = 0; st < NST; ++st) {
        if (st + 1 < NST) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int buf = st & 1;
        const unsigned char* Asb = As + (size_t) buf * ASZ;
        const unsigned char* Bsb = Bs + (size_t) buf * BSZ;
        const float* ascb = ASC + (size_t) buf * BN_ * 4;
#pragma unroll 1
        for (int gl = 0; gl < 4; ++gl) {
            const int gg = st * 4 + gl;
            unsigned a[MT][4];
            float dw[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int rbase = wm * MT * 16 + mt * 16 + gid;
                const unsigned char* r0 = Asb + rbase * LDS + gl * 32;
                const unsigned char* r1 = r0 + 8 * LDS;
                a[mt][0] = *reinterpret_cast<const unsigned*>(r0 + 4 * tig);
                a[mt][1] = *reinterpret_cast<const unsigned*>(r1 + 4 * tig);
                a[mt][2] = *reinterpret_cast<const unsigned*>(r0 + 16 + 4 * tig);
                a[mt][3] = *reinterpret_cast<const unsigned*>(r1 + 16 + 4 * tig);
                const int mrow0 = m0 + wm * MT * 16 + mt * 16 + gid;
                const int mrow1 = mrow0 + 8;
                dw[mt][0] = __half2float(__ldg(p.ws + (long) min(mrow0, p.M - 1) * G + gg));
                dw[mt][1] = __half2float(__ldg(p.ws + (long) min(mrow1, p.M - 1) * G + gg));
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int brow = wn * NT * 8 + nt * 8 + gid;
                const unsigned char* rb = Bsb + brow * LDS + gl * 32;
                const unsigned b0 = *reinterpret_cast<const unsigned*>(rb + 4 * tig);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(rb + 16 + 4 * tig);
                const int tloc = wn * NT * 8 + nt * 8 + 2 * tig;
                const float da0 = ascb[tloc * 4 + gl], da1 = ascb[(tloc + 1) * 4 + gl];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int iv[4] = {0, 0, 0, 0};
                    mma_i8(iv, a[mt], b0, b1);
                    acc[mt][nt][0] = __fmaf_rn((float) iv[0], dw[mt][0] * da0, acc[mt][nt][0]);
                    acc[mt][nt][1] = __fmaf_rn((float) iv[1], dw[mt][0] * da1, acc[mt][nt][1]);
                    acc[mt][nt][2] = __fmaf_rn((float) iv[2], dw[mt][1] * da0, acc[mt][nt][2]);
                    acc[mt][nt][3] = __fmaf_rn((float) iv[3], dw[mt][1] * da1, acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
        if (st + 2 < NST) issue(st + 2, buf);
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int m0r = m0 + wm * MT * 16 + mt * 16 + gid;
            const int n0r = n0 + wn * NT * 8 + nt * 8 + 2 * tig;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int m = m0r + hf * 8;
                if (m >= p.M) continue;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0r + c;
                    if (n >= p.T) continue;
                    p.Y[(size_t) n * p.ldy + m] = acc[mt][nt][2 * hf + c];
                }
            }
        }
}

template <int K>
void i8_dense_launch(const I8P& p, cudaStream_t s) {
    static bool attr = false;
    if (!attr) {
        constexpr int ASZ = 128 * 144, BSZ = 64 * 144, ASCSZ = 64 * 4 * 4;
        CK(cudaFuncSetAttribute(k_gemm_i8<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * (ASZ + BSZ + ASCSZ)));
        attr = true;
    }
    const dim3 grid((p.T + 63) / 64, (p.M + 127) / 128);
    constexpr int smem = 2 * (128 * 144 + 64 * 144 + 64 * 4 * 4);
    k_gemm_i8<K><<<grid, 256, smem, s>>>(p);
    CK(cudaGetLastError());
}

inline bool dense_int8_try(const WQ& w, int K, const half* X, int ldx, int T, float* Y, int ldy, int epi, cudaStream_t s) {
    if (!pf_int8_enabled() || w.fmt != F_Q8_0 || epi != EPI_F32 || T < 1 || w.rows <= 0 || X == nullptr) return false;
    const int G = K / 32;
    if (!i8_ensure((size_t) T * K, (size_t) T * G)) return false;
    I8Scratch& sc = i8_scratch();
    k_i8_quant<<<T, 256, 0, s>>>(X, ldx, K, sc.codes, sc.scales, sc.sums);
    CK(cudaGetLastError());
    I8P p{};
    p.wc = (const int8_t*) w.p[0]; p.ws = (const half*) w.p[1];
    p.xc = sc.codes; p.xs = sc.scales;
    p.M = w.rows; p.T = T; p.Y = Y; p.ldy = ldy;
    switch (K) {
        case E: i8_dense_launch<E>(p, s); break;
        case GDN_VD: i8_dense_launch<GDN_VD>(p, s); break;
        case FF: i8_dense_launch<FF>(p, s); break;
        case HCD: i8_dense_launch<HCD>(p, s); break;
        case HC_LR: i8_dense_launch<HC_LR>(p, s); break;
        default: return false;
    }
    return true;
}


// ----------------------------------------------------------------------------------------------- int8 experts
// Raw weight planes are staged with cp.async (same layouts as fdq), activations are the per-32-group quantized
// codes/scales/sums; mma.sync m16n8k32 with per-group epilogue (Q4_K/Q5_K: scale + min correction using sum_q;
// Q6_K: two half16 products with separate scales). Bit-approximate opt-in only.
template <int FMT> __host__ __device__ constexpr int i8e_rs() { return FMT == F_Q4_K ? 80 : FMT == F_Q5_K ? 96 : 128; }
template <int FMT, int BN_> __host__ __device__ constexpr int i8e_ns() { return BN_ == 64 ? 2 : 3; }
template <int FMT, int BN_, int NS> constexpr size_t i8e_smem() {
    return (size_t) NS * (128 * i8e_rs<FMT>() + BN_ * 144 + BN_ * 16 + BN_ * 16);
}
template <int FMT>
__device__ __forceinline__ void i8w_row(const uint8_t* row, int st, int gl, int tig,
                                        unsigned& alo, unsigned& ahi, float& dlo, float& dhi, float& mn) {
    if constexpr (FMT == F_Q4_K) {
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
        dlo = dhi = dm.x * (float) sc;
        mn = dm.y * (float) mni;
    } else if constexpr (FMT == F_Q5_K) {
        const unsigned w = *reinterpret_cast<const unsigned*>(row + gl * 16 + 4 * tig);
        unsigned lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
        const unsigned qh = *reinterpret_cast<const unsigned*>(row + 64 + gl * 4);
        const unsigned lb = (qh >> (4 * tig)) & 0xFu, hb = (qh >> (16 + 4 * tig)) & 0xFu;
        auto spread = [](unsigned x) {
            return ((x & 1u) << 4) | ((x & 2u) << 11) | ((x & 4u) << 18) | ((x & 8u) << 25);
        };
        alo = lo | spread(lb); ahi = hi | spread(hb);
        const int j = ((st & 1) * 4) + gl;
        const int4 mm = *reinterpret_cast<const int4*>(row + 80);
        const unsigned A = (unsigned) mm.y, B = (unsigned) mm.z, C = (unsigned) mm.w;
        const int sh = 8 * (j & 3);
        const unsigned a = (A >> sh) & 0xFF, b = (B >> sh) & 0xFF, cc = (C >> sh) & 0xFF;
        const int sc = j < 4 ? (int) (a & 63) : (int) ((cc & 0xF) | ((a >> 6) << 4));
        const int mni = j < 4 ? (int) (b & 63) : (int) ((cc >> 4) | ((b >> 6) << 4));
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&mm.x));
        dlo = dhi = dm.x * (float) sc;
        mn = dm.y * (float) mni;
    } else {
        const unsigned w = *reinterpret_cast<const unsigned*>(row + gl * 16 + 4 * tig);
        const unsigned lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
        const uint2 hw = *reinterpret_cast<const uint2*>(row + 64 + gl * 8);
        const unsigned hl = (hw.x >> (2 * tig)) & 0x03030303u, hh = (hw.y >> (2 * tig)) & 0x03030303u;
        alo = __vsub4(lo | (hl << 4), 0x20202020u);
        ahi = __vsub4(hi | (hh << 4), 0x20202020u);
        const int idx = ((st & 1) * 4) + gl;
        const unsigned short sc16 = *reinterpret_cast<const unsigned short*>(row + 96 + idx * 2);
        const int sc0 = (int8_t) (sc16 & 0xFF), sc1 = (int8_t) ((sc16 >> 8) & 0xFF);
        const half dh = *reinterpret_cast<const half*>(row + 112 + ((st >> 1) & 1) * 2);
        const float d = __half2float(dh);
        dlo = d * (float) sc0; dhi = d * (float) sc1; mn = 0.f;
    }
}
template <int FMT, int K, int BN_, int NS>
__global__ void __launch_bounds__(256, 2) k_gemm_i8e(GemmP p) {
    constexpr int KS = 128, NST = K / KS, NT = BN_ / 8, LDS = 144;
    constexpr int RS = i8e_rs<FMT>(), RAW = 128 * RS, ACT = BN_ * LDS, SCS = BN_ * 16;
    constexpr int STAGE = RAW + ACT + 2 * SCS;
    extern __shared__ __align__(16) unsigned char esm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    long wrow0 = p.row0; int n0, cnt, outp0;
    if (p.jobs) {
        if ((int) blockIdx.x >= *p.njobs) return;
        const int4 j = p.jobs[blockIdx.x];
        wrow0 += (long) j.x * p.rows_per_exp; n0 = j.y; cnt = j.z; outp0 = j.y;
    } else {
        n0 = blockIdx.x * BN_; cnt = min(BN_, p.nrows - n0); outp0 = n0;
    }
    const int m0 = blockIdx.y * 128;
    const int G = K / 32;
    const int nact = (cnt + 15) >> 4;
    // activation staging pointers (codes 128 B + scales 16 B + sums 16 B per row per stage)
    const uint8_t* aptr[2] = {nullptr, nullptr};
    const int ar0 = tid >> 3, ac0 = tid & 7;
    int asrc0 = (ar0 < cnt) ? (p.gather ? p.gather[n0 + ar0] : n0 + ar0) : (p.gather ? p.gather[n0] : n0);
    if (ar0 < BN_) aptr[0] = (const uint8_t*) p.xq + (long) asrc0 * K;
    const int ar1 = ar0 + 32;
    int asrc1 = (ar1 < cnt) ? (p.gather ? p.gather[n0 + ar1] : n0 + ar1) : (p.gather ? p.gather[n0] : n0);
    if (ar1 < BN_) aptr[1] = (const uint8_t*) p.xq + (long) asrc1 * K;
    auto issue = [&](int st, int buf) {
        if (st < NST) {
            unsigned char* raw = esm + (size_t) buf * STAGE;
            // raw weight staging (same as fdq)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int id = tid + 256 * j, r = id >> 2, ch = id & 3;
                bool up = false; const long wr = wrow0 + tile_row(p, m0, r, up);
                const Planes& pl = up ? p.u : p.w;
                cp_async16(raw + r * RS + ch * 16, (const uint8_t*) pl.p0 + wr * (K / 2) + st * 64 + ch * 16, true);
            }
            if constexpr (FMT == F_Q4_K) {
                if (tid < 128) {
                    bool up = false; const long wr = wrow0 + tile_row(p, m0, tid, up);
                    const Planes& pl = up ? p.u : p.w;
                    cp_async16(raw + tid * RS + 64, (const uint8_t*) pl.p1 + wr * (K / 256) * 16 + (st >> 1) * 16, true);
                }
            } else if constexpr (FMT == F_Q5_K) {
                if (tid < 128) {
                    bool up = false; const long wr = wrow0 + tile_row(p, m0, tid, up);
                    const Planes& pl = up ? p.u : p.w;
                    cp_async16(raw + tid * RS + 64, (const uint8_t*) pl.p1 + wr * (K / 32) * 4 + st * 16, true);
                    cp_async16(raw + tid * RS + 80, (const uint8_t*) pl.p2 + wr * (K / 256) * 16 + (st >> 1) * 16, true);
                }
            } else {
                {
                    const int r = tid >> 1, cc = tid & 1;
                    bool up = false; const long wr = wrow0 + tile_row(p, m0, r, up);
                    const Planes& pl = up ? p.u : p.w;
                    cp_async16(raw + r * RS + 64 + cc * 16, (const uint8_t*) pl.p1 + wr * (K / 4) + st * 32 + cc * 16, true);
                }
                if (tid < 128) {
                    bool up = false; const long wr = wrow0 + tile_row(p, m0, tid, up);
                    const Planes& pl = up ? p.u : p.w;
                    cp_async16(raw + tid * RS + 96, (const uint8_t*) pl.p2 + wr * (K / 16) + (st >> 1) * 16, true);
                    cp_async4(raw + tid * RS + 112, (const uint8_t*) pl.p3 + wr * (K / 256) * 2 + (((st >> 1) & ~1) * 2));
                }
            }
            unsigned char* act = raw + RAW;
            float* asc = reinterpret_cast<float*>(raw + RAW + ACT);
            float* asu = reinterpret_cast<float*>(raw + RAW + ACT + SCS);
            // codes: 8 chunks of 16 B per token row; 256 threads cover 32 rows per pass
#pragma unroll
            for (int j = 0; j < (BN_ + 31) / 32; ++j) {
                const int r = ar0 + 32 * j;
                if (r < BN_) {
                    const uint8_t* ap = j == 0 ? aptr[0] : aptr[1];
                    const bool ok = r < cnt;
                    cp_async16(act + r * LDS + ac0 * 16, ap + st * 128 + ac0 * 16, ok);
                }
            }
            if (tid < BN_) {
                const bool ok = tid < cnt;
                const int src = ok ? (p.gather ? p.gather[n0 + tid] : n0 + tid) : (p.gather ? p.gather[n0] : n0);
                cp_async16(asc + tid * 4, p.xqs + (long) src * G + st * 4, ok);
                cp_async16(asu + tid * 4, p.xqsum + (long) src * G + st * 4, ok);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[NT][4];
#pragma unroll
    for (int a = 0; a < NT; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][c] = 0.f;
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) issue(s, s);
#pragma unroll 1
    for (int st = 0; st < NST; ++st) {
        asm volatile("cp.async.wait_group %0;" ::"n"(NS - 2));
        __syncthreads();
        issue(st + NS - 1, (st + NS - 1) % NS);
        const unsigned char* raw = esm + (size_t) (st % NS) * STAGE;
        const unsigned char* r0 = raw + (warp * 16 + gid) * RS;
        const unsigned char* r1 = r0 + 8 * RS;
        const unsigned char* act = raw + RAW;
        const float* asc = reinterpret_cast<const float*>(raw + RAW + ACT);
        const float* asu = reinterpret_cast<const float*>(raw + RAW + ACT + SCS);
#pragma unroll 1
        for (int gl = 0; gl < 4; ++gl) {
            unsigned alo0, ahi0, alo1, ahi1;
            float dlo0, dhi0, mn0, dlo1, dhi1, mn1;
            i8w_row<FMT>(r0, st, gl, tig, alo0, ahi0, dlo0, dhi0, mn0);
            i8w_row<FMT>(r1, st, gl, tig, alo1, ahi1, dlo1, dhi1, mn1);
            unsigned a[4];
            if constexpr (FMT == F_Q6_K) {
                a[0] = alo0; a[1] = alo1; a[2] = ahi0; a[3] = ahi1;
            } else {
                a[0] = alo0; a[1] = alo1; a[2] = ahi0; a[3] = ahi1;
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int brow = nt * 8 + gid;
                const unsigned char* rb = act + brow * LDS + gl * 32;
                const unsigned b0 = *reinterpret_cast<const unsigned*>(rb + 4 * tig);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(rb + 16 + 4 * tig);
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                const float da0 = asc[t0 * 4 + gl], da1 = asc[t1 * 4 + gl];
                const float sq0 = asu[t0 * 4 + gl], sq1 = asu[t1 * 4 + gl];
                if constexpr (FMT == F_Q6_K) {
                    int ivl[4] = {0, 0, 0, 0}, ivh[4] = {0, 0, 0, 0};
                    unsigned al[4] = {a[0], a[1], 0u, 0u}, ah[4] = {0u, 0u, a[2], a[3]};
                    mma_i8(ivl, al, b0, b1);
                    mma_i8(ivh, ah, b0, b1);
                    acc[nt][0] = __fmaf_rn((float) ivl[0], dlo0 * da0, acc[nt][0]);
                    acc[nt][0] = __fmaf_rn((float) ivh[0], dhi0 * da0, acc[nt][0]);
                    acc[nt][1] = __fmaf_rn((float) ivl[1], dlo0 * da1, acc[nt][1]);
                    acc[nt][1] = __fmaf_rn((float) ivh[1], dhi0 * da1, acc[nt][1]);
                    acc[nt][2] = __fmaf_rn((float) ivl[2], dlo1 * da0, acc[nt][2]);
                    acc[nt][2] = __fmaf_rn((float) ivh[2], dhi1 * da0, acc[nt][2]);
                    acc[nt][3] = __fmaf_rn((float) ivl[3], dlo1 * da1, acc[nt][3]);
                    acc[nt][3] = __fmaf_rn((float) ivh[3], dhi1 * da1, acc[nt][3]);
                } else {
                    int iv[4] = {0, 0, 0, 0};
                    mma_i8(iv, a, b0, b1);
                    const float alpha00 = dlo0 * da0, alpha01 = dlo0 * da1;
                    const float alpha10 = dlo1 * da0, alpha11 = dlo1 * da1;
                    const float beta00 = mn0 * da0 * sq0, beta01 = mn0 * da1 * sq1;
                    const float beta10 = mn1 * da0 * sq0, beta11 = mn1 * da1 * sq1;
                    acc[nt][0] = __fsub_rn(__fmaf_rn((float) iv[0], alpha00, acc[nt][0]), beta00);
                    acc[nt][1] = __fsub_rn(__fmaf_rn((float) iv[1], alpha01, acc[nt][1]), beta01);
                    acc[nt][2] = __fsub_rn(__fmaf_rn((float) iv[2], alpha10, acc[nt][2]), beta10);
                    acc[nt][3] = __fsub_rn(__fmaf_rn((float) iv[3], alpha11, acc[nt][3]), beta11);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if ((nt >> 1) >= nact) continue;
        epi_quad(p, m0, warp * 16 + gid, nt * 8 + tig * 2, cnt, outp0, acc[nt]);
    }
}
template <int FMT, int K, int BN_>
void i8e_attr() {
    constexpr int NS = i8e_ns<FMT, BN_>();
    CK(cudaFuncSetAttribute(k_gemm_i8e<FMT, K, BN_, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) i8e_smem<FMT, BN_, NS>()));
}
template <int FMT, int K, int BN_>
void i8e_launch(const GemmP& g, int gx, cudaStream_t s) {
    constexpr int NS = i8e_ns<FMT, BN_>();
    i8e_attr<FMT, K, BN_>();
    dim3 grid(gx, (g.M + 127) / 128);
    k_gemm_i8e<FMT, K, BN_, NS><<<grid, 256, i8e_smem<FMT, BN_, NS>(), s>>>(g);
    CK(cudaGetLastError());
}
inline bool pf_int8_fmt(int fmt) { return fmt == F_Q4_K || fmt == F_Q5_K || fmt == F_Q6_K; }
inline bool pf_int8_prepare(const half* X, int ldx, int rows, int K, cudaStream_t s,
                            const int8_t** q, const float** qs, const float** qsum) {
    if (!pf_int8_enabled() || rows <= 0 || X == nullptr) return false;
    const int G = K / 32;
    if (!i8_ensure((size_t) rows * K, (size_t) rows * G)) return false;
    I8Scratch& sc = i8_scratch();
    k_i8_quant<<<rows, 256, 0, s>>>(X, ldx, K, sc.codes, sc.scales, sc.sums);
    CK(cudaGetLastError());
    *q = sc.codes; *qs = sc.scales; *qsum = sc.sums;
    return true;
}
inline bool int8_exp_try(int K, int fmt, const GemmP& g, int gx, int bn, cudaStream_t s) {
    if (!pf_int8_enabled() || !pf_int8_fmt(fmt) || !g.jobs || !g.xq || bn < 16) return false;
    if (g.epi != EPI_SWIGLU && g.epi != EPI_F32) return false;
    if (K == E) {
        if (bn == 16) {
            if (fmt == F_Q4_K) { i8e_launch<F_Q4_K, E, 16>(g, gx, s); return true; }
            if (fmt == F_Q5_K) { i8e_launch<F_Q5_K, E, 16>(g, gx, s); return true; }
            if (fmt == F_Q6_K) { i8e_launch<F_Q6_K, E, 16>(g, gx, s); return true; }
        } else if (bn == 32) {
            if (fmt == F_Q4_K) { i8e_launch<F_Q4_K, E, 32>(g, gx, s); return true; }
            if (fmt == F_Q5_K) { i8e_launch<F_Q5_K, E, 32>(g, gx, s); return true; }
            if (fmt == F_Q6_K) { i8e_launch<F_Q6_K, E, 32>(g, gx, s); return true; }
        } else if (bn == 64) {
            if (fmt == F_Q4_K) { i8e_launch<F_Q4_K, E, 64>(g, gx, s); return true; }
            if (fmt == F_Q5_K) { i8e_launch<F_Q5_K, E, 64>(g, gx, s); return true; }
            if (fmt == F_Q6_K) { i8e_launch<F_Q6_K, E, 64>(g, gx, s); return true; }
        }
    } else if (K == FF) {
        if (bn == 16) {
            if (fmt == F_Q4_K) { i8e_launch<F_Q4_K, FF, 16>(g, gx, s); return true; }
            if (fmt == F_Q5_K) { i8e_launch<F_Q5_K, FF, 16>(g, gx, s); return true; }
            if (fmt == F_Q6_K) { i8e_launch<F_Q6_K, FF, 16>(g, gx, s); return true; }
        } else if (bn == 32) {
            if (fmt == F_Q4_K) { i8e_launch<F_Q4_K, FF, 32>(g, gx, s); return true; }
            if (fmt == F_Q5_K) { i8e_launch<F_Q5_K, FF, 32>(g, gx, s); return true; }
            if (fmt == F_Q6_K) { i8e_launch<F_Q6_K, FF, 32>(g, gx, s); return true; }
        } else if (bn == 64) {
            if (fmt == F_Q4_K) { i8e_launch<F_Q4_K, FF, 64>(g, gx, s); return true; }
            if (fmt == F_Q5_K) { i8e_launch<F_Q5_K, FF, 64>(g, gx, s); return true; }
            if (fmt == F_Q6_K) { i8e_launch<F_Q6_K, FF, 64>(g, gx, s); return true; }
        }
    }
    return false;
}
} } // namespace qw::pfg
