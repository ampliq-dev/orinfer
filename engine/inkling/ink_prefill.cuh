// ink_prefill.cuh — multi-token (chunk) path for Inkling-2-Mini on sm_87.
//
// Weight GEMMs run on the f16 tensor cores (mma.m16n8k16, f32 accumulate): each block dequantizes a
// 128-row x 64-k tile of GGUF blocks (Q8_0 / Q4_K / Q5_0, bit-exact codes, f16 products) into shared
// memory and multiplies it by an f16 activation tile of 64 tokens. Activations are f16 (no q8_1).
// Experts: tokens are grouped per expert on the device (deterministic order), the grouped GEMMs gather
// their activation rows; gate_up applies SiTU in the epilogue, down writes per-(token, slot) rows that a
// combine kernel sums in fixed slot order.
// Per-token glue runs one 768-thread block per token (helpers from ink_kernels.cuh). Short convolutions read
// earlier tokens of the chunk from the raw-input buffers and older ones from the conv ring; the ring is
// updated (last 3 positions) by k_ring after every reader of that part has run.
#pragma once
#include "ink_kernels.cuh"

namespace ink {
namespace pf {

constexpr int BM = 128, BN = 64, BK = 64, LDS = BK + 8;  // smem row stride in halves (144 B: ldmatrix conflict-free)
constexpr int GT_ = 256;                                 // GEMM threads (8 warps)
// token-tile width of a GEMM launch (template BN_ of k_gemm: 16, 32, 64 or 128); BN above is the default
constexpr size_t gemm_smem(int bn) { return 2 * (BM + bn) * LDS * sizeof(half); }
constexpr size_t GEMM_SMEM = gemm_smem(BN);
enum { FMT_Q8 = F_Q8_0, FMT_Q4K = F_Q4_K, FMT_Q50 = F_Q5_0 };  // GEMM formats are the device formats (ink_model.h Fmt)
enum { EPI_F32 = 0, EPI_SITU = 1, EPI_SOFTCAP = 2 };

struct GemmP {
    const void *p0, *p1, *p2, *p3;  // weight planes (Q8: codes, scales | Q4K: qs, meta | Q5: qs, qh, d | others: mv.cuh)
    const float* es;           // grouped: per-expert output scale or nullptr
    long row0;                 // first weight row of this GEMM (row offset into the planes)
    int M;                     // rows computed
    const half* X; int ldx;    // activation rows [n][K]
    const int* gather;         // row index per n (grouped gate_up) or nullptr
    int T;                     // dense: number of activation rows
    float* Y; int ldy;         // f32 out [n][m] (EPI_F32 / EPI_SOFTCAP)
    half* act;                 // EPI_SITU out [p][FF]
    const int4* jobs; const int* njobs; int rows_per_exp;  // grouped: job = {expert, p0, count, -}
    int epi;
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

// ---- f16 dequantization without int -> float conversions (I2F runs at 1/8 of the FP32 rate on sm_87; it was the
// limiter of the weight-tile dequant). Exact integer codes are built as f16 bit patterns (0x6400 | byte = 1024 + byte)
// and scaled with one f16 multiply: for scale and code exact in f16, HMUL2 rounds the exact product once, which is
// bit-identical to the f32 product (exact) rounded to f16 that the generic path does.
__device__ __forceinline__ unsigned h2u(half2 h) { return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ half2 u2h(unsigned u) { return *reinterpret_cast<half2*>(&u); }
// unsigned bytes of u -> f16 pairs (1024 + byte0, 1024 + byte1), (1024 + byte2, 1024 + byte3), minus off, times d
__device__ __forceinline__ void u8x4_h(unsigned u, half2 off, half2 d, unsigned& o0, unsigned& o1) {
    o0 = h2u(__hmul2(__hsub2(u2h(__byte_perm(u, 0x64646464u, 0x4140)), off), d));
    o1 = h2u(__hmul2(__hsub2(u2h(__byte_perm(u, 0x64646464u, 0x4342)), off), d));
}
// signed bytes (int8 codes) of v times d
__device__ __forceinline__ void s8x4_h(unsigned v, half2 d, unsigned& o0, unsigned& o1) {
    u8x4_h(v ^ 0x80808080u, __float2half2_rn(1152.f), d, o0, o1);
}
// NVFP4: a half-word of 4 codes (sign bit 3 of each nibble) -> f16 of the doubled E2M1 values {0,1,2,3,4,6,8,12}
// (low byte always 0; high byte from a prmt table) with the sign from a sign-replicating prmt, times s
__device__ __forceinline__ void fp4x4_h(unsigned sel, half2 s, unsigned& o0, unsigned& o1) {
    const unsigned mag = __byte_perm(0x42403C00u, 0x4A484644u, sel);                 // selector masked to 3 bits
    const unsigned sg = (mv::prmt(0x80808080u, 0x80808080u, sel) << 1) & 0x80808080u;  // 0xFF for negative -> bit 7
    const unsigned hb = mag | sg;
    o0 = h2u(__hmul2(u2h(__byte_perm(hb, 0u, 0x1404)), s));
    o1 = h2u(__hmul2(u2h(__byte_perm(hb, 0u, 0x3424)), s));
}

#define PF_LUT_NL mv::pk4(-127, -104, -83, -65), mv::pk4(-49, -35, -22, -10), mv::pk4(1, 13, 25, 38), mv::pk4(53, 69, 89, 113)

// raw weight data one thread stages for its (row, 32-value half) of a k-tile
struct WRaw { int4 a, b; int4 m; unsigned h; half d; };

template <int FMT, int K>
__device__ __forceinline__ void w_load(const GemmP& p, long row, int kt, int part, WRaw& r) {
    if (FMT == FMT_Q8) {
        const int4* c = reinterpret_cast<const int4*>((const int8_t*) p.p0 + row * K + kt * 64 + part * 32);
        r.a = __ldg(c); r.b = __ldg(c + 1);
        r.d = __ldg((const half*) p.p1 + row * (K / 32) + kt * 2 + part);
    } else if (FMT == FMT_Q4K) {
        const int sb = kt >> 2, g = kt & 3;
        const int4* q = reinterpret_cast<const int4*>((const uint8_t*) p.p0 + row * (K / 2) + sb * 128 + g * 32);
        r.a = __ldg(q); r.b = __ldg(q + 1);
        r.m = __ldg(reinterpret_cast<const int4*>((const uint8_t*) p.p1 + (row * (K / 256) + sb) * 16));
    } else {
        const long b = row * (K / 32) + kt * 2 + part;
        r.a = __ldg(reinterpret_cast<const int4*>((const uint8_t*) p.p0 + b * 16));
        r.h = __ldg((const unsigned*) p.p1 + b);
        r.d = __ldg((const half*) p.p2 + b);
    }
}

// dequantize the staged data into 32 halves at dst (16 B aligned)
template <int FMT>
__device__ __forceinline__ void w_store(const WRaw& r, int kt, int part, half* dst) {
    unsigned o[16];
    if (FMT == FMT_Q8) {
        const half2 d = __half2half2(r.d);
        const unsigned w[8] = {(unsigned) r.a.x, (unsigned) r.a.y, (unsigned) r.a.z, (unsigned) r.a.w,
                               (unsigned) r.b.x, (unsigned) r.b.y, (unsigned) r.b.z, (unsigned) r.b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) s8x4_h(w[i], d, o[2 * i], o[2 * i + 1]);
    } else if (FMT == FMT_Q4K) {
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
    } else {
        const half2 d = __half2half2(r.d), off = __float2half2_rn(1040.f);  // (1024 + q) - 1040 = q - 16
        const unsigned w[4] = {(unsigned) r.a.x, (unsigned) r.a.y, (unsigned) r.a.z, (unsigned) r.a.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // values 4i..4i+3 (low nibbles) and 16+4i.. (high nibbles)
            // 5th bits of 4 values (bits 4i.. of qh) to bit 4 of each byte: the 4 shifted copies do not overlap
            const unsigned hl = (((r.h >> (4 * i)) & 0xFu) * 0x02040810u) & 0x10101010u;
            const unsigned hh = (((r.h >> (16 + 4 * i)) & 0xFu) * 0x02040810u) & 0x10101010u;
            u8x4_h((w[i] & 0x0F0F0F0Fu) | hl, off, d, o[2 * i], o[2 * i + 1]);
            u8x4_h(((w[i] >> 4) & 0x0F0F0F0Fu) | hh, off, d, o[8 + 2 * i], o[8 + 2 * i + 1]);
        }
    }
    int4* d4 = reinterpret_cast<int4*>(dst);
#pragma unroll
    for (int i = 0; i < 4; ++i) d4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
}

// formats with 32 contiguous values per chunk (mv.cuh) stage one chunk per (row, half of the k-tile)
template <int FMT, int K> struct GW { using R = WRaw; static constexpr bool generic = false; };
#define GW_GEN(FM, FT) template <int K> struct GW<FM, K> { using F = mv::FT<K>; using R = typename F::R; static constexpr bool generic = true; };
GW_GEN(F_NVFP4, FNV4) GW_GEN(F_Q5_K, FQ5K) GW_GEN(F_Q6_K, FQ6K) GW_GEN(F_IQ4_XS, FIQ4XS) GW_GEN(F_IQ4_NL, FIQ4NL) GW_GEN(F_BF16, FBF16)
#undef GW_GEN

template <int FMT, int K>
__device__ __forceinline__ void w_load2(const GemmP& p, long row, int kt, int part, typename GW<FMT, K>::R& r) {
    if constexpr (GW<FMT, K>::generic) GW<FMT, K>::F::mk(p.p0, p.p1, p.p2, p.p3).template load<false>(row, kt * 2 + part, r);
    else w_load<FMT, K>(p, row, kt, part, r);
}
template <int FMT, int K>
__device__ __forceinline__ void w_store2(const typename GW<FMT, K>::R& r, int kt, int part, half* dst) {
    if constexpr (FMT == F_NVFP4) {
        const half2 s0 = __float2half2_rn(mv::ue4m3(r.s & 0xFF)), s1 = __float2half2_rn(mv::ue4m3(r.s >> 8));
        const unsigned c[4] = {(unsigned) r.c.x, (unsigned) r.c.y, (unsigned) r.c.z, (unsigned) r.c.w};
        unsigned o[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // word i: values 4i.. (low half-word), 16+4i.. (high half-word)
            fp4x4_h(c[i], s0, o[2 * i], o[2 * i + 1]);
            fp4x4_h(c[i] >> 16, s1, o[8 + 2 * i], o[8 + 2 * i + 1]);
        }
        int4* d4 = reinterpret_cast<int4*>(dst);
#pragma unroll
        for (int i = 0; i < 4; ++i) d4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    } else if constexpr (FMT == F_IQ4_NL) {
        const half2 d = __half2half2(r.d);
        const unsigned c[4] = {(unsigned) r.c.x, (unsigned) r.c.y, (unsigned) r.c.z, (unsigned) r.c.w};
        unsigned o[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s8x4_h((unsigned) mv::lut16(c[i] & 0x0F0F0F0Fu, PF_LUT_NL), d, o[2 * i], o[2 * i + 1]);
            s8x4_h((unsigned) mv::lut16((c[i] >> 4) & 0x0F0F0F0Fu, PF_LUT_NL), d, o[8 + 2 * i], o[8 + 2 * i + 1]);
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
    } else w_store<FMT>(r, kt, part, dst);
}

// Block = BM weight rows x BN_ tokens; 8 warps as WARPS_M x WARPS_N, warp tile (16 MT) x (8 NT).
template <int FMT, int K, int BN_>
__device__ __forceinline__ void gemm_body(const GemmP& p);
// Two entry points only for the register allocation (measured): 32-token tiles are fastest with an explicit
// min-blocks of 1, the others without launch-bound hints (with them Q5_0 / NVFP4 64-token tiles take 120 registers
// instead of 96 and Q4_K up to 163).
template <int FMT, int K, int BN_ = BN>
__global__ void __launch_bounds__(GT_) k_gemm(GemmP p) { gemm_body<FMT, K, BN_>(p); }
template <int FMT, int K>
__global__ void __launch_bounds__(GT_, 1) k_gemm32(GemmP p) { gemm_body<FMT, K, 32>(p); }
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
    // job
    long wrow0 = p.row0; int n0, cnt, outp0;
    float esc = 1.f;
    if (p.jobs) {
        if ((int) blockIdx.x >= *p.njobs) return;
        const int4 j = p.jobs[blockIdx.x];
        wrow0 += (long) j.x * p.rows_per_exp; n0 = j.y; cnt = j.z; outp0 = j.y;
        if (p.es) esc = p.es[j.x];
    } else {
        n0 = blockIdx.x * BN_; cnt = min(BN_, p.T - n0); outp0 = n0;
    }
    const int m0 = blockIdx.y * BM;
    // weight staging: row tid>>1, half tid&1
    const int wr = tid >> 1, wpart = tid & 1;
    const long wrow = wrow0 + min(m0 + wr, p.M - 1);
    // activation staging: row tid / ATH, APT int4 at (tid % ATH) * APT * 8 halves
    const int ar = tid / ATH, aq = tid % ATH;
    const bool astage = ar < BN_;
    const half* arow = nullptr;
    if (astage && ar < cnt) {
        const int src = p.gather ? p.gather[n0 + ar] : n0 + ar;
        arow = p.X + (long) src * p.ldx + aq * APT * 8;
    }
    constexpr int KT = K / BK;
    // two register stages: the loads for k-tile kt+2 are in flight while kt is multiplied
    typename GW<FMT, K>::R w[2]; int4 x[2][APT];
#pragma unroll
    for (int a = 0; a < APT; ++a) x[0][a] = x[1][a] = make_int4(0, 0, 0, 0);
    auto load = [&](int kt, int sidx) {
        w_load2<FMT, K>(p, wrow, kt, wpart, w[sidx]);
        if (arow) {
            const int4* s4 = reinterpret_cast<const int4*>(arow + kt * BK);
#pragma unroll
            for (int a = 0; a < APT; ++a) x[sidx][a] = __ldg(s4 + a);
        }
    };
    auto store = [&](int kt, int buf, int sidx) {
        w_store2<FMT, K>(w[sidx], kt, wpart, As + (buf * BM + wr) * LDS + wpart * 32);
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
    // iteration kt: stage (kt & 1) is free (stored at kt-1) -> load kt+2 into it; multiply buffer kt & 1;
    // store stage ((kt+1) & 1) into buffer (kt+1) & 1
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
    // epilogue
    const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int m = m0 + wm * MT * 16 + mt * 16 + gid + hf * 8;
                const float v0 = esc * acc[mt][nt][2 * hf], v1 = esc * acc[mt][nt][2 * hf + 1];
                const int n = wn * NT * 8 + nt * 8 + tig * 2;
                if (p.epi == EPI_SITU) {
                    // rows [g g u u] per 4: gate rows (m%4 < 2) take the up value from lane + 8 (row m + 2)
                    const float u0 = __shfl_down_sync(0xffffffffu, v0, 8), u1 = __shfl_down_sync(0xffffffffu, v1, 8);
                    if ((m & 3) < 2) {
                        const int i = (m >> 2) * 2 + (m & 3);
                        const float g[2] = {v0, v1}, u[2] = {u0, u1};
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            if (n + c < cnt) {
                                const float a = SITU_B * tanhf(g[c] / SITU_B) / (1.f + __expf(-g[c])) * SITU_LB * tanhf(u[c] / SITU_LB);
                                p.act[(long) (outp0 + n + c) * FF + i] = __float2half(a);
                            }
                        }
                    }
                } else if (m < p.M) {
                    const float vv[2] = {v0, v1};
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        if (n + c >= cnt) continue;
                        if (p.epi == EPI_SOFTCAP) { if (m < VOCAB) p.Y[(long) (outp0 + n + c) * p.ldy + m] = SOFTCAP * tanhf(vv[c] / SOFTCAP); }
                        else p.Y[(long) (outp0 + n + c) * p.ldy + m] = vv[c];
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------ fragment-direct GEMM
// For Q8_0 and NVFP4 weights (the attention / o-proj projections and the NVFP4 experts). The profile of k_gemm
// showed the L1/shared-memory pipe as the limiter (dequantized f16 tile stored and re-read with ldmatrix, 16-line
// weight requests, a 2-byte scale load per thread per k-tile). Here: raw weight bytes go global -> shared with
// coalesced cp.async (4 lanes per 64-byte row piece), an NS-stage ring; each warp owns 32 weight rows and
// dequantizes its mma A fragments straight from the raw bytes into registers (no f16 A tile); activations go
// through a cp.async ring and ldmatrix as before. Block = 4 warps = 128 weight rows x BN_ tokens.
// The f16 weight values and the mma sequence per output are the same as k_gemm's, so results are identical.
constexpr int FD_T = 256;  // threads (8 warps x 16 weight rows)
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(a), "l"(src));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(a), "l"(src));
}
// per format: KS k values per stage (always 64 code bytes per row), raw row stride RS, code bytes per weight row
// (QROW(K)), and up to two auxiliary pieces per row per stage (scales / 5th bits / super-block meta) copied to
// offsets 64 and 64 + A1B: plane, bytes per weight row, bytes per stage (or per 2 stages: Q4_K meta), copy size.
template <int FMT> struct FD;
template <> struct FD<F_Q8_0> { static constexpr int KS = 64, RS = 80, A1 = 1, A1B = 4, A1R = 2 * 1 /*x K/32*/, A2B = 0; __host__ __device__ static constexpr long qrow(int K) { return K; }
    __host__ __device__ static constexpr long a1row(int K) { return K / 16; } __host__ __device__ static constexpr long a1st(int s) { return 4L * s; } };
template <> struct FD<F_NVFP4> { static constexpr int KS = 128, RS = 80, A1 = 1, A1B = 8, A2B = 0; __host__ __device__ static constexpr long qrow(int K) { return K / 2; }
    __host__ __device__ static constexpr long a1row(int K) { return K / 16; } __host__ __device__ static constexpr long a1st(int s) { return 8L * s; } };
template <> struct FD<F_IQ4_NL> { static constexpr int KS = 128, RS = 80, A1 = 1, A1B = 8, A2B = 0; __host__ __device__ static constexpr long qrow(int K) { return K / 2; }
    __host__ __device__ static constexpr long a1row(int K) { return K / 16; } __host__ __device__ static constexpr long a1st(int s) { return 8L * s; } };
template <> struct FD<F_Q5_0> { static constexpr int KS = 128, RS = 112, A1 = 1, A1B = 16, A2B = 8; __host__ __device__ static constexpr long qrow(int K) { return K / 2; }
    __host__ __device__ static constexpr long a1row(int K) { return K / 8; } __host__ __device__ static constexpr long a1st(int s) { return 16L * s; }     // qh u32 per 32
    __host__ __device__ static constexpr long a2row(int K) { return K / 16; } __host__ __device__ static constexpr long a2st(int s) { return 8L * s; } };   // d half per 32
template <> struct FD<F_Q4_K> { static constexpr int KS = 128, RS = 80, A1 = 1, A1B = 16, A2B = 0; __host__ __device__ static constexpr long qrow(int K) { return K / 2; }
    __host__ __device__ static constexpr long a1row(int K) { return K / 16; } __host__ __device__ static constexpr long a1st(int s) { return 16L * (s >> 1); } };  // meta 16 B per 256
template <int FMT> struct HasFD { static constexpr bool value = false; };
template <> struct HasFD<F_Q8_0> { static constexpr bool value = true; };
template <> struct HasFD<F_NVFP4> { static constexpr bool value = true; };
template <> struct HasFD<F_IQ4_NL> { static constexpr bool value = true; };
template <> struct HasFD<F_Q5_0> { static constexpr bool value = true; };
template <> struct HasFD<F_Q4_K> { static constexpr bool value = true; };

// A fragments of k16 step q of a stage for one weight row: f[0] = values (2 tig, 2 tig + 1), f[1] = (2 tig + 8, 2 tig + 9)
// 4 bytes of a 16-byte nibble block (byte j: value j low nibble, value j + 16 high nibble): bytes 2 tig, 2 tig + 1,
// 2 tig + 8, 2 tig + 9 -> their nibble h (values 16 h + 2 tig, +1, +8, +9), one per byte
__device__ __forceinline__ unsigned nib4(const uint8_t* blk, int h, int tig) {
    const int w0 = tig >> 1, p = (tig & 1) * 2;
    const unsigned W0 = *reinterpret_cast<const unsigned*>(blk + w0 * 4), W1 = *reinterpret_cast<const unsigned*>(blk + w0 * 4 + 8);
    return (__byte_perm(W0, W1, p | ((p + 1) << 4) | ((p + 4) << 8) | ((p + 5) << 12)) >> (4 * h)) & 0x0F0F0F0Fu;
}
template <int FMT>
__device__ __forceinline__ void fd_frag(const uint8_t* row, int q, int tig, unsigned (&f)[2], int st = 0) {
    if constexpr (FMT == F_IQ4_NL) {
        const int c = q >> 1, h = q & 1;
        const unsigned v = (unsigned) mv::lut16(nib4(row + c * 16, h, tig), PF_LUT_NL);
        s8x4_h(v, __half2half2(*reinterpret_cast<const half*>(row + 64 + 2 * c)), f[0], f[1]);
    } else if constexpr (FMT == F_Q5_0) {
        const int c = q >> 1, h = q & 1;
        const unsigned qh = *reinterpret_cast<const unsigned*>(row + 64 + 4 * c) >> (16 * h + 2 * tig);
        const unsigned b4 = (qh & 3u) | ((qh >> 6) & 0xCu);                          // 5th bits of 2 tig, +1, +8, +9
        const unsigned v = nib4(row + c * 16, h, tig) | ((b4 * 0x02040810u) & 0x10101010u);
        u8x4_h(v, __float2half2_rn(1040.f), __half2half2(*reinterpret_cast<const half*>(row + 80 + 2 * c)), f[0], f[1]);
    } else if constexpr (FMT == F_Q4_K) {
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
    } else if constexpr (FMT == F_NVFP4) {
        // chunk c = q / 2 (16 code bytes, word i: values 4i.. low half-word, 16 + 4i.. high), half h = q & 1
        const int c = q >> 1, h = q & 1, w0 = tig >> 1, idx = 2 * h + (tig & 1);
        const unsigned W0 = *reinterpret_cast<const unsigned*>(row + c * 16 + w0 * 4);
        const unsigned W1 = *reinterpret_cast<const unsigned*>(row + c * 16 + w0 * 4 + 8);
        const unsigned sel = __byte_perm(W0, W1, idx | ((idx + 4) << 4));   // codes of 2 tig, +1 | 2 tig + 8, +9
        // f16 high bytes of 128 x {0,1,2,3,4,6,8,12}; the scale enters as f16 bits (ue4m3 << 7) = ue4m3 / 128
        const unsigned mag = __byte_perm(0x5E5C5800u, 0x66646260u, sel);
        const unsigned sg = (mv::prmt(0x80808080u, 0x80808080u, sel) << 1) & 0x80808080u;
        const unsigned hb = mag | sg;
        const unsigned sx = row[64 + 2 * c + h] & 0x7Fu;
        const unsigned sh = sx == 0x7Fu ? 0u : (sx << 7);
        const half2 s2 = u2h(sh * 0x10001u);
        f[0] = h2u(__hmul2(u2h(__byte_perm(hb, 0u, 0x1404)), s2));
        f[1] = h2u(__hmul2(u2h(__byte_perm(hb, 0u, 0x3424)), s2));
    } else {
        // Q8_0 block c = q / 2 (32 codes), half h = q & 1: words 4h + tig/2 and +2, bytes (tig & 1) * 2, +1
        const int c = q >> 1, h = q & 1, w0 = 4 * h + (tig >> 1), p = (tig & 1) * 2;
        const unsigned W0 = *reinterpret_cast<const unsigned*>(row + c * 32 + w0 * 4) ^ 0x80808080u;
        const unsigned W1 = *reinterpret_cast<const unsigned*>(row + c * 32 + w0 * 4 + 8) ^ 0x80808080u;
        const unsigned ps = p | (4 << 4) | ((p + 1) << 8) | (4 << 12);
        const half2 d = __half2half2(*reinterpret_cast<const half*>(row + 64 + 2 * c));
        const half2 off = __float2half2_rn(1152.f);
        f[0] = h2u(__hmul2(__hsub2(u2h(__byte_perm(W0, 0x64646464u, ps)), off), d));
        f[1] = h2u(__hmul2(__hsub2(u2h(__byte_perm(W1, 0x64646464u, ps)), off), d));
    }
}

template <int FMT, int K, int BN_, int NS = 4>
__global__ void __launch_bounds__(FD_T) k_gemm_fd(GemmP p) {
    using Fd = FD<FMT>;
    constexpr int KS = Fd::KS, RS = Fd::RS, NST = K / KS, NQ = KS / 16;
    constexpr int LDB = KS + 8;                       // activation row stride (halves): 16 B * odd -> ldmatrix conflict-free
    constexpr int RAW = BM * RS, ACT = BN_ * LDB * 2;
    constexpr int NT = BN_ / 8;  // n8 tiles at most; tiles beyond the job's token count are skipped (warp-uniform)
    extern __shared__ __align__(16) unsigned char fsm_[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    long wrow0 = p.row0; int n0, cnt, outp0;
    float esc = 1.f;
    if (p.jobs) {
        if ((int) blockIdx.x >= *p.njobs) return;
        const int4 j = p.jobs[blockIdx.x];
        wrow0 += (long) j.x * p.rows_per_exp; n0 = j.y; cnt = j.z; outp0 = j.y;
        if (p.es) esc = p.es[j.x];
    } else {
        n0 = blockIdx.x * BN_; cnt = min(BN_, p.T - n0); outp0 = n0;
    }
    const int m0 = blockIdx.y * BM;
    // staging assignment: code pieces (row tid/4 + 32 j, 16 B piece tid & 3), scales (row tid), activations
    constexpr long QROW = Fd::qrow(K);  // code bytes per weight row
    const uint8_t* qsrc = (const uint8_t*) p.p0 + (tid & 3) * 16;
    const int qr0 = m0 + (tid >> 2);
    const long srow = wrow0 + min(m0 + (tid & (BM - 1)), p.M - 1);
    const uint8_t* ssrc = (const uint8_t*) p.p1 + srow * Fd::a1row(K);
    const uint8_t* s2src = nullptr;
    if constexpr (Fd::A2B > 0) s2src = (const uint8_t*) p.p2 + srow * Fd::a2row(K);  // copied by threads BM.. (row tid - BM)
    constexpr int APR = KS / 8;                       // 16-byte pieces per activation row per stage
    constexpr int ACH = BN_ * APR / FD_T > 0 ? BN_ * APR / FD_T : 1;
    int arow[ACH];  // source activation row of each staged piece, -1 = zero fill
#pragma unroll
    for (int j = 0; j < ACH; ++j) {
        const int r = (tid + FD_T * j) / APR;
        arow[j] = r < cnt && tid + FD_T * j < BN_ * APR ? (p.gather ? p.gather[n0 + r] : n0 + r) : -1;
    }
    auto issue = [&](int st, int buf) {
        if (st < NST) {
            unsigned char* raw = fsm_ + buf * (RAW + ACT);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                cp_async16(raw + ((tid >> 2) + 64 * j) * RS + (tid & 3) * 16, qsrc + (wrow0 + min(qr0 + 64 * j, p.M - 1)) * QROW + st * 64, true);
            if (tid < BM) {
                if constexpr (Fd::A1B == 16) cp_async16(raw + tid * RS + 64, ssrc + Fd::a1st(st), true);
                else if constexpr (Fd::A1B == 8) cp_async8(raw + tid * RS + 64, ssrc + Fd::a1st(st));
                else cp_async4(raw + tid * RS + 64, ssrc + Fd::a1st(st));
            } else if constexpr (Fd::A2B == 8) cp_async8(raw + (tid - BM) * RS + 64 + Fd::A1B, s2src + Fd::a2st(st));
            unsigned char* act = raw + RAW;
#pragma unroll
            for (int j = 0; j < ACH; ++j) {
                const int id = tid + FD_T * j, r = id / APR, pc = id % APR;
                if (id < BN_ * APR)
                    cp_async16(act + (r * LDB + pc * 8) * 2, p.X + (long) max(arow[j], 0) * p.ldx + pc * 8 + st * KS, arow[j] >= 0);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[NT][4];
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[b][c] = 0.f;
    const int nact = (cnt + 15) >> 4;  // active 16-token column pairs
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
            fd_frag<FMT>(r0, q, tig, f0, st);
            fd_frag<FMT>(r0 + 8 * RS, q, tig, f1, st);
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
    // epilogue (as k_gemm)
    {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if ((nt >> 1) >= nact) continue;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int m = m0 + warp * 16 + gid + hf * 8;
                const float v0 = esc * acc[nt][2 * hf], v1 = esc * acc[nt][2 * hf + 1];
                const int n = nt * 8 + tig * 2;
                if (p.epi == EPI_SITU) {
                    const float u0 = __shfl_down_sync(0xffffffffu, v0, 8), u1 = __shfl_down_sync(0xffffffffu, v1, 8);
                    if ((m & 3) < 2) {
                        const int i = (m >> 2) * 2 + (m & 3);
                        const float g[2] = {v0, v1}, u[2] = {u0, u1};
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            if (n + c < cnt) {
                                const float a = SITU_B * tanhf(g[c] / SITU_B) / (1.f + __expf(-g[c])) * SITU_LB * tanhf(u[c] / SITU_LB);
                                p.act[(long) (outp0 + n + c) * FF + i] = __float2half(a);
                            }
                        }
                    }
                } else if (m < p.M) {
                    const float vv[2] = {v0, v1};
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        if (n + c >= cnt) continue;
                        if (p.epi == EPI_SOFTCAP) { if (m < VOCAB) p.Y[(long) (outp0 + n + c) * p.ldy + m] = SOFTCAP * tanhf(vv[c] / SOFTCAP); }
                        else p.Y[(long) (outp0 + n + c) * p.ldy + m] = vv[c];
                    }
                }
            }
        }
    }
}
template <int FMT, int K, int BN_, int NS = 4>
constexpr size_t fd_smem() { return (size_t) NS * (BM * FD<FMT>::RS + BN_ * (FD<FMT>::KS + 8) * 2); }

// ------------------------------------------------------------------------------------------ chunk scratch
struct Pre {
    int T;
    const int* dpos;                          // position of the chunk's first token (device; read, never written,
                                              // by the chunk kernels; k_advance moves it at the end) -> graph-capturable
    __device__ __forceinline__ int pos0() const { return *dpos; }
    const int* toks;                          // token ids; id < 0 = input embedding row -1-id of emb
    const float* emb;                         // [tmax][E] input embeddings of this chunk's image positions (fixed buffer)
    float *cur, *inpsa, *ffn_inp, *prelude;   // [T][E]
    float *nb, *po;                           // [6][T][E], [2][T][E]
    float *in4, *msg, *ctl;                   // [4][T][E]
    half *xh;                                 // [3][T][E] attention inputs (normalized)
    half *ch;                                 // [4][T][2E] controller down inputs
    float *cd; half *cdh;                     // [T][256] f32 / f16
    float *gf;                                // [T][4*2E] controller gain/forget outputs
    float *Y;                                 // [T][YLD] concat projection out
    float *q, *r, *sk;                        // [T][QD] (scaled), [T][H*NREL], [T][H]
    half *oh;                                 // [T][QD] gated attention out
    float *oo;                                // [T][E] o-proj out (raw post-conv input)
    float *xf; half *xhf;                     // [T][E] FFN input (router f32, experts f16)
    int *ids; float *wts;                     // [T][8]
    int *perm, *pidx; int4* jobs; int* njobs; // [8T], [T][8], jobs, 1
    half *act; float *dout;                   // [8T][FF], [8T][E]
    float *yraw;                              // [T][E] raw FFN-out conv input
    half *rh; float *resnorm;                 // final norm rows (f16 for the head) [T][E]
    float *logits;                            // [Tl][VOCAB]
    float *dump;                              // [NSLOT][T][E] or nullptr
    int *forced;                              // [NSLOT][T][8] or nullptr
    float *rp;                                // [T][NEXP] router probabilities (k_pf_router_p -> k_pf_topk)
};
constexpr int YLD = 8672;

__device__ __forceinline__ void store_h3(half* p, const float (&v)[3]) {
#pragma unroll
    for (int k = 0; k < 3; ++k) p[threadIdx.x + GT * k] = __float2half(v[k]);
}

// causal short conv of channel c for token t of the chunk; src = raw inputs of this part [T][ld] (+ channel
// base), ring = slot ring base + part offset; returns w . [h3 h2 h1 x]; win by lag
__device__ __forceinline__ float conv_chunk(const float* src, int ld, const float* ring, int t, int pos0, int c, const float* w4,
                                            float (&win)[4]) {
    win[0] = src[(long) t * ld + c];
#pragma unroll
    for (int lag = 1; lag < 4; ++lag)
        win[lag] = t - lag >= 0 ? src[(long) (t - lag) * ld + c] : ring[((pos0 + t - lag) & 3) * C_TOT + c];
    return w4[c * 4 + 0] * win[3] + w4[c * 4 + 1] * win[2] + w4[c * 4 + 2] * win[1] + w4[c * 4 + 3] * win[0];
}

// last up-to-3 raw inputs of the chunk into the ring (after every reader of the part ran)
__global__ void k_ring(float* conv, int slot, const int* dpos, int T, int off1, int C1, const float* src1, int ld1, int off2, int C2,
                       const float* src2, int ld2) {
    const int t = T - 1 - blockIdx.y;
    if (t < 0) return;
    const int pos0 = *dpos;
    float* st = conv + (size_t) slot * CONV_RING * C_TOT + ((pos0 + t) & 3) * C_TOT;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < C1 + C2; c += gridDim.x * blockDim.x) {
        if (c < C1) st[off1 + c] = src1[(long) t * ld1 + c];
        else st[off2 + c - C1] = src2[(long) t * ld2 + c - C1];
    }
}

__global__ void k_setpos(int* pos, int v) { *pos = v; }
__global__ void k_advance(int* pos, int n) { *pos += n; }

// FFN finish of the previous visit for token t: expert-sum raw input in yraw, post-conv, residual
__device__ void pf_finish_ffn(const Pre& P, const float* conv, const float* w4, int slot, int t, float (&y)[3]) {
    const float* ring = conv + (size_t) slot * CONV_RING * C_TOT + 2 * KVD + E;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = threadIdx.x + GT * k;
        float win[4];
        const float o = conv_chunk(P.yraw, E, ring, t, P.pos0(), i, w4, win);
        y[k] = P.ffn_inp[(long) t * E + i] + (win[0] + o) * rsqrtf(5.f);
    }
}

struct PGlueA {
    int prev; const float* prev_conv_w; int prev_slot;
    int embed; const uint8_t* tok_embd; const float* tok_norm;
    int save_prelude, pass_reset; int po_idx; int push;
    int nblk; int blk[4];
    const float* query; int nq;
    int swa, looped; int bank_blk, bank_po; const float* msg_query;
    const float* norm_w[3];
    int slot;
};

__global__ void __launch_bounds__(GT) k_pf_glue_a(Pre P, const float* conv, PGlueA g) {
    __shared__ float sh[25 * 20];
    const int t = blockIdx.x;
    const long TE = (long) P.T * E, o = (long) t * E;
    float c[3];
    if (g.prev) {
        pf_finish_ffn(P, conv, g.prev_conv_w, g.prev_slot, t, c);
        if (P.dump) store3(P.dump + (size_t) g.prev_slot * TE + o, c);
    }
    if (g.embed && P.toks[t] < 0) {
        // [vision] precomputed input embedding (image position): row -1-id of P.emb, used raw --
        // llama.cpp does not apply token_embd_norm to embedding inputs (src/models/inkling2.cpp)
        load3(c, P.emb + (long) (-1 - P.toks[t]) * E);
    } else if (g.embed) {
        const uint8_t* row = g.tok_embd + (size_t) P.toks[t] * (E / 32) * 34;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = threadIdx.x + GT * k;
            const uint8_t* b = row + (i / 32) * 34;
            c[k] = __half2float(*reinterpret_cast<const half*>(b)) * (float) (int8_t) b[2 + i % 32];
        }
        rms3(c, sh, g.tok_norm);
    }
    if (g.pass_reset) {
        float tt[3] = {c[0], c[1], c[2]};
        rms3(tt, sh);
        store3(P.po + g.po_idx * TE + o, tt);
        load3(c, P.prelude + o);
    }
    if (g.save_prelude) store3(P.prelude + o, c);
    store3(P.inpsa + o, c);
    float cn[3] = {c[0], c[1], c[2]};
    rms3(cn, sh);
    if (g.push >= 0) store3(P.nb + g.push * TE + o, cn);
    const float* blk[4];
    for (int i = 0; i < g.nblk; ++i) blk[i] = P.nb + g.blk[i] * TE + o;
    float in[3][3];
    if (g.nq == 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) in[j][k] = c[k];
    } else if (g.nq == 1) {
        float oo[1][3];
        depth_mix<1>(blk, g.nblk, cn, g.query, oo, sh);
#pragma unroll
        for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) in[j][k] = oo[0][k];
    } else {
        depth_mix<3>(blk, g.nblk, cn, g.query, in, sh);
    }
    if (g.looped) {
        float bo[3]; load3(bo, P.po + g.bank_po * TE + o);
        float m[4][3];
        const float* bank[1] = {P.nb + g.bank_blk * TE + o};
        depth_mix<4>(bank, 1, bo, g.msg_query, m, sh);
#pragma unroll
        for (int j = 0; j < 4; ++j) store3(P.msg + j * TE + o, m[j]);
        float x[3][3], ss[6];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
#pragma unroll
            for (int k = 0; k < 3; ++k) x[j][k] = in[g.swa ? 0 : j][k];
            store3(P.in4 + j * TE + o, x[j]);
            ss[j] = x[j][0] * x[j][0] + x[j][1] * x[j][1] + x[j][2] * x[j][2];
            ss[3 + j] = m[j][0] * m[j][0] + m[j][1] * m[j][1] + m[j][2] * m[j][2];
        }
        bsum<6>(ss, sh);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float rx = rsqrtf(ss[j] / E + EPS), rm = rsqrtf(ss[3 + j] / E + EPS);
            half* a = P.ch + ((long) j * P.T + t) * 2 * E;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                a[threadIdx.x + GT * k] = __float2half(x[j][k] * rx);
                a[E + threadIdx.x + GT * k] = __float2half(m[j][k] * rm);
            }
        }
    } else {
        const int nin = g.swa ? 1 : 3;
        for (int j = 0; j < nin; ++j) {
            float x[3] = {in[j][0], in[j][1], in[j][2]};
            rms3(x, sh, g.norm_w[j]);
            store_h3(P.xh + j * TE + o, x);
        }
    }
}

// cd f32 -> f16 for the gain/forget GEMM
__global__ void k_pf_cvt(const float* a, half* b, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) b[i] = __float2half(a[i]);
}

// loop controllers, elementwise part + norms: ctl = x - tanh(f) x + tanh(g) msg, then rms * w -> f16 / f32
// gf row layout per controller: [2E] with gain at 2i, forget at 2i+1; c0 = first controller, nc of them
__global__ void __launch_bounds__(GT) k_pf_ctrl(Pre P, int c0, int nc, const float* w0, const float* w1, const float* w2) {
    __shared__ float sh[25 * 3];
    const int t = blockIdx.x;
    const long TE = (long) P.T * E, o = (long) t * E;
    const float* ws[3] = {w0, w1, w2};
    float x[3][3], ss[3] = {0.f, 0.f, 0.f};
    for (int j = 0; j < nc; ++j) {
        const int cc = c0 + j;
        const float* gfr = P.gf + (long) t * 4 * 2 * E + (long) j * 2 * E;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = threadIdx.x + GT * k;
            const float xi = P.in4[cc * TE + o + i], m = P.msg[cc * TE + o + i];
            const float v = xi - tanhf(gfr[2 * i + 1]) * xi + tanhf(gfr[2 * i]) * m;
            x[j][k] = v; ss[j] += v * v;
        }
    }
    bsum<3>(ss, sh);
    for (int j = 0; j < nc; ++j) {
        const float r = rsqrtf(ss[j] / E + EPS);
        float y[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) y[k] = x[j][k] * r * ws[j][threadIdx.x + GT * k];
        if (c0 == 3) { store3(P.xf + o, y); store_h3(P.xhf + o, y); }
        else store_h3(P.xh + j * TE + o, y);
    }
}

// after the concat projection, per token: Q (clip, tau, 1/sqrt d), R (clip, tau), sinks; K and V short conv
// over the chunk (+ dynamic taps), K clip, V rms, K/V into the cache
struct PAttnL {
    half *K, *V; const float* q_clip; const float* rel_clip; const float* k_conv; const float* v_conv;
    int swa, slot, kconv, vconv, v_off;
};
__global__ void __launch_bounds__(GT) k_pf_qkv(Pre P, const float* conv, PAttnL a) {
    const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = P.pos0() + t;
    const float* y = P.Y + (long) t * YLD;
    const float tau = a.swa ? 1.f : 1.f + LOG_ALPHA * logf(fmaxf(1.f, (pos + 1.f) / LOG_FLOOR));
    {
        const int h = warp;
        float4 q = reinterpret_cast<const float4*>(y + CAT_Q + h * HD)[lane];
        const float4 cs = reinterpret_cast<const float4*>(a.q_clip + h * HD)[lane];
        q.x *= cs.x; q.y *= cs.y; q.z *= cs.z; q.w *= cs.w;
        const float n = sqrtf(warp_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w));
        const float f = QK_CLIP / fmaxf(n, QK_CLIP) * tau * rsqrtf((float) HD);
        q.x *= f; q.y *= f; q.z *= f; q.w *= f;
        reinterpret_cast<float4*>(P.q + (long) t * QD + h * HD)[lane] = q;
        float r = lane < NREL ? y[CAT_R + h * NREL + lane] * a.rel_clip[h * NREL + lane] : 0.f;
        const float rn = sqrtf(warp_sum(r * r));
        r = r * (REL_CLIP / fmaxf(rn, REL_CLIP)) * tau;
        if (lane < NREL) P.r[(long) t * H * NREL + h * NREL + lane] = r;
        if (lane == 0) P.sk[(long) t * H + h] = y[CAT_S + h];
    }
    if (warp >= 2 * HKV) return;
    const bool isv = warp >= HKV;
    const int hd = isv ? warp - HKV : warp;
    const int base = isv ? a.v_off : CAT_K;
    const float* w4 = isv ? a.v_conv : a.k_conv;
    const float* ring = conv + (size_t) a.slot * CONV_RING * C_TOT + (isv ? KVD : 0);
    float dyn[4] = {0.f, 0.f, 0.f, 0.f};
    if (!a.swa) {
        const int dp = isv ? a.vconv : a.kconv;
#pragma unroll
        for (int l = 0; l < 4; ++l) dyn[l] = y[dp + hd * 4 + l];
    }
    float v[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = hd * HD + lane * 4 + i;
        float win[4];
        float o = conv_chunk(P.Y + base, YLD, ring, t, P.pos0(), c, w4, win);
        if (!a.swa) o += win[0] * dyn[0] + win[1] * dyn[1] + win[2] * dyn[2] + win[3] * dyn[3];
        v[i] = (win[0] + o) * (a.swa ? rsqrtf(5.f) : (1.f / 3.f));
        ss += v[i] * v[i];
    }
    ss = warp_sum(ss);
    const float f = isv ? rsqrtf(ss / HD + EPS) : QK_CLIP / fmaxf(sqrtf(ss), QK_CLIP);
    const int kslot = a.swa ? pos % SWA_RING : pos;
    half2* dst = reinterpret_cast<half2*>((isv ? a.V : a.K) + (size_t) kslot * KVD + hd * HD + lane * 4);
    dst[0] = __floats2half2_rn(v[0] * f, v[1] * f);
    dst[1] = __floats2half2_rn(v[2] * f, v[3] * f);
}

// chunk attention. Block = (kv head, 16 query tokens) -> 48 query vectors (3 heads); 8 warps x 6 vectors.
// Key tiles of 32 from the cache in shared memory; tiles outside [window start, last query] are skipped,
// and per query a tile wholly outside its causal/window range is skipped. bias = R . table[dist] - sink,
// zero sink logit at the end; output gated by sigmoid(gate) -> f16.
constexpr int AQ = 16, AK = 32, KST = HD + 2;  // K/V smem row stride (halves): conflict-free half2 reads
__global__ void __launch_bounds__(256) k_pf_attn(Pre P, const half* Kc, const half* Vc, const float* table, int swa) {
    __shared__ float qs[3 * AQ][HD];
    __shared__ float rs[3 * AQ][NREL];
    __shared__ float sks[3 * AQ];
    __shared__ __align__(16) half Ks[AK * KST], Vs[AK * KST];
    const int kvh = blockIdx.x, t0 = blockIdx.y * AQ;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nq = min(AQ, P.T - t0);
    for (int i = threadIdx.x; i < 3 * AQ * HD; i += 256) {
        const int qv = i / HD, d = i % HD, hh = qv / AQ, qi = qv % AQ;
        qs[qv][d] = qi < nq ? P.q[(long) (t0 + qi) * QD + (kvh * 3 + hh) * HD + d] : 0.f;
    }
    for (int i = threadIdx.x; i < 3 * AQ * NREL; i += 256) {
        const int qv = i / NREL, r = i % NREL, hh = qv / AQ, qi = qv % AQ;
        rs[qv][r] = qi < nq ? P.r[(long) (t0 + qi) * H * NREL + (kvh * 3 + hh) * NREL + r] : 0.f;
    }
    if (threadIdx.x < 3 * AQ) {
        const int hh = threadIdx.x / AQ, qi = threadIdx.x % AQ;
        sks[threadIdx.x] = qi < nq ? P.sk[(long) (t0 + qi) * H + kvh * 3 + hh] : 0.f;
    }
    const int pfirst = P.pos0() + t0, plast = P.pos0() + t0 + nq - 1;
    const int kmin = swa ? max(0, pfirst - (NSWA - 1)) : 0;
    float m[6], l[6], acc[6][4];
#pragma unroll
    for (int v = 0; v < 6; ++v) { m[v] = -INFINITY; l[v] = 0.f; acc[v][0] = acc[v][1] = acc[v][2] = acc[v][3] = 0.f; }
    for (int kt0 = kmin; kt0 <= plast; kt0 += AK) {
        __syncthreads();
        {   // tile load: key = tid/8, 16 dims at (tid%8)*16
            const int key = threadIdx.x >> 3, seg = (threadIdx.x & 7) * 16;
            const int kp = kt0 + key;
            half2* kd = reinterpret_cast<half2*>(Ks + key * KST + seg);
            half2* vd = reinterpret_cast<half2*>(Vs + key * KST + seg);
            if (kp <= plast) {
                const int slot = swa ? kp % SWA_RING : kp;
                const int4* ks = reinterpret_cast<const int4*>(Kc + (size_t) slot * KVD + kvh * HD + seg);
                const int4* vs = reinterpret_cast<const int4*>(Vc + (size_t) slot * KVD + kvh * HD + seg);
                const int4 k0 = ks[0], k1 = ks[1], v0 = vs[0], v1 = vs[1];
                const half2* kk0 = reinterpret_cast<const half2*>(&k0); const half2* kk1 = reinterpret_cast<const half2*>(&k1);
                const half2* vv0 = reinterpret_cast<const half2*>(&v0); const half2* vv1 = reinterpret_cast<const half2*>(&v1);
#pragma unroll
                for (int i = 0; i < 4; ++i) { kd[i] = kk0[i]; kd[4 + i] = kk1[i]; vd[i] = vv0[i]; vd[4 + i] = vv1[i]; }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) { kd[i] = __floats2half2_rn(0.f, 0.f); vd[i] = kd[i]; }
            }
        }
        __syncthreads();
        const int kp = kt0 + lane;
#pragma unroll
        for (int v = 0; v < 6; ++v) {
            const int qv = warp * 6 + v, qi = qv % AQ;
            if (qi >= nq) continue;
            const int p = P.pos0() + t0 + qi;
            if (kt0 > p || (swa && kt0 + AK - 1 < p - (NSWA - 1))) continue;  // tile outside this query's range
            const bool valid = kp <= p && (!swa || p - kp < NSWA);
            float s = 0.f;
            const half2* kr = reinterpret_cast<const half2*>(Ks + lane * KST);
#pragma unroll 16
            for (int d = 0; d < HD / 2; ++d) {
                const float2 kf = __half22float2(kr[d]);
                s += qs[qv][2 * d] * kf.x + qs[qv][2 * d + 1] * kf.y;
            }
            const float4* tr = reinterpret_cast<const float4*>(table + min(max(p - kp, 0), EXT) * NREL);
            float b = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 tv = __ldg(tr + i);
                b += rs[qv][4 * i] * tv.x + rs[qv][4 * i + 1] * tv.y + rs[qv][4 * i + 2] * tv.z + rs[qv][4 * i + 3] * tv.w;
            }
            s = valid ? s + b - sks[qv] : -INFINITY;
            const float mt = warp_max(s);
            const float mn = fmaxf(m[v], mt);
            if (mn == -INFINITY) continue;
            const float corr = __expf(m[v] - mn), pj = valid ? __expf(s - mn) : 0.f;
            l[v] = l[v] * corr + warp_sum(pj);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[v][i] *= corr;
            m[v] = mn;
            for (int j = 0; j < AK; ++j) {
                const float pv = __shfl_sync(0xffffffffu, pj, j);
                const half2* vr = reinterpret_cast<const half2*>(Vs + j * KST + lane * 4);
                const float2 a01 = __half22float2(vr[0]), a23 = __half22float2(vr[1]);
                acc[v][0] += pv * a01.x; acc[v][1] += pv * a01.y; acc[v][2] += pv * a23.x; acc[v][3] += pv * a23.y;
            }
        }
    }
#pragma unroll
    for (int v = 0; v < 6; ++v) {
        const int qv = warp * 6 + v, hh = qv / AQ, qi = qv % AQ;
        if (qi >= nq) continue;
        const int t = t0 + qi, h = kvh * 3 + hh;
        const float M = fmaxf(m[v], 0.f);
        const float f = __expf(m[v] - M);
        const float den = l[v] * f + __expf(-M);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            const float g = P.Y[(long) t * YLD + CAT_G + h * HD + d];
            P.oh[(long) t * QD + h * HD + d] = __float2half(acc[v][i] * f / den / (1.f + __expf(-g)));
        }
    }
}


// ------------------------------------------------------------------------------------------ TC attention
// Flash-attention on the f16 tensor cores. Block = (query head, 64 query tokens), 4 warps x 16 queries.
// Per 64-key tile: S = Q K^T (mma), bias G = R . table[d]^T for the 127 distances this tile pair spans
// (mma, R and table split hi+lo in f16 so the bias keeps ~f32 precision), s += G[i][i-j] - sink, causal /
// window mask, online softmax, O += P V (mma, V via ldmatrix.trans). Key tiles outside the window of the
// query tile are skipped. Zero sink logit and sigmoid(gate) at the end -> f16.
constexpr int FQ = 64, FK = 64, LDK = HD + 8, LDT = NREL + 8, LDG = 80 + 4;
constexpr int FA_R0 = (FQ * LDK * 2 > 4 * 16 * LDG * 4 ? FQ * LDK * 2 : 4 * 16 * LDG * 4);  // Q tile, later G scratch (bytes)
constexpr size_t FA_SMEM = FA_R0 + (size_t) (2 * FK * LDK + 2 * 128 * LDT + 2 * FQ * LDT) * sizeof(half) + FQ * sizeof(float);

__device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], const half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__global__ void __launch_bounds__(128) k_pf_attn_tc(Pre P, const half* Kc, const half* Vc, const float* table, int swa) {
    extern __shared__ __align__(16) unsigned char fsm[];
    half* Qs = reinterpret_cast<half*>(fsm);            // [FQ][LDK]; reused as G scratch after the Q fragments are loaded
    half* Ks = reinterpret_cast<half*>(fsm + FA_R0);     // [FK][LDK]
    half* Vs = Ks + FK * LDK;                            // [FK][LDK]
    half* Th = Vs + FK * LDK;                            // [128][LDT] table slice hi
    half* Tl = Th + 128 * LDT;                           // lo
    half* Rh = Tl + 128 * LDT;                           // [FQ][LDT]
    half* Rl = Rh + FQ * LDT;
    float* Sk = reinterpret_cast<float*>(Rl + FQ * LDT); // [FQ]
    const int h = blockIdx.x, kvh = h / 3, t0 = blockIdx.y * FQ;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int nq = min(FQ, P.T - t0);
    for (int i = tid; i < FQ * HD; i += 128) {
        const int r = i / HD, d = i % HD;
        Qs[r * LDK + d] = __float2half(r < nq ? P.q[(long) (t0 + r) * QD + h * HD + d] : 0.f);
    }
    for (int i = tid; i < FQ * NREL; i += 128) {
        const int r = i / NREL, c = i % NREL;
        const float v = r < nq ? P.r[(long) (t0 + r) * H * NREL + h * NREL + c] : 0.f;
        const half hi = __float2half(v);
        Rh[r * LDT + c] = hi; Rl[r * LDT + c] = __float2half(v - __half2float(hi));
    }
    if (tid < FQ) Sk[tid] = tid < nq ? P.sk[(long) (t0 + tid) * H + h] : 0.f;
    __syncthreads();
    unsigned qf[8][4], rh[4], rl[4];
#pragma unroll
    for (int k = 0; k < 8; ++k) ldsm_x4(qf[k], Qs + (warp * 16 + (lane & 15)) * LDK + k * 16 + (lane >> 4) * 8);
    ldsm_x4(rh, Rh + (warp * 16 + (lane & 15)) * LDT + (lane >> 4) * 8);
    ldsm_x4(rl, Rl + (warp * 16 + (lane & 15)) * LDT + (lane >> 4) * 8);
    __syncthreads();  // Qs is free from here on: per-warp G scratch [16][LDG] f32
    float* G = reinterpret_cast<float*>(Qs) + warp * 16 * LDG;
    const int pfirst = P.pos0() + t0, plast = P.pos0() + t0 + nq - 1;
    const int kmin = swa ? max(0, pfirst - (NSWA - 1)) : 0;
    const int r0 = warp * 16 + gid;                       // local query rows of this thread: r0, r0 + 8
    const int p0 = P.pos0() + t0 + r0, p1 = p0 + 8;
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    const float sk0 = Sk[r0], sk1 = Sk[r0 + 8];
    for (int j0 = kmin - (kmin % FK) + 0 * 0; j0 <= plast; j0 += FK) {
        // tile load: K, V (64 x 128) and the table rows for d = (t0+pos0) - j0 - 63 + idx, idx 0..127
        for (int i = tid; i < FK * (HD / 8); i += 128) {
            const int key = i / (HD / 8), seg = (i % (HD / 8)) * 8;
            const int kp = j0 + key;
            int4 kv = make_int4(0, 0, 0, 0), vv = kv;
            if (kp >= 0 && kp <= plast) {
                const int slot = swa ? kp % SWA_RING : kp;
                kv = *reinterpret_cast<const int4*>(Kc + (size_t) slot * KVD + kvh * HD + seg);
                vv = *reinterpret_cast<const int4*>(Vc + (size_t) slot * KVD + kvh * HD + seg);
            }
            *reinterpret_cast<int4*>(Ks + key * LDK + seg) = kv;
            *reinterpret_cast<int4*>(Vs + key * LDK + seg) = vv;
        }
        const int dbase = pfirst - j0 - (FK - 1);
        for (int i = tid; i < 128 * NREL; i += 128) {
            const int idx = i / NREL, c = i % NREL;
            const int d = min(max(dbase + idx, 0), EXT);
            const float v = table[d * NREL + c];
            const half hi = __float2half(v);
            Th[idx * LDT + c] = hi; Tl[idx * LDT + c] = __float2half(v - __half2float(hi));
        }
        __syncthreads();
        float sc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                unsigned r[4];
                ldsm_x4(r, Ks + (np * 16 + (lane & 7) + (lane >> 4) * 8) * LDK + k * 16 + ((lane >> 3) & 1) * 8);
                mma16816(sc[2 * np], qf[k], r[0], r[1]);
                mma16816(sc[2 * np + 1], qf[k], r[2], r[3]);
            }
        }
        // bias: G[row][idx] for idx in [16*warp, 16*warp + 79) covers this warp's (i - j) offsets
        //   d_idx = (16 warp + row) - key + 63  ->  local idx = d_idx - 16 warp in [0, 78]
        const int ib = warp * 16;
#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {  // G columns [ib + 40 half_, +40) in 5 n8 tiles
            float g[5][4];
#pragma unroll
            for (int i = 0; i < 5; ++i) g[i][0] = g[i][1] = g[i][2] = g[i][3] = 0.f;
#pragma unroll
            for (int nt = 0; nt < 5; ++nt) {
                const int c0 = ib + half_ * 40 + nt * 8;
                unsigned th[2], tl[2];
                {
                    const half* bh = Th + (c0 + (lane & 7)) * LDT + ((lane >> 3) & 1) * 8;
                    const half* bl = Tl + (c0 + (lane & 7)) * LDT + ((lane >> 3) & 1) * 8;
                    unsigned a = (unsigned) __cvta_generic_to_shared(bh), b = (unsigned) __cvta_generic_to_shared(bl);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(th[0]), "=r"(th[1]) : "r"(a));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(tl[0]), "=r"(tl[1]) : "r"(b));
                }
                mma16816(g[nt], rh, th[0], th[1]);
                mma16816(g[nt], rh, tl[0], tl[1]);
                mma16816(g[nt], rl, th[0], th[1]);
            }
#pragma unroll
            for (int nt = 0; nt < 5; ++nt) {
                const int c = half_ * 40 + nt * 8 + tig * 2;
                G[gid * LDG + c] = g[nt][0]; G[gid * LDG + c + 1] = g[nt][1];
                G[(gid + 8) * LDG + c] = g[nt][2]; G[(gid + 8) * LDG + c + 1] = g[nt][3];
            }
        }
        __syncwarp();
        // scores: bias gather, sink, mask; row max
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = gid + (e >> 1) * 8, key = nt * 8 + tig * 2 + (e & 1);
                const int p = P.pos0() + t0 + warp * 16 + row, kp = j0 + key;
                const bool valid = warp * 16 + row < nq && kp >= 0 && kp <= p && (!swa || p - kp < NSWA);
                const float b = G[row * LDG + (row - key + FK - 1)];
                const float v = valid ? sc[nt][e] + b - ((e >> 1) ? sk1 : sk0) : -INFINITY;
                sc[nt][e] = v;
                mx[e >> 1] = fmaxf(mx[e >> 1], v);
            }
        }
        __syncwarp();
        float corr[2];
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 1));
            mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 2));
            const float mn = fmaxf(m[hr], mx[hr]);
            corr[hr] = mn == -INFINITY ? 1.f : __expf(m[hr] - mn);
            m[hr] = mn;
        }
        float rs[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int hr = e >> 1;
                const float pv = m[hr] == -INFINITY ? 0.f : __expf(sc[nt][e] - m[hr]);
                sc[nt][e] = pv; rs[hr] += pv;
            }
        }
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 1);
            rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 2);
            l[hr] = l[hr] * corr[hr] + rs[hr];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) { o[i][0] *= corr[0]; o[i][1] *= corr[0]; o[i][2] *= corr[1]; o[i][3] *= corr[1]; }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned a[4] = {pack2(sc[2 * kk][0], sc[2 * kk][1]), pack2(sc[2 * kk][2], sc[2 * kk][3]),
                             pack2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                unsigned r[4];
                ldsm_x4_t(r, Vs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDK + dp * 16 + (lane >> 4) * 8);
                mma16816(o[2 * dp], a, r[0], r[1]);
                mma16816(o[2 * dp + 1], a, r[2], r[3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int row = r0 + hr * 8;
        if (row >= nq) continue;
        const int t = t0 + row;
        const float M = fmaxf(m[hr], 0.f), f = __expf(m[hr] - M);
        const float inv = f / (l[hr] * f + __expf(-M));
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int d = dt * 8 + tig * 2 + c;
                const float gt = P.Y[(long) t * YLD + CAT_G + h * HD + d];
                P.oh[(long) t * QD + h * HD + d] = __float2half(o[dt][2 * hr + c] * inv / (1.f + __expf(-gt)));
            }
        }
    }
    (void) p1;
}

struct PGlueC {
    const float* post_conv_w; int slot; int push;
    int nblk; int blk[4];
    const float* query; const float* ffn_norm; int looped;
};
__global__ void __launch_bounds__(GT) k_pf_glue_c(Pre P, const float* conv, PGlueC g) {
    __shared__ float sh[25 * 5];
    const int t = blockIdx.x;
    const long TE = (long) P.T * E, o = (long) t * E;
    const float* ring = conv + (size_t) g.slot * CONV_RING * C_TOT + 2 * KVD;
    float c[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = threadIdx.x + GT * k;
        float win[4];
        const float cv = conv_chunk(P.oo, E, ring, t, P.pos0(), i, g.post_conv_w, win);
        const float att = (win[0] + cv) * rsqrtf(5.f);
        c[k] = g.push ? att : P.inpsa[o + i] + att;
    }
    store3(P.ffn_inp + o, c);
    float cn[3] = {c[0], c[1], c[2]};
    rms3(cn, sh);
    const float* blk[4];
    for (int i = 0; i < g.nblk; ++i) blk[i] = P.nb + g.blk[i] * TE + o;
    float xm[1][3];
    depth_mix<1>(blk, g.nblk, cn, g.query, xm, sh);
    if (g.looped) {
        store3(P.in4 + 3 * TE + o, xm[0]);
        float x[3] = {xm[0][0], xm[0][1], xm[0][2]}, mm[3];
        load3(mm, P.msg + 3 * TE + o);
        rms3(x, sh); rms3(mm, sh);
        half* a = P.ch + ((long) 3 * P.T + t) * 2 * E;
#pragma unroll
        for (int k = 0; k < 3; ++k) { a[threadIdx.x + GT * k] = __float2half(x[k]); a[E + threadIdx.x + GT * k] = __float2half(mm[k]); }
    } else {
        float x[3] = {xm[0][0], xm[0][1], xm[0][2]};
        rms3(x, sh, g.ffn_norm);
        store3(P.xf + o, x);
        store_h3(P.xhf + o, x);
    }
}

// router, RT tokens per block (router weights read once per RT tokens): sigmoid probs, top-8 by
// prob + bias, normalized weights (forced ids optional)
constexpr int RT = 4;
__global__ void __launch_bounds__(256) k_pf_router(Pre P, const float* __restrict__ W, const float* __restrict__ bias, int slot) {
    const int t0 = blockIdx.x * RT, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nt = min(RT, P.T - t0);
    __shared__ __align__(16) float xs[RT][E];
    __shared__ float pr[RT][NEXP];
    for (int i = threadIdx.x; i < RT * E; i += 256) xs[i / E][i % E] = i / E < nt ? P.xf[(long) (t0 + i / E) * E + i % E] : 0.f;
    __syncthreads();
    for (int r = warp; r < NEXP; r += 8) {
        const float4* w = reinterpret_cast<const float4*>(W + (size_t) r * E);
        float a[RT] = {};
#pragma unroll 6
        for (int i = 0; i < E / 4 / 32; ++i) {
            const float4 wv = __ldg(w + lane + 32 * i);
#pragma unroll
            for (int k = 0; k < RT; ++k) {
                const float4 xv = reinterpret_cast<const float4*>(xs[k])[lane + 32 * i];
                a[k] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
#pragma unroll
        for (int k = 0; k < RT; ++k) { a[k] = warp_sum(a[k]); if (lane == 0) pr[k][r] = 1.f / (1.f + __expf(-a[k])); }
    }
    __syncthreads();
    if (warp >= nt) return;
    const int t = t0 + warp;
    float sel[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) sel[j] = pr[warp][lane * 4 + j] + bias[lane * 4 + j];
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
    if (P.forced) {
#pragma unroll
        for (int k = 0; k < TOPK; ++k) ids[k] = P.forced[((long) slot * P.T + t) * TOPK + k];
    }
    if (lane == 0) {
        float w8[TOPK], sum = 0.f;
        for (int k = 0; k < TOPK; ++k) { w8[k] = pr[warp][ids[k]]; sum += w8[k]; }
        for (int k = 0; k < TOPK; ++k) { P.ids[t * TOPK + k] = ids[k]; P.wts[t * TOPK + k] = w8[k] / (sum + 1e-20f) * W_SCALE; }
    }
}

// router in two kernels (same arithmetic per (token, expert) dot as k_pf_router: lane l sums the float4 pairs
// l + 32 i in order, then a butterfly). k_pf_router_p: block = 8 tokens x 16 experts, 4 warps x (4 experts x 8
// tokens) register tiles, so each weight float4 is used for 8 tokens and each activation float4 for 4 experts.
constexpr int RPT = 8, RPE = 16;
__global__ void __launch_bounds__(128) k_pf_router_p(Pre P, const float* __restrict__ W) {
    const int t0 = blockIdx.x * RPT, e0 = blockIdx.y * RPE + (threadIdx.x >> 5) * 4, lane = threadIdx.x & 31;
    const int nt = min(RPT, P.T - t0);
    const float4* x[RPT];
#pragma unroll
    for (int k = 0; k < RPT; ++k) x[k] = reinterpret_cast<const float4*>(P.xf + (long) (t0 + min(k, nt - 1)) * E);
    const float4* w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = reinterpret_cast<const float4*>(W + (size_t) (e0 + j) * E);
    float a[4][RPT] = {};
#pragma unroll 2
    for (int i = 0; i < E / 4 / 32; ++i) {
        float4 wv[4], xv[RPT];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = __ldg(w[j] + lane + 32 * i);
#pragma unroll
        for (int k = 0; k < RPT; ++k) xv[k] = __ldg(x[k] + lane + 32 * i);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < RPT; ++k) a[j][k] += wv[j].x * xv[k].x + wv[j].y * xv[k].y + wv[j].z * xv[k].z + wv[j].w * xv[k].w;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < RPT; ++k) {
            const float v = warp_sum(a[j][k]);
            if (lane == 0 && k < nt) P.rp[(long) (t0 + k) * NEXP + e0 + j] = 1.f / (1.f + __expf(-v));
        }
}
// top-8 by prob + bias, normalized weights (forced ids optional); one warp per token
__global__ void __launch_bounds__(256) k_pf_topk(Pre P, const float* __restrict__ bias, int slot) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= P.T) return;
    const float* pr = P.rp + (long) t * NEXP;
    float sel[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) sel[j] = pr[lane * 4 + j] + bias[lane * 4 + j];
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
    if (P.forced) {
#pragma unroll
        for (int k = 0; k < TOPK; ++k) ids[k] = P.forced[((long) slot * P.T + t) * TOPK + k];
    }
    if (lane == 0) {
        float w8[TOPK], sum = 0.f;
        for (int k = 0; k < TOPK; ++k) { w8[k] = pr[ids[k]]; sum += w8[k]; }
        for (int k = 0; k < TOPK; ++k) { P.ids[t * TOPK + k] = ids[k]; P.wts[t * TOPK + k] = w8[k] / (sum + 1e-20f) * W_SCALE; }
    }
}

// deterministic grouping of (token, slot) pairs by expert, in pair order (token, then slot) within an expert;
// job list of <= jb pairs per job (jb = the expert GEMMs' token tile). One block of 1024 threads: counts by
// shared-memory atomics, then rounds of 1024 pairs, each pair's rank among the equal ids of its warp from
// __match_any_sync, the warps of a round ordered by a per-expert scan. Same perm / pidx / jobs as a serial pass.
constexpr int GRP_T = 1024;
__global__ void __launch_bounds__(GRP_T) k_pf_group(Pre P, int jb) {
    __shared__ int cnt[NEXP], run[NEXP];
    __shared__ int wc[GRP_T / 32][NEXP];
    const int n = P.T * TOPK, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < NEXP) cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += GRP_T) atomicAdd(&cnt[P.ids[i]], 1);
    __syncthreads();
    if (tid == 0) {
        int a = 0, j = 0;
        for (int x = 0; x < NEXP; ++x) {
            const int c = cnt[x];
            for (int q = 0; q * jb < c; ++q) P.jobs[j + q] = make_int4(x, a + q * jb, min(jb, c - q * jb), 0);
            run[x] = a; a += c; j += (c + jb - 1) / jb;
        }
        *P.njobs = j;
    }
    for (int b = 0; b < n; b += GRP_T) {
        for (int x = tid; x < GRP_T / 32 * NEXP; x += GRP_T) (&wc[0][0])[x] = 0;
        __syncthreads();
        const int i = b + tid;
        const int e = i < n ? P.ids[i] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        const int rank = __popc(peers & ((1u << lane) - 1u));
        if (e >= 0 && rank == 0) wc[warp][e] = __popc(peers);
        __syncthreads();
        if (tid < NEXP) {
            int base = run[tid];
            for (int w = 0; w < GRP_T / 32; ++w) { const int c = wc[w][tid]; wc[w][tid] = base; base += c; }
            run[tid] = base;
        }
        __syncthreads();
        if (e >= 0) { const int pos = wc[warp][e] + rank; P.perm[pos] = i / TOPK; P.pidx[i] = pos; }
        __syncthreads();
    }
}

// raw FFN-out conv input per token: sum over slots in fixed order of weight * down row
__global__ void __launch_bounds__(GT) k_pf_combine(Pre P) {
    const int t = blockIdx.x;
    int pi[TOPK]; float w[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) { pi[k] = P.pidx[t * TOPK + k]; w[k] = P.wts[t * TOPK + k]; }
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
        const int i = threadIdx.x + GT * kk;
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) a += w[k] * P.dout[(long) pi[k] * E + i];
        P.yraw[(long) t * E + i] = a;
    }
}

// last visit's FFN finish + output mix + norm for tokens t >= t_first (rows t - t_first of rh)
struct PFinal { const float* prev_conv_w; int prev_slot; int blk[4]; const float* query; const float* norm; int t_first; };
__global__ void __launch_bounds__(GT) k_pf_final(Pre P, const float* conv, PFinal g) {
    __shared__ float sh[25 * 5];
    const int t = g.t_first + blockIdx.x;
    const long TE = (long) P.T * E, o = (long) t * E;
    float c[3];
    pf_finish_ffn(P, conv, g.prev_conv_w, g.prev_slot, t, c);
    if (P.dump) store3(P.dump + (size_t) g.prev_slot * TE + o, c);
    rms3(c, sh);
    const float* blk[4];
    for (int i = 0; i < 4; ++i) blk[i] = P.nb + g.blk[i] * TE + o;
    float x[1][3];
    depth_mix<1>(blk, 4, c, g.query, x, sh);
    float y[3] = {x[0][0], x[0][1], x[0][2]};
    rms3(y, sh, g.norm);
    store3(P.resnorm + (long) blockIdx.x * E, y);
    store_h3(P.rh + (long) blockIdx.x * E, y);
}

}  // namespace pf
}  // namespace ink

namespace ink {
namespace pf {
// ------------------------------------------------------------------------------------------ few-row path
// Skinny matvec for 1..8 activation rows (f16 [nr][K]): weights stream once in the decode plane layout
// (mv.cuh tiles); each 16 B chunk is dequantized once and applied to every row. Dense, grouped-expert
// (jobs from k_pf_group; SiTU epilogue for gate_up) and softcapped-head variants.
constexpr int SR = 8;  // max rows

template <int K>
__device__ __forceinline__ void xdot16(const half* X, int ldx, int nr, int k0, const float (&w)[16], float (&a)[SR]) {
#pragma unroll
    for (int r = 0; r < SR; ++r) {
        if (r >= nr) break;
        const int4* xp = reinterpret_cast<const int4*>(X + (long) r * ldx + k0);
        const int4 u0 = xp[0], u1 = xp[1];  // global or shared
        const half2* h0 = reinterpret_cast<const half2*>(&u0); const half2* h1 = reinterpret_cast<const half2*>(&u1);
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __half22float2(h0[i]), f1 = __half22float2(h1[i]);
            s += w[2 * i] * f0.x + w[2 * i + 1] * f0.y + w[8 + 2 * i] * f1.x + w[8 + 2 * i + 1] * f1.y;
        }
        a[r] += s;
    }
}

// dequantize chunk kc of a tile and accumulate its dot with each activation row into a[]
template <class F, int K> struct SkinnyDot {  // formats with 32 contiguous values per chunk (mv.cuh deq32)
    static __device__ __forceinline__ void run(const typename F::R& r, int kc, const half* X, int ldx, int nr, float (&a)[SR]) {
        float w[32];
        F::deq32(r, kc, w);
        float w0[16], w1[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) { w0[i] = w[i]; w1[i] = w[16 + i]; }
        xdot16<K>(X, ldx, nr, kc * 32, w0, a);
        xdot16<K>(X, ldx, nr, kc * 32 + 16, w1, a);
    }
};
template <int K> struct SkinnyDot<mv::FQ8<K>, K> {
    static __device__ __forceinline__ void run(const typename mv::FQ8<K>::R& r, int kc, const half* X, int ldx, int nr, float (&a)[SR]) {
        const float d = __half2float(r.s);
        const int c[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
        float w[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = d * (float) (int8_t) ((c[i >> 2] >> (8 * (i & 3))) & 0xFF);
        xdot16<K>(X, ldx, nr, kc * 16, w, a);
    }
};
template <int K> struct SkinnyDot<mv::FQ4K<K>, K> {
    static __device__ __forceinline__ void run(const typename mv::FQ4K<K>::R& r, int kc, const half* X, int ldx, int nr, float (&a)[SR]) {
        const int sb = kc >> 3, g = (kc & 7) >> 1, h = kc & 1;
        const unsigned A = (unsigned) r.m.y, B = (unsigned) r.m.z, C = (unsigned) r.m.w;
        const int sh0 = 8 * ((2 * g) & 3), sh1 = sh0 + 8;
        const unsigned a0 = (A >> sh0) & 0xFF, b0 = (B >> sh0) & 0xFF, c0 = (C >> sh0) & 0xFF;
        const unsigned a1 = (A >> sh1) & 0xFF, b1 = (B >> sh1) & 0xFF, c1 = (C >> sh1) & 0xFF;
        const bool lo = g < 2;
        const int sc0 = lo ? (a0 & 63) : ((c0 & 0xF) | ((a0 >> 6) << 4)), m0 = lo ? (b0 & 63) : ((c0 >> 4) | ((b0 >> 6) << 4));
        const int sc1 = lo ? (a1 & 63) : ((c1 & 0xF) | ((a1 >> 6) << 4)), m1 = lo ? (b1 & 63) : ((c1 >> 4) | ((b1 >> 6) << 4));
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&r.m.x));
        const float d0 = dm.x * sc0, n0 = dm.y * m0, d1 = dm.x * sc1, n1 = dm.y * m1;
        const int c[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
        float wl[16], wh[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int b = (c[i >> 2] >> (8 * (i & 3))) & 0xFF;
            wl[i] = d0 * (float) (b & 0xF) - n0; wh[i] = d1 * (float) (b >> 4) - n1;
        }
        const int k0 = sb * 256 + g * 64 + h * 16;
        xdot16<K>(X, ldx, nr, k0, wl, a);
        xdot16<K>(X, ldx, nr, k0 + 32, wh, a);
    }
};
template <int K> struct SkinnyDot<mv::FQ50<K>, K> {
    static __device__ __forceinline__ void run(const typename mv::FQ50<K>::R& r, int kc, const half* X, int ldx, int nr, float (&a)[SR]) {
        const float d = __half2float(r.d);
        const int c[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
        float wl[16], wh[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int b = (c[j >> 2] >> (8 * (j & 3))) & 0xFF;
            wl[j] = d * (float) ((int) ((b & 0xF) | (((r.h >> j) & 1) << 4)) - 16);
            wh[j] = d * (float) ((int) ((b >> 4) | (((r.h >> (j + 16)) & 1) << 4)) - 16);
        }
        xdot16<K>(X, ldx, nr, kc * 32, wl, a);
        xdot16<K>(X, ldx, nr, kc * 32 + 16, wh, a);
    }
};

struct SkP {
    long row0; int M;          // weight row offset (dense) and rows
    const half* X; int ldx; const int* gather; int nr;
    float* Y; int ldy; half* act; int epi;
    const int4* jobs; const int* njobs; int rows_per_exp;
    const float* es;           // grouped: per-expert output scale or nullptr
};

template <class F, int K, int RPW, int NW>
__global__ void __launch_bounds__(NW * 32) k_skinny(F f, SkP p) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * NW + warp;
    if (wg * RPW >= p.M) return;
    long wbase = p.row0; int nr = p.nr, out0 = 0;
    float esc = 1.f;
    const half* X = p.X;
    __shared__ __align__(16) half xs[K == E ? SR * E : 8];  // gathered rows (grouped gate_up only)
    if (p.jobs) {
        if ((int) blockIdx.y >= *p.njobs) return;
        const int4 j = p.jobs[blockIdx.y];
        wbase += (long) j.x * p.rows_per_exp; nr = j.z; out0 = j.y;
        if (p.es) esc = p.es[j.x];
        if (p.gather) {  // copy the job's activation rows into shared memory
            for (int i = threadIdx.x; i < nr * K / 8; i += NW * 32) {
                const int r = i / (K / 8), c = i % (K / 8);
                reinterpret_cast<int4*>(xs + r * K)[c] = reinterpret_cast<const int4*>(p.X + (long) p.gather[out0 + r] * p.ldx)[c];
            }
            __syncthreads();
            X = xs;
        } else X = p.X + (long) out0 * p.ldx;
    }
    const int ldx = (p.jobs && p.gather) ? K : p.ldx;
    constexpr int CPR = F::CPR, ITER = RPW * CPR / 32;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, K, RPW>(f, wbase + (long) wg * RPW, t);
    float acc[RPW][SR];
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < SR; ++r) acc[i][r] = 0.f;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
        const int c = lane + 32 * it, rl = c / CPR;
        float a[SR] = {};
        SkinnyDot<F, K>::run(t.r[it], c % CPR, X, ldx, nr, a);
        const int lo = (32 * it) / CPR, hi = (32 * it + 31) / CPR;
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (i >= lo && i <= hi && rl == i)
#pragma unroll
                for (int r = 0; r < SR; ++r) acc[i][r] += a[r];
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < SR; ++r) {
            if (r >= nr) break;
            acc[i][r] = esc * warp_sum(acc[i][r]);
        }
    const int row0 = wg * RPW;
    if (p.epi == EPI_SITU) {  // rows [g g u u]: 2 activations per warp per token
        if (lane < 2 * SR) {
            const int r = lane >> 1, hlf = lane & 1;
            if (r < nr) {
                float g = 0.f, u = 0.f;
#pragma unroll
                for (int rr = 0; rr < SR; ++rr) if (rr == r) { g = hlf ? acc[1][rr] : acc[0][rr]; u = hlf ? acc[3 % RPW][rr] : acc[2 % RPW][rr]; }
                p.act[(long) (out0 + r) * FF + 2 * wg + hlf] = __float2half(SITU_B * tanhf(g / SITU_B) / (1.f + __expf(-g)) * SITU_LB * tanhf(u / SITU_LB));
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < SR; ++r) {
            if (r >= nr) break;
            if (lane == (i * SR + r) % 32) {
                const int m = row0 + i;
                if (p.epi == EPI_SOFTCAP) { if (m < VOCAB) p.Y[(long) r * p.ldy + m] = SOFTCAP * tanhf(acc[i][r] / SOFTCAP); }
                else if (m < p.M) p.Y[(long) (out0 + r) * p.ldy + m] = acc[i][r];
            }
        }
}

// ------------------------------------------------------------------------------------------ few-row path, q8_1
// The decode path's arithmetic for calls of up to 8 rows: activations quantized to q8_1 per row (as decode
// does), weights through the formats' dp4a dot(); every staged weight tile is dotted against all rows of the
// call. A row's result is computed the same way whatever the number of rows in the call.
// q8_1 row stride, padded to 16 B (K = 64 gives 72 B otherwise: misaligned int4 loads)
__host__ __device__ constexpr int act_bytes(int K) { return (K + K / 8 + 15) / 16 * 16; }
// rows of f16 X [n][ldx] (row r at X + map(r) * ldx) -> q8_1 rows A [n][act_bytes(K)]; grid (n, K/32), 32 threads
__global__ void k_q8rows(const half* __restrict__ X, int ldx, int K, int8_t* __restrict__ A) {
    const int r = blockIdx.x, g = blockIdx.y, lane = threadIdx.x;
    const float v = __half2float(X[(long) r * ldx + g * 32 + lane]);
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.f;
    const int q = amax == 0.f ? 0 : (int) roundf(v / d);
    const float sum = warp_sum((float) q);
    int8_t* a = A + (long) r * act_bytes(K);
    a[g * 32 + lane] = (int8_t) q;
    if (lane == 0) reinterpret_cast<half2*>(a + K)[g] = __floats2half2_rn(d, d * sum);
}
struct RowP {
    long row0; int M;               // weight row offset (dense) and rows
    const int8_t* A; const int* gather; int nr;  // q8_1 activation rows (act_bytes(K) apart), gu: gather[p] = row
    float* Y; int ldy; half* act; int epi;
    const int4* jobs; const int* njobs; int rows_per_exp;
    const float* es;
};
template <class F, int K, int RPW, int NW, int NR>
__global__ void __launch_bounds__(NW * 32) k_rows(F f, RowP p) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * NW + warp;
    if (wg * RPW >= p.M) return;
    long wbase = p.row0; int nr = p.nr, out0 = 0;
    float esc = 1.f;
    if (p.jobs) {
        if ((int) blockIdx.y >= *p.njobs) return;
        const int4 j = p.jobs[blockIdx.y];
        wbase += (long) j.x * p.rows_per_exp; nr = j.z; out0 = j.y;
        if (p.es) esc = p.es[j.x];
    }
    const int8_t* ar[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int src = r < nr ? (p.gather ? p.gather[out0 + r] : out0 + r) : 0;
        ar[r] = p.A + (long) src * act_bytes(K);
    }
    constexpr int CPR = F::CPR, ITER = RPW * CPR / 32;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, K, RPW>(f, wbase + (long) wg * RPW, t);
    float acc[RPW][NR];
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r) acc[i][r] = 0.f;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
        const int c = lane + 32 * it, rl = c / CPR;
        const int lo = (32 * it) / CPR, hi = (32 * it + 31) / CPR;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r >= nr) break;
            const float v = f.dot(t.r[it], mv::Act<K>{ar[r]}, c % CPR);
#pragma unroll
            for (int i = 0; i < RPW; ++i)
                if (i >= lo && i <= hi) acc[i][r] += (rl == i) ? v : 0.f;
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r >= nr) break;
#pragma unroll
            for (int o = 16; o; o >>= 1) acc[i][r] += __shfl_xor_sync(0xffffffffu, acc[i][r], o);
            acc[i][r] *= esc;
        }
    const int row0 = wg * RPW;
    if (p.epi == EPI_SITU) {  // rows [g g u u]: 2 activations per warp per row of the call
        if (lane < 2 * NR) {
            const int r = lane >> 1, hlf = lane & 1;
            if (r < nr) {
                float g = 0.f, u = 0.f;
#pragma unroll
                for (int rr = 0; rr < NR; ++rr) if (rr == r) { g = hlf ? acc[1][rr] : acc[0][rr]; u = hlf ? acc[3 % RPW][rr] : acc[2 % RPW][rr]; }
                p.act[(long) (out0 + r) * FF + 2 * wg + hlf] = __float2half(SITU_B * tanhf(g / SITU_B) / (1.f + __expf(-g)) * SITU_LB * tanhf(u / SITU_LB));
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r >= nr) break;
            if (lane == (i * NR + r) % 32) {
                const int m = row0 + i;
                if (p.epi == EPI_SOFTCAP) { if (m < VOCAB) p.Y[(long) r * p.ldy + m] = SOFTCAP * tanhf(acc[i][r] / SOFTCAP); }
                else if (m < p.M) p.Y[(long) (out0 + r) * p.ldy + m] = acc[i][r];
            }
        }
}

}  // namespace pf
}  // namespace ink
