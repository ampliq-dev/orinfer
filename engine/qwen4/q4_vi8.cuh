// q4_vi8.cuh — opt-in int8 tensor-core verify path for R > 1 (--vi8 dense|expert|all).
//
// Dense stages: Q8_0 weight codes stay in their int8 plane, activations are the decode q8_1 buffers
// (int8 codes + half2(d, d*sum) per 32 values), mma.sync m16n8k32 s8xs8->s32 per 32-value group and the
// per-group weight/activation scales are applied in the f32 epilogue. Weight tiles (64 rows x 128 k) are
// staged with coalesced 16-byte cp.async double buffering. W_di uses a 4-way split-K block, W_up is fused
// with the sigmoid mix + q8_1 requantization, and the output projection writes s.m followed by a combine
// kernel. The default decode path stays untouched.
#pragma once

namespace vi8 {

struct ActQ8 {
    const int8_t* codes;   // row base
    int stride;            // bytes between rows
    const half2* ds;       // per-32-group scales (low = d, high = d * sum(q))
    int ds_stride;         // half2 per row
};
__device__ __forceinline__ ActQ8 act_q8_dev(const int8_t* p, int stride, int K) {
    return ActQ8{p, stride, reinterpret_cast<const half2*>(p + K), stride / 4};
}

__device__ __forceinline__ void mma_i8(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(a), "l"(src), "r"(ok ? 8 : 0));
}
__device__ __forceinline__ float silu_v(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigm_v(float x) { return 1.f / (1.f + expf(-x)); }

struct Ctx { int8_t* zq = nullptr; float* part = nullptr; };
inline Ctx& ctx() { static Ctx c; return c; }
inline void init_ctx() {
    if (ctx().zq) return;
    CK(cudaMalloc(&ctx().zq, (size_t) RMAX * ACT_L));
    CK(cudaMemset(ctx().zq, 0, (size_t) RMAX * ACT_L));
    CK(cudaMalloc(&ctx().part, (size_t) 8 * RMAX * E * sizeof(float)));
    CK(cudaMemset(ctx().part, 0, (size_t) 8 * RMAX * E * sizeof(float)));
}

template <int K>
__device__ __forceinline__ void store_tile(const float (&acc)[4], int row0, int M, int R, float* Y, int ldy, float scale) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int c0 = 2 * tig, c1 = c0 + 1;
    if (row0 + gid < M) {
        if (c0 < R) Y[(size_t) c0 * ldy + row0 + gid] = acc[0] * scale;
        if (c1 < R) Y[(size_t) c1 * ldy + row0 + gid] = acc[1] * scale;
    }
    if (row0 + gid + 8 < M) {
        if (c0 < R) Y[(size_t) c0 * ldy + row0 + gid + 8] = acc[2] * scale;
        if (c1 < R) Y[(size_t) c1 * ldy + row0 + gid + 8] = acc[3] * scale;
    }
}

// shared-staged Q8_0 dense core: block = 4 warps x 16 rows = 64 rows, K split over KSPLIT grid.y blocks.
// Weight tiles 64 rows x 128 k (16B cp.async, padded stride 144) and activation q8_1 tiles are double buffered.
template <int K, int KSPLIT>
__device__ __forceinline__ void dense_core(WQ w, ActQ8 x, int M, int R, float* Y, int ldy, float scale) {
    constexpr int BM = 64, NW = 4, GT = 128, BK = 128, LDS = 144;
    constexpr int NST_TOT = K / BK, NST = NST_TOT / KSPLIT;
    __shared__ __align__(16) int8_t Wsh[2][BM][LDS];
    __shared__ __align__(16) int8_t Xsh[2][8][LDS];
    __shared__ __align__(16) half2 Xsc[2][8][4];
    __shared__ __align__(8) half Wsc[2][BM][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int split = KSPLIT > 1 ? blockIdx.y : 0;
    const int st0 = split * NST;
    const int m0 = blockIdx.x * BM;
    const int8_t* wc = (const int8_t*) w.p[0];
    const half* ws = (const half*) w.p[1];
    constexpr int G = K / 32;
    const int c0 = 2 * tig, c1 = c0 + 1;
    const bool tok_b = gid < R, tk0 = c0 < R, tk1 = c1 < R;
    auto issue = [&](int ls, int buf) {
        const int gs = st0 + ls;
        if (tid < 64) {
            const int r = tid;
            const bool ok = m0 + r < M;
            const int row = min(m0 + r, M - 1);
            cp8(&Wsc[buf][r][0], ws + (size_t) row * G + gs * 4, ok);
        }
        for (int j = 0; j < 4; ++j) {
            const int id = tid + GT * j, r = id >> 3, ch = id & 7;
            const bool ok = m0 + r < M;
            const int row = min(m0 + r, M - 1);
            cp16(&Wsh[buf][r][ch * 16], wc + (size_t) row * K + gs * BK + ch * 16, ok);
        }
        if (tid < R * 8) {
            const int r = tid >> 3, ch = tid & 7;
            cp16(&Xsh[buf][r][ch * 16], x.codes + (size_t) r * x.stride + gs * BK + ch * 16, true);
        }
        if (tid < R) cp16(&Xsc[buf][tid][0], x.ds + (size_t) tid * x.ds_stride + gs * 4, true);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    issue(0, 0);
    if (NST > 1) issue(1, 1);
#pragma unroll 1
    for (int ls = 0; ls < NST; ++ls) {
        if (ls + 1 < NST) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int buf = ls & 1;
        const int rl0 = warp * 16 + gid, rl1 = rl0 + 8;
        const int8_t* w0 = Wsh[buf][rl0];
        const int8_t* w1 = Wsh[buf][rl1];
        const int8_t* xb = Xsh[buf][min(gid, R - 1)];
        const half2* xs0 = &Xsc[buf][min(c0, R - 1)][0];
        const half2* xs1 = &Xsc[buf][min(c1, R - 1)][0];
#pragma unroll
        for (int gl = 0; gl < 4; ++gl) {
            const int ko = gl * 32;
            const unsigned a0 = *reinterpret_cast<const unsigned*>(w0 + ko + 4 * tig);
            const unsigned a1 = *reinterpret_cast<const unsigned*>(w1 + ko + 4 * tig);
            const unsigned a2 = *reinterpret_cast<const unsigned*>(w0 + ko + 16 + 4 * tig);
            const unsigned a3 = *reinterpret_cast<const unsigned*>(w1 + ko + 16 + 4 * tig);
            unsigned b0 = 0, b1 = 0;
            if (tok_b) {
                b0 = *reinterpret_cast<const unsigned*>(xb + ko + 4 * tig);
                b1 = *reinterpret_cast<const unsigned*>(xb + ko + 16 + 4 * tig);
            }
            const float da0 = tk0 ? __low2float(xs0[gl]) : 0.f;
            const float da1 = tk1 ? __low2float(xs1[gl]) : 0.f;
            const float dw0 = __half2float(Wsc[buf][rl0][gl]);
            const float dw1 = __half2float(Wsc[buf][rl1][gl]);
            const unsigned a[4] = {a0, a1, a2, a3};
            int iv[4] = {0, 0, 0, 0};
            mma_i8(iv, a, b0, b1);
            acc[0] = __fmaf_rn((float) iv[0], dw0 * da0, acc[0]);
            acc[1] = __fmaf_rn((float) iv[1], dw0 * da1, acc[1]);
            acc[2] = __fmaf_rn((float) iv[2], dw1 * da0, acc[2]);
            acc[3] = __fmaf_rn((float) iv[3], dw1 * da1, acc[3]);
        }
        __syncthreads();
        if (ls + 2 < NST) issue(ls + 2, buf);
    }
    if constexpr (KSPLIT > 1) store_tile<K>(acc, m0 + warp * 16, M, R, Y + (size_t) split * RMAX * ldy, ldy, scale);
    else store_tile<K>(acc, m0 + warp * 16, M, R, Y, ldy, scale);
}

template <int K>
__global__ void __launch_bounds__(128) k_vi8_q8s(WQ w, ActQ8 x, int M, int R, float* Y, int ldy, float scale) {
    dense_core<K, 1>(w, x, M, R, Y, ldy, scale);
}
template <int K, int NSPLIT>
__global__ void __launch_bounds__(128) k_vi8_q8s_split(WQ w, ActQ8 x, int M, int R, float* Y, int ldy) {
    dense_core<K, NSPLIT>(w, x, M, R, Y, ldy, 1.f);
}
__global__ void k_vi8_reduce(const float* __restrict__ part, int M, int R, float* Y, int ldy, float scale, int nsplit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * R) return;
    const int row = idx % M, tok = idx / M;
    float v = 0.f;
    for (int s = 0; s < nsplit; ++s) v += part[((size_t) s * RMAX + tok) * ldy + row];
    Y[(size_t) tok * ldy + row] = v * scale;
}

// staged dense dual Q8_0 gate/up + f32 SwiGLU (shared expert): block = 4 warps x 8 output rows = 32 rows;
// weight tiles hold 32 gate rows then 32 up rows per k-stage, cp.async double buffered.
template <int K>
__global__ void __launch_bounds__(128) k_vi8_q8_dual_swiglu(WQ gate, WQ up, ActQ8 x, int M, int R, float* Y, int ldy, int yrow0) {
    constexpr int BK = 128, LDS = 144, NST = K / BK, G = K / 32;
    __shared__ __align__(16) int8_t Wsh[2][64][LDS];
    __shared__ __align__(16) int8_t Xsh[2][8][LDS];
    __shared__ __align__(16) half2 Xsc[2][8][4];
    __shared__ __align__(8) half Wsc[2][64][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int m0 = blockIdx.x * 32;
    const int8_t* gc = (const int8_t*) gate.p[0];
    const int8_t* uc = (const int8_t*) up.p[0];
    const half* gs = (const half*) gate.p[1];
    const half* us = (const half*) up.p[1];
    const int c0 = 2 * tig, c1 = c0 + 1;
    const bool tok_b = gid < R, tk0 = c0 < R, tk1 = c1 < R;
    auto issue = [&](int st, int buf) {
        for (int j = 0; j < 4; ++j) {
            const int id = tid + 128 * j, r = id >> 3, ch = id & 7;
            const bool up = r >= 32;
            const int lr = r & 31, row = m0 + lr;
            if (row < M) {
                cp16(&Wsh[buf][r][ch * 16], (up ? uc : gc) + (size_t) row * K + st * BK + ch * 16, true);
            }
        }
        if (tid < 32) {
            const int row = m0 + tid;
            const bool ok = row < M;
            cp8(&Wsc[buf][tid][0], gs + (size_t) min(row, M - 1) * G + st * 4, ok);
            cp8(&Wsc[buf][32 + tid][0], us + (size_t) min(row, M - 1) * G + st * 4, ok);
        }
        if (tid < R * 8) {
            const int r = tid >> 3, ch = tid & 7;
            cp16(&Xsh[buf][r][ch * 16], x.codes + (size_t) r * x.stride + st * BK + ch * 16, true);
        }
        if (tid < R) cp16(&Xsc[buf][tid][0], x.ds + (size_t) tid * x.ds_stride + st * 4, true);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float ag[4] = {0.f, 0.f, 0.f, 0.f}, au[4] = {0.f, 0.f, 0.f, 0.f};
    issue(0, 0);
    if (NST > 1) issue(1, 1);
#pragma unroll 1
    for (int st = 0; st < NST; ++st) {
        if (st + 1 < NST) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int buf = st & 1;
        const int rg = warp * 8 + gid, ru = 32 + rg;
        const int8_t* wg = Wsh[buf][rg];
        const int8_t* wu = Wsh[buf][ru];
        const int8_t* xb = Xsh[buf][min(gid, R - 1)];
        const half2* xs0 = &Xsc[buf][min(c0, R - 1)][0];
        const half2* xs1 = &Xsc[buf][min(c1, R - 1)][0];
#pragma unroll
        for (int gl = 0; gl < 4; ++gl) {
            const int ko = gl * 32;
            const unsigned a0 = *reinterpret_cast<const unsigned*>(wg + ko + 4 * tig);
            const unsigned a1 = *reinterpret_cast<const unsigned*>(wu + ko + 4 * tig);
            const unsigned a2 = *reinterpret_cast<const unsigned*>(wg + ko + 16 + 4 * tig);
            const unsigned a3 = *reinterpret_cast<const unsigned*>(wu + ko + 16 + 4 * tig);
            unsigned b0 = 0, b1 = 0;
            if (tok_b) {
                b0 = *reinterpret_cast<const unsigned*>(xb + ko + 4 * tig);
                b1 = *reinterpret_cast<const unsigned*>(xb + ko + 16 + 4 * tig);
            }
            const float da0 = tk0 ? __low2float(xs0[gl]) : 0.f;
            const float da1 = tk1 ? __low2float(xs1[gl]) : 0.f;
            const float dg = __half2float(Wsc[buf][rg][gl]);
            const float du = __half2float(Wsc[buf][ru][gl]);
            const unsigned a[4] = {a0, a1, a2, a3};
            int iv[4] = {0, 0, 0, 0};
            mma_i8(iv, a, b0, b1);
            ag[0] = __fmaf_rn((float) iv[0], dg * da0, ag[0]);
            ag[1] = __fmaf_rn((float) iv[1], dg * da1, ag[1]);
            au[0] = __fmaf_rn((float) iv[2], du * da0, au[0]);
            au[1] = __fmaf_rn((float) iv[3], du * da1, au[1]);
        }
        __syncthreads();
        if (st + 2 < NST) issue(st + 2, buf);
    }
    const int row = m0 + warp * 8 + gid;
    if (row < M) {
        if (tk0) Y[(size_t) (yrow0 + c0) * ldy + row] = __fmul_rn(__fdiv_rn(ag[0], __fadd_rn(1.f, expf(-ag[0]))), au[0]);
        if (tk1) Y[(size_t) (yrow0 + c1) * ldy + row] = __fmul_rn(__fdiv_rn(ag[1], __fadd_rn(1.f, expf(-ag[1]))), au[1]);
    }
}

// z = silu(lo[0:HC_LR]) -> q8_1 rows [R][ACT_L]
__global__ void __launch_bounds__(256) k_vi8_quant_z(const float* __restrict__ lo, int R, int8_t* __restrict__ zq) {
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (r >= R) return;
    const float v = silu_v(lo[(size_t) r * S_LO + warp * 32 + lane]);
    q8_group(zq + (size_t) r * ACT_L, HC_LR, warp, v);
}

// fused staged W_up (HCD rows x HC_LR) int8 GEMM + sigmoid mix -> xnf[R][E] + actE q8_1.
// block = E/32 columns, 4 warps = 4 streams; weights of 4 streams x 32 rows x 256 are staged once via cp.async.
__global__ void __launch_bounds__(128) k_vi8_hc_up(WQ up, const int8_t* __restrict__ zq, const float* __restrict__ xn,
                                                   float* __restrict__ xnf, int8_t* __restrict__ actE, int R) {
    constexpr int LDSW = 272;  // 256 code bytes + 16 pad (bank-conflict-free)
    __shared__ __align__(16) int8_t Wsh[128][LDSW];
    __shared__ __align__(16) half Wsc[128][8];
    __shared__ float gate_sh[HC][8][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int i0 = blockIdx.x * 32;
    const int8_t* wc = (const int8_t*) up.p[0];
    const half* ws = (const half*) up.p[1];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int id = tid + 128 * j, row = id >> 4, ch = id & 15;
        const int st = row >> 5, lr = row & 31;
        const int rowg = st * E + i0 + lr;
        cp16(&Wsh[row][ch * 16], wc + (size_t) rowg * HC_LR + ch * 16, true);
    }
    {
        const int row = tid, st = row >> 5, lr = row & 31;
        const int rowg = st * E + i0 + lr;
        cp16(&Wsc[row][0], ws + (size_t) rowg * (HC_LR / 32), true);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int c0 = 2 * tig, c1 = c0 + 1;
    const bool tok_b = gid < R, tk0 = c0 < R, tk1 = c1 < R;
    const int8_t* xb = zq + (size_t) min(gid, R - 1) * ACT_L;
    const half2* xs0 = reinterpret_cast<const half2*>(zq + HC_LR) + (size_t) min(c0, R - 1) * (ACT_L / 4);
    const half2* xs1 = reinterpret_cast<const half2*>(zq + HC_LR) + (size_t) min(c1, R - 1) * (ACT_L / 4);
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int base = warp * 32 + tile * 16;
        const int ra = base + gid, rb = ra + 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int g = 0; g < HC_LR / 32; ++g) {
            const int ko = g * 32;
            const unsigned a0 = *reinterpret_cast<const unsigned*>(&Wsh[ra][ko + 4 * tig]);
            const unsigned a1 = *reinterpret_cast<const unsigned*>(&Wsh[rb][ko + 4 * tig]);
            const unsigned a2 = *reinterpret_cast<const unsigned*>(&Wsh[ra][ko + 16 + 4 * tig]);
            const unsigned a3 = *reinterpret_cast<const unsigned*>(&Wsh[rb][ko + 16 + 4 * tig]);
            unsigned b0 = 0, b1 = 0;
            if (tok_b) {
                b0 = __ldg(reinterpret_cast<const int*>(xb + ko + 4 * tig));
                b1 = __ldg(reinterpret_cast<const int*>(xb + ko + 16 + 4 * tig));
            }
            const float da0 = tk0 ? __low2float(xs0[g]) : 0.f;
            const float da1 = tk1 ? __low2float(xs1[g]) : 0.f;
            const float dw0 = __half2float(Wsc[ra][g]);
            const float dw1 = __half2float(Wsc[rb][g]);
            const unsigned a[4] = {a0, a1, a2, a3};
            int iv[4] = {0, 0, 0, 0};
            mma_i8(iv, a, b0, b1);
            acc[0] = __fmaf_rn((float) iv[0], dw0 * da0, acc[0]);
            acc[1] = __fmaf_rn((float) iv[1], dw0 * da1, acc[1]);
            acc[2] = __fmaf_rn((float) iv[2], dw1 * da0, acc[2]);
            acc[3] = __fmaf_rn((float) iv[3], dw1 * da1, acc[3]);
        }
        const int rowl = tile * 16 + gid;
        if (tk0) gate_sh[warp][c0][rowl] = acc[0];
        if (tk1) gate_sh[warp][c1][rowl] = acc[1];
        if (tk0) gate_sh[warp][c0][rowl + 8] = acc[2];
        if (tk1) gate_sh[warp][c1][rowl + 8] = acc[3];
    }
    __syncthreads();
    for (int r = warp; r < R; r += 4) {
        const int i = i0 + lane;
        const float v0 = xn[(size_t) r * S_X + 0 * E + i] * sigm_v(gate_sh[0][r][lane]);
        const float v1 = xn[(size_t) r * S_X + 1 * E + i] * sigm_v(gate_sh[1][r][lane]);
        const float v2 = xn[(size_t) r * S_X + 2 * E + i] * sigm_v(gate_sh[2][r][lane]);
        const float v3 = xn[(size_t) r * S_X + 3 * E + i] * sigm_v(gate_sh[3][r][lane]);
        const float mx = (((v0 + v1) + v2) + v3) * (1.f / HC);
        xnf[(size_t) r * E + i] = mx;
        q8_group(actE + (size_t) r * S_ACTE, E, blockIdx.x, mx);
    }
}

// fast combine: 16 blocks x 128 threads cover E rows coalesced; SLOT sums NSLOT down rows per token, else m is input.
template <int R, bool SLOT>
__global__ void __launch_bounds__(128) k_vi8_combine_fast(const float* __restrict__ Y, const int* __restrict__ pidx,
                                                          const float* __restrict__ wts, const float* __restrict__ inj,
                                                          float* __restrict__ m, float* __restrict__ X, float* parts) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 128 + tid;
    const int r = blockIdx.y;
    __shared__ float sh[HC][4];
    float sq[HC];
#pragma unroll
    for (int st = 0; st < HC; ++st) sq[st] = 0.f;
    if (row < E) {
        float v = 0.f;
        if constexpr (SLOT) {
            const float* wr = wts + (size_t) r * S_WTS;
#pragma unroll
            for (int sl = 0; sl < TOPK; ++sl) v = __fmaf_rn(wr[sl], Y[(size_t) pidx[r * TOPK + sl] * E + row], v);
            v = __fmaf_rn(wr[TOPK], Y[(size_t) (R * TOPK + r) * E + row], v);
        } else {
            v = Y[(size_t) r * E + row];
        }
        m[(size_t) r * E + row] = v;
        const float* injr = inj + (size_t) r * S_LO;
#pragma unroll
        for (int st = 0; st < HC; ++st) {
            const float xn = X[(size_t) r * S_X + st * E + row] + v * (2.f * sigm(injr[st]));
            X[(size_t) r * S_X + st * E + row] = xn;
            sq[st] = xn * xn;
        }
    }
#pragma unroll
    for (int st = 0; st < HC; ++st) {
        float a = warp_sum(sq[st]);
        if (lane == 0) sh[st][warp] = a;
    }
    __syncthreads();
    if (tid < HC) {
        const int st = tid;
        const float b = (sh[st][0] + sh[st][1]) + (sh[st][2] + sh[st][3]);
        parts[(size_t) r * S_PARTS + st * PSTRIDE + blockIdx.x] = b;
    }
}

// ---------------------------- host launch helpers
template <int K>
inline void launch_q8(const WQ& w, ActQ8 x, int M, int R, float* Y, int ldy, float scale, cudaStream_t s) {
    const int nb = (M + 63) / 64;
    k_vi8_q8s<K><<<nb, 128, 0, s>>>(w, x, M, R, Y, ldy, scale);
    CK(cudaGetLastError());
}
template <int K, int NSPLIT>
inline void launch_q8_split(const WQ& w, ActQ8 x, int M, int R, float* Y, int ldy, float scale, cudaStream_t s) {
    const int nb = (M + 63) / 64;
    k_vi8_q8s_split<K, NSPLIT><<<dim3(nb, NSPLIT), 128, 0, s>>>(w, x, M, R, ctx().part, ldy);
    CK(cudaGetLastError());
    const int nred = (M * R + 255) / 256;
    k_vi8_reduce<<<nred, 256, 0, s>>>(ctx().part, M, R, Y, ldy, scale, NSPLIT);
    CK(cudaGetLastError());
}


template <int K>
inline void launch_dual_swiglu(const WQ& gate, const WQ& up, ActQ8 x, int M, int R, float* Y, int ldy, int yrow0, cudaStream_t s) {
    const int nb = (M + 31) / 32;
    k_vi8_q8_dual_swiglu<K><<<nb, 128, 0, s>>>(gate, up, x, M, R, Y, ldy, yrow0);
    CK(cudaGetLastError());
}

template <int R>
__global__ void __launch_bounds__(256) k_vi8_group(const int* __restrict__ ids, int* perm, int* pidx,
                                                   int4* jobs, int* njobs, int* rowf, int* slotf) {
    __shared__ int cnt[NEXP], start[NEXP], run[NEXP];
    const int tid = threadIdx.x;
    if (tid < NEXP) cnt[tid] = 0;
    __syncthreads();
    constexpr int N = R * TOPK;
    if (tid == 0) {
        for (int i = 0; i < N; ++i) cnt[ids[(i / TOPK) * S_IDS + i % TOPK]]++;
        int a = 0, j = 0;
        for (int e = 0; e < NEXP; ++e) {
            const int c = cnt[e];
            start[e] = run[e] = a;
            if (c > 0) jobs[j++] = make_int4(e, a, c, 0);
            a += c;
        }
        for (int i = 0; i < N; ++i) {
            const int e = ids[(i / TOPK) * S_IDS + i % TOPK];
            const int pos = run[e]++;
            perm[pos] = i / TOPK;
            pidx[i] = pos;
            rowf[pos] = i / TOPK;
            slotf[pos] = i % TOPK;
        }
        for (int i = 0; i < R; ++i) { rowf[R * TOPK + i] = i; slotf[R * TOPK + i] = TOPK; }
        njobs[0] = j;
        njobs[1] = 0;
    }
}

// ---------------------------- int8 routed experts (Q4_K / Q5_K / Q6_K raw planes, q8_1 activations)
struct E8P {
    pfg::Planes w, u;      // down / gate planes; dual: u = up planes
    int dual;              // 1: gate/up pair with f32 SwiGLU epilogue
    int M;                 // dual: 2*FF; single: E
    int rows_per_exp;      // FF (gate/up) or E (down)
    const int4* jobs; const int* njobs;
    const int8_t* xq;      // q8_1 activation base (codes at +0, half2 scales at +K)
    int xrow_stride;       // bytes between activation rows
    int xslot_stride;      // actD: bytes between slot rows (0 unless rowf/slotf set)
    const int* gather;     // position -> activation row (gate/up)
    const int* rowf; const int* slotf;  // actD: position -> (row, slot)
    float* Y; int ldy;
};
__device__ __forceinline__ long e8_tile_row(const E8P& p, int m0, int r, bool& up) {
    if (p.dual) {
        up = (r & 8) != 0;
        const int v = (m0 >> 1) + (r >> 4) * 8 + (r & 7);
        return min(v, (p.M >> 1) - 1);
    }
    up = false;
    return min(m0 + r, p.M - 1);
}
__device__ __forceinline__ const int8_t* e8_src(const E8P& p, int pos) {
    if (p.rowf) return p.xq + (size_t) p.rowf[pos] * p.xrow_stride + (size_t) p.slotf[pos] * p.xslot_stride;
    const int r = p.gather ? p.gather[pos] : pos;
    return p.xq + (size_t) r * p.xrow_stride;
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(a), "l"(src), "r"(ok ? 4 : 0));
}
template <int FMT> __host__ __device__ constexpr int e8_rs() { return FMT == F_Q4_K ? 80 : FMT == F_Q5_K ? 96 : 128; }

template <int FMT, int K, bool DUAL>
__global__ void __launch_bounds__(256) k_vi8_e(E8P p) {
    constexpr int RS = e8_rs<FMT>(), KS = 128, NST = K / KS, LDS = 144;
    constexpr int RAW = 128 * RS, ACT = 8 * LDS, SCS = 8 * 16;
    constexpr int STAGE = RAW + ACT + SCS;
    __shared__ __align__(16) unsigned char sm[2 * STAGE];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    if ((int) blockIdx.x >= *p.njobs) return;
    const int4 j = p.jobs[blockIdx.x];
    const long wrow0 = (long) j.x * p.rows_per_exp;
    const int n0 = j.y, cnt = min(j.z, 8), outp0 = j.y;
    if (cnt <= 0) return;
    const int m0 = blockIdx.y * 128;
    auto issue = [&](int st, int buf) {
        if (st < NST) {
            unsigned char* raw = sm + (size_t) buf * STAGE;
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int id = tid + 256 * jj, r = id >> 2, ch = id & 3;
                bool up = false;
                const long wr = wrow0 + e8_tile_row(p, m0, r, up);
                const pfg::Planes& pl = up ? p.u : p.w;
                cp16(raw + r * RS + ch * 16, (const uint8_t*) pl.p0 + wr * (K / 2) + st * 64 + ch * 16, true);
            }
            if constexpr (FMT == F_Q4_K) {
                if (tid < 128) {
                    bool up = false;
                    const long wr = wrow0 + e8_tile_row(p, m0, tid, up);
                    const pfg::Planes& pl = up ? p.u : p.w;
                    cp16(raw + tid * RS + 64, (const uint8_t*) pl.p1 + wr * (K / 256) * 16 + (st >> 1) * 16, true);
                }
            } else if constexpr (FMT == F_Q5_K) {
                if (tid < 128) {
                    bool up = false;
                    const long wr = wrow0 + e8_tile_row(p, m0, tid, up);
                    const pfg::Planes& pl = up ? p.u : p.w;
                    cp16(raw + tid * RS + 64, (const uint8_t*) pl.p1 + wr * (K / 32) * 4 + st * 16, true);
                    cp16(raw + tid * RS + 80, (const uint8_t*) pl.p2 + wr * (K / 256) * 16 + (st >> 1) * 16, true);
                }
            } else {
                {
                    const int r = tid >> 1, cc = tid & 1;
                    bool up = false;
                    const long wr = wrow0 + e8_tile_row(p, m0, r, up);
                    const pfg::Planes& pl = up ? p.u : p.w;
                    cp16(raw + r * RS + 64 + cc * 16, (const uint8_t*) pl.p1 + wr * (K / 4) + st * 32 + cc * 16, true);
                }
                if (tid < 128) {
                    bool up = false;
                    const long wr = wrow0 + e8_tile_row(p, m0, tid, up);
                    const pfg::Planes& pl = up ? p.u : p.w;
                    cp16(raw + tid * RS + 96, (const uint8_t*) pl.p2 + wr * (K / 16) + (st >> 1) * 16, true);
                    cp4(raw + tid * RS + 112, (const uint8_t*) pl.p3 + wr * (K / 256) * 2 + (((st >> 1) & ~1) * 2), true);
                }
            }
            unsigned char* act = raw + RAW;
            unsigned char* asc = raw + RAW + ACT;
            if (tid < 64) {
                const int r = tid >> 3, ch = tid & 7;
                const bool ok = r < cnt;
                const int pos = n0 + (ok ? r : 0);
                const int8_t* src = e8_src(p, pos);
                cp16(act + r * LDS + ch * 16, src + st * 128 + ch * 16, ok);
            }
            if (tid < 8) {
                const bool ok = tid < cnt;
                const int pos = n0 + (ok ? tid : 0);
                const int8_t* src = e8_src(p, pos);
                cp16(asc + tid * 16, src + K + st * 16, ok);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const int rloc = warp * 16 + gid;
    const int c0 = 2 * tig, c1 = c0 + 1;
    const bool tk0 = c0 < cnt, tk1 = c1 < cnt, tok_b = gid < cnt;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    issue(0, 0);
#pragma unroll 1
    for (int st = 0; st < NST; ++st) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (st + 1 < NST) issue(st + 1, (st + 1) & 1);
        const unsigned char* raw = sm + (size_t) (st & 1) * STAGE;
        const unsigned char* r0 = raw + rloc * RS;
        const unsigned char* r1 = raw + (rloc + 8) * RS;
        const unsigned char* act = raw + RAW;
        const unsigned char* asc = raw + RAW + ACT;
#pragma unroll
        for (int gl = 0; gl < 4; ++gl) {
            unsigned alo0, ahi0, alo1, ahi1;
            float dlo0, dhi0, mn0, dlo1, dhi1, mn1;
            pfg::i8w_row<FMT>(r0, st, gl, tig, alo0, ahi0, dlo0, dhi0, mn0);
            pfg::i8w_row<FMT>(r1, st, gl, tig, alo1, ahi1, dlo1, dhi1, mn1);
            unsigned b0 = 0, b1 = 0;
            if (tok_b) {
                const unsigned char* rb = act + gid * LDS + gl * 32;
                b0 = *reinterpret_cast<const unsigned*>(rb + 4 * tig);
                b1 = *reinterpret_cast<const unsigned*>(rb + 16 + 4 * tig);
            }
            float da0 = 0.f, dy0 = 0.f, da1 = 0.f, dy1 = 0.f;
            if (tk0) {
                const half2 h = *reinterpret_cast<const half2*>(asc + c0 * 16 + gl * 4);
                da0 = __low2float(h); dy0 = __high2float(h);
            }
            if (tk1) {
                const half2 h = *reinterpret_cast<const half2*>(asc + c1 * 16 + gl * 4);
                da1 = __low2float(h); dy1 = __high2float(h);
            }
            const unsigned a[4] = {alo0, alo1, ahi0, ahi1};
            if constexpr (FMT == F_Q6_K) {
                int ivl[4] = {0, 0, 0, 0}, ivh[4] = {0, 0, 0, 0};
                const unsigned al[4] = {a[0], a[1], 0u, 0u}, ah[4] = {0u, 0u, a[2], a[3]};
                mma_i8(ivl, al, b0, b1);
                mma_i8(ivh, ah, b0, b1);
                acc[0] = __fmaf_rn((float) ivl[0], dlo0 * da0, acc[0]);
                acc[0] = __fmaf_rn((float) ivh[0], dhi0 * da0, acc[0]);
                acc[1] = __fmaf_rn((float) ivl[1], dlo0 * da1, acc[1]);
                acc[1] = __fmaf_rn((float) ivh[1], dhi0 * da1, acc[1]);
                acc[2] = __fmaf_rn((float) ivl[2], dlo1 * da0, acc[2]);
                acc[2] = __fmaf_rn((float) ivh[2], dhi1 * da0, acc[2]);
                acc[3] = __fmaf_rn((float) ivl[3], dlo1 * da1, acc[3]);
                acc[3] = __fmaf_rn((float) ivh[3], dhi1 * da1, acc[3]);
            } else {
                int iv[4] = {0, 0, 0, 0};
                mma_i8(iv, a, b0, b1);
                acc[0] = __fsub_rn(__fmaf_rn((float) iv[0], dlo0 * da0, acc[0]), mn0 * dy0);
                acc[1] = __fsub_rn(__fmaf_rn((float) iv[1], dlo0 * da1, acc[1]), mn0 * dy1);
                acc[2] = __fsub_rn(__fmaf_rn((float) iv[2], dlo1 * da0, acc[2]), mn1 * dy0);
                acc[3] = __fsub_rn(__fmaf_rn((float) iv[3], dlo1 * da1, acc[3]), mn1 * dy1);
            }
        }
        __syncthreads();
    }
    if constexpr (DUAL) {
        const int i = (m0 >> 1) + (rloc >> 4) * 8 + (rloc & 7);
        if (i < (p.M >> 1)) {
            if (tk0) p.Y[(size_t) (outp0 + c0) * p.ldy + i] = __fmul_rn(__fdiv_rn(acc[0], __fadd_rn(1.f, expf(-acc[0]))), acc[2]);
            if (tk1) p.Y[(size_t) (outp0 + c1) * p.ldy + i] = __fmul_rn(__fdiv_rn(acc[1], __fadd_rn(1.f, expf(-acc[1]))), acc[3]);
        }
    } else {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int m = m0 + rloc + 8 * hf;
            if (m >= p.M) continue;
            if (tk0) p.Y[(size_t) (outp0 + c0) * p.ldy + m] = acc[2 * hf + 0];
            if (tk1) p.Y[(size_t) (outp0 + c1) * p.ldy + m] = acc[2 * hf + 1];
        }
    }
}

template <int FMT, int K, bool DUAL>
inline void launch_e8(const E8P& p, int gx, cudaStream_t s) {
    dim3 grid(gx, (p.M + 127) / 128);
    k_vi8_e<FMT, K, DUAL><<<grid, 256, 0, s>>>(p);
    CK(cudaGetLastError());
}

}  // namespace vi8
