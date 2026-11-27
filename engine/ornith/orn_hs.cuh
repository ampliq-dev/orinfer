// orn_hs.cuh — screened BF16 head of the native FP8 file, copied from engine/gigachat4/head_screen.cuh (branch g4-spec
// 617c4db) for Ornith-1.5: no softcap (logit = raw), E = 2048 (16 scale groups per row), the decode head's block
// function mv_block_bf16 <E, NW_HEAD = 8, 1, 1, 3> for the recomputation, histogram over [-64, 64]. Original text:
//
// head_screen.cuh — screened BF16 head (native FP8 file): exact logits for every row that can matter to greedy /
// top-k sampling, from an 8-bit screen of all rows plus an exact recomputation of the rows the screen cannot rule out.
//
// Copy (built on the device at the first request, kept): q[r][c] int8 and a F32 scale per row and 128-column group,
// w~ = q * scale (absmax / 127); per row the bound factor
//     er[r] = ||w_r - w~_r||_2 (FP64, rounded up)  +  HS_ACC * ||w_r||_2.
// Per token, with x the head input (s.hout) and raw_r = w_r . x as the head kernel computes it:
//     |raw_r - s_r| <= er[r] * ||x||_2 =: B_r,    s_r = the screen's value of row r.
// The first term is Cauchy-Schwarz on the copy's error (exact). HS_ACC covers the rounding of both computations: the
// activation splits (FP8-style hi+lo f16 here, 24-bit bf16 split in the head kernel; <= 2^-21 |x_c| each) and the f32
// accumulation of K = 2560 products in the tensor cores (products exact; per mma step the error is at most a few units
// of 2^-23 of the running magnitude, at most 160 steps per warp plus the 10-term warp reduction: well below 1e-4 of
// sum |w_c x_c| <= ||w|| ||x|| (||w~|| <= ||w|| + ||w - w~||, absorbed by the 10x margin of HS_ACC = 1e-3)).
// The logit is cap(raw) = 30 tanh(raw / 30), monotone and 1-Lipschitz; the device's tanhf differs from it by a few
// ulps (< 1e-5 at |cap| <= 30), covered by HS_DELTA. So the exact logit z_r lies in
//     [lo_r, hi_r] = [capf(s_r - B_r) - HS_DELTA, capf(s_r + B_r) + HS_DELTA].
// Selection for the K largest logits (K = 1: greedy; K = top_k or 1024: the host sampler's candidate set):
//     T' <= the K-th largest lo_r (histogram of lo over 4096 bins, one bin of slack for the binning's rounding);
//     candidates C = { r : hi_r >= T' }.
// Every r outside C has z_r <= hi_r < T' <= lo_s <= z_s for at least K rows s, so r is not among the K largest, ties
// included (strict inequality). |C| >= K. The rows of C are recomputed with the head kernel's own block function
// (mv_block_bf16 <E, 10, 1, 1, 3>, rows gathered 16 per tile: the mma result of a row depends only on its own weights,
// x and the instruction sequence, checked bit for bit by `g4pf hscheck`), every other logit is set to -inf.
// Consumers: argmax (ties -> lower id) and the host / device samplers, which only read the K largest values.
#pragma once
namespace orn {
namespace hs {
using namespace dec;

constexpr int HS_G = 128, HS_NG = E / HS_G;     // scale groups per row
constexpr int HS_BINS = 4096;
constexpr float HS_LO = -64.f, HS_HI = 64.f;    // histogram range (values outside land in the end bins: still a valid bound)
constexpr float HS_ACC = 1e-3f, HS_DELTA = 1e-4f;
constexpr int HS_NW = 8;                         // screen: warps per block (16 rows per block)
constexpr int HS_RMAX = 4;                       // rows (tokens) per call

struct HeadScreen {
    int8_t* q = nullptr;      // [VOCAB][E]
    float* sc = nullptr;      // [VOCAB][HS_NG]
    float* er = nullptr;      // [VOCAB]
    float* xn = nullptr;      // [HS_RMAX] ||x_t||
    float* hi = nullptr;      // [HS_RMAX][VOCAB]
    unsigned* hist = nullptr; // [HS_RMAX][HS_BINS]   (zeroed by k_hs_thresh after use)
    float* thr = nullptr;     // [HS_RMAX]
    int* cand = nullptr;      // [HS_RMAX][VOCAB]
    int* ncand = nullptr;     // [HS_RMAX]           (zeroed by k_hs_thresh)
    int* k = nullptr;         // [1] K
    size_t bytes = 0;
};

// ------------------------------------------------------------------------------------------ build (once)
// one row per block, 20 warps = 20 groups of 128 columns, 4 values per lane
__global__ void __launch_bounds__(HS_NG * 32) k_hs_build(const uint16_t* __restrict__ W, int8_t* q, float* sc, float* er) {
    const long r = blockIdx.x;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const uint16_t* wr = W + r * E + w * HS_G;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = bf2f(wr[l + 32 * i]);
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = warp_max(amax);
    const float s = amax > 0.f ? amax / 127.f : 1.f;
    double d2 = 0, w2 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float qf = fminf(fmaxf(rintf(v[i] / s), -127.f), 127.f);
        q[r * E + w * HS_G + l + 32 * i] = (int8_t) qf;
        const double d = (double) v[i] - (double) qf * (double) s;
        d2 += d * d; w2 += (double) v[i] * v[i];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) { d2 += __shfl_xor_sync(0xffffffffu, d2, o); w2 += __shfl_xor_sync(0xffffffffu, w2, o); }
    __shared__ double sd[HS_NG], sw[HS_NG];
    if (l == 0) { sd[w] = d2; sw[w] = w2; sc[r * HS_NG + w] = s; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double a = 0, b = 0;
        for (int i = 0; i < HS_NG; ++i) { a += sd[i]; b += sw[i]; }
        er[r] = __double2float_ru((sqrt(a) * (1 + 1e-9) + (double) HS_ACC * sqrt(b)) * (1 + 1e-9));
    }
}

inline void build(HeadScreen& H, const void* head_bf16, cudaStream_t st) {
    auto al = [&](auto*& p, size_t n) { CK(cudaMalloc((void**) &p, n * sizeof(*p))); CK(cudaMemset(p, 0, n * sizeof(*p))); H.bytes += n * sizeof(*p); };
    al(H.q, (size_t) VOCAB * E); al(H.sc, (size_t) VOCAB * HS_NG); al(H.er, (size_t) VOCAB);
    al(H.xn, (size_t) HS_RMAX); al(H.hi, (size_t) HS_RMAX * VOCAB); al(H.hist, (size_t) HS_RMAX * HS_BINS); al(H.thr, (size_t) HS_RMAX);
    al(H.cand, (size_t) HS_RMAX * VOCAB); al(H.ncand, (size_t) HS_RMAX); al(H.k, (size_t) 1);
    CK(cudaDeviceSynchronize());
    k_hs_build<<<VOCAB, HS_NG * 32, 0, st>>>((const uint16_t*) head_bf16, H.q, H.sc, H.er);
    CK(cudaGetLastError());
    const int one = 1;
    CK(cudaMemcpyAsync(H.k, &one, 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
}

// ------------------------------------------------------------------------------------------ screen
// ||x_t|| (FP64 accumulation, rounded up), one block of 256 threads per row
__global__ void __launch_bounds__(256) k_hs_xnorm(const float* __restrict__ X, long ldx, float* xn) {
    const float* x = X + blockIdx.x * ldx;
    double a = 0;
    for (int i = threadIdx.x; i < E; i += 256) a += (double) x[i] * x[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    __shared__ double s[8];
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0;
        for (int i = 0; i < 8; ++i) t += s[i];
        xn[blockIdx.x] = __double2float_ru(sqrt(t) * (1 + 1e-9));
    }
}

__device__ __forceinline__ float capf(float v) { return v; }   // Ornith: no softcap

// 4 int8 (bytes b0..b3 of q) -> f16 pairs lo = (b0, b2), hi = (b1, b3), exact (0x6400 | (b + 128)) - 1152
__device__ __forceinline__ void i8x4_h2(unsigned q, unsigned& lo, unsigned& hi) {
    const unsigned u = q ^ 0x80808080u;
    const half2 off = __floats2half2_rn(1152.f, 1152.f);
    lo = wf8::h2_bits(__hsub2(wf8::bits_h2(__byte_perm(u, 0x64646464u, 0x4240)), off));
    hi = wf8::h2_bits(__hsub2(wf8::bits_h2(__byte_perm(u, 0x64646464u, 0x4341)), off));
}

// one 16-row tile of the int8 copy for NT tokens (as wf8::mv_block_f8 with SC_BLK, scales per row and 128 columns)
template <int NW, int NT>
__device__ __forceinline__ void mv_block_i8(const HeadScreen& H, long row0, const float* X, long ldx, float* red, float* out) {
    constexpr int K = E, KU = K / 128, KUW = (KU + NW - 1) / NW, PD = KUW < 4 ? KUW : 4, SPLIT = 2;
    static_assert(NT * SPLIT <= 8, "NT <= 4");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int tok = min(g / SPLIT, NT - 1), part = g % SPLIT;
    const float* xt = X + (long) tok * ldx + 16 * t4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int u0 = 0; u0 < KUW; u0 += PD) {
        int4 wr[PD][2][2];
        float s[PD][2];
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (u0 + i < KUW && ku < KU) {
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) wr[i][h][rr] = wf8::ld_stream(H.q + (row0 + g + 8 * rr) * K + ku * 128 + h * 64 + 16 * t4);
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) s[i][rr] = __ldg(H.sc + (row0 + g + 8 * rr) * HS_NG + ku);
            }
        }
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (!(u0 + i < KUW && ku < KU)) continue;
            float cb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float4* xp = reinterpret_cast<const float4*>(xt + ku * 128 + h * 64);
                float v[16];
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) { const float4 f = xp[qq]; v[4 * qq] = f.x; v[4 * qq + 1] = f.y; v[4 * qq + 2] = f.z; v[4 * qq + 3] = f.w; }
                unsigned b0[4], b1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { b0[j] = wf8::split_h2(v[4 * j], v[4 * j + 2], part); b1[j] = wf8::split_h2(v[4 * j + 1], v[4 * j + 3], part); }
                const int4 A = wr[i][h][0], B = wr[i][h][1];
                const unsigned wa[4] = {(unsigned) A.x, (unsigned) A.y, (unsigned) A.z, (unsigned) A.w};
                const unsigned wb[4] = {(unsigned) B.x, (unsigned) B.y, (unsigned) B.z, (unsigned) B.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned la, ha, lb, hb;
                    i8x4_h2(wa[j], la, ha);
                    i8x4_h2(wb[j], lb, hb);
                    wf8::mma_f16(cb, la, lb, ha, hb, b0[j], b1[j]);
                }
            }
            acc[0] = __fmaf_rn(s[i][0], cb[0], acc[0]); acc[1] = __fmaf_rn(s[i][0], cb[1], acc[1]);
            acc[2] = __fmaf_rn(s[i][1], cb[2], acc[2]); acc[3] = __fmaf_rn(s[i][1], cb[3], acc[3]);
        }
    }
    float* rw = red + (warp * 16) * 8;
    rw[g * 8 + 2 * t4] = acc[0]; rw[g * 8 + 2 * t4 + 1] = acc[1];
    rw[(g + 8) * 8 + 2 * t4] = acc[2]; rw[(g + 8) * 8 + 2 * t4 + 1] = acc[3];
    __syncthreads();
    for (int o = threadIdx.x; o < 16 * NT; o += NW * 32) {
        const int r = o / NT, t = o % NT;
        float a = 0.f;
        for (int wi = 0; wi < NW; ++wi) { const float* p = red + (wi * 16 + r) * 8 + t * SPLIT; a = __fadd_rn(a, __fadd_rn(p[0], p[1])); }
        out[o] = a;
    }
    __syncthreads();
}

// screen of 16 rows x NT tokens: hi -> H.hi, lo -> histogram, logits -> -inf (the recompute overwrites the candidates)
template <int NT>
__global__ void __launch_bounds__(HS_NW * 32) k_hs_screen(HeadScreen H, const float* __restrict__ X, long ldx, float* logits, long ldl) {
    __shared__ __align__(16) float red[HS_NW * 16 * 8];
    __shared__ float out[16 * NT];
    const long row0 = (long) blockIdx.x * 16;
    mv_block_i8<HS_NW, NT>(H, row0, X, ldx, red, out);
    for (int o = threadIdx.x; o < 16 * NT; o += HS_NW * 32) {
        const int r = o / NT, t = o % NT;
        const long row = row0 + r;
        const float B = H.er[row] * H.xn[t];
        const float s = out[o];
        const float lo = capf(s - B) - HS_DELTA, hi = capf(s + B) + HS_DELTA;
        H.hi[(long) t * VOCAB + row] = hi;
        int b = (int) floorf((lo - HS_LO) * (HS_BINS / (HS_HI - HS_LO)));
        b = min(max(b, 0), HS_BINS - 1);
        atomicAdd(H.hist + t * HS_BINS + b, 1u);
        logits[t * ldl + row] = -INFINITY;
    }
}

// T'_t = lower edge of (the bin where the count from the top first reaches K) minus one bin; zeroes hist and ncand
__global__ void __launch_bounds__(1024) k_hs_thresh(HeadScreen H) {
    const int t = blockIdx.x;
    unsigned* hs = H.hist + t * HS_BINS;
    const int K = max(*H.k, 1);
    __shared__ unsigned suf[1024 + 1];
    const int i = threadIdx.x;
    const unsigned c0 = hs[4 * i], c1 = hs[4 * i + 1], c2 = hs[4 * i + 2], c3 = hs[4 * i + 3];
    suf[i] = c0 + c1 + c2 + c3;
    if (i == 0) suf[1024] = 0;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {   // suffix sums: suf[i] = sum of groups i..1023
        const unsigned v = i + o < 1024 ? suf[i + o] : 0u;
        __syncthreads();
        suf[i] += v;
        __syncthreads();
    }
    const unsigned above = suf[i + 1];   // groups i+1.. (suf[1024] = 0)
    if (suf[i] >= (unsigned) K && above < (unsigned) K) {   // exactly one thread (K <= VOCAB = suf[0])
        const unsigned c[4] = {c0, c1, c2, c3};
        unsigned a = above; int b = 4 * i + 3;
        for (int j = 3; j >= 0; --j) { a += c[j]; b = 4 * i + j; if (a >= (unsigned) K) break; }
        H.thr[t] = HS_LO + (float) (b - 1) * ((HS_HI - HS_LO) / HS_BINS);
        H.ncand[t] = 0;
    }
    __syncthreads();
    hs[4 * i] = hs[4 * i + 1] = hs[4 * i + 2] = hs[4 * i + 3] = 0u;
}

// candidates: rows with hi >= T' (warp-aggregated append; the order does not matter)
__global__ void __launch_bounds__(256) k_hs_cand(HeadScreen H) {
    const int t = blockIdx.y;
    const int r = blockIdx.x * 256 + threadIdx.x;
    const bool c = r < VOCAB && H.hi[(long) t * VOCAB + r] >= H.thr[t];
    const unsigned m = __ballot_sync(0xffffffffu, c);
    if (!m) return;
    const int lane = threadIdx.x & 31, leader = __ffs(m) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(H.ncand + t, __popc(m));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (c) H.cand[(long) t * VOCAB + base + __popc(m & ((1u << lane) - 1))] = r;
}

// mv_block_bf16 <E, NW, RT 1, NT 1, SPLIT 3> with the 16 rows of the tile given by rows16 (row g of the tile = rows16[g])
template <int NW>
__device__ __forceinline__ void mv_block_bf16_rows(const uint16_t* W, const int* rows16, const float* X, float* red, float* out) {
    constexpr int K = E, KU = K / 64, KUW = (KU + NW - 1) / NW, PD = KUW < 4 ? KUW : 4, SPLIT = 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int part = g % SPLIT;
    const float* xt = X + 8 * t4;
    const long ra = rows16[g], rb = rows16[g + 8];
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int u0 = 0; u0 < KUW; u0 += PD) {
        int4 wr[PD][2][2];
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (u0 + i < KUW && ku < KU) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    wr[i][h][0] = wf8::ld_stream(W + ra * K + ku * 64 + h * 32 + 8 * t4);
                    wr[i][h][1] = wf8::ld_stream(W + rb * K + ku * 64 + h * 32 + 8 * t4);
                }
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
                const unsigned b00 = wf8::split_b2(f0.x, f0.y, part), b01 = wf8::split_b2(f0.z, f0.w, part);
                const unsigned b10 = wf8::split_b2(f1.x, f1.y, part), b11 = wf8::split_b2(f1.z, f1.w, part);
                const int4 A = wr[i][h][0], B = wr[i][h][1];
                wf8::mma_bf16(acc, (unsigned) A.x, (unsigned) B.x, (unsigned) A.y, (unsigned) B.y, b00, b01);
                wf8::mma_bf16(acc, (unsigned) A.z, (unsigned) B.z, (unsigned) A.w, (unsigned) B.w, b10, b11);
            }
        }
    }
    float* rw = red + (warp * 16) * 8;
    rw[g * 8 + 2 * t4] = acc[0]; rw[g * 8 + 2 * t4 + 1] = acc[1];
    rw[(g + 8) * 8 + 2 * t4] = acc[2]; rw[(g + 8) * 8 + 2 * t4 + 1] = acc[3];
    __syncthreads();
    for (int o = threadIdx.x; o < 16; o += NW * 32) {
        float s = 0.f;
        for (int wi = 0; wi < NW; ++wi) {
            const float* p = red + (wi * 16 + o) * 8;
            float v = p[0];
            v = __fadd_rn(v, p[1]);
            v = __fadd_rn(v, p[2]);
            s = __fadd_rn(s, v);
        }
        out[o] = s;
    }
    __syncthreads();
}

// exact recomputation of the candidates of token t = blockIdx.y; persistent over the tiles of 16 candidates
constexpr int HS_RC_BLOCKS = 64;
__global__ void __launch_bounds__(NW_HEAD * 32) k_hs_recompute(HeadScreen H, const uint16_t* __restrict__ W, const float* __restrict__ X, long ldx,
                                                              float* logits, long ldl) {
    __shared__ __align__(16) float red[NW_HEAD * 16 * 8];
    __shared__ float out[16];
    __shared__ int rows[16];
    const int t = blockIdx.y;
    const int n = H.ncand[t];
    const int* cand = H.cand + (long) t * VOCAB;
    for (int tile = blockIdx.x; tile * 16 < n; tile += gridDim.x) {
        if (threadIdx.x < 16) rows[threadIdx.x] = __ldcg(cand + min(tile * 16 + (int) threadIdx.x, n - 1));
        __syncthreads();
        mv_block_bf16_rows<NW_HEAD>(W, rows, X + (long) t * ldx, red, out);
        if (threadIdx.x < 16 && tile * 16 + (int) threadIdx.x < n) logits[t * ldl + rows[threadIdx.x]] = out[threadIdx.x];
        __syncthreads();
    }
}

// the head for R <= HS_RMAX rows: X [R][ldx] (head inputs), logits [R][ldl]
inline void enqueue(const HeadScreen& H, const void* head_bf16, const float* X, long ldx, int R, float* logits, long ldl, cudaStream_t st) {
    k_hs_xnorm<<<R, 256, 0, st>>>(X, ldx, H.xn);
    switch (R) {
        case 1: k_hs_screen<1><<<VOCAB / 16, HS_NW * 32, 0, st>>>(H, X, ldx, logits, ldl); break;
        case 2: k_hs_screen<2><<<VOCAB / 16, HS_NW * 32, 0, st>>>(H, X, ldx, logits, ldl); break;
        case 3: k_hs_screen<3><<<VOCAB / 16, HS_NW * 32, 0, st>>>(H, X, ldx, logits, ldl); break;
        default: k_hs_screen<4><<<VOCAB / 16, HS_NW * 32, 0, st>>>(H, X, ldx, logits, ldl); break;
    }
    k_hs_thresh<<<R, 1024, 0, st>>>(H);
    k_hs_cand<<<dim3((VOCAB + 255) / 256, R), 256, 0, st>>>(H);
    k_hs_recompute<<<dim3(HS_RC_BLOCKS, R), NW_HEAD * 32, 0, st>>>(H, (const uint16_t*) head_bf16, X, ldx, logits, ldl);
    CK(cudaGetLastError());
}

}  // namespace hs
}  // namespace orn
