// orn_vr8.cuh — verify rows on the FP8-derived files: BF16 matvec for up to 4 tokens at the 24-bit split.
//
// wf8::mv_block_bf16 (shared header, unchanged) puts the activation of NT tokens into the 8 columns of one
// mma.m16n8k16 B fragment, SPLIT columns per token (column c = token c / SPLIT, part c % SPLIT); with SPLIT 3 (the
// decode setting) at most 2 tokens fit. mv_block_bf16_nc runs NC column groups (NC mma per k-step sharing the A
// fragment, i.e. one weight read), column c of group q = global column 8q + c. A column's accumulation depends only on
// its own B column and C element (the header's premise), so token t's three parts are computed exactly as in a
// one-token call, and the reduction over warps and parts is the header's, in the same order: every token's result is
// bit-identical to wf8::mv_block_bf16<K, NW, RT, 1, 3> on that token alone (`orn vtest8` checks it byte for byte).
#pragma once

namespace orn {
namespace vr8 {

template <int K, int NW, int RT, int NT, int SPLIT>
__device__ __forceinline__ void mv_block_bf16_nc(const wf8::BFW* wt, const long* row0, const float* X, long ldx, float* red, float* out) {
    constexpr int NC = (NT * SPLIT + 7) / 8;
    static_assert(K % 64 == 0 && NC >= 1 && NC <= 2, "BF16 matvec: K % 64, at most 16 columns");
    constexpr int KU = K / 64;
    constexpr int KUW = (KU + NW - 1) / NW;
    constexpr int PD = KUW < (4 / RT) ? KUW : (4 / RT);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    int tok[NC], part[NC];
    const float* xt[NC];
#pragma unroll
    for (int q = 0; q < NC; ++q) {
        const int c = 8 * q + g;
        tok[q] = min(c / SPLIT, NT - 1); part[q] = c % SPLIT;
        xt[q] = X + (long) tok[q] * ldx + 8 * t4;
    }
    float acc[NC][RT][4];
#pragma unroll
    for (int q = 0; q < NC; ++q)
#pragma unroll
        for (int i = 0; i < RT; ++i) acc[q][i][0] = acc[q][i][1] = acc[q][i][2] = acc[q][i][3] = 0.f;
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
                            wr[i][rt][h][rr] = wf8::ld_stream(wt[rt].w + (row0[rt] + g + 8 * rr) * K + ku * 64 + h * 32 + 8 * t4);
            }
        }
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (!(u0 + i < KUW && ku < KU)) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int q = 0; q < NC; ++q) {
                    const float4* xp = reinterpret_cast<const float4*>(xt[q] + ku * 64 + h * 32);
                    const float4 f0 = xp[0], f1 = xp[1];
                    const unsigned b00 = wf8::split_b2(f0.x, f0.y, part[q]), b01 = wf8::split_b2(f0.z, f0.w, part[q]);
                    const unsigned b10 = wf8::split_b2(f1.x, f1.y, part[q]), b11 = wf8::split_b2(f1.z, f1.w, part[q]);
#pragma unroll
                    for (int rt = 0; rt < RT; ++rt) {
                        const int4 A = wr[i][rt][h][0], B = wr[i][rt][h][1];
                        wf8::mma_bf16(acc[q][rt], (unsigned) A.x, (unsigned) B.x, (unsigned) A.y, (unsigned) B.y, b00, b01);
                        wf8::mma_bf16(acc[q][rt], (unsigned) A.z, (unsigned) B.z, (unsigned) A.w, (unsigned) B.w, b10, b11);
                    }
                }
            }
        }
    }
    // red[warp][rt][row 16][col 8 * NC]
#pragma unroll
    for (int q = 0; q < NC; ++q)
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            float* rw = red + ((warp * RT + rt) * 16) * (8 * NC) + 8 * q;
            rw[g * 8 * NC + 2 * t4] = acc[q][rt][0];
            rw[g * 8 * NC + 2 * t4 + 1] = acc[q][rt][1];
            rw[(g + 8) * 8 * NC + 2 * t4] = acc[q][rt][2];
            rw[(g + 8) * 8 * NC + 2 * t4 + 1] = acc[q][rt][3];
        }
    __syncthreads();
    for (int o = threadIdx.x; o < RT * 16 * NT; o += NW * 32) {
        const int r = o / NT, t = o % NT;
        float s = 0.f;
        for (int wi = 0; wi < NW; ++wi) {
            const float* p = red + (wi * RT * 16 + r) * (8 * NC) + t * SPLIT;
            float v = p[0];
            if (SPLIT >= 2) v = __fadd_rn(v, p[1]);
            if (SPLIT >= 3) v = __fadd_rn(v, p[2]);
            s = __fadd_rn(s, v);
        }
        out[o] = s;
    }
    __syncthreads();
}
template <int NW, int RT, int NT, int SPLIT> __host__ __device__ constexpr int red_floats_nc() { return NW * RT * 16 * 8 * ((NT * SPLIT + 7) / 8); }

// y[t * ldy + r] = W x_t for NT tokens, BF16 W (rows multiple of 16 RT), the 24-bit split
template <int K, int NW, int RT, int NT>
__global__ void __launch_bounds__(NW * 32) k_mv_bf16_nt(wf8::BFW w, const float* __restrict__ X, long ldx, float* __restrict__ Y, long ldy) {
    __shared__ __align__(16) float red[red_floats_nc<NW, RT, NT, BF_SPLIT>()];
    __shared__ float out[RT * 16 * NT];
    const long row0 = (long) blockIdx.x * RT * 16;
    wf8::BFW wt[RT]; long r0[RT];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) { wt[rt] = w; r0[rt] = row0 + 16 * rt; }
    mv_block_bf16_nc<K, NW, RT, NT, BF_SPLIT>(wt, r0, X, ldx, red, out);
    for (int o = threadIdx.x; o < RT * 16 * NT; o += NW * 32) Y[(long) (o % NT) * ldy + row0 + o / NT] = out[o];
}

}  // namespace vr8

// ------------------------------------------------------------------------------------------ orn bf16test
// Unit test: the BF16 head (or any BF16 matrix of the file: --tensor head|embd) times NT = 1..4 random f32 rows with
// k_mv_bf16_nt vs wf8::k_mv_bf16<.., NT 1, SPLIT 3> per row (the decode kernel at its setting): memcmp per row; and
// timing of both. Globals only.
__global__ void k_fill_f32(float* x, int n, uint32_t seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { uint32_t h = (i + 1) * 2654435761u ^ seed; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; x[i] = ((int) (h & 0xFFFF) - 32768) * (1.f / 65536.f); }
}
static int cmd_bf16test(const Args& a) {
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, 0, true);
    if (m.head.fmt != F_BF16) { fprintf(stderr, "bf16test: head is %s, not BF16\n", fmt_name(m.head.fmt)); return 1; }
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int N = VOCAB;
    float* X = zalloc<float>(4 * E);
    float* Y1 = zalloc<float>((size_t) 4 * N);
    float* Y2 = zalloc<float>((size_t) 4 * N);
    for (int t = 0; t < 4; ++t) k_fill_f32<<<E / 256, 256, 0, st>>>(X + t * E, E, 99u + 13u * t);
    const wf8::BFW w = bfw(m.head);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timeit = [&](auto&& fn) { fn(); CK(cudaEventRecord(e0, st)); for (int k = 0; k < 10; ++k) fn(); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); return ms / 10; };
    int bad = 0;
    for (int NT = 1; NT <= 4; ++NT) {
        auto one = [&]() { for (int t = 0; t < NT; ++t) wf8::k_mv_bf16<E, NW_HEAD, 1, 1, BF_SPLIT><<<N / 16, NW_HEAD * 32, 0, st>>>(w, X + t * E, E, Y1 + (size_t) t * N, 0); };
        auto multi = [&]() {
            if (NT == 1) vr8::k_mv_bf16_nt<E, NW_HEAD, 1, 1><<<N / 16, NW_HEAD * 32, 0, st>>>(w, X, E, Y2, N);
            else if (NT == 2) vr8::k_mv_bf16_nt<E, NW_HEAD, 1, 2><<<N / 16, NW_HEAD * 32, 0, st>>>(w, X, E, Y2, N);
            else if (NT == 3) vr8::k_mv_bf16_nt<E, NW_HEAD, 1, 3><<<N / 16, NW_HEAD * 32, 0, st>>>(w, X, E, Y2, N);
            else vr8::k_mv_bf16_nt<E, NW_HEAD, 1, 4><<<N / 16, NW_HEAD * 32, 0, st>>>(w, X, E, Y2, N);
        };
        const float t1 = timeit(one), t2 = timeit(multi);
        CK(cudaStreamSynchronize(st));
        std::vector<float> h1((size_t) NT * N), h2((size_t) NT * N);
        CK(cudaMemcpy(h1.data(), Y1, h1.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h2.data(), Y2, h2.size() * 4, cudaMemcpyDeviceToHost));
        int rows_bad = 0;
        for (int t = 0; t < NT; ++t) rows_bad += memcmp(h1.data() + (size_t) t * N, h2.data() + (size_t) t * N, (size_t) N * 4) != 0;
        bad += rows_bad;
        printf("BF16 head x %d tokens: %d single-token calls %.3f ms, one %d-token call %.3f ms (%.2fx one call); rows differing %d / %d\n", NT, NT, t1, NT, t2,
               t2 / (t1 / NT), rows_bad, NT);
    }
    return bad ? 1 : 0;
}

}  // namespace orn
