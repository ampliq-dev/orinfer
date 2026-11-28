// attcost — where the depth attention kernel spends its time (sm_87): the real k_att3 inner loop with pieces switched
// off, and the same loop with the output accumulation (P.V) on tensor cores. Same layout and launch as k_att3:
// 64 blocks x 128 (4 warps), warp w = KV head w/2 + query heads (w%2)*4.
//   build: /usr/local/cuda/bin/nvcc -O3 -arch=sm_87 -std=c++17 bench/attcost.cu -o build/attcost
//   run:   GPU_RUN_GB=4 gpu-run build build/attcost [N positions] [iters]
// MODE: 0 loads only | 1 + score dots | 2 + online softmax (exp, rescale) | 3 full (output accumulation + write)
//
// kAtt4<STAGE>: the same loop with the output accumulation (P.V) on tensor cores, and its pieces measured separately.
//   Per warp (4 query heads, one KV head, all 256 dims), per tile of 16 positions:
//     pass 1: score dots as in k_att3 (reduce-scatter, no broadcast); the scattered score of head h is written to a
//             [pos][head] f16 tile by lane 8h, V of the position is staged in shared;
//     `ldmatrix.trans x2` on the score tile is exactly the mma A fragment (lane = head, k = position); the tile max is
//             a 2-shuffle reduction over the 4 lanes of a head, P = exp(s - m) as f16;
//     V through `ldmatrix.trans x4` (2 n8 tiles = 16 dims) feeds 32 `mma.m16n8k16` (256 dims), C stays in the C layout
//             (only rows 0-3 = lanes 0-15 are real; rows 8-15 are the duplicated A rows and are discarded), o is
//             rescaled once per tile instead of once per position.
//   STAGE 0 = pass 1 only (loads, scores, shared staging) | 1 = + score/ldmatrix machinery, no mma | 2 = full |
//   3 = the mma block with a garbage B fragment (no ldmatrix).
//   __launch_bounds__(128, 4): at the natural register count (168) the kernel runs 3 blocks/SM, the 64-block grid
//   needs 4, and the second wave at 1/4 of the memory parallelism takes the kernel to 0.84 ms (72 GB/s).
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

constexpr int G = 4, D = 256, KV = 2;
constexpr int NH = 256 * 4;          // (block, warp) pairs x 4 heads
constexpr int NPO = NH * D;          // partial outputs, floats
constexpr int NPM = NPO + NH;        // then pm[NH], pl[NH]

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void dots4(const float (&q)[G][8], const uint4& kr, float (&s)[G]) {
    float k[8];
    const half2* kh = reinterpret_cast<const half2*>(&kr);
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(kh[i]); k[2 * i] = f.x; k[2 * i + 1] = f.y; }
    float d[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += q[h][i] * k[i];
        d[h] = a;
    }
    const int l = threadIdx.x & 31;
    const bool b4 = l & 16, b3 = l & 8;
    float e16[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float send = b4 ? d[i] : d[i + 2], keep = b4 ? d[i + 2] : d[i];
        e16[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
    float e8;
    {
        const float send = b3 ? e16[0] : e16[1], keep = b3 ? e16[1] : e16[0];
        e8 = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    e8 += __shfl_xor_sync(0xffffffffu, e8, 4);
    e8 += __shfl_xor_sync(0xffffffffu, e8, 2);
    e8 += __shfl_xor_sync(0xffffffffu, e8, 1);
#pragma unroll
    for (int h = 0; h < G; ++h) s[h] = __shfl_sync(0xffffffffu, e8, 8 * h);
}

// the same reduce-scatter without the broadcast: after it lanes 8h..8h+7 hold head h of this position
__device__ __forceinline__ float dots4_scatter(const float (&q)[G][8], const uint4& kr) {
    float k[8];
    const half2* kh = reinterpret_cast<const half2*>(&kr);
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(kh[i]); k[2 * i] = f.x; k[2 * i + 1] = f.y; }
    float d[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += q[h][i] * k[i];
        d[h] = a;
    }
    const int l = threadIdx.x & 31;
    const bool b4 = l & 16, b3 = l & 8;
    float e16[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float send = b4 ? d[i] : d[i + 2], keep = b4 ? d[i + 2] : d[i];
        e16[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
    float e8;
    {
        const float send = b3 ? e16[0] : e16[1], keep = b3 ? e16[1] : e16[0];
        e8 = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    e8 += __shfl_xor_sync(0xffffffffu, e8, 4);
    e8 += __shfl_xor_sync(0xffffffffu, e8, 2);
    e8 += __shfl_xor_sync(0xffffffffu, e8, 1);
    return e8;
}

// ---- mma / ldmatrix helpers (sm_80+)
__device__ __forceinline__ uint32_t sm_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldm_x2t(uint32_t (&r)[2], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldm_x4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
// D = A(16x16 f16) * B(16x8 f16) + C
__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3, const uint32_t (&a)[4],
                                         const uint32_t& b0, const uint32_t& b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int MODE>
__global__ void __launch_bounds__(128) kAtt(const uint4* __restrict__ k, const uint4* __restrict__ v, int n, int per,
                                            float* out) {
    const int s = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int j = w >> 1, h0 = (w & 1) * 4;
    const int p0 = s * per, p1 = min(n, p0 + per);
    float q[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) q[h][i] = 0.01f * (h + 1) * (i + 1) - 0.3f;
    float m[G], ls[G], o[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        m[h] = -INFINITY; ls[h] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[h][i] = 0.f;
    }
    if (p0 < p1) {
        const int last = p1 - 1, pA = min(p0 + 1, last);
        const size_t r0 = ((size_t) p0 * KV + j) * 32 + l;   // uint4 elements: 32 per row of 512 B
        const size_t rA = ((size_t) pA * KV + j) * 32 + l;
        uint4 kr = __ldg(k + r0), vr = __ldg(v + r0);
        uint4 jr = __ldg(k + rA), jv = __ldg(v + rA);
        for (int p = p0; p < p1; ++p) {
            const int pn = min(p + 2, last);
            const size_t row = ((size_t) pn * KV + j) * 32 + l;
            const uint4 nk = __ldg(k + row), nv = __ldg(v + row);
            float sc4[G];
            if (MODE >= 1) dots4(q, kr, sc4);
            if (MODE >= 2) {
                float vv[8];
                const half2* vh = reinterpret_cast<const half2*>(&vr);
#pragma unroll
                for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(vh[i]); vv[2 * i] = f.x; vv[2 * i + 1] = f.y; }
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    if (sc4[h] > m[h]) {
                        const float corr = __expf(m[h] - sc4[h]);
                        ls[h] *= corr;
#pragma unroll
                        for (int i = 0; i < 8; ++i) o[h][i] *= corr;
                        m[h] = sc4[h];
                    }
                    const float e = __expf(sc4[h] - m[h]);
                    ls[h] += e;
                    if (MODE >= 3)
#pragma unroll
                        for (int i = 0; i < 8; ++i) o[h][i] = fmaf(e, vv[i], o[h][i]);
                    else
                        o[h][0] += e;   // keep the exp alive without the 32 output FMAs
                }
            } else {
                float t = 0.f;
#pragma unroll
                for (int h = 0; h < G; ++h) t += sc4[h];
                o[0][0] += t;
            }
            kr = jr; vr = jv; jr = nk; jv = nv;
        }
    }
    if (MODE >= 3) {   // partial output, m, sum in the Scratch2 layout ((block*4 + warp)*4 + head)
        const int g = (s * 2 + j) * 8 + (w & 1) * 4;   // Scratch2 layout: [split][kv][head in kv]
#pragma unroll
        for (int h = 0; h < G; ++h) {
            float4* op = reinterpret_cast<float4*>(out + (size_t) (g + h) * D + l * 8);
            op[0] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
            op[1] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
            if (l == 0) { out[NPO + g + h] = m[h]; out[NPM + g + h] = ls[h]; }
        }
    } else if (threadIdx.x == 0 && o[0][0] == 12345.f) {
        out[blockIdx.x] = o[0][0] + m[0] + ls[0];
    }
}

// ------------------------------------------------------------------------------------ P.V on tensor cores (16 positions)
// Per warp (4 query heads, one KV head, all 256 dims), per tile of 16 positions:
//   pass 1: for each position of the tile: score dots as in k_att3 (reduce-scatter, no broadcast), the scattered score
//           of head h is written to a [pos][head] f16 tile by lane 8h; V of the position goes to shared;
//   ldmatrix.trans x2 on the score tile gives the mma A fragment directly (lane = head, k = positions), the tile max
//   is a 2-shuffle reduction over the 4 lanes of a head, then P = exp(s - m) as f16 A;
//   V through ldmatrix.trans x4 (2 n8 tiles = 16 dims) feeds 32 mma.m16n8k16 (256 dims), C kept in the C layout
//   (only rows 0-3 = lanes 0-15 are real; rows 8-15 are the duplicated A rows and are discarded), rescaled once per tile.
constexpr int T4 = 16;
constexpr float PAD_SCORE = -60000.f;

template <int STAGE>
__global__ void __launch_bounds__(128, 4) kAtt4(const uint4* __restrict__ k, const uint4* __restrict__ v, int n, int per,
                                             float* out) {
    __shared__ __align__(16) half sV[4][T4][D + 8];   // 33 KiB: V of the tile, [pos][dim]; +8 halves of row padding
                                                      // so that the 8 ldmatrix rows of a matrix hit different banks
    __shared__ __align__(16) half sS[4][T4][8];   // 1 KiB: scores, [pos][head], cols 4-7 stay zero
    const int s = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int j = w >> 1, h0 = (w & 1) * 4;
    const int p0 = s * per, p1 = min(n, p0 + per);
    for (int i = threadIdx.x; i < 4 * T4 * 8; i += 128) (&sS[0][0][0])[i] = __float2half_rn(0.f);
    float q[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) q[h][i] = 0.01f * (h + 1) * (i + 1) - 0.3f;
    float m = -INFINITY, lsum = 0.f, o0[32], o1[32], jj[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
    for (int t = 0; t < 32; ++t) { o0[t] = 0.f; o1[t] = 0.f; }
    __syncthreads();
    if (p0 < p1) {
        const int last = p1 - 1, pA = min(p0 + 1, last);
        uint4 kr = __ldg(k + ((size_t) p0 * KV + j) * 32 + l), vr = __ldg(v + ((size_t) p0 * KV + j) * 32 + l);
        uint4 jr = __ldg(k + ((size_t) pA * KV + j) * 32 + l), jv = __ldg(v + ((size_t) pA * KV + j) * 32 + l);
        const int pp = (l & 7) + ((l & 8) ? 8 : 0);   // V row this lane addresses for ldmatrix (pos 0-7 and 8-15)
        const int dhalf = (l & 16) ? 8 : 0;           // 16-B column half of the ldmatrix.x4
        for (int t0 = p0; t0 < p1; t0 += T4) {
            const int tend = min(t0 + T4, p1);
            for (int p = t0; p < tend; ++p) {
                const int pn = min(p + 2, last);
                const size_t row = ((size_t) pn * KV + j) * 32 + l;
                const uint4 nk = __ldg(k + row), nv = __ldg(v + row);
                const float sc = dots4_scatter(q, kr);
                if ((l & 7) == 0) sS[w][p - t0][l >> 3] = __float2half_rn(sc);
                *reinterpret_cast<uint4*>(&sV[w][p - t0][l * 8]) = vr;
                kr = jr; vr = jv; jr = nk; jv = nv;
            }
            if (tend < t0 + T4) {   // tail: kill the padding scores and V rows (no NaN from stale shared)
                for (int p = tend; p < t0 + T4; ++p) {
                    if (l < 4) sS[w][p - t0][l] = __float2half_rn(PAD_SCORE);
                    *reinterpret_cast<uint4*>(&sV[w][p - t0][l * 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            if (STAGE == 0) {   // pass 1 only: keep the V stores alive, no mma
                for (int t = 0; t < T4; ++t) jj[0][0] += __half2float(sV[w][t][l]);
                continue;
            }
            __syncwarp();
            uint32_t as[2];
            ldm_x2t(as, sm_addr(&sS[w][l & 15][0]));
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&as[0]));   // head l>>2, pos 2(l&3),+1
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&as[1]));   // head l>>2, pos 8+2(l&3),+1
            float mt = fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
            const float mn = fmaxf(m, mt);
            const float corr = __expf(m - mn);
            if (__any_sync(0xffffffffu, mn > m)) {
#pragma unroll
                for (int t = 0; t < 32; ++t) { o0[t] *= corr; o1[t] *= corr; }
            }
            const float e00 = __expf(f0.x - mn), e01 = __expf(f0.y - mn);
            const float e10 = __expf(f1.x - mn), e11 = __expf(f1.y - mn);
            float ts = (e00 + e01) + (e10 + e11);
            ts += __shfl_xor_sync(0xffffffffu, ts, 1);
            ts += __shfl_xor_sync(0xffffffffu, ts, 2);
            lsum = lsum * corr + ts;
            m = mn;
            uint32_t aP[4];
            const half2 hp0 = __floats2half2_rn(e00, e01), hp1 = __floats2half2_rn(e10, e11);
            aP[0] = *reinterpret_cast<const uint32_t*>(&hp0);
            aP[2] = *reinterpret_cast<const uint32_t*>(&hp1);
            aP[1] = aP[0];   // rows 8-15 of A: duplicates, their C rows are discarded
            aP[3] = aP[2];
            if (STAGE == 3) {   // HMMA with a garbage B fragment: no LDSM at all
                uint32_t b[2] = {aP[0], aP[2]};
#pragma unroll
                for (int t = 0; t < 32; t += 2) {
                    mma16816(o0[t], o1[t], jj[0][0], jj[0][1], aP, b[0], b[1]);
                    mma16816(o0[t + 1], o1[t + 1], jj[0][0], jj[0][1], aP, b[1], b[0]);
                }
            } else if (STAGE == 1) {   // ldmatrix only, no mma
#pragma unroll
                for (int t = 0; t < 32; t += 2) {
                    uint32_t b[4];
                    ldm_x4t(b, sm_addr(&sV[w][pp][t * 8 + dhalf]));
                    o0[t] += __half2float(*reinterpret_cast<const half*>(&b[0]));
                    o1[t] += __half2float(*reinterpret_cast<const half*>(&b[3]));
                }
            } else {
#pragma unroll
            for (int t = 0; t < 32; t += 2) {
                uint32_t b[4];
                ldm_x4t(b, sm_addr(&sV[w][pp][t * 8 + dhalf]));
                mma16816(o0[t], o1[t], jj[(t >> 1) & 3][0], jj[(t >> 1) & 3][1], aP, b[0], b[1]);
                mma16816(o0[t + 1], o1[t + 1], jj[(t >> 1) & 3][0], jj[(t >> 1) & 3][1], aP, b[2], b[3]);
            }
            }
        }
    }
    if (l < 16) {
        const int g = (s * 2 + j) * 8 + (w & 1) * 4 + (l >> 2), dd = 2 * (l & 3);
        float* base = out + (size_t) g * D + dd;
#pragma unroll
        for (int t = 0; t < 32; ++t) *reinterpret_cast<float2*>(base + t * 8) = make_float2(o0[t], o1[t]);
        if ((l & 3) == 0) { out[NPO + g] = m; out[NPM + g] = lsum; }
    }
}


// ---- variant: 8 warps per block, 2 query heads per warp (4 warps per KV head): more warps, more L1 reuse.
__device__ __forceinline__ void dots2(const float (&q)[2][8], const uint4& kr, float (&s)[2]) {
    float k[8];
    const half2* kh = reinterpret_cast<const half2*>(&kr);
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(kh[i]); k[2 * i] = f.x; k[2 * i + 1] = f.y; }
    float d[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += q[h][i] * k[i];
        d[h] = a;
    }
    const int l = threadIdx.x & 31;
    // 16 lanes per head: xor 16 mixes the halves, xor 8/4/2/1 completes it; head h is broadcast from lane 16h
    float a = __shfl_xor_sync(0xffffffffu, d[1], 16) + d[0];
    float b = __shfl_xor_sync(0xffffffffu, d[0], 16) + d[1];
    if (l & 16) a = b;
    a += __shfl_xor_sync(0xffffffffu, a, 8);
    a += __shfl_xor_sync(0xffffffffu, a, 4);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    s[0] = __shfl_sync(0xffffffffu, a, 0);
    s[1] = __shfl_sync(0xffffffffu, a, 16);
}

__global__ void __launch_bounds__(256) kW8(const uint4* __restrict__ k, const uint4* __restrict__ v, int n, int per,
                                           float* out) {
    const int s = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int j = w >> 2, h0 = (w & 3) * 2;
    const int p0 = s * per, p1 = min(n, p0 + per);
    float q[2][8];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) q[h][i] = 0.01f * (h0 + h + 1) * (i + 1) - 0.3f;
    float m[2], ls[2], o[2][8];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        m[h] = -INFINITY; ls[h] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[h][i] = 0.f;
    }
    if (p0 < p1) {
        const int last = p1 - 1, pA = min(p0 + 1, last);
        const size_t r0 = ((size_t) p0 * KV + j) * 32 + l, rA = ((size_t) pA * KV + j) * 32 + l;
        uint4 kr = __ldg(k + r0), vr = __ldg(v + r0);
        uint4 jr = __ldg(k + rA), jv = __ldg(v + rA);
        for (int p = p0; p < p1; ++p) {
            const int pn = min(p + 2, last);
            const size_t row = ((size_t) pn * KV + j) * 32 + l;
            const uint4 nk = __ldg(k + row), nv = __ldg(v + row);
            float sc2[2];
            dots2(q, kr, sc2);
            float vv[8];
            const half2* vh = reinterpret_cast<const half2*>(&vr);
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(vh[i]); vv[2 * i] = f.x; vv[2 * i + 1] = f.y; }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (sc2[h] > m[h]) {
                    const float corr = __expf(m[h] - sc2[h]);
                    ls[h] *= corr;
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[h][i] *= corr;
                    m[h] = sc2[h];
                }
                const float e = __expf(sc2[h] - m[h]);
                ls[h] += e;
#pragma unroll
                for (int i = 0; i < 8; ++i) o[h][i] = fmaf(e, vv[i], o[h][i]);
            }
            kr = jr; vr = jv; jr = nk; jv = nv;
        }
    }
    if (threadIdx.x == 0 && o[0][0] == 12345.f) out[blockIdx.x] = o[0][0] + m[0] + ls[0];
}

static float runw8(const uint4* k, const uint4* v, int n, int iters, float* out) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const int per = (n + 63) / 64;
    kW8<<<64, 256>>>(k, v, n, per, out);
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) kW8<<<64, 256>>>(k, v, n, per, out);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); ms /= iters;
    const double bytes = (double) n * 2048;
    printf("%-28s %.3f ms  %.1f GB/s\n", "8 warps, 2 heads/warp", ms, bytes / (ms * 1e6));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ms;
}

template <int MODE>
static float run(const uint4* k, const uint4* v, int n, int iters, float* out, const char* name) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const int per = (n + 63) / 64;
    kAtt<MODE><<<64, 128>>>(k, v, n, per, out);
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) kAtt<MODE><<<64, 128>>>(k, v, n, per, out);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); ms /= iters;
    const double bytes = (double) n * 2048;   // K + V, both KV heads
    printf("%-28s %.3f ms  %.1f GB/s\n", name, ms, bytes / (ms * 1e6));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ms;
}

template <int STAGE>
static float run4(const uint4* k, const uint4* v, int n, int iters, float* out) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const int per = (n + 63) / 64;
    kAtt4<STAGE><<<64, 128>>>(k, v, n, per, out);
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) kAtt4<STAGE><<<64, 128>>>(k, v, n, per, out);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); ms /= iters;
    const double bytes = (double) n * 2048;
    printf("%-28s %.3f ms  %.1f GB/s\n", STAGE == 0 ? "mma path: pass 1 only" : (STAGE == 1 ? "mma path: + ldmatrix" : (STAGE == 3 ? "mma path: hmma, no ldmatrix" : "mma path: + mma")), ms, bytes / (ms * 1e6));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ms;
}

// normalised outputs of the two paths: max |a - b| relative to max |a| over a head
static void compare(const float* ref, const float* got, int nheads) {
    int bad = 0, worst_h = -1;
    double worst = 0.0;
    for (int g = 0; g < nheads; ++g) {
        const float* r = ref + (size_t) g * D;
        const float* t = got + (size_t) g * D;
        const double Lr = ref[NPM + g], Lt = got[NPM + g];
        double mx = 0.0, dmax = 0.0;
        for (int i = 0; i < D; ++i) {
            if (!(Lr > 0.0) || !(Lt > 0.0)) continue;
            dmax = fmax(dmax, fabs(r[i] / Lr - t[i] / Lt));
            mx = fmax(mx, fabs(r[i] / Lr));
        }
        if (mx <= 0.0) continue;
        if (dmax > 1e-2 * mx) ++bad;
        if (dmax / mx > worst) { worst = dmax / mx; worst_h = g; }
    }
    printf("heads bad (>1e-2 rel): %d of %d, worst rel %.3e at g=%d (s=%d w=%d h=%d)\n", bad, nheads, worst, worst_h,
           worst_h / 16, (worst_h / 4) % 4, worst_h % 4);
    if (worst_h >= 0) {
        const float* r = ref + (size_t) worst_h * D;
        const float* t = got + (size_t) worst_h * D;
        printf("  L ref %.6g got %.6g  m ref %.4f got %.4f\n", ref[NPM + worst_h], got[NPM + worst_h],
               ref[NPO + worst_h], got[NPO + worst_h]);
        for (int i = 0; i < 8; ++i) printf("  dim %3d ref %10.6f got %10.6f\n", i, r[i] / ref[NPM + worst_h], t[i] / got[NPM + worst_h]);
    }
}

static void compare_old(const float* ref, const float* got, int nheads) {
    double worst = 0.0, worst_abs = 0.0;
    int worst_h = -1;
    for (int g = 0; g < nheads; ++g) {
        const float* r = ref + (size_t) g * D;
        const float* t = got + (size_t) g * D;
        const double Lr = ref[NPM + g], Lt = got[NPM + g];
        double mx = 0.0, dmax = 0.0;
        for (int i = 0; i < D; ++i) {
            if (!(Lr > 0.0) || !(Lt > 0.0)) continue;
            const double a = r[i] / Lr, b = t[i] / Lt;
            dmax = fmax(dmax, fabs(a - b));
            mx = fmax(mx, fabs(a));
        }
        if (mx <= 0.0) continue;
        if (dmax / mx > worst) { worst = dmax / mx; worst_h = g; worst_abs = dmax; }
    }
    printf("mma vs SIMT: max relative difference %.3e (abs %.3e) at head %d\n", worst, worst_abs, worst_h);
}

int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 30000;
    const int iters = argc > 2 ? atoi(argv[2]) : 10;
    uint4 *k, *v; float *out, *ref;
    const size_t bytes = (size_t) n * 1024;   // per array: [pos][KV][256] f16
    CK(cudaMalloc(&k, bytes)); CK(cudaMalloc(&v, bytes));
    CK(cudaMalloc(&out, (size_t) (NPO + 2 * NH) * 4));
    CK(cudaMalloc(&ref, (size_t) (NPO + 2 * NH) * 4));
    CK(cudaMemset(k, 1, bytes)); CK(cudaMemset(v, 1, bytes));
    // make the scores non-degenerate so the softmax branch behaves like the model (keys ~ N(0,1) after conversion)
    {
        __half* hk = (__half*) malloc(bytes); __half* hv = (__half*) malloc(bytes);
        unsigned s = 12345;
        for (size_t i = 0; i < bytes / 2; ++i) {
            s = s * 1103515245u + 12345u;
            hk[i] = __float2half_rn(((int) (s >> 16) % 2000 - 1000) / 500.f);
            s = s * 1103515245u + 12345u;
            hv[i] = __float2half_rn(((int) (s >> 16) % 2000 - 1000) / 1000.f);
        }
        CK(cudaMemcpy(k, hk, bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(v, hv, bytes, cudaMemcpyHostToDevice));
        free(hk); free(hv);
    }
    printf("positions %d (K+V %.1f MB)\n", n, 2.0 * bytes / 1048576.0);
    run<0>(k, v, n, iters, out, "loads only");
    run<1>(k, v, n, iters, out, "+ score dots");
    run<2>(k, v, n, iters, out, "+ softmax (exp)");
    run<3>(k, v, n, iters, ref, "+ output FMA (full)");   // also writes the reference partials
    run4<0>(k, v, n, iters, out);
    run4<1>(k, v, n, iters, out);
    run4<3>(k, v, n, iters, out);
    run4<2>(k, v, n, iters, out);   // last: its output is the one compared with the SIMT reference
    CK(cudaDeviceSynchronize());
    {
        float* h1 = (float*) malloc((size_t) (NPO + 2 * NH) * 4);
        float* h2 = (float*) malloc((size_t) (NPO + 2 * NH) * 4);
        CK(cudaMemcpy(h1, ref, (size_t) (NPO + 2 * NH) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h2, out, (size_t) (NPO + 2 * NH) * 4, cudaMemcpyDeviceToHost));
        compare(h1, h2, NH);
        free(h1); free(h2);
    }
    return 0;
}
