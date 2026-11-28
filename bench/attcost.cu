// attcost — where the depth attention kernel spends its time (sm_87): the real k_att3 inner loop with pieces switched
// off. Same layout and launch as k_att3: 64 blocks x 128 (4 warps), warp w = KV head w/2 + query heads (w%2)*4.
//   build: /usr/local/cuda/bin/nvcc -O3 -arch=sm_87 -std=c++17 bench/attcost.cu -o build/attcost
//   run:   GPU_RUN_GB=4 gpu-run build build/attcost [N positions] [iters]
// MODE: 0 loads only | 1 + score dots | 2 + online softmax (exp, rescale) | 3 full (output accumulation + write)
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

constexpr int G = 4, D = 256, KV = 2;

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
    if (threadIdx.x == 0 && o[0][0] == 12345.f) out[blockIdx.x] = o[0][0] + m[0] + ls[0];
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

int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 30000;
    const int iters = argc > 2 ? atoi(argv[2]) : 10;
    uint4 *k, *v; float* out;
    const size_t bytes = (size_t) n * 1024;   // per array: [pos][KV][256] f16
    CK(cudaMalloc(&k, bytes)); CK(cudaMalloc(&v, bytes)); CK(cudaMalloc(&out, 64 * 4));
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
    run<3>(k, v, n, iters, out, "+ output FMA (full)");
    runw8(k, v, n, iters, out);
    return 0;
}
