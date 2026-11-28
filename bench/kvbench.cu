// kvbench — DRAM ceiling of the Ornith decode attention read patterns (sm_87, this box).
//   build: /usr/local/cuda/bin/nvcc -O3 -arch=sm_87 -std=c++17 bench/kvbench.cu -o build/kvbench
//   run:   GPU_RUN_GB=4 gpu-run build build/kvbench [N positions]
// Patterns over the real layout st.k / st.v: [pos][KV head][256] f16 (1 KB per position per array, K and V separate).
//   A  v2 k_att2: 128 blocks (64 splits x 2 KV heads), warp w of a block takes every 4th position of its split (4 KB
//      stride), one warp per KV head, 8 query heads per warp.
//   B  v3 k_att3: 64 blocks (one per split), the four warps walk the same positions (1 KB stride); 2 warps read each
//      KV head's row (the second should hit L1).
//   C  sequential: 64 blocks, each reads one contiguous slice of K and of V (the ceiling of the array).
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

__device__ __forceinline__ unsigned long long acc4(uint4 a) { return (unsigned long long) a.x + a.y + a.z + a.w; }

__global__ void __launch_bounds__(128) kA(const uint4* __restrict__ k, const uint4* __restrict__ v, int n, int per,
                                          unsigned long long* out) {
    const int s = blockIdx.x, j = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int p0 = s * per, p1 = min(n, p0 + per);
    unsigned long long acc = 0;
    for (int p = p0 + w; p < p1; p += 4) {
        const size_t row = ((size_t) p * 2 + j) * 32 + l;   // uint4 = 16 B, 32 per row
        const uint4 a = __ldg(k + row), b = __ldg(v + row);
        acc += acc4(a) + acc4(b);
    }
    if (acc == 0xdeadbeefull) out[0] = acc;
}

__global__ void __launch_bounds__(128) kB(const uint4* __restrict__ k, const uint4* __restrict__ v, int n, int per,
                                          unsigned long long* out) {
    const int s = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int j = w >> 1;
    const int p0 = s * per, p1 = min(n, p0 + per);
    unsigned long long acc = 0;
    for (int p = p0; p < p1; ++p) {
        const size_t row = ((size_t) p * 2 + j) * 32 + l;
        const uint4 a = __ldg(k + row), b = __ldg(v + row);
        acc += acc4(a) + acc4(b);
    }
    if (acc == 0xdeadbeefull) out[0] = acc;
}

__global__ void __launch_bounds__(128) kC(const uint4* __restrict__ k, const uint4* __restrict__ v, int n4,
                                          unsigned long long* out) {
    const size_t chunk = (size_t) n4 / gridDim.x;   // uint4 elements per block
    const size_t beg = chunk * blockIdx.x, end = blockIdx.x + 1 == gridDim.x ? n4 : beg + chunk;
    unsigned long long acc = 0;
    for (size_t i = beg + threadIdx.x; i < end; i += blockDim.x) {
        const uint4 a = __ldg(k + i), b = __ldg(v + i);
        acc += acc4(a) + acc4(b);
    }
    if (acc == 0xdeadbeefull) out[0] = acc;
}

static float bench(void (*launch)(const uint4*, const uint4*, int, unsigned long long*), const uint4* k,
                   const uint4* v, int n, int iters, unsigned long long* out) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    launch(k, v, n, out);   // warm-up
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) launch(k, v, n, out);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ms / iters;
}
static void launchA(const uint4* k, const uint4* v, int n, unsigned long long* o) {
    kA<<<dim3(64, 2), 128>>>(k, v, n, (n + 63) / 64, o);
}
static void launchB(const uint4* k, const uint4* v, int n, unsigned long long* o) {
    kB<<<64, 128>>>(k, v, n, (n + 63) / 64, o);
}
static void launchC(const uint4* k, const uint4* v, int n, unsigned long long* o) {
    kC<<<64, 128>>>(k, v, n * 64, o);
}

int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 30000;
    const int iters = argc > 2 ? atoi(argv[2]) : 10;
    const size_t bytes = (size_t) n * 2048;   // K + V, both KV heads
    uint4* k; uint4* v; unsigned long long* o;
    CK(cudaMalloc(&k, bytes / 2)); CK(cudaMalloc(&v, bytes / 2)); CK(cudaMalloc(&o, 8));
    CK(cudaMemset(k, 1, bytes / 2)); CK(cudaMemset(v, 1, bytes / 2));
    printf("positions %d, K+V %.1f MB\n", n, bytes / 1048576.0);
    struct { const char* name; void (*launch)(const uint4*, const uint4*, int, unsigned long long*); } pats[] = {
        {"A v2 (128 blk, 4-pos stride, 1 warp/KV head)", launchA},
        {"B v3 (64 blk, 1-pos stride, 2 warps/KV head)", launchB},
        {"C sequential slice (64 blk)", launchC},
    };
    for (auto& p : pats) {
        const float ms = bench(p.launch, k, v, n, iters, o);
        printf("%-46s %.3f ms  %.1f GB/s\n", p.name, ms, bytes / (ms * 1e6));
    }
    return 0;
}
