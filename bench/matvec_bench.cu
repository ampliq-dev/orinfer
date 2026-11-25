// matvec_bench: can a decode matvec (T=1) stream GGUF-quantized weights at >= 160 GB/s on Orin?
//
// Layouts are "row-split planes" (DESIGN §1.4): codes in one 16 B-aligned plane per row, scales in
// another, so each lane issues 16 B loads. Values are random; only bandwidth is measured, but every
// kernel computes the real dequantized dot product, so the instruction mix is the production one.
//
//   Q8_0 : codes int8 [rows][K], scales fp16 [rows][K/32]                       (8.5 bpw)
//   Q4_K : codes u8   [rows][K/2] (GGUF nibble order kept), meta 16 B per 256: d, dmin, 12 B scales (4.5 bpw)
//   Q5_0 : low nibbles [rows][K/2], high bits u32 [rows][K/32], scales fp16 [rows][K/32]   (5.5 bpw)
//
// Activation: f32 in shared memory. Each warp computes one row; NW warps per block.
// Experts: grid.y = expert slot, ids read from device memory (as a graph-captured decode would).
// Timing: cudaEvent over REPS launches; L2 (4 MiB) flushed by a 16 MiB write before each timed launch
// unless the matrix itself exceeds it many times over.
//
// build: nvcc -O3 -arch=sm_87 -o matvec_bench matvec_bench.cu
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

// ---------------------------------------------------------------- Q8_0
template <int NW>
__global__ void __launch_bounds__(NW * 32) mv_q8(const int8_t* __restrict__ codes, const half* __restrict__ scales,
                                                  const float* __restrict__ x, float* __restrict__ y, int rows, int K,
                                                  const int* __restrict__ ids, long expert_stride_rows) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < K; i += NW * 32) xs[i] = x[i];
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * NW + warp;
    if (row >= rows) return;
    long r = row;
    if (ids) r += (long) ids[blockIdx.y] * expert_stride_rows;
    const int4* c = reinterpret_cast<const int4*>(codes + r * K);
    const half* s = scales + r * (K / 32);
    const int n16 = K / 16;
    float acc = 0.f;
#pragma unroll 4
    for (int i = lane; i < n16; i += 32) {
        int4 v = __ldg(c + i);
        const float sc = __half2float(s[i >> 1]);
        const int8_t* b = reinterpret_cast<const int8_t*>(&v);
        const float* xp = xs + i * 16;
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) a += float(b[j]) * xp[j];
        acc += a * sc;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[(long) blockIdx.y * rows + row] = acc;
}

// ---------------------------------------------------------------- Q4_K (codes plane + 16 B meta per 256)
__device__ __forceinline__ void q4k_scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <int NW>
__global__ void __launch_bounds__(NW * 32) mv_q4k(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ meta,
                                                   const float* __restrict__ x, float* __restrict__ y, int rows, int K,
                                                   const int* __restrict__ ids, long expert_stride_rows) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < K; i += NW * 32) xs[i] = x[i];
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * NW + warp;
    if (row >= rows) return;
    long r = row;
    if (ids) r += (long) ids[blockIdx.y] * expert_stride_rows;
    const int4* c = reinterpret_cast<const int4*>(codes + r * (K / 2));
    const uint8_t* mt = meta + r * (K / 256) * 16;
    // GGUF Q4_K: 128 code bytes per 256 values; byte b of 32-byte group g (g=0..3) holds value
    // 64g+b in the low nibble and 64g+32+b in the high nibble. A 16 B chunk i covers group i/2.
    const int n16 = K / 32;  // 16 B chunks per row
    float acc = 0.f;
#pragma unroll 2
    for (int i = lane; i < n16; i += 32) {
        int4 v = __ldg(c + i);
        const int sb = i >> 3;            // superblock (8 chunks of 16 B)
        const int g = (i & 7) >> 1;       // 32-byte group within superblock
        const int half16 = i & 1;         // first or second 16 bytes of the group
        const uint8_t* m = mt + sb * 16;
        const float d = __half2float(*reinterpret_cast<const half*>(m));
        const float dmin = __half2float(*reinterpret_cast<const half*>(m + 2));
        int s0, m0, s1, m1;
        q4k_scale_min(2 * g, m + 4, s0, m0);
        q4k_scale_min(2 * g + 1, m + 4, s1, m1);
        const float* xl = xs + sb * 256 + g * 64 + half16 * 16;   // low nibbles
        const float* xh = xl + 32;                                // high nibbles
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
        float al = 0.f, ah = 0.f, sl = 0.f, sh = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            al += float(b[j] & 0xF) * xl[j]; sl += xl[j];
            ah += float(b[j] >> 4) * xh[j]; sh += xh[j];
        }
        acc += d * (s0 * al + s1 * ah) - dmin * (m0 * sl + m1 * sh);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[(long) blockIdx.y * rows + row] = acc;
}

// ---------------------------------------------------------------- Q5_0
template <int NW>
__global__ void __launch_bounds__(NW * 32) mv_q5_0(const uint8_t* __restrict__ lo, const uint32_t* __restrict__ hi,
                                                    const half* __restrict__ scales, const float* __restrict__ x,
                                                    float* __restrict__ y, int rows, int K, const int* __restrict__ ids,
                                                    long expert_stride_rows) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < K; i += NW * 32) xs[i] = x[i];
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * NW + warp;
    if (row >= rows) return;
    long r = row;
    if (ids) r += (long) ids[blockIdx.y] * expert_stride_rows;
    const int4* c = reinterpret_cast<const int4*>(lo + r * (K / 2));
    const uint32_t* h = hi + r * (K / 32);
    const half* s = scales + r * (K / 32);
    const int nb = K / 32;  // one 16 B chunk per 32-value block
    float acc = 0.f;
#pragma unroll 2
    for (int i = lane; i < nb; i += 32) {
        int4 v = __ldg(c + i);
        const uint32_t qh = __ldg(h + i);
        const float d = __half2float(s[i]);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
        const float* xp = xs + i * 32;
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q0 = (b[j] & 0xF) | (((qh >> j) & 1) << 4);
            const int q1 = (b[j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
            a += float(q0 - 16) * xp[j] + float(q1 - 16) * xp[j + 16];
        }
        acc += a * d;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[(long) blockIdx.y * rows + row] = acc;
}

// ---------------------------------------------------------------- harness
static void* dalloc_rand(size_t bytes) {
    void* p; CK(cudaMalloc(&p, bytes));
    std::vector<uint32_t> h((bytes + 3) / 4);
    uint32_t s = 1234567u;
    for (auto& v : h) { s = s * 1664525u + 1013904223u; v = s & 0x3BFF3BFFu; }  // keep fp16 scales finite
    CK(cudaMemcpy(p, h.data(), bytes, cudaMemcpyHostToDevice));
    return p;
}

static char* g_flush; static const size_t FLUSH = 16u << 20;
__global__ void flush_k(char* p, size_t n) { for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = (char) i; }

template <class F>
static double time_it(F launch, int reps, bool flush) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        if (flush) flush_k<<<64, 256>>>(g_flush, FLUSH);
        CK(cudaEventRecord(a));
        launch();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, (double) ms);
    }
    CK(cudaGetLastError());
    return best;
}

int main() {
    CK(cudaMalloc(&g_flush, FLUSH));
    float *x, *y; CK(cudaMalloc(&x, 1 << 20)); CK(cudaMalloc(&y, 64 << 20));
    { std::vector<float> h(1 << 18, 0.01f); CK(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
    int* ids; CK(cudaMalloc(&ids, 64));
    { int h[8] = {3, 17, 40, 41, 77, 90, 101, 127}; CK(cudaMemcpy(ids, h, sizeof h, cudaMemcpyHostToDevice)); }
    const int REPS = 30;
    printf("%-34s %10s %10s %9s %8s\n", "case", "MB", "us", "GB/s", "warps/b");

    struct Q8Case { const char* name; int rows, K; };
    for (Q8Case cs : {Q8Case{"q8_0 k/v 1024x2304", 1024, 2304}, Q8Case{"q8_0 o-proj 2304x3072", 2304, 3072},
                      Q8Case{"q8_0 q/gate 3072x2304", 3072, 2304}, Q8Case{"q8_0 fused qkvg+ 8632x2304", 8632, 2304},
                      Q8Case{"q8_0 head 200064x2304", 200064, 2304}}) {
        const size_t cb = (size_t) cs.rows * cs.K, sb = (size_t) cs.rows * (cs.K / 32) * 2;
        auto* c = (int8_t*) dalloc_rand(cb); auto* s = (half*) dalloc_rand(sb);
        const double mb = (cb + sb) / 1e6;
        for (int nw : {2, 4, 8}) {
            auto run = [&] {
                dim3 g((cs.rows + nw - 1) / nw);
                size_t sh = cs.K * 4;
                if (nw == 2) mv_q8<2><<<g, 64, sh>>>(c, s, x, y, cs.rows, cs.K, nullptr, 0);
                if (nw == 4) mv_q8<4><<<g, 128, sh>>>(c, s, x, y, cs.rows, cs.K, nullptr, 0);
                if (nw == 8) mv_q8<8><<<g, 256, sh>>>(c, s, x, y, cs.rows, cs.K, nullptr, 0);
            };
            const double ms = time_it(run, REPS, mb < 64);
            printf("%-34s %10.2f %10.1f %9.1f %8d\n", cs.name, mb, ms * 1e3, mb / 1e3 / (ms / 1e3) , nw);
        }
        CK(cudaFree(c)); CK(cudaFree(s));
    }
    // experts: 128 experts in the bank, 8 selected
    {
        const int E = 128, rows = 2304, K = 2304;
        const size_t cb = (size_t) E * rows * K / 2, mbts = (size_t) E * rows * (K / 256) * 16;
        auto* c = (uint8_t*) dalloc_rand(cb); auto* m = (uint8_t*) dalloc_rand(mbts);
        const double mb = 8.0 * (cb + mbts) / E / 1e6;
        for (int nw : {2, 4, 8}) {
            auto run = [&] {
                dim3 g((rows + nw - 1) / nw, 8);
                size_t sh = K * 4;
                if (nw == 2) mv_q4k<2><<<g, 64, sh>>>(c, m, x, y, rows, K, ids, rows);
                if (nw == 4) mv_q4k<4><<<g, 128, sh>>>(c, m, x, y, rows, K, ids, rows);
                if (nw == 8) mv_q4k<8><<<g, 256, sh>>>(c, m, x, y, rows, K, ids, rows);
            };
            const double ms = time_it(run, REPS, true);
            printf("%-34s %10.2f %10.1f %9.1f %8d\n", "q4_K experts gate_up 8x2304x2304", mb, ms * 1e3, mb / 1e3 / (ms / 1e3), nw);
        }
        CK(cudaFree(c)); CK(cudaFree(m));
    }
    {
        const int E = 128, rows = 2304, K = 1152;
        const size_t lb = (size_t) E * rows * K / 2, hb = (size_t) E * rows * (K / 32) * 4, sb = (size_t) E * rows * (K / 32) * 2;
        auto* lo = (uint8_t*) dalloc_rand(lb); auto* hi = (uint32_t*) dalloc_rand(hb); auto* s = (half*) dalloc_rand(sb);
        const double mb = 8.0 * (lb + hb + sb) / E / 1e6;
        for (int nw : {2, 4, 8}) {
            auto run = [&] {
                dim3 g((rows + nw - 1) / nw, 8);
                size_t sh = K * 4;
                if (nw == 2) mv_q5_0<2><<<g, 64, sh>>>(lo, hi, s, x, y, rows, K, ids, rows);
                if (nw == 4) mv_q5_0<4><<<g, 128, sh>>>(lo, hi, s, x, y, rows, K, ids, rows);
                if (nw == 8) mv_q5_0<8><<<g, 256, sh>>>(lo, hi, s, x, y, rows, K, ids, rows);
            };
            const double ms = time_it(run, REPS, true);
            printf("%-34s %10.2f %10.1f %9.1f %8d\n", "q5_0 experts down 8x2304x1152", mb, ms * 1e3, mb / 1e3 / (ms / 1e3), nw);
        }
    }
    return 0;
}
