// rdbench.cu — read-only DRAM bandwidth sweep (no model): load flavour x loads in flight per thread x block size x
// blocks per SM x access pattern, over a 1 GiB buffer, best of R passes (cudaEvent). Usage: rdbench [MiB] [reps]
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

enum { L_PLAIN, L_LDG, L_STREAM, L_NC256, L_STREAM256, L_CG };
template <int LK> __device__ __forceinline__ int4 ld(const int4* p) {
    int4 r;
    if constexpr (LK == L_PLAIN) r = *p;
    else if constexpr (LK == L_LDG) r = __ldg(p);
    else if constexpr (LK == L_STREAM) {
        uint64_t pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.s32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    } else if constexpr (LK == L_NC256) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    } else if constexpr (LK == L_STREAM256) {
        uint64_t pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.s32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    }
    return r;
}
// PAT 0: grid-stride, each step the whole grid reads one contiguous span (threads adjacent);
// PAT 1: one contiguous range per block (block-local stride = blockDim)
template <int LK, int U, int PAT>
__global__ void k_read(const int4* __restrict__ a, long n, int* out) {
    int acc = 0;
    if (PAT == 0) {
        const long T = (long) gridDim.x * blockDim.x;
        for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += T * U) {
            int4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = (i + u * T < n) ? ld<LK>(a + i + u * T) : make_int4(0, 0, 0, 0);
#pragma unroll
            for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
        }
    } else {
        const long per = (n + gridDim.x - 1) / gridDim.x, b0 = blockIdx.x * per, b1 = min(n, b0 + per);
        for (long i = b0 + threadIdx.x; i < b1; i += (long) blockDim.x * U) {
            int4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = (i + u * blockDim.x < b1) ? ld<LK>(a + i + u * blockDim.x) : make_int4(0, 0, 0, 0);
#pragma unroll
            for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
        }
    }
    if (acc == 0x12345678) out[0] = acc;
}

static const char* LN[] = {"plain", "ldg", "stream(evict_first)", "nc.L2::256B", "stream+L2::256B", "cg"};
int main(int argc, char** argv) {
    const long MiB = argc > 1 ? atol(argv[1]) : 1024; const int R = argc > 2 ? atoi(argv[2]) : 10;
    const long n = MiB * 1024 * 1024 / 16;
    int4* a; CK(cudaMalloc(&a, n * 16)); CK(cudaMemset(a, 1, n * 16));
    int* out; CK(cudaMalloc(&out, 4));
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    double best_all = 0; char best_s[160] = "";
    auto run = [&](auto kern, const char* lname, int U, int pat, int thr, int bps) {
        const int grid = sms * bps;
        kern<<<grid, thr>>>(a, n, out); CK(cudaDeviceSynchronize());
        float best = 1e30f;
        for (int r = 0; r < R; ++r) {
            CK(cudaEventRecord(e0)); kern<<<grid, thr>>>(a, n, out); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float t; CK(cudaEventElapsedTime(&t, e0, e1)); if (t < best) best = t;
        }
        const double gbs = n * 16.0 / best / 1e6;
        printf("%-22s U%-2d pat %d thr %4d blk/SM %2d : %6.1f GB/s\n", lname, U, pat, thr, bps, gbs);
        if (gbs > best_all) { best_all = gbs; snprintf(best_s, sizeof best_s, "%s U%d pat %d thr %d blk/SM %d", lname, U, pat, thr, bps); }
    };
#define SWEEP(LK) \
    for (int pat = 0; pat < 2; ++pat) for (int thr : {128, 256, 512, 1024}) for (int bps : {1, 2, 4, 8, 16}) { \
        if (thr * bps > 2048) continue; \
        if (pat == 0) { run(k_read<LK, 1, 0>, LN[LK], 1, 0, thr, bps); run(k_read<LK, 4, 0>, LN[LK], 4, 0, thr, bps); run(k_read<LK, 8, 0>, LN[LK], 8, 0, thr, bps); } \
        else { run(k_read<LK, 1, 1>, LN[LK], 1, 1, thr, bps); run(k_read<LK, 4, 1>, LN[LK], 4, 1, thr, bps); run(k_read<LK, 8, 1>, LN[LK], 8, 1, thr, bps); } }
    SWEEP(L_PLAIN) SWEEP(L_LDG) SWEEP(L_STREAM) SWEEP(L_NC256) SWEEP(L_STREAM256) SWEEP(L_CG)
    printf("best: %.1f GB/s with %s\n", best_all, best_s);
    // reference: cudaMemcpy D2D of half the buffer (counted as read + write traffic)
    float best = 1e30f;
    for (int r = 0; r < R; ++r) {
        CK(cudaEventRecord(e0)); CK(cudaMemcpyAsync(a + n / 2, a, n / 2 * 16, cudaMemcpyDeviceToDevice)); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float t; CK(cudaEventElapsedTime(&t, e0, e1)); if (t < best) best = t;
    }
    printf("cudaMemcpy D2D %ld MiB: %.1f GB/s read+write\n", MiB / 2, n * 16.0 / best / 1e6);
    return 0;
}
