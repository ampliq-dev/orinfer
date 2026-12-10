// bench/iq3test.cu — IQ3_XXS prototype for the Qwen4 engine.
//
// Takes real rows of a Q4_K tensor from the UD-Q4_K_XL file, dequantizes them with llama.cpp's dequantize_row_q4_K,
// re-quantizes them to IQ3_XXS with llama.cpp's quantize_row_iq3_xxs_ref, runs the *engine loader relayout*
// (mv::iq3_block_to_planes) into the device planes, dequantizes those with the engine's deq (mv::iq3_deq32) and
// compares bit for bit against llama.cpp's dequantize_row_iq3_xxs. Then one decode-style matvec (the engine's
// mv::warp_rows, 8 warps / 8 rows per block) on both formats: ms and GB/s.
//
// build: nvcc -O3 -arch=sm_87 -std=c++17 -DMV_SIDE_EVICT_FIRST -Iengine/qwen4 bench/iq3test.cu -o build/q4/iq3test \
//          -L/mnt/ssd/ref-qwen4-llama/build/bin -lggml-base -Wl,-rpath,/mnt/ssd/ref-qwen4-llama/build/bin
#include "../engine/qwen4/base/gguf.h"
#include "../engine/core/mv.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>

#define CKQ(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// llama.cpp ggml (libggml-base.so)
extern "C" {
void ggml_quantize_init(int type);
void quantize_row_iq3_xxs_ref(const float* x, void* y, long long k);
void dequantize_row_iq3_xxs(const void* x, float* y, long long k);
void dequantize_row_q4_K(const void* x, float* y, long long k);
}
static constexpr int QK = 256;
static constexpr int IQ3_B = 98, Q4K_B = 144;

template <int K>
__global__ void k_relayout_iq3(const uint8_t* __restrict__ src, uint8_t* codes, uint8_t* meta, half* d, long nblk) {
    const long i = blockIdx.x * (long) blockDim.x + threadIdx.x;
    if (i >= nblk) return;
    mv::iq3_block_to_planes(src + i * IQ3_B, codes + i * 64, meta + i * 32, d + i);
}
template <int K>
__global__ void k_deq_iq3(mv::FIQ3XXS<K> f, long nch, float* __restrict__ out) {
    const long i = blockIdx.x * (long) blockDim.x + threadIdx.x;
    if (i >= nch) return;
    const long r = i / (K / 32);
    const int kc = (int) (i % (K / 32));
    typename mv::FIQ3XXS<K>::R R;
    f.load(r, kc, R);
    float w[32];
    mv::FIQ3XXS<K>::deq32(R, kc, w);
#pragma unroll
    for (int j = 0; j < 32; ++j) out[i * 32 + j] = w[j];
}
// decode matvec, one warp per row (the engine's k_mv_seg / k_ffn shape for K = 2048)
template <class F, int K>
__global__ void __launch_bounds__(256) k_mv(F f, long rows, mv::Act<K> a, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = ((long) blockIdx.x * 8 + warp) * mv::rpw_for(F::CPR);
    if (row >= rows) return;
    float out[1];
    mv::warp_rows<F, K, 1>(f, row, a, out);
    if (lane == 0) y[row] = out[0];
}
// smem-grid variant of the IQ3 format (test-only experiment)
template <int K>
struct FIQ3SM {
    static constexpr int CPR = K / 32;
    using R = mv::Iq3;
    const uint8_t *codes, *meta; const half* d; const unsigned* g;
    __host__ __device__ static FIQ3SM mk(const void* a, const void* b, const void* c, const void* e) {
        return {(const uint8_t*) a, (const uint8_t*) b, (const half*) c, (const unsigned*) e};
    }
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        mv::FIQ3XXS<K> f{codes, meta, d};
        f.load(row, kc, r);
    }
    __device__ __forceinline__ float dot(const R& r, mv::Act<K> a, int kc) const {
        return mv::iq3_dot32_g<true>(r, a.qs, a.ds(), kc, g);
    }
};
// IQ3_XXS with the grid in shared memory (1 KB per block)
template <int K>
__global__ void __launch_bounds__(256) k_mv_sm(mv::FIQ3XXS<K> f, long rows, mv::Act<K> a, float* __restrict__ y) {
    __shared__ unsigned g[256];
    for (int i = threadIdx.x; i < 256; i += 256) g[i] = mv::iq3g(i);
    __syncthreads();
    auto fs = FIQ3SM<K>::mk(f.codes, f.meta, f.d, g);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = ((long) blockIdx.x * 8 + warp) * mv::rpw_for(f.CPR);
    if (row >= rows) return;
    float out[1];
    mv::warp_rows<decltype(fs), K, 1>(fs, row, a, out);
    if (lane == 0) y[row] = out[0];
}
// 2 rows per warp (more independent gathers in flight per lane)
template <class F, int K, int RPW>
__global__ void __launch_bounds__(256) k_mv_rpw(F f, long rows, mv::Act<K> a, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = ((long) blockIdx.x * 8 + warp) * RPW;
    if (row >= rows) return;
    float out[RPW];
    mv::warp_rows<F, K, RPW>(f, row, a, out);
#pragma unroll
    for (int i = 0; i < RPW; ++i)
        if (lane == i) y[row + i] = out[i];
}
// Q4_K raw blocks -> the engine's planes (same layout as k_relayout in q4_model.cu)
__global__ void k_relayout_q4k(const uint8_t* __restrict__ src, uint8_t* __restrict__ qs, uint8_t* __restrict__ meta, long nblk) {
    const long i = blockIdx.x * (long) blockDim.x + threadIdx.x;
    if (i >= nblk) return;
    const uint8_t* s = src + i * Q4K_B;
    memcpy(qs + i * 128, s + 16, 128);
    memcpy(meta + i * 16, s, 16);
}
// 32 values -> q8_1 (llama.cpp quantize_q8_1 / the engine's q8_group, host version)
static void q8_1_host(const float* x, int K, int8_t* qs, half2* ds) {
    for (int g = 0; g < K / 32; ++g) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[g * 32 + j]));
        const float d = amax / 127.f;
        float sum = 0.f;
        for (int j = 0; j < 32; ++j) {
            const int q = amax == 0.f ? 0 : (int) roundf(x[g * 32 + j] / d);
            qs[g * 32 + j] = (int8_t) q;
            sum += (float) q;
        }
        ds[g] = __floats2half2_rn(d, d * sum);
    }
}
static float h2f(half h) { return __half2float(h); }

int main(int argc, char** argv) {
    const char* model = argc > 1 ? argv[1] : "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    const char* tname = argc > 2 ? argv[2] : "blk.0.ffn_gate_exps.weight";
    const long rows = argc > 3 ? atol(argv[3]) : 4096;
    const int reps = argc > 4 ? atoi(argv[4]) : 300;
    gguf::File g(model);
    const auto& t = g.get(tname);
    if (t.type != gguf::Q4_K || t.ne[0] != 2048) { fprintf(stderr, "%s: type %u ne0 %ld\n", tname, t.type, (long) t.ne[0]); return 1; }
    if (t.ne[0] != 2048) { fprintf(stderr, "this prototype is compiled for K = 2048\n"); return 1; }
    constexpr int K = 2048;
    const long nb_row = K / QK;
    printf("tensor %s: %ld rows x %d, Q4_K, taking %ld rows\n", tname, (long) t.ne[1], K, rows);

    std::vector<uint8_t> q4raw((size_t) rows * K / QK * Q4K_B);
    FILE* f = fopen(model, "rb");
    if (!f) { perror("open"); return 1; }
    if (fseek(f, (long) t.offset, SEEK_SET) || fread(q4raw.data(), 1, q4raw.size(), f) != q4raw.size()) { fprintf(stderr, "read\n"); return 1; }
    fclose(f);

    std::vector<float> ref((size_t) rows * K);
    dequantize_row_q4_K(q4raw.data(), ref.data(), (long long) rows * K);

    // llama.cpp reference quantization of the real weights
    ggml_quantize_init(18 /* IQ3_XXS */);
    std::vector<uint8_t> iq3raw((size_t) rows * nb_row * IQ3_B);
    auto t0 = std::chrono::steady_clock::now();
    quantize_row_iq3_xxs_ref(ref.data(), iq3raw.data(), (long long) rows * K);
    auto t1 = std::chrono::steady_clock::now();
    printf("quantized %ld rows with quantize_row_iq3_xxs_ref in %.2f s\n", rows, std::chrono::duration<double>(t1 - t0).count());

    // CPU dequant of the IQ3_XXS blocks (the reference our GPU dequant must match bit for bit)
    std::vector<float> dcpu((size_t) rows * K), dgpu((size_t) rows * K);

    uint8_t *d_raw, *d_codes, *d_meta, *d_q4qs, *d_q4meta;
    half* d_d;
    CKQ(cudaMalloc(&d_raw, std::max(iq3raw.size(), q4raw.size())));
    CKQ(cudaMalloc(&d_codes, (size_t) rows * K / 4));
    CKQ(cudaMalloc(&d_meta, (size_t) rows * K / 8));
    CKQ(cudaMalloc(&d_d, (size_t) rows * K / 128));
    CKQ(cudaMalloc(&d_q4qs, (size_t) rows * K / 2));
    CKQ(cudaMalloc(&d_q4meta, (size_t) rows * K / 16));
    float *d_out;
    CKQ(cudaMalloc(&d_out, (size_t) rows * K * 4));
    CKQ(cudaMemcpy(d_raw, iq3raw.data(), iq3raw.size(), cudaMemcpyHostToDevice));
    const long nblk = rows * nb_row;
    k_relayout_iq3<K><<<(nblk + 255) / 256, 256>>>(d_raw, d_codes, d_meta, (half*) d_d, nblk);
    CKQ(cudaGetLastError());
    auto fiq = mv::FIQ3XXS<K>::mk(d_codes, d_meta, d_d, nullptr);
    k_deq_iq3<K><<<(rows * (K / 32) + 255) / 256, 256>>>(fiq, rows * (K / 32), d_out);
    CKQ(cudaGetLastError());
    CKQ(cudaMemcpy(dgpu.data(), d_out, dgpu.size() * 4, cudaMemcpyDeviceToHost));
    dequantize_row_iq3_xxs(iq3raw.data(), dcpu.data(), (long long) rows * K);
    size_t bad = 0, first = (size_t) -1;
    for (size_t i = 0; i < dcpu.size(); ++i)
        if (memcmp(&dcpu[i], &dgpu[i], 4)) { if (first == (size_t) -1) first = i; ++bad; }
    printf("dequant vs llama.cpp dequantize_row_iq3_xxs: %zu / %zu values differ%s", bad, dcpu.size(), bad ? "  <-- FAIL" : "  BIT-EXACT");
    if (bad) printf(" (first at %zu: %.9g vs %.9g)", first, dcpu[first], dgpu[first]);
    printf("\n");

    // Q4_K planes of the same rows for the speed comparison
    CKQ(cudaMemcpy(d_raw, q4raw.data(), q4raw.size(), cudaMemcpyHostToDevice));
    k_relayout_q4k<<<(nblk + 255) / 256, 256>>>(d_raw, d_q4qs, d_q4meta, nblk);
    CKQ(cudaGetLastError());

    // activation (deterministic, a few large values like a residual vector) and its q8_1
    std::vector<float> x(K);
    for (int i = 0; i < K; ++i) x[i] = sinf(i * 0.017f) * (1.f + 0.5f * sinf(i * 0.0011f)) + (i % 257 == 0 ? 3.f : 0.f);
    std::vector<int8_t> aq(K + K / 8);
    q8_1_host(x.data(), K, aq.data(), reinterpret_cast<half2*>(aq.data() + K));
    int8_t* d_a;
    CKQ(cudaMalloc(&d_a, aq.size()));
    CKQ(cudaMemcpy(d_a, aq.data(), aq.size(), cudaMemcpyHostToDevice));
    mv::Act<K> act{(const int8_t*) d_a};
    float* d_y;
    CKQ(cudaMalloc(&d_y, rows * 4));

    // correctness of the matvec vs a double-precision dot on the llama.cpp-dequantized weights and the same q8_1 activation
    auto fq4 = mv::FQ4K<K>::mk(d_q4qs, d_q4meta, nullptr, nullptr);
    k_mv<decltype(fiq), K><<<(rows + 7) / 8, 256>>>(fiq, rows, act, d_y);
    CKQ(cudaGetLastError());
    std::vector<float> y(rows);
    CKQ(cudaMemcpy(y.data(), d_y, rows * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (long r = 0; r < std::min(rows, 4L); ++r) {
        const float* w = dcpu.data() + (size_t) r * K;
        const int8_t* q = aq.data() + 0;
        const half2* ds = reinterpret_cast<const half2*>(aq.data() + K);
        double s = 0, worstc = 0;
        int worstk = -1;
        for (int kc = 0; kc < K / 32; ++kc) {
            const double d8 = __low2float(ds[kc]);
            double c = 0;
            for (int j = 0; j < 32; ++j) c += (double) w[kc * 32 + j] * (double) q[kc * 32 + j] * d8;
            if (fabs(c) > fabs(worstc)) { worstc = c; worstk = kc; }
            s += c;
        }
        if (r == 0) printf("  chunk sums: worst kc %d = %.4f, sum %.4f; q[0..7] %d %d %d %d %d %d %d %d, d8[0] %.6f, ds[0] half bits %04x\n",
                          worstk, worstc, s, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], (double) __low2float(ds[0]),
                          (unsigned) reinterpret_cast<const unsigned short*>(ds)[0]);
        const double err = fabs(s - y[r]) / std::max(1e-9, fabs(s));
        if (r == 0) {
            double sx = 0, sw = 0;
            for (int i = 0; i < K; ++i) { sx += (double) w[i] * x[i]; sw += fabs((double) w[i]); }
            printf("matvec row 0: engine %.6f, fp64 q8 ref %.6f, fp64 x ref %.6f, sum|w| %.3f\n", y[r], s, sx, sw);
            printf("  w[0..3] %.6f %.6f %.6f %.6f   q %.4f ds %.6f   y[0..3] %.6f %.6f %.6f %.6f\n",
                   w[0], w[1], w[2], w[3], (double) q[0], (double) __low2float(ds[0]), y[0], y[1], y[2], y[3]);
        }
        worst = std::max(worst, err);
    }
    printf("matvec rows 0-3 max relative error vs fp64: %.3g\n", worst);

    // speed: identical kernel shape, IQ3_XXS vs Q4_K, same rows
    auto bench = [&](auto fmt, size_t rowbytes, const char* name) {
        using F = decltype(fmt);
        for (int i = 0; i < 10; ++i) k_mv<F, K><<<(rows + 7) / 8, 256>>>(fmt, rows, act, d_y);
        CKQ(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CKQ(cudaEventCreate(&e0)); CKQ(cudaEventCreate(&e1));
        CKQ(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) k_mv<F, K><<<(rows + 7) / 8, 256>>>(fmt, rows, act, d_y);
        CKQ(cudaEventRecord(e1)); CKQ(cudaEventSynchronize(e1));
        float ms = 0; CKQ(cudaEventElapsedTime(&ms, e0, e1));
        const double per = ms / reps;
        const double gbs = (double) rows * rowbytes / (per * 1e6);
        printf("%-10s %8.3f ms  %7.1f GB/s  (%ld rows x %zu B)\n", name, per, gbs, rows, rowbytes);
        CKQ(cudaEventDestroy(e0)); CKQ(cudaEventDestroy(e1));
    };
    bench(fq4, (size_t) K / QK * Q4K_B, "Q4_K");
    bench(fiq, (size_t) K / QK * IQ3_B, "IQ3_XXS");
    {   // IQ3_XXS 2 rows/warp
        for (int i = 0; i < 10; ++i) k_mv_rpw<decltype(fiq), K, 2><<<(rows / 2 + 7) / 8, 256>>>(fiq, rows, act, d_y);
        CKQ(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CKQ(cudaEventCreate(&e0)); CKQ(cudaEventCreate(&e1));
        CKQ(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) k_mv_rpw<decltype(fiq), K, 2><<<(rows / 2 + 7) / 8, 256>>>(fiq, rows, act, d_y);
        CKQ(cudaEventRecord(e1)); CKQ(cudaEventSynchronize(e1));
        float ms = 0; CKQ(cudaEventElapsedTime(&ms, e0, e1));
        printf("%-10s %8.3f ms  %7.1f GB/s  (2 rows/warp)\n", "IQ3_XXS", ms / reps,
               (double) rows * ((size_t) K / QK * IQ3_B) / (ms / reps * 1e6));
        CKQ(cudaEventDestroy(e0)); CKQ(cudaEventDestroy(e1));
    }
    {   // grid in shared memory
        for (int i = 0; i < 10; ++i) k_mv_sm<K><<<(rows + 7) / 8, 256>>>(fiq, rows, act, d_y);
        CKQ(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CKQ(cudaEventCreate(&e0)); CKQ(cudaEventCreate(&e1));
        CKQ(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) k_mv_sm<K><<<(rows + 7) / 8, 256>>>(fiq, rows, act, d_y);
        CKQ(cudaEventRecord(e1)); CKQ(cudaEventSynchronize(e1));
        float ms = 0; CKQ(cudaEventElapsedTime(&ms, e0, e1));
        printf("%-10s %8.3f ms  %7.1f GB/s  (grid in shared memory)\n", "IQ3_XXS", ms / reps,
               (double) rows * ((size_t) K / QK * IQ3_B) / (ms / reps * 1e6));
        CKQ(cudaEventDestroy(e0)); CKQ(cudaEventDestroy(e1));
    }

    cudaFree(d_raw); cudaFree(d_codes); cudaFree(d_meta); cudaFree(d_d); cudaFree(d_q4qs); cudaFree(d_q4meta);
    cudaFree(d_out); cudaFree(d_a); cudaFree(d_y);
    return 0;
}
