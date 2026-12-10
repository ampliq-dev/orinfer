// bench/iq2probe.cu — IQ2_XXS throughput probe (not production support): is the rest of the RCO ladder's
// lookup-per-8-values dot faster per byte than IQ3_XXS on Orin? Same harness as iq3test.cu.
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
extern "C" {
void ggml_quantize_init(int type);
size_t quantize_iq2_xxs(const float* src, void* dst, long long nrows, long long n_per_row, const float* imatrix);
void dequantize_row_iq2_xxs(const void* x, float* y, long long k);
void dequantize_row_q4_K(const void* x, float* y, long long k);
}
static constexpr int QK = 256, IQ2_B = 66, Q4K_B = 144;

static __device__ unsigned long long mv_iq2_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};
struct Iq2 { uint2 c; half d; };   // 8 B of codes+signs/scale, block scale
__device__ __forceinline__ float iq2_dot32(const Iq2& r, const int8_t* aqs, const half2* ads, int kc) {
    const int4* ap = reinterpret_cast<const int4*>(aqs + kc * 32);
    const int4 x0 = ap[0], x1 = ap[1];
    const int xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    int s = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned sg = (r.c.y >> (7 * l)) & 127u;
        const unsigned sgb = (sg ^ ((__popc(sg) & 1u) << 7)) * 0x01010101u;
        const unsigned long long g = __ldg(&mv_iq2_grid[(r.c.x >> (8 * l)) & 0xFF]);
        const int m0 = (int) __vcmpne4((int) (sgb & 0x08040201u), 0);
        const int m1 = (int) __vcmpne4((int) (sgb & 0x80402010u), 0);
        s = mv::dp4a((int) __vsub4((unsigned) (g & 0xFFFFFFFFu) ^ (unsigned) m0, (unsigned) m0), xw[2 * l], s);
        s = mv::dp4a((int) __vsub4((unsigned) (g >> 32) ^ (unsigned) m1, (unsigned) m1), xw[2 * l + 1], s);
    }
    const float db = __half2float(r.d) * (0.5f + (float) ((r.c.y >> 28) & 0xF)) * 0.25f;
    return db * __low2float(ads[kc]) * (float) s;
}
template <int K>
struct FIQ2XXS {
    static constexpr int CPR = K / 32;
    using R = Iq2;
    const uint8_t* codes; const half* d;
    __host__ __device__ static FIQ2XXS mk(const void* a, const void* b, const void*, const void*) { return {(const uint8_t*) a, (const half*) b}; }
    template <bool S = true>
    __device__ __forceinline__ void load(long row, int kc, R& r) const {
        const uint2* p = reinterpret_cast<const uint2*>(codes + row * (K / 4)) + kc;
        r.c = S ? mv::ldg_stream2(p) : __ldg(p);
        r.d = mv::ldg_side(d + row * (K / 256) + (kc >> 3));
    }
    __device__ __forceinline__ float dot(const R& r, mv::Act<K> a, int kc) const { return iq2_dot32(r, a.qs, a.ds(), kc); }
};
__global__ void k_relayout_iq2(const uint8_t* __restrict__ src, uint8_t* codes, half* d, long nblk) {
    const long i = blockIdx.x * (long) blockDim.x + threadIdx.x;
    if (i >= nblk) return;
    const uint8_t* s = src + i * IQ2_B;
    for (int j = 0; j < 8; ++j) {   // 8 x 32-value groups: 8 B each
        uint2 v;
        memcpy(&v, s + 2 + j * 8, 8);
        *reinterpret_cast<uint2*>(codes + i * 64 + j * 8) = v;
    }
    uint16_t h; memcpy(&h, s, 2);
    d[i] = __ushort_as_half(h);
}
template <int K>
__global__ void k_deq_iq2(FIQ2XXS<K> f, long nch, float* __restrict__ out) {
    const long i = blockIdx.x * (long) blockDim.x + threadIdx.x;
    if (i >= nch) return;
    const long r = i / (K / 32);
    const int kc = (int) (i % (K / 32));
    typename FIQ2XXS<K>::R R;
    f.load(r, kc, R);
    const float db = __half2float(R.d) * (0.5f + (float) ((R.c.y >> 28) & 0xF)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned sg = (R.c.y >> (7 * l)) & 127u;
        const unsigned bits = sg ^ ((__popc(sg) & 1u) << 7);
        const unsigned long long g = __ldg(&mv_iq2_grid[(R.c.x >> (8 * l)) & 0xFF]);
        for (int j = 0; j < 4; ++j) {
            const float v1 = db * (float) (int) ((g >> (8 * j)) & 0xFF);
            const float v2 = db * (float) (int) ((g >> (32 + 8 * j)) & 0xFF);
            out[i * 32 + 8 * l + j] = (bits >> j) & 1u ? -v1 : v1;
            out[i * 32 + 8 * l + j + 4] = (bits >> (j + 4)) & 1u ? -v2 : v2;
        }
    }
}
template <class F, int K, int RPW>
__global__ void __launch_bounds__(256) k_mv(F f, long rows, mv::Act<K> a, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = ((long) blockIdx.x * 8 + warp) * RPW;
    if (row >= rows) return;
    float out[RPW];
    mv::warp_rows<F, K, RPW>(f, row, a, out);
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i) y[row + i] = out[i];
}
__global__ void k_relayout_q4k(const uint8_t* __restrict__ src, uint8_t* __restrict__ qs, uint8_t* __restrict__ meta, long nblk) {
    const long i = blockIdx.x * (long) blockDim.x + threadIdx.x;
    if (i >= nblk) return;
    const uint8_t* s = src + i * Q4K_B;
    memcpy(qs + i * 128, s + 16, 128);
    memcpy(meta + i * 16, s, 16);
}
static void q8_1_host(const float* x, int K, int8_t* qs, half2* ds) {
    for (int g = 0; g < K / 32; ++g) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[g * 32 + j]));
        const float d = amax / 127.f;
        float sum = 0.f;
        for (int j = 0; j < 32; ++j) { const int q = amax == 0.f ? 0 : (int) roundf(x[g * 32 + j] / d); qs[g * 32 + j] = (int8_t) q; sum += (float) q; }
        ds[g] = __floats2half2_rn(d, d * sum);
    }
}
int main(int argc, char** argv) {
    const char* model = argc > 1 ? argv[1] : "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    const char* tname = argc > 2 ? argv[2] : "blk.0.ffn_gate_exps.weight";
    const long rows = argc > 3 ? atol(argv[3]) : 32768;
    const int reps = argc > 4 ? atoi(argv[4]) : 300;
    gguf::File g(model);
    const auto& t = g.get(tname);
    if (t.type != gguf::Q4_K || t.ne[0] != 2048) { fprintf(stderr, "bad tensor\n"); return 1; }
    constexpr int K = 2048;
    const long nblk = rows * (K / QK);
    std::vector<uint8_t> q4raw((size_t) nblk * Q4K_B);
    FILE* f = fopen(model, "rb");
    if (fseek(f, (long) t.offset, SEEK_SET) || fread(q4raw.data(), 1, q4raw.size(), f) != q4raw.size()) { fprintf(stderr, "read\n"); return 1; }
    fclose(f);
    std::vector<float> ref((size_t) rows * K);
    dequantize_row_q4_K(q4raw.data(), ref.data(), (long long) rows * K);
    ggml_quantize_init(16);
    std::vector<uint8_t> iq((size_t) nblk * IQ2_B);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> iw(K, 1.f);   // IQ2_XXS requires an importance matrix; plain weights
    quantize_iq2_xxs(ref.data(), iq.data(), rows, K, iw.data());
    auto t1 = std::chrono::steady_clock::now();
    printf("IQ2_XXS: quantized %ld rows in %.2f s\n", rows, std::chrono::duration<double>(t1 - t0).count());
    std::vector<float> dcpu((size_t) rows * K), dgpu((size_t) rows * K);
    uint8_t *d_raw, *d_codes, *d_q4qs, *d_q4meta;
    half* d_d;
    CKQ(cudaMalloc(&d_raw, std::max(q4raw.size(), iq.size())));
    CKQ(cudaMalloc(&d_codes, (size_t) rows * K / 4));
    CKQ(cudaMalloc(&d_d, (size_t) rows * K / 128));
    CKQ(cudaMalloc(&d_q4qs, (size_t) rows * K / 2));
    CKQ(cudaMalloc(&d_q4meta, (size_t) rows * K / 16));
    float* d_out;
    CKQ(cudaMalloc(&d_out, (size_t) rows * K * 4));
    CKQ(cudaMemcpy(d_raw, iq.data(), iq.size(), cudaMemcpyHostToDevice));
    k_relayout_iq2<<<(nblk + 255) / 256, 256>>>(d_raw, d_codes, d_d, nblk);
    auto fq = FIQ2XXS<K>::mk(d_codes, d_d, nullptr, nullptr);
    k_deq_iq2<K><<<(rows * (K / 32) + 255) / 256, 256>>>(fq, rows * (K / 32), d_out);
    CKQ(cudaGetLastError());
    CKQ(cudaMemcpy(dgpu.data(), d_out, dgpu.size() * 4, cudaMemcpyDeviceToHost));
    dequantize_row_iq2_xxs(iq.data(), dcpu.data(), (long long) rows * K);
    size_t bad = 0;
    for (size_t i = 0; i < dcpu.size(); ++i) if (memcmp(&dcpu[i], &dgpu[i], 4)) ++bad;
    printf("IQ2_XXS dequant vs llama.cpp: %zu / %zu differ%s\n", bad, dcpu.size(), bad ? "  <-- FAIL" : "  BIT-EXACT");
    CKQ(cudaMemcpy(d_raw, q4raw.data(), q4raw.size(), cudaMemcpyHostToDevice));
    k_relayout_q4k<<<(nblk + 255) / 256, 256>>>(d_raw, d_q4qs, d_q4meta, nblk);
    auto fq4 = mv::FQ4K<K>::mk(d_q4qs, d_q4meta, nullptr, nullptr);
    std::vector<float> x(K);
    for (int i = 0; i < K; ++i) x[i] = sinf(i * 0.017f) * (1.f + 0.5f * sinf(i * 0.0011f)) + (i % 257 == 0 ? 3.f : 0.f);
    std::vector<int8_t> aq(K + K / 8);
    q8_1_host(x.data(), K, aq.data(), reinterpret_cast<half2*>(aq.data() + K));
    int8_t* d_a; CKQ(cudaMalloc(&d_a, aq.size()));
    CKQ(cudaMemcpy(d_a, aq.data(), aq.size(), cudaMemcpyHostToDevice));
    mv::Act<K> act{(const int8_t*) d_a};
    float* d_y; CKQ(cudaMalloc(&d_y, rows * 4));
    auto bench = [&](auto fmt, size_t rowbytes, const char* name, long rows_per_warp) {
        using F = decltype(fmt);
        const long blocks = (rows / rows_per_warp + 7) / 8;
        auto launch = [&] {
            if (rows_per_warp == 1) k_mv<F, K, 1><<<blocks, 256>>>(fmt, rows, act, d_y);
            else k_mv<F, K, 2><<<blocks, 256>>>(fmt, rows, act, d_y);
        };
        for (int i = 0; i < 10; ++i) launch();
        CKQ(cudaDeviceSynchronize());
        cudaEvent_t e0, e1; CKQ(cudaEventCreate(&e0)); CKQ(cudaEventCreate(&e1));
        CKQ(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) launch();
        CKQ(cudaEventRecord(e1)); CKQ(cudaEventSynchronize(e1));
        float ms = 0; CKQ(cudaEventElapsedTime(&ms, e0, e1));
        printf("%-8s rpw %ld  %8.3f ms  %7.1f GB/s  (%.0f G values/s)\n", name, rows_per_warp, ms / reps,
               (double) rows * rowbytes / (ms / reps * 1e6), (double) rows * K / (ms / reps * 1e6));
    };
    bench(fq4, (size_t) nblk / rows * Q4K_B, "Q4_K", 1);
    bench(fq, (size_t) nblk / rows * IQ2_B, "IQ2_XXS", 1);
    bench(fq, (size_t) nblk / rows * IQ2_B, "IQ2_XXS", 2);
    return 0;
}
