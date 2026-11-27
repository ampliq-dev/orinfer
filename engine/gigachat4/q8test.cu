// q8test.cu — Q8_0 decode matvec, two candidates on tensors of llama.cpp's GigaChat4 Q8_0 file:
//   f32: q8f.cuh (tensor cores, f32 activations split hi + lo)
//   q81: mv.cuh FQ8 with a q8_1 activation (dp4a; the 4-bit pipeline's activation format)
// accuracy against FP64 of the same Q8_0 values (x = N(0,1), 1 % of values x 10) and time per call (rotating copies
// larger than L2, graph of launches). Usage: q8test FILE.gguf [tensor rows ...]
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "base/gguf.h"
#include "../core/mv.cuh"
#include "q8f.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

template <int K, int NW>
__global__ void __launch_bounds__(NW * 32) k_q81(mv::FQ8<K> f, const int8_t* act, float* y) {
    constexpr int RPW = mv::rpw_for(K / 16);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row0 = ((long) blockIdx.x * NW + warp) * RPW;
    float out[RPW];
    mv::warp_rows<mv::FQ8<K>, K, RPW>(f, row0, mv::Act<K>{act}, out);
    if (lane == 0) for (int i = 0; i < RPW; ++i) y[row0 + i] = out[i];
}
// llama.cpp quantize_row_q8_1: d = amax / 127, q = round(x / d), ds = (d, d * sum q)
static std::vector<int8_t> q8_1(const std::vector<float>& x) {
    const int K = (int) x.size();
    std::vector<int8_t> b(K + K / 8);
    half2* ds = reinterpret_cast<half2*>(b.data() + K);
    for (int g = 0; g < K / 32; ++g) {
        float am = 0; for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[g * 32 + i]));
        const float d = am / 127.f, id = d ? 1.f / d : 0.f;
        int s = 0;
        for (int i = 0; i < 32; ++i) { const int q = (int) std::lround(x[g * 32 + i] * id); b[g * 32 + i] = (int8_t) q; s += q; }
        ds[g] = __floats2half2_rn(d, d * s);
    }
    return b;
}

template <int K>
static void run(const char* path, const gguf::File& G, const std::string& name, long N) {
    const auto& t = G.get(name);
    if (t.type != gguf::Q8_0) { printf("%s: not Q8_0\n", name.c_str()); return; }
    // rows 0..N-1, relayout: codes [N][K], scales [N][K/32]
    std::vector<uint8_t> raw((size_t) N * (K / 32) * 34);
    FILE* f = fopen(path, "rb"); fseeko(f, (off_t) t.offset, SEEK_SET);
    if (fread(raw.data(), 1, raw.size(), f) != raw.size()) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    std::vector<int8_t> q((size_t) N * K); std::vector<half> d((size_t) N * (K / 32));
    for (size_t b = 0; b < d.size(); ++b) { memcpy(&d[b], &raw[b * 34], 2); memcpy(&q[b * 32], &raw[b * 34 + 2], 32); }
    std::mt19937 rng(11); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(K);
    for (int i = 0; i < K; ++i) { x[i] = nd(rng); if (rng() % 100 == 0) x[i] *= 10.f; }
    std::vector<double> ref(N);
    for (long r = 0; r < N; ++r) {
        double s = 0;
        for (int c = 0; c < K; ++c) s += (double) __half2float(d[r * (K / 32) + c / 32]) * q[r * K + c] * x[c];
        ref[r] = s;
    }
    const int COPIES = std::max(1, (int) (64e6 / (double) (N * K)));   // > L2 in total
    std::vector<int8_t*> dq(COPIES); std::vector<half*> dd(COPIES);
    for (int c = 0; c < COPIES; ++c) {
        CK(cudaMalloc(&dq[c], q.size())); CK(cudaMemcpy(dq[c], q.data(), q.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dd[c], d.size() * 2)); CK(cudaMemcpy(dd[c], d.data(), d.size() * 2, cudaMemcpyHostToDevice));
    }
    float *dx, *dy; int8_t* da;
    CK(cudaMalloc(&dx, K * 4)); CK(cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dy, N * 4));
    auto a81 = q8_1(x);
    CK(cudaMalloc(&da, a81.size())); CK(cudaMemcpy(da, a81.data(), a81.size(), cudaMemcpyHostToDevice));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    auto err = [&](const char* tag, double us) {
        std::vector<float> y(N); CK(cudaMemcpy(y.data(), dy, N * 4, cudaMemcpyDeviceToHost));
        double se = 0, sr = 0, mx = 0;
        for (long r = 0; r < N; ++r) { const double e = y[r] - ref[r]; se += e * e; sr += ref[r] * ref[r]; mx = std::max(mx, std::fabs(e)); }
        const double bytes = (double) N * K * (1 + 2.0 / 32);
        printf("  %-14s rel RMS %.3e  max|err|/RMS %.2e   %8.1f us  %6.1f GB/s\n", tag, std::sqrt(se / sr), mx / std::sqrt(sr / N), us, bytes / us / 1e3);
    };
    auto timeit = [&](auto launch) {
        launch(0); CK(cudaStreamSynchronize(st));
        cudaGraph_t g; cudaGraphExec_t ge;
        const int L = 120;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < L; ++i) launch(i % COPIES);
        CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / L);
        }
        launch(0); CK(cudaStreamSynchronize(st));
        return best;
    };
    printf("%s  %ld x %d (copies %d)\n", name.c_str(), N, K, COPIES);
    auto f32 = [&](auto NWc, auto SPc) {
        constexpr int NW = decltype(NWc)::value, SP = decltype(SPc)::value;
        const double us = timeit([&](int c) { wq8::k_mv_q8<K, NW, 1, 1, SP><<<N / 16, NW * 32, 0, st>>>(wq8::Q8W{dq[c], dd[c]}, dx, K, dy, N); });
        char tag[32]; snprintf(tag, sizeof tag, "f32 NW%d S%d", NW, SP); err(tag, us);
    };
    f32(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    f32(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{});
    f32(std::integral_constant<int, 10>{}, std::integral_constant<int, 2>{});
    f32(std::integral_constant<int, 10>{}, std::integral_constant<int, 1>{});
    {
        constexpr int NW = 8, RPW = mv::rpw_for(K / 16);
        const double us = timeit([&](int c) { k_q81<K, NW><<<N / (NW * RPW), NW * 32, 0, st>>>(mv::FQ8<K>::mk(dq[c], dd[c], 0, 0), da, dy); });
        err("q8_1 dp4a NW8", us);
    }
    for (int c = 0; c < COPIES; ++c) { cudaFree(dq[c]); cudaFree(dd[c]); }
    cudaFree(dx); cudaFree(dy); cudaFree(da);
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/data/models/gigachat4-fp8-gguf/GigaChat4-37B-A4B-FP8src-Q8_0.gguf";
    gguf::File G(path);
    run<2560>(path, G, "blk.0.attn_qkv.weight", 8192);
    run<2560>(path, G, "blk.1.ffn_gate_exps.weight", 8 * 768);
    run<768>(path, G, "blk.1.ffn_down_exps.weight", 8 * 2560);
    run<4096>(path, G, "blk.3.attn_output.weight", 2560);
    run<1536>(path, G, "blk.3.attn_q_b.weight", 6144);
    run<512>(path, G, "blk.3.attn_v_b.weight", 4096);
    run<128>(path, G, "blk.3.attn_k_b.weight", 16384);
    return 0;
}
