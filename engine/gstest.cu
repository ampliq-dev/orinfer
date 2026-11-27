// gstest.cu — the GPU candidate step (gpu_sample.cuh) against specs::host_cands, and its cost.
// Synthetic logits rows (normal, plus runs of equal values, -inf blocks as from a screened head, +0 / -0, values at
// the K-th boundary) for n = 128256 and 248320, K = 1 / 20 / 1024 / 4096, without and with edits (bias, presence and
// frequency penalties over a count vector, extra tokens per row); every candidate list must equal host_cands byte for
// byte (ids and value bits). Then the time of one call (1 row) and of a 4-row call, including the host distributions.
//   nvcc -O3 -arch=sm_87 -std=c++17 engine/gstest.cu -o build/gstest && build/gstest
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include "gpu_sample.cuh"

struct Cfg {
    float temp = 1.f; int top_k = 0; float top_p = 1.f, min_p = 0.f, presence = 0.f, frequency = 0.f;
    std::vector<std::pair<int, float>> bias;
};

int main() {
    int fails = 0, cases = 0;
    std::mt19937_64 g(7);
    std::normal_distribution<float> nd(0.f, 3.f);
    for (int n : {128256, 248320}) {
        const int R = 4;
        std::vector<float> h((size_t) R * n);
        float* d; cudaMalloc(&d, h.size() * 4);
        gsamp::GSampler G; G.init(n, R);
        for (int trial = 0; trial < 12; ++trial) {
            for (int r = 0; r < R; ++r) {
                float* x = &h[(size_t) r * n];
                for (int i = 0; i < n; ++i) x[i] = nd(g);
                const int kind = (trial + r) % 4;
                if (kind == 1) for (int i = 0; i < n; ++i) x[i] = std::round(x[i] * 2) / 2;          // many ties
                if (kind == 2) for (int i = 0; i < n; ++i) if (g() % 50) x[i] = -INFINITY;          // screened head
                if (kind == 3) { for (int i = 0; i < n; i += 3) x[i] = (i & 1) ? -0.f : 0.f; x[5] = 30.f; x[9] = 30.f; }
            }
            cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
            for (int K : {1, 20, 1024, 4096})
                for (int edits = 0; edits < 2; ++edits) {
                    Cfg c; c.top_k = K == 1024 ? 0 : K;
                    std::vector<int> counts(n, 0);
                    int extra[R] = {};
                    if (edits) {
                        c.presence = 0.37f; c.frequency = 0.21f;
                        c.bias = {{3, 2.5f}, {n - 1, -100.f}, {3, 0.75f}, {77, 8.f}};
                        for (int j = 0; j < 300; ++j) counts[g() % n] += 1 + (int) (g() % 4);
                        for (int r = 0; r < R; ++r) extra[r] = (int) (g() % n);
                        extra[1] = extra[0];
                    }
                    const int k = gsamp::rows(c, counts, extra, G, d, n, R, 0);
                    std::vector<int> cnt, ids; std::vector<float> vals;
                    for (int r = 0; r < R; ++r) {
                        cnt = counts;
                        for (int j = 0; j < r; ++j) ++cnt[extra[j]];
                        specs::host_cands(c, cnt, &h[(size_t) r * n], n, ids, vals);
                        ++cases;
                        const bool same = (int) ids.size() == k && !memcmp(ids.data(), G.h_id + (size_t) r * k, k * 4) &&
                                          !memcmp(vals.data(), G.h_v + (size_t) r * k, k * 4);
                        if (!same) { if (fails < 5) printf("MISMATCH n %d trial %d K %d edits %d row %d\n", n, trial, K, edits, r); ++fails; }
                    }
                }
        }
        // cost: one row (K 1024) and four rows, no edits / with penalties
        for (int edits = 0; edits < 2; ++edits) {
            Cfg c; std::vector<int> counts(n, 0);
            if (edits) { c.presence = 0.5f; for (int j = 0; j < 500; ++j) counts[g() % n] = 1; }
            int ex[R] = {1, 2, 3, 4};
            for (int nr : {1, R}) {
                for (int w = 0; w < 20; ++w) gsamp::rows(c, counts, ex, G, d, n, nr, 0);
                const auto t0 = std::chrono::steady_clock::now();
                const int it = 200;
                specs::SDist D;
                for (int w = 0; w < it; ++w) {
                    const int k = gsamp::rows(c, counts, ex, G, d, n, nr, 0);
                    for (int r = 0; r < nr; ++r) specs::dist_from_cands(c, G.h_id + (size_t) r * k, G.h_v + (size_t) r * k, k, D);
                }
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
                printf("n %d: %d row(s), K 1024, %s: %.1f us per call (edits + launch + copy + sync + host distributions)\n", n, nr, edits ? "penalties over 500 tokens" : "no edits", us);
            }
        }
        cudaFree(d);
    }
    const cudaError_t err = cudaGetLastError();
    printf("%d candidate lists, %d mismatches, cuda %s\n%s\n", cases, fails, cudaGetErrorString(err), fails || err ? "FAILED" : "PASSED");
    return fails || err ? 1 : 0;
}
