// fp8test.cu — unit tests and standalone benchmarks of fp8.cuh on single tensors of the publisher's safetensors.
//   fp8test acc   DIR        accuracy vs FP64 of the same dequantized weights, token independence, GEMM tile dequant
//   fp8test bench [filter]   bandwidth per kernel and shape (synthetic weights, rotating copies > L2)
// No model slot needed (largest tensor: the 0.66 GB head); run with GPU_RUN_GB=3 (only meaningful with a lock wrapper).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>

#include "fp8.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

using namespace wf8;

// ------------------------------------------------------------------------------------------ safetensors (test only)
struct StT { std::string dtype; std::vector<long> shape; std::vector<uint8_t> data; };
static bool st_find(const std::string& dir, const std::string& name, StT& t) {
    for (int sh = 1; sh <= 3; ++sh) {
        char path[1024];
        snprintf(path, sizeof path, "%s/model-%05d-of-00003.safetensors", dir.c_str(), sh);
        FILE* f = fopen(path, "rb");
        if (!f) continue;
        uint64_t n; if (fread(&n, 8, 1, f) != 1) { fclose(f); continue; }
        std::string h(n, '\0'); if (fread(&h[0], 1, n, f) != n) { fclose(f); continue; }
        const std::string key = "\"" + name + "\":{";
        size_t p = h.find(key);
        if (p == std::string::npos) { fclose(f); continue; }
        const size_t e = h.find('}', p);
        const std::string obj = h.substr(p + key.size(), e - p - key.size());
        auto field = [&](const char* k) { size_t q = obj.find(k); return q == std::string::npos ? std::string() : obj.substr(q + strlen(k)); };
        std::string d = field("\"dtype\":\""); t.dtype = d.substr(0, d.find('"'));
        std::string s = field("\"shape\":["); s = s.substr(0, s.find(']'));
        t.shape.clear();
        for (char* c = &s[0]; *c;) { t.shape.push_back(strtol(c, &c, 10)); if (*c == ',') ++c; }
        std::string o = field("\"data_offsets\":["); char* c = &o[0];
        const long a = strtol(c, &c, 10); ++c; const long b = strtol(c, &c, 10);
        t.data.resize(b - a);
        fseek(f, 8 + n + a, SEEK_SET);
        if (fread(t.data.data(), 1, b - a, f) != (size_t) (b - a)) { fclose(f); return false; }
        fclose(f);
        return true;
    }
    return false;
}

static double bf2d(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return f; }

template <class T> static T* dev(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T))); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> static std::vector<T> host(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

// ------------------------------------------------------------------------------------------ CUDA-core FP8 variant
// (comparison only) lane-strided 16-byte chunks as mv.cuh, decode to f32, f32 FMA, SC_BLK scales
template <int K, int RPW, int NW>
__global__ void __launch_bounds__(NW * 32) k_mv_f8cc(F8W w, const float* __restrict__ x, float* __restrict__ y) {
    constexpr int CPR = K / 16, TOT = RPW * CPR, IT = TOT / 32;
    static_assert(TOT % 32 == 0, "RPW");
    const int lane = threadIdx.x & 31;
    const long row0 = ((long) blockIdx.x * NW + (threadIdx.x >> 5)) * RPW;
    int4 r[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) { const int c = lane + 32 * it; r[it] = ld_stream(w.q + (row0 + c / CPR) * K + (c % CPR) * 16); }
    float out[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) out[i] = 0.f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int c = lane + 32 * it, rl = c / CPR, kc = c % CPR;
        const float4* xp = reinterpret_cast<const float4*>(x + kc * 16);
        const unsigned q[4] = {(unsigned) r[it].x, (unsigned) r[it].y, (unsigned) r[it].z, (unsigned) r[it].w};
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 v = __ldg(xp + j);
            unsigned lo, hi; e4m3x4_h2(q[j], lo, hi);
            const float2 l = __half22float2(bits_h2(lo)), h = __half22float2(bits_h2(hi));
            s = __fmaf_rn(l.x, v.x, s); s = __fmaf_rn(h.x, v.y, s); s = __fmaf_rn(l.y, v.z, s); s = __fmaf_rn(h.y, v.w, s);
        }
        const float sc = __fmul_rn(blk_scale<SC_BLK>(w, row0 + rl, kc / 8), 256.f);
        const float v = __fmul_rn(s, sc);
        const int lo_ = (32 * it) / CPR, hi_ = (32 * it + 31) / CPR;
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (i >= lo_ && i <= hi_) out[i] = __fadd_rn(out[i], rl == i ? v : 0.f);
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
#pragma unroll
        for (int o = 16; o; o >>= 1) out[i] = __fadd_rn(out[i], __shfl_xor_sync(0xffffffffu, out[i], o));
        if (lane == i) y[row0 + i] = out[i];
    }
}

// GEMM tile dequant over a whole tensor: one thread per 32 weights
__global__ void k_deq_f8(F8W w, int K, long n32, float shiftm, half* out) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n32) return;
    const long r = i / (K / 32), c = (i % (K / 32)) * 32;
    const int4* p = reinterpret_cast<const int4*>(w.q + r * K + c);
    const float m = __fmul_rn(blk_scale<SC_BLK>(w, r, (int) (c / 128)), shiftm);
    __align__(16) half tmp[32];
    f8x32_to_h(p[0], p[1], m, tmp);
    for (int j = 0; j < 32; ++j) out[r * K + c + j] = tmp[j];
}
__global__ void k_deq_bf(const uint16_t* w, long n32, float m, half* out) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n32) return;
    const int4* p = reinterpret_cast<const int4*>(w + i * 32);
    const int4 a[4] = {p[0], p[1], p[2], p[3]};
    __align__(16) half tmp[32];
    bf16x32_to_h(a, m, tmp);
    for (int j = 0; j < 32; ++j) out[i * 32 + j] = tmp[j];
}

// ------------------------------------------------------------------------------------------ launchers
template <int K, int NW, int RT, int NT, int SPLIT, int SC>
static void run_f8(const F8W& w, long N, const float* x, long ldx, float* y, long ldy, cudaStream_t s = 0) {
    if (N % (16 * RT)) { fprintf(stderr, "N %% 16RT\n"); exit(1); }
    k_mv_f8<K, NW, RT, NT, SPLIT, SC><<<N / (16 * RT), NW * 32, 0, s>>>(w, x, ldx, y, ldy);
}
template <int K, int NW, int RT, int NT, int SPLIT>
static void run_bf(const BFW& w, long N, const float* x, long ldx, float* y, long ldy, cudaStream_t s = 0) {
    if (N % (16 * RT)) { fprintf(stderr, "N %% 16RT\n"); exit(1); }
    k_mv_bf16<K, NW, RT, NT, SPLIT><<<N / (16 * RT), NW * 32, 0, s>>>(w, x, ldx, y, ldy);
}

static std::vector<float> make_x(int NT, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<float> x((size_t) NT * K);
    for (auto& v : x) { v = nd(rng); if (ud(rng) < 0.01f) v *= 10.f; }
    return x;
}

struct Err { double rel, maxr; };
static Err cmp(const float* y, const double* r, long n) {
    double se = 0, sr = 0, mx = 0;
    for (long i = 0; i < n; ++i) { const double d = y[i] - r[i]; se += d * d; sr += r[i] * r[i]; mx = std::max(mx, std::fabs(d)); }
    return {std::sqrt(se / sr), mx / std::sqrt(sr / n)};
}

// ------------------------------------------------------------------------------------------ FP8 accuracy
// scheme SC_BLK uses the file's scales; SC_ROW / SC_MX / SC_NONE synthesize scales from them (test of the code path)
template <int K, int NW, int SC>
static void acc_f8_scheme(const char* name, const StT& W, const StT& S, const char* tag) {
    const long N = W.shape[0];
    const int NT = 4;
    const long lds_blk = (K + 127) / 128;
    // scales, host doubles per (row, col-block-of-32) via a function
    std::vector<uint16_t> srow(N); std::vector<uint8_t> sx(N * (K / 32));
    const float* sblk = reinterpret_cast<const float*>(S.data.data());
    for (long r = 0; r < N; ++r) {
        const float s = sblk[(r / 128) * lds_blk];
        uint32_t u; memcpy(&u, &s, 4); srow[r] = (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
        for (int c = 0; c < K / 32; ++c) sx[r * (K / 32) + c] = (uint8_t) (113 + (r * 7 + c * 3) % 5);
    }
    auto scale = [&](long r, long c) -> double {
        if (SC == SC_BLK) return sblk[(r / 128) * lds_blk + c / 128];
        if (SC == SC_ROW) return bf2d(srow[r]);
        if (SC == SC_MX) return std::ldexp(1.0, sx[r * (K / 32) + c / 32] - 127);
        return 1.0;
    };
    double lut[256]; for (int i = 0; i < 256; ++i) lut[i] = e4m3_ref((uint8_t) i);
    std::vector<float> x = make_x(NT, K, 1234 + (uint32_t) N);
    std::vector<double> yref((size_t) NT * N, 0.0);
    for (long r = 0; r < N; ++r)
        for (int c0 = 0; c0 < K; c0 += 32) {
            const double s = scale(r, c0);
            for (int t = 0; t < NT; ++t) {
                double a = 0;
                for (int c = c0; c < c0 + 32; ++c) a += lut[W.data[r * K + c]] * (double) x[(size_t) t * K + c];
                yref[(size_t) t * N + r] += a * s;
            }
        }
    F8W w; w.q = dev(W.data);
    if (SC == SC_BLK) { w.s = dev(std::vector<float>(sblk, sblk + S.data.size() / 4)); w.lds = lds_blk; }
    if (SC == SC_ROW) w.s = dev(srow);
    if (SC == SC_MX) { w.s = dev(sx); w.lds = K / 32; }
    float* dx = dev(x); float* dy; CK(cudaMalloc(&dy, NT * N * 4 * 3));
    float* dy1 = dy + NT * N; float* dy4 = dy1 + NT * N;
    // SPLIT 2: NT = 1 per token, NT = 4 at once; SPLIT 1: NT = 1
    for (int t = 0; t < NT; ++t) run_f8<K, NW, 1, 1, 2, SC>(w, N, dx + (long) t * K, K, dy + (long) t * N, N);
    run_f8<K, NW, 1, 4, 2, SC>(w, N, dx, K, dy4, N);
    for (int t = 0; t < NT; ++t) run_f8<K, NW, 1, 1, 1, SC>(w, N, dx + (long) t * K, K, dy1 + (long) t * N, N);
    CK(cudaDeviceSynchronize());
    auto y2 = host(dy, NT * N), y1 = host(dy1, NT * N), y4 = host(dy4, NT * N);
    const Err e2 = cmp(y2.data(), yref.data(), NT * N), e1 = cmp(y1.data(), yref.data(), NT * N);
    const bool same4 = memcmp(y2.data(), y4.data(), NT * N * 4) == 0;
    // RT 2 must give the same bits as RT 1
    run_f8<K, NW, 2, 1, 2, SC>(w, N, dx, K, dy4, N);
    CK(cudaDeviceSynchronize());
    auto yr2 = host(dy4, N);
    const bool same_rt = memcmp(y2.data(), yr2.data(), N * 4) == 0;
    printf("%-50s %-5s fp8 %5ld x %4d  split2 rel %.2e max %.2e | split1 rel %.2e max %.2e | NT4==NT1 %s RT2==RT1 %s\n", name, tag, N, K,
           e2.rel, e2.maxr, e1.rel, e1.maxr, same4 ? "yes" : "NO", same_rt ? "yes" : "NO");
    if (SC == SC_BLK) {
        // CUDA-core variant
        constexpr int RPW = (K / 16) % 32 == 0 ? 1 : (K / 16) % 16 == 0 ? 2 : 4;
        if (N % (RPW * 8) == 0) {
            for (int t = 0; t < NT; ++t) k_mv_f8cc<K, RPW, 8><<<N / (RPW * 8), 256>>>(w, dx + (long) t * K, dy1 + (long) t * N);
            CK(cudaDeviceSynchronize());
            auto yc = host(dy1, NT * N);
            const Err ec = cmp(yc.data(), yref.data(), NT * N);
            printf("%-50s %-5s       cuda-core f32 FMA rel %.2e max %.2e\n", name, tag, ec.rel, ec.maxr);
        }
        // GEMM tile dequant: shift from the tensor's range, f16 bits vs host f16(f32(w) * f32(m))
        double wmax = 0, wmin = 1e30;
        for (long r = 0; r < N; ++r) for (int c = 0; c < K; ++c) {
            const double v = std::fabs(lut[W.data[r * K + c]] * scale(r, c));
            if (v > 0) { wmax = std::max(wmax, v); wmin = std::min(wmin, v); }
        }
        int sh; const bool norm = gemm_shift(wmax, wmin, sh);
        half* dh; CK(cudaMalloc(&dh, N * K * 2));
        const long n32 = N * K / 32;
        k_deq_f8<<<(n32 + 255) / 256, 256>>>(w, K, n32, std::ldexp(1.f, sh), dh);
        CK(cudaDeviceSynchronize());
        auto hh = host(dh, N * K);
        long mism = 0; double maxrel = 0;
        for (long r = 0; r < N; ++r) for (int c = 0; c < K; ++c) {
            const float m = (float) scale(r, c) * std::ldexp(1.f, sh);
            const float wf = (float) lut[W.data[r * K + c]];
            const half hr = __float2half_rn(wf * m);
            const half hd = hh[r * K + c];
            if (memcmp(&hr, &hd, 2)) ++mism;
            const double ex = lut[W.data[r * K + c]] * scale(r, c) * std::ldexp(1.0, sh);
            if (ex != 0) maxrel = std::max(maxrel, std::fabs((double) __half2float(hd) - ex) / std::fabs(ex));
        }
        printf("%-50s %-5s       gemm tile: shift %d (all normal: %s), |w| %.2e..%.2e, f16 bits != host ref: %ld, max rel vs exact %.2e\n",
               name, tag, sh, norm ? "yes" : "no", wmin, wmax, mism, maxrel);
        CK(cudaFree(dh));
    }
    CK(cudaFree((void*) w.q)); if (w.s) CK(cudaFree((void*) w.s)); CK(cudaFree(dx)); CK(cudaFree(dy));
}

template <int K, int NW>
static void acc_f8(const std::string& dir, const char* name, bool schemes) {
    StT W, S;
    if (!st_find(dir, std::string(name) + ".weight", W) || !st_find(dir, std::string(name) + ".weight_scale_inv", S)) { printf("%s: not found\n", name); return; }
    if (W.dtype != "F8_E4M3" || W.shape[1] != K) { printf("%s: dtype %s K %ld\n", name, W.dtype.c_str(), W.shape[1]); return; }
    long nan = 0; for (uint8_t b : W.data) nan += (b & 0x7F) == 0x7F;
    if (nan) printf("%s: %ld NaN codes\n", name, nan);
    acc_f8_scheme<K, NW, SC_BLK>(name, W, S, "blk");
    if (schemes) {
        acc_f8_scheme<K, NW, SC_ROW>(name, W, S, "row");
        acc_f8_scheme<K, NW, SC_MX>(name, W, S, "mx");
        acc_f8_scheme<K, NW, SC_NONE>(name, W, S, "none");
    }
}

template <int K, int NW>
static void acc_bf(const std::string& dir, const char* name) {
    StT W;
    if (!st_find(dir, std::string(name) + ".weight", W)) { printf("%s: not found\n", name); return; }
    if (W.dtype != "BF16" || W.shape[1] != K) { printf("%s: dtype %s K %ld\n", name, W.dtype.c_str(), W.shape[1]); return; }
    const long N = W.shape[0];
    const int NT = 2;
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(W.data.data());
    std::vector<float> x = make_x(NT, K, 99 + (uint32_t) N);
    std::vector<double> yref((size_t) NT * N);
    double wmax = 0, wmin = 1e30;
    for (long r = 0; r < N; ++r)
        for (int t = 0; t < NT; ++t) {
            double a = 0;
            for (int c = 0; c < K; ++c) {
                const double v = bf2d(wb[r * K + c]);
                a += v * x[(size_t) t * K + c];
                if (t == 0 && v != 0) { wmax = std::max(wmax, std::fabs(v)); wmin = std::min(wmin, std::fabs(v)); }
            }
            yref[(size_t) t * N + r] = a;
        }
    BFW w; w.w = reinterpret_cast<const uint16_t*>(dev(W.data));
    float* dx = dev(x); float* dy; CK(cudaMalloc(&dy, NT * N * 4 * 3));
    float* dy2 = dy + NT * N; float* dyb = dy2 + NT * N;
    for (int t = 0; t < NT; ++t) run_bf<K, NW, 1, 1, 3>(w, N, dx + (long) t * K, K, dy + (long) t * N, N);
    run_bf<K, NW, 1, 2, 3>(w, N, dx, K, dyb, N);
    for (int t = 0; t < NT; ++t) run_bf<K, NW, 1, 1, 2>(w, N, dx + (long) t * K, K, dy2 + (long) t * N, N);
    CK(cudaDeviceSynchronize());
    auto y3 = host(dy, NT * N), y2 = host(dy2, NT * N), yb = host(dyb, NT * N);
    const Err e3 = cmp(y3.data(), yref.data(), NT * N), e2 = cmp(y2.data(), yref.data(), NT * N);
    printf("%-50s bf16 %6ld x %4d  split3 rel %.2e max %.2e | split2 rel %.2e max %.2e | NT2==NT1 %s\n", name, N, K, e3.rel, e3.maxr, e2.rel,
           e2.maxr, memcmp(y3.data(), yb.data(), NT * N * 4) == 0 ? "yes" : "NO");
    int sh; const bool norm = gemm_shift(wmax, wmin, sh);
    half* dh; CK(cudaMalloc(&dh, N * K * 2));
    k_deq_bf<<<(N * K / 32 + 255) / 256, 256>>>(w.w, N * K / 32, std::ldexp(1.f, sh), dh);
    CK(cudaDeviceSynchronize());
    auto hh = host(dh, N * K);
    long inexact = 0; double maxrel = 0;
    for (long i = 0; i < N * K; ++i) {
        const double ex = bf2d(wb[i]) * std::ldexp(1.0, sh), v = __half2float(hh[i]);
        if (v != ex) ++inexact;
        if (ex != 0) maxrel = std::max(maxrel, std::fabs(v - ex) / std::fabs(ex));
    }
    printf("%-50s       gemm tile: shift %d (all normal: %s), |w| %.2e..%.2e, inexact f16: %ld of %ld, max rel %.2e\n", name, sh, norm ? "yes" : "no",
           wmin, wmax, inexact, N * K, maxrel);
    CK(cudaFree(dh)); CK(cudaFree((void*) w.w)); CK(cudaFree(dx)); CK(cudaFree(dy));
}

// ------------------------------------------------------------------------------------------ bench
static bool want(const char* filt, const char* name) { return !filt || strstr(name, filt); }
struct Bench {
    uint8_t* buf = nullptr; size_t cap = 0;
    float *x = nullptr, *y = nullptr, *s = nullptr;
    cudaStream_t st;
    Bench() {
        cap = (size_t) 700 << 20;
        CK(cudaMalloc(&buf, cap));
        std::vector<uint8_t> h(cap);
        std::mt19937 rng(7);
        for (size_t i = 0; i < cap; i += 4) { uint32_t v = rng(); memcpy(&h[i], &v, 4); }
        for (size_t i = 0; i < cap; ++i) if ((h[i] & 0x7F) == 0x7F) h[i] ^= 1;  // no NaN codes (and bf16 halves stay finite enough)
        // bf16 view: clear exponent extremes (keep values ~1)
        CK(cudaMemcpy(buf, h.data(), cap, cudaMemcpyHostToDevice));
        std::vector<float> xs = make_x(8, 16384, 5);
        x = dev(xs);
        CK(cudaMalloc(&y, 8 * 131072 * 4 * 4));
        std::vector<float> sc(1 << 20, 2.5e-4f);
        s = dev(sc);
        CK(cudaStreamCreate(&st));
    }
    // time `launch(copy_index)` over rotating copies of `bytes` bytes; returns us per launch
    template <class F>
    double time(size_t bytes, F launch) {
        const int ncopy = (int) std::max<size_t>(1, std::min<size_t>(64, cap / bytes));
        const int reps = 120;
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < reps; ++i) launch(i % ncopy);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        double best = 1e30;
        for (int k = 0; k < 5; ++k) {
            CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); best = std::min(best, (double) ms);
        }
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
        return best * 1000.0 / reps;
    }
};

template <int K, int NW, int RT, int NT, int SPLIT>
static void bench_f8(Bench& B, const char* filt, const char* shape, long N) {
    char name[256]; snprintf(name, sizeof name, "fp8 %-10s %6ldx%-5d NW%-2d RT%d NT%d S%d", shape, N, K, NW, RT, NT, SPLIT);
    if (!want(filt, name)) return;
    const size_t wb = (size_t) N * K, sb = (size_t) ((N + 127) / 128) * (K / 128) * 4;
    const double us = B.time(wb, [&](int i) {
        F8W w; w.q = B.buf + (size_t) i * wb; w.s = B.s; w.lds = K / 128;
        run_f8<K, NW, RT, NT, SPLIT, SC_BLK>(w, N, B.x, 16384, B.y, N, B.st);
    });
    printf("%-60s %8.1f us  %6.1f GB/s\n", name, us, (wb + sb) / us * 1e-3);
}
template <int K, int RPW>
static void bench_f8cc(Bench& B, const char* filt, const char* shape, long N) {
    char name[256]; snprintf(name, sizeof name, "fp8 %-10s %6ldx%-5d cuda-core RPW%d", shape, N, K, RPW);
    if (!want(filt, name)) return;
    const size_t wb = (size_t) N * K, sb = (size_t) ((N + 127) / 128) * (K / 128) * 4;
    const double us = B.time(wb, [&](int i) {
        F8W w; w.q = B.buf + (size_t) i * wb; w.s = B.s; w.lds = K / 128;
        k_mv_f8cc<K, RPW, 8><<<N / (RPW * 8), 256, 0, B.st>>>(w, B.x, B.y);
    });
    printf("%-60s %8.1f us  %6.1f GB/s\n", name, us, (wb + sb) / us * 1e-3);
}
template <int K, int NW, int RT, int NT, int SPLIT>
static void bench_bf(Bench& B, const char* filt, const char* shape, long N) {
    char name[256]; snprintf(name, sizeof name, "bf16 %-10s %6ldx%-5d NW%-2d RT%d NT%d S%d", shape, N, K, NW, RT, NT, SPLIT);
    if (!want(filt, name)) return;
    const size_t wb = (size_t) N * K * 2;
    const double us = B.time(wb, [&](int i) {
        BFW w; w.w = reinterpret_cast<const uint16_t*>(B.buf + (size_t) i * wb);
        run_bf<K, NW, RT, NT, SPLIT>(w, N, B.x, 16384, B.y, N, B.st);
    });
    printf("%-60s %8.1f us  %6.1f GB/s\n", name, us, wb / us * 1e-3);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: fp8test acc DIR | bench [filter]\n"); return 1; }
    const std::string mode = argv[1];
    if (mode == "acc") {
        const std::string dir = argc > 2 ? argv[2] : "/data/models/gigachat4-fp8";
        acc_f8<2560, 5>(dir, "model.layers.0.self_attn.in_proj_qkvz", true);
        acc_f8<768, 3>(dir, "model.layers.1.mlp.experts.0.down_proj", true);
        acc_f8<2560, 5>(dir, "model.layers.1.mlp.experts.7.gate_proj", false);
        acc_f8<2560, 5>(dir, "model.layers.3.self_attn.kv_a_proj_with_mqa", false);
        acc_f8<4096, 8>(dir, "model.layers.3.self_attn.o_proj", false);
        acc_f8<4096, 8>(dir, "model.layers.4.self_attn.out_proj", false);
        acc_f8<1536, 4>(dir, "model.layers.3.self_attn.q_b_proj", false);
        acc_f8<1536, 4>(dir, "model.layers.3.self_attn.indexer.wq_b", false);
        acc_f8<512, 4>(dir, "model.layers.3.self_attn.kv_b_proj", false);
        acc_bf<2560, 10>(dir, "lm_head");
        acc_bf<768, 4>(dir, "model.layers.1.mlp.shared_experts.down_proj");
        acc_bf<2560, 10>(dir, "model.layers.1.mlp.shared_experts.gate_proj");
        acc_bf<2560, 10>(dir, "model.layers.3.self_attn.gate_proj");
        acc_bf<8192, 16>(dir, "model.layers.0.mlp.down_proj");
        acc_bf<2560, 10>(dir, "model.layers.1.mlp.gate");
        return 0;
    }
    if (mode == "bench") {
        const char* filt = argc > 2 ? argv[2] : nullptr;
        Bench B;
        // FP8 shapes of GigaChat4 decode
        bench_f8<2560, 4, 1, 1, 2>(B, filt, "qkvz", 12288);
        bench_f8<2560, 5, 1, 1, 2>(B, filt, "qkvz", 12288);
        bench_f8<2560, 10, 1, 1, 2>(B, filt, "qkvz", 12288);
        bench_f8<2560, 5, 2, 1, 2>(B, filt, "qkvz", 12288);
        bench_f8<2560, 5, 1, 1, 1>(B, filt, "qkvz", 12288);
        bench_f8<2560, 5, 1, 4, 2>(B, filt, "qkvz", 12288);
        bench_f8cc<2560, 1>(B, filt, "qkvz", 12288);
        bench_f8<2560, 5, 1, 1, 2>(B, filt, "gu8", 12288);   // 8 experts x (gate + up) = same bytes
        bench_f8<768, 3, 1, 1, 2>(B, filt, "down8", 20480);
        bench_f8<768, 6, 1, 1, 2>(B, filt, "down8", 20480);
        bench_f8<768, 2, 1, 1, 2>(B, filt, "down8", 20480);
        bench_f8<768, 3, 2, 1, 2>(B, filt, "down8", 20480);
        bench_f8cc<768, 2>(B, filt, "down8", 20480);
        bench_f8<4096, 8, 1, 1, 2>(B, filt, "out", 2560);
        bench_f8<4096, 4, 1, 1, 2>(B, filt, "out", 2560);
        bench_f8<4096, 16, 1, 1, 2>(B, filt, "out", 2560);
        bench_f8cc<4096, 1>(B, filt, "out", 2560);
        bench_f8<2560, 5, 1, 1, 2>(B, filt, "kv_a", 576);
        bench_f8<2560, 10, 1, 1, 2>(B, filt, "kv_a", 576);
        bench_f8<2560, 20, 1, 1, 2>(B, filt, "kv_a", 576);
        bench_f8<1536, 4, 1, 1, 2>(B, filt, "qb+iqb", 14336);
        bench_f8<1536, 6, 1, 1, 2>(B, filt, "qb+iqb", 14336);
        bench_f8<1536, 4, 1, 1, 2>(B, filt, "q_a", 1536);
        bench_f8<2560, 10, 1, 1, 2>(B, filt, "q_a", 1536);
        bench_f8<512, 4, 1, 1, 2>(B, filt, "kv_b", 8192);
        // BF16 shapes
        bench_bf<2560, 10, 1, 1, 3>(B, filt, "head", 128256);
        bench_bf<2560, 8, 1, 1, 3>(B, filt, "head", 128256);
        bench_bf<2560, 5, 1, 1, 3>(B, filt, "head", 128256);
        bench_bf<2560, 10, 2, 1, 3>(B, filt, "head", 128256);
        bench_bf<2560, 10, 1, 1, 2>(B, filt, "head", 128256);
        bench_bf<2560, 10, 1, 2, 3>(B, filt, "head", 128256);
        bench_bf<2560, 10, 1, 1, 3>(B, filt, "shgu", 1536);
        bench_bf<2560, 20, 1, 1, 3>(B, filt, "shgu", 1536);
        bench_bf<768, 4, 1, 1, 3>(B, filt, "shdown", 2560);
        bench_bf<768, 12, 1, 1, 3>(B, filt, "shdown", 2560);
        bench_bf<2560, 10, 1, 1, 3>(B, filt, "gate", 4096);
        bench_bf<2560, 20, 1, 1, 3>(B, filt, "gate", 4096);
        bench_bf<8192, 16, 1, 1, 3>(B, filt, "dense_dn", 2560);
        bench_bf<8192, 32, 1, 1, 3>(B, filt, "dense_dn", 2560);
        bench_bf<2560, 10, 1, 1, 3>(B, filt, "dense_gu", 16384);
        return 0;
    }
    return 1;
}
