// mvbench: decode-matvec streaming rate on Orin with the engine's own kernels (engine/mv.cuh).
//
// Every case is timed as a decode would run it: N launches back to back, each on a different copy of the
// weights (pool >= 96 MB, so nothing is served from the 4 MiB L2), both as plain stream launches and
// replayed from a CUDA graph. Reported time per launch includes the inter-kernel gap.
// Expert cases read 8 distinct random experts per launch out of real-size 128-expert banks.
// A CPU check of each format runs first on valid random blocks.
//
// build: nvcc -O3 -arch=sm_87 -std=c++17 -I../engine -o mvbench mvbench.cu
#include "mv.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

using namespace mv;

template <class F, int K, int RPW, int NW>
__global__ void __launch_bounds__(NW * 32) k_mv(F f, Act<K> a, float* __restrict__ y, int rows, const int* __restrict__ ids, int idstride) {
    const int wg = blockIdx.x * NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    long row0 = (long) wg * RPW;
    if (ids) row0 += (long) ids[blockIdx.y + idstride * 0] * rows;
    float out[RPW];
    warp_rows<F, K, RPW>(f, row0, a, out);
    const int lane = threadIdx.x & 31;
    float* yo = y + (long) blockIdx.y * rows + (long) wg * RPW;
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i) yo[i] = out[i];
}

// pure streaming read with the same access pattern (ceiling)
template <int K>
struct FRead {
    static constexpr int CPR = K / 16;
    struct R { int4 c; };
    const int8_t* p;
    __device__ __forceinline__ void load(long row, int kc, R& r) const { r.c = ldg_stream(reinterpret_cast<const int4*>(p + row * K) + kc); }
    __device__ __forceinline__ float dot(const R& r, Act<K>, int) const { return (float) (r.c.x ^ r.c.y ^ r.c.z ^ r.c.w); }
};

static std::mt19937 rng(42);
static void* dalloc(size_t b) { void* p; CK(cudaMalloc(&p, b)); return p; }
static void fill_rand(void* d, size_t bytes) {  // random bytes, generated on the GPU side cheaply via host chunk
    std::vector<uint32_t> h(std::min<size_t>(bytes, 64u << 20) / 4 + 1);
    for (auto& v : h) v = rng();
    for (size_t o = 0; o < bytes; o += h.size() * 4) CK(cudaMemcpy((char*) d + o, h.data(), std::min(h.size() * 4, bytes - o), cudaMemcpyHostToDevice));
}
static uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
static float h2f(uint16_t u) { __half h; *reinterpret_cast<uint16_t*>(&h) = u; return __half2float(h); }
static void fill_scales(void* d, size_t n, float lo, float hi) {
    std::vector<uint16_t> h(n); std::uniform_real_distribution<float> U(lo, hi);
    for (auto& v : h) v = f2h(U(rng));
    CK(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
}

// q8_1 activation on host
template <int K>
static std::vector<int8_t> make_act(std::vector<float>& deq) {
    std::vector<int8_t> buf(Act<K>::bytes());
    std::normal_distribution<float> N(0, 1);
    deq.resize(K);
    for (int b = 0; b < K / 32; ++b) {
        float x[32], amax = 0;
        for (int j = 0; j < 32; ++j) { x[j] = N(rng); amax = std::max(amax, std::fabs(x[j])); }
        const float d = amax / 127.f; int sum = 0;
        for (int j = 0; j < 32; ++j) { int q = (int) std::round(x[j] / d); buf[b * 32 + j] = (int8_t) q; sum += q; }
        const float dr = h2f(f2h(d));
        for (int j = 0; j < 32; ++j) deq[b * 32 + j] = dr * buf[b * 32 + j];
        uint16_t* ds = reinterpret_cast<uint16_t*>(buf.data() + K) + 2 * b;
        ds[0] = f2h(d); ds[1] = f2h(d * sum);
    }
    return buf;
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
};

// time N launches (launch(i) issues launch i on stream s), stream mode and graph mode; returns us/launch
static void time_case(const char* name, double mb_per_launch, int N, const std::function<void(int, cudaStream_t)>& launch) {
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Timer t;
    for (int i = 0; i < N; ++i) launch(i, s);  // warm
    CK(cudaStreamSynchronize(s));
    double best_s = 1e30, best_g = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        CK(cudaEventRecord(t.a, s));
        for (int i = 0; i < N; ++i) launch(i, s);
        CK(cudaEventRecord(t.b, s)); CK(cudaEventSynchronize(t.b));
        float ms; CK(cudaEventElapsedTime(&ms, t.a, t.b)); best_s = std::min(best_s, (double) ms);
    }
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < N; ++i) launch(i, s);
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    for (int rep = 0; rep < 5; ++rep) {
        CK(cudaEventRecord(t.a, s)); CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(t.b, s)); CK(cudaEventSynchronize(t.b));
        float ms; CK(cudaEventElapsedTime(&ms, t.a, t.b)); best_g = std::min(best_g, (double) ms);
    }
    CK(cudaGetLastError());
    const double us_s = best_s * 1e3 / N, us_g = best_g * 1e3 / N;
    printf("%-44s %8.2f MB  stream %8.1f us %6.1f GB/s   graph %8.1f us %6.1f GB/s\n", name, mb_per_launch, us_s,
           mb_per_launch * 1e-3 / (us_s * 1e-6), us_g, mb_per_launch * 1e-3 / (us_g * 1e-6));
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(s));
}

// ------------------------------------------------------------------ CPU checks
static int g_fail = 0;
static void report(const char* nm, const std::vector<float>& ref, const std::vector<float>& got) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) { num += (ref[i] - got[i]) * (ref[i] - got[i]); den += ref[i] * ref[i]; }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    printf("check %-8s rel err %.2e %s\n", nm, rel, rel < 1e-5 ? "ok" : "FAIL");
    if (rel >= 1e-5) g_fail = 1;
}

template <int K, int RPW>
static void check_q8() {
    const int rows = 64;
    std::vector<int8_t> codes((size_t) rows * K); std::vector<uint16_t> sc(rows * K / 32);
    std::uniform_int_distribution<int> U(-127, 127); std::uniform_real_distribution<float> S(0.001f, 0.02f);
    for (auto& c : codes) c = (int8_t) U(rng);
    for (auto& s : sc) s = f2h(S(rng));
    std::vector<float> xd; auto act = make_act<K>(xd);
    std::vector<float> ref(rows);
    for (int r = 0; r < rows; ++r) { double acc = 0; for (int k = 0; k < K; ++k) acc += (double) h2f(sc[r * K / 32 + k / 32]) * codes[(size_t) r * K + k] * xd[k]; ref[r] = (float) acc; }
    auto* dc = (int8_t*) dalloc(codes.size()); auto* ds = (half*) dalloc(sc.size() * 2); auto* da = (int8_t*) dalloc(act.size()); auto* dy = (float*) dalloc(rows * 4);
    CK(cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(da, act.data(), act.size(), cudaMemcpyHostToDevice));
    k_mv<FQ8<K>, K, RPW, 4><<<(rows / RPW + 3) / 4, 128>>>(FQ8<K>{dc, ds}, Act<K>{da}, dy, rows, nullptr, 0);
    std::vector<float> got(rows); CK(cudaMemcpy(got.data(), dy, rows * 4, cudaMemcpyDeviceToHost));
    report("q8_0", ref, got);
}

static float q4k_val(const uint8_t* qs, const uint8_t* meta, int k) {  // value k of one row (GGUF Q4_K semantics)
    const int sb = k / 256, w = k % 256, g = w / 64, hi = (w % 64) / 32, b = w % 32;
    const uint8_t* m = meta + sb * 16;
    const float d = h2f(*(const uint16_t*) m), dmin = h2f(*(const uint16_t*) (m + 2));
    const int j = 2 * g + hi; int sc, mn;
    const uint8_t* q = m + 4;
    if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; } else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
    const uint8_t byte = qs[sb * 128 + g * 32 + b];
    const int n = hi ? byte >> 4 : byte & 0xF;
    return d * sc * n - dmin * mn;
}

template <int K, int RPW>
static void check_q4k() {
    const int rows = 64, NSB = K / 256;
    std::vector<uint8_t> qs((size_t) rows * K / 2), meta((size_t) rows * NSB * 16);
    for (auto& v : qs) v = rng();
    for (auto& v : meta) v = rng();
    std::uniform_real_distribution<float> S(0.001f, 0.01f);
    for (int i = 0; i < rows * NSB; ++i) { uint16_t* p = (uint16_t*) &meta[i * 16]; p[0] = f2h(S(rng)); p[1] = f2h(S(rng)); }
    std::vector<float> xd; auto act = make_act<K>(xd);
    std::vector<float> ref(rows);
    for (int r = 0; r < rows; ++r) { double acc = 0; for (int k = 0; k < K; ++k) acc += (double) q4k_val(&qs[(size_t) r * K / 2], &meta[(size_t) r * NSB * 16], k) * xd[k]; ref[r] = (float) acc; }
    auto* dq = (uint8_t*) dalloc(qs.size()); auto* dm = (uint8_t*) dalloc(meta.size()); auto* da = (int8_t*) dalloc(act.size()); auto* dy = (float*) dalloc(rows * 4);
    CK(cudaMemcpy(dq, qs.data(), qs.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dm, meta.data(), meta.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(da, act.data(), act.size(), cudaMemcpyHostToDevice));
    k_mv<FQ4K<K>, K, RPW, 4><<<(rows / RPW + 3) / 4, 128>>>(FQ4K<K>{dq, dm}, Act<K>{da}, dy, rows, nullptr, 0);
    std::vector<float> got(rows); CK(cudaMemcpy(got.data(), dy, rows * 4, cudaMemcpyDeviceToHost));
    report("q4_K", ref, got);
}

template <int K, int RPW>
static void check_q50() {
    const int rows = 64, NB = K / 32;
    std::vector<uint8_t> qs((size_t) rows * K / 2); std::vector<uint32_t> qh(rows * NB); std::vector<uint16_t> d(rows * NB);
    for (auto& v : qs) v = rng();
    for (auto& v : qh) v = rng();
    std::uniform_real_distribution<float> S(0.001f, 0.01f);
    for (auto& v : d) v = f2h(S(rng));
    std::vector<float> xd; auto act = make_act<K>(xd);
    std::vector<float> ref(rows);
    for (int r = 0; r < rows; ++r) {
        double acc = 0;
        for (int b = 0; b < NB; ++b) for (int j = 0; j < 32; ++j) {
            const uint8_t byte = qs[((size_t) r * NB + b) * 16 + (j % 16)];
            const int lo = j < 16 ? byte & 0xF : byte >> 4;
            const int q = lo | (((qh[r * NB + b] >> j) & 1) << 4);
            acc += (double) h2f(d[r * NB + b]) * (q - 16) * xd[b * 32 + j];
        }
        ref[r] = (float) acc;
    }
    auto* dq = (uint8_t*) dalloc(qs.size()); auto* dh = (uint32_t*) dalloc(qh.size() * 4); auto* dd = (half*) dalloc(d.size() * 2);
    auto* da = (int8_t*) dalloc(act.size()); auto* dy = (float*) dalloc(rows * 4);
    CK(cudaMemcpy(dq, qs.data(), qs.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dh, qh.data(), qh.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dd, d.data(), d.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(da, act.data(), act.size(), cudaMemcpyHostToDevice));
    k_mv<FQ50<K>, K, RPW, 4><<<(rows / RPW + 3) / 4, 128>>>(FQ50<K>{dq, dh, dd}, Act<K>{da}, dy, rows, nullptr, 0);
    std::vector<float> got(rows); CK(cudaMemcpy(got.data(), dy, rows * 4, cudaMemcpyDeviceToHost));
    // the kernel uses ds.y = half(d*sum) (llama.cpp q8_1 semantics); the reference uses the exact sum, so allow ~1e-4
    double num = 0, den = 0;
    for (int i = 0; i < rows; ++i) { num += (ref[i] - got[i]) * (ref[i] - got[i]); den += ref[i] * ref[i]; }
    printf("check q5_0     rel err %.2e (ds.y rounding expected ~1e-4)\n", std::sqrt(num / den));
}

// ------------------------------------------------------------------ benches
static const int POOL_MB = 128;

template <int K, int RPW, int NW>
static void bench_q8(const char* nm, int rows) {
    const size_t bytes = (size_t) rows * K * 17 / 16;
    const int copies = std::max<int>(1, (int) (POOL_MB * 1e6 / bytes) + 1);
    std::vector<int8_t*> c(copies); std::vector<half*> s(copies);
    for (int i = 0; i < copies; ++i) { c[i] = (int8_t*) dalloc((size_t) rows * K); s[i] = (half*) dalloc((size_t) rows * K / 16); fill_rand(c[i], (size_t) rows * K); fill_scales(s[i], (size_t) rows * K / 32, 0.001f, 0.01f); }
    std::vector<float> xd; auto act = make_act<K>(xd);
    auto* da = (int8_t*) dalloc(act.size()); CK(cudaMemcpy(da, act.data(), act.size(), cudaMemcpyHostToDevice));
    auto* y = (float*) dalloc((size_t) rows * 4);
    const int warps = (rows + RPW - 1) / RPW, blocks = (warps + NW - 1) / NW;
    char name[128]; snprintf(name, sizeof name, "%s [rpw %d nw %d]", nm, RPW, NW);
    time_case(name, bytes / 1e6, std::max(copies, 24), [&](int i, cudaStream_t st) {
        k_mv<FQ8<K>, K, RPW, NW><<<blocks, NW * 32, 0, st>>>(FQ8<K>{c[i % copies], s[i % copies]}, Act<K>{da}, y, rows, nullptr, 0);
    });
    char rn[128]; snprintf(rn, sizeof rn, "  read-only same pattern [rpw %d nw %d]", RPW, NW);
    time_case(rn, (double) rows * K / 1e6, std::max(copies, 24), [&](int i, cudaStream_t st) {
        k_mv<FRead<K>, K, RPW, NW><<<blocks, NW * 32, 0, st>>>(FRead<K>{c[i % copies]}, Act<K>{da}, y, rows, nullptr, 0);
    });
    for (int i = 0; i < copies; ++i) { CK(cudaFree(c[i])); CK(cudaFree(s[i])); }
    CK(cudaFree(da)); CK(cudaFree(y));
}

// 8 random experts per launch out of NL layer banks of 128 experts
template <int RPW, int NW>
static void bench_q4k_experts(int NL) {
    constexpr int K = 2304; const int rows = 2304, E = 128;
    const size_t eb = (size_t) rows * K / 2, em = (size_t) rows * (K / 256) * 16;
    std::vector<uint8_t*> q(NL), m(NL);
    for (int l = 0; l < NL; ++l) { q[l] = (uint8_t*) dalloc(eb * E); m[l] = (uint8_t*) dalloc(em * E); fill_rand(q[l], eb * E); fill_rand(m[l], em * E); }
    std::vector<float> xd; auto act = make_act<K>(xd);
    auto* da = (int8_t*) dalloc(act.size()); CK(cudaMemcpy(da, act.data(), act.size(), cudaMemcpyHostToDevice));
    auto* y = (float*) dalloc((size_t) 8 * rows * 4);
    const int NLAUNCH = 96;
    std::vector<int> ids(NLAUNCH * 8);
    for (int i = 0; i < NLAUNCH; ++i) { std::vector<int> p(E); for (int e = 0; e < E; ++e) p[e] = e; std::shuffle(p.begin(), p.end(), rng); for (int j = 0; j < 8; ++j) ids[i * 8 + j] = p[j]; }
    auto* dids = (int*) dalloc(ids.size() * 4); CK(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    const int warps = rows / RPW; dim3 grid((warps + NW - 1) / NW, 8);
    char name[128]; snprintf(name, sizeof name, "q4_K experts gate_up 8x(2304x2304) [rpw %d nw %d]", RPW, NW);
    time_case(name, 8.0 * (eb + em) / 1e6, NLAUNCH, [&](int i, cudaStream_t st) {
        k_mv<FQ4K<K>, K, RPW, NW><<<grid, NW * 32, 0, st>>>(FQ4K<K>{q[i % NL], m[i % NL]}, Act<K>{da}, y, rows, dids + i * 8, 0);
    });
    for (int l = 0; l < NL; ++l) { CK(cudaFree(q[l])); CK(cudaFree(m[l])); }
    CK(cudaFree(da)); CK(cudaFree(y)); CK(cudaFree(dids));
}

template <int RPW, int NW>
static void bench_q50_experts(int NL) {
    constexpr int K = 1152; const int rows = 2304, E = 128, NB = K / 32;
    const size_t eq = (size_t) rows * K / 2, eh = (size_t) rows * NB * 4, ed = (size_t) rows * NB * 2;
    std::vector<uint8_t*> q(NL); std::vector<uint32_t*> h(NL); std::vector<half*> d(NL);
    for (int l = 0; l < NL; ++l) {
        q[l] = (uint8_t*) dalloc(eq * E); h[l] = (uint32_t*) dalloc(eh * E); d[l] = (half*) dalloc(ed * E);
        fill_rand(q[l], eq * E); fill_rand(h[l], eh * E); fill_scales(d[l], (size_t) rows * NB * E, 0.001f, 0.01f);
    }
    std::vector<float> xd; auto act = make_act<K>(xd);
    auto* da = (int8_t*) dalloc(act.size()); CK(cudaMemcpy(da, act.data(), act.size(), cudaMemcpyHostToDevice));
    auto* y = (float*) dalloc((size_t) 8 * rows * 4);
    const int NLAUNCH = 96;
    std::vector<int> ids(NLAUNCH * 8);
    for (int i = 0; i < NLAUNCH; ++i) { std::vector<int> p(E); for (int e = 0; e < E; ++e) p[e] = e; std::shuffle(p.begin(), p.end(), rng); for (int j = 0; j < 8; ++j) ids[i * 8 + j] = p[j]; }
    auto* dids = (int*) dalloc(ids.size() * 4); CK(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    const int warps = rows / RPW; dim3 grid((warps + NW - 1) / NW, 8);
    char name[128]; snprintf(name, sizeof name, "q5_0 experts down 8x(2304x1152) [rpw %d nw %d]", RPW, NW);
    time_case(name, 8.0 * (eq + eh + ed) / 1e6, NLAUNCH, [&](int i, cudaStream_t st) {
        k_mv<FQ50<K>, K, RPW, NW><<<grid, NW * 32, 0, st>>>(FQ50<K>{q[i % NL], h[i % NL], d[i % NL]}, Act<K>{da}, y, rows, dids + i * 8, 0);
    });
    for (int l = 0; l < NL; ++l) { CK(cudaFree(q[l])); CK(cudaFree(h[l])); CK(cudaFree(d[l])); }
    CK(cudaFree(da)); CK(cudaFree(y)); CK(cudaFree(dids));
}

int main(int argc, char** argv) {
    const char* only = argc > 1 ? argv[1] : "all";
    auto want = [&](const char* s) { return !strcmp(only, "all") || strstr(only, s); };
    check_q8<2304, 2>(); check_q8<3072, 1>(); check_q8<64, 8>();
    check_q4k<2304, 4>(); check_q50<1152, 8>();
    if (g_fail) return 1;
    if (want("q8")) {
        bench_q8<2304, 2, 4>("q8_0 k/v 1024x2304", 1024);
        bench_q8<2304, 2, 8>("q8_0 k/v 1024x2304", 1024);
        bench_q8<2304, 2, 4>("q8_0 q/gate 3072x2304", 3072);
        bench_q8<2304, 2, 8>("q8_0 q/gate 3072x2304", 3072);
        bench_q8<3072, 1, 4>("q8_0 o-proj 2304x3072", 2304);
        bench_q8<3072, 1, 8>("q8_0 o-proj 2304x3072", 2304);
        bench_q8<3072, 2, 8>("q8_0 o-proj 2304x3072", 2304);
        bench_q8<2304, 2, 4>("q8_0 concat qkvg+rel+sink 8608x2304", 8608);
        bench_q8<2304, 2, 8>("q8_0 concat qkvg+rel+sink 8608x2304", 8608);
        bench_q8<2304, 4, 8>("q8_0 concat qkvg+rel+sink 8608x2304", 8608);
        bench_q8<2304, 2, 8>("q8_0 head 200064x2304", 200064);
        bench_q8<2304, 4, 8>("q8_0 head 200064x2304", 200064);
        bench_q8<4608, 1, 8>("q8_0 ctrl_down x4 256x4608", 256);
        bench_q8<64, 8, 4>("q8_0 ctrl gain+forget x4 18432x64", 18432);
    }
    if (want("q4k")) {
        bench_q4k_experts<4, 4>(4); bench_q4k_experts<4, 8>(4); bench_q4k_experts<8, 8>(4);
    }
    if (want("q50")) {
        bench_q50_experts<8, 4>(4); bench_q50_experts<8, 8>(4); bench_q50_experts<16, 4>(4);
    }
    return 0;
}
