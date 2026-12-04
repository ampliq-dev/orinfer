// q4kbench.cu — decode kernel micro-benchmark and bit-identity check (random weights, no model):
// the current kernels of q4_kernels.cuh against the reference copies in build/q4/old_kernels.cuh (generated from a
// committed revision by the Makefile target kbench), R = 1..4 rows. Usage: build/q4/q4kbench [reps]
#include "q4_kernels.cuh"
#include "old_kernels.cuh"

#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <functional>

using namespace qw;
using qw::dec::RMAX;
namespace N = qw::dec;
namespace O = qw::dec_old;

template <class T> static T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }

__global__ void k_fill(uint8_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t) i * 0x9E3779B1u ^ seed; x ^= x >> 15; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
        p[i] = (uint8_t) x;
    }
}
// halves in [lo, lo * 4) at p[i * stride_h + off_h] (element units of half)
__global__ void k_fill_h(half* p, size_t n, int stride, int off, float lo, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t) i * 0x9E3779B1u ^ seed; x ^= x >> 15; x *= 0x85EBCA6Bu; x ^= x >> 13;
        p[i * stride + off] = __float2half(lo * (1.f + 3.f * (x & 0xFFFF) / 65536.f));
    }
}
__global__ void k_fill_f(float* p, size_t n, float sc, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t) i * 0x9E3779B1u ^ seed; x ^= x >> 15; x *= 0x85EBCA6Bu; x ^= x >> 13;
        p[i] = sc * ((float) (x & 0xFFFF) / 32768.f - 1.f);
    }
}
static uint32_t g_seed = 1;
static void fill(void* p, size_t n) { k_fill<<<1024, 256>>>((uint8_t*) p, n, g_seed++ * 7919u); }
static void fillh(void* p, size_t n, int stride, int off, float lo) { k_fill_h<<<1024, 256>>>((half*) p, n, stride, off, lo, g_seed++ * 104729u); }
static void fillf(float* p, size_t n, float sc) { k_fill_f<<<1024, 256>>>(p, n, sc, g_seed++ * 15485863u); }
// q8_1 activation of K values: random codes, scales (d, d * sum) plausible
static void fill_q8(int8_t* a, int K, int nrows, int stride) {
    for (int r = 0; r < nrows; ++r) { fill(a + (size_t) r * stride, K); fillh((half*) (a + (size_t) r * stride + K), K / 32, 2, 0, 0.01f); fillh((half*) (a + (size_t) r * stride + K), K / 32, 2, 1, 0.5f); }
}

static N::Scr alloc_scr() {
    N::Scr s{};
    s.pos = dalloc<int>(RMAX); s.rpos = dalloc<int>(RMAX); s.tok = dalloc<int>(RMAX); s.pred = dalloc<int>(RMAX);
    s.X = dalloc<float>(RMAX * N::S_X); s.parts = dalloc<float>(RMAX * N::S_PARTS);
    s.xn = dalloc<float>(RMAX * N::S_X); s.actN = dalloc<int8_t>(RMAX * N::S_ACTN); s.lo = dalloc<float>(RMAX * N::S_LO);
    s.actE = dalloc<int8_t>(RMAX * N::S_ACTE); s.xnf = dalloc<float>(RMAX * E);
    s.proj = dalloc<float>(RMAX * N::S_PROJ); s.iproj = dalloc<float>(RMAX * IDX_PROJ);
    s.actV = dalloc<int8_t>(RMAX * N::S_ACTV); s.vf = dalloc<float>(RMAX * GDN_VD);
    s.m = dalloc<float>(RMAX * E);
    s.logit_r = dalloc<float>(RMAX * (NEXP + 1));
    s.ids = dalloc<int>(RMAX * N::S_IDS); s.wts = dalloc<float>(RMAX * N::S_WTS); s.ticket = dalloc<int>(RMAX * 4);
    s.actD = dalloc<int8_t>(RMAX * N::S_ACTD);
    s.logits = dalloc<float>((size_t) RMAX * VOCAB);
    s.bmax = dalloc<float>(RMAX * N::AM_BLOCKS); s.bidx = dalloc<int>(RMAX * N::AM_BLOCKS);
    return s;
}
static O::Scr as_old(const N::Scr& s) { O::Scr o; static_assert(sizeof(o) == sizeof(s), "same layout"); memcpy(&o, &s, sizeof s); return o; }
static N::Scr row(const N::Scr& s0, int r) {
    N::Scr q = s0;
    q.pos += r; q.X += r * N::S_X; q.parts += r * N::S_PARTS; q.xnf += r * E; q.logit_r += r * (NEXP + 1); q.ids += r * N::S_IDS; q.wts += r * N::S_WTS;
    q.ticket += r * 4; q.actD += r * N::S_ACTD; q.actE += r * N::S_ACTE;
    return q;
}

static cudaStream_t st;
static int REPS = 5;
// time of one call (ms): NL launches (variant l = 0..NL-1) captured in a graph, best of REPS
static double timeit(int NL, const std::function<void(int)>& f) {
    cudaGraph_t g; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < NL; ++l) f(l);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ex, g, 0));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double best = 1e9;
    for (int r = 0; r < REPS + 1; ++r) {
        CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ex, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        if (r) best = std::min(best, (double) ms);
    }
    CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(g));
    return best / NL;
}
template <class T> static std::vector<T> host(const T* d, size_t n) { std::vector<T> h(n); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
static int ndiff(const void* a, const void* b, size_t n) { int c = 0; for (size_t i = 0; i < n; ++i) c += ((const uint8_t*) a)[i] != ((const uint8_t*) b)[i]; return c; }

int main(int argc, char** argv) {
    if (argc > 1) REPS = atoi(argv[1]);
    const int overlap = argc > 2 ? atoi(argv[2]) : 3;   // experts shared by consecutive verify rows
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    N::Scr s = alloc_scr();
    // inputs of every row
    fill_q8(s.actN, HCD, RMAX, N::S_ACTN); fill_q8(s.actE, E, RMAX, N::S_ACTE); fill_q8(s.actV, GDN_VD, RMAX, N::S_ACTV);
    for (int r = 0; r < RMAX; ++r) for (int k = 0; k < NSLOT; ++k) fill_q8(s.actD + r * N::S_ACTD + k * N::ACT_D, FF, 1, 0);
    fillf(s.lo, RMAX * N::S_LO, 2.f); fillf(s.xn, RMAX * N::S_X, 1.f); fillf(s.xnf, RMAX * E, 1.f); fillf(s.wts, RMAX * N::S_WTS, 0.3f);
    fillf(s.X, RMAX * N::S_X, 1.f);
    float* X0 = dalloc<float>(RMAX * N::S_X); CK(cudaMemcpy(X0, s.X, RMAX * N::S_X * 4, cudaMemcpyDeviceToDevice));
    // weights
    constexpr int NCOPY = 4;
    int8_t* hcu = dalloc<int8_t>((size_t) NCOPY * HCD * HC_LR); half* hcs = dalloc<half>((size_t) NCOPY * HCD * (HC_LR / 32));
    fill(hcu, (size_t) NCOPY * HCD * HC_LR); fillh(hcs, (size_t) NCOPY * HCD * (HC_LR / 32), 1, 0, 0.002f);
    int8_t* ocw = dalloc<int8_t>((size_t) NCOPY * E * GDN_VD); half* ocs = dalloc<half>((size_t) NCOPY * E * (GDN_VD / 32));
    fill(ocw, (size_t) NCOPY * E * GDN_VD); fillh(ocs, (size_t) NCOPY * E * (GDN_VD / 32), 1, 0, 0.0005f);
    const size_t gu_rows = (size_t) NEXP * FF;
    uint8_t* gq = dalloc<uint8_t>(gu_rows * E / 2); uint8_t* gm = dalloc<uint8_t>(gu_rows * (E / 256) * 16);
    uint8_t* uq = dalloc<uint8_t>(gu_rows * E / 2); uint8_t* um = dalloc<uint8_t>(gu_rows * (E / 256) * 16);
    fill(gq, gu_rows * E / 2); fill(gm, gu_rows * (E / 256) * 16); fill(uq, gu_rows * E / 2); fill(um, gu_rows * (E / 256) * 16);
    for (int h = 0; h < 2; ++h) { fillh((half*) gm, gu_rows * (E / 256), 8, h, 0.001f); fillh((half*) um, gu_rows * (E / 256), 8, h, 0.001f); }
    const size_t dn_rows = (size_t) NEXP * E;
    uint8_t* dq = dalloc<uint8_t>(dn_rows * FF / 2); uint32_t* dh = dalloc<uint32_t>(dn_rows * FF / 32); uint8_t* dm = dalloc<uint8_t>(dn_rows * (FF / 256) * 16);
    fill(dq, dn_rows * FF / 2); fill(dh, dn_rows * FF / 32 * 4); fill(dm, dn_rows * (FF / 256) * 16);
    for (int h = 0; h < 2; ++h) fillh((half*) dm, dn_rows * (FF / 256), 8, h, 0.001f);
    int8_t* sgw = dalloc<int8_t>((size_t) FF * E); half* sgs = dalloc<half>((size_t) FF * E / 32);
    int8_t* suw = dalloc<int8_t>((size_t) FF * E); half* sus = dalloc<half>((size_t) FF * E / 32);
    int8_t* sdw = dalloc<int8_t>((size_t) E * FF); half* sds = dalloc<half>((size_t) E * FF / 32);
    fill(sgw, (size_t) FF * E); fill(suw, (size_t) FF * E); fill(sdw, (size_t) E * FF);
    fillh(sgs, FF * E / 32, 1, 0, 0.002f); fillh(sus, FF * E / 32, 1, 0, 0.002f); fillh(sds, E * FF / 32, 1, 0, 0.002f);
    uint16_t* rtw = dalloc<uint16_t>((size_t) NCOPY * NEXP * E);
    { std::vector<uint16_t> h((size_t) NCOPY * NEXP * E); std::mt19937 g(5); for (auto& v : h) { const float x = (float) ((int) (g() % 2001) - 1000) * 1e-4f; uint32_t u; memcpy(&u, &x, 4); v = (uint16_t) (u >> 16); }
      CK(cudaMemcpy(rtw, h.data(), h.size() * 2, cudaMemcpyHostToDevice)); }
    float* shg = dalloc<float>(E); fillf(shg, E, 0.05f);
    // routing: 40 layers x RMAX rows, row r shares `overlap` experts with row r - 1
    constexpr int NLAY = 40;
    int* ids40 = dalloc<int>((size_t) NLAY * RMAX * N::S_IDS);
    {
        std::mt19937 g(7);
        std::vector<int> h((size_t) NLAY * RMAX * N::S_IDS);
        for (int l = 0; l < NLAY; ++l)
            for (int r = 0; r < RMAX; ++r) {
                int* o = &h[((size_t) l * RMAX + r) * N::S_IDS];
                const int* p = r ? o - N::S_IDS : nullptr;
                int n = 0;
                if (p) for (int k = 0; k < overlap; ++k) o[n++] = p[(k * 3 + 1) % TOPK];
                while (n < TOPK) { const int e = (int) (g() % NEXP); bool dup = false; for (int k = 0; k < n; ++k) dup |= o[k] == e; if (p) for (int k = 0; k < TOPK; ++k) dup |= p[k] == e && n >= overlap; if (!dup) o[n++] = e; }
                std::shuffle(o, o + TOPK, g);
            }
        CK(cudaMemcpy(ids40, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    }
    CK(cudaMemcpy(s.ids, ids40, RMAX * N::S_IDS * 4, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
    const O::Scr so = as_old(s);

    using FG = mv::FQ4K<E>; using FS = mv::FQ8<E>; using FD = mv::FQ5K<FF>; using FSD = mv::FQ8<FF>; using FO = mv::FQ8<GDN_VD>;
    const FG fg = FG::mk(gq, gm, 0, 0), fu = FG::mk(uq, um, 0, 0);
    const FS fsg = FS::mk(sgw, sgs, 0, 0), fsu = FS::mk(suw, sus, 0, 0);
    const FD fd = FD::mk(dq, dh, dm, 0); const FSD fsd = FSD::mk(sdw, sds, 0, 0);
    auto fo = [&](int l) { return FO::mk(ocw + (size_t) (l % NCOPY) * E * GDN_VD, ocs + (size_t) (l % NCOPY) * E * (GDN_VD / 32), 0, 0); };
    auto idl = [&](int l) { return ids40 + (size_t) l * RMAX * N::S_IDS; };

    printf("%-10s %2s %9s %9s %9s  %s\n", "kernel", "R", "old ms", "new ms", "x40 new", "bits");
    auto report = [&](const char* nm, int R, double to, double tn, int diff) { printf("%-10s %2d %9.4f %9.4f %9.3f  %s\n", nm, R, to, tn, tn * 40, diff ? "DIFFER" : "same"); };

    // ---------------- hc mix (up projection, Q8_0 f32 activation): 81 per token
    auto hcmix = [&](int R, bool nw) {
        auto f = [&](int l) {
            const int8_t* c = hcu + (size_t) (l % NCOPY) * HCD * HC_LR; const half* sc = hcs + (size_t) (l % NCOPY) * HCD * (HC_LR / 32);
            switch (R) {
                case 1: nw ? N::k_hc_mix_f<1><<<E / 32, 128, 0, st>>>(c, sc, s.lo, s.xn, s.actE, s.xnf) : O::k_hc_mix_f<1><<<E / 32, 128, 0, st>>>(c, sc, s.lo, s.xn, s.actE, s.xnf); break;
                case 2: nw ? N::k_hc_mix_f<2><<<E / 32, 128, 0, st>>>(c, sc, s.lo, s.xn, s.actE, s.xnf) : O::k_hc_mix_f<2><<<E / 32, 128, 0, st>>>(c, sc, s.lo, s.xn, s.actE, s.xnf); break;
                case 3: nw ? N::k_hc_mix_f<3><<<E / 32, 128, 0, st>>>(c, sc, s.lo, s.xn, s.actE, s.xnf) : O::k_hc_mix_f<3><<<E / 32, 128, 0, st>>>(c, sc, s.lo, s.xn, s.actE, s.xnf); break;
                default: nw ? N::k_hc_mix_f<4><<<E / 32, 128, 0, st>>>(c, sc, s.lo, s.xn, s.actE, s.xnf) : O::k_hc_mix_f<4><<<E / 32, 128, 0, st>>>(c, sc, s.lo, s.xn, s.actE, s.xnf); break;
            }
        };
        const double t = timeit(NLAY, f);
        f(0);
        return std::make_pair(t, host(s.actE, RMAX * N::S_ACTE));
    };
    for (int R = 1; R <= RMAX; ++R) {
        auto a = hcmix(R, false); auto b = hcmix(R, true);
        report("hc_mix_f", R, a.first, b.first, ndiff(a.second.data(), b.second.data(), R * N::S_ACTE));
    }
    // ---------------- router
    auto router = [&](int R, bool nw) {
        auto f = [&](int l) {
            const uint16_t* W = rtw + (size_t) (l % NCOPY) * NEXP * E;
            if (!nw) { for (int r = 0; r < R; ++r) O::k_router<<<N::RT_BLOCKS, N::RT_NW * 32, 0, st>>>(as_old(row(s, r)), W, shg, 0); return; }
            switch (R) {
                case 1: N::k_router<1><<<N::RT_BLOCKS, N::RT_NW * 32, 0, st>>>(s, W, shg, 0); break;
                case 2: N::k_router<2><<<N::RT_BLOCKS, N::RT_NW * 32, 0, st>>>(s, W, shg, 0); break;
                case 3: N::k_router<3><<<N::RT_BLOCKS, N::RT_NW * 32, 0, st>>>(s, W, shg, 0); break;
                default: N::k_router<4><<<N::RT_BLOCKS, N::RT_NW * 32, 0, st>>>(s, W, shg, 0); break;
            }
        };
        const double t = timeit(NLAY, f);
        f(0);
        auto h = host(s.wts, RMAX * N::S_WTS); auto hi = host(s.ids, RMAX * N::S_IDS);
        std::vector<uint8_t> out(h.size() * 4 + hi.size() * 4); memcpy(out.data(), h.data(), h.size() * 4); memcpy(out.data() + h.size() * 4, hi.data(), hi.size() * 4);
        return std::make_pair(t, out);
    };
    for (int R = 1; R <= RMAX; ++R) {
        auto a = router(R, false); auto b = router(R, true);
        report("router", R, a.first, b.first, ndiff(a.second.data(), b.second.data(), a.second.size()));
    }
    CK(cudaMemcpy(s.ids, ids40, RMAX * N::S_IDS * 4, cudaMemcpyDeviceToDevice));
    // ---------------- FFN gate/up
    auto gu = [&](int R, bool nw) {
        auto f = [&](int l) {
            const int* ids = idl(l);
            if (!nw) {
                switch (R) {
                    case 1: O::k_ffn_gu<FG, FS, 1><<<dim3(FF / 32, NSLOT, 1), 512, 0, st>>>(fg, fu, fsg, fsu, s.actE, ids, s.actD); break;
                    case 2: O::k_ffn_gu<FG, FS, 2><<<dim3(FF / 32, NSLOT, 2), 512, 0, st>>>(fg, fu, fsg, fsu, s.actE, ids, s.actD); break;
                    case 3: O::k_ffn_gu<FG, FS, 3><<<dim3(FF / 32, NSLOT, 3), 512, 0, st>>>(fg, fu, fsg, fsu, s.actE, ids, s.actD); break;
                    default: O::k_ffn_gu<FG, FS, 4><<<dim3(FF / 32, NSLOT, 4), 512, 0, st>>>(fg, fu, fsg, fsu, s.actE, ids, s.actD); break;
                }
                return;
            }
            switch (R) {
                case 1: N::k_ffn_gu<FG, FS, 1><<<dim3(FF / 32, 1 * TOPK + 1), 512, 0, st>>>(fg, fu, fsg, fsu, s.actE, ids, s.actD); break;
                case 2: N::k_ffn_gu<FG, FS, 2><<<dim3(FF / 32, 2 * TOPK + 1), 512, 0, st>>>(fg, fu, fsg, fsu, s.actE, ids, s.actD); break;
                case 3: N::k_ffn_gu<FG, FS, 3><<<dim3(FF / 32, 3 * TOPK + 1), 512, 0, st>>>(fg, fu, fsg, fsu, s.actE, ids, s.actD); break;
                default: N::k_ffn_gu<FG, FS, 4><<<dim3(FF / 32, 4 * TOPK + 1), 512, 0, st>>>(fg, fu, fsg, fsu, s.actE, ids, s.actD); break;
            }
        };
        const double t = timeit(NLAY, f);
        CK(cudaMemset(s.actD, 0, RMAX * N::S_ACTD));
        f(0);
        return std::make_pair(t, host(s.actD, RMAX * N::S_ACTD));
    };
    for (int R = 1; R <= RMAX; ++R) {
        auto a = gu(R, false); auto b = gu(R, true);
        report("ffn_gu", R, a.first, b.first, ndiff(a.second.data(), b.second.data(), R * N::S_ACTD));
    }
    // ---------------- FFN down + combine
    auto dn = [&](int R, bool nw) {
        auto f = [&](int l) {
            const int* ids = idl(l);
            const int nb = E / (8 * 2);
            if (!nw) {
                switch (R) {
                    case 1: O::k_ffn_dn<FD, FSD, 8, 1><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); break;
                    case 2: O::k_ffn_dn<FD, FSD, 8, 2><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); break;
                    case 3: O::k_ffn_dn<FD, FSD, 8, 3><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); break;
                    default: O::k_ffn_dn<FD, FSD, 8, 4><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); break;
                }
                return;
            }
            switch (R) {
                case 1: N::k_ffn_dn<FD, FSD, 8, 1><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); break;
                case 2: N::k_ffn_dn<FD, FSD, 8, 2><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); break;
                case 3: N::k_ffn_dn<FD, FSD, 8, 3><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); break;
                default: N::k_ffn_dn<FD, FSD, 8, 4><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); break;
            }
        };
        const double t = timeit(NLAY, f);
        CK(cudaMemcpy(s.X, X0, RMAX * N::S_X * 4, cudaMemcpyDeviceToDevice));
        f(0);
        auto x = host(s.X, RMAX * N::S_X); auto p = host(s.parts, RMAX * N::S_PARTS);
        std::vector<uint8_t> out((x.size() + p.size()) * 4); memcpy(out.data(), x.data(), x.size() * 4); memcpy(out.data() + x.size() * 4, p.data(), p.size() * 4);
        return std::make_pair(t, out);
    };
    for (int R = 1; R <= RMAX; ++R) {
        auto a = dn(R, false); auto b = dn(R, true);
        report("ffn_dn", R, a.first, b.first, ndiff(a.second.data(), b.second.data(), a.second.size()));
    }
    {   // down: tiles in flight per batch / blocks per SM
        auto var = [&](auto kern, const char* nm) {
            for (int R = 1; R <= 2; ++R) {
                const double t = timeit(NLAY, [&](int l) { kern(R, idl(l)); });
                printf("%-10s %2d %9s %9.4f %9.3f\n", nm, R, "", t, t * 40);
            }
        };
        const int nb = E / 16;
        var([&](int R, const int* ids) { if (R == 1) N::k_ffn_dn<FD, FSD, 8, 1, 1, 6><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts);
                                         else N::k_ffn_dn<FD, FSD, 8, 2, 1, 6><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); }, "dn nb1/6");
        var([&](int R, const int* ids) { if (R == 1) N::k_ffn_dn<FD, FSD, 8, 1, 3, 4><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts);
                                         else N::k_ffn_dn<FD, FSD, 8, 2, 3, 4><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); }, "dn nb3/4");
        var([&](int R, const int* ids) { if (R == 1) N::k_ffn_dn<FD, FSD, 8, 1, 2, 5><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts);
                                         else N::k_ffn_dn<FD, FSD, 8, 2, 2, 5><<<nb, 256, 0, st>>>(fd, fsd, s.actD, ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); }, "dn nb2/5");
    }
    // ---------------- output projection + combine
    auto oc = [&](int R, bool nw) {
        auto f = [&](int l) {
            const int nb = E / 4;
            if (!nw) {
                switch (R) {
                    case 1: O::k_out_comb<FO, GDN_VD, 4, 1><<<nb, 128, 0, st>>>(fo(l), s.actV, s.lo + HC_LR, s.m, s.X, s.parts); break;
                    case 2: O::k_out_comb<FO, GDN_VD, 4, 2><<<nb, 128, 0, st>>>(fo(l), s.actV, s.lo + HC_LR, s.m, s.X, s.parts); break;
                    case 3: O::k_out_comb<FO, GDN_VD, 4, 3><<<nb, 128, 0, st>>>(fo(l), s.actV, s.lo + HC_LR, s.m, s.X, s.parts); break;
                    default: O::k_out_comb<FO, GDN_VD, 4, 4><<<nb, 128, 0, st>>>(fo(l), s.actV, s.lo + HC_LR, s.m, s.X, s.parts); break;
                }
                return;
            }
            switch (R) {
                case 1: N::k_out_comb<FO, GDN_VD, 4, 1><<<nb, 128, 0, st>>>(fo(l), s.actV, s.lo + HC_LR, s.m, s.X, s.parts); break;
                case 2: N::k_out_comb<FO, GDN_VD, 4, 2><<<nb, 128, 0, st>>>(fo(l), s.actV, s.lo + HC_LR, s.m, s.X, s.parts); break;
                case 3: N::k_out_comb<FO, GDN_VD, 4, 3><<<nb, 128, 0, st>>>(fo(l), s.actV, s.lo + HC_LR, s.m, s.X, s.parts); break;
                default: N::k_out_comb<FO, GDN_VD, 4, 4><<<nb, 128, 0, st>>>(fo(l), s.actV, s.lo + HC_LR, s.m, s.X, s.parts); break;
            }
        };
        const double t = timeit(NLAY, f);
        CK(cudaMemcpy(s.X, X0, RMAX * N::S_X * 4, cudaMemcpyDeviceToDevice));
        f(0);
        auto x = host(s.X, RMAX * N::S_X); auto p = host(s.parts, RMAX * N::S_PARTS);
        std::vector<uint8_t> out((x.size() + p.size()) * 4); memcpy(out.data(), x.data(), x.size() * 4); memcpy(out.data() + x.size() * 4, p.data(), p.size() * 4);
        return std::make_pair(t, out);
    };
    for (int R = 1; R <= RMAX; ++R) {
        auto a = oc(R, false); auto b = oc(R, true);
        report("out_comb", R, a.first, b.first, ndiff(a.second.data(), b.second.data(), a.second.size()));
    }
    (void) so;
    return 0;
}
