// fxbench.cu — FFN decode kernels of the FP8 pipeline (g4_fx.cuh) on synthetic banks of the real shapes (192 experts,
// FP8 128x128 blocks, BF16 shared expert): time per call and bitwise comparison of candidate kernels against the
// pipeline's kernels. No model needed (~1.2 GB). Usage: fxbench [reps]
#include "g4_fx.cuh"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

namespace g4 {
namespace dec {

// candidate gate/up: shared (BF16, twice the bytes per block) slot scheduled first; routed format fixed at compile time
template <int FW, int RF, int MINB>
__global__ void __launch_bounds__(GU_NW_F * 32, MINB) k_gu2(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ x, const int* ids, float* actD) {
    __shared__ __align__(16) float red[wf8::red_floats<GU_NW_F, 2>()];
    __shared__ float out[32];
    const int slot = ((int) blockIdx.y + TOPK) % NSLOT;
    const bool sh = slot == TOPK;
    const long r = (sh ? 0 : (long) ids[slot] * FW) + blockIdx.x * 16;
    const long r0[2] = {r, r};
    if (!sh) {
        if constexpr (RF == F_F8) {
            const wf8::F8W wt[2] = {f8w_d(g, E), f8w_d(u, E)};
            wf8::mv_block_f8<E, GU_NW_F, 2, 1, 2, wf8::SC_BLK>(wt, r0, x, 0, red, out);
        } else {
            const wq8::Q8W wt[2] = {q8w(g), q8w(u)};
            wq8::mv_block_q8<E, GU_NW_F, 2, 1, 2>(wt, r0, x, 0, red, out);
        }
    } else {
        const wf8::BFW wt[2] = {wf8::BFW{(const uint16_t*) gs.p[0]}, wf8::BFW{(const uint16_t*) us.p[0]}};
        wf8::mv_block_bf16<E, GU_NW_F, 2, 1, 3>(wt, r0, x, 0, red, out);
    }
    if (threadIdx.x < 16) {
        const float gg = fminf(out[threadIdx.x], SWIGLU_LIM);
        const float uu = fminf(fmaxf(out[16 + threadIdx.x], -SWIGLU_LIM), SWIGLU_LIM);
        actD[(long) slot * FW + blockIdx.x * 16 + threadIdx.x] = silu(gg) * uu;
    }
}

// candidate down: all slots in parallel (one 16-row tile of one slot per block, shared slot first), then the slot-order
// sum and the GatedNorm partials in a small kernel; per-slot values are computed exactly as in k_ffn_dn_fx
template <int K, int NW, int RF>
__global__ void __launch_bounds__(NW * 32) k_dn_slots(WQ d, WQ ds, const float* __restrict__ actD, const int* ids, float* __restrict__ outS) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, 1>()];
    __shared__ float out[16];
    const int sl = ((int) blockIdx.y + TOPK) % NSLOT;
    const bool sh = sl == TOPK;
    const int row0 = blockIdx.x * 16;
    const float* xs = actD + (long) sl * K;
    if (sh) wf8::mv_block_bf16<K, NW, 1, 1, 3>(wf8::BFW{(const uint16_t*) ds.p[0]}, (long) row0, xs, 0, red, out);
    else if constexpr (RF == F_F8) wf8::mv_block_f8<K, NW, 1, 1, 2, wf8::SC_BLK>(f8w_d(d, K), (long) ids[sl] * E + row0, xs, 0, red, out);
    else wq8::mv_block_q8<K, NW, 1, 1, 2>(q8w(d), (long) ids[sl] * E + row0, xs, 0, red, out);
    if (threadIdx.x < 16) outS[(long) sl * E + row0 + threadIdx.x] = out[threadIdx.x];
}
__global__ void __launch_bounds__(32) k_dn_sum(const float* __restrict__ outS, const float* wts, float* __restrict__ m, GNW g, float* parts) {
    __shared__ float acc_s[16];
    const int row0 = blockIdx.x * 16;
    if (threadIdx.x < 16) {
        float acc = 0.f;
        for (int sl = 0; sl < NSLOT; ++sl) acc = __fmaf_rn(sl == TOPK ? 1.f : wts[sl], outS[(long) sl * E + row0 + threadIdx.x], acc);
        m[row0 + threadIdx.x] = acc;
        acc_s[threadIdx.x] = acc;
    }
    __syncthreads();
    rows_parts(acc_s, row0, 16, g, parts + blockIdx.x * NP);
}


// candidate output projection: format fixed at compile time, launch bounds MINB blocks per SM
template <int RF, int MINB>
__global__ void __launch_bounds__(OUT_NW_F * 32, MINB) k_out2(WQ w, const float* __restrict__ x, float* __restrict__ y, GNW g, float* parts) {
    __shared__ __align__(16) float red[wf8::red_floats<OUT_NW_F, 1>()];
    __shared__ float out[16];
    const int row0 = blockIdx.x * 16;
    if constexpr (RF == F_F8) wf8::mv_block_f8<GDN_VD, OUT_NW_F, 1, 1, 2, wf8::SC_BLK>(f8w_d(w, GDN_VD), row0, x, 0, red, out);
    else wq8::mv_block_q8<GDN_VD, OUT_NW_F, 1, 1, 2>(q8w(w), row0, x, 0, red, out);
    if (threadIdx.x < 16) y[row0 + threadIdx.x] = out[threadIdx.x];
    rows_parts(out, row0, 16, g, parts + blockIdx.x * NP);
}

template <class T> static T* dput(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T))); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> static std::vector<T> dget(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
static uint16_t bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) (u >> 16); }

static int run(int argc, char** argv) {
    const int R = argc > 1 ? atoi(argv[1]) : 64;   // launches per graph (different expert sets)
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto codes = [&](size_t n) { std::vector<uint8_t> v(n); for (auto& c : v) { c = (uint8_t) (rng() & 0xFF); if ((c & 0x7F) == 0x7F) c ^= 1; } return v; };
    auto scales = [&](size_t n) { std::vector<float> v(n); for (auto& s : v) s = std::ldexp(1.f + 0.5f * std::fabs(nd(rng)), -10); return v; };
    auto bfv = [&](size_t n, float sc) { std::vector<uint16_t> v(n); for (auto& x : v) x = bf(sc * nd(rng)); return v; };
    const size_t GR = (size_t) NEXP * FF, DR = (size_t) NEXP * E;
    WQ g{}, u{}, d{}, gs{}, us{}, ds{};
    g.fmt = u.fmt = d.fmt = F_F8; gs.fmt = us.fmt = ds.fmt = F_BF16;
    g.p[0] = dput(codes(GR * E)); g.p[1] = dput(scales(GR / 128 * (E / 128))); g.rows = (int) GR;
    u.p[0] = dput(codes(GR * E)); u.p[1] = dput(scales(GR / 128 * (E / 128))); u.rows = (int) GR;
    d.p[0] = dput(codes(DR * FF)); d.p[1] = dput(scales(DR / 128 * (FF / 128))); d.rows = (int) DR;
    gs.p[0] = dput(bfv((size_t) FF * E, 0.02f)); us.p[0] = dput(bfv((size_t) FF * E, 0.02f)); ds.p[0] = dput(bfv((size_t) E * FF, 0.02f));
    std::vector<float> xv(E); for (auto& v : xv) v = nd(rng);
    float* x = dput(xv);
    std::vector<int> idv((size_t) R * TOPK);
    for (int r = 0; r < R; ++r) { std::vector<int> p(NEXP); for (int i = 0; i < NEXP; ++i) p[i] = i; std::shuffle(p.begin(), p.end(), rng); for (int k = 0; k < TOPK; ++k) idv[(size_t) r * TOPK + k] = p[k]; }
    int* ids = dput(idv);
    std::vector<float> wv((size_t) R * TOPK); for (auto& v : wv) v = 0.3f * std::fabs(nd(rng));
    float* wts = dput(wv);
    GNW gn{}; gn.d = E; gn.w = dput(scales(E)); gn.up = dput(bfv(16 * (size_t) E, 0.05f)); gn.down = dput(bfv((size_t) E * 16, 0.3f));
    float *actA, *actB, *mA, *mB, *pA, *pB, *outS;
    CK(cudaMalloc(&actA, NSLOT * FF * 4)); CK(cudaMalloc(&actB, NSLOT * FF * 4));
    CK(cudaMalloc(&mA, E * 4)); CK(cudaMalloc(&mB, E * 4));
    CK(cudaMalloc(&pA, (E / 16) * NP * 4)); CK(cudaMalloc(&pB, (E / 16) * NP * 4));
    CK(cudaMalloc(&outS, (size_t) NSLOT * E * 4));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    const double gu_bytes = TOPK * 2.0 * FF * E * (1 + 4.0 / (128 * 128)) + 2.0 * FF * E * 2, dn_bytes = TOPK * (double) E * FF + (double) E * FF * 2;

    auto time = [&](const char* what, double bytes, auto launch) {
        for (int r = 0; r < R; ++r) launch(r);   // warm-up (kernel attributes, code)
        CK(cudaStreamSynchronize(st));
        cudaGraph_t gr; cudaGraphExec_t ex;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int r = 0; r < R; ++r) launch(r);
        CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        std::vector<float> ms;
        for (int k = 0; k < 7; ++k) {
            CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(ex, st)); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
            float t; CK(cudaEventElapsedTime(&t, e0, e1)); ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        const double us_ = 1000.0 * ms[3] / R;
        printf("%-58s %8.1f us  %6.1f GB/s\n", what, us_, bytes / us_ / 1e3);
        fflush(stdout);
    };
    auto cmp = [&](const char* what, const float* a, const float* b, size_t n) {
        auto ha = dget(a, n), hb = dget(b, n);
        long nd_ = 0; for (size_t i = 0; i < n; ++i) nd_ += memcmp(&ha[i], &hb[i], 4) != 0;
        printf("  %-56s %ld of %zu differ\n", what, nd_, n);
    };
    const dim3 ggu(FF / 16, NSLOT);
    // reference outputs (set 0)
    k_ffn_gu_fx<FF><<<ggu, GU_NW_F * 32, 0, st>>>(g, u, gs, us, x, ids, actA);
    k_ffn_dn_fx<FF, DN_NW_F, NSLOT><<<E / 16, DN_NW_F * 32, 0, st>>>(d, ds, actA, ids, wts, mA, gn, pA);
    CK(cudaStreamSynchronize(st));
    k_gu2<FF, F_F8, 1><<<ggu, GU_NW_F * 32, 0, st>>>(g, u, gs, us, x, ids, actB); CK(cudaStreamSynchronize(st)); cmp("gate/up: shared slot first, compile-time format", actA, actB, NSLOT * FF);
    k_gu2<FF, F_F8, 2><<<ggu, GU_NW_F * 32, 0, st>>>(g, u, gs, us, x, ids, actB); CK(cudaStreamSynchronize(st)); cmp("gate/up: same, launch bounds 2 blocks/SM", actA, actB, NSLOT * FF);
    k_dn_slots<FF, DN_NW_F, F_F8><<<dim3(E / 16, NSLOT), DN_NW_F * 32, 0, st>>>(d, ds, actA, ids, outS);
    k_dn_sum<<<E / 16, 32, 0, st>>>(outS, wts, mB, gn, pB); CK(cudaStreamSynchronize(st));
    cmp("down: slots in parallel + sum, m", mA, mB, E); cmp("down: slots in parallel + sum, partials", pA, pB, (E / 16) * NP);

    time("k_ffn_gu_fx (pipeline)", gu_bytes, [&](int r) { k_ffn_gu_fx<FF><<<ggu, GU_NW_F * 32, 0, st>>>(g, u, gs, us, x, ids + r * TOPK, actA); });
    time("k_gu2 shared first, compile-time format", gu_bytes, [&](int r) { k_gu2<FF, F_F8, 1><<<ggu, GU_NW_F * 32, 0, st>>>(g, u, gs, us, x, ids + r * TOPK, actB); });
    time("k_gu2 + launch bounds 2 blocks/SM", gu_bytes, [&](int r) { k_gu2<FF, F_F8, 2><<<ggu, GU_NW_F * 32, 0, st>>>(g, u, gs, us, x, ids + r * TOPK, actB); });
    time("k_ffn_dn_fx (pipeline)", dn_bytes, [&](int r) { k_ffn_dn_fx<FF, DN_NW_F, NSLOT><<<E / 16, DN_NW_F * 32, 0, st>>>(d, ds, actA, ids + r * TOPK, wts + r * TOPK, mA, gn, pA); });
    time("k_dn_slots + k_dn_sum", dn_bytes, [&](int r) {
        k_dn_slots<FF, DN_NW_F, F_F8><<<dim3(E / 16, NSLOT), DN_NW_F * 32, 0, st>>>(d, ds, actA, ids + r * TOPK, outS);
        k_dn_sum<<<E / 16, 32, 0, st>>>(outS, wts + r * TOPK, mB, gn, pB); });
    time("k_dn_slots alone", dn_bytes, [&](int r) { k_dn_slots<FF, DN_NW_F, F_F8><<<dim3(E / 16, NSLOT), DN_NW_F * 32, 0, st>>>(d, ds, actA, ids + r * TOPK, outS); });

    // ---- Q8_0 banks (llama.cpp's file): codes int8 + half scales per 32
    auto q8codes = [&](size_t n) { std::vector<int8_t> v(n); for (auto& c : v) c = (int8_t) ((int) (rng() % 255) - 127); return v; };
    auto q8sc = [&](size_t n) { std::vector<half> v(n); for (auto& c : v) c = __float2half(std::ldexp(1.f + 0.5f * std::fabs(nd(rng)), -12)); return v; };
    WQ qg{}, qu{}, qd{};
    qg.fmt = qu.fmt = qd.fmt = F_Q8_0;
    qg.p[0] = dput(q8codes(GR * E)); qg.p[1] = dput(q8sc(GR * E / 32)); qg.rows = (int) GR;
    qu.p[0] = dput(q8codes(GR * E)); qu.p[1] = dput(q8sc(GR * E / 32)); qu.rows = (int) GR;
    qd.p[0] = dput(q8codes(DR * FF)); qd.p[1] = dput(q8sc(DR * FF / 32)); qd.rows = (int) DR;
    const double qgu_bytes = TOPK * 2.0 * FF * E * (1 + 2.0 / 32) + 2.0 * FF * E * 2, qdn_bytes = TOPK * (double) E * FF * (1 + 2.0 / 32) + (double) E * FF * 2;
    k_ffn_gu_fx<FF><<<ggu, GU_NW_F * 32, 0, st>>>(qg, qu, gs, us, x, ids, actA);
    k_ffn_dn_fx<FF, DN_NW_F, NSLOT><<<E / 16, DN_NW_F * 32, 0, st>>>(qd, ds, actA, ids, wts, mA, gn, pA);
    k_gu2<FF, F_Q8_0, 2><<<ggu, GU_NW_F * 32, 0, st>>>(qg, qu, gs, us, x, ids, actB);
    CK(cudaStreamSynchronize(st)); cmp("Q8_0 gate/up: k_gu2 launch bounds 2", actA, actB, NSLOT * FF);
    k_dn_slots<FF, DN_NW_F, F_Q8_0><<<dim3(E / 16, NSLOT), DN_NW_F * 32, 0, st>>>(qd, ds, actA, ids, outS);
    k_dn_sum<<<E / 16, 32, 0, st>>>(outS, wts, mB, gn, pB); CK(cudaStreamSynchronize(st));
    cmp("Q8_0 down: slots + sum, m", mA, mB, E); cmp("Q8_0 down: slots + sum, partials", pA, pB, (E / 16) * NP);
    time("Q8_0 k_ffn_gu_fx (pipeline)", qgu_bytes, [&](int r) { k_ffn_gu_fx<FF><<<ggu, GU_NW_F * 32, 0, st>>>(qg, qu, gs, us, x, ids + r * TOPK, actA); });
    time("Q8_0 k_gu2 launch bounds 2", qgu_bytes, [&](int r) { k_gu2<FF, F_Q8_0, 2><<<ggu, GU_NW_F * 32, 0, st>>>(qg, qu, gs, us, x, ids + r * TOPK, actB); });
    time("Q8_0 k_gu2 launch bounds 1", qgu_bytes, [&](int r) { k_gu2<FF, F_Q8_0, 1><<<ggu, GU_NW_F * 32, 0, st>>>(qg, qu, gs, us, x, ids + r * TOPK, actB); });
    time("Q8_0 k_ffn_dn_fx (pipeline)", qdn_bytes, [&](int r) { k_ffn_dn_fx<FF, DN_NW_F, NSLOT><<<E / 16, DN_NW_F * 32, 0, st>>>(qd, ds, actA, ids + r * TOPK, wts + r * TOPK, mA, gn, pA); });
    time("Q8_0 k_dn_slots + k_dn_sum", qdn_bytes, [&](int r) {
        k_dn_slots<FF, DN_NW_F, F_Q8_0><<<dim3(E / 16, NSLOT), DN_NW_F * 32, 0, st>>>(qd, ds, actA, ids + r * TOPK, outS);
        k_dn_sum<<<E / 16, 32, 0, st>>>(outS, wts + r * TOPK, mB, gn, pB); });
    // ---- output projection 2560 x 4096 (rotating copies > L2)
    const int NC = 8;
    std::vector<WQ> fo(NC), qo(NC);
    for (int c = 0; c < NC; ++c) {
        fo[c].fmt = F_F8; fo[c].p[0] = dput(codes((size_t) E * GDN_VD)); fo[c].p[1] = dput(scales((size_t) E / 128 * (GDN_VD / 128))); fo[c].rows = E;
        qo[c].fmt = F_Q8_0; qo[c].p[0] = dput(q8codes((size_t) E * GDN_VD)); qo[c].p[1] = dput(q8sc((size_t) E * GDN_VD / 32)); qo[c].rows = E;
    }
    std::vector<float> vv(GDN_VD); for (auto& v : vv) v = nd(rng);
    float* vf = dput(vv);
    for (int f = 0; f < 2; ++f) {
        auto& W = f ? qo : fo;
        const double ob = (double) E * GDN_VD * (f ? 1 + 2.0 / 32 : 1.0);
        k_out_f8<<<E / 16, OUT_NW_F * 32, 0, st>>>(W[0], vf, mA, gn, pA);
        if (f) k_out2<F_Q8_0, 6><<<E / 16, OUT_NW_F * 32, 0, st>>>(W[0], vf, mB, gn, pB); else k_out2<F_F8, 6><<<E / 16, OUT_NW_F * 32, 0, st>>>(W[0], vf, mB, gn, pB);
        CK(cudaStreamSynchronize(st)); cmp(f ? "Q8_0 out: k_out2 lb 6, y" : "F8 out: k_out2 lb 6, y", mA, mB, E); cmp("  partials", pA, pB, (E / 16) * NP);
        time(f ? "Q8_0 k_out_f8 (pipeline)" : "F8 k_out_f8 (pipeline)", ob, [&](int r) { k_out_f8<<<E / 16, OUT_NW_F * 32, 0, st>>>(W[r % NC], vf, mA, gn, pA); });
        if (f) {
            time("Q8_0 k_out2 lb 4", ob, [&](int r) { k_out2<F_Q8_0, 4><<<E / 16, OUT_NW_F * 32, 0, st>>>(W[r % NC], vf, mB, gn, pB); });
            time("Q8_0 k_out2 lb 6", ob, [&](int r) { k_out2<F_Q8_0, 6><<<E / 16, OUT_NW_F * 32, 0, st>>>(W[r % NC], vf, mB, gn, pB); });
            time("Q8_0 k_out2 lb 8", ob, [&](int r) { k_out2<F_Q8_0, 8><<<E / 16, OUT_NW_F * 32, 0, st>>>(W[r % NC], vf, mB, gn, pB); });
        } else {
            time("F8 k_out2 lb 4", ob, [&](int r) { k_out2<F_F8, 4><<<E / 16, OUT_NW_F * 32, 0, st>>>(W[r % NC], vf, mB, gn, pB); });
            time("F8 k_out2 lb 6", ob, [&](int r) { k_out2<F_F8, 6><<<E / 16, OUT_NW_F * 32, 0, st>>>(W[r % NC], vf, mB, gn, pB); });
            time("F8 k_out2 lb 8", ob, [&](int r) { k_out2<F_F8, 8><<<E / 16, OUT_NW_F * 32, 0, st>>>(W[r % NC], vf, mB, gn, pB); });
        }
    }
    return 0;
}

}  // namespace dec
}  // namespace g4

int main(int argc, char** argv) { return g4::dec::run(argc, argv); }
