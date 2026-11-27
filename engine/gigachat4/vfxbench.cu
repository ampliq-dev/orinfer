// vfxbench.cu — FP8 verify-row kernels (g4_vfx.cuh) on synthetic banks of the real shapes: per width R = 1..8, every
// row's MoE output (m, partials) and output projection memcmp'd against R separate decode calls (k_ffn_gu_moe,
// k_ffn_dn_slots, k_ffn_dn_sum, k_out_f8), and time per width against one decode call. No model (~1.3 GB).
// Usage: vfxbench [share]   (share = experts a row takes over from the previous row, default 3)
#include "g4_fx.cuh"
#include "g4_vfx.cuh"

#include <algorithm>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

namespace g4 {
namespace vk {

template <class T> static T* dput(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T))); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> static std::vector<T> dget(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
static uint16_t bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) (u >> 16); }

static int run(int argc, char** argv) {
    const int share = argc > 1 ? atoi(argv[1]) : 3;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto codes = [&](size_t n) { std::vector<uint8_t> v(n); for (auto& c : v) { c = (uint8_t) (rng() & 0xFF); if ((c & 0x7F) == 0x7F) c ^= 1; } return v; };
    auto scales = [&](size_t n) { std::vector<float> v(n); for (auto& s : v) s = std::ldexp(1.f + 0.5f * std::fabs(nd(rng)), -10); return v; };
    auto bfv = [&](size_t n, float sc) { std::vector<uint16_t> v(n); for (auto& x : v) x = bf(sc * nd(rng)); return v; };
    const size_t GR = (size_t) NEXP * FF, DR = (size_t) NEXP * E;
    WQ g{}, u{}, d{}, gs{}, us{}, ds{}, wo{};
    g.fmt = u.fmt = d.fmt = wo.fmt = F_F8; gs.fmt = us.fmt = ds.fmt = F_BF16;
    g.p[0] = dput(codes(GR * E)); g.p[1] = dput(scales(GR / 128 * (E / 128))); g.rows = (int) GR;
    u.p[0] = dput(codes(GR * E)); u.p[1] = dput(scales(GR / 128 * (E / 128))); u.rows = (int) GR;
    d.p[0] = dput(codes(DR * FF)); d.p[1] = dput(scales(DR / 128 * (FF / 128))); d.rows = (int) DR;
    gs.p[0] = dput(bfv((size_t) FF * E, 0.02f)); us.p[0] = dput(bfv((size_t) FF * E, 0.02f)); ds.p[0] = dput(bfv((size_t) E * FF, 0.02f));
    wo.p[0] = dput(codes((size_t) E * GDN_VD)); wo.p[1] = dput(scales((size_t) E / 128 * (GDN_VD / 128))); wo.rows = E;
    const int RM = VR_MAX;
    std::vector<float> xv((size_t) RM * E); for (auto& v : xv) v = nd(rng);
    float* x = dput(xv);
    std::vector<float> vv((size_t) RM * GDN_VD); for (auto& v : vv) v = nd(rng);
    float* vf = dput(vv);
    std::vector<int> idv((size_t) RM * TOPK);
    for (int r = 0; r < RM; ++r) {
        std::vector<int> p(NEXP); for (int i = 0; i < NEXP; ++i) p[i] = i; std::shuffle(p.begin(), p.end(), rng);
        int k = 0;
        if (r > 0) for (; k < share; ++k) idv[(size_t) r * TOPK + k] = idv[(size_t) (r - 1) * TOPK + (k * 3) % TOPK];
        for (int i = 0; k < TOPK; ++i) {
            bool dup = false; for (int q = 0; q < k; ++q) dup |= idv[(size_t) r * TOPK + q] == p[i];
            if (!dup) idv[(size_t) r * TOPK + k++] = p[i];
        }
    }
    int* ids = dput(idv);
    std::vector<float> wv((size_t) RM * TOPK); for (auto& v : wv) v = 0.3f * std::fabs(nd(rng));
    float* wts = dput(wv);
    GNW gn{}; gn.d = E; gn.w = dput(scales(E)); gn.up = dput(bfv(16 * (size_t) E, 0.05f)); gn.down = dput(bfv((size_t) E * 16, 0.3f));
    const int PST = (E / 16) * NP, LDE = VU_MAX * FF, LDS = VU_MAX * E;
    float *actA, *outA, *mA, *pA, *actE, *outV, *mB, *pB, *yA, *yB, *qA, *qB;
    CK(cudaMalloc(&actA, (size_t) RM * NSLOT * FF * 4)); CK(cudaMalloc(&outA, (size_t) RM * NSLOT * E * 4));
    CK(cudaMalloc(&mA, (size_t) RM * E * 4)); CK(cudaMalloc(&pA, (size_t) RM * PST * 4));
    CK(cudaMalloc(&actE, (size_t) RM * LDE * 4)); CK(cudaMalloc(&outV, (size_t) RM * LDS * 4));
    CK(cudaMalloc(&mB, (size_t) RM * E * 4)); CK(cudaMalloc(&pB, (size_t) RM * PST * 4));
    CK(cudaMalloc(&yA, (size_t) RM * E * 4)); CK(cudaMalloc(&yB, (size_t) RM * E * 4));
    CK(cudaMalloc(&qA, (size_t) RM * PST * 4)); CK(cudaMalloc(&qB, (size_t) RM * PST * 4));
    Uni* U; CK(cudaMalloc(&U, 2 * sizeof(Uni)));
    cudaStream_t st; CK(cudaStreamCreate(&st));

    auto dec_moe = [&](int r) {
        k_ffn_gu_moe<F_F8><<<dim3(FF / 16, NSLOT), GU_NW_F * 32, 0, st>>>(g, u, gs, us, x + (size_t) r * E, ids + r * TOPK, actA + (size_t) r * NSLOT * FF);
        k_ffn_dn_slots<F_F8><<<dim3(E / 16, NSLOT), DN_NW_F * 32, 0, st>>>(d, ds, actA + (size_t) r * NSLOT * FF, ids + r * TOPK, outA + (size_t) r * NSLOT * E);
        k_ffn_dn_sum<<<E / 16, 32, 0, st>>>(outA + (size_t) r * NSLOT * E, wts + r * TOPK, mA + (size_t) r * E, gn, pA + (size_t) r * PST);
    };
    auto ver_moe = [&](int R) {
        by_chunks(R, [&](auto c, int t0) { k_union<<<1, 32, 0, st>>>(ids + t0 * TOPK, TOPK, decltype(c)::value, U + t0 / 4); });
        by_chunks(R, [&](auto c, int t0) {
            constexpr int NT = decltype(c)::value;
            k_vgu<NT><<<dim3(FF / 16, TOPK * NT + 1), GU_NW_F * 32, 0, st>>>(g, u, gs, us, x, U + t0 / 4, t0, actE, LDE);
        });
        by_chunks(R, [&](auto c, int t0) {
            constexpr int NT = decltype(c)::value;
            k_vdn<NT><<<dim3(E / 16, TOPK * NT + 1), DN_NW_F * 32, 0, st>>>(d, ds, actE, LDE, U + t0 / 4, t0, outV, LDS);
        });
        k_vdn_sum<<<dim3(E / 16, R), 32, 0, st>>>(outV, LDS, U, wts, mB, gn, pB, PST);
    };
    auto dec_out = [&](int r) { k_out_f8<<<E / 16, OUT_NW_F * 32, 0, st>>>(wo, vf + (size_t) r * GDN_VD, yA + (size_t) r * E, gn, qA + (size_t) r * PST); };
    auto ver_out = [&](int R) {
        by_chunks(R, [&](auto c, int t0) {
            constexpr int NT = decltype(c)::value;
            k_vout<NT><<<E / 16, OUT_NW_F * 32, 0, st>>>(wo, vf, yB, gn, qB, PST, t0);
        });
    };
    auto time = [&](auto launch) {
        constexpr int REP = 16;
        for (int i = 0; i < 2; ++i) launch();
        CK(cudaStreamSynchronize(st));
        cudaGraph_t gr; cudaGraphExec_t ex;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < REP; ++i) launch();
        CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        std::vector<float> ms;
        for (int k = 0; k < 7; ++k) {
            CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(ex, st)); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
            float t; CK(cudaEventElapsedTime(&t, e0, e1)); ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(gr));
        return 1000.0 * ms[3] / REP;
    };
    auto ndiff = [&](const float* a, const float* b, size_t n) {
        auto ha = dget(a, n), hb = dget(b, n);
        long k = 0; for (size_t i = 0; i < n; ++i) k += memcmp(&ha[i], &hb[i], 4) != 0;
        return k;
    };
    // BF16 head (VOCAB x E)
    std::vector<uint16_t> hv((size_t) VOCAB * E); for (auto& v : hv) v = bf(0.02f * nd(rng));
    const uint16_t* hw = dput(hv);
    float *hA, *hB; CK(cudaMalloc(&hA, (size_t) RM * VOCAB * 4)); CK(cudaMalloc(&hB, (size_t) RM * VOCAB * 4));
    auto dec_head = [&](int r) { k_head_bf<<<VOCAB / 16, HD_NW_F * 32, 0, st>>>(hw, x + (size_t) r * E, hA + (size_t) r * VOCAB); };
    auto ver_head = [&](int R) { by_chunks(R, [&](auto c, int t0) { k_vhead<decltype(c)::value><<<VOCAB / 16, HD_NW_F * 32, 0, st>>>(hw, x, t0, hB); }); };
    const double t_moe1 = time([&] { dec_moe(0); }), t_out1 = time([&] { dec_out(0); });
    const double t_head1 = time([&] { dec_head(0); });
    printf("decode: MoE (gu + dn + sum) %.1f us, output projection %.1f us, BF16 head %.1f us; share %d\n", t_moe1, t_out1, t_head1, share);
    long bad = 0;
    for (int R = 1; R <= RM; ++R) {
        for (int r = 0; r < R; ++r) { dec_moe(r); dec_out(r); dec_head(r); }
        ver_moe(R); ver_out(R); ver_head(R);
        CK(cudaStreamSynchronize(st));
        const long b = ndiff(mA, mB, (size_t) R * E) + ndiff(pA, pB, (size_t) R * PST) + ndiff(yA, yB, (size_t) R * E) + ndiff(qA, qB, (size_t) R * PST) + ndiff(hA, hB, (size_t) R * VOCAB);
        bad += b;
        int nu = 0, nu2 = 0; CK(cudaMemcpy(&nu, U, 4, cudaMemcpyDeviceToHost)); if (R > 4) { CK(cudaMemcpy(&nu2, U + 1, 4, cudaMemcpyDeviceToHost)); nu += nu2; }
        const double tm = time([&] { ver_moe(R); }), to = time([&] { ver_out(R); }), th = time([&] { ver_head(R); });
        printf("R=%d: union %2d; MoE %7.1f us = %.2fx, out %6.1f us = %.2fx, head %7.1f us = %.2fx; %ld differ\n", R, nu, tm, tm / t_moe1, to, to / t_out1, th, th / t_head1, b);
    }
    printf("RESULT: %s\n", bad ? "MISMATCH" : "bit-identical to decode");
    return bad != 0;
}

}  // namespace vk
}  // namespace g4

int main(int argc, char** argv) { return g4::vk::run(argc, argv); }
