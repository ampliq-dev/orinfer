// g4test.cu — unit tests of the GigaChat4 decode kernels outside the attention blocks, against the FP64
// reference's per-sub-block dumps (every stage takes its input from the dump, so each kernel is checked alone).
// Loads only the requested layers (+ embedding/head with --globals): a few hundred MB.
//
//   g4test layer --il N [--il2 M ...] --ref DIR [--T n]   embedding (layer 0), norms, projections, output
//                                                          projection + post-norm, router, FFN, residual
//   g4test head --ref DIR [--T n]                          output norm + head + argmax
#include "g4_kernels.cuh"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace g4 {
using namespace dec;

static std::string REF;
static int T = 0;

static std::vector<double> rd(const std::string& name, int il, size_t dim, bool must = true) {
    const std::string p = REF + "/" + name + (il >= 0 ? "-" + std::to_string(il) : "") + ".f64";
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { if (must) { fprintf(stderr, "missing %s\n", p.c_str()); exit(1); } return {}; }
    fseek(f, 0, SEEK_END); const size_t n = ftell(f) / 8; fseek(f, 0, SEEK_SET);
    std::vector<double> v(n);
    if (fread(v.data(), 8, n, f) != n) exit(1);
    fclose(f);
    if (n % dim) { fprintf(stderr, "%s: %zu values not a multiple of %zu\n", p.c_str(), n, dim); exit(1); }
    return v;
}
static std::vector<int> rdi(const std::string& name, int il) {
    const std::string p = REF + "/" + name + "-" + std::to_string(il) + ".i32";
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "missing %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); const size_t n = ftell(f) / 4; fseek(f, 0, SEEK_SET);
    std::vector<int> v(n);
    if (fread(v.data(), 4, n, f) != n) exit(1);
    fclose(f);
    return v;
}

// relative RMS error accumulated over tokens
struct Err {
    const char* name; double se = 0, sr = 0, mx = 0;
    void add(const float* a, const double* r, size_t n) {
        for (size_t i = 0; i < n; ++i) { const double d = a[i] - r[i]; se += d * d; sr += r[i] * r[i]; mx = std::max(mx, std::fabs(d)); }
    }
    double rel() const { return std::sqrt(se / std::max(sr, 1e-300)); }
    void print() const { printf("  %-34s rel RMS %.3e   max abs %.3e\n", name, rel(), mx); }
};

template <class T_> static T_* dalloc(size_t n) { T_* p; CK(cudaMalloc(&p, n * sizeof(T_))); CK(cudaMemset(p, 0, n * sizeof(T_))); return p; }
static void up(float* d, const double* h, size_t n) { std::vector<float> f(h, h + n); CK(cudaMemcpy(d, f.data(), n * 4, cudaMemcpyHostToDevice)); }
static std::vector<float> down(const float* d, size_t n) { std::vector<float> f(n); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(f.data(), d, n * 4, cudaMemcpyDeviceToHost)); return f; }

// q8_1 of a K-vector (K multiple of 128)
__global__ void k_quant(const float* x, int K, int8_t* act) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    q8_group(act, K, i / 32, x[i]);
}
// partials of GatedNorm g over a 2560-vector, GN_B blocks
__global__ void __launch_bounds__(GN_T) k_parts(const float* x, GNW g, float* parts) {
    const int i = blockIdx.x * GN_T + threadIdx.x;
    float p[NP];
    elem_parts(g, i, x[i], p);
    block_parts(p, parts + blockIdx.x * NP);
}

struct Bufs {
    Scr s{};
    float* in;
    Bufs() {
        s.pos = dalloc<int>(1); s.tok = dalloc<int>(1); s.pred = dalloc<int>(1);
        s.x = dalloc<float>(E); s.partA = dalloc<float>(MAX_PARTS * NP); s.partB = dalloc<float>(MAX_PARTS * NP);
        s.actE = dalloc<int8_t>(ACT_E); s.xnf = dalloc<float>(E); s.proj = dalloc<float>(GDN_PROJ);
        s.actV = dalloc<int8_t>(ACT_V); s.vf = dalloc<float>(GDN_VD); s.m = dalloc<float>(E);
        s.probs = dalloc<float>(NEXP); s.logit_r = dalloc<float>(NEXP); s.ids = dalloc<int>(TOPK); s.wts = dalloc<float>(TOPK);
        s.ticket = dalloc<int>(4); s.actD = dalloc<int8_t>(std::max(NSLOT * ACT_D, ACT_D0)); s.hout = dalloc<float>(E);
        s.logits = dalloc<float>(VOCAB); s.bmax = dalloc<float>(AM_BLOCKS); s.bidx = dalloc<int>(AM_BLOCKS);
        in = dalloc<float>(GDN_PROJ);
    }
};

// PRE GatedNorm of x (device) -> yf, using producer partials from k_parts
static void pre_norm(Bufs& b, const float* x, const GNW& g, float* yf) {
    k_parts<<<GN_B, GN_T>>>(x, g, b.s.partA);
    GnFin a{}; a.src = x; a.parts = b.s.partA; a.nparts = GN_B; a.g = g; a.act = b.s.actE; a.yf = yf;
    k_gn_fin<false><<<GN_B, GN_T>>>(a);
    CK(cudaGetLastError());
}

template <int K, class Fn>
static void with_fmt(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q4_K) fn(mv::FQ4K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q6_K) fn(mv::FQ6K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "format\n"); exit(1); }
}

// host FP64 GatedNorm with the arena's weights (checks layout vs the kernel)
static std::vector<double> host_gn(const GNW& g, const double* x) {
    const int d = g.d;
    std::vector<float> w(d); std::vector<uint16_t> up(16 * d), dn(16 * d);
    CK(cudaMemcpy(w.data(), g.w, d * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(up.data(), g.up, 16 * d * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dn.data(), g.down, 16 * d * 2, cudaMemcpyDeviceToHost));
    auto bf = [](uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return (double) f; };
    double ss = 0; for (int i = 0; i < d; ++i) ss += x[i] * x[i];
    const double rs = 1.0 / std::sqrt(ss / d + 1e-6);
    std::vector<double> y(d), u(16, 0.0), out(d);
    for (int i = 0; i < d; ++i) y[i] = x[i] * rs * w[i];
    for (int r = 0; r < 16; ++r) { double a = 0; for (int i = 0; i < d; ++i) a += bf(up[r * d + i]) * y[i]; u[r] = a / (1 + std::exp(-a)); }
    for (int i = 0; i < d; ++i) { double a = 0; for (int r = 0; r < 16; ++r) a += bf(dn[i * 16 + r]) * u[r]; out[i] = 2 * y[i] / (1 + std::exp(-a)); }
    return out;
}

static void test_layer(const Model& m, int il, Bufs& b) {
    const Layer& L = m.L[il];
    {
        auto li = rd("l_in", il, E), an = rd("attn_norm", il, E);
        auto h = host_gn(L.attn_norm, li.data());
        Err e{"host FP64 GatedNorm (arena weights)"}; std::vector<float> hf(h.begin(), h.end()); e.add(hf.data(), an.data(), E); e.print();
    }
    printf("layer %d (%s, %s), T = %d\n", il, L.mla ? "MLA" : "GDN", L.dense ? "dense FFN" : "MoE", T);
    auto l_in = rd("l_in", il, E), attn_norm = rd("attn_norm", il, E), attn_out = rd("attn_out", il, E);
    auto attn_res = rd("attn_residual", il, E), ffn_norm = rd("ffn_norm", il, E), ffn_out = rd("ffn_out", il, E);
    auto attn_post = rd("attn_post_norm", il, E), ffn_post = rd("ffn_post_norm", il, E), l_out = rd("l_out", il, E);
    std::vector<double> blk = rd(L.mla ? "mla_gated" : "lin_gated", il, GDN_VD);
    Err e_emb{"embedding (vs embd)"}, e_an{"attn_norm GatedNorm"}, e_p0{L.mla ? "proj q_a" : "proj qkv"}, e_p1{L.mla ? "proj kv_a" : "proj z"},
        e_p2{L.mla ? "proj gate" : "proj beta (sigmoid)"}, e_p3{L.mla ? "proj idx_k" : "proj alpha"}, e_p4{"proj idx_w (scaled)"},
        e_ao{"attn_out (out proj)"}, e_aof{"attn_out, f32 activation"}, e_aof2{"attn_out, f32 streaming (16 rows)"}, e_aox{"attn_out, int16 x (64 rows)"}, e_apn{"attn_post_norm"}, e_ar{"attn_residual"}, e_fn{"ffn_norm (pre finish after post)"},
        e_rl{"router logits"}, e_tw{"topk weights (forced = ref ids)"}, e_fo{"ffn_out (experts + shared)"}, e_fpn{"ffn_post_norm"},
        e_lo{"l_out"}, e_fo_free{"ffn_out with own routing"};
    int topk_eq = 0, topk_rows = 0;
    std::vector<double> proj_ref[5];
    if (!L.mla) {
        proj_ref[0] = rd("lin_qkv", il, GDN_QKV); proj_ref[1] = rd("lin_z", il, GDN_VD);
        proj_ref[2] = rd("lin_beta", il, GDN_NV); proj_ref[3] = rd("lin_alpha", il, GDN_NV, false);
    } else {
        proj_ref[0] = rd("mla_q_a", il, MLA_QR, false); proj_ref[1] = rd("mla_kv_a", il, MLA_KV, false);
        proj_ref[2] = rd("mla_gate", il, GDN_VD); proj_ref[3] = rd("idx_k_raw", il, IDX_D, false); proj_ref[4] = rd("idx_w", il, IDX_H);
    }
    std::vector<double> emb = il == 0 ? rd("embd", -1, E) : std::vector<double>();
    std::vector<double> rlog, tw; std::vector<int> topk;
    if (!L.dense) { rlog = rd("router_logits", il, NEXP); tw = rd("topk_w", il, TOPK); topk = rdi("topk", il); }
    std::vector<int> toks;
    if (il == 0) {
        FILE* f = fopen((REF + "/tokens.i32").c_str(), "rb");
        if (f) { toks.resize(T); if (fread(toks.data(), 4, T, f) != (size_t) T) toks.clear(); fclose(f); }
    }
    for (int t = 0; t < T; ++t) {
        const double* x = &l_in[(size_t) t * E];
        // embedding
        if (il == 0 && !toks.empty() && m.tok_embd.p[0]) {
            CK(cudaMemcpy(b.s.tok, &toks[t], 4, cudaMemcpyHostToDevice));
            k_embed<<<GN_B, GN_T>>>(b.s, m.tok_embd, L.attn_norm);
            e_emb.add(down(b.s.x, E).data(), &emb[(size_t) t * E], E);
        }
        // attn_norm
        up(b.in, x, E);
        pre_norm(b, b.in, L.attn_norm, b.s.xnf);
        e_an.add(down(b.s.xnf, E).data(), &attn_norm[(size_t) t * E], E);
        // projection from the reference attn_norm
        up(b.in, &attn_norm[(size_t) t * E], E);
        k_quant<<<E / 128, 128>>>(b.in, E, b.s.actE);
        SegP P{}; P.nseg = L.nproj; P.a = b.s.actE; P.y = b.s.proj;
        int nb = 0;
        for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
        P.blk0[L.nproj] = nb;
        k_mv_seg<<<nb, SEG_NW * 32>>>(P);
        auto pr = down(b.s.proj, L.proj_rows);
        if (!L.mla) {
            e_p0.add(&pr[GDN_P_QKV], &proj_ref[0][(size_t) t * GDN_QKV], GDN_QKV);
            e_p1.add(&pr[GDN_P_Z], &proj_ref[1][(size_t) t * GDN_VD], GDN_VD);
            float bs[GDN_NV]; for (int h = 0; h < GDN_NV; ++h) bs[h] = 1.f / (1.f + std::exp(-pr[GDN_P_BETA + h]));
            e_p2.add(bs, &proj_ref[2][(size_t) t * GDN_NV], GDN_NV);
            if (!proj_ref[3].empty()) e_p3.add(&pr[GDN_P_ALPHA], &proj_ref[3][(size_t) t * GDN_NV], GDN_NV);
        } else {
            if (!proj_ref[0].empty()) e_p0.add(&pr[MLA_P_QA], &proj_ref[0][(size_t) t * MLA_QR], MLA_QR);
            if (!proj_ref[1].empty()) e_p1.add(&pr[MLA_P_KVA], &proj_ref[1][(size_t) t * MLA_KV], MLA_KV);
            e_p2.add(&pr[MLA_P_GATE], &proj_ref[2][(size_t) t * GDN_VD], GDN_VD);
            if (!proj_ref[3].empty()) e_p3.add(&pr[MLA_P_IK], &proj_ref[3][(size_t) t * IDX_D], IDX_D);
            float iw[IDX_H]; for (int j = 0; j < IDX_H; ++j) iw[j] = pr[MLA_P_IW + j] / std::sqrt((float) (IDX_H * IDX_D));
            e_p4.add(iw, &proj_ref[4][(size_t) t * IDX_H], IDX_H);
        }
        // output projection + partials, post-norm with residual, ffn pre-norm
        up(b.in, &blk[(size_t) t * GDN_VD], GDN_VD);
        k_quant<<<GDN_VD / 128, 128>>>(b.in, GDN_VD, b.s.actV);
        auto fo = mv::FQ4K<GDN_VD>::mk(L.out.p[0], L.out.p[1], 0, 0);
        k_mv_part<mv::FQ4K<GDN_VD>, GDN_VD, 8><<<E / 8, 256>>>(fo, b.s.actV, b.s.m, L.post_attn_norm, b.s.partB);
        e_ao.add(down(b.s.m, E).data(), &attn_out[(size_t) t * E], E);
        k_mv_part_q4kf<GDN_VD, 8><<<E / 8, 256>>>(L.out, b.in, b.s.m, L.post_attn_norm, b.s.partB);
        e_aof.add(down(b.s.m, E).data(), &attn_out[(size_t) t * E], E);
        k_mv_part_q4kf2<GDN_VD, 16, 0><<<E / 16, 256>>>(L.out, b.in, b.s.m, L.post_attn_norm, b.s.partB);
        e_aof2.add(down(b.s.m, E).data(), &attn_out[(size_t) t * E], E);
        k_mv_part_q4kf2<GDN_VD, 64, 1><<<E / 64, 256>>>(L.out, b.in, b.s.m, L.post_attn_norm, b.s.partB);
        e_aox.add(down(b.s.m, E).data(), &attn_out[(size_t) t * E], E);
        // post-norm on the reference attn_out (isolates the norm from the projection)
        up(b.s.m, &attn_out[(size_t) t * E], E);
        k_parts<<<GN_B, GN_T>>>(b.s.m, L.post_attn_norm, b.s.partB);
        up(b.s.x, x, E);
        float* ypost = b.in;
        {
            GnFin a{}; a.src = b.s.m; a.parts = b.s.partB; a.nparts = GN_B; a.g = L.post_attn_norm; a.x = b.s.x; a.next = L.ffn_norm;
            a.parts_out = b.s.partA; a.yout = ypost;
            k_gn_fin<true><<<GN_B, GN_T>>>(a);
        }
        e_apn.add(down(ypost, E).data(), &attn_post[(size_t) t * E], E);
        e_ar.add(down(b.s.x, E).data(), &attn_res[(size_t) t * E], E);
        {
            GnFin a{}; a.src = b.s.x; a.parts = b.s.partA; a.nparts = GN_B; a.g = L.ffn_norm; a.act = b.s.actE; a.yf = b.s.xnf;
            k_gn_fin<false><<<GN_B, GN_T>>>(a);
        }
        e_fn.add(down(b.s.xnf, E).data(), &ffn_norm[(size_t) t * E], E);
        // FFN from the reference ffn_norm
        up(b.s.xnf, &ffn_norm[(size_t) t * E], E);
        k_quant<<<E / 128, 128>>>(b.s.xnf, E, b.s.actE);
        int nparts = 0;
        for (int pass = 0; pass < (L.dense ? 1 : 2); ++pass) {  // MoE: pass 0 forced = reference ids, pass 1 own routing
            if (L.dense) {
                auto g = mv::FQ4K<E>::mk(L.gate.p[0], L.gate.p[1], 0, 0), u = mv::FQ4K<E>::mk(L.up.p[0], L.up.p[1], 0, 0);
                k_ffn_gu<mv::FQ4K<E>, FF0><<<dim3(FF0 / 32, 1), GU_NW * 32>>>(g, u, g, u, b.s.actE, nullptr, b.s.actD);
                with_fmt<FF0>(L.down, [&](auto d) {
                    using F = decltype(d);
                    nparts = E / (8 * mv::rpw_for(F::CPR));
                    k_ffn_dn<F, FF0, 1, 8><<<nparts, 256>>>(d, d, b.s.actD, nullptr, nullptr, b.s.m, L.post_ffw_norm, b.s.partB);
                });
            } else {
                Scr s2 = b.s;
                if (pass == 0) {
                    std::vector<int> f((size_t) 1 * NL * TOPK, 0);
                    for (int k = 0; k < TOPK; ++k) f[il * TOPK + k] = topk[(size_t) t * TOPK + k];
                    static int* df = nullptr; if (!df) df = dalloc<int>(NL * TOPK);
                    CK(cudaMemcpy(df, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
                    s2.forced = df;  // pos = 0 -> row 0
                } else s2.forced = nullptr;
                k_router<<<RT_BLOCKS, RT_NW * 32>>>(s2, L.router, L.exp_b, il);
                if (pass == 0) {
                    e_rl.add(down(b.s.logit_r, NEXP).data(), &rlog[(size_t) t * NEXP], NEXP);
                    e_tw.add(down(b.s.wts, TOPK).data(), &tw[(size_t) t * TOPK], TOPK);
                } else {
                    int ids[TOPK]; CK(cudaMemcpy(ids, b.s.ids, sizeof ids, cudaMemcpyDeviceToHost));
                    bool eq = true; for (int k = 0; k < TOPK; ++k) eq &= ids[k] == topk[(size_t) t * TOPK + k];
                    topk_eq += eq; ++topk_rows;
                }
                auto g = mv::FQ4K<E>::mk(L.gate.p[0], L.gate.p[1], 0, 0), u = mv::FQ4K<E>::mk(L.up.p[0], L.up.p[1], 0, 0);
                auto gs = mv::FQ4K<E>::mk(L.sh_gate.p[0], L.sh_gate.p[1], 0, 0), us = mv::FQ4K<E>::mk(L.sh_up.p[0], L.sh_up.p[1], 0, 0);
                k_ffn_gu<mv::FQ4K<E>, FF><<<dim3(FF / 32, NSLOT), GU_NW * 32>>>(g, u, gs, us, b.s.actE, b.s.ids, b.s.actD);
                const WQ& ds = L.sh_down;
                with_fmt<FF>(L.down, [&](auto d) {
                    using F = decltype(d);
                    nparts = E / (8 * mv::rpw_for(F::CPR));
                    const F dsh = F::mk(ds.p[0], ds.p[1], ds.p[2], ds.p[3]);
                    k_ffn_dn<F, FF, NSLOT, 8><<<nparts, 256>>>(d, dsh, b.s.actD, b.s.ids, b.s.wts, b.s.m, L.post_ffw_norm, b.s.partB);
                });
            }
            CK(cudaGetLastError());
            if (pass == 1) { e_fo_free.add(down(b.s.m, E).data(), &ffn_out[(size_t) t * E], E); continue; }
            e_fo.add(down(b.s.m, E).data(), &ffn_out[(size_t) t * E], E);
        }
        // post_ffw_norm on the reference ffn_out, residual from the reference attn_residual
        up(b.s.m, &ffn_out[(size_t) t * E], E);
        k_parts<<<GN_B, GN_T>>>(b.s.m, L.post_ffw_norm, b.s.partB);
        up(b.s.x, &attn_res[(size_t) t * E], E);
        {
            GnFin a{}; a.src = b.s.m; a.parts = b.s.partB; a.nparts = GN_B; a.g = L.post_ffw_norm; a.x = b.s.x; a.next = L.ffn_norm;
            a.parts_out = b.s.partA; a.yout = ypost;
            k_gn_fin<true><<<GN_B, GN_T>>>(a);
        }
        e_fpn.add(down(ypost, E).data(), &ffn_post[(size_t) t * E], E);
        e_lo.add(down(b.s.x, E).data(), &l_out[(size_t) t * E], E);
    }
    if (il == 0 && e_emb.sr > 0) e_emb.print();
    e_an.print(); e_p0.print(); e_p1.print(); e_p2.print(); e_p3.print(); if (L.mla) e_p4.print();
    e_ao.print(); e_aof.print(); e_aof2.print(); e_aox.print(); e_apn.print(); e_ar.print(); e_fn.print();
    if (!L.dense) { e_rl.print(); e_tw.print(); }
    e_fo.print();
    if (!L.dense) { e_fo_free.print(); printf("  %-34s %d / %d tokens\n", "own top-8 == reference top-8", topk_eq, topk_rows); }
    e_fpn.print(); e_lo.print();
}

static void test_head(const Model& m, Bufs& b) {
    auto l_out = rd("l_out", NL - 1, E), rn = rd("result_norm", -1, E);
    const std::string lp = REF + "/logits.f32";
    std::vector<float> lref((size_t) T * VOCAB);
    FILE* f = fopen(lp.c_str(), "rb");
    if (!f || fread(lref.data(), 4, lref.size(), f) != lref.size()) { fprintf(stderr, "missing %s\n", lp.c_str()); exit(1); }
    fclose(f);
    Err e_rn{"result_norm (output GatedNorm)"}, e_lg{"logits (soft-capped)"};
    int top1 = 0; double kld = 0;
    for (int t = 0; t < T; ++t) {
        up(b.in, &l_out[(size_t) t * E], E);
        pre_norm(b, b.in, m.out_norm, b.s.hout);
        e_rn.add(down(b.s.hout, E).data(), &rn[(size_t) t * E], E);
        up(b.in, &rn[(size_t) t * E], E);
        k_quant<<<E / 128, 128>>>(b.in, E, b.s.actE);
        auto fh = mv::FQ6K<E>::mk(m.head.p[0], m.head.p[1], m.head.p[2], m.head.p[3]);
        const int rpb = HEAD_NW * mv::rpw_for(E / 32);
        k_head<mv::FQ6K<E>><<<(VOCAB + rpb - 1) / rpb, HEAD_NW * 32>>>(fh, b.s.actE, b.s.logits);
        k_argmax<<<AM_BLOCKS, 256>>>(b.s, 0, 0);
        auto lg = down(b.s.logits, VOCAB);
        std::vector<double> r(lref.begin() + (size_t) t * VOCAB, lref.begin() + (size_t) (t + 1) * VOCAB);
        e_lg.add(lg.data(), r.data(), VOCAB);
        int pred; CK(cudaMemcpy(&pred, b.s.pred, 4, cudaMemcpyDeviceToHost));
        int am = 0; for (int i = 1; i < VOCAB; ++i) if (r[i] > r[am]) am = i;
        top1 += pred == am;
        double mr = -1e30, me = -1e30; for (int i = 0; i < VOCAB; ++i) { mr = std::max(mr, r[i]); me = std::max(me, (double) lg[i]); }
        double zr = 0, ze = 0; for (int i = 0; i < VOCAB; ++i) { zr += std::exp(r[i] - mr); ze += std::exp(lg[i] - me); }
        double k = 0;
        for (int i = 0; i < VOCAB; ++i) { const double pr = std::exp(r[i] - mr) / zr; if (pr > 0) k += pr * ((r[i] - mr - std::log(zr)) - (lg[i] - me - std::log(ze))); }
        kld += k;
    }
    printf("head, T = %d\n", T);
    e_rn.print(); e_lg.print();
    printf("  top-1 agreement %d / %d, mean KLD(ref || engine) %.3e\n", top1, T, kld / T);
}

int test_main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g4test {layer|head} --ref DIR [--il N ...] [--T n] [--model M]\n"); return 1; }
    std::string cmd = argv[1], model = "/data/models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf";
    std::vector<int> layers;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ref") REF = argv[++i];
        else if (a == "--il") layers.push_back(atoi(argv[++i]));
        else if (a == "--T") T = atoi(argv[++i]);
        else if (a == "--model") model = argv[++i];
    }
    if (T == 0) { auto v = rd("l_in", 0, E); T = (int) (v.size() / E); }
    uint64_t mask = 0;
    for (int il : layers) mask |= 1ull << il;
    const bool globals = cmd == "head" || (std::find(layers.begin(), layers.end(), 0) != layers.end());
    Model m;
    load_model(model.c_str(), m, mask, globals);
    Bufs b;
    if (cmd == "deq") {  // hashes of the loaded tensors + the first 4 rows of each Q5_0 tensor as raw planes
        for (auto& r : m.recs) {
            printf("%s %016llx\n", r.name.c_str(), (unsigned long long) deq_hash(r));
            if (r.store == 0 && r.w.fmt == F_Q5_0) {
                std::vector<uint8_t> qs(4 * r.K / 2); std::vector<uint32_t> qh(4 * r.K / 32); std::vector<uint16_t> d(4 * r.K / 32);
                CK(cudaMemcpy(qs.data(), r.w.p[0], qs.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(qh.data(), r.w.p[1], qh.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(d.data(), r.w.p[2], d.size() * 2, cudaMemcpyDeviceToHost));
                printf("  block0: d %04x qh %08x qs", d[0], qh[0]); for (int j = 0; j < 16; ++j) printf(" %02x", qs[j]); printf("\n");
                std::vector<float> row(r.K); deq_row(r, 0, row.data());
                printf("  row0:"); for (int j = 0; j < 32; ++j) printf(" %.6g", row[j]); printf("\n");
            }
        }
    }
    if (cmd == "layer") for (int il : layers) test_layer(m, il, b);
    else if (cmd == "head") test_head(m, b);
    return 0;
}

}  // namespace g4

int main(int argc, char** argv) { return g4::test_main(argc, argv); }
