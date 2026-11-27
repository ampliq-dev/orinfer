// orntest.cu — unit tests of the Ornith-1.5 decode kernels against the FP64 reference's per-sub-block dumps
// (tools/ref/ornith_ref.py --dump all, branch ornith). Every stage takes its input from the dump, so each kernel is
// checked alone. Loads only the requested layers (+ embedding/head with layer 0 / `head`): a few hundred MB.
// Adapted from engine/gigachat4/g4test.cu.
//
//   orntest layer --il N [--il M ...] --ref DIR [--T n] [--tokens F.i32]   embedding (layer 0, needs --tokens), norms,
//                                                       projections, the mixer (GDN or attention, fed the reference
//                                                       projection token by token), output projection + residual,
//                                                       router, FFN, residual
//   orntest head --ref DIR [--T n]                      output norm + head + argmax
#include "orn_kernels.cuh"
#include "gdn.cuh"
#include "attn.cuh"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace orn {
using namespace dec;

static std::string REF, TOKS;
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
static std::vector<int> rdi(const std::string& p) {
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
    void print() const { if (sr > 0) printf("  %-40s rel RMS %.3e   max abs %.3e\n", name, rel(), mx); }
};

template <class T_> static T_* dalloc(size_t n) { T_* p; CK(cudaMalloc(&p, n * sizeof(T_))); CK(cudaMemset(p, 0, n * sizeof(T_))); return p; }
static void up(float* d, const double* h, size_t n) { std::vector<float> f(h, h + n); CK(cudaMemcpy(d, f.data(), n * 4, cudaMemcpyHostToDevice)); }
static std::vector<float> down(const float* d, size_t n) { std::vector<float> f(n); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(f.data(), d, n * 4, cudaMemcpyDeviceToHost)); return f; }

// q8_1 of a K-vector (K multiple of 128)
__global__ void k_quant(const float* x, int K, int8_t* act) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    q8_group(act, K, i / 32, x[i]);
}
// partials of x^2 over a 2048-vector, N_B blocks
__global__ void __launch_bounds__(NT_N) k_parts(const float* x, float* parts) {
    const int i = blockIdx.x * NT_N + threadIdx.x;
    const float p = block_sum<NT_N / 32>(x[i] * x[i]);
    if (threadIdx.x == 0) parts[blockIdx.x] = p;
}

struct Bufs {
    Scr s{};
    float* in;
    GdnState g;
    AttState a;
    void* att_scr;
    Bufs() {
        s.pos = dalloc<int>(1); s.rpos = dalloc<int>(1); s.tok = dalloc<int>(1); s.pred = dalloc<int>(1);
        s.x = dalloc<float>(E); s.partA = dalloc<float>(MAX_PARTS); s.partB = dalloc<float>(MAX_PARTS);
        s.actE = dalloc<int8_t>(ACT_E); s.xnf = dalloc<float>(E); s.proj = dalloc<float>(PROJ_MAX);
        s.actV = dalloc<int8_t>(ACT_V); s.vf = dalloc<float>(GDN_VD); s.m = dalloc<float>(E);
        s.logit_r = dalloc<float>(NEXP + 1); s.ids = dalloc<int>(TOPK); s.wts = dalloc<float>(NSLOT);
        s.ticket = dalloc<int>(4); s.actD = dalloc<int8_t>(NSLOT * ACT_D); s.hout = dalloc<float>(E);
        s.logits = dalloc<float>(VOCAB); s.bmax = dalloc<float>(AM_BLOCKS); s.bidx = dalloc<int>(AM_BLOCKS);
        in = dalloc<float>(PROJ_MAX);
        g.S = dalloc<float>(GDN_S_BYTES / 4); g.conv = dalloc<float>(GDN_CONV_BYTES / 4);
        a.k = dalloc<half>((size_t) 4096 * ATT_KV * ATT_D); a.v = dalloc<half>((size_t) 4096 * ATT_KV * ATT_D); a.max_ctx = 4096;
        att_scr = dalloc<uint8_t>(attn_scratch_bytes());
    }
};

static void norm_of(Bufs& b, const float* x, const float* w, float* yf) {
    k_parts<<<N_B, NT_N>>>(x, b.s.partA);
    k_norm<<<N_B, NT_N>>>(x, b.s.partA, N_B, w, b.s.actE, yf);
    CK(cudaGetLastError());
}

template <int K, class Fn>
static void with_fmt(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q4_K) fn(mv::FQ4K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q6_K) fn(mv::FQ6K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "format\n"); exit(1); }
}

static void test_layer(const Model& m, int il, Bufs& b) {
    const Layer& L = m.L[il];
    printf("layer %d (%s), T = %d\n", il, L.attn ? "attention" : "GDN", T);
    auto l_in = rd("l_in", il, E), attn_norm = rd("attn_norm", il, E), attn_out = rd("attn_out", il, E);
    auto attn_res = rd("attn_residual", il, E), ffn_norm = rd("ffn_norm", il, E), ffn_out = rd("ffn_out", il, E);
    auto l_out = rd("l_out", il, E);
    auto blk = rd(L.attn ? "att_gated" : "lin_gated", il, GDN_VD);
    auto rlog = rd("router_logits", il, NEXP), tw = rd("topk_w", il, TOPK), shg = rd("moe_shared_gate", il, 1);
    auto topk = rdi(REF + "/topk-" + std::to_string(il) + ".i32");
    Err e_emb{"embedding (vs embd)"}, e_an{"attn_norm"}, e_p[4] = {{L.attn ? "proj q" : "proj qkv"}, {L.attn ? "proj gate" : "proj z"},
        {L.attn ? "proj k" : "proj beta (sigmoid)"}, {L.attn ? "proj v" : "proj alpha"}},
        e_blk{L.attn ? "attention block (att_gated, f32 out)" : "GDN block (lin_gated, f32 out)"}, e_ao{"attn_out (out proj, q8_1 act)"},
        e_aof{"attn_out, f32 activation"}, e_aof2{"attn_out, f32 activation (k_mv_res_f32)"}, e_ar2{"attn_residual (k_mv_res_f32)"}, e_ar{"attn_residual"}, e_fn{"ffn_norm"}, e_rl{"router logits"},
        e_tw{"topk weights (forced = ref ids)"}, e_sg{"shared-expert gate sigmoid"}, e_fo{"ffn_out (experts + shared, forced)"},
        e_lo{"l_out (forced)"}, e_fo_free{"ffn_out with own routing"};
    int topk_eq = 0;
    std::vector<double> pr[4];
    if (!L.attn) {
        pr[0] = rd("lin_qkv", il, GDN_QKV); pr[1] = rd("lin_z", il, GDN_VD); pr[2] = rd("lin_beta", il, GDN_NV); pr[3] = rd("lin_alpha", il, GDN_NV);
    } else {
        pr[0] = rd("att_q_raw", il, ATT_H * ATT_D); pr[1] = rd("att_gate", il, ATT_OD); pr[2] = rd("att_k_raw", il, ATT_KV * ATT_D);
        pr[3] = rd("att_v", il, ATT_KV * ATT_D);
    }
    std::vector<double> emb;
    std::vector<int> toks;
    if (il == 0 && !TOKS.empty() && m.tok_embd.p[0]) { emb = rd("embd", -1, E); toks = rdi(TOKS); }
    // mixer state from zero
    CK(cudaMemset(b.g.S, 0, GDN_S_BYTES)); CK(cudaMemset(b.g.conv, 0, GDN_CONV_BYTES));
    for (int t = 0; t < T; ++t) {
        const double* x = &l_in[(size_t) t * E];
        if (!toks.empty()) {
            CK(cudaMemcpy(b.s.tok, &toks[t], 4, cudaMemcpyHostToDevice));
            k_embed<<<N_B, NT_N>>>(b.s, m.tok_embd);
            e_emb.add(down(b.s.x, E).data(), &emb[(size_t) t * E], E);
        }
        // attn_norm
        up(b.in, x, E);
        norm_of(b, b.in, L.attn_norm, b.s.xnf);
        e_an.add(down(b.s.xnf, E).data(), &attn_norm[(size_t) t * E], E);
        // projection from the reference attn_norm
        up(b.in, &attn_norm[(size_t) t * E], E);
        k_quant<<<E / 128, 128>>>(b.in, E, b.s.actE);
        SegP P{}; P.nseg = L.nproj; P.a = b.s.actE; P.y = b.s.proj;
        int nb = 0;
        for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
        P.blk0[L.nproj] = nb;
        k_mv_seg<<<nb, SEG_NW * 32>>>(P);
        auto pj = down(b.s.proj, L.proj_rows);
        // reference projection in the engine's proj layout (input of the mixer test)
        std::vector<double> rproj(L.proj_rows);
        if (!L.attn) {
            e_p[0].add(&pj[GDN_P_QKV], &pr[0][(size_t) t * GDN_QKV], GDN_QKV);
            e_p[1].add(&pj[GDN_P_Z], &pr[1][(size_t) t * GDN_VD], GDN_VD);
            float bs[GDN_NV]; for (int h = 0; h < GDN_NV; ++h) bs[h] = 1.f / (1.f + std::exp(-pj[GDN_P_BETA + h]));
            e_p[2].add(bs, &pr[2][(size_t) t * GDN_NV], GDN_NV);
            e_p[3].add(&pj[GDN_P_ALPHA], &pr[3][(size_t) t * GDN_NV], GDN_NV);
            std::copy_n(&pr[0][(size_t) t * GDN_QKV], GDN_QKV, &rproj[GDN_P_QKV]);
            std::copy_n(&pr[1][(size_t) t * GDN_VD], GDN_VD, &rproj[GDN_P_Z]);
            for (int h = 0; h < GDN_NV; ++h) { const double bb = pr[2][(size_t) t * GDN_NV + h]; rproj[GDN_P_BETA + h] = std::log(bb / (1 - bb)); }
            std::copy_n(&pr[3][(size_t) t * GDN_NV], GDN_NV, &rproj[GDN_P_ALPHA]);
        } else {
            for (int h = 0; h < ATT_H; ++h) {
                e_p[0].add(&pj[ATT_P_Q + h * 2 * ATT_D], &pr[0][(size_t) t * ATT_H * ATT_D + h * ATT_D], ATT_D);
                e_p[1].add(&pj[ATT_P_Q + h * 2 * ATT_D + ATT_D], &pr[1][(size_t) t * ATT_OD + h * ATT_D], ATT_D);
                std::copy_n(&pr[0][(size_t) t * ATT_H * ATT_D + h * ATT_D], ATT_D, &rproj[ATT_P_Q + h * 2 * ATT_D]);
                std::copy_n(&pr[1][(size_t) t * ATT_OD + h * ATT_D], ATT_D, &rproj[ATT_P_Q + h * 2 * ATT_D + ATT_D]);
            }
            e_p[2].add(&pj[ATT_P_K], &pr[2][(size_t) t * ATT_KV * ATT_D], ATT_KV * ATT_D);
            e_p[3].add(&pj[ATT_P_V], &pr[3][(size_t) t * ATT_KV * ATT_D], ATT_KV * ATT_D);
            std::copy_n(&pr[2][(size_t) t * ATT_KV * ATT_D], ATT_KV * ATT_D, &rproj[ATT_P_K]);
            std::copy_n(&pr[3][(size_t) t * ATT_KV * ATT_D], ATT_KV * ATT_D, &rproj[ATT_P_V]);
        }
        // mixer, fed the reference projection (beta given as its logit, recomputed from the dumped sigmoid)
        up(b.s.proj, rproj.data(), L.proj_rows);
        CK(cudaMemcpy(b.s.pos, &t, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.s.rpos, &t, 4, cudaMemcpyHostToDevice));
        if (!L.attn) {
            GdnIO io; io.pos = b.s.pos; io.proj = b.s.proj; io.out_q8 = b.s.actV; io.out_f32 = b.s.vf; io.layer = il;
            gdn_enqueue(L.gdn, b.g, io, 0);
        } else {
            AttIO io; io.pos = b.s.pos; io.rpos = b.s.rpos; io.proj = b.s.proj; io.out_q8 = b.s.actV; io.out_f32 = b.s.vf; io.scratch = b.att_scr; io.layer = il;
            attn_enqueue(L.att, b.a, io, 0);
        }
        CK(cudaGetLastError());
        e_blk.add(down(b.s.vf, GDN_VD).data(), &blk[(size_t) t * GDN_VD], GDN_VD);
        // output projection from the reference mixer output, residual from l_in
        up(b.in, &blk[(size_t) t * GDN_VD], GDN_VD);
        k_quant<<<GDN_VD / 128, 128>>>(b.in, GDN_VD, b.s.actV);
        up(b.s.x, x, E);
        auto fo = mv::FQ4K<GDN_VD>::mk(L.out.p[0], L.out.p[1], 0, 0);
        k_mv_res<mv::FQ4K<GDN_VD>, GDN_VD, 8><<<E / 8, 256>>>(fo, b.s.actV, b.s.m, b.s.x, b.s.partB);
        e_ao.add(down(b.s.m, E).data(), &attn_out[(size_t) t * E], E);
        e_ar.add(down(b.s.x, E).data(), &attn_res[(size_t) t * E], E);
        up(b.s.x, x, E);
        k_mv_res_q4kf<GDN_VD, 8><<<E / 8, 256>>>(L.out, b.in, b.s.m, b.s.x, b.s.partB);
        e_aof.add(down(b.s.m, E).data(), &attn_out[(size_t) t * E], E);
        up(b.s.x, x, E);
        k_mv_res_f32<GDN_VD, OF_NW, OF_R><<<OF_BLOCKS, OF_NW * 32>>>(L.out, b.in, b.s.m, b.s.x, b.s.partB);
        e_aof2.add(down(b.s.m, E).data(), &attn_out[(size_t) t * E], E);
        e_ar2.add(down(b.s.x, E).data(), &attn_res[(size_t) t * E], E);
        // ffn_norm from the reference attn_residual
        up(b.in, &attn_res[(size_t) t * E], E);
        norm_of(b, b.in, L.ffn_norm, b.s.xnf);
        e_fn.add(down(b.s.xnf, E).data(), &ffn_norm[(size_t) t * E], E);
        // router + FFN from the reference ffn_norm
        up(b.s.xnf, &ffn_norm[(size_t) t * E], E);
        k_quant<<<E / 128, 128>>>(b.s.xnf, E, b.s.actE);
        static int* df = nullptr; if (!df) df = dalloc<int>(NL * TOPK);
        for (int pass = 0; pass < 2; ++pass) {  // pass 0: forced = reference ids; pass 1: own routing
            Scr s2 = b.s;
            int zero = 0; CK(cudaMemcpy(s2.pos, &zero, 4, cudaMemcpyHostToDevice));   // forced row 0
            if (pass == 0) {
                std::vector<int> f((size_t) NL * TOPK, 0);
                for (int k = 0; k < TOPK; ++k) f[il * TOPK + k] = topk[(size_t) t * TOPK + k];
                CK(cudaMemcpy(df, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
                s2.forced = df;
            } else s2.forced = nullptr;
            k_router<<<RT_BLOCKS, RT_NW * 32>>>(s2, L.router, L.sh_gate_inp, il);
            if (pass == 0) {
                e_rl.add(down(b.s.logit_r, NEXP).data(), &rlog[(size_t) t * NEXP], NEXP);
                auto w = down(b.s.wts, NSLOT);
                e_tw.add(w.data(), &tw[(size_t) t * TOPK], TOPK);
                e_sg.add(&w[TOPK], &shg[t], 1);
            } else {
                int ids[TOPK]; CK(cudaMemcpy(ids, b.s.ids, sizeof ids, cudaMemcpyDeviceToHost));
                bool eq = true; for (int k = 0; k < TOPK; ++k) eq &= ids[k] == topk[(size_t) t * TOPK + k];
                topk_eq += eq;
            }
            auto g = mv::FQ4K<E>::mk(L.gate.p[0], L.gate.p[1], 0, 0), u = mv::FQ4K<E>::mk(L.up.p[0], L.up.p[1], 0, 0);
            auto gs = mv::FQ4K<E>::mk(L.sh_gate.p[0], L.sh_gate.p[1], 0, 0), us = mv::FQ4K<E>::mk(L.sh_up.p[0], L.sh_up.p[1], 0, 0);
            k_ffn_gu<mv::FQ4K<E>, FF><<<dim3(FF / 32, NSLOT), GU_NW * 32>>>(g, u, gs, us, b.s.actE, b.s.ids, b.s.actD);
            up(b.s.x, &attn_res[(size_t) t * E], E);
            const WQ& ds = L.sh_down;
            with_fmt<FF>(L.down, [&](auto d) {
                using F = decltype(d);
                const int nparts = E / (8 * mv::rpw_for(F::CPR));
                const F dsh = F::mk(ds.p[0], ds.p[1], ds.p[2], ds.p[3]);
                k_ffn_dn<F, FF, 8><<<nparts, 256>>>(d, dsh, b.s.actD, b.s.ids, b.s.wts, b.s.m, b.s.x, b.s.partA);
            });
            CK(cudaGetLastError());
            if (pass == 1) { e_fo_free.add(down(b.s.m, E).data(), &ffn_out[(size_t) t * E], E); continue; }
            e_fo.add(down(b.s.m, E).data(), &ffn_out[(size_t) t * E], E);
            e_lo.add(down(b.s.x, E).data(), &l_out[(size_t) t * E], E);
        }
    }
    e_emb.print(); e_an.print(); for (auto& e : e_p) e.print();
    e_blk.print(); e_ao.print(); e_aof.print(); e_aof2.print(); e_ar.print(); e_ar2.print(); e_fn.print();
    e_rl.print(); e_tw.print(); e_sg.print(); e_fo.print(); e_fo_free.print();
    printf("  %-40s %d / %d tokens\n", "own top-8 == reference top-8", topk_eq, T);
    e_lo.print();
}

static void test_head(const Model& m, Bufs& b) {
    auto l_out = rd("l_out", NL - 1, E), rn = rd("result_norm", -1, E);
    const std::string lp = REF + "/logits.f32";
    std::vector<float> lref((size_t) T * VOCAB);
    FILE* f = fopen(lp.c_str(), "rb");
    if (!f || fread(lref.data(), 4, lref.size(), f) != lref.size()) { fprintf(stderr, "missing %s\n", lp.c_str()); exit(1); }
    fclose(f);
    Err e_rn{"result_norm (output RMSNorm)"}, e_lg{"logits"};
    int top1 = 0; double kld = 0;
    for (int t = 0; t < T; ++t) {
        up(b.in, &l_out[(size_t) t * E], E);
        norm_of(b, b.in, m.out_norm, b.s.hout);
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
        for (int i = 0; i < VOCAB; ++i) { const double p = std::exp(r[i] - mr) / zr; if (p > 0) k += p * ((r[i] - mr - std::log(zr)) - (lg[i] - me - std::log(ze))); }
        kld += k;
    }
    printf("head, T = %d\n", T);
    e_rn.print(); e_lg.print();
    printf("  top-1 agreement %d / %d, mean KLD(ref || engine) %.3e\n", top1, T, kld / T);
}

int test_main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: orntest {layer|head} --ref DIR [--il N ...] [--T n] [--tokens F] [--model M]\n"); return 1; }
    std::string cmd = argv[1], model = "/data/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf";
    std::vector<int> layers;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ref") REF = argv[++i];
        else if (a == "--il") layers.push_back(atoi(argv[++i]));
        else if (a == "--T") T = atoi(argv[++i]);
        else if (a == "--model") model = argv[++i];
        else if (a == "--tokens") TOKS = argv[++i];
        else if (a == "--att") attn_version() = atoi(argv[++i]);
    }
    if (T == 0) { auto v = rd("l_in", 0, E); T = (int) (v.size() / E); }
    uint64_t mask = 0;
    for (int il : layers) mask |= 1ull << il;
    const bool globals = cmd == "head" || (std::find(layers.begin(), layers.end(), 0) != layers.end());
    Model m;
    load_model(model.c_str(), m, mask, globals);
    Bufs b;
    if (cmd == "layer") for (int il : layers) test_layer(m, il, b);
    else if (cmd == "head") test_head(m, b);
    return 0;
}

}  // namespace orn

int main(int argc, char** argv) { return orn::test_main(argc, argv); }
