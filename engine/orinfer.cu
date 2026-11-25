// orinfer.cu — Inkling-2-Mini decode engine for Jetson AGX Orin (sm_87). Token ids in, logits out.
//
//   orinfer <model.gguf> run   --tokens f.i32 --n N [--dump dir] [--force dumpdir] [--logits out.f32] [--gen G] [--eager]
//   orinfer <model.gguf> bench [--tg 128] [--depth D] [--reps 3] [--eager]
#include "kernels.cuh"
#include "prefill.cuh"
#include "frontend.h"
#include "mm.h"
#include "vision.h"
#include <iostream>
#include "model.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <string>
#include <vector>

using namespace ink;

namespace {

struct Visit { int slot, il, ip, pass; };

std::vector<Visit> make_visits() {
    std::vector<Visit> v;
    for (int il = 0; il < CORE0; ++il) v.push_back({il, il, il, 0});
    for (int p = 0; p < PASSES; ++p)
        for (int ip = CORE0; ip < CORE1; ++ip) v.push_back({p == 0 ? ip : NPHYS + (p - 1) * (CORE1 - CORE0) + (ip - CORE0), ip, ip, p});
    for (int il = CORE1; il < NPHYS; ++il) v.push_back({il, il, il, 0});
    return v;
}

enum { B0 = 0, B6 = 1, B12 = 2, B18 = 5 };

template <class T> T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }

struct Engine {
    Model m;
    Scr s{};
    std::vector<Visit> visits = make_visits();
    half* K[NSLOT]; half* V[NSLOT];
    int max_ctx;
    cudaStream_t st, st2;
    cudaGraphExec_t graph = nullptr;
    std::vector<cudaEvent_t> ev; size_t evi = 0;
    bool prefetch = false;      // big-matrix L2 prefetch during glue (measured: no net gain)
    bool gprefetch = true;      // glue-input prefetch during the expert stream
    bool pf_router = false;     // also the next router's weights
    size_t pf_bytes = 3u << 20;

    cudaEvent_t next_ev() { if (evi == ev.size()) { cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); ev.push_back(e); } return ev[evi++]; }
    cudaEvent_t join_ev = nullptr;
    // fork a prefetch of the given ranges onto st2; join() makes st wait for it
    void fork_pf(Pf p) {
        if (!prefetch) return;
        cudaEvent_t f = next_ev(); join_ev = next_ev();
        CK(cudaEventRecord(f, st)); CK(cudaStreamWaitEvent(st2, f, 0));
        k_prefetch<<<15, 512, 0, st2>>>(p);
        CK(cudaEventRecord(join_ev, st2));
    }
    void join() { if (join_ev) { CK(cudaStreamWaitEvent(st, join_ev, 0)); join_ev = nullptr; } }
    void fork_any(const Pf& p, int blocks) {
        cudaEvent_t f = next_ev(); join_ev = next_ev();
        CK(cudaEventRecord(f, st)); CK(cudaStreamWaitEvent(st2, f, 0));
        k_prefetch<<<blocks, 512, 0, st2>>>(p);
        CK(cudaEventRecord(join_ev, st2));
    }
    // small inputs of the glue kernels of visit vi (and of the FFN finish of visit vi-1)
    Pf glue_inputs(size_t vi) {
        Pf p{}; int n = 0;
        auto add = [&](const void* ptr, size_t bytes) { if (ptr && n < PF_N) { p.p[n] = (const char*) ptr; p.n[n] = (unsigned) bytes; ++n; } };
        const Visit& v = visits[vi];
        const Layer& L = m.L[v.il];
        if (vi > 0) {
            add(s.conv + (size_t) visits[vi - 1].slot * CONV_RING * C_TOT, (size_t) CONV_RING * C_TOT * 4);
            add(m.L[visits[vi - 1].il].ffn_post_conv, E * 16);
        }
        add(s.conv + (size_t) v.slot * CONV_RING * C_TOT, (size_t) CONV_RING * C_TOT * 4);
        add(s.nb, 6 * E * 4); add(s.po, 2 * E * 4);
        add(L.attn_res_query, (is_swa(v.il) ? 1 : 3) * E * 4);
        if (is_swa(v.il)) add(L.attn_norm, E * 4); else { add(L.q_norm, E * 4); add(L.k_norm, E * 4); add(L.v_norm, E * 4); }
        add(L.msg_query, 4 * E * 4);
        add(L.k_conv, KVD * 16); add(L.v_conv, KVD * 16); add(L.q_clip, QD * 4); add(L.rel_clip, H * NREL * 4);
        add(L.rel_bias, (EXT + 1) * NREL * 4);
        add(L.attn_post_conv, E * 16); add(L.ffn_res_query, E * 4); add(L.ffn_norm, E * 4); add(L.exp_b, NEXP * 4);
        if (pf_router) add(L.router, (size_t) NEXP * E * 4);
        return p;
    }
    // first rows of a Q8_0 plane matrix, about pf_bytes in total
    Pf pf_q8(const Q8M& w, int K) {
        const size_t rows = std::min<size_t>(w.rows, pf_bytes / (K + K / 16));
        Pf p{};
        p.p[0] = (const char*) w.codes; p.n[0] = (unsigned) (rows * K);
        p.p[1] = (const char*) w.scales; p.n[1] = (unsigned) (rows * K / 16);
        return p;
    }

    Engine(const char* path, int ctx, bool dump) : max_ctx(ctx) {
        load_model(path, m);
        s.cur = dalloc<float>(E); s.inpsa = dalloc<float>(E); s.ffn_inp = dalloc<float>(E); s.prelude = dalloc<float>(E);
        s.nb = dalloc<float>(6 * E); s.po = dalloc<float>(2 * E); s.in4 = dalloc<float>(4 * E); s.msg = dalloc<float>(4 * E);
        s.ctl = dalloc<float>(4 * E);
        s.actA = dalloc<int8_t>(3 * ACT_E); s.actO = dalloc<int8_t>(ACT_O); s.actX = dalloc<int8_t>(ACT_E); s.actC = dalloc<int8_t>(4 * ACT_C);
        s.proj = dalloc<float>(8704); s.qf = dalloc<float>(QD); s.rf = dalloc<float>(H * NREL); s.sinks = dalloc<float>(32);
        s.part = dalloc<float>((size_t) NSPLIT * H * PART);
        s.oout = dalloc<float>(E); s.xf = dalloc<float>(E); s.cd = dalloc<float>(256);
        s.probs = dalloc<float>(NEXP); s.ids = dalloc<int>(TOPK); s.wts = dalloc<float>(TOPK); s.ticket = dalloc<int>(16);
        s.actD = dalloc<int8_t>(TOPK * ACT_D); s.dn = dalloc<float>(TOPK * E);
        s.actH = dalloc<int8_t>(ACT_E); s.resnorm = dalloc<float>(E); s.logits = dalloc<float>(VOCAB_ROWS);
        s.dump = dump ? dalloc<float>((size_t) NSLOT * E) : nullptr;
        s.conv = dalloc<float>((size_t) NSLOT * CONV_RING * C_TOT);
        s.pos = dalloc<int>(1); s.tok = dalloc<int>(1); s.pred = dalloc<int>(1);
        s.forced = nullptr;
        s.bmax = dalloc<float>(AM_BLOCKS); s.bidx = dalloc<int>(AM_BLOCKS);
        size_t kvb = 0;
        for (int sl = 0; sl < NSLOT; ++sl) {
            const int il = sl < NPHYS ? sl : CORE0 + (sl - NPHYS) % (CORE1 - CORE0);
            const size_t cap = is_swa(il) ? SWA_RING : (size_t) max_ctx;
            K[sl] = dalloc<half>(cap * KVD); V[sl] = dalloc<half>(cap * KVD);
            kvb += 2 * cap * KVD * 2;
        }
        printf("kv cache: %.1f MiB (ctx %d)\n", kvb / 1048576.0, max_ctx);
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    }

    void enable_forced() { s.forced = dalloc<int>(NSLOT * TOPK); }

    void reset() {
        CK(cudaMemset(s.pos, 0, 4));
        CK(cudaMemset(s.conv, 0, (size_t) NSLOT * CONV_RING * C_TOT * 4));
        CK(cudaMemset(s.ticket, 0, 64));
    }

    static void blocks_for(const Visit& v, std::vector<int>& attn, int& push) {
        attn.clear(); push = -1;
        const int ip = v.ip;
        if (v.il < CORE0) { if (v.il > 0) attn = {B0}; }
        else if (v.il < CORE1) {
            if (ip == 6) attn = {B0};
            else if (ip < 12) attn = {B0, B6};
            else if (ip == 12) attn = {B0, B6};
            else attn = {B0, B6, B12 + v.pass};
        } else {
            if (ip == 18) attn = {B0, B6, B12 + 2};
            else attn = {B0, B6, B12 + 2, B18};
        }
        if (ip % BLOCK == 0) push = ip == 0 ? B0 : ip == 6 ? B6 : ip == 12 ? B12 + v.pass : B18;
    }

    void enqueue_token() {
        using namespace mv;
        evi = 0;
        for (size_t vi = 0; vi < visits.size(); ++vi) {
            const Visit& v = visits[vi];
            const Layer& L = m.L[v.il];
            const bool swa = is_swa(v.il), looped = v.pass > 0;
            std::vector<int> bl; int push;
            blocks_for(v, bl, push);
            GlueA ga{};
            if (vi > 0) { ga.prev = 1; ga.prev_conv_w = m.L[visits[vi - 1].il].ffn_post_conv; ga.prev_slot = visits[vi - 1].slot; }
            ga.embed = vi == 0; ga.tok_embd = m.tok_embd; ga.tok_norm = m.tok_norm;
            ga.save_prelude = v.ip == CORE0 && v.pass == 0;
            ga.pass_reset = v.ip == CORE0 && v.pass > 0;
            ga.po_out = v.pass > 0 ? s.po + (v.pass - 1) * E : nullptr;
            ga.push_nb = push >= 0 ? s.nb + push * E : nullptr;
            ga.nblk = (int) bl.size();
            for (int i = 0; i < ga.nblk; ++i) ga.blk[i] = s.nb + bl[i] * E;
            ga.query = L.attn_res_query; ga.nq = v.il == 0 ? 0 : (swa ? 1 : 3);
            ga.swa = swa; ga.looped = looped;
            if (looped) { ga.bank_nb = s.nb + (B12 + v.pass - 1) * E; ga.bank_out_nb = s.po + (v.pass - 1) * E; ga.msg_query = L.msg_query; }
            if (swa) ga.norm_w[0] = ga.norm_w[1] = ga.norm_w[2] = L.attn_norm;
            else { ga.norm_w[0] = L.q_norm; ga.norm_w[1] = L.k_norm; ga.norm_w[2] = L.v_norm; }
            fork_pf(pf_q8(L.cat, E));
            k_glue_a<<<1, GT, 0, st>>>(s, ga);

            if (looped) {
                FQ8<2 * E> cdf{L.ctrl_down.codes, L.ctrl_down.scales};
                k_mv<FQ8<2 * E>, 2 * E, 1, 8><<<192 / 8, 256, 0, st>>>(cdf, 192, 64, 128, s.actC, s.actC + ACT_C, s.actC + 2 * ACT_C, s.cd);
                FQ8<CTRL_R> gf{L.ctrl_gf.codes, L.ctrl_gf.scales};
                k_ctrl_gf<24, 4><<<3 * 2 * E / 8 / 24 / 4, GT, 0, st>>>(gf, 0, 3, s, ga.norm_w[0], ga.norm_w[1], ga.norm_w[2]);
            }
            const CatLayout cl = cat_layout(v.il);
            join();
            {
                const bool same = swa && !looped;
                FQ8<E> f{L.cat.codes, L.cat.scales};
                const int warps = cl.rows / 2;
                k_mv<FQ8<E>, E, 2, 8><<<(warps + 7) / 8, 256, 0, st>>>(f, cl.rows, CAT_SEG0, cl.v, s.actA, same ? s.actA : s.actA + ACT_E,
                                                                     same ? s.actA : s.actA + 2 * ACT_E, s.proj);
            }
            AttnL al{K[v.slot], V[v.slot], L.rel_bias, L.q_clip, L.rel_clip, L.k_conv, L.v_conv, swa, v.slot, cl.kconv, cl.vconv, cl.v};
            fork_pf(pf_q8(L.o, QD));
            k_attn<<<dim3(HKV, NSPLIT), 128, 0, st>>>(s, al);
            join();
            {
                FQ8<QD> f{L.o.codes, L.o.scales};
                k_mv<FQ8<QD>, QD, 1, 8><<<E / 8, 256, 0, st>>>(f, E, E, E, s.actO, s.actO, s.actO, s.oout);
            }
            GlueC gc{};
            gc.post_conv_w = L.attn_post_conv; gc.slot = v.slot; gc.push = push >= 0;
            std::vector<int> fb = bl; if (push >= 0) fb.push_back(push);
            gc.nblk = (int) fb.size();
            for (int i = 0; i < gc.nblk; ++i) gc.blk[i] = s.nb + fb[i] * E;
            gc.query = L.ffn_res_query; gc.ffn_norm = L.ffn_norm; gc.looped = looped;
            { Pf p{}; p.p[0] = (const char*) L.router; p.n[0] = NEXP * E * 4; fork_pf(p); }
            k_glue_c<<<1, GT, 0, st>>>(s, gc);
            if (looped) {
                FQ8<2 * E> cdf{L.ctrl_down.codes + (size_t) 192 * 2 * E, L.ctrl_down.scales + (size_t) 192 * (2 * E / 32)};
                k_mv<FQ8<2 * E>, 2 * E, 1, 8><<<64 / 8, 256, 0, st>>>(cdf, 64, 64, 64, s.actC + 3 * ACT_C, s.actC + 3 * ACT_C, s.actC + 3 * ACT_C, s.cd + 192);
                FQ8<CTRL_R> gf{L.ctrl_gf.codes, L.ctrl_gf.scales};
                k_ctrl_gf<24, 2><<<2 * E / 8 / 24 / 2, GT, 0, st>>>(gf, 3, 1, s, L.ffn_norm, nullptr, nullptr);
            }
            join();
            k_router<<<ROUTER_BLOCKS, 192, 0, st>>>(L.router, L.exp_b, s, v.slot);
            if (gprefetch && vi + 1 < visits.size()) fork_any(glue_inputs(vi + 1), 4);
            {
                FQ4K<E> f{L.gu.qs, L.gu.meta};
                k_exp_gu<<<dim3(2 * FF / 4 / GU_NW, TOPK), GU_NW * 32, 0, st>>>(f, s.actX, s.ids, s.actD);
                FQ50<FF> d{L.dn.qs, L.dn.qh, L.dn.d};
                k_exp_dn<4><<<dim3(E / 8 / 4, TOPK), 128, 0, st>>>(d, s.ids, s.actD, s.dn);
            }
            join();
        }
        GlueF gf{};
        gf.prev_conv_w = m.L[visits.back().il].ffn_post_conv; gf.prev_slot = visits.back().slot;
        gf.blk[0] = s.nb + B0 * E; gf.blk[1] = s.nb + B6 * E; gf.blk[2] = s.nb + (B12 + 2) * E; gf.blk[3] = s.nb + B18 * E;
        gf.query = m.out_res_query; gf.norm = m.out_norm;
        k_glue_final<<<1, GT, 0, st>>>(s, gf);
        k_head<8><<<VOCAB_ROWS / 2 / 8, 256, 0, st>>>(mv::FQ8<E>{m.head.codes, m.head.scales}, s.actH, s.logits);
        k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, 1);
        CK(cudaGetLastError());
    }

    void capture() {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        enqueue_token();
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&graph, g, 0));
        size_t n = 0; CK(cudaGraphGetNodes(g, nullptr, &n));
        printf("graph: %zu kernels per token\n", n);
        CK(cudaGraphDestroy(g));
    }


    // ------------------------------------------------------------------ prefill (chunk) path
    pf::Pre P{};
    int pf_tmax = 0, pf_tlog = 0;
    int* d_pftoks = nullptr;
    bool simt_attn = getenv("ORINFER_SIMT_ATTN") != nullptr;

    void alloc_prefill(int tmax, int tlog, bool dump) {
        using namespace pf;
        pf_tmax = tmax; pf_tlog = tlog;
        const size_t T = tmax, TE = T * E;
        P.cur = dalloc<float>(TE); P.inpsa = dalloc<float>(TE); P.ffn_inp = dalloc<float>(TE); P.prelude = dalloc<float>(TE);
        P.nb = dalloc<float>(6 * TE); P.po = dalloc<float>(2 * TE);
        P.in4 = dalloc<float>(4 * TE); P.msg = dalloc<float>(4 * TE); P.ctl = dalloc<float>(4 * TE);
        P.xh = dalloc<half>(3 * TE); P.ch = dalloc<half>(4 * T * 2 * E);
        P.cd = dalloc<float>(T * 256); P.cdh = dalloc<half>(T * 256); P.gf = dalloc<float>(T * 4 * 2 * E);
        P.Y = dalloc<float>(T * YLD); P.q = dalloc<float>(T * QD); P.r = dalloc<float>(T * H * NREL); P.sk = dalloc<float>(T * H);
        P.oh = dalloc<half>(T * QD); P.oo = dalloc<float>(TE); P.xf = dalloc<float>(TE); P.xhf = dalloc<half>(TE);
        P.ids = dalloc<int>(T * TOPK); P.wts = dalloc<float>(T * TOPK);
        P.perm = dalloc<int>(T * TOPK); P.pidx = dalloc<int>(T * TOPK); P.jobs = dalloc<int4>(T * TOPK / BN + NEXP + 1); P.njobs = dalloc<int>(1);
        P.act = dalloc<half>(T * TOPK * FF); P.dout = dalloc<float>(T * TOPK * E); P.yraw = dalloc<float>(TE);
        P.rh = dalloc<half>((size_t) tlog * E); P.resnorm = dalloc<float>((size_t) tlog * E);
        P.logits = dalloc<float>((size_t) tlog * VOCAB);
        P.dump = dump ? dalloc<float>((size_t) NSLOT * TE) : nullptr;
        P.forced = nullptr;
        d_pftoks = dalloc<int>(T);
        P.toks = d_pftoks;
        for (auto f : {(const void*) pf::k_gemm<pf::FMT_Q8, E>, (const void*) pf::k_gemm<pf::FMT_Q8, QD>, (const void*) pf::k_gemm<pf::FMT_Q8, 2 * E>,
                       (const void*) pf::k_gemm<pf::FMT_Q8, CTRL_R>, (const void*) pf::k_gemm<pf::FMT_Q4K, E>, (const void*) pf::k_gemm<pf::FMT_Q50, FF>})
            CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf::GEMM_SMEM));
        CK(cudaFuncSetAttribute(pf::k_pf_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf::FA_SMEM));
        printf("prefill scratch for chunks of %d tokens (%d logit rows)\n", tmax, tlog);
    }

    template <int FMT, int K>
    void gemm(pf::GemmP g, int gx) {
        dim3 grid(gx, (g.M + pf::BM - 1) / pf::BM);
        pf::k_gemm<FMT, K><<<grid, pf::GT_, pf::GEMM_SMEM, st>>>(g);
    }
    template <int K, int RPW>
    void skinny_q8(const Q8M& w, long row0, int M, const half* X, int ldx, int T, float* Y, int ldy, int epi) {
        pf::SkP p{};
        p.row0 = row0; p.M = M; p.X = X; p.ldx = ldx; p.nr = T; p.Y = Y; p.ldy = ldy; p.epi = epi;
        constexpr int NW = 4;
        pf::k_skinny<mv::FQ8<K>, K, RPW, NW><<<(M / RPW + NW - 1) / NW, NW * 32, 0, st>>>(mv::FQ8<K>{w.codes, w.scales}, p);
    }
    void gemm_q8_dense(const Q8M& w, int K, long row0, int M, const half* X, int ldx, int T, float* Y, int ldy, int epi = pf::EPI_F32) {
        if (T <= pf::SR) {  // few-row path
            if (K == E) skinny_q8<E, 2>(w, row0, M, X, ldx, T, Y, ldy, epi);
            else if (K == QD) skinny_q8<QD, 1>(w, row0, M, X, ldx, T, Y, ldy, epi);
            else if (K == 2 * E) skinny_q8<2 * E, 1>(w, row0, M, X, ldx, T, Y, ldy, epi);
            else skinny_q8<CTRL_R, 8>(w, row0, M, X, ldx, T, Y, ldy, epi);
            return;
        }
        pf::GemmP g{};
        g.p0 = w.codes; g.p1 = w.scales; g.row0 = row0; g.M = M; g.X = X; g.ldx = ldx; g.T = T; g.Y = Y; g.ldy = ldy; g.epi = epi;
        const int gx = (T + pf::BN - 1) / pf::BN;
        if (K == E) gemm<pf::FMT_Q8, E>(g, gx);
        else if (K == QD) gemm<pf::FMT_Q8, QD>(g, gx);
        else if (K == 2 * E) gemm<pf::FMT_Q8, 2 * E>(g, gx);
        else if (K == CTRL_R) gemm<pf::FMT_Q8, CTRL_R>(g, gx);
        else { fprintf(stderr, "bad K\n"); exit(1); }
    }

    // one chunk of T tokens at positions pos0.. (tokens already in d_pftoks); logits for rows t >= tl_first
    void prefill_chunk(int T, int pos0, int tl_first) {
        using namespace pf;
        P.T = T; P.pos0 = pos0;
        const long TE = (long) T * E;
        for (size_t vi = 0; vi < visits.size(); ++vi) {
            const Visit& v = visits[vi];
            const Layer& L = m.L[v.il];
            const bool swa = is_swa(v.il), looped = v.pass > 0;
            std::vector<int> bl; int push;
            blocks_for(v, bl, push);
            PGlueA ga{};
            if (vi > 0) { ga.prev = 1; ga.prev_conv_w = m.L[visits[vi - 1].il].ffn_post_conv; ga.prev_slot = visits[vi - 1].slot; }
            ga.embed = vi == 0; ga.tok_embd = m.tok_embd; ga.tok_norm = m.tok_norm;
            ga.save_prelude = v.ip == CORE0 && v.pass == 0;
            ga.pass_reset = v.ip == CORE0 && v.pass > 0; ga.po_idx = v.pass > 0 ? v.pass - 1 : 0;
            ga.push = push;
            ga.nblk = (int) bl.size();
            for (int i = 0; i < ga.nblk; ++i) ga.blk[i] = bl[i];
            ga.query = L.attn_res_query; ga.nq = v.il == 0 ? 0 : (swa ? 1 : 3);
            ga.swa = swa; ga.looped = looped;
            if (looped) { ga.bank_blk = B12 + v.pass - 1; ga.bank_po = v.pass - 1; ga.msg_query = L.msg_query; }
            if (swa) ga.norm_w[0] = ga.norm_w[1] = ga.norm_w[2] = L.attn_norm;
            else { ga.norm_w[0] = L.q_norm; ga.norm_w[1] = L.k_norm; ga.norm_w[2] = L.v_norm; }
            ga.slot = v.slot;
            k_pf_glue_a<<<T, GT, 0, st>>>(P, s.conv, ga);
            if (vi > 0) k_ring<<<dim3(8, 3), 256, 0, st>>>(s.conv, visits[vi - 1].slot, pos0, T, 2 * KVD + E, E, P.yraw, E, 0, 0, nullptr, 0);
            if (looped) {
                for (int j = 0; j < 3; ++j)
                    gemm_q8_dense(L.ctrl_down, 2 * E, j * CTRL_R, CTRL_R, P.ch + (long) j * T * 2 * E, 2 * E, T, P.cd + j * CTRL_R, 256);
                k_pf_cvt<<<64, 256, 0, st>>>(P.cd, P.cdh, T * 256);
                for (int j = 0; j < 3; ++j)
                    gemm_q8_dense(L.ctrl_gf, CTRL_R, (long) j * 2 * E, 2 * E, P.cdh + j * CTRL_R, 256, T, P.gf + (long) j * 2 * E, 4 * 2 * E);
                k_pf_ctrl<<<T, GT, 0, st>>>(P, 0, 3, ga.norm_w[0], ga.norm_w[1], ga.norm_w[2]);
            }
            const CatLayout cl = cat_layout(v.il);
            const bool same = swa && !looped;
            const half* x0 = P.xh; const half* x1 = same ? P.xh : P.xh + TE; const half* x2 = same ? P.xh : P.xh + 2 * TE;
            gemm_q8_dense(L.cat, E, 0, CAT_SEG0, x0, E, T, P.Y, YLD);
            gemm_q8_dense(L.cat, E, CAT_SEG0, cl.v - CAT_SEG0, x1, E, T, P.Y + CAT_SEG0, YLD);
            gemm_q8_dense(L.cat, E, cl.v, cl.rows - cl.v, x2, E, T, P.Y + cl.v, YLD);
            PAttnL al{K[v.slot], V[v.slot], L.q_clip, L.rel_clip, L.k_conv, L.v_conv, swa, v.slot, cl.kconv, cl.vconv, cl.v};
            k_pf_qkv<<<T, GT, 0, st>>>(P, s.conv, al);
            k_ring<<<dim3(8, 3), 256, 0, st>>>(s.conv, v.slot, pos0, T, 0, KVD, P.Y + CAT_K, YLD, KVD, KVD, P.Y + cl.v, YLD);
            if (simt_attn) k_pf_attn<<<dim3(HKV, (T + AQ - 1) / AQ), 256, 0, st>>>(P, K[v.slot], V[v.slot], L.rel_bias, swa);
            else k_pf_attn_tc<<<dim3(H, (T + FQ - 1) / FQ), 128, FA_SMEM, st>>>(P, K[v.slot], V[v.slot], L.rel_bias, swa);
            gemm_q8_dense(L.o, QD, 0, E, P.oh, QD, T, P.oo, E);
            PGlueC gc{};
            gc.post_conv_w = L.attn_post_conv; gc.slot = v.slot; gc.push = push >= 0;
            std::vector<int> fb = bl; if (push >= 0) fb.push_back(push);
            gc.nblk = (int) fb.size();
            for (int i = 0; i < gc.nblk; ++i) gc.blk[i] = fb[i];
            gc.query = L.ffn_res_query; gc.ffn_norm = L.ffn_norm; gc.looped = looped;
            k_pf_glue_c<<<T, GT, 0, st>>>(P, s.conv, gc);
            k_ring<<<dim3(8, 3), 256, 0, st>>>(s.conv, v.slot, pos0, T, 2 * KVD, E, P.oo, E, 0, 0, nullptr, 0);
            if (looped) {
                gemm_q8_dense(L.ctrl_down, 2 * E, 3 * CTRL_R, CTRL_R, P.ch + 3L * T * 2 * E, 2 * E, T, P.cd + 3 * CTRL_R, 256);
                k_pf_cvt<<<64, 256, 0, st>>>(P.cd, P.cdh, T * 256);
                gemm_q8_dense(L.ctrl_gf, CTRL_R, 3L * 2 * E, 2 * E, P.cdh + 3 * CTRL_R, 256, T, P.gf, 4 * 2 * E);
                k_pf_ctrl<<<T, GT, 0, st>>>(P, 3, 1, L.ffn_norm, nullptr, nullptr);
            }
            k_pf_router<<<(T + RT - 1) / RT, 256, 0, st>>>(P, L.router, L.exp_b, v.slot);
            k_pf_group<<<1, NEXP, 0, st>>>(P);
            const int maxjobs = T * TOPK / BN + NEXP;
            if (T <= SR) {
                SkP g{};
                g.M = 2 * FF; g.X = P.xhf; g.ldx = E; g.gather = P.perm; g.act = P.act; g.epi = EPI_SITU;
                g.jobs = P.jobs; g.njobs = P.njobs; g.rows_per_exp = 2 * FF;
                k_skinny<mv::FQ4K<E>, E, 4, 4><<<dim3(2 * FF / 16, maxjobs), 128, 0, st>>>(mv::FQ4K<E>{L.gu.qs, L.gu.meta}, g);
                SkP d{};
                d.M = E; d.X = P.act; d.ldx = FF; d.Y = P.dout; d.ldy = E; d.epi = EPI_F32;
                d.jobs = P.jobs; d.njobs = P.njobs; d.rows_per_exp = E;
                k_skinny<mv::FQ50<FF>, FF, 8, 4><<<dim3(E / 32, maxjobs), 128, 0, st>>>(mv::FQ50<FF>{L.dn.qs, L.dn.qh, L.dn.d}, d);
            } else {
                GemmP g{};
                g.p0 = L.gu.qs; g.p1 = L.gu.meta; g.M = 2 * FF; g.X = P.xhf; g.ldx = E; g.gather = P.perm;
                g.act = P.act; g.jobs = P.jobs; g.njobs = P.njobs; g.rows_per_exp = 2 * FF; g.epi = EPI_SITU;
                gemm<FMT_Q4K, E>(g, maxjobs);
                GemmP d{};
                d.p0 = L.dn.qs; d.p1 = L.dn.qh; d.p2 = L.dn.d; d.M = E; d.X = P.act; d.ldx = FF;
                d.Y = P.dout; d.ldy = E; d.jobs = P.jobs; d.njobs = P.njobs; d.rows_per_exp = E; d.epi = EPI_F32;
                gemm<FMT_Q50, FF>(d, maxjobs);
            }
            k_pf_combine<<<T, GT, 0, st>>>(P);
        }
        PFinal fin{};
        fin.prev_conv_w = m.L[visits.back().il].ffn_post_conv; fin.prev_slot = visits.back().slot;
        fin.blk[0] = B0; fin.blk[1] = B6; fin.blk[2] = B12 + 2; fin.blk[3] = B18;
        fin.query = m.out_res_query; fin.norm = m.out_norm; fin.t_first = tl_first;
        k_pf_final<<<T - tl_first, GT, 0, st>>>(P, s.conv, fin);
        k_ring<<<dim3(8, 3), 256, 0, st>>>(s.conv, visits.back().slot, pos0, T, 2 * KVD + E, E, P.yraw, E, 0, 0, nullptr, 0);
        gemm_q8_dense(m.head, E, 0, VOCAB_ROWS, P.rh, E, T - tl_first, P.logits, VOCAB, EPI_SOFTCAP);
        CK(cudaGetLastError());
    }

    // prompt of n tokens from host memory at position pos0 in chunks of `chunk`; if lg != nullptr all
    // prompt logits are copied there ([n][VOCAB]); afterwards s.pos = pos0 + n, s.tok = s.pred = argmax(last)
    // d_emb (device, [rows][E]): input embeddings for the positions whose id is < 0 (row -1-id), or nullptr
    void prefill(const int* toks, int n, int pos0, int chunk, float* lg, const float* d_emb = nullptr) {
        P.emb = d_emb;
        for (int c0 = 0; c0 < n; c0 += chunk) {
            const int T = std::min(chunk, n - c0);
            CK(cudaMemcpyAsync(d_pftoks, toks + c0, T * 4, cudaMemcpyHostToDevice, st));
            const int tl_first = lg ? 0 : T - 1;
            prefill_chunk(T, pos0 + c0, tl_first);
            if (lg) CK(cudaMemcpyAsync(lg + (size_t) c0 * VOCAB, P.logits, (size_t) T * VOCAB * 4, cudaMemcpyDeviceToHost, st));
            if (c0 + T >= n) CK(cudaMemcpyAsync(s.logits, P.logits + (size_t) (T - 1 - tl_first) * VOCAB, VOCAB * 4, cudaMemcpyDeviceToDevice, st));
        }
        const int pn = pos0 + n;
        CK(cudaMemcpyAsync(s.pos, &pn, 4, cudaMemcpyHostToDevice, st));
        k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, 0);
        CK(cudaStreamSynchronize(st));
        P.emb = nullptr;
    }

    // [vision] a mixed prompt (token ids + image embedding rows, mm.h) at position pos0; same contract as prefill()
    float* d_emb = nullptr; size_t d_emb_rows = 0;
    void prefill_seq(const mm::Seq& q, int pos0, int chunk, float* lg) {
        const float* e = nullptr;
        if (q.rows() > 0) {
            if ((size_t) q.rows() > d_emb_rows) {
                if (d_emb) CK(cudaFree(d_emb));
                d_emb_rows = q.rows();
                CK(cudaMalloc(&d_emb, d_emb_rows * E * sizeof(float)));
            }
            CK(cudaMemcpyAsync(d_emb, q.emb.data(), q.emb.size() * sizeof(float), cudaMemcpyHostToDevice, st));
            e = d_emb;
        }
        prefill(q.toks.data(), q.size(), pos0, chunk, lg, e);
    }

    void step(bool eager) {
        if (eager || !graph) enqueue_token();
        else CK(cudaGraphLaunch(graph, st));
    }
};

std::vector<int> read_i32(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    std::vector<int> v;
    int x;
    while (fread(&x, 4, 1, f) == 1) v.push_back(x);
    fclose(f);
    return v;
}

const char* arg(int argc, char** argv, const char* k, const char* def = nullptr) {
    for (int i = 0; i < argc - 1; ++i) if (!strcmp(argv[i], k)) return argv[i + 1];
    return def;
}
bool flag(int argc, char** argv, const char* k) {
    for (int i = 0; i < argc; ++i) if (!strcmp(argv[i], k)) return true;
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: orinfer model.gguf run|bench ...\n"); return 1; }
    const char* model = argv[1];
    const std::string mode = argv[2];
    const bool eager = flag(argc, argv, "--eager");
    const bool nopf = !flag(argc, argv, "--prefetch");
    const bool nogpf = flag(argc, argv, "--nogprefetch");
    const int pf_kb = atoi(arg(argc, argv, "--pf-kb", "3072"));
    const int ctx = atoi(arg(argc, argv, "--ctx", "4096"));

    if (mode == "encode") {  // [vision] image -> embeddings only (no language model load): timing and dumps
        //   orinfer M encode --image F [--mmproj P] [--vision-encoder native|mtmd] [--image-max-tokens N] [--reps R] [--out emb.f32]
        if (!fe::init(model)) { fprintf(stderr, "tokenizer load failed\n"); return 1; }
        std::string mp = arg(argc, argv, "--mmproj", "");
        if (mp.empty()) { const std::string s(model); const size_t sl = s.rfind('/'); mp = (sl == std::string::npos ? "" : s.substr(0, sl + 1)) + "mmproj-Inkling-2-Mini-Q8_0.gguf"; }
        vis::Options o;
        o.backend = std::string(arg(argc, argv, "--vision-encoder", "native")) == "mtmd" ? vis::Backend::MTMD : vis::Backend::NATIVE;
        o.max_tokens = atoi(arg(argc, argv, "--image-max-tokens", "0"));
        if (!vis::init(mp.c_str(), o)) return 1;
        const int reps = atoi(arg(argc, argv, "--reps", "1"));
        vis::Image im; std::string err;
        printf("%s encoder:", o.backend == vis::Backend::MTMD ? "mtmd" : "native");
        for (int r = 0; r < reps; ++r) {
            if (!vis::encode_file(arg(argc, argv, "--image", ""), im, &err, atoi(arg(argc, argv, "--cap", "0")))) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
            printf(" %.1f", im.encode_ms);
        }
        printf(" ms | %dx%d px -> %dx%d grid = %d tokens\n", im.src_w, im.src_h, im.grid_x, im.grid_y, im.rows);
        if (const char* op = arg(argc, argv, "--out")) { FILE* f = fopen(op, "wb"); fwrite(im.emb.data(), 4, im.emb.size(), f); fclose(f); }
        return 0;
    }
    if (mode == "gen" || mode == "chat") {
        // text in, streamed text out. gen: one prompt (-p TEXT or --prompt-file F; --raw = no chat format);
        // chat: interactive, one user line per turn, the KV/conv state carries over between turns.
        if (!fe::init(model)) { fprintf(stderr, "tokenizer load failed\n"); return 1; }
        const int n_gen = atoi(arg(argc, argv, "--n", "1024"));
        const int gctx = atoi(arg(argc, argv, "--ctx", "8192"));
        const bool raw = flag(argc, argv, "--raw"), show_ids = flag(argc, argv, "--ids");
        const std::string effort = arg(argc, argv, "--effort", "0.9"), system = arg(argc, argv, "--system", "");
        fe::Sampler smp;
        smp.temp = (float) atof(arg(argc, argv, "--temp", "0"));
        smp.top_k = atoi(arg(argc, argv, "--top-k", "40"));
        smp.top_p = (float) atof(arg(argc, argv, "--top-p", "0.95"));
        smp.rng.seed((unsigned) atoi(arg(argc, argv, "--seed", "1")));
        std::string prompt = arg(argc, argv, "-p", "");
        if (const char* pf = arg(argc, argv, "--prompt-file")) { FILE* f = fopen(pf, "rb"); char b[65536]; size_t n = fread(b, 1, sizeof b, f); fclose(f); prompt.assign(b, n); }
        Engine eng(model, gctx, false);
        eng.alloc_prefill(ink::PF_TMAX, 1, false);
        eng.reset();
        eng.capture();
        // [vision] --image F (repeatable; gen: all go before the text, chat: attached to the first turn),
        // --mmproj F (default: mmproj-Inkling-2-Mini-Q8_0.gguf next to the model), --image-max-tokens N.
        // In chat, a line "/image F" attaches an image to the next turn.
        std::vector<std::string> img_paths;
        for (int i = 3; i < argc - 1; ++i) if (!strcmp(argv[i], "--image")) img_paths.push_back(argv[i + 1]);
        std::string mmproj = arg(argc, argv, "--mmproj", "");
        if (mmproj.empty()) {
            const std::string mp(model);
            const size_t sl = mp.rfind('/');
            mmproj = (sl == std::string::npos ? std::string() : mp.substr(0, sl + 1)) + "mmproj-Inkling-2-Mini-Q8_0.gguf";
        }
        vis::Options vopt;
        vopt.backend = std::string(arg(argc, argv, "--vision-encoder", "native")) == "mtmd" ? vis::Backend::MTMD : vis::Backend::NATIVE;
        vopt.max_tokens = atoi(arg(argc, argv, "--image-max-tokens", "0"));
        vopt.verbose = flag(argc, argv, "--vision-verbose");
        auto load_image = [&](const std::string& p, vis::Image& im) -> bool {
            if (!vis::ready() && !vis::init(mmproj.c_str(), vopt)) return false;
            std::string err;
            if (!vis::encode_file(p, im, &err)) { fprintf(stderr, "[image %s: %s]\n", p.c_str(), err.c_str()); return false; }
            fprintf(stderr, "[image %s: %dx%d px -> %dx%d grid = %d tokens, encode %.0f ms]\n", p.c_str(), im.src_w, im.src_h,
                    im.grid_x, im.grid_y, im.rows, im.encode_ms);
            return true;
        };
        int pos = 0;
        std::vector<int> gen_ids;
        const char* dump_seq = arg(argc, argv, "--dump-seq");  // DIR: write each turn's seq.i32 / emb.f32 (vref layout)
        int turn_no = 0;
        auto turn = [&](const mm::Seq& q) -> int {
            const int n = q.size();
            if (dump_seq) {
                const std::string b = std::string(dump_seq) + "/turn" + std::to_string(turn_no);
                FILE* f = fopen((b + ".seq.i32").c_str(), "wb"); fwrite(q.toks.data(), 4, q.toks.size(), f); fclose(f);
                f = fopen((b + ".emb.f32").c_str(), "wb"); fwrite(q.emb.data(), 4, q.emb.size(), f); fclose(f);
            }
            ++turn_no;
            if (pos + n + 1 >= gctx) { fprintf(stderr, "\n[context full]\n"); return -2; }
            const int chunk = std::min(n, ink::PF_TMAX);  // measured: the largest chunk is fastest
            auto t0 = std::chrono::steady_clock::now();
            eng.prefill_seq(q, pos, chunk, nullptr);
            auto t1 = std::chrono::steady_clock::now();
            pos += n;
            int last = -1, ng = 0;
            std::vector<float> lg(smp.temp > 0 ? VOCAB : 0);
            for (; ng < n_gen && pos < gctx - 1; ++ng) {
                int tok;
                CK(cudaStreamSynchronize(eng.st));  // the decode graph runs on a non-blocking stream
                if (smp.temp > 0) {
                    CK(cudaMemcpy(lg.data(), eng.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
                    tok = smp.sample(lg.data(), VOCAB);
                    CK(cudaMemcpy(eng.s.tok, &tok, 4, cudaMemcpyHostToDevice));
                } else {
                    CK(cudaMemcpy(&tok, eng.s.pred, 4, cudaMemcpyDeviceToHost));  // argmax also set s.tok
                }
                gen_ids.push_back(tok);
                if (fe::is_eog(tok)) { last = tok; break; }
                fputs(fe::piece(tok).c_str(), stdout); fflush(stdout);
                eng.step(false);
                ++pos;
            }
            CK(cudaStreamSynchronize(eng.st));
            auto t2 = std::chrono::steady_clock::now();
            const double ps = std::chrono::duration<double>(t1 - t0).count(), ds = std::chrono::duration<double>(t2 - t1).count();
            fprintf(stderr, "\n[prefill %d tokens (%d image) in %.2f s = %.1f tok/s | decode %d tokens in %.2f s = %.1f tok/s | ctx %d]\n",
                    n, q.rows(), ps, n / ps, ng, ds, ng / std::max(ds, 1e-9), pos);
            if (show_ids) { printf("\n[ids]"); for (int t : gen_ids) printf(" %d", t); printf("\n"); fflush(stdout); }
            gen_ids.clear();
            return last;
        };
        auto text_seq = [](const std::string& text, bool add_special) { mm::Seq q; q.toks = fe::tokenize(text, add_special); return q; };
        std::vector<vis::Image> pend_imgs;  // images attached to the next user turn
        for (auto& p : img_paths) { pend_imgs.emplace_back(); if (!load_image(p, pend_imgs.back())) return 1; }
        auto image_turn = [&](const std::string& text, bool first, int prefix) {
            std::vector<vis::Part> parts;
            for (auto& im : pend_imgs) { vis::Part p; p.image = &im; parts.push_back(p); }
            if (!text.empty()) { vis::Part p; p.text = text; parts.push_back(p); }
            mm::Seq q;
            vis::append_user_turn(q, parts, first, system, effort, prefix);
            pend_imgs.clear();
            return q;
        };
        if (mode == "gen") {
            if (raw && !pend_imgs.empty()) { fprintf(stderr, "--raw does not take --image\n"); return 1; }
            turn(raw ? text_seq(prompt, true) : pend_imgs.empty() ? text_seq(fe::chat_turn(prompt, true, system, effort), true)
                                                                  : image_turn(prompt, true, -1));
            return 0;
        }
        std::string line; bool first = true; int pending = -1;
        fprintf(stderr, "chat: one line per turn, empty line or EOF to quit; \"/image PATH\" attaches an image to the next turn\n");
        while (true) {
            fprintf(stderr, "\n> "); fflush(stderr);
            if (!std::getline(std::cin, line) || (line.empty() && pend_imgs.empty())) break;
            if (line.rfind("/image ", 0) == 0) {
                pend_imgs.emplace_back();
                if (!load_image(line.substr(7), pend_imgs.back())) pend_imgs.pop_back();
                continue;
            }
            if (pend_imgs.empty()) {
                std::string text = (pending >= 0 ? fe::piece(pending) : std::string()) + fe::chat_turn(line, first, system, effort);
                pending = turn(text_seq(text, first));
            } else {
                pending = turn(image_turn(line, first, pending));
            }
            first = false;
            if (pending == -2) break;
        }
        return 0;
    }
    if (mode == "run") {
        const auto toks = read_i32(arg(argc, argv, "--tokens"));
        const int n = std::min<int>(atoi(arg(argc, argv, "--n", "1000000")), toks.size());
        const char* dumpdir = arg(argc, argv, "--dump");
        const char* forcedir = arg(argc, argv, "--force");
        const char* logits_path = arg(argc, argv, "--logits");
        const int gen = atoi(arg(argc, argv, "--gen", "0"));
        if (dumpdir) mkdir(dumpdir, 0775);
        Engine eng(model, std::max(ctx, n + gen + 16), dumpdir != nullptr);
        std::vector<std::vector<int>> forced(NSLOT);
        if (forcedir) {
            eng.enable_forced();
            for (int sl = 0; sl < NSLOT; ++sl) forced[sl] = read_i32(std::string(forcedir) + "/ffn_moe_topk-" + std::to_string(sl) + ".c0.i32");
        }
        eng.prefetch = !nopf; eng.gprefetch = !nogpf; eng.pf_bytes = (size_t) pf_kb << 10;
        eng.reset();
        if (!eager) eng.capture();
        const int pchunk = atoi(arg(argc, argv, "--prefill", "0"));
        if (pchunk > 0) {  // prompt through the chunk path, then greedy decode
            eng.alloc_prefill(pchunk, logits_path ? pchunk : 1, dumpdir != nullptr);
            if (forcedir) {
                if (n > pchunk) { fprintf(stderr, "--force with --prefill needs one chunk\n"); return 1; }
                std::vector<int> f((size_t) NSLOT * n * TOPK);
                for (int sl = 0; sl < NSLOT; ++sl) for (int i = 0; i < n * TOPK; ++i) f[(size_t) sl * n * TOPK + i] = forced[sl][i];
                eng.P.forced = dalloc<int>(f.size());
                CK(cudaMemcpy(eng.P.forced, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
            }
            std::vector<float> lgall(logits_path ? (size_t) n * VOCAB : 0);
            mm::Seq q;  // [vision] --emb F: rows for the negative ids of --tokens (vref's seq.i32 / emb.f32)
            q.toks.assign(toks.begin(), toks.begin() + n);
            if (const char* ef = arg(argc, argv, "--emb")) {
                FILE* f = fopen(ef, "rb");
                if (!f) { fprintf(stderr, "cannot open %s\n", ef); return 1; }
                fseek(f, 0, SEEK_END); q.emb.resize(ftell(f) / 4); fseek(f, 0, SEEK_SET);
                if (fread(q.emb.data(), 4, q.emb.size(), f) != q.emb.size()) return 1;
                fclose(f);
                printf("input embeddings: %d rows\n", q.rows());
            }
            auto t0 = std::chrono::steady_clock::now();
            eng.prefill_seq(q, 0, pchunk, logits_path ? lgall.data() : nullptr);
            auto t1 = std::chrono::steady_clock::now();
            printf("prefill %d tokens (chunk %d) in %.3f s = %.1f tok/s (incl. logits copies)\n", n, pchunk,
                   std::chrono::duration<double>(t1 - t0).count(), n / std::chrono::duration<double>(t1 - t0).count());
            FILE* lfp = nullptr;
            if (logits_path) { lfp = fopen(logits_path, "wb"); fwrite(lgall.data(), 4, lgall.size(), lfp); }
            if (dumpdir) {
                if (n > pchunk) { fprintf(stderr, "--dump with --prefill needs one chunk\n"); return 1; }
                std::vector<float> d((size_t) NSLOT * n * E);
                CK(cudaMemcpy(d.data(), eng.P.dump, d.size() * 4, cudaMemcpyDeviceToHost));
                for (int sl = 0; sl < NSLOT; ++sl) {
                    FILE* f = fopen((std::string(dumpdir) + "/l_out-" + std::to_string(sl) + ".f32").c_str(), "wb");
                    fwrite(d.data() + (size_t) sl * n * E, 4, (size_t) n * E, f); fclose(f);
                }
            }
            for (int g = 0; g <= gen; ++g) {
                int pred;
                CK(cudaMemcpy(&pred, eng.s.pred, 4, cudaMemcpyDeviceToHost));
                printf("gen %d: %d\n", g, pred);
                if (g < gen) {
                    eng.step(eager); CK(cudaStreamSynchronize(eng.st));
                    if (lfp) { std::vector<float> l(VOCAB); CK(cudaMemcpy(l.data(), eng.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost)); fwrite(l.data(), 4, VOCAB, lfp); }
                }
            }
            if (lfp) fclose(lfp);
            return 0;
        }
        for (int i = 0; i < n; ++i)
            if (toks[i] < 0) { fprintf(stderr, "embedding inputs need the chunk path (--prefill C)\n"); return 1; }
        std::vector<std::vector<float>> dump(NSLOT);
        std::vector<float> lg(VOCAB), rn(E);
        FILE* lf = logits_path ? fopen(logits_path, "wb") : nullptr;
        std::vector<float> rnall;
        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < n + gen; ++t) {
            if (t < n) CK(cudaMemcpyAsync(eng.s.tok, &toks[t], 4, cudaMemcpyHostToDevice, eng.st));
            if (forcedir && t < n) {
                std::vector<int> f(NSLOT * TOPK);
                for (int sl = 0; sl < NSLOT; ++sl) for (int k = 0; k < TOPK; ++k) f[sl * TOPK + k] = forced[sl][t * TOPK + k];
                CK(cudaMemcpyAsync(eng.s.forced, f.data(), f.size() * 4, cudaMemcpyHostToDevice, eng.st));
            }
            eng.step(eager);
            int pred;
            CK(cudaMemcpyAsync(&pred, eng.s.pred, 4, cudaMemcpyDeviceToHost, eng.st));
            if (lf) CK(cudaMemcpyAsync(lg.data(), eng.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, eng.st));
            if (dumpdir) {
                std::vector<float> d((size_t) NSLOT * E);
                CK(cudaMemcpyAsync(d.data(), eng.s.dump, d.size() * 4, cudaMemcpyDeviceToHost, eng.st));
                CK(cudaMemcpyAsync(rn.data(), eng.s.resnorm, E * 4, cudaMemcpyDeviceToHost, eng.st));
                CK(cudaStreamSynchronize(eng.st));
                for (int sl = 0; sl < NSLOT; ++sl) dump[sl].insert(dump[sl].end(), d.begin() + (size_t) sl * E, d.begin() + (size_t) (sl + 1) * E);
                rnall.insert(rnall.end(), rn.begin(), rn.end());
            }
            CK(cudaStreamSynchronize(eng.st));
            if (lf) fwrite(lg.data(), 4, VOCAB, lf);
            if (t >= n - 1 && t < n + gen - 1) printf("gen %d: %d\n", t - n + 1, pred);
            else if (t == n + gen - 1 && gen) printf("gen %d: %d\n", t - n + 1, pred);
        }
        auto t1 = std::chrono::steady_clock::now();
        printf("%d tokens in %.2f s (%.1f ms/token incl. host copies)\n", n + gen, std::chrono::duration<double>(t1 - t0).count(),
               std::chrono::duration<double, std::milli>(t1 - t0).count() / (n + gen));
        if (lf) fclose(lf);
        if (dumpdir) {
            for (int sl = 0; sl < NSLOT; ++sl) {
                FILE* f = fopen((std::string(dumpdir) + "/l_out-" + std::to_string(sl) + ".f32").c_str(), "wb");
                fwrite(dump[sl].data(), 4, dump[sl].size(), f); fclose(f);
            }
            FILE* f = fopen((std::string(dumpdir) + "/result_norm.f32").c_str(), "wb");
            fwrite(rnall.data(), 4, rnall.size(), f); fclose(f);
        }
        return 0;
    }
#ifdef GLUE_PROF
    if (mode == "gprof") {
        Engine eng(model, ctx, false);
        eng.prefetch = false; eng.gprefetch = !nogpf;
        eng.reset();
        int tok0 = 1000;
        CK(cudaMemcpy(eng.s.tok, &tok0, 4, cudaMemcpyHostToDevice));
        for (int i = 0; i < 4; ++i) eng.step(true);
        CK(cudaDeviceSynchronize());
        unsigned long long p[32];
        CK(cudaMemcpyFromSymbol(p, g_prof, sizeof p));
        for (int i = 1; i < 12; ++i) if (p[i] > p[0]) printf("mark %d: +%.2f us\n", i, (p[i] - p[0]) / 1e3);
        return 0;
    }
#endif
    if (mode == "bench" && arg(argc, argv, "--rows")) {  // few-row decode: calls of R rows, logits for every row
        const int R = atoi(arg(argc, argv, "--rows"));
        const int depth = atoi(arg(argc, argv, "--depth", "256"));
        const int calls = atoi(arg(argc, argv, "--calls", "32"));
        const char* lockp = arg(argc, argv, "--lock");
        const int lfd = lockp ? open(lockp, O_RDONLY) : -1;
        auto lock = [&](int how) { if (lfd >= 0) flock(lfd, LOCK_UN), flock(lfd, how); };
        lock(LOCK_SH);
        Engine eng(model, std::max(ctx, depth + R * calls * 2 + 16), false);
        eng.alloc_prefill(std::max(R, 256), std::max(R, 1), false);
        std::vector<int> toks(depth + R * calls * 2);
        uint32_t r = 777u;
        for (auto& t : toks) { r = r * 1664525u + 1013904223u; t = (int) (r % VOCAB); }
        for (int rep = 0; rep < 2; ++rep) {
            eng.reset();
            eng.prefill(toks.data(), depth, 0, 256, nullptr);
            int pos = depth;
            lock(LOCK_EX);
            auto t0 = std::chrono::steady_clock::now();
            for (int c = 0; c < calls; ++c, pos += R) {
                CK(cudaMemcpyAsync(eng.d_pftoks, toks.data() + pos, R * 4, cudaMemcpyHostToDevice, eng.st));
                eng.prefill_chunk(R, pos, 0);
            }
            CK(cudaStreamSynchronize(eng.st));
            auto t1 = std::chrono::steady_clock::now();
            lock(LOCK_SH);
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / calls;
            printf("%srows %d @ depth %d: %.2f ms/call = %.2f ms/row\n", rep ? "" : "warmup ", R, depth, ms, ms / R);
        }
        return 0;
    }
    if (mode == "bench" && arg(argc, argv, "--pp")) {
        const int pp = atoi(arg(argc, argv, "--pp"));
        // default chunk: the whole prompt up to PF_TMAX (measured: the largest chunk is fastest)
        const int chunk = atoi(arg(argc, argv, "--chunk", std::to_string(std::min(pp, ink::PF_TMAX)).c_str()));
        const int depth = atoi(arg(argc, argv, "--depth", "0"));
        const int reps = atoi(arg(argc, argv, "--reps", "3"));
        const char* lockp = arg(argc, argv, "--lock");
        const int lfd = lockp ? open(lockp, O_RDONLY) : -1;
        auto lock = [&](int how) { if (lfd >= 0) flock(lfd, LOCK_UN), flock(lfd, how); };
        lock(LOCK_SH);
        Engine eng(model, std::max(ctx, depth + pp + 16), false);
        eng.alloc_prefill(chunk, 1, false);
        std::vector<int> toks(depth + pp);
        uint32_t r = 12345u;
        for (auto& t : toks) { r = r * 1664525u + 1013904223u; t = (int) (r % VOCAB); }
        if (const char* tf = arg(argc, argv, "--text")) {  // real text tokens instead of random ids
            const auto tt = read_i32(tf);
            for (size_t i = 0; i < toks.size(); ++i) toks[i] = tt[i % tt.size()];
        }
        for (int rep = 0; rep <= reps; ++rep) {
            eng.reset();
            if (depth > 0) eng.prefill(toks.data(), depth, 0, chunk, nullptr);
            lock(LOCK_EX);
            auto t0 = std::chrono::steady_clock::now();
            eng.prefill(toks.data() + depth, pp, depth, chunk, nullptr);
            auto t1 = std::chrono::steady_clock::now();
            lock(LOCK_SH);
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            printf("%spp%d @ depth %d (chunk %d): %.1f ms = %.1f tok/s\n", rep == 0 ? "warmup " : "", pp, depth, chunk, sec * 1e3, pp / sec);
        }
        return 0;
    }
    if (mode == "bench") {
        const int tg = atoi(arg(argc, argv, "--tg", "128"));
        const int depth = atoi(arg(argc, argv, "--depth", "0"));
        const int reps = atoi(arg(argc, argv, "--reps", "3"));
        // --lock FILE: hold it shared while loading / filling the context, exclusive only while timing
        const char* lockp = arg(argc, argv, "--lock");
        const int lfd = lockp ? open(lockp, O_RDONLY) : -1;
        auto lock = [&](int how) { if (lfd >= 0) flock(lfd, LOCK_UN), flock(lfd, how); };
        lock(LOCK_SH);
        Engine eng(model, std::max(ctx, depth + tg + 16), false);
        eng.prefetch = !nopf; eng.gprefetch = !nogpf; eng.pf_bytes = (size_t) pf_kb << 10;
        eng.pf_router = flag(argc, argv, "--pf-router");
        if (!eager) eng.capture();
        int tok0 = 1000;
        for (int r = 0; r < reps + 1; ++r) {
            eng.reset();
            CK(cudaMemcpy(eng.s.tok, &tok0, 4, cudaMemcpyHostToDevice));
            if (r == 0 && depth > 0) {  // warm-up without the (slow) context fill
                for (int i = 0; i < 16; ++i) eng.step(eager);
                CK(cudaStreamSynchronize(eng.st));
                continue;
            }
            for (int i = 0; i < depth; ++i) eng.step(eager);  // fill context (greedy tokens)
            CK(cudaStreamSynchronize(eng.st));
            lock(LOCK_EX);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < tg; ++i) eng.step(eager);
            CK(cudaStreamSynchronize(eng.st));
            auto t1 = std::chrono::steady_clock::now();
            lock(LOCK_SH);
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (r == 0) { printf("warmup: %.2f ms/token\n", ms / tg); continue; }
            printf("tg%d @ depth %d: %.2f ms/token = %.2f tok/s\n", tg, depth, ms / tg, 1000.0 * tg / ms);
        }
        return 0;
    }
    fprintf(stderr, "unknown mode\n");
    return 1;
}
