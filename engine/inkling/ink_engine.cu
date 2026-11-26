// ink_engine.cu — Inkling-2-Mini decode engine for Jetson AGX Orin (sm_87). Token ids in, logits out.
//
//   orinfer <model.gguf> run   --tokens f.i32 --n N [--dump dir] [--force dumpdir] [--logits out.f32] [--gen G] [--eager]
//   orinfer <model.gguf> bench [--tg 128] [--depth D] [--reps 3] [--eager]
#include "ink_kernels.cuh"
#include "ink_prefill.cuh"
#include "ink_verify.cuh"
#include "ink_verify_wide.cuh"
#include "drafter.cuh"
#include "spec_sample.cuh"
#include "../core/lookup.h"
#include "dflash2.cuh"
#include "../core/frontend.h"
#include "ink_chat.h"
#include "mm.h"
#include "vision.h"
#include <iostream>
#include "ink_model.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <functional>
#include <random>
#include <map>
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

// ---- launch by device format: fn(format object, integral_constant<fmt>) for the formats in MASK
constexpr unsigned FM(int f) { return 1u << f; }
constexpr unsigned M_CTRL = FM(F_Q8_0) | FM(F_BF16);
constexpr unsigned M_GU = FM(F_Q4_K) | FM(F_Q5_K) | FM(F_NVFP4) | FM(F_IQ4_XS);
constexpr unsigned M_DN = FM(F_Q5_0) | FM(F_NVFP4) | FM(F_IQ4_NL);
constexpr unsigned M_HEAD = FM(F_Q8_0) | FM(F_Q6_K);
constexpr unsigned M_DENSE_E = FM(F_Q8_0) | FM(F_Q6_K) | FM(F_Q5_K) | FM(F_BF16);
template <int K, unsigned MASK, class Fn>
void with_fmt(const WQ& w, Fn&& fn) {
    using std::integral_constant;
#define WF_CASE(FMV, FT)                                                                                      \
    case FMV:                                                                                                 \
        if constexpr ((MASK & FM(FMV)) != 0) { fn(mv::FT<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]), integral_constant<int, FMV>{}); return; } \
        break;
    switch (w.fmt) {
        WF_CASE(F_Q8_0, FQ8) WF_CASE(F_Q4_K, FQ4K) WF_CASE(F_Q5_0, FQ50) WF_CASE(F_NVFP4, FNV4) WF_CASE(F_Q5_K, FQ5K)
        WF_CASE(F_Q6_K, FQ6K) WF_CASE(F_IQ4_XS, FIQ4XS) WF_CASE(F_IQ4_NL, FIQ4NL) WF_CASE(F_BF16, FBF16)
    }
#undef WF_CASE
    fprintf(stderr, "weight format %s is not supported for this tensor role (K=%d)\n", fmt_name(w.fmt), K);
    exit(1);
}
inline WQ q8w(const Q8M& q) { WQ w; w.fmt = F_Q8_0; w.p[0] = q.codes; w.p[1] = q.scales; w.rows = q.rows; return w; }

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
    // min blocks/SM of k_exp_gu (register cap): 2 measured best for NVFP4 (33.8 vs 32.1 tok/s at 1; 3 spills: 25.0)
    int gu_minb = getenv("ORINFER_GU_MINB") ? atoi(getenv("ORINFER_GU_MINB")) : 2;
    size_t pf_bytes = 3u << 20;

    cudaEvent_t next_ev() { if (evi == ev.size()) { cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); ev.push_back(e); } return ev[evi++]; }
    cudaEvent_t join_ev = nullptr;
    // speculative decoding (spec.cuh): extra kernels after k_glue_a of visit vi / the final glue (vi = NVISIT)
    // in the decode graph, and after k_pf_glue_a / k_pf_final in the chunk path; empty = the graphs as before
    std::function<void(int)> tok_hook;
    std::function<void(int, int, const pf::PFinal*)> chunk_hook;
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
        s.actA = dalloc<int8_t>(3 * ACT_E); s.actO = dalloc<int8_t>(ACT_O); s.actX = dalloc<int8_t>(ACT_E); s.actC = dalloc<int8_t>(4 * ACT_C); s.ctlf = dalloc<float>(4 * 2 * E);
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
            if (tok_hook) tok_hook((int) vi);

            if (looped) {
                with_fmt<2 * E, M_CTRL>(L.ctrl_down, [&](auto f, auto) {
                    using F = decltype(f); constexpr int R = mv::rpw_for(F::CPR);
                    if constexpr (mv::F32Act<F>::value)  // one warp per block: 96 blocks (8 warps per block left 12 blocks: 65 us)
                        k_mvf<F, 2 * E, R, 1><<<192 / R, 32, 0, st>>>(f, 192, 64, 128, s.ctlf, s.ctlf + 2 * E, s.ctlf + 4 * E, s.cd);
                    else k_mv<F, 2 * E, R, 8><<<192 / R / 8, 256, 0, st>>>(f, 192, 64, 128, s.actC, s.actC + ACT_C, s.actC + 2 * ACT_C, s.cd);
                });
                with_fmt<CTRL_R, M_CTRL>(L.ctrl_gf, [&](auto f, auto) {
                    using F = decltype(f); constexpr int R = mv::rpw_for(F::CPR), G = R == 8 ? 4 : 2;
                    k_ctrl_gf<F, 24, G><<<3 * 2 * E / R / 24 / G, GT, 0, st>>>(f, 0, 3, s, ga.norm_w[0], ga.norm_w[1], ga.norm_w[2]);
                });
            }
            const CatLayout cl = cat_layout(v.il);
            join();
            {
                const bool same = swa && !looped;
                SegP sp{};
                sp.nseg = L.nseg;
                int blk = 0; unsigned set = 0;
                int order[MAX_SEG], no = 0;  // BF16 segments (slow one-row-per-warp path) get the first blocks: no tail
                for (int i = 0; i < L.nseg; ++i) if (L.seg[i].w.fmt == F_BF16) order[no++] = i;
                for (int i = 0; i < L.nseg; ++i) if (L.seg[i].w.fmt != F_BF16) order[no++] = i;
                for (int k = 0; k < L.nseg; ++k) {
                    const int i = k;
                    const CatSeg& c = L.seg[order[k]];
                    const int per = seg_rpw(c.w.fmt, E) * 8;
                    sp.blk0[i] = blk; sp.row0[i] = c.row0; sp.act[i] = c.act; sp.w[i] = c.w;
                    blk += (c.rows + per - 1) / per;
                    set |= 1u << c.w.fmt;
                }
                sp.blk0[L.nseg] = blk;
                sp.a[0] = s.actA; sp.a[1] = same ? s.actA : s.actA + ACT_E; sp.a[2] = same ? s.actA : s.actA + 2 * ACT_E;
                sp.y = s.proj;
                if ((set & ~SEG_Q8) == 0) k_mv_seg<8, SEG_Q8><<<blk, 256, 0, st>>>(sp);
                else if ((set & ~SEG_Q8B) == 0) k_mv_seg<8, SEG_Q8B><<<blk, 256, 0, st>>>(sp);
                else if ((set & ~SEG_Q8B6) == 0) k_mv_seg<8, SEG_Q8B6><<<blk, 256, 0, st>>>(sp);
                else if ((set & ~SEG_ALL) == 0) k_mv_seg<8, SEG_ALL><<<blk, 256, 0, st>>>(sp);
                else { fprintf(stderr, "attention projection format not supported\n"); exit(1); }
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
                with_fmt<2 * E, M_CTRL>(wq_rows(L.ctrl_down, 2 * E, 192), [&](auto f, auto) {
                    using F = decltype(f); constexpr int R = mv::rpw_for(F::CPR);
                    if constexpr (mv::F32Act<F>::value) {
                        const float* a = s.ctlf + 6 * E;
                        k_mvf<F, 2 * E, R, 1><<<64 / R, 32, 0, st>>>(f, 64, 64, 64, a, a, a, s.cd + 192);
                    } else k_mv<F, 2 * E, R, 8><<<64 / R / 8, 256, 0, st>>>(f, 64, 64, 64, s.actC + 3 * ACT_C, s.actC + 3 * ACT_C, s.actC + 3 * ACT_C, s.cd + 192);
                });
                with_fmt<CTRL_R, M_CTRL>(L.ctrl_gf, [&](auto f, auto) {
                    using F = decltype(f); constexpr int R = mv::rpw_for(F::CPR), G = R == 8 ? 2 : 1;
                    k_ctrl_gf<F, 24, G><<<2 * E / R / 24 / G, GT, 0, st>>>(f, 3, 1, s, L.ffn_norm, nullptr, nullptr);
                });
            }
            join();
            k_router<<<ROUTER_BLOCKS, 192, 0, st>>>(L.router, L.exp_b, s, v.slot);
            if (gprefetch && vi + 1 < visits.size()) fork_any(glue_inputs(vi + 1), 4);
            with_fmt<E, M_GU>(L.gu, [&](auto f, auto) {
                const dim3 g(2 * FF / 4 / GU_NW, TOPK);
                if (gu_minb == 2) k_exp_gu<decltype(f), 2><<<g, GU_NW * 32, 0, st>>>(f, s.actX, s.ids, s.actD, L.gu.es);
                else if (gu_minb == 3) k_exp_gu<decltype(f), 3><<<g, GU_NW * 32, 0, st>>>(f, s.actX, s.ids, s.actD, L.gu.es);
                else k_exp_gu<decltype(f)><<<g, GU_NW * 32, 0, st>>>(f, s.actX, s.ids, s.actD, L.gu.es);
            });
            with_fmt<FF, M_DN>(L.dn, [&](auto f, auto) {
                k_exp_dn<decltype(f), 4><<<dim3(E / 8 / 4, TOPK), 128, 0, st>>>(f, s.ids, s.actD, s.dn, L.dn.es);
            });
            join();
        }
        GlueF gf{};
        gf.prev_conv_w = m.L[visits.back().il].ffn_post_conv; gf.prev_slot = visits.back().slot;
        gf.blk[0] = s.nb + B0 * E; gf.blk[1] = s.nb + B6 * E; gf.blk[2] = s.nb + (B12 + 2) * E; gf.blk[3] = s.nb + B18 * E;
        gf.query = m.out_res_query; gf.norm = m.out_norm;
        k_glue_final<<<1, GT, 0, st>>>(s, gf);
        if (tok_hook) tok_hook(NVISIT);
        with_fmt<E, M_HEAD>(m.head, [&](auto f, auto) {
            using F = decltype(f); constexpr int R = mv::rpw_for(F::CPR);
            k_head<F, 8><<<VOCAB_ROWS / R / 8, 256, 0, st>>>(f, s.actH, s.logits);
        });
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
    float* d_pfemb = nullptr;  // [vision] = P.emb
    bool simt_attn = getenv("ORINFER_SIMT_ATTN") != nullptr;

    // concurrent GEMMs inside a chunk (independent launches of different shapes/formats on side streams, joined
    // before their consumer; captured into the chunk graph as parallel branches). Launch order and arithmetic per
    // launch are unchanged, so results are identical. ORINFER_PF_NOCONC=1 disables it (A/B).
    bool pf_conc = getenv("ORINFER_PF_NOCONC") == nullptr;
    bool pf_router1 = getenv("ORINFER_PF_ROUTER1") != nullptr;  // the one-kernel router (A/B)
    cudaStream_t cs = nullptr;      // stream of dense()/gemm() launches; nullptr = st
    cudaStream_t pfs[3] = {};
    cudaEvent_t pfev[96] = {}; int pfevi = 0;
    cudaStream_t ls() const { return cs ? cs : st; }
    cudaEvent_t pf_event() { cudaEvent_t e = pfev[pfevi]; pfevi = (pfevi + 1) % 96; return e; }
    void pf_fork(int n) { cudaEvent_t e = pf_event(); CK(cudaEventRecord(e, st)); for (int i = 0; i < n; ++i) CK(cudaStreamWaitEvent(pfs[i], e, 0)); }
    void pf_join(int n) { for (int i = 0; i < n; ++i) { cudaEvent_t e = pf_event(); CK(cudaEventRecord(e, pfs[i])); CK(cudaStreamWaitEvent(st, e, 0)); } }

    void alloc_prefill(int tmax, int tlog, bool dump) {
        using namespace pf;
        if (!pfs[0]) {
            for (auto& x : pfs) CK(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
            for (auto& e : pfev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
        pf_tmax = tmax; pf_tlog = tlog;
        const size_t T = tmax, TE = T * E;
        P.cur = dalloc<float>(TE); P.inpsa = dalloc<float>(TE); P.ffn_inp = dalloc<float>(TE); P.prelude = dalloc<float>(TE);
        P.nb = dalloc<float>(6 * TE); P.po = dalloc<float>(2 * TE);
        P.in4 = dalloc<float>(4 * TE); P.msg = dalloc<float>(4 * TE); P.ctl = dalloc<float>(4 * TE);
        P.xh = dalloc<half>(3 * TE); P.ch = dalloc<half>(4 * T * 2 * E);
        P.cd = dalloc<float>(T * 256); P.cdh = dalloc<half>(T * 256); P.gf = dalloc<float>(T * 4 * 2 * E);
        P.Y = dalloc<float>(T * YLD); P.q = dalloc<float>(T * QD); P.r = dalloc<float>(T * H * NREL); P.sk = dalloc<float>(T * H);
        P.oh = dalloc<half>(T * QD); P.oo = dalloc<float>(TE); P.xf = dalloc<float>(TE); P.xhf = dalloc<half>(TE);
        P.ids = dalloc<int>(T * TOPK); P.wts = dalloc<float>(T * TOPK); P.rp = dalloc<float>(T * NEXP);
        P.perm = dalloc<int>(T * TOPK); P.pidx = dalloc<int>(T * TOPK); P.jobs = dalloc<int4>(T * TOPK / 16 + NEXP + 1); P.njobs = dalloc<int>(1);
        P.act = dalloc<half>(T * TOPK * FF); P.dout = dalloc<float>(T * TOPK * E); P.yraw = dalloc<float>(TE);
        P.rh = dalloc<half>((size_t) tlog * E); P.resnorm = dalloc<float>((size_t) tlog * E);
        P.logits = dalloc<float>((size_t) tlog * VOCAB);
        P.dump = dump ? dalloc<float>((size_t) NSLOT * TE) : nullptr;
        P.forced = nullptr;
        d_pftoks = dalloc<int>(T);
        P.toks = d_pftoks;
        // [vision] one fixed buffer for a chunk's image rows: every captured chunk graph holds this pointer, and
        // whether a position is an image row is read from the ids on the device (k_pf_glue_a), so the same graph
        // serves text, image and mixed chunks
        d_pfemb = dalloc<float>(TE);
        P.emb = d_pfemb;
        CK(cudaFuncSetAttribute(pf::k_pf_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf::FA_SMEM));
        P.dpos = s.pos;
        q8x = dalloc<int8_t>((size_t) pf::SR * pf::act_bytes(2 * E));
        q8act = dalloc<int8_t>((size_t) pf::SR * TOPK * pf::act_bytes(FF));
        prep_gemms();
        CK(cudaDeviceSynchronize());  // dalloc zeroes on the legacy stream; the chunk kernels run on the non-blocking st
        printf("prefill scratch for chunks of %d tokens (%d logit rows)\n", tmax, tlog);
    }

    // few-row calls (T <= 8): q8_1 activations + the decode formats' dp4a dots (ORINFER_FEW_F16=1: the earlier f16 kernels)
    bool fewq8 = getenv("ORINFER_FEW_F16") == nullptr;
    int8_t *q8x = nullptr, *q8act = nullptr;  // [8][act_bytes(2E)], [64][act_bytes(FF)]
    template <class F, int K, int RPW, int NW>
    void launch_rows(const F& f, const pf::RowP& p, int T, dim3 grid) {
        if (T <= 2) pf::k_rows<F, K, RPW, NW, 2><<<grid, NW * 32, 0, st>>>(f, p);
        else if (T <= 4) pf::k_rows<F, K, RPW, NW, 4><<<grid, NW * 32, 0, st>>>(f, p);
        else pf::k_rows<F, K, RPW, NW, 8><<<grid, NW * 32, 0, st>>>(f, p);
    }
    template <int FMT, int K>
    static void gemm_attr() {
        static bool attr = false;  // per instantiation: > 48 KiB dynamic shared memory
        if (!attr) {
            CK(cudaFuncSetAttribute(pf::k_gemm<FMT, K, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf::gemm_smem(16)));
            CK(cudaFuncSetAttribute(pf::k_gemm32<FMT, K>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf::gemm_smem(32)));
            CK(cudaFuncSetAttribute(pf::k_gemm<FMT, K, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf::gemm_smem(64)));
            CK(cudaFuncSetAttribute(pf::k_gemm<FMT, K, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf::gemm_smem(128)));
            attr = true;
        }
    }
    // token tile of the chunk GEMMs for a chunk of T tokens (dense: per launch; experts: also the job size of
    // k_pf_group). ORINFER_PF_BN / ORINFER_PF_BNX override (tuning).
    // (measured, tools/pp_sweep.sh, UD file, random ids and text; /data/orinfer-prefill-ref/sweep_*.log)
    int bn_dense(int T) const {
        static const int o = getenv("ORINFER_PF_BN") ? atoi(getenv("ORINFER_PF_BN")) : 0;
        if (o) return o;
        return T < 64 ? 16 : 64;
    }
    int bn_exp(int T) const {
        static const int o = getenv("ORINFER_PF_BNX") ? atoi(getenv("ORINFER_PF_BNX")) : 0;
        if (o) return o;
        return T <= 160 ? 16 : T <= 320 ? 32 : 64;
    }
    // set the attribute of every GEMM this model uses before any capture
    void prep_gemms() {
        auto e = [](auto, auto tag) { gemm_attr<decltype(tag)::value, E>(); };
        for (int il = 0; il < NPHYS; ++il) {
            const Layer& L = m.L[il];
            for (int i = 0; i < L.nseg; ++i) with_fmt<E, M_DENSE_E>(L.seg[i].w, e);
            if (L.ctrl_down.fmt != F_NONE) {
                with_fmt<2 * E, M_CTRL>(L.ctrl_down, [](auto, auto tag) { gemm_attr<decltype(tag)::value, 2 * E>(); });
                with_fmt<CTRL_R, M_CTRL>(L.ctrl_gf, [](auto, auto tag) { gemm_attr<decltype(tag)::value, CTRL_R>(); });
            }
            with_fmt<E, M_GU>(L.gu, e);
            with_fmt<FF, M_DN>(L.dn, [](auto, auto tag) { gemm_attr<decltype(tag)::value, FF>(); });
        }
        gemm_attr<F_Q8_0, QD>();
        with_fmt<E, M_HEAD>(m.head, e);
    }
    // fragment-direct GEMM (k_gemm_fd): ORINFER_PF_FD = 0 off, 1 every token tile it has, 2 experts only, 3 dense only,
    // 4 (default) only for 16-token tiles (measured: it wins there; the A-tile kernel wins at 32 and 64 tokens)
    int pf_fd = getenv("ORINFER_PF_FD") ? atoi(getenv("ORINFER_PF_FD")) : 4;
    static constexpr int fd_ns(int bn) { return bn == 64 ? 2 : 4; }  // pipeline stages of k_gemm_fd per token tile
    template <int FMT, int K, int BN_>
    static void fd_attr() {
        static bool attr = false;
        if (!attr) { CK(cudaFuncSetAttribute(pf::k_gemm_fd<FMT, K, BN_, fd_ns(BN_)>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf::fd_smem<FMT, K, BN_, fd_ns(BN_)>())); attr = true; }
    }
    template <int FMT, int K, int BN_>
    void fd_launch(const pf::GemmP& g, dim3 grid) {
        fd_attr<FMT, K, BN_>();
        pf::k_gemm_fd<FMT, K, BN_, fd_ns(BN_)><<<grid, pf::FD_T, pf::fd_smem<FMT, K, BN_, fd_ns(BN_)>(), ls()>>>(g);
    }
    template <int FMT, int K>
    bool gemm_fd(const pf::GemmP& g, dim3 grid, int bn) {
        if constexpr (pf::HasFD<FMT>::value) {
            if constexpr (K % pf::FD<FMT>::KS == 0) {
                const bool exp = g.jobs != nullptr;
                if (!(pf_fd == 1 || (pf_fd == 2 && exp) || (pf_fd == 3 && !exp) || (pf_fd == 4 && bn == 16))) return false;
                if (bn == 16) { fd_launch<FMT, K, 16>(g, grid); return true; }
                if (bn == 32) { fd_launch<FMT, K, 32>(g, grid); return true; }
                if (bn == 64) { fd_launch<FMT, K, 64>(g, grid); return true; }
            }
        }
        return false;
    }
    template <int FMT, int K>
    void gemm(pf::GemmP g, int gx, int bn) {
        gemm_attr<FMT, K>();
        dim3 grid(gx, (g.M + pf::BM - 1) / pf::BM);
        if (gemm_fd<FMT, K>(g, grid, bn)) return;
        if (bn == 16) pf::k_gemm<FMT, K, 16><<<grid, pf::GT_, pf::gemm_smem(16), ls()>>>(g);
        else if (bn == 32) pf::k_gemm32<FMT, K><<<grid, pf::GT_, pf::gemm_smem(32), ls()>>>(g);
        else if (bn == 128) pf::k_gemm<FMT, K, 128><<<grid, pf::GT_, pf::gemm_smem(128), ls()>>>(g);
        else pf::k_gemm<FMT, K, 64><<<grid, pf::GT_, pf::gemm_smem(64), ls()>>>(g);
    }
    // dense weight product Y[t][m] = W[row0 + m] . X[t] for t < T, any supported format; few rows -> skinny kernels
    template <int K, unsigned MASK>
    void dense_k(const WQ& w, int M, const half* X, int ldx, int T, float* Y, int ldy, int epi) {
        with_fmt<K, MASK>(w, [&](auto f, auto tag) {
            using F = decltype(f);
            constexpr int FMT = decltype(tag)::value;
            if constexpr (FMT != F_BF16) {  // BF16 (small tensors) always takes the GEMM
                if (T <= pf::SR && fewq8) {
                    constexpr int R = mv::rpw_for(F::CPR), NW = 4;
                    pf::k_q8rows<<<dim3(T, K / 32), 32, 0, st>>>(X, ldx, K, q8x);
                    pf::RowP p{};
                    p.M = M; p.A = q8x; p.nr = T; p.Y = Y; p.ldy = ldy; p.epi = epi;
                    launch_rows<F, K, R, NW>(f, p, T, dim3((M / R + NW - 1) / NW));
                    return;
                }
                if (T <= pf::SR) {
                    constexpr int R = mv::rpw_for(F::CPR), NW = 4;
                    pf::SkP p{};
                    p.row0 = 0; p.M = M; p.X = X; p.ldx = ldx; p.nr = T; p.Y = Y; p.ldy = ldy; p.epi = epi;
                    pf::k_skinny<F, K, R, NW><<<(M / R + NW - 1) / NW, NW * 32, 0, st>>>(f, p);
                    return;
                }
            }
            pf::GemmP g{};
            g.p0 = w.p[0]; g.p1 = w.p[1]; g.p2 = w.p[2]; g.p3 = w.p[3];
            g.row0 = 0; g.M = M; g.X = X; g.ldx = ldx; g.T = T; g.Y = Y; g.ldy = ldy; g.epi = epi;
            const int bn = bn_dense(T);
            gemm<FMT, K>(g, (T + bn - 1) / bn, bn);
        });
    }
    void dense(const WQ& w0, int K, long row0, int M, const half* X, int ldx, int T, float* Y, int ldy, int epi = pf::EPI_F32) {
        const WQ w = wq_rows(w0, K, row0);
        if (K == E) dense_k<E, M_DENSE_E>(w, M, X, ldx, T, Y, ldy, epi);
        else if (K == QD) dense_k<QD, FM(F_Q8_0)>(w, M, X, ldx, T, Y, ldy, epi);
        else if (K == 2 * E) dense_k<2 * E, M_CTRL>(w, M, X, ldx, T, Y, ldy, epi);
        else if (K == CTRL_R) dense_k<CTRL_R, M_CTRL>(w, M, X, ldx, T, Y, ldy, epi);
        else { fprintf(stderr, "bad K\n"); exit(1); }
    }

    // ---- chunk graphs: one executable graph per (T, logits for every row or the last only), captured on first
    // use and cached; every launch reads the position from s.pos and advances it by T
    bool pf_graphs = getenv("ORINFER_PF_EAGER") == nullptr;
    std::map<int, cudaGraphExec_t> chunk_graphs;
    std::vector<int> chunk_order;
    double capture_ms = 0; int captures = 0;
    static constexpr size_t MAX_CHUNK_GRAPHS = 48;
    size_t max_chunk_graphs = getenv("ORINFER_PF_GCACHE") ? (size_t) atoi(getenv("ORINFER_PF_GCACHE")) : MAX_CHUNK_GRAPHS;
    static constexpr int PER_CLASS = 8;
    void clear_chunk_graphs() {
        CK(cudaStreamSynchronize(st));
        for (auto& kv : chunk_graphs) CK(cudaGraphExecDestroy(kv.second));
        chunk_graphs.clear(); chunk_order.clear(); chunk_cls.clear();
    }
    // diagnostic (ORINFER_PF_STATS=1 with ORINFER_PF_EAGER=1): distinct experts per visit, summed over chunks
    bool pf_stats = getenv("ORINFER_PF_STATS") != nullptr;
    std::vector<double> st_union = std::vector<double>(NVISIT, 0.0); int st_chunks = 0;
    void count_experts(size_t vi) {
        int nj = 0;
        CK(cudaMemcpyAsync(&nj, P.njobs, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        std::vector<int4> j(nj);
        if (nj) CK(cudaMemcpy(j.data(), P.jobs, nj * sizeof(int4), cudaMemcpyDeviceToHost));
        int u = 0, last = -1;
        for (auto& x : j) if (x.x != last) { ++u; last = x.x; }
        st_union[vi] += u;
        if (vi == 0) ++st_chunks;
    }
    // graph-cache cost split (host ms): capture, instantiate, exec update; updates = misses served by updating an evicted
    // graph of the same kernel sequence instead of instantiating (ORINFER_PF_NOGUPD=1 disables)
    double cap_only_ms = 0, inst_ms = 0, upd_ms = 0; int updates = 0;
    bool pf_gupd = getenv("ORINFER_PF_NOGUPD") == nullptr;
    // chunks of the same class run the same kernel sequence (token tiles and kernel choice depend on T only through
    // these thresholds, rows path below SR), so a cached executable graph of the class can be updated in place
    int chunk_class(int T, int tl_first) const {
        return T <= pf::SR ? T : (bn_dense(T) * 1000 + bn_exp(T) * 10 + (T - tl_first > pf::SR ? 2 : 0) + (tl_first == 0 ? 1 : 0));
    }
    std::map<int, int> chunk_cls;  // key -> class
    void run_chunk(int T, int tl_first) {
        if (!pf_graphs) { enqueue_chunk(T, tl_first); return; }
        const int key = T * 2 + (tl_first == 0 ? 1 : 0);
        auto it = chunk_graphs.find(key);
        if (it == chunk_graphs.end()) {
            auto t0 = std::chrono::steady_clock::now();
            const int cls = chunk_class(T, tl_first);
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            enqueue_chunk(T, tl_first);
            CK(cudaStreamEndCapture(st, &g));
            auto t1 = std::chrono::steady_clock::now();
            cap_only_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            cudaGraphExec_t ex = nullptr;
            // measured per miss: capture 2.1 ms, instantiate 6.3 ms, update 1.6 ms. A class keeps at most
            // PER_CLASS graphs; a miss beyond that (or with the cache full) updates the class's oldest graph in place.
            int ncls = 0; size_t oldest_cls = chunk_order.size();
            for (size_t i = 0; i < chunk_order.size(); ++i)
                if (chunk_cls[chunk_order[i]] == cls) { if (!ncls) oldest_cls = i; ++ncls; }
            if (chunk_graphs.size() >= max_chunk_graphs || (pf_gupd && ncls >= PER_CLASS)) {  // evict (and reuse if same class)
                size_t vi = 0;
                if (pf_gupd && oldest_cls < chunk_order.size()) vi = oldest_cls;
                const int vk = chunk_order[vi], vcls = chunk_cls[vk];
                cudaGraphExec_t old = chunk_graphs[vk];
                chunk_graphs.erase(vk); chunk_cls.erase(vk); chunk_order.erase(chunk_order.begin() + vi);
                bool done = false;
                if (pf_gupd && vcls == cls) {
                    cudaGraphExecUpdateResultInfo info;
                    if (cudaGraphExecUpdate(old, g, &info) == cudaSuccess) { ex = old; done = true; ++updates; }
                    else (void) cudaGetLastError();
                }
                if (!done) { CK(cudaStreamSynchronize(st)); CK(cudaGraphExecDestroy(old)); }
                upd_ms += done ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() : 0.0;
            }
            if (!ex) {
                auto t2 = std::chrono::steady_clock::now();
                CK(cudaGraphInstantiate(&ex, g, 0));
                inst_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
            }
            CK(cudaGraphDestroy(g));
            it = chunk_graphs.emplace(key, ex).first; chunk_order.push_back(key); chunk_cls[key] = cls;
            capture_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ++captures;
        }
        CK(cudaGraphLaunch(it->second, st));
    }
    // few-row call (speculative verify / several sequences later): R tokens already in d_pftoks at position s.pos,
    // logits of every row into P.logits, s.pos += R. One row takes the decode graph (the specialized 1-token path).
    void rows_call(int R) {
        if (R == 1 && graph) {
            CK(cudaMemcpyAsync(s.tok, d_pftoks, 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaGraphLaunch(graph, st));
            CK(cudaMemcpyAsync(P.logits, s.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToDevice, st));
            return;
        }
        run_chunk(R, 0);
    }
    // one chunk of T tokens at positions pos0.. (tokens already in d_pftoks); logits for rows t >= tl_first
    void prefill_chunk(int T, int pos0, int tl_first) {
        pf::k_setpos<<<1, 1, 0, st>>>(s.pos, pos0);
        run_chunk(T, tl_first);
    }
    // the chunk's kernels on st (position from s.pos, which the last kernel advances by T)
    void enqueue_chunk(int T, int tl_first) {
        using namespace pf;
        P.T = T; P.dpos = s.pos;
        const int* pos0 = s.pos;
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
            if (chunk_hook) chunk_hook((int) vi, T, nullptr);
            if (vi > 0) k_ring<<<dim3(8, 3), 256, 0, st>>>(s.conv, visits[vi - 1].slot, pos0, T, 2 * KVD + E, E, P.yraw, E, 0, 0, nullptr, 0);
            if (looped) {
                const bool conc = pf_conc && T > SR;  // the 3 controllers' GEMMs are independent
                if (conc) pf_fork(2);
                for (int j = 0; j < 3; ++j) {
                    if (conc && j) cs = pfs[j - 1];
                    dense(L.ctrl_down, 2 * E, j * CTRL_R, CTRL_R, P.ch + (long) j * T * 2 * E, 2 * E, T, P.cd + j * CTRL_R, 256);
                    cs = nullptr;
                }
                if (conc) pf_join(2);
                k_pf_cvt<<<64, 256, 0, st>>>(P.cd, P.cdh, T * 256);
                if (conc) pf_fork(2);
                for (int j = 0; j < 3; ++j) {
                    if (conc && j) cs = pfs[j - 1];
                    dense(L.ctrl_gf, CTRL_R, (long) j * 2 * E, 2 * E, P.cdh + j * CTRL_R, 256, T, P.gf + (long) j * 2 * E, 4 * 2 * E);
                    cs = nullptr;
                }
                if (conc) pf_join(2);
                k_pf_ctrl<<<T, GT, 0, st>>>(P, 0, 3, ga.norm_w[0], ga.norm_w[1], ga.norm_w[2]);
            }
            const CatLayout cl = cat_layout(v.il);
            const bool same = swa && !looped;
            const half* x0 = P.xh; const half* x1 = same ? P.xh : P.xh + TE; const half* x2 = same ? P.xh : P.xh + 2 * TE;
            {
                const half* xs[3] = {x0, x1, x2};
                const bool conc = pf_conc && T > SR && L.nseg > 1;
                int big = 0;  // the largest segment stays on st, the others go to side streams
                for (int i = 1; i < L.nseg; ++i) if (L.seg[i].rows > L.seg[big].rows) big = i;
                const int nside = std::min(L.nseg - 1, 3);
                if (conc) pf_fork(nside);
                for (int i = 0, k = 0; i < L.nseg; ++i) {
                    if (conc && i != big) cs = pfs[k++ % nside];
                    dense(L.seg[i].w, E, 0, L.seg[i].rows, xs[L.seg[i].act], E, T, P.Y + L.seg[i].row0, YLD);
                    cs = nullptr;
                }
                if (conc) pf_join(nside);
            }
            PAttnL al{K[v.slot], V[v.slot], L.q_clip, L.rel_clip, L.k_conv, L.v_conv, swa, v.slot, cl.kconv, cl.vconv, cl.v};
            k_pf_qkv<<<T, GT, 0, st>>>(P, s.conv, al);
            k_ring<<<dim3(8, 3), 256, 0, st>>>(s.conv, v.slot, pos0, T, 0, KVD, P.Y + CAT_K, YLD, KVD, KVD, P.Y + cl.v, YLD);
            if (simt_attn) k_pf_attn<<<dim3(HKV, (T + AQ - 1) / AQ), 256, 0, st>>>(P, K[v.slot], V[v.slot], L.rel_bias, swa);
            else k_pf_attn_tc<<<dim3(H, (T + FQ - 1) / FQ), 128, FA_SMEM, st>>>(P, K[v.slot], V[v.slot], L.rel_bias, swa);
            dense(q8w(L.o), QD, 0, E, P.oh, QD, T, P.oo, E);
            PGlueC gc{};
            gc.post_conv_w = L.attn_post_conv; gc.slot = v.slot; gc.push = push >= 0;
            std::vector<int> fb = bl; if (push >= 0) fb.push_back(push);
            gc.nblk = (int) fb.size();
            for (int i = 0; i < gc.nblk; ++i) gc.blk[i] = fb[i];
            gc.query = L.ffn_res_query; gc.ffn_norm = L.ffn_norm; gc.looped = looped;
            k_pf_glue_c<<<T, GT, 0, st>>>(P, s.conv, gc);
            k_ring<<<dim3(8, 3), 256, 0, st>>>(s.conv, v.slot, pos0, T, 2 * KVD, E, P.oo, E, 0, 0, nullptr, 0);
            if (looped) {
                dense(L.ctrl_down, 2 * E, 3 * CTRL_R, CTRL_R, P.ch + 3L * T * 2 * E, 2 * E, T, P.cd + 3 * CTRL_R, 256);
                k_pf_cvt<<<64, 256, 0, st>>>(P.cd, P.cdh, T * 256);
                dense(L.ctrl_gf, CTRL_R, 3L * 2 * E, 2 * E, P.cdh + 3 * CTRL_R, 256, T, P.gf, 4 * 2 * E);
                k_pf_ctrl<<<T, GT, 0, st>>>(P, 3, 1, L.ffn_norm, nullptr, nullptr);
            }
            if (pf_router1) k_pf_router<<<(T + RT - 1) / RT, 256, 0, st>>>(P, L.router, L.exp_b, v.slot);
            else {
                k_pf_router_p<<<dim3((T + RPT - 1) / RPT, NEXP / RPE), 128, 0, st>>>(P, L.router);
                k_pf_topk<<<(T + 7) / 8, 256, 0, st>>>(P, L.exp_b, v.slot);
            }
            const int bnx = T <= SR ? BN : bn_exp(T);
            k_pf_group<<<1, GRP_T, 0, st>>>(P, bnx);
            if (pf_stats && !pf_graphs) count_experts(vi);
            const int maxjobs = T * TOPK / bnx + NEXP;
            if (T <= SR && fewq8) {
                k_q8rows<<<dim3(T, E / 32), 32, 0, st>>>(P.xhf, E, E, q8x);
                RowP g{};
                g.M = 2 * FF; g.A = q8x; g.gather = P.perm; g.act = P.act; g.epi = EPI_SITU;
                g.jobs = P.jobs; g.njobs = P.njobs; g.rows_per_exp = 2 * FF; g.es = L.gu.es;
                with_fmt<E, M_GU>(L.gu, [&](auto f, auto) { launch_rows<decltype(f), E, 4, 4>(f, g, T, dim3(2 * FF / 16, maxjobs)); });
                k_q8rows<<<dim3(T * TOPK, FF / 32), 32, 0, st>>>(P.act, FF, FF, q8act);
                RowP d{};
                d.M = E; d.A = q8act; d.Y = P.dout; d.ldy = E; d.epi = EPI_F32;
                d.jobs = P.jobs; d.njobs = P.njobs; d.rows_per_exp = E; d.es = L.dn.es;
                with_fmt<FF, M_DN>(L.dn, [&](auto f, auto) { launch_rows<decltype(f), FF, 8, 4>(f, d, T, dim3(E / 32, maxjobs)); });
            } else if (T <= SR) {
                SkP g{};
                g.M = 2 * FF; g.X = P.xhf; g.ldx = E; g.gather = P.perm; g.act = P.act; g.epi = EPI_SITU;
                g.jobs = P.jobs; g.njobs = P.njobs; g.rows_per_exp = 2 * FF; g.es = L.gu.es;
                with_fmt<E, M_GU>(L.gu, [&](auto f, auto) { k_skinny<decltype(f), E, 4, 4><<<dim3(2 * FF / 16, maxjobs), 128, 0, st>>>(f, g); });
                SkP d{};
                d.M = E; d.X = P.act; d.ldx = FF; d.Y = P.dout; d.ldy = E; d.epi = EPI_F32;
                d.jobs = P.jobs; d.njobs = P.njobs; d.rows_per_exp = E; d.es = L.dn.es;
                with_fmt<FF, M_DN>(L.dn, [&](auto f, auto) { k_skinny<decltype(f), FF, 8, 4><<<dim3(E / 32, maxjobs), 128, 0, st>>>(f, d); });
            } else {
                GemmP g{};
                g.p0 = L.gu.p[0]; g.p1 = L.gu.p[1]; g.p2 = L.gu.p[2]; g.p3 = L.gu.p[3]; g.es = L.gu.es;
                g.M = 2 * FF; g.X = P.xhf; g.ldx = E; g.gather = P.perm;
                g.act = P.act; g.jobs = P.jobs; g.njobs = P.njobs; g.rows_per_exp = 2 * FF; g.epi = EPI_SITU;
                with_fmt<E, M_GU>(L.gu, [&](auto, auto tag) { gemm<decltype(tag)::value, E>(g, maxjobs, bnx); });
                GemmP d{};
                d.p0 = L.dn.p[0]; d.p1 = L.dn.p[1]; d.p2 = L.dn.p[2]; d.p3 = L.dn.p[3]; d.es = L.dn.es;
                d.M = E; d.X = P.act; d.ldx = FF;
                d.Y = P.dout; d.ldy = E; d.jobs = P.jobs; d.njobs = P.njobs; d.rows_per_exp = E; d.epi = EPI_F32;
                with_fmt<FF, M_DN>(L.dn, [&](auto, auto tag) { gemm<decltype(tag)::value, FF>(d, maxjobs, bnx); });
            }
            k_pf_combine<<<T, GT, 0, st>>>(P);
        }
        PFinal fin{};
        fin.prev_conv_w = m.L[visits.back().il].ffn_post_conv; fin.prev_slot = visits.back().slot;
        fin.blk[0] = B0; fin.blk[1] = B6; fin.blk[2] = B12 + 2; fin.blk[3] = B18;
        fin.query = m.out_res_query; fin.norm = m.out_norm; fin.t_first = tl_first;
        k_pf_final<<<T - tl_first, GT, 0, st>>>(P, s.conv, fin);
        if (chunk_hook) chunk_hook(NVISIT, T, &fin);
        k_ring<<<dim3(8, 3), 256, 0, st>>>(s.conv, visits.back().slot, pos0, T, 2 * KVD + E, E, P.yraw, E, 0, 0, nullptr, 0);
        dense(m.head, E, 0, VOCAB_ROWS, P.rh, E, T - tl_first, P.logits, VOCAB, EPI_SOFTCAP);
        k_advance<<<1, 1, 0, st>>>(s.pos, T);
        CK(cudaGetLastError());
    }

    // prompt of n tokens from host memory at position pos0 in chunks of `chunk`; if lg != nullptr all
    // prompt logits are copied there ([n][VOCAB]); afterwards s.pos = pos0 + n, s.tok = s.pred = argmax(last)
    // [vision] h_emb (host, [rows][E]): input embeddings for the positions whose id is < 0 (row -1-id), or nullptr.
    // A chunk's image rows are gathered into the fixed device buffer P.emb and its ids renumbered to index that
    // buffer (row j of the chunk's image rows = id -1-j), so cached chunk graphs never see a changing pointer.
    void prefill(const int* toks, int n, int pos0, int chunk, float* lg, const float* h_emb = nullptr) {
        if (chunk > pf_tmax) { fprintf(stderr, "prefill: chunk %d > scratch %d\n", chunk, pf_tmax); exit(1); }
        pf::k_setpos<<<1, 1, 0, st>>>(s.pos, pos0);
        std::vector<int> ct;
        std::vector<float> stage;
        for (int c0 = 0; c0 < n; c0 += chunk) {
            const int T = std::min(chunk, n - c0);
            const int* src = toks + c0;
            int nimg = 0;
            for (int i = 0; i < T; ++i) nimg += src[i] < 0;
            if (nimg) {
                if (!h_emb) { fprintf(stderr, "prefill: embedding-input positions without embeddings\n"); exit(1); }
                ct.assign(src, src + T);
                stage.resize((size_t) nimg * E);
                int j = 0;
                for (int& t : ct)
                    if (t < 0) { memcpy(stage.data() + (size_t) j * E, h_emb + (size_t) (-1 - t) * E, E * sizeof(float)); t = -1 - j; ++j; }
                // pageable source: returns once staged, and the buffer is reused only in stream order
                CK(cudaMemcpyAsync(d_pfemb, stage.data(), stage.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                src = ct.data();
            }
            CK(cudaMemcpyAsync(d_pftoks, src, T * 4, cudaMemcpyHostToDevice, st));
            const int tl_first = lg ? 0 : T - 1;
            run_chunk(T, tl_first);
            if (lg) CK(cudaMemcpyAsync(lg + (size_t) c0 * VOCAB, P.logits, (size_t) T * VOCAB * 4, cudaMemcpyDeviceToHost, st));
            if (c0 + T >= n) CK(cudaMemcpyAsync(s.logits, P.logits + (size_t) (T - 1 - tl_first) * VOCAB, VOCAB * 4, cudaMemcpyDeviceToDevice, st));
        }
        k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, 0);
        CK(cudaStreamSynchronize(st));
    }

    // [vision] a mixed prompt (token ids + image embedding rows, mm.h) at position pos0; same contract as prefill()
    void prefill_seq(const mm::Seq& q, int pos0, int chunk, float* lg) {
        prefill(q.toks.data(), q.size(), pos0, chunk, lg, q.rows() > 0 ? q.emb.data() : nullptr);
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

#include "spec.cuh"
#include "spec_log.cuh"   // slog: per-position drafter log for offline gate design

}  // namespace

#include "serve.cuh"  // `serve` mode: resident engine behind serve/server.py

// the Inkling module's command line; engine/main.cu calls it for general.architecture "inkling2_loop"
namespace ink {
int cli_main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: orinfer model.gguf run|bench ...\n"); return 1; }
    const char* model = argv[1];
    const std::string mode = argv[2];
    const bool eager = flag(argc, argv, "--eager");
    const bool nopf = !flag(argc, argv, "--prefetch");
    const bool nogpf = flag(argc, argv, "--nogprefetch");
    const int pf_kb = atoi(arg(argc, argv, "--pf-kb", "3072"));
    const int ctx = atoi(arg(argc, argv, "--ctx", "4096"));
    if (mode == "serve") return serve::serve_main(argc, argv);
    if (mode == "vtest") return vtest_main(model, argc, argv);
    if (mode == "sgen") return sgen_main(model, argc, argv);
    if (mode == "stest") return stest_main(model, argc, argv);
    if (mode == "seval") return seval_main(model, argc, argv);
    if (mode == "scal") return scal_main(model, argc, argv);
    if (mode == "slog") return slog_main(model, argc, argv);
    if (mode == "dprof") return dprof_main(model, argc, argv);
    if (mode == "dscmp") return dscmp_main(model, argc, argv);
    if (mode == "bench" && arg(argc, argv, "--vrows")) return vbench_main(model, argc, argv);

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
        // sampling on the GPU (spec_sample.cuh) and speculative decoding (spec.cuh): --spec auto|off (default auto),
        // --drafter F, --calib (time the machine against the gate's cost table; report only), --spec-stats
        SpecCfg scfg;
        scfg.temp = (float) atof(arg(argc, argv, "--temp", "0"));
        scfg.top_k = atoi(arg(argc, argv, "--top-k", "40"));
        scfg.top_p = (float) atof(arg(argc, argv, "--top-p", "0.95"));
        scfg.min_p = (float) atof(arg(argc, argv, "--min-p", "0"));
        scfg.seed = (uint64_t) atoll(arg(argc, argv, "--seed", "1"));
        if (scfg.top_k < 0 || scfg.top_k >= VOCAB) scfg.top_k = 0;
        if (scfg.top_k > smp::KC) { fprintf(stderr, "--top-k above %d is not supported (0 = no top-k)\n", smp::KC); return 1; }
        const std::string spec_mode = arg(argc, argv, "--spec", "auto");
        if (spec_mode != "auto" && spec_mode != "off") { fprintf(stderr, "--spec auto|off\n"); return 1; }
        scfg.mode = spec_mode == "auto" ? SPEC_AUTO : SPEC_OFF;
        if (scfg.min_p > 0.f && scfg.temp > 0.f && scfg.mode != SPEC_OFF) {  // as the server (serve.cuh): min_p samples with plain steps
            scfg.mode = SPEC_OFF;
            fprintf(stderr, "[--min-p with --temp > 0: plain decode steps (speculation off)]\n");
        }
        const bool spec_stats = flag(argc, argv, "--spec-stats");
        std::string prompt = arg(argc, argv, "-p", "");
        if (const char* pf = arg(argc, argv, "--prompt-file")) { FILE* f = fopen(pf, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", pf); return 1; } char b[65536]; size_t n; prompt.clear(); while ((n = fread(b, 1, sizeof b, f)) > 0) prompt.append(b, n); fclose(f); }
        Engine eng(model, gctx, false);
        eng.alloc_prefill(ink::PF_TMAX, 1, false);
        eng.reset();
        eng.capture();
        Spec sp(eng, arg(argc, argv, "--drafter", "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf"), gctx, model);
        if (flag(argc, argv, "--calib")) sp.calibrate();
        sp.seed(scfg.seed);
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
            auto t0 = std::chrono::steady_clock::now();
            sp.prefill_seq(q, pos);  // chunks of PF_TMAX (measured: the largest chunk is fastest), drafter context fed
            auto t1 = std::chrono::steady_clock::now();
            pos += n;
            int last = -1, ng = 0;
            sp.reset_gate_keep_ctx();
            int tok = sp.first_token(scfg);
            SpecStats st;
            const int n_max = std::max(0, std::min(n_gen, gctx - 1 - pos));
            if (n_max > 0)
                sp.generate(tok, pos, n_max, scfg, [&](int t) -> int {
                    gen_ids.push_back(t);
                    if (fe::is_eog(t)) { last = t; return EMIT_STOP_UNFED; }  // not fed: the next turn's text starts with it
                    ++ng;
                    fputs(fe::piece(t).c_str(), stdout); fflush(stdout);
                    return EMIT_CONT;
                }, st);
            sp.sync_ctx(pos);
            auto t2 = std::chrono::steady_clock::now();
            const double ps = std::chrono::duration<double>(t1 - t0).count(), ds = std::chrono::duration<double>(t2 - t1).count();
            fprintf(stderr, "\n[prefill %d tokens (%d image) in %.2f s = %.1f tok/s | decode %d tokens in %.2f s = %.1f tok/s | ctx %d | spec %s: %d rounds, %.2f tok/round, %d plain]\n",
                    n, q.rows(), ps, n / ps, ng, ds, ng / std::max(ds, 1e-9), pos, spec_mode.c_str(), st.rounds,
                    st.rounds ? (double) st.kept / st.rounds : 0.0, st.plain);
            if (spec_stats) st.print(stderr);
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
            turn(raw ? text_seq(prompt, true) : pend_imgs.empty() ? text_seq(ink::chat_turn(prompt, true, system, effort), true)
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
                std::string text = (pending >= 0 ? fe::piece(pending) : std::string()) + ink::chat_turn(line, first, system, effort);
                pending = turn(text_seq(text, first));
            } else {
                pending = turn(image_turn(line, first, pending));
            }
            first = false;
            if (pending == -2) break;
        }
        return 0;
    }
    if (mode == "graphcheck") {
        // [vision] image rows inside graph-captured chunks: the logits of a mixed prompt (vref's seq.i32 + emb.f32)
        // through cached chunk graphs must equal the eager chunk path bit for bit, also when the graph for that
        // (T, logit rows) was captured on a text chunk first, and a text prompt must be unaffected by graphs
        // captured on image chunks.   orinfer M graphcheck --tokens seq.i32 --emb emb.f32 [--prefill C]
        const auto toks = read_i32(arg(argc, argv, "--tokens"));
        const int n = (int) toks.size();
        const int C = atoi(arg(argc, argv, "--prefill", "64"));
        mm::Seq img;
        img.toks = toks;
        {
            FILE* f = fopen(arg(argc, argv, "--emb", ""), "rb");
            if (!f) { fprintf(stderr, "--emb needed\n"); return 1; }
            fseek(f, 0, SEEK_END); img.emb.resize(ftell(f) / 4); fseek(f, 0, SEEK_SET);
            if (fread(img.emb.data(), 4, img.emb.size(), f) != img.emb.size()) return 1;
            fclose(f);
        }
        mm::Seq txt;  // same length, image positions replaced by ordinary tokens
        txt.toks = toks;
        for (int i = 0; i < n; ++i) if (txt.toks[i] < 0) txt.toks[i] = 1000 + i % 5000;
        int nimg = 0, mixed = 0, allimg = 0;
        for (int i = 0; i < n; ++i) nimg += toks[i] < 0;
        for (int c0 = 0; c0 < n; c0 += C) {
            int k = 0; const int T = std::min(C, n - c0);
            for (int i = c0; i < c0 + T; ++i) k += toks[i] < 0;
            mixed += k > 0 && k < T; allimg += k == T;
        }
        printf("graphcheck: %d positions (%d image rows), chunks of %d: %d mixed, %d all-image\n", n, nimg, C, mixed, allimg);
        Engine eng(model, std::max(ctx, n + 16), false);
        eng.alloc_prefill(C, C, false);
        std::vector<float> ref_img((size_t) n * VOCAB), ref_txt((size_t) n * VOCAB), out((size_t) n * VOCAB);
        auto runq = [&](const mm::Seq& q, std::vector<float>& lg) { eng.reset(); eng.prefill_seq(q, 0, C, lg.data()); };
        auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double m = 0; size_t nd = 0;
            for (size_t i = 0; i < a.size(); ++i) { const double d = std::fabs((double) a[i] - b[i]); m = std::max(m, d); nd += d != 0; }
            char buf[96]; snprintf(buf, sizeof buf, "max |diff| %.3g, %zu differing values -> %s", m, nd, nd == 0 ? "IDENTICAL" : "DIFFERENT");
            return std::string(buf);
        };
        int fails = 0;
        auto report = [&](const char* what, const std::vector<float>& a, const std::vector<float>& b) {
            const std::string r = cmp(a, b); fails += r.find("DIFFERENT") != std::string::npos; printf("  %-62s %s\n", what, r.c_str());
        };
        eng.pf_graphs = false;
        runq(img, ref_img); runq(txt, ref_txt);
        int am = 0; for (int v = 1; v < VOCAB; ++v) if (ref_img[(size_t) (n - 1) * VOCAB + v] > ref_img[(size_t) (n - 1) * VOCAB + am]) am = v;
        printf("  eager reference done (image prompt last-row argmax %d)\n", am);
        eng.pf_graphs = true;
        eng.clear_chunk_graphs(); runq(img, out);
        report("image prompt, graphs captured on it (fresh cache) vs eager", out, ref_img);
        runq(img, out);
        report("image prompt again, cached graphs vs eager", out, ref_img);
        eng.clear_chunk_graphs(); runq(txt, out);
        report("text prompt, fresh graphs vs eager", out, ref_txt);
        runq(img, out);
        report("image prompt on graphs captured by the text prompt vs eager", out, ref_img);
        eng.clear_chunk_graphs(); runq(img, out); runq(txt, out);
        report("text prompt on graphs captured by the image prompt vs eager", out, ref_txt);
        printf("graphcheck: %s (%d graph captures)\n", fails ? "FAIL" : "PASS", eng.captures);
        return fails ? 1 : 0;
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
        eng.reset();
        if (!flag(argc, argv, "--eager")) eng.capture();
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
                eng.rows_call(R);
            }
            CK(cudaStreamSynchronize(eng.st));
            auto t1 = std::chrono::steady_clock::now();
            lock(LOCK_SH);
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / calls;
            printf("%srows %d @ depth %d: %.2f ms/call = %.2f ms/row (%s; %d captures, %.1f ms)\n", rep ? "" : "warmup ", R, depth, ms, ms / R,
                   eng.pf_graphs ? "graph" : "eager", eng.captures, eng.capture_ms);
        }
        return 0;
    }
    if (mode == "bench" && arg(argc, argv, "--pp") && strchr(arg(argc, argv, "--pp"), ',')) {
        // --pp N1,N2,...: one process, each size as one chunk (chunk = N), 1 warm-up + --reps timed runs each
        std::vector<int> sizes;
        for (const char* q = arg(argc, argv, "--pp"); *q; ) { sizes.push_back(atoi(q)); while (*q && *q != ',') ++q; if (*q) ++q; }
        const int depth = atoi(arg(argc, argv, "--depth", "0"));
        const int reps = atoi(arg(argc, argv, "--reps", "3"));
        int mx = 0; for (int n : sizes) mx = std::max(mx, n);
        Engine eng(model, std::max(ctx, depth + mx + 16), false);
        eng.alloc_prefill(std::min(mx, ink::PF_TMAX), 1, false);
        std::vector<int> toks(depth + mx);
        uint32_t r = 12345u;
        for (auto& t : toks) { r = r * 1664525u + 1013904223u; t = (int) (r % VOCAB); }
        if (const char* tf = arg(argc, argv, "--text")) {
            const auto tt = read_i32(tf);
            for (size_t i = 0; i < toks.size(); ++i) toks[i] = tt[i % tt.size()];
        }
        for (int pp : sizes) {
            const int chunk = std::min(pp, ink::PF_TMAX);
            double best = 1e30, sum = 0;
            for (int rep = 0; rep <= reps; ++rep) {
                eng.reset();
                if (depth > 0) eng.prefill(toks.data(), depth, 0, std::min(depth, ink::PF_TMAX), nullptr);
                CK(cudaStreamSynchronize(eng.st));
                auto t0 = std::chrono::steady_clock::now();
                eng.prefill(toks.data() + depth, pp, depth, chunk, nullptr);
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (rep) { best = std::min(best, sec); sum += sec; }
            }
            printf("pp%d @ depth %d (chunk %d): mean %.1f ms = %.1f tok/s (best %.1f ms)\n", pp, depth, chunk, sum / reps * 1e3, pp * reps / sum, best * 1e3);
        }
        printf("graph cache: %d misses, %.1f ms total = capture %.1f + instantiate %.1f + update %.1f (%d updates)\n", eng.captures, eng.capture_ms,
               eng.cap_only_ms, eng.inst_ms, eng.upd_ms, eng.updates);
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
        // --seq F --emb F: a mixed prompt (vision: ids < 0 are rows of the embeddings file) as the timed part;
        // --pp must equal its length
        std::vector<float> emb;
        if (const char* sf = arg(argc, argv, "--seq")) {
            const auto sq = read_i32(sf);
            if ((int) sq.size() != pp) { fprintf(stderr, "--pp must be the --seq length (%zu)\n", sq.size()); return 1; }
            std::copy(sq.begin(), sq.end(), toks.begin() + depth);
            FILE* f = fopen(arg(argc, argv, "--emb"), "rb");
            if (!f) { fprintf(stderr, "--seq needs --emb\n"); return 1; }
            fseek(f, 0, SEEK_END); emb.resize(ftell(f) / 4); fseek(f, 0, SEEK_SET);
            if (fread(emb.data(), 4, emb.size(), f) != emb.size()) return 1;
            fclose(f);
        }
        for (int rep = 0; rep <= reps; ++rep) {
            eng.reset();
            if (depth > 0) eng.prefill(toks.data(), depth, 0, chunk, nullptr);
            lock(LOCK_EX);
            auto t0 = std::chrono::steady_clock::now();
            eng.prefill(toks.data() + depth, pp, depth, chunk, nullptr, emb.empty() ? nullptr : emb.data());
            auto t1 = std::chrono::steady_clock::now();
            lock(LOCK_SH);
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            printf("%spp%d @ depth %d (chunk %d): %.1f ms = %.1f tok/s (%s; graph captures so far %d, %.1f ms)\n", rep == 0 ? "warmup " : "", pp, depth,
                   chunk, sec * 1e3, pp / sec, eng.pf_graphs ? "graphs" : "eager", eng.captures, eng.capture_ms);
        }
        if (eng.pf_stats && eng.st_chunks) {
            printf("experts per visit (mean over %d chunks):", eng.st_chunks);
            double tot = 0;
            for (int v = 0; v < NVISIT; ++v) { printf(" %.1f", eng.st_union[v] / eng.st_chunks); tot += eng.st_union[v] / eng.st_chunks; }
            printf("\nexperts per chunk (sum over visits): %.1f\n", tot);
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
        // context fill through the chunk path (seconds; filling 8192 tokens by decode steps held the exclusive lock
        // for ~4 min per rep), then greedy decode from the argmax of the last fill token
        std::vector<int> fill(depth);
        { uint32_t rr = 4242u; for (auto& t : fill) { rr = rr * 1664525u + 1013904223u; t = (int) (rr % VOCAB); } }
        if (depth > 0) eng.alloc_prefill(std::min(depth, ink::PF_TMAX), 1, false);
        int tok0 = 1000;
        for (int r = 0; r < reps + 1; ++r) {
            eng.reset();
            CK(cudaMemcpy(eng.s.tok, &tok0, 4, cudaMemcpyHostToDevice));
            if (r == 0 && depth > 0) {  // warm-up without the context fill
                for (int i = 0; i < 16; ++i) eng.step(eager);
                CK(cudaStreamSynchronize(eng.st));
                continue;
            }
            if (depth > 0) eng.prefill(fill.data(), depth, 0, std::min(depth, ink::PF_TMAX), nullptr);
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
}  // namespace ink
