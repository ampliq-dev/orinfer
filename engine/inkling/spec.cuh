// spec.cuh — speculative decoding, host side. Included by ink_engine.cu inside its anonymous namespace, after
// struct Engine (uses Engine, Visit, with_fmt, the format masks). Kernels: ink_verify.cuh (verify), drafter.cuh.
// Draft sources: the DSpark drafter (drafter.cuh, Drafter below) and lookup drafting from the context (lookup.h).
#pragma once
#include "../core/lookup.h"   // (ink_engine.cu includes it first, at global scope)

// ================================================================================================ verify rows
// fn(integral_constant<int, NR>) with NR >= R rows compiled in (2, 4 or 8)
template <class Fn> void with_nr(int R, Fn&& fn) {
    if (R <= 2) fn(std::integral_constant<int, 2>{});
    else if (R <= 4) fn(std::integral_constant<int, 4>{});
    else fn(std::integral_constant<int, 8>{});
}
// R consecutive tokens (R <= 8) at positions s.pos .. s.pos + R - 1 through the decode arithmetic, one CUDA graph
// per R. Logits / argmax of every row in the per-row arenas; s.pos and the conv ring are untouched until commit(n).
struct Verify {
    Engine& e;
    vr::VP V{};
    char* arena = nullptr;
    int* d_tok = nullptr;
    cudaGraphExec_t g[vr::RMAX + 1] = {};
    size_t nodes[vr::RMAX + 1] = {};
    int vr_gu_minb = getenv("ORINFER_VR_GU_MINB") ? atoi(getenv("ORINFER_VR_GU_MINB")) : 1;
    bool vr_attn_m = getenv("ORINFER_VR_ATTN_M") != nullptr;  // all rows in one block per (kv head, split)
    // attention of R >= 2 rows (ORINFER_VR_ATTN): "x" (default) shared read with the decode arithmetic reorganised
    // (k_vr_attn_x), "s" shared read with the decode kernel's per-row instruction stream (k_vr_attn_s), "row" one block
    // per (kv head, split, row), each row reading the cache again (k_vr_attn). All bit-identical to decode.
    int vr_attn = [] { const char* v = getenv("ORINFER_VR_ATTN"); return !v ? 2 : !strcmp(v, "row") ? 0 : !strcmp(v, "s") ? 1 : 2; }();
    // "x": ranges of fewer cached keys than this run the per-row kernel (measured crossover, bench/attnbench.cu)
    int vr_xmin = getenv("ORINFER_VR_XMIN") ? atoi(getenv("ORINFER_VR_XMIN")) : 1536;
    int vr_gu_nw = getenv("ORINFER_VR_GU_NW") ? atoi(getenv("ORINFER_VR_GU_NW")) : 4;  // 4 / 8: small-block gate_up; 16: the decode block shape
    // calls of at least this many rows use the expert kernels that loop over each expert's rows PR at a time
    // (ink_verify_wide.cuh) instead of NR-wide register tiles; ORINFER_VR_LOOP_PR = 2 or 4
    int vr_loop = getenv("ORINFER_VR_LOOP") ? atoi(getenv("ORINFER_VR_LOOP")) : 5;
    int vr_loop_pr = getenv("ORINFER_VR_LOOP_PR") ? atoi(getenv("ORINFER_VR_LOOP_PR")) : 2;

    explicit Verify(Engine& eng, float* feat = nullptr) : e(eng) {
        size_t off = 0;
        auto take = [&](size_t bytes) { const size_t o = off; off += (bytes + 255) & ~(size_t) 255; return o; };
        const size_t o_cur = take(E * 4), o_inpsa = take(E * 4), o_ffn = take(E * 4), o_pre = take(E * 4);
        const size_t o_nb = take(6 * E * 4), o_po = take(2 * E * 4), o_in4 = take(4 * E * 4), o_msg = take(4 * E * 4), o_ctl = take(4 * E * 4);
        const size_t o_actA = take(3 * ACT_E), o_actO = take(ACT_O), o_actX = take(ACT_E), o_actC = take(4 * ACT_C);
        const size_t o_ctlf = take(4 * 2 * E * 4), o_proj = take(8704 * 4), o_qf = take(QD * 4), o_rf = take(H * NREL * 4), o_sk = take(32 * 4);
        const size_t o_part = take((size_t) NSPLIT * H * PART * 4), o_oout = take(E * 4), o_xf = take(E * 4), o_cd = take(256 * 4);
        const size_t o_probs = take(NEXP * 4), o_ids = take(TOPK * 4), o_wts = take(TOPK * 4), o_tick = take(16 * 4);
        const size_t o_actD = take(TOPK * ACT_D), o_dn = take(TOPK * E * 4), o_actH = take(ACT_E), o_rn = take(E * 4);
        const size_t o_lg = take((size_t) VOCAB_ROWS * 4), o_pred = take(4), o_bmax = take(AM_BLOCKS * 4), o_bidx = take(AM_BLOCKS * 4);
        const size_t o_yraw = take(E * 4), o_gub = take(TOPK * FF * 4);
        V.rs = (long) off;
        CK(cudaMalloc(&arena, (size_t) vr::RMAX * off));
        CK(cudaMemset(arena, 0, (size_t) vr::RMAX * off));
        Scr& b = V.b;
        b.cur = (float*) (arena + o_cur); b.inpsa = (float*) (arena + o_inpsa); b.ffn_inp = (float*) (arena + o_ffn); b.prelude = (float*) (arena + o_pre);
        b.nb = (float*) (arena + o_nb); b.po = (float*) (arena + o_po); b.in4 = (float*) (arena + o_in4); b.msg = (float*) (arena + o_msg);
        b.ctl = (float*) (arena + o_ctl);
        b.actA = (int8_t*) (arena + o_actA); b.actO = (int8_t*) (arena + o_actO); b.actX = (int8_t*) (arena + o_actX); b.actC = (int8_t*) (arena + o_actC);
        b.ctlf = (float*) (arena + o_ctlf); b.proj = (float*) (arena + o_proj); b.qf = (float*) (arena + o_qf); b.rf = (float*) (arena + o_rf);
        b.sinks = (float*) (arena + o_sk); b.part = (float*) (arena + o_part); b.oout = (float*) (arena + o_oout); b.xf = (float*) (arena + o_xf);
        b.cd = (float*) (arena + o_cd); b.probs = (float*) (arena + o_probs); b.ids = (int*) (arena + o_ids); b.wts = (float*) (arena + o_wts);
        b.ticket = (int*) (arena + o_tick); b.actD = (int8_t*) (arena + o_actD); b.dn = (float*) (arena + o_dn); b.actH = (int8_t*) (arena + o_actH);
        b.resnorm = (float*) (arena + o_rn); b.logits = (float*) (arena + o_lg); b.pred = (int*) (arena + o_pred);
        b.bmax = (float*) (arena + o_bmax); b.bidx = (int*) (arena + o_bidx);
        b.dump = nullptr; b.forced = nullptr; b.conv = e.s.conv; b.pos = e.s.pos; b.tok = nullptr;
        V.yraw = (float*) (arena + o_yraw); V.gub = (float*) (arena + o_gub);
        V.raw = dalloc<float>((size_t) vr::RMAX * NSLOT * C_TOT);
        d_tok = dalloc<int>(vr::RMAX);
        V.tok = d_tok;
        V.feat = feat;
        V.uexp = dalloc<int>(vr::UMAX); V.ucnt = dalloc<int>(vr::UMAX); V.upair = dalloc<int>(vr::UMAX * vr::RMAX); V.nu = dalloc<int>(1);
        auto smem_attr = [](auto nr) {
            constexpr int NR = decltype(nr)::value;
            CK(cudaFuncSetAttribute(vr::k_vr_attn_s<NR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) vr::attn_s_smem(NR)));
            CK(cudaFuncSetAttribute(vr::k_vr_attn_x<NR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) vr::attn_x_smem(NR)));
        };
        smem_attr(std::integral_constant<int, 2>{}); smem_attr(std::integral_constant<int, 4>{}); smem_attr(std::integral_constant<int, 8>{});
        printf("verify rows: %.1f MiB per-row scratch x %d\n", off / 1048576.0, vr::RMAX);
    }

    float* logits(int r) const { return (float*) ((char*) V.b.logits + (long) r * V.rs); }
    int* pred(int r) const { return (int*) ((char*) V.b.pred + (long) r * V.rs); }
    static int tap_of(size_t vi) { return vi == 5 ? 0 : vi == 23 ? 1 : vi == 41 ? 2 : -1; }

    // part -1: the whole call; 0: visit 0 only; 1: the rest (split launch: the GPU starts on part 0 while the CPU
    // launches the large part 1)
    void enqueue(int R, int part = -1) { with_nr(R, [&](auto nr) { enqueue_nr<decltype(nr)::value>(R, part); }); }
    template <int NR>
    void enqueue_nr(int R, int part) {
        using namespace mv;
        V.R = R;
        V.xmin = vr_attn == 2 && R > 1 ? vr_xmin : 0;
        cudaStream_t st = e.st;
        const long rs = V.rs;
        const Scr& s = V.b;
        const auto& visits = e.visits;
        for (size_t vi = 0; vi < visits.size(); ++vi) {
            if ((part == 0 && vi > 0) || (part == 1 && vi == 0)) continue;
            const Visit& v = visits[vi];
            const Layer& L = e.m.L[v.il];
            const bool swa = is_swa(v.il), looped = v.pass > 0;
            std::vector<int> bl; int push;
            Engine::blocks_for(v, bl, push);
            if (vi > 0) vr::k_vr_combine<<<R, GT, 0, st>>>(V, visits[vi - 1].slot);
            GlueA ga{};
            if (vi > 0) { ga.prev = 1; ga.prev_conv_w = e.m.L[visits[vi - 1].il].ffn_post_conv; ga.prev_slot = visits[vi - 1].slot; }
            ga.embed = vi == 0; ga.tok_embd = e.m.tok_embd; ga.tok_norm = e.m.tok_norm;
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
            vr::k_vr_glue_a<<<R, GT, 0, st>>>(V, ga, tap_of(vi));
            if (looped) {
                with_fmt<2 * E, M_CTRL>(L.ctrl_down, [&](auto f, auto) {
                    using F = decltype(f); constexpr int RP = mv::rpw_for(F::CPR);
                    if constexpr (mv::F32Act<F>::value)
                        vr::k_vr_mvf_w<F, 2 * E, RP><<<192 / RP, 32 * R, 0, st>>>(f, 192, 64, 128, s.ctlf, s.ctlf + 2 * E, s.ctlf + 4 * E, s.cd, rs);
                    else vr::k_vr_mv<F, 2 * E, RP, 8, NR><<<192 / RP / 8, 256, 0, st>>>(f, 192, 64, 128, s.actC, s.actC + ACT_C, s.actC + 2 * ACT_C, s.cd, rs, R);
                });
                with_fmt<CTRL_R, M_CTRL>(L.ctrl_gf, [&](auto f, auto) {
                    using F = decltype(f); constexpr int RP = mv::rpw_for(F::CPR);
                    vr::k_vr_ctrl_gf<F, 24, 1, NR><<<3 * 2 * E / RP / 24, GT, 0, st>>>(f, 0, 3, V, ga.norm_w[0], ga.norm_w[1], ga.norm_w[2]);
                });
                vr::k_vr_ctrl_fin<<<R, GT, 0, st>>>(V, 0, 3, ga.norm_w[0], ga.norm_w[1], ga.norm_w[2]);
            }
            const CatLayout cl = cat_layout(v.il);
            {
                const bool same = swa && !looped;
                SegP sp{};
                sp.nseg = L.nseg;
                int blk = 0; unsigned set = 0;
                int order[MAX_SEG], no = 0;
                for (int i = 0; i < L.nseg; ++i) if (L.seg[i].w.fmt == F_BF16) order[no++] = i;
                for (int i = 0; i < L.nseg; ++i) if (L.seg[i].w.fmt != F_BF16) order[no++] = i;
                for (int k = 0; k < L.nseg; ++k) {
                    const CatSeg& c = L.seg[order[k]];
                    const int per = seg_rpw(c.w.fmt, E) * 8;
                    sp.blk0[k] = blk; sp.row0[k] = c.row0; sp.act[k] = c.act; sp.w[k] = c.w;
                    blk += (c.rows + per - 1) / per;
                    set |= 1u << c.w.fmt;
                }
                sp.blk0[L.nseg] = blk;
                sp.a[0] = s.actA; sp.a[1] = same ? s.actA : s.actA + ACT_E; sp.a[2] = same ? s.actA : s.actA + 2 * ACT_E;
                sp.y = s.proj;
                if ((set & ~SEG_Q8) == 0) vr::k_vr_seg<8, SEG_Q8, NR><<<blk, 256, 0, st>>>(sp, rs, R);
                else if ((set & ~SEG_Q8B) == 0) vr::k_vr_seg<8, SEG_Q8B, NR><<<blk, 256, 0, st>>>(sp, rs, R);
                else if ((set & ~SEG_Q8B6) == 0) vr::k_vr_seg<8, SEG_Q8B6, NR><<<blk, 256, 0, st>>>(sp, rs, R);
                else if ((set & ~SEG_ALL) == 0) vr::k_vr_seg<8, SEG_ALL, NR><<<blk, 256, 0, st>>>(sp, rs, R);
                else { fprintf(stderr, "attention projection format not supported\n"); exit(1); }
            }
            AttnL al{e.K[v.slot], e.V[v.slot], L.rel_bias, L.q_clip, L.rel_clip, L.k_conv, L.v_conv, swa, v.slot, cl.kconv, cl.vconv, cl.v};
            vr::k_vr_kv<<<dim3(HKV, R), 32, 0, st>>>(V, al);
            if (vr_attn_m) vr::k_vr_attn_m<<<dim3(HKV, NSPLIT), 128, 0, st>>>(V, al);
            else if (vr_attn == 0 || R == 1 || (vr_attn == 2 && swa)) {   // SWA visits read <= 1,023 keys: below xmin
                vr::VP Vr = V; Vr.xmin = 0;
                vr::k_vr_attn<<<dim3(HKV, NSPLIT, R), 128, 0, st>>>(Vr, al);
            }
            else if (vr_attn == 1) vr::k_vr_attn_s<NR><<<dim3(HKV, NSPLIT), 128 * R, vr::attn_s_smem(R), st>>>(V, al);
            else {   // short key ranges: the per-row kernel is faster there (one tile, little to share)
                vr::k_vr_attn<<<dim3(HKV, NSPLIT, R), 128, 0, st>>>(V, al);
                vr::k_vr_attn_x<NR><<<dim3(HKV, NSPLIT), 128 * R, vr::attn_x_smem(R), st>>>(V, al);
            }
            {
                FQ8<QD> f{L.o.codes, L.o.scales};
                vr::k_vr_mv<FQ8<QD>, QD, 1, 8, NR><<<E / 8, 256, 0, st>>>(f, E, E, E, s.actO, s.actO, s.actO, s.oout, rs, R);
            }
            GlueC gc{};
            gc.post_conv_w = L.attn_post_conv; gc.slot = v.slot; gc.push = push >= 0;
            std::vector<int> fb = bl; if (push >= 0) fb.push_back(push);
            gc.nblk = (int) fb.size();
            for (int i = 0; i < gc.nblk; ++i) gc.blk[i] = s.nb + fb[i] * E;
            gc.query = L.ffn_res_query; gc.ffn_norm = L.ffn_norm; gc.looped = looped;
            vr::k_vr_glue_c<<<R, GT, 0, st>>>(V, gc);
            if (looped) {
                with_fmt<2 * E, M_CTRL>(wq_rows(L.ctrl_down, 2 * E, 192), [&](auto f, auto) {
                    using F = decltype(f); constexpr int RP = mv::rpw_for(F::CPR);
                    if constexpr (mv::F32Act<F>::value) {
                        const float* a = s.ctlf + 6 * E;
                        vr::k_vr_mvf_w<F, 2 * E, RP><<<64 / RP, 32 * R, 0, st>>>(f, 64, 64, 64, a, a, a, s.cd + 192, rs);
                    } else vr::k_vr_mv<F, 2 * E, RP, 8, NR><<<64 / RP / 8, 256, 0, st>>>(f, 64, 64, 64, s.actC + 3 * ACT_C, s.actC + 3 * ACT_C, s.actC + 3 * ACT_C, s.cd + 192, rs, R);
                });
                with_fmt<CTRL_R, M_CTRL>(L.ctrl_gf, [&](auto f, auto) {
                    using F = decltype(f); constexpr int RP = mv::rpw_for(F::CPR);
                    vr::k_vr_ctrl_gf<F, 24, 1, NR><<<2 * E / RP / 24, GT, 0, st>>>(f, 3, 1, V, L.ffn_norm, nullptr, nullptr);
                });
                vr::k_vr_ctrl_fin<<<R, GT, 0, st>>>(V, 3, 1, L.ffn_norm, nullptr, nullptr);
            }
            vr::k_vr_router<<<ROUTER_BLOCKS, 192, 0, st>>>(L.router, L.exp_b, V);
            with_fmt<E, M_GU>(L.gu, [&](auto f, auto) {
                const dim3 g(2 * FF / 4 / GU_NW, R * TOPK);
                if (R >= vr_loop) {
                    if (vr_loop_pr == 4) vr::k_vr_gu_loop<decltype(f), 4, 4><<<dim3(2 * FF / 4 / 4, R * TOPK), 128, 0, st>>>(f, s.actX, V.gub, rs, V.uexp, V.ucnt, V.upair, V.nu, L.gu.es);
                    else vr::k_vr_gu_loop<decltype(f), 4, 2><<<dim3(2 * FF / 4 / 4, R * TOPK), 128, 0, st>>>(f, s.actX, V.gub, rs, V.uexp, V.ucnt, V.upair, V.nu, L.gu.es);
                    vr::k_vr_q8act<<<dim3(FF / 32, R * TOPK), 32, 0, st>>>(V.gub, s.actD, rs);
                } else if (vr_gu_nw == 4) {
                    vr::k_vr_gu2<decltype(f), 4, NR><<<dim3(2 * FF / 4 / 4, R * TOPK), 128, 0, st>>>(f, s.actX, V.gub, rs, V.uexp, V.ucnt, V.upair, V.nu, L.gu.es);
                    vr::k_vr_q8act<<<dim3(FF / 32, R * TOPK), 32, 0, st>>>(V.gub, s.actD, rs);
                } else if (vr_gu_nw == 8) {
                    vr::k_vr_gu2<decltype(f), 8, NR><<<dim3(2 * FF / 4 / 8, R * TOPK), 256, 0, st>>>(f, s.actX, V.gub, rs, V.uexp, V.ucnt, V.upair, V.nu, L.gu.es);
                    vr::k_vr_q8act<<<dim3(FF / 32, R * TOPK), 32, 0, st>>>(V.gub, s.actD, rs);
                } else if (vr_gu_minb == 2) vr::k_vr_gu<decltype(f), 2, NR><<<g, GU_NW * 32, 0, st>>>(f, s.actX, s.actD, rs, V.uexp, V.ucnt, V.upair, V.nu, L.gu.es);
                else vr::k_vr_gu<decltype(f), 1, NR><<<g, GU_NW * 32, 0, st>>>(f, s.actX, s.actD, rs, V.uexp, V.ucnt, V.upair, V.nu, L.gu.es);
            });
            with_fmt<FF, M_DN>(L.dn, [&](auto f, auto) {
                if (R >= vr_loop && vr_loop_pr == 4) vr::k_vr_dn_loop<decltype(f), 4, 4><<<dim3(E / 8 / 4, R * TOPK), 128, 0, st>>>(f, s.actD, s.dn, rs, V.uexp, V.ucnt, V.upair, V.nu, L.dn.es);
                else if (R >= vr_loop) vr::k_vr_dn_loop<decltype(f), 4, 2><<<dim3(E / 8 / 4, R * TOPK), 128, 0, st>>>(f, s.actD, s.dn, rs, V.uexp, V.ucnt, V.upair, V.nu, L.dn.es);
                else vr::k_vr_dn<decltype(f), 4, NR><<<dim3(E / 8 / 4, R * TOPK), 128, 0, st>>>(f, s.actD, s.dn, rs, V.uexp, V.ucnt, V.upair, V.nu, L.dn.es);
            });
        }
        if (part == 0) { CK(cudaGetLastError()); return; }
        vr::k_vr_combine<<<R, GT, 0, st>>>(V, visits.back().slot);
        GlueF gf{};
        gf.prev_conv_w = e.m.L[visits.back().il].ffn_post_conv; gf.prev_slot = visits.back().slot;
        gf.blk[0] = s.nb + B0 * E; gf.blk[1] = s.nb + B6 * E; gf.blk[2] = s.nb + (B12 + 2) * E; gf.blk[3] = s.nb + B18 * E;
        gf.query = e.m.out_res_query; gf.norm = e.m.out_norm;
        vr::k_vr_final<<<R, GT, 0, st>>>(V, gf);
        with_fmt<E, M_HEAD>(e.m.head, [&](auto f, auto) {
            using F = decltype(f); constexpr int RP = mv::rpw_for(F::CPR);
            vr::k_vr_head<F, 8, NR><<<VOCAB_ROWS / RP / 8, 256, 0, st>>>(f, V);
        });
        vr::k_vr_argmax<<<dim3(AM_BLOCKS, R), 256, 0, st>>>(V);
        CK(cudaGetLastError());
    }

    cudaGraphExec_t g0[vr::RMAX + 1] = {};
    bool split = getenv("ORINFER_VR_NOSPLIT") == nullptr;
    void capture(int R) {
        if (g[R]) return;
        for (int part = split ? 0 : -1; part <= (split ? 1 : -1); ++part) {
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal));
            enqueue(R, part);
            CK(cudaStreamEndCapture(e.st, &gr));
            CK(cudaGraphInstantiate(part == 0 ? &g0[R] : &g[R], gr, 0));
            size_t nn = 0; CK(cudaGraphGetNodes(gr, nullptr, &nn)); nodes[R] += nn;
            CK(cudaGraphDestroy(gr));
        }
    }
    // tokens already in d_tok
    void run(int R) { capture(R); if (g0[R]) CK(cudaGraphLaunch(g0[R], e.st)); CK(cudaGraphLaunch(g[R], e.st)); }
    // rows 0..n-1 accepted: their conv inputs into the ring (the last 3), s.pos += n
    void commit(int n) {
        vr::k_vr_commit<<<dim3(8, 3, NSLOT), 256, 0, e.st>>>(V, n);
        pf::k_advance<<<1, 1, 0, e.st>>>(e.s.pos, n);
    }
};

// ================================================================================================ tests / benches
// vtest: bit identity of verify rows against decode steps. A greedy reference trajectory by decode steps, then the
// same trajectory by verify calls of random width R with n <= R rows accepted (rows >= n get junk tokens), every
// accepted row's logits compared bit for bit with the reference.
int vtest_main(const char* model, int argc, char** argv) {
    const int depth = atoi(arg(argc, argv, "--depth", "256"));
    const int N = atoi(arg(argc, argv, "--n", "96"));
    const int seed = atoi(arg(argc, argv, "--seed", "1"));
    Engine eng(model, depth + N + 64, false);
    eng.alloc_prefill(std::min(depth, ink::PF_TMAX), 1, false);
    eng.reset();
    eng.capture();
    Verify ver(eng);
    std::vector<int> toks(depth);
    uint32_t r = 777u + seed;
    for (auto& t : toks) { r = r * 1664525u + 1013904223u; t = (int) (r % VOCAB); }
    if (const char* tf = arg(argc, argv, "--text")) { const auto tt = read_i32(tf); for (int i = 0; i < depth; ++i) toks[i] = tt[i % tt.size()]; }
    // reference
    eng.prefill(toks.data(), depth, 0, std::min(depth, ink::PF_TMAX), nullptr);
    std::vector<int> x(N + 1);
    CK(cudaMemcpy(&x[0], eng.s.pred, 4, cudaMemcpyDeviceToHost));
    std::vector<float> ref((size_t) N * VOCAB);
    for (int i = 0; i < N; ++i) {
        eng.step(false);
        CK(cudaStreamSynchronize(eng.st));
        CK(cudaMemcpy(&ref[(size_t) i * VOCAB], eng.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&x[i + 1], eng.s.pred, 4, cudaMemcpyDeviceToHost));
    }
    // verify trajectory
    eng.reset();
    eng.prefill(toks.data(), depth, 0, std::min(depth, ink::PF_TMAX), nullptr);
    std::vector<float> lg(VOCAB);
    int calls = 0, rows = 0, bad = 0, badpred = 0;
    double maxd = 0;
    int hist[vr::RMAX + 1] = {};
    for (int i = 0; i < N;) {
        r = r * 1664525u + 1013904223u;
        const int R = 1 + (int) ((r >> 8) % vr::RMAX);
        r = r * 1664525u + 1013904223u;
        const int n = std::min(N - i, 1 + (int) ((r >> 8) % R));
        int tk[vr::RMAX];
        for (int j = 0; j < R; ++j) { r = r * 1664525u + 1013904223u; tk[j] = j < n ? x[i + j] : (int) (r % VOCAB); }
        CK(cudaMemcpyAsync(ver.d_tok, tk, R * 4, cudaMemcpyHostToDevice, eng.st));
        ver.run(R);
        CK(cudaStreamSynchronize(eng.st));
        for (int j = 0; j < n; ++j) {
            CK(cudaMemcpy(lg.data(), ver.logits(j), VOCAB * 4, cudaMemcpyDeviceToHost));
            const float* rf = &ref[(size_t) (i + j) * VOCAB];
            if (memcmp(lg.data(), rf, VOCAB * 4) != 0) {
                ++bad;
                double d = 0; for (int k = 0; k < VOCAB; ++k) d = std::max(d, (double) fabsf(lg[k] - rf[k]));
                maxd = std::max(maxd, d);
                if (bad <= 5) printf("MISMATCH row %d of R=%d at step %d: max |diff| %.3g\n", j, R, i + j, d);
            }
            int p; CK(cudaMemcpy(&p, ver.pred(j), 4, cudaMemcpyDeviceToHost));
            if (p != x[i + j + 1]) ++badpred;
            ++rows;
        }
        ver.commit(n);
        ++hist[R]; ++calls; i += n;
    }
    CK(cudaStreamSynchronize(eng.st));
    printf("vtest depth %d: %d calls, %d rows compared; widths:", depth, calls, rows);
    for (int k = 1; k <= vr::RMAX; ++k) printf(" %d", hist[k]);
    printf("\n%s: %d rows with logits differing from decode (max |diff| %.3g), %d argmax mismatches\n", bad || badpred ? "FAIL" : "PASS",
           bad, maxd, badpred);
    return bad || badpred ? 1 : 0;
}

// bench --vrows R[,R2,...]: verify calls of R rows (graph) + commit of all R rows, as a speculative round would.
// --text tokens.i32: real text instead of random ids (random ids route to more distinct experts).
int vbench_main(const char* model, int argc, char** argv) {
    std::vector<int> Rs;
    { std::string l = arg(argc, argv, "--vrows"); size_t p = 0; while (p < l.size()) { size_t q = l.find(',', p); if (q == std::string::npos) q = l.size(); Rs.push_back(atoi(l.substr(p, q - p).c_str())); p = q + 1; } }
    const int depth = atoi(arg(argc, argv, "--depth", "256"));
    const int calls = atoi(arg(argc, argv, "--calls", "32"));
    Engine eng(model, depth + vr::RMAX * calls * 2 + 64, false);
    eng.alloc_prefill(256, 1, false);
    eng.reset();
    eng.capture();
    Verify ver(eng);
    std::vector<int> toks(depth + vr::RMAX * calls * 2);
    uint32_t r = 777u;
    for (auto& t : toks) { r = r * 1664525u + 1013904223u; t = (int) (r % VOCAB); }
    const char* tf = arg(argc, argv, "--text");
    if (tf) { const auto tt = read_i32(tf); for (size_t i = 0; i < toks.size(); ++i) toks[i] = tt[i % tt.size()]; }
    for (int R : Rs) {
        ver.capture(R);
        for (int rep = 0; rep < 3; ++rep) {
            eng.reset();
            eng.prefill(toks.data(), depth, 0, 256, nullptr);
            int pos = depth;
            auto t0 = std::chrono::steady_clock::now();
            for (int c = 0; c < calls; ++c, pos += R) {
                CK(cudaMemcpyAsync(ver.d_tok, toks.data() + pos, R * 4, cudaMemcpyHostToDevice, eng.st));
                ver.run(R);
                ver.commit(R);
            }
            CK(cudaStreamSynchronize(eng.st));
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / calls;
            if (rep) printf("vrows %d @ depth %d (%s, %zu nodes): %.2f ms/call = %.2f ms/row\n", R, depth, tf ? "text" : "random ids", ver.nodes[R], ms, ms / R);
        }
    }
    return 0;
}

// ================================================================================================ drafter
// DSpark drafter (drafter.cuh): weights from the dspark GGUF (Q8_0 matrices split into code / scale planes, as
// mv::FQ8), the target's token embedding and output head shared. One CUDA graph drafts KMAX tokens per round.
#include "spec_dflash2.cuh"   // Drafter2: the DFlash2 drafter (attached to Drafter below)
struct Drafter {
    Engine& e;
    ds::DLayer L[ds::NL];
    int8_t* ctx_c = nullptr; half* ctx_s = nullptr;  // [NL][2 DKVD][E]: k_ctx, v_ctx per layer
    float *tok_norm, *out_norm, *mmix, *mnorm, *w2b, *jb;
    uint16_t *mask, *w1, *w2, *jp;
    // block rows
    char* barena = nullptr; long brs = 0; ds::BRow br{};
    half *bk[ds::NL], *bv[ds::NL];
    float *part, *base, *js, *state, *mk, *jd, *score, *frnn;
    float* mpart = nullptr;   // split-K partials of the tensor-core matvecs [8][B][QKV_ROWS]
    int *cand, *ncand, *ticket;
    int *d_anchor, *d_pos0, *d_draft; float* d_conf;
    float *d_u, *d_itemp; int* qid; float* qp;   // sampled drafting: uniforms, 1/T (0 = greedy), drawn-from distributions
    int* h_out = nullptr;   // pinned: [KMAX] drafts then [KMAX] conf (as float bits)
    // injection rows
    char* iarena = nullptr; long irs = 0; int imax = 256;
    float* feat;
    int cap;
    uint8_t* hq = nullptr; half* hd = nullptr;   // 4-bit copy of the target head (drafting)
    bool head4 = getenv("ORINFER_DRAFT_HEAD8") == nullptr;
    int nct = getenv("ORINFER_DRAFT_NC") ? atoi(getenv("ORINFER_DRAFT_NC")) : 2048;
    // attention: tensor-core kernel with depth-dependent splits (k_ds_fa); ORINFER_DRAFT_ATTN_OLD=1: the per-warp
    // key walk with 8 splits (k_ds_attn) for A/B
    bool attn_old = getenv("ORINFER_DRAFT_ATTN_OLD") != nullptr;
    cudaGraphExec_t g[ds::KMAX + 1] = {};   // draft graph per number of draft positions
    size_t gnodes = 0;

    template <class T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, v.size() * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }

    Drafter(Engine& eng, const char* path, float* feat_ring, int ctx_cap) : e(eng), feat(feat_ring), cap(ctx_cap) {
        gguf::File gf(path);
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
        auto raw = [&](const gguf::Tensor& t) { std::vector<uint8_t> b(t.bytes); fseek(f, (long) t.offset, SEEK_SET); if (fread(b.data(), 1, t.bytes, f) != t.bytes) { fprintf(stderr, "short read %s\n", t.name.c_str()); exit(1); } return b; };
        auto f32 = [&](const std::string& n, size_t cnt) {
            const auto& t = gf.get(n);
            if (t.type != gguf::F32 || t.bytes != cnt * 4) { fprintf(stderr, "drafter: %s: unexpected type/size\n", n.c_str()); exit(1); }
            auto b = raw(t); std::vector<float> v(cnt); memcpy(v.data(), b.data(), cnt * 4); return up(v);
        };
        auto bf16 = [&](const std::string& n, size_t cnt) {
            const auto& t = gf.get(n);
            if (t.type != gguf::BF16 || t.bytes != cnt * 2) { fprintf(stderr, "drafter: %s: unexpected type/size\n", n.c_str()); exit(1); }
            auto b = raw(t); std::vector<uint16_t> v(cnt); memcpy(v.data(), b.data(), cnt * 2); return up(v);
        };
        // Q8_0 [rows][K] tensors appended to code / scale host planes
        // interleaved (ds::q8i_addr) codes for the tensor-core matvecs; rows appended
        auto q8i = [&](const std::string& n, int rows, int K, std::vector<int8_t>& c, std::vector<half>& s) {
            const auto& t = gf.get(n);
            if (t.type != gguf::Q8_0 || t.ne.size() != 2 || (int) t.ne[0] != K || (int) t.ne[1] != rows) { fprintf(stderr, "drafter: %s: unexpected shape/type\n", n.c_str()); exit(1); }
            auto b = raw(t);
            const size_t c0 = c.size();
            c.resize(c0 + (size_t) rows * K);
            for (long r = 0; r < rows; ++r)
                for (int kb = 0; kb < K / 32; ++kb) {
                    const uint8_t* p = b.data() + ((size_t) r * (K / 32) + kb) * 34;
                    half h; memcpy(&h, p, 2); s.push_back(h);
                    for (int j = 0; j < 32; ++j) c[c0 + ds::q8i_addr(r, K, kb, j)] = (int8_t) p[2 + j];
                }
        };
        auto q8 = [&](const std::string& n, int rows, int K, std::vector<int8_t>& c, std::vector<half>& s) {
            const auto& t = gf.get(n);
            if (t.type != gguf::Q8_0 || t.ne.size() != 2 || (int) t.ne[0] != K || (int) t.ne[1] != rows) { fprintf(stderr, "drafter: %s: unexpected shape/type\n", n.c_str()); exit(1); }
            auto b = raw(t);
            const size_t nb = (size_t) rows * K / 32;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* p = b.data() + i * 34;
                half h; memcpy(&h, p, 2); s.push_back(h);
                for (int j = 0; j < 32; ++j) c.push_back((int8_t) p[2 + j]);
            }
        };
        if ((int) gf.num["dflash.block_count"] != ds::NL || (int) gf.num["dflash.block_size"] != ds::B || (int) gf.num["dflash.embedding_length"] != E) {
            fprintf(stderr, "drafter: unexpected hyper-parameters\n"); exit(1);
        }
        std::vector<int8_t> cc; std::vector<half> cs;
        for (int l = 0; l < ds::NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            ds::DLayer& d = L[l];
            d.attn_norm = f32(p + "attn_norm.weight", E); d.ffn_norm = f32(p + "ffn_norm.weight", E);
            d.q_norm = f32(p + "attn_q_norm.weight", ds::DHD); d.k_norm = f32(p + "attn_k_norm.weight", ds::DHD);
            d.k_ctx_norm = f32(p + "attn_k_ctx_norm.weight", ds::DHD);
            d.ctx_mix = f32(p + "ctx_mix.weight", 4); d.ctx_norm = f32(p + "ctx_norm.weight", E);
            std::vector<int8_t> c; std::vector<half> s;
            q8i(p + "attn_q.weight", ds::DQ, E, c, s); q8i(p + "attn_k.weight", ds::DKVD, E, c, s); q8i(p + "attn_v.weight", ds::DKVD, E, c, s);
            d.qkv_c = up(c); d.qkv_s = up(s); c.clear(); s.clear();
            q8i(p + "attn_output.weight", E, ds::DQ, c, s); d.o_c = up(c); d.o_s = up(s); c.clear(); s.clear();
            q8i(p + "ffn_gate.weight", ds::DFF, E, c, s); q8i(p + "ffn_up.weight", ds::DFF, E, c, s); d.gu_c = up(c); d.gu_s = up(s); c.clear(); s.clear();
            q8i(p + "ffn_down.weight", E, ds::DFF, c, s); d.dn_c = up(c); d.dn_s = up(s);
            q8(p + "attn_k_ctx.weight", ds::DKVD, E, cc, cs); q8(p + "attn_v_ctx.weight", ds::DKVD, E, cc, cs);
            d.K = dalloc<half>((size_t) cap * ds::DKVD); d.V = dalloc<half>((size_t) cap * ds::DKVD);
        }
        ctx_c = up(cc); ctx_s = up(cs);
        tok_norm = f32("token_embd_norm.weight", E); out_norm = f32("output_norm.weight", E);
        mmix = f32("markov_ctx_mix.weight", 4); mnorm = f32("markov_ctx_norm.weight", E);
        w2b = f32("markov_w2.bias", VOCAB); jb = f32("joint_proj.bias", ds::NJ);
        mask = bf16("mask_embd.weight", (size_t) (ds::B - 1) * E);
        w1 = bf16("markov_w1.weight", (size_t) VOCAB * ds::RANK); w2 = bf16("markov_w2.weight", (size_t) VOCAB * ds::RANK);
        jp = bf16("joint_proj.weight", (size_t) ds::NJ * ds::JIN);
        fclose(f);
        // block-row arena
        size_t off = 0;
        auto take = [&](size_t bytes) { const size_t o = off; off += (bytes + 255) & ~(size_t) 255; return o; };
        const size_t o_x = take(E * 4), o_act = take(ACT_E), o_qkv = take(ds::QKV_ROWS * 4), o_q = take(ds::DQ * 4), o_aact = take(ds::ACT_DQ);
        const size_t o_o = take(E * 4), o_gu = take(2 * ds::DFF * 4), o_fact = take(ds::ACT_FF), o_hid = take(E * 4), o_hact = take(ACT_E);
        brs = (long) off;
        CK(cudaMalloc(&barena, ds::B * off)); CK(cudaMemset(barena, 0, ds::B * off));
        br.x = (float*) (barena + o_x); br.act = (int8_t*) (barena + o_act); br.qkv = (float*) (barena + o_qkv); br.q = (float*) (barena + o_q);
        br.aact = (int8_t*) (barena + o_aact); br.o = (float*) (barena + o_o); br.gu = (float*) (barena + o_gu); br.fact = (int8_t*) (barena + o_fact);
        br.hid = (float*) (barena + o_hid); br.hact = (int8_t*) (barena + o_hact);
        for (int l = 0; l < ds::NL; ++l) { bk[l] = dalloc<half>(ds::B * ds::DKVD); bv[l] = dalloc<half>(ds::B * ds::DKVD); }
        part = dalloc<float>((size_t) std::max(ds::NSPL, ds::FA_NSPL) * ds::B * ds::DH * ds::DPART);
        CK(cudaFuncSetAttribute(ds::k_ds_fa, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ds::FA_SMEM));
        mpart = dalloc<float>((size_t) 8 * ds::B * ds::QKV_ROWS);
        base = dalloc<float>((size_t) ds::KMAX * VOCAB_ROWS);
        js = dalloc<float>(ds::KMAX * ds::NJ); state = dalloc<float>(ds::RANK); mk = dalloc<float>(ds::RANK); jd = dalloc<float>(ds::NJ);
        score = dalloc<float>(ds::NCMAX); frnn = dalloc<float>(E);
        cand = dalloc<int>((size_t) ds::KMAX * ds::NCMAX); ncand = dalloc<int>(ds::KMAX); ticket = dalloc<int>(4);
        d_anchor = dalloc<int>(1); d_pos0 = dalloc<int>(1); d_draft = dalloc<int>(ds::KMAX); d_conf = dalloc<float>(ds::KMAX);
        d_u = dalloc<float>(ds::KMAX); d_itemp = dalloc<float>(1); qid = dalloc<int>(ds::KMAX * 64); qp = dalloc<float>(ds::KMAX * 64);
        CK(cudaMallocHost(&h_out, 2 * ds::KMAX * 4));
        irs = (long) (((size_t) 3 * ACT_E + ds::NL * ds::CTX_ROWS * 4 + 255) & ~(size_t) 255);
        CK(cudaMalloc(&iarena, (size_t) imax * irs));
        if (head4) {
            CK(cudaMalloc(&hq, (size_t) VOCAB_ROWS * E / 2)); CK(cudaMalloc(&hd, (size_t) VOCAB_ROWS * E / 32 * 2));
            with_fmt<E, M_HEAD>(e.m.head, [&](auto f, auto) {
                const long warps = (long) VOCAB_ROWS * (E / 32);
                ds::k_ds_q40<<<(unsigned) ((warps * 32 + 255) / 256), 256>>>(f, VOCAB_ROWS, hq, hd);
            });
            CK(cudaDeviceSynchronize());
        }
        printf("drafter: %s, context cache %d positions, %s head, %d Markov candidates\n", path, cap, head4 ? "4-bit copy of the" : "the target", nct);
    }

    ds::BP bp(const float* norm) const {
        ds::BP p{}; p.r = br; p.rs = brs; p.anchor = d_anchor; p.pos0 = d_pos0;
        p.tok_embd = e.m.tok_embd; p.tok_norm = tok_norm; p.mask = mask; p.norm = norm;
        return p;
    }
    ds::MkP mkp() const {
        ds::MkP p{};
        p.jp = jp; p.js = js; p.w1 = w1; p.w2 = w2; p.w2b = w2b; p.base = base; p.cand = cand; p.ncand = ncand;
        p.state = state; p.mk = mk; p.jd = jd; p.ticket = ticket; p.score = score; p.anchor = d_anchor; p.draft = d_draft; p.conf = d_conf;
        p.u = d_u; p.itemp = d_itemp; p.qid = qid; p.qp = qp;
        return p;
    }

    // features of positions [b, b + n) (in the ring) into the drafter context; f_rnn = the last one's
    // DFlash2 (spec_dflash2.cuh): when attached, drafting and context injection go to it; d_draft / qid / qp / h_out
    // / cap point at its buffers, so Spec and the server use it unchanged
    Drafter2* alt = nullptr;
    void attach(Drafter2* a) { alt = a; a->use_head(hq, hd); d_draft = a->d_draft; qid = a->qid; qp = a->qp; h_out = a->h_out; cap = a->cap; }
    void inject(int b, int n) {
        if (alt) { alt->inject(b, n); return; }
        cudaStream_t st = e.st;
        for (int c0 = 0; c0 < n; c0 += imax) {
            const int m = std::min(imax, n - c0);
            ds::InjP P{};
            P.feat = feat; P.base = b + c0; P.n = m;
            for (int l = 0; l < ds::NL; ++l) { P.mix[l] = L[l].ctx_mix; P.norm[l] = L[l].ctx_norm; }
            P.mmix = mmix; P.mnorm = mnorm; P.act = (int8_t*) iarena; P.rs = irs; P.frnn = frnn;
            ds::k_ds_mix<<<m, GT, 0, st>>>(P);
            int8_t* a = (int8_t*) iarena;
            float* y = (float*) (iarena + 3 * ACT_E);
            mv::FQ8<E> fq{ctx_c, ctx_s};
            for (int r0 = 0; r0 < m; r0 += 8) {  // weights re-read per 8 rows (15 MB, ~0.1 ms)
                int8_t* ar = a + (long) r0 * irs;
                vr::k_vr_mv<mv::FQ8<E>, E, 2, 8, 8><<<ds::NL * ds::CTX_ROWS / 16, 256, 0, st>>>(fq, ds::NL * ds::CTX_ROWS, ds::CTX_ROWS, 2 * ds::CTX_ROWS,
                    ar, ar + ACT_E, ar + 2 * ACT_E, (float*) ((char*) y + (long) r0 * irs), irs, std::min(8, m - r0));
            }
            ds::CtxP C{};
            C.kv = y; C.rs = irs; C.base = b + c0;
            for (int l = 0; l < ds::NL; ++l) { C.K[l] = L[l].K; C.V[l] = L[l].V; C.kn[l] = L[l].k_ctx_norm; }
            ds::k_ds_ctx_store<<<dim3(m, ds::NL), 512, 0, st>>>(C);
        }
        CK(cudaGetLastError());
    }

    // block-row matvec on the tensor cores, K split S ways (partials summed in split order)
    template <int WF, int K>
    void mma(const void* w, const half* d, int M, const int8_t* act, float* y, int S) {
        if (S == 1) { ds::k_ds_mma<WF, K><<<dim3(M / 64, 1), 128, 0, e.st>>>(w, d, M, act, brs, ds::B, y, brs / 4, 0); return; }
        const long ps = (long) ds::B * M;
        ds::k_ds_mma<WF, K><<<dim3(M / 64, S), 128, 0, e.st>>>(w, d, M, act, brs, ds::B, mpart, M, ps);
        ds::k_ds_sum<<<dim3((M + 255) / 256, ds::B), 256, 0, e.st>>>(mpart, M, ps, S, M, y, brs / 4);
    }
    void enqueue_draft(int nk) {
        cudaStream_t st = e.st;
        ds::k_ds_embed<<<ds::B, GT, 0, st>>>(bp(L[0].attn_norm));
        for (int l = 0; l < ds::NL; ++l) {
            const ds::DLayer& d = L[l];
            const ds::BP p = bp(d.ffn_norm);
            mma<0, E>(d.qkv_c, d.qkv_s, ds::QKV_ROWS, br.act, br.qkv, 2);
            ds::k_ds_qk<<<ds::B, 1024, 0, st>>>(p, d.q_norm, d.k_norm, bk[l], bv[l]);
            if (attn_old) {
                ds::k_ds_attn<<<dim3(ds::DKV, ds::NSPL), 256, 0, st>>>(p, d.K, d.V, bk[l], bv[l], l != 1, part);
                ds::k_ds_attn_merge<<<ds::B, GT, 0, st>>>(p, part);
            } else {
                ds::k_ds_fa<<<dim3(ds::DKV, ds::FA_NSPL), 256, ds::FA_SMEM, st>>>(p, d.K, d.V, bk[l], bv[l], l != 1, part);
                ds::k_ds_fa_merge<<<ds::B, GT, 0, st>>>(p, part, l != 1);
            }
            mma<0, ds::DQ>(d.o_c, d.o_s, E, br.aact, br.o, 8);
            ds::k_ds_resid<<<ds::B, GT, 0, st>>>(p, br.o, 0);
            mma<0, E>(d.gu_c, d.gu_s, 2 * ds::DFF, br.act, br.gu, 1);
            ds::k_ds_silu<<<ds::B, GT, 0, st>>>(p);
            mma<0, ds::DFF>(d.dn_c, d.dn_s, E, br.fact, br.o, 8);
            ds::k_ds_resid<<<ds::B, GT, 0, st>>>(bp(l + 1 < ds::NL ? L[l + 1].attn_norm : out_norm), br.o, l + 1 == ds::NL);
        }
        const ds::BP p = bp(nullptr);
        if (head4) {  // rows 1..KMAX of the block, int8 tensor cores
            ds::k_ds_mma<1, E><<<dim3(VOCAB_ROWS / 64, 1), 128, 0, st>>>(hq, hd, VOCAB_ROWS, (const int8_t*) ((const char*) br.hact + brs), brs, ds::KMAX, base, VOCAB_ROWS, 0);
        } else with_fmt<E, M_HEAD>(e.m.head, [&](auto f, auto) {
            using F = decltype(f); constexpr int RP = mv::rpw_for(F::CPR);
            ds::k_ds_head<F, 8><<<VOCAB_ROWS / RP / 8, 256, 0, st>>>(f, p, base);
        });
        ds::k_ds_jst<<<ds::NJ / 8, 256, 0, st>>>(p, jp, jb, frnn, js);
        ds::k_ds_topc<<<nk, 1024, 0, st>>>(base, cand, ncand, nct);
        const ds::MkP mp = mkp();
        for (int i = 0; i < nk; ++i) {
            ds::k_ds_step_a<<<ds::NJ / 8, 256, 0, st>>>(mp, i);
            ds::k_ds_step_b<<<64, 256, 0, st>>>(mp, i);
        }
        CK(cudaMemcpyAsync(h_out, d_draft, ds::KMAX * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_out + ds::KMAX, d_conf, ds::KMAX * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaGetLastError());
    }
    void capture(int nk = ds::KMAX) {
        if (alt) { alt->capture(nk); return; }
        if (g[nk]) return;
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal));
        enqueue_draft(nk);
        CK(cudaStreamEndCapture(e.st, &gr));
        CK(cudaGraphInstantiate(&g[nk], gr, 0));
        CK(cudaGraphGetNodes(gr, nullptr, &gnodes));
        CK(cudaGraphDestroy(gr));
    }
    // drafting temperature (0 = greedy argmax drafts)
    void set_temp(float t) { if (alt) alt->set_temp(t); const float it = t > 0.f ? 1.f / t : 0.f; CK(cudaMemcpy(d_itemp, &it, 4, cudaMemcpyHostToDevice)); }
    // KMAX drafts for the block anchored at (anchor, pos0); results in h_out after the stream syncs.
    // h_in: pinned scratch [2 + KMAX]; u: KMAX uniforms for sampled drafting or nullptr
    void draft(int anchor, int pos0, int* h_in, const float* u = nullptr, int nk = ds::KMAX) {
        if (alt) { alt->draft(anchor, pos0, h_in, u, nk); return; }
        h_in[0] = anchor; h_in[1] = pos0;
        if (u) memcpy(h_in + 2, u, ds::KMAX * 4);
        CK(cudaMemcpyAsync(d_anchor, h_in, 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(d_pos0, h_in + 1, 4, cudaMemcpyHostToDevice, e.st));
        if (u) CK(cudaMemcpyAsync(d_u, h_in + 2, ds::KMAX * 4, cudaMemcpyHostToDevice, e.st));
        capture(nk);
        CK(cudaGraphLaunch(g[nk], e.st));
    }
    // timing only (Spec::fill_depth): context rows [0, P) replicated up to D (the attached DFlash2's when there is one:
    // this drafter's own cache then holds only 2 x B positions)
    void fill_depth(int P, int D) {
        if (alt) { alt->fill_depth(P, D); return; }
        for (int l = 0; l < ds::NL; ++l)
            for (int p = P; p < D; p += P) {
                const size_t n = (size_t) std::min(P, D - p) * ds::DKVD * 2;
                CK(cudaMemcpyAsync(L[l].K + (size_t) p * ds::DKVD, L[l].K, n, cudaMemcpyDeviceToDevice, e.st));
                CK(cudaMemcpyAsync(L[l].V + (size_t) p * ds::DKVD, L[l].V, n, cudaMemcpyDeviceToDevice, e.st));
            }
    }
    const int* drafts() const { return h_out; }
    float conf(int i) const { float v; memcpy(&v, h_out + ds::KMAX + i, 4); return v; }
};

// ================================================================================================ speculative engine
// The engine-level interface for a resident process (CLI or server):
//   Spec sp(eng, drafter_gguf, ctx);           // once, after Engine + alloc_prefill + capture
//   sp.prefill(toks, n, pos0);                  // instead of eng.prefill: also feeds the drafter context
//   int tok = sp.first_token(cfg);              // the token after the prompt (greedy or sampled)
//   sp.generate(tok, pos, n, cfg, emit, &st);   // emit(token) per committed token, return false to stop
// cfg.mode: SPEC_OFF = plain decode steps; SPEC_FIXED = cfg.k drafts verified every round; SPEC_AUTO = gate.
// Greedy output is identical to plain greedy decode in every mode (verify rows = decode arithmetic).
enum { SPEC_OFF = 0, SPEC_FIXED = 1, SPEC_AUTO = 2 };
// draft sources (SpecCfg::src): the DSpark drafter, lookup drafting from the context, or both (the gate picks per round)
enum { SRC_DSPARK = 1, SRC_LOOKUP = 2, SRC_BOTH = 3 };
// return values of generate()'s emit callback
enum { EMIT_STOP_UNFED = -1,   // stop; this token is not fed to the model (an end-of-generation token, a cancel)
       EMIT_STOP = 0,          // stop after this token; it is fed (the state includes it)
       EMIT_CONT = 1 };
struct SpecCfg {
    int mode = SPEC_AUTO;
    int k = 3;                 // fixed: drafts per round; auto: the most drafts the gate may verify (and the drafter computes)
    int src = SRC_BOTH;        // draft sources (SPEC_AUTO); SPEC_FIXED with SRC_LOOKUP = k lookup drafts every round (stest)
    int k_lookup = 7;          // the most lookup drafts per round (verify rows k_lookup + 1 <= vr::RMAX)
    float temp = 0.f; int top_k = 0; float top_p = 1.f;
    float min_p = 0.f;                          // on the top-p prefix: keep p >= min_p * p_max (forces the truncated list)
    float presence = 0.f, frequency = 0.f;      // OpenAI presence / frequency penalties over the emitted tokens
    std::vector<std::pair<int, float>> bias;    // OpenAI logit_bias (token, added logit), at most Spec::MAX_BIAS
    int plain_first = 0;                        // the first N tokens fed by plain steps: a chat reply starts with a
                                                // control marker, so its first visible token is the second one, which a
                                                // plain step delivers 27 ms after the first instead of a round's ~50 ms
    int align = 0;                              // > 0: no verify round crosses a multiple of `align` positions, so a
                                                // round ends exactly on it (the server's decode checkpoints land on the
                                                // same positions as with plain decode)
    uint64_t seed = 1;
    bool verbose = false;
    bool wallclock_gate = false;   // A/B only: the gate on measured times (decisions depend on timing: not reproducible)
};
// Gate cost model: ms of the plain decode step, the draft graph (incl. injection of one position) and verify calls of
// R rows at the context depths CM_DEPTH (linear in between and, from the last two columns, beyond the last: past the
// 1,024-position sliding window every cost grows linearly with the full-attention cache; the costs are not linear in
// depth below it). Fixed per weights file (measured with
// `orinfer M scal` under gpu-run bench, MAXN + jetson_clocks), so that the gate's decisions are a function of the
// token history, the drafter's confidences and the acceptance outcomes only: two runs (or two server starts) with the
// same seed give the same text. Unknown files use the costs `calibrate()` measures (fixed for the process).
constexpr int CM_ND = 11;
constexpr int CM_DEPTH[CM_ND] = {0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072};
struct CostModel {
    const char* file;   // basename of the weights file
    double plain[CM_ND], draft[CM_ND];
    double ver[vr::RMAX + 1][CM_ND];   // [R][depth]
    static double at(const double* y, int pos) {
        if (pos <= 0) return y[0];
        for (int i = 1; i < CM_ND; ++i)
            if (pos <= CM_DEPTH[i]) return y[i - 1] + (y[i] - y[i - 1]) * (pos - CM_DEPTH[i - 1]) / (double) (CM_DEPTH[i] - CM_DEPTH[i - 1]);
        return y[CM_ND - 1] + (y[CM_ND - 1] - y[CM_ND - 2]) * (pos - CM_DEPTH[CM_ND - 1]) / (double) (CM_DEPTH[CM_ND - 1] - CM_DEPTH[CM_ND - 2]);
    }
};
#include "spec_calib.h"
#include "spec_lookup_calib.h"
#include "spec_calib_df2.h"
static const CostModel kCostTables[] = {
#include "spec_costs.h"
#include "spec_costs_df2.h"
};
struct SpecStats {
    int rounds = 0, plain = 0, wasted_drafts = 0;   // verify rounds, plain steps, drafts thrown away by the gate
    int capped = 0;                                 // sampled steps whose top-p / min-p set was cut by the 1,024-token list
    long drafted = 0, accepted = 0, emitted = 0;
    long kept = 0;                                  // tokens committed by verify rounds (anchor + accepted drafts)
    int width[vr::RMAX + 1] = {};                   // verify calls per width
    // the lookup rounds among them (rounds, drafted, accepted, kept count both sources; these the lookup share)
    int rounds_l = 0; long drafted_l = 0, accepted_l = 0, kept_l = 0;
    int width_l[vr::RMAX + 1] = {};
    double ms_draft = 0, ms_verify = 0, ms_plain = 0, ms_inject = 0, ms_total = 0;
    double ms_launch_v = 0, ms_launch_d = 0;        // host time inside the verify / draft graph launch calls
    uint64_t dhash = 1469598103934665603ull;         // FNV-1a over the gate's decisions (0 = plain step, R*16+a = round)
    void decide(int v) { dhash = (dhash ^ (uint64_t) (v + 1)) * 1099511628211ull; }
    void print(FILE* f) const {
        fprintf(f, "spec: %ld tokens, %d verify rounds (%.2f tokens/round), %d plain steps, %d drafts discarded by the gate\n", emitted, rounds,
                rounds ? (double) (emitted - plain) / rounds : 0.0, plain, wasted_drafts);
        fprintf(f, "spec: drafted %ld accepted %ld (%.1f%%); widths:", drafted, accepted, drafted ? 100.0 * accepted / drafted : 0.0);
        for (int r = 2; r <= vr::RMAX; ++r) fprintf(f, " %d:%d", r, width[r]);
        fprintf(f, "\nspec: lookup rounds %d (%.2f tokens/round), drafted %ld accepted %ld; widths:", rounds_l,
                rounds_l ? (double) kept_l / rounds_l : 0.0, drafted_l, accepted_l);
        for (int r = 2; r <= vr::RMAX; ++r) fprintf(f, " %d:%d", r, width_l[r]);
        fprintf(f, "\nspec: ms draft %.1f verify %.1f plain %.1f inject %.1f total %.1f\n", ms_draft, ms_verify, ms_plain, ms_inject, ms_total);
    }
};

struct Spec {
    Engine& e;
    float* feat;
    Verify ver;
    Drafter dr;
    int inj_upto = 0;
    float* stage_f = nullptr; half* stage_h = nullptr;
    cudaGraphExec_t graph_tap = nullptr;
    int* h_io = nullptr;   // pinned scratch
    // gate: cost model (fixed) and confidence calibration. cv / cdraft / cplain: measured times (calibrate(), then
    // EMAs of the measured round times); used by the gate only with ORINFER_GATE_WALLCLOCK=1 (the old, timing-
    // dependent gate, kept for A/B: not reproducible)
    double cv[vr::RMAX + 1] = {}, cdraft = 6.0, cplain = 27.0;
    CostModel cm{};
    bool cm_fixed = false;              // cm from kCostTables (else from calibrate())
    bool scale_unknown = true;          // no table for this file: scale the default table by calibrate()'s timings
                                        // (false: keep the default table, so that decisions never depend on timing)
    double cal_dev = -1;                // calibrate(): largest relative deviation of today's machine from the table
    bool wallclock = false;             // set per generate(): cfg.wallclock_gate or ORINFER_GATE_WALLCLOCK
    const bool calkeep = getenv("ORINFER_GATE_CALKEEP") != nullptr;   // keep the confidence calibration across requests
    double c_plain(int pos) const { return wallclock ? cplain : CostModel::at(cm.plain, pos); }
    double c_draft(int pos) const { return wallclock ? cdraft : CostModel::at(cm.draft, pos); }
    double c_ver(int R, int pos) const { return wallclock ? cv[R] : CostModel::at(cm.ver[R], pos); }
    static constexpr int NBIN = 10;
    double cal_n[NBIN], cal_a[NBIN];
    double ratio_ema = 1.0;
    // gate tuning (env for A/B): EMA decay of the realized round/plain throughput ratio, the ratio below which drafting
    // pauses, the first pause length (doubles while probes fail), the margin a width must beat plain steps by
    double g_decay = getenv("ORINFER_GATE_DECAY") ? atof(getenv("ORINFER_GATE_DECAY")) : 0.85;
    double g_lo = getenv("ORINFER_GATE_LO") ? atof(getenv("ORINFER_GATE_LO")) : 0.85;
    // deep contexts: optional rise of the pause threshold beyond g_lo_d0 positions, linearly to 1.0 (break-even with
    // plain decoding) at g_lo_d1. It was on (8k -> 32k) while a draft cost a growing share of a plain step (16 % at
    // depth 0, 37 % at 32k: the drafter's global layer was latency-bound). With the tensor-core drafter attention the
    // share stays 16-18 % at every depth (cost tables: 4.35 / 26.41 ms at 0, 6.15 / 33.96 at 32k, 7.08 / 40.23 at
    // 64k), and verify costs keep their shallow ratio to a plain step, so the shallow tuning holds at depth: off by
    // default (ORINFER_GATE_LO_D0=8192 restores the old rule).
    int g_lo_d0 = getenv("ORINFER_GATE_LO_D0") ? atoi(getenv("ORINFER_GATE_LO_D0")) : 1 << 30;
    int g_lo_d1 = getenv("ORINFER_GATE_LO_D1") ? atoi(getenv("ORINFER_GATE_LO_D1")) : 32768;
    double lo_at(int pos) const {
        if (pos <= g_lo_d0 || g_lo >= 1.0) return g_lo;
        return g_lo + (1.0 - g_lo) * std::min(1.0, (pos - g_lo_d0) / (double) std::max(1, g_lo_d1 - g_lo_d0));
    }
    // pause also after this many consecutive drafts the per-round gate threw away (their ratio, plain / (draft +
    // plain) ~ 0.85, sits at the EMA threshold, so the EMA alone would not stop a run of useless drafts); 0 = off
    int g_waste = getenv("ORINFER_GATE_WASTE") ? atoi(getenv("ORINFER_GATE_WASTE")) : 3;
    int waste_run = 0;
    int g_backoff = getenv("ORINFER_GATE_BACKOFF") ? atoi(getenv("ORINFER_GATE_BACKOFF")) : 8;
    double g_margin = getenv("ORINFER_GATE_MARGIN") ? atof(getenv("ORINFER_GATE_MARGIN")) : 1.0;
    double cal_ns[NBIN], cal_as[NBIN];   // the same for sampled drafts (acceptance min(1, p/q))
    int plain_left = 0, backoff = 8;
    // sampling
    smp::Dist* d_dist = nullptr; float* d_uacc = nullptr; int* d_acc = nullptr; float* h_u = nullptr;
    std::mt19937_64 rng{1};
    void seed(uint64_t s) { rng.seed(s); }
    float uni() { const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(rng); return std::min(u, std::nextafter(1.0f, 0.0f)); }
    static smp::SP sparams(const SpecCfg& c) {
        smp::SP p{}; p.inv_temp = 1.f / c.temp; p.top_k = c.top_k; p.top_p = c.top_p; p.min_p = c.min_p;
        p.full = c.top_k == 0 && c.top_p >= 1.f && c.min_p <= 0.f; return p;
    }
    // sample rows 0..k (k drafts in dr.d_draft / dr.qid / dr.qp) of logits lg0 (row stride ld floats):
    // out = {accepted, next token, capped} (pinned, 3 ints). dd / qid / qp: another draft source's drafts and draft
    // distributions (lookup: a point mass on each draft), default the drafter's
    void sample_rows(const SpecCfg& c, const float* lg0, long ld, int k, int* out, const int* dd = nullptr, const int* qid = nullptr,
                     const float* qp = nullptr) {
        const smp::SP sp = sparams(c);
        for (int i = 0; i <= k; ++i) h_u[i] = uni();
        CK(cudaMemcpyAsync(d_uacc, h_u, (k + 1) * 4, cudaMemcpyHostToDevice, e.st));
        smp::k_dist<<<k + 1, 1024, 0, e.st>>>(lg0, ld, sp, d_dist);
        smp::AccP A{lg0, ld, sp, d_dist, k, dd ? dd : dr.d_draft, qid ? qid : dr.qid, qp ? qp : dr.qp, d_uacc, d_acc};
        smp::k_accept<<<1, 1024, 0, e.st>>>(A);
        CK(cudaMemcpyAsync(out, d_acc, 12, cudaMemcpyDeviceToHost, e.st));
    }

    // ---- lookup drafting (lookup.h). The token history of the engine state: Spec::prefill / prefill_seq record their
    // tokens, generate() its fed tokens; a server sets ext_hist to its own token list, synced at every generate().
    lk::Lookup look;
    const std::vector<int>* ext_hist = nullptr;
    // acceptance by match-length bin, [greedy, sampled][M, A, D]: M = no DSpark draft this round; A / D = DSpark drafted
    // and its draft agrees with the lookup draft up to this position / not (lookup.h)
    enum { LT_M = 0, LT_A = 1, LT_D = 2 };
    double lcal_n[2][3][lk::NBIN], lcal_a[2][3][lk::NBIN];
    double lp(int t, int tb, int b) const { return lcal_a[t][tb][b] / lcal_n[t][tb][b]; }
    int *d_ltok = nullptr, *d_lqid = nullptr; float* d_lqp = nullptr;   // lookup drafts, their point-mass q (sampling)
    // a lookup round skips the DSpark draft when the first lookup token's acceptance (table M) is at least lk_tau;
    // prior weight of the held-out calibration (pseudo-observations per bin)
    double lk_tau = getenv("ORINFER_LOOKUP_TAU") ? atof(getenv("ORINFER_LOOKUP_TAU")) : 0.95;
    double lk_w = getenv("ORINFER_LOOKUP_CALW") ? atof(getenv("ORINFER_LOOKUP_CALW")) : 32.0;
    void lcal_prior() {
        for (int t = 0; t < 2; ++t)
            for (int tb = 0; tb < 3; ++tb)
                for (int i = 0; i < lk::NBIN; ++i) {
                    const double n = kLookupPrior[t][tb][i][0], a = kLookupPrior[t][tb][i][1];
                    if (n >= 4 && lk_w > 0) { lcal_n[t][tb][i] = std::min(n, lk_w); lcal_a[t][tb][i] = lcal_n[t][tb][i] * a / n; }
                    else { lcal_n[t][tb][i] = 4.0; lcal_a[t][tb][i] = 4.0 * kLookupPrior0[tb]; }
                }
    }
    // expected tokens per ms of verifying k = 1..kl lookup drafts lt (match length m); the best k, or 0. nd > 0: the
    // DSpark drafts d[0..nd) of this round give the agreement tables (A while they agree, else D; M beyond nd)
    int pick_lookup(const SpecCfg& c, int pos, const int* lt, int m, int kl, const int* d, int nd, double& val) const {
        const int t = c.temp > 0.f;
        double ek = 1.0, run = 1.0; int best = 0; val = 0;
        bool agree = true;
        for (int k = 1; k <= kl; ++k) {
            const int b = lk::bin_of(m + k - 1);
            int tb = LT_M;
            if (k <= nd) { agree = agree && d[k - 1] == lt[k - 1]; tb = agree ? LT_A : LT_D; }
            run *= lp(t, tb, b);
            ek += run;
            const double v = ek / c_ver(k + 1, pos);
            if (v > val) { val = v; best = k; }
        }
        return best;
    }
    // the lookup draft lt[0..nl) against the tokens that followed (nx[0..known)): calibration of the tables used
    // (every round, also when the lookup draft was not verified: the committed tokens show whether it would have held)
    void lookup_learn(int t, const int* lt, int nl, int m, const int* nx, int known, const int* d, int nd) {
        bool agree = true;
        for (int j = 0; j < std::min(nl, known); ++j) {
            const bool ok = lt[j] == nx[j];
            const int b = lk::bin_of(m + j);
            lcal_n[t][LT_M][b] += 1; lcal_a[t][LT_M][b] += ok;
            if (j < nd) { agree = agree && d[j] == lt[j]; const int tb = agree ? LT_A : LT_D; lcal_n[t][tb][b] += 1; lcal_a[t][tb][b] += ok; }
            if (!ok) break;
        }
    }
    // the history holds exactly positions [0, pos) (unknown positions = -1, never matched)
    void look_at(int pos) {
        if (ext_hist) look.sync(ext_hist->data(), std::min((int) ext_hist->size(), pos));
        if (look.size() > pos) look.truncate(pos);
        while (look.size() < pos) look.push(-1);
    }

    // per request: the gate starts from the same state every time (the confidence calibration from its prior,
    // unless ORINFER_GATE_CALKEEP is set), so a seeded request is reproducible
    void reset_gate() { inj_upto = 0; reset_gate_keep_ctx(); }
    // the same without dropping the drafter context (a resident server whose state continues across requests)
    void reset_gate_keep_ctx() {
        plain_left = 0; backoff = g_backoff; ratio_ema = 1.0; waste_run = 0;
        if (!calkeep) cal_prior();
    }

    // ---- logit adjustments: OpenAI logit_bias and presence / frequency penalties (spec_sample.cuh, smp::k_adj_*).
    // Set per request with begin_adjust(cfg) (counts cleared), undone by end_adjust(). While active, every sampled
    // row (first token, plain steps, verify rows) is sampled from an adjusted copy; greedy takes its argmax.
    static constexpr int MAX_BIAS = 1024;
    float* d_adj = nullptr; int* d_apred = nullptr;
    float* d_biasv = nullptr; int* d_bias_ids = nullptr; float* d_bias_vals = nullptr; int nbias = 0;
    int *d_cnt = nullptr, *d_list = nullptr, *d_nlist = nullptr;
    bool adj_on = false; float pen_pres = 0.f, pen_freq = 0.f;
    void begin_adjust(const SpecCfg& c) {
        end_adjust();
        pen_pres = c.presence; pen_freq = c.frequency;
        nbias = (int) std::min(c.bias.size(), (size_t) MAX_BIAS);
        if (nbias) {
            std::vector<int> ids(nbias); std::vector<float> vals(nbias);
            for (int i = 0; i < nbias; ++i) { ids[i] = c.bias[i].first; vals[i] = c.bias[i].second; }
            CK(cudaMemcpyAsync(d_bias_ids, ids.data(), nbias * 4, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(d_bias_vals, vals.data(), nbias * 4, cudaMemcpyHostToDevice, e.st));
            smp::k_bias_set<<<(nbias + 255) / 256, 256, 0, e.st>>>(d_bias_ids, d_bias_vals, nbias, d_biasv);
            CK(cudaStreamSynchronize(e.st));
        }
        adj_on = nbias > 0 || pen_pres != 0.f || pen_freq != 0.f;
    }
    void end_adjust() {
        if (nbias) smp::k_bias_set<<<(nbias + 255) / 256, 256, 0, e.st>>>(d_bias_ids, nullptr, nbias, d_biasv);
        smp::k_cnt_reset<<<1, 1024, 0, e.st>>>(d_cnt, d_list, d_nlist);
        nbias = 0; adj_on = false;
    }
    // tokens emitted (they count for the penalties of every later row)
    void count_add(const int* t, int n) {
        if (!adj_on || (pen_pres == 0.f && pen_freq == 0.f)) return;
        for (int i0 = 0; i0 < n; i0 += 8) {
            smp::TokN T{}; T.n = std::min(8, n - i0);
            for (int i = 0; i < T.n; ++i) T.t[i] = t[i0 + i];
            smp::k_cnt_add<<<1, 32, 0, e.st>>>(T, d_cnt, d_list, d_nlist);
        }
    }
    // R adjusted rows of src (row stride lds floats) into d_adj (stride VOCAB_ROWS); row r also counts extra[0..r)
    void adjust(const float* src, long lds, int R, const int* extra, int nextra) {
        smp::AdjP A{};
        A.src = src; A.lds = lds; A.dst = d_adj; A.ldd = VOCAB_ROWS;
        A.bias = d_biasv; A.bias_ids = d_bias_ids; A.nbias = nbias;
        A.cnt = d_cnt; A.list = d_list; A.nlist = d_nlist; A.presence = pen_pres; A.frequency = pen_freq;
        A.nextra = std::min(nextra, 8);
        for (int i = 0; i < A.nextra; ++i) A.extra[i] = extra[i];
        smp::k_adj_copy<<<dim3(98, R), 256, 0, e.st>>>(A);
        smp::k_adj_fix<<<R, 256, 0, e.st>>>(A);
    }

    // ---- drafter context for a resident server. Invariant: the drafter's context rows [0, inj_upto) belong to
    // the engine's current token sequence (like full-attention KV rows, a row stays valid while the tokens before
    // it are unchanged), inj_upto <= the engine position.
    long ctx_holes = 0;   // positions a restore could not give drafter rows for (should stay 0, see serve.cuh)
    void rewind(int p) { if (inj_upto > p) inj_upto = p; if (look.size() > p) look.truncate(p); }
    // a prefill chunk [p0, p0 + T) went through Engine::prefill / prefill_seq (the chunk hook filled the ring rows)
    void fed_chunk(int p0, int T) {
        if (inj_upto < p0) { ctx_holes += p0 - inj_upto; inj_upto = p0; }   // proposals only: never wrong tokens
        if (inj_upto == p0) { dr.inject(p0, T); inj_upto = p0 + T; }
    }
    // inject everything up to position p (its features are still in the ring: generate() keeps the lag below NRING/2)
    void sync_ctx(int p) { if (inj_upto < p) { dr.inject(inj_upto, p - inj_upto); inj_upto = p; } }
    // the Markov context (features of the last injected position): checkpoints keep a copy for a restore that is
    // followed by no prefill
    void save_frnn(float* dst) { CK(cudaMemcpyAsync(dst, dr.frnn, E * 4, cudaMemcpyDeviceToDevice, e.st)); }
    void load_frnn(const float* src) { CK(cudaMemcpyAsync(dr.frnn, src, E * 4, cudaMemcpyDeviceToDevice, e.st)); }
    // a mixed prompt (token ids + image rows) at pos0 through the engine's chunk path, a chunk at a time so that every
    // chunk's features are injected before the next chunk overwrites the ring
    void prefill_seq(const mm::Seq& q, int pos0) {
        const int n = q.size();
        look.put(pos0, q.toks.data(), n);
        for (int c0 = 0; c0 < n; c0 += e.pf_tmax) {
            const int T = std::min(e.pf_tmax, n - c0);
            e.prefill(q.toks.data() + c0, T, pos0 + c0, T, nullptr, q.rows() > 0 ? q.emb.data() : nullptr);
            fed_chunk(pos0 + c0, T);
        }
        CK(cudaStreamSynchronize(e.st));
    }
    // prior: the held-out calibration (spec_calib.h) as at most `cal_w` pseudo-observations per bin, so that the online
    // updates of a request still move it; cal_w = 0 (ORINFER_GATE_CALW=0): acceptance = confidence, 4 observations
    double cal_w = getenv("ORINFER_GATE_CALW") ? atof(getenv("ORINFER_GATE_CALW")) : 32.0;
    void cal_prior() {
        lcal_prior();
        for (int i = 0; i < NBIN; ++i) {
            cal_n[i] = cal_ns[i] = 4.0; cal_a[i] = cal_as[i] = 4.0 * (i + 0.5) / NBIN;
            for (int t = 0; t < 2 && cal_w > 0; ++t) {
                const double n = (d2 ? kCalPriorDf2 : kCalPrior)[t][i][0], a = (d2 ? kCalPriorDf2 : kCalPrior)[t][i][1];
                if (n < 4) continue;
                const double w = std::min(n, cal_w);
                (t ? cal_ns : cal_n)[i] = w; (t ? cal_as : cal_a)[i] = w * a / n;
            }
        }
    }
    // the fixed cost table of this weights file, if there is one
    void costs_for(const char* model_path) {
        const char* b = strrchr(model_path, '/'); b = b ? b + 1 : model_path;
        if (d2) {  // the table measured with the DFlash2 drafter ("<file>+dflash2"), else the file's (DSpark draft costs)
            const std::string n2 = std::string(b) + "+dflash2";
            for (const auto& t : kCostTables) if (n2 == t.file) { cm = t; cm_fixed = true; return; }
        }
        for (const auto& t : kCostTables) if (!strcmp(t.file, b)) { cm = t; cm_fixed = true; return; }
    }
    static float* ring_alloc() { return dalloc<float>((size_t) vr::NRING * vr::NTAP * E); }
    // drafter2_path: a DFlash2 GGUF (spec_dflash2.cuh) that drafts instead of DSpark (the DSpark drafter is still loaded
    // for its 4-bit head copy, with a minimal context cache)
    Drafter2* d2 = nullptr;
    static int dspark_cap(int ctx, const char* d2p) { return d2p ? 2 * ds::B : ctx; }
    Spec(Engine& eng, const char* drafter_path, int ctx, const char* model_path = nullptr, const char* drafter2_path = nullptr)
        : e(eng), feat(ring_alloc()), ver(eng, feat), dr(eng, drafter_path, feat, dspark_cap(ctx, drafter2_path)) {
        if (drafter2_path) { d2 = new Drafter2(eng, drafter2_path, feat, ctx); dr.attach(d2); }
        stage_f = dalloc<float>((size_t) PF_TMAX * E); stage_h = dalloc<half>((size_t) PF_TMAX * E);
        CK(cudaMallocHost(&h_io, 64 * 4));
        CK(cudaMallocHost(&h_u, 64 * 4));
        CK(cudaMalloc(&d_dist, sizeof(smp::Dist) * vr::RMAX)); d_uacc = dalloc<float>(vr::RMAX + 1); d_acc = dalloc<int>(3);
        // logit adjustments (logit_bias, penalties): adjusted rows, their argmax, dense bias, emitted-token counts
        d_adj = dalloc<float>((size_t) vr::RMAX * VOCAB_ROWS); d_apred = dalloc<int>(vr::RMAX);
        d_biasv = dalloc<float>(VOCAB); d_bias_ids = dalloc<int>(MAX_BIAS); d_bias_vals = dalloc<float>(MAX_BIAS);
        d_cnt = dalloc<int>(VOCAB); d_list = dalloc<int>(VOCAB); d_nlist = dalloc<int>(1);
        CK(cudaMemset(d_biasv, 0, VOCAB * 4)); CK(cudaMemset(d_cnt, 0, VOCAB * 4)); CK(cudaMemset(d_nlist, 0, 4));
        {   // lookup drafts: q of draft i = a point mass, qid[i][0] = the draft (set per round), qp[i][0] = 1
            d_ltok = dalloc<int>(ds::KMAX); d_lqid = dalloc<int>(ds::KMAX * smp::QN); d_lqp = dalloc<float>(ds::KMAX * smp::QN);
            std::vector<int> qi(ds::KMAX * smp::QN, -1); std::vector<float> qp(ds::KMAX * smp::QN, 0.f);
            for (int i = 0; i < ds::KMAX; ++i) qp[i * smp::QN] = 1.f;
            CK(cudaMemcpy(d_lqid, qi.data(), qi.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_lqp, qp.data(), qp.size() * 4, cudaMemcpyHostToDevice));
        }
        // decode graph with the feature taps (the plain `graph` stays as it was)
        e.tok_hook = [this](int vi) {
            if (vi == NVISIT) vr::k_tap<<<1, 256, 0, e.st>>>(e.s.resnorm, feat, e.s.pos, 3);
            else if (Verify::tap_of(vi) >= 0) vr::k_tap<<<1, 256, 0, e.st>>>(e.s.cur, feat, e.s.pos, Verify::tap_of(vi));
        };
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeGlobal));
        e.enqueue_token();
        CK(cudaStreamEndCapture(e.st, &gr));
        CK(cudaGraphInstantiate(&graph_tap, gr, 0));
        CK(cudaGraphDestroy(gr));
        e.tok_hook = nullptr;
        // chunk path taps (prompt features); cached chunk graphs captured without them are dropped
        e.chunk_hook = [this](int vi, int T, const pf::PFinal* fin) {
            const int tap = Verify::tap_of(vi);
            if (tap >= 0) vr::k_tap_rows<<<T, 256, 0, e.st>>>(e.P.inpsa, T, feat, e.s.pos, tap);
            else if (vi == NVISIT && fin) {  // the final norm of every row (the chunk computes it for logit rows only)
                pf::Pre P2 = e.P; P2.resnorm = stage_f; P2.rh = stage_h; P2.dump = nullptr;
                pf::PFinal f2 = *fin; f2.t_first = 0;
                pf::k_pf_final<<<T, GT, 0, e.st>>>(P2, e.s.conv, f2);
                vr::k_tap_rows<<<T, 256, 0, e.st>>>(stage_f, T, feat, e.s.pos, 3);
            }
        };
        CK(cudaStreamSynchronize(e.st));
        for (auto& kv : e.chunk_graphs) CK(cudaGraphExecDestroy(kv.second));
        e.chunk_graphs.clear(); e.chunk_order.clear();
        cal_prior();
        for (int r = 1; r <= vr::RMAX; ++r) cv[r] = cplain * (1.0 + 0.35 * (r - 1));
        cm = kCostTables[0]; cm.file = "default";   // until calibrate() or costs_for()
        for (int nk = 1; nk <= ds::KMAX; ++nk) dr.capture(nk);   // the gate's width cap (SpecCfg::k, align) picks nk
        for (int r = 1; r <= vr::RMAX; ++r) ver.capture(r);
        if (model_path) costs_for(model_path);
        printf("spec: verify graphs %zu..%zu nodes, draft graph %zu nodes; gate costs: %s%s\n", ver.nodes[1], ver.nodes[vr::RMAX], dr.gnodes,
               cm_fixed ? "fixed table for " : "", cm_fixed ? cm.file : "measured at calibrate() (no table for this file)");
    }

    // time verify widths and a plain step at the current state (then reset): priors of the gate's cost table
    void calibrate() {
        e.reset();
        int t = 1000;
        for (int r = 0; r < vr::RMAX; ++r) h_io[r] = t + r;
        CK(cudaMemcpy(ver.d_tok, h_io, vr::RMAX * 4, cudaMemcpyHostToDevice));
        for (int R = 1; R <= vr::RMAX; ++R) {
            double best = 1e9;
            for (int rep = 0; rep < 3; ++rep) {
                auto t0 = std::chrono::steady_clock::now();
                ver.run(R);
                CK(cudaStreamSynchronize(e.st));
                best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            cv[R] = best;
        }
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            CK(cudaGraphLaunch(graph_tap, e.st));
            CK(cudaStreamSynchronize(e.st));
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        cplain = best;
        // drafter: injection of 1 and 4 rows, the draft graph (features in the ring are whatever is there)
        auto tm = [&](auto fn) { double b = 1e9; for (int rep = 0; rep < 3; ++rep) { auto t0 = std::chrono::steady_clock::now(); fn(); CK(cudaStreamSynchronize(e.st));
                                  b = std::min(b, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); } return b; };
        const double ti1 = tm([&] { dr.inject(16, 1); }), ti4 = tm([&] { dr.inject(16, 4); });
        const double tdg = tm([&] { dr.draft(t, 20, h_io + 32); });
        cdraft = tdg + ti4;
        printf("spec calibration: inject 1 row %.2f ms, 4 rows %.2f ms; draft graph %.2f ms\n", ti1, ti4, tdg);
        e.reset();
        printf("spec calibration: plain %.2f ms; verify", cplain);
        for (int R = 1; R <= vr::RMAX; ++R) printf(" %d:%.2f", R, cv[R]);
        printf(" ms\n");
        if (cm_fixed) {  // the table is what the gate uses; report how far today's machine is from it
            double worst = std::fabs(cplain / cm.plain[0] - 1);
            for (int R = 2; R <= 4; ++R) worst = std::max(worst, std::fabs(cv[R] / cm.ver[R][0] - 1));
            cal_dev = worst;
            printf("spec calibration: largest deviation from the cost table (plain, verify 2-4) %.1f %%%s\n", 100 * worst,
                   worst > 0.05 ? "  WARNING: the GPU is shared or clocks differ; the gate stays on the table" : "");
        } else if (scale_unknown) {  // no table: the default table scaled to the costs measured at position 0
            for (int i = 0; i < CM_ND; ++i) {
                cm.plain[i] = kCostTables[0].plain[i] * cplain / kCostTables[0].plain[0];
                cm.draft[i] = kCostTables[0].draft[i] * cdraft / kCostTables[0].draft[0];
                for (int R = 1; R <= vr::RMAX; ++R) cm.ver[R][i] = kCostTables[0].ver[R][i] * cv[R] / kCostTables[0].ver[R][0];
            }
        }
    }
    // timing at depth without a deep prefill (a deep prefill is slow: ~3.5 min at 126k): after a real prefill of
    // positions [0, P), the full-attention K/V rows and the drafter's context rows [0, P) are replicated up to D and
    // the position is set to D. The SWA ring, the conv ring and the feature ring hold real rows of the prefill
    // (P >= SWA_RING). For timing only: attention reads the same bytes as at a real depth D; the values are real
    // rows, so routing stays plausible.
    void fill_depth(int P, int D) {
        if (D <= P) return;
        for (int sl = 0; sl < NSLOT; ++sl) {
            const int il = sl < NPHYS ? sl : CORE0 + (sl - NPHYS) % (CORE1 - CORE0);
            if (is_swa(il)) continue;
            for (int p = P; p < D; p += P) {
                const size_t n = (size_t) std::min(P, D - p) * KVD * 2;
                CK(cudaMemcpyAsync(e.K[sl] + (size_t) p * KVD, e.K[sl], n, cudaMemcpyDeviceToDevice, e.st));
                CK(cudaMemcpyAsync(e.V[sl] + (size_t) p * KVD, e.V[sl], n, cudaMemcpyDeviceToDevice, e.st));
            }
        }
        dr.fill_depth(P, D);
        pf::k_setpos<<<1, 1, 0, e.st>>>(e.s.pos, D);
        inj_upto = D;
        CK(cudaStreamSynchronize(e.st));
    }
    // cost table of this file at the given depths (default CM_DEPTH); prints a kCostTables entry (spec_costs.h) whose
    // columns are those depths. fill > 0: depths beyond `fill` by fill_depth() after a prefill of `fill` positions
    void measure_costs(const char* name, const std::vector<int>& text, std::vector<int> depths = {}, int fill = 0) {
        if (depths.empty()) depths.assign(CM_DEPTH, CM_DEPTH + CM_ND);
        const int ND = (int) depths.size();
        std::vector<std::vector<double>> y(vr::RMAX + 2, std::vector<double>(ND, 0.0));   // [0] plain, [1] draft, [1 + R] verify R
        auto best = [&](auto fn) { double b = 1e9; for (int rep = 0; rep < 5; ++rep) { auto t0 = std::chrono::steady_clock::now(); fn(); CK(cudaStreamSynchronize(e.st));
                                   b = std::min(b, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); } return b; };
        for (int di = 0; di < ND; ++di) {
            const int d = depths[di];
            e.reset(); reset_gate();
            if (fill > 0 && d > fill) { prefill(text.data(), fill, 0); fill_depth(fill, d); }
            else if (d > 0) prefill(text.data(), d, 0);
            // verify cost depends on the tokens (expert union): mean over 6 token windows of the best of 5
            constexpr int NW = 6;
            for (int R = 1; R <= vr::RMAX; ++R) y[1 + R][di] = 0;
            for (int w = 0; w < NW; ++w) {
                for (int r = 0; r < vr::RMAX; ++r) h_io[r] = text[(d + 8 * w + r) % text.size()];
                CK(cudaMemcpy(ver.d_tok, h_io, vr::RMAX * 4, cudaMemcpyHostToDevice));
                for (int R = 1; R <= vr::RMAX; ++R) y[1 + R][di] += best([&] { ver.run(R); }) / NW;
            }
            for (int r = 0; r < vr::RMAX; ++r) h_io[r] = text[(d + r) % text.size()];
            y[1][di] = best([&] { dr.inject(d, 1); dr.draft(h_io[0], d, h_io + 32); });
            y[0][di] = best([&] { CK(cudaGraphLaunch(graph_tap, e.st)); pf::k_setpos<<<1, 1, 0, e.st>>>(e.s.pos, d); });
            fprintf(stderr, "scal depth %5d: plain %.2f draft %.2f verify", d, y[0][di], y[1][di]);
            for (int R = 1; R <= vr::RMAX; ++R) fprintf(stderr, " %.2f", y[1 + R][di]);
            fprintf(stderr, "\n");
        }
        for (int j = 0; j < vr::RMAX + 2; ++j) for (int i = 1; i < ND; ++i) y[j][i] = std::max(y[j][i], y[j][i - 1]);  // monotone in depth
        printf("    // depths");
        for (int d : depths) printf(" %d", d);
        printf("\n");
        auto row = [&](const std::vector<double>& v) { printf("{"); for (int i = 0; i < ND; ++i) printf("%s%.2f", i ? ", " : "", v[i]); printf("}"); };
        printf("    {\"%s\",\n     ", name); row(y[0]); printf(",\n     "); row(y[1]); printf(",\n     {{0}");
        for (int R = 1; R <= vr::RMAX; ++R) { printf(",\n      "); row(y[1 + R]); }
        printf("}},\n");
        e.reset(); reset_gate();
    }

    // prompt of n tokens at positions pos0.. (as Engine::prefill), features into the drafter context
    void prefill(const int* toks, int n, int pos0) {
        look.put(pos0, toks, n);
        const int chunk = std::min(n, e.pf_tmax);
        pf::k_setpos<<<1, 1, 0, e.st>>>(e.s.pos, pos0);
        if (inj_upto > pos0) inj_upto = pos0;
        for (int c0 = 0; c0 < n; c0 += chunk) {
            const int T = std::min(chunk, n - c0);
            CK(cudaMemcpyAsync(e.d_pftoks, toks + c0, T * 4, cudaMemcpyHostToDevice, e.st));
            e.run_chunk(T, T - 1);
            if (c0 + T >= n) CK(cudaMemcpyAsync(e.s.logits, e.P.logits, VOCAB * 4, cudaMemcpyDeviceToDevice, e.st));
            if (inj_upto == pos0 + c0) { dr.inject(pos0 + c0, T); inj_upto = pos0 + c0 + T; }
        }
        k_argmax<<<AM_BLOCKS, 256, 0, e.st>>>(e.s, 0);
        CK(cudaStreamSynchronize(e.st));
    }
    // the token after the prompt: greedy argmax or a sample of s.logits (adjusted when begin_adjust() set any)
    int first_token(const SpecCfg& c) {
        const float* L = e.s.logits; long ld = VOCAB;
        if (adj_on) { adjust(e.s.logits, VOCAB, 1, nullptr, 0); L = d_adj; ld = VOCAB_ROWS; }
        if (c.temp <= 0.f) {
            int t;
            if (adj_on) { smp::k_rowargmax<<<1, 1024, 0, e.st>>>(d_adj, VOCAB_ROWS, d_apred); CK(cudaMemcpyAsync(h_io + 60, d_apred, 4, cudaMemcpyDeviceToHost, e.st)); }
            else CK(cudaMemcpyAsync(h_io + 60, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            t = h_io[60];
            return t;
        }
        sample_rows(c, L, ld, 0, h_io + 60);
        CK(cudaStreamSynchronize(e.st));
        first_capped = h_io[62];
        return h_io[61];
    }
    int first_capped = 0;

    static int bin(float c) { return std::min(NBIN - 1, std::max(0, (int) (c * NBIN))); }
    // expected committed tokens per round for k drafts given the drafter's confidences
    // agr > 0: the lookup draft (match length lm) agrees with drafts 1..agr, whose acceptance is then lookup table A's
    int pick_width(const SpecCfg& c, int pos, double& best_val, int kmax, int agr = 0, int lm = 0) {
        double ek = 1.0, run = 1.0;
        int best = 0; best_val = 1.0 / c_plain(pos);
        const double* cn = c.temp > 0.f ? cal_ns : cal_n; const double* ca = c.temp > 0.f ? cal_as : cal_a;
        for (int k = 1; k <= kmax; ++k) {
            const int b = bin(dr.conf(k - 1));
            if (k <= agr) run *= lp(c.temp > 0.f, LT_A, lk::bin_of(lm + k - 1));
            else run *= ca[b] / cn[b];
            ek += run;
            const double v = ek / c_ver(k + 1, pos);
            if (v > best_val * (best == 0 ? g_margin : 1.0)) { best_val = v; best = k; }
        }
        return best;
    }

    // Generates from the pending token `tok` (sampled, not yet emitted or fed) at position `pos`, at most n_max tokens.
    // emit(t) is called once per token, in order, before the token is fed: EMIT_CONT, EMIT_STOP (stop, t is fed) or
    // EMIT_STOP_UNFED (stop, t is not fed). on_fed(p0, toks, n, rows), if given, runs after tokens toks[0..n) were fed
    // at positions p0 .. p0 + n - 1 (the state is consistent there: a decode checkpoint may be taken); rows >= n
    // positions from p0 had K/V written (rows - n of them by rejected verify rows, beyond the state).
    // On return: pos = the position after the last fed token; s.logits / s.pred / s.tok belong to that state (the
    // logits of the last committed verify row are copied there), so the caller can continue as after plain decode.
    // Returns the number of emit() calls.
    using FedFn = std::function<void(int, const int*, int, int)>;
    int generate(int& tok, int& pos, int n_max, const SpecCfg& c, const std::function<int(int)>& emit, SpecStats& S,
                 const FedFn& on_fed = nullptr) {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const auto tbeg = clk::now();
        int emitted = 0;
        bool stop = false;
        const bool samp = c.temp > 0.f;
        wallclock = c.wallclock_gate || getenv("ORINFER_GATE_WALLCLOCK") != nullptr;
        dr.set_temp(samp ? c.temp : 0.f);
        float du[ds::KMAX];
        int logits_row = -1;   // >= 0: the state's logits are verify row logits_row (s.logits is stale)
        look_at(pos);
        const int tl = samp;   // lookup tables: greedy / sampled
        while (!stop && emitted < n_max) {
            // the pending token goes out first; it is fed below (plain step, or row 0 of a verify call)
            const int r0 = emit(tok);
            ++emitted;
            if (r0 == EMIT_STOP_UNFED) break;
            const bool more = r0 == EMIT_CONT && emitted < n_max;
            count_add(&tok, 1);
            int k = 0;
            bool drafted = false, use_l = false;
            double t_draft = 0;
            const int kalign = c.align > 0 ? (pos / c.align + 1) * c.align - pos - 1 : ds::KMAX;
            const int kmax = std::min({c.k, ds::KMAX, kalign});
            // lookup proposal (lookup.h, host only): verified without a DSpark draft when its first token is near
            // certain (table M >= lk_tau), else compared with the DSpark draft below
            int lt[ds::KMAX], nl = 0, lm = 0, nd = 0, agr = 0;
            const bool lfixed = c.mode == SPEC_FIXED && c.src == SRC_LOOKUP;
            const bool lon = more && emitted > c.plain_first && pos + vr::RMAX + 1 < e.max_ctx && (lfixed || (c.mode == SPEC_AUTO && (c.src & SRC_LOOKUP)));
            if (lon) {
                const int kml = std::min({lfixed ? c.k : c.k_lookup, ds::KMAX, vr::RMAX - 1, n_max - emitted, kalign});
                if (kml > 0) nl = look.propose(tok, kml, lt, &lm);
                if (lfixed) {  // fixed rounds (stest): padded with repeats of the last token (any proposal is valid)
                    for (int j = nl; j < kml; ++j) lt[j] = j ? lt[j - 1] : tok;
                    nl = kml; k = kml; use_l = k > 0;
                } else if (nl > 0) {
                    double vm;
                    const int km = pick_lookup(c, pos, lt, lm, nl, nullptr, 0, vm);
                    if (km > 0 && vm > 1.0 / c_plain(pos) && lp(tl, LT_M, lk::bin_of(lm)) >= lk_tau) { k = km; use_l = true; }
                }
            }
            const bool want = !use_l && more && kmax > 0 && emitted > c.plain_first &&
                              (c.mode == SPEC_FIXED ? c.src != SRC_LOOKUP : (c.mode == SPEC_AUTO && (c.src & SRC_DSPARK) && plain_left == 0));
            if (want && pos + ds::B + 1 < dr.cap && pos + vr::RMAX + 1 < e.max_ctx) {
                const auto t0 = clk::now();
                if (inj_upto < pos) { dr.inject(inj_upto, pos - inj_upto); inj_upto = pos; }
                if (samp) for (int j = 0; j < ds::KMAX; ++j) du[j] = uni();
                const auto tl0 = clk::now();
                dr.draft(tok, pos, h_io + 32, samp ? du : nullptr, kmax);
                S.ms_launch_d += ms(tl0, clk::now());
                CK(cudaStreamSynchronize(e.st));
                const auto t1 = clk::now();
                t_draft = ms(t0, t1);
                S.ms_draft += t_draft;
                cdraft = 0.8 * cdraft + 0.2 * t_draft;
                drafted = true;
                nd = kmax;
                while (agr < std::min(nl, nd) && dr.drafts()[agr] == lt[agr]) ++agr;
                double val;
                k = c.mode == SPEC_FIXED ? kmax : pick_width(c, pos, val, kmax, agr, lm);
                if (c.mode == SPEC_AUTO && nl > 0) {  // the lookup draft with the agreement tables, if it is better
                    double vl;
                    const int kl = pick_lookup(c, pos, lt, lm, nl, dr.drafts(), nd, vl);
                    if (kl > 0 && vl > val) { k = kl; use_l = true; }
                }
                if (k == 0) ++S.wasted_drafts;
            }
            if (k == 0) {  // plain decode step: feed tok; sample the next one unless this was the last
                if (c.mode == SPEC_AUTO && plain_left > 0) --plain_left;
                const auto t0 = clk::now();
                h_io[0] = tok;
                CK(cudaMemcpyAsync(e.s.tok, h_io, 4, cudaMemcpyHostToDevice, e.st));
                CK(cudaGraphLaunch(graph_tap, e.st));
                if (more) {
                    const float* L = e.s.logits; long ld = VOCAB;
                    if (adj_on) { adjust(e.s.logits, VOCAB, 1, nullptr, 0); L = d_adj; ld = VOCAB_ROWS; }
                    if (samp) sample_rows(c, L, ld, 0, h_io + 2);
                    else if (adj_on) { smp::k_rowargmax<<<1, 1024, 0, e.st>>>(d_adj, VOCAB_ROWS, d_apred); CK(cudaMemcpyAsync(h_io + 1, d_apred, 4, cudaMemcpyDeviceToHost, e.st)); }
                    else CK(cudaMemcpyAsync(h_io + 1, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
                }
                CK(cudaStreamSynchronize(e.st));
                if (more && samp) { h_io[1] = h_io[3]; S.capped += h_io[4]; }
                const double tp = ms(t0, clk::now());
                S.ms_plain += tp; ++S.plain;
                cplain = 0.9 * cplain + 0.1 * tp;
                S.decide(0);
                if (drafted && c.mode == SPEC_AUTO) {  // the probe did not pay: throughput of (draft + plain step) vs plain
                    const double r = wallclock ? cplain / (t_draft + tp) : c_plain(pos) / (c_draft(pos) + c_plain(pos));
                    ratio_ema = g_decay * ratio_ema + (1 - g_decay) * r;
                }
                const int fed_tok = tok;
                ++pos;
                logits_row = -1;
                look.push(fed_tok);
                if (nl > 0 && more) lookup_learn(tl, lt, nl, lm, h_io + 1, 1, dr.drafts(), nd);
                if (on_fed) on_fed(pos - 1, &fed_tok, 1, 1);
                if (!more) stop = true;
                else {
                    tok = h_io[1];
                    if (pos - inj_upto >= vr::NRING / 2) { const auto ti = clk::now(); dr.inject(inj_upto, pos - inj_upto); inj_upto = pos; CK(cudaStreamSynchronize(e.st)); S.ms_inject += ms(ti, clk::now()); }
                }
            } else {  // verify the anchor (emitted above) + k drafts
                const int R = k + 1;
                const auto t0 = clk::now();
                h_io[0] = tok;
                for (int j = 0; j < k; ++j) h_io[1 + j] = use_l ? lt[j] : dr.drafts()[j];
                if (use_l && samp) {  // point-mass draft distributions: qid[j][0] = the draft
                    CK(cudaMemcpyAsync(d_ltok, h_io + 1, k * 4, cudaMemcpyHostToDevice, e.st));
                    CK(cudaMemcpy2DAsync(d_lqid, smp::QN * 4, h_io + 1, 4, 4, k, cudaMemcpyHostToDevice, e.st));
                }
                CK(cudaMemcpyAsync(ver.d_tok, h_io, R * 4, cudaMemcpyHostToDevice, e.st));
                const auto tl0 = clk::now();
                ver.run(R);
                S.ms_launch_v += ms(tl0, clk::now());
                const float* L = ver.logits(0); long ld = ver.V.rs / 4;
                if (adj_on) { adjust(ver.logits(0), ver.V.rs / 4, R, h_io + 1, k); L = d_adj; ld = VOCAB_ROWS; }
                int a = 0;
                if (samp) {
                    if (use_l) sample_rows(c, L, ld, k, h_io + 26, d_ltok, d_lqid, d_lqp);
                    else sample_rows(c, L, ld, k, h_io + 26);
                    CK(cudaStreamSynchronize(e.st));
                    a = h_io[26];
                    S.capped += h_io[28];
                    for (int j = 0; j < a; ++j) h_io[16 + j] = h_io[1 + j];  // next token after row j
                    h_io[16 + a] = h_io[27];
                } else {
                    if (adj_on) {
                        smp::k_rowargmax<<<R, 1024, 0, e.st>>>(d_adj, VOCAB_ROWS, d_apred);
                        CK(cudaMemcpyAsync(h_io + 16, d_apred, R * 4, cudaMemcpyDeviceToHost, e.st));
                    } else CK(cudaMemcpy2DAsync(h_io + 16, 4, ver.pred(0), (size_t) ver.V.rs, 4, R, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    while (a < k && h_io[16 + a] == h_io[1 + a]) ++a;
                }
                // calibration: drafts 1..a accepted, draft a+1 rejected (DSpark confidence bins beyond the lookup
                // agreement; lookup tables from the tokens that followed: h_io[16..16+a] = what the target took)
                if (!use_l) {
                    double* cn = samp ? cal_ns : cal_n; double* ca = samp ? cal_as : cal_a;
                    for (int j = agr; j < std::min(k, a + 1); ++j) { const int b = bin(dr.conf(j)); cn[b] += 1; ca[b] += j < a ? 1 : 0; }
                }
                if (nl > 0 && !lfixed) lookup_learn(tl, lt, nl, lm, h_io + 16, a + 1, dr.drafts(), nd);
                // the accepted drafts go out in order; row 0 (the anchor) is fed in any case
                int kept = 1;
                for (int j = 1; j <= a && !stop; ++j) {
                    if (emitted >= n_max) { stop = true; break; }
                    const int r = emit(h_io[j]);
                    ++emitted;
                    if (r == EMIT_STOP_UNFED) { stop = true; break; }
                    ++kept;
                    count_add(h_io + j, 1);
                    if (r == EMIT_STOP) stop = true;
                }
                if (emitted >= n_max) stop = true;
                ver.commit(kept);
                for (int j = 0; j < kept; ++j) look.push(h_io[j]);
                const int ntok = h_io[16 + kept - 1];
                pos += kept; tok = ntok;
                logits_row = kept - 1;
                CK(cudaStreamSynchronize(e.st));
                if (on_fed) on_fed(pos - kept, h_io, kept, R);
                const double tv = ms(t0, clk::now());
                S.ms_verify += tv; ++S.rounds; ++S.width[R]; S.drafted += k; S.accepted += a; S.kept += kept;
                cv[R] = 0.8 * cv[R] + 0.2 * tv;
                S.decide(R * 16 + a + (use_l ? 8 : 0));
                if (use_l) { ++S.rounds_l; S.drafted_l += k; S.accepted_l += a; S.kept_l += kept; ++S.width_l[R]; }
                if (c.mode == SPEC_AUTO && drafted) {  // throughput of the round vs plain steps, from the cost model and the outcome
                    const int p0 = pos - kept;
                    const double r = wallclock ? kept * cplain / (t_draft + tv) : kept * c_plain(p0) / (c_draft(p0) + c_ver(R, p0));
                    ratio_ema = g_decay * ratio_ema + (1 - g_decay) * r;
                }
                if (c.verbose) fprintf(stderr, "[%s R=%d a=%d %.1f+%.1f ms]", use_l ? "L" : "D", R, a, t_draft, tv);
            }
            if (c.mode == SPEC_AUTO && drafted) {  // macro gate: stop drafting when rounds do not beat plain steps
                waste_run = k == 0 ? waste_run + 1 : 0;
                if (ratio_ema < lo_at(pos) || (g_waste > 0 && waste_run >= g_waste)) {
                    plain_left = backoff; backoff = std::min(backoff * 2, 256); ratio_ema = 1.0; waste_run = 0;
                }
                else if (ratio_ema > 1.05) backoff = g_backoff;
            }
        }
        if (logits_row >= 0) {  // the state's logits are the last committed verify row's: make s.logits / s.pred current
            CK(cudaMemcpyAsync(e.s.logits, ver.logits(logits_row), VOCAB * 4, cudaMemcpyDeviceToDevice, e.st));
            k_argmax<<<AM_BLOCKS, 256, 0, e.st>>>(e.s, 0);
            CK(cudaStreamSynchronize(e.st));
        }
        S.emitted += emitted;
        S.ms_total += ms(tbeg, clk::now());
        return emitted;
    }
};

// --drafter2 PATH | none: the DFlash2 drafter (spec_dflash2.cuh); default kDrafter2 when that file exists
static const char* kDrafter2 = "/data/models/dflash2-Inkling-2-Mini-Q8_0.gguf";
static const char* drafter2_arg(int argc, char** argv) {
    const char* p = arg(argc, argv, "--drafter2");
    if (!p) return access(kDrafter2, R_OK) == 0 ? kDrafter2 : nullptr;
    return strcmp(p, "none") ? p : nullptr;
}
// scal: the gate's cost table for this weights file (paste the printed line into spec_costs.inc). Under gpu-run bench.
//   orinfer M scal [--text tokens.i32] [--depths D1,D2,...]   (default: the CM_DEPTH columns)
int scal_main(const char* model, int argc, char** argv) {
    std::vector<int> depths;
    if (const char* dl = arg(argc, argv, "--depths")) { std::string l = dl; size_t p = 0; while (p < l.size()) { size_t q = l.find(',', p); if (q == std::string::npos) q = l.size(); depths.push_back(atoi(l.substr(p, q - p).c_str())); p = q + 1; } }
    const int dmax = depths.empty() ? CM_DEPTH[CM_ND - 1] : *std::max_element(depths.begin(), depths.end());
    std::vector<int> text;
    if (const char* tf = arg(argc, argv, "--text")) text = read_i32(tf);
    if (text.empty()) { uint32_t r = 777u; text.resize(4096); for (auto& t : text) { r = r * 1664525u + 1013904223u; t = (int) (r % VOCAB); } }
    while ((int) text.size() < dmax + vr::RMAX) { const size_t n = text.size(); text.resize(2 * n); std::copy(text.begin(), text.begin() + n, text.begin() + n); }
    Engine eng(model, dmax + 256, false);
    eng.alloc_prefill(ink::PF_TMAX, 1, false);
    eng.reset();
    eng.capture();
    Spec sp(eng, arg(argc, argv, "--drafter", "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf"), dmax + 256, model, drafter2_arg(argc, argv));
    const char* b = strrchr(model, '/');
    sp.measure_costs((std::string(b ? b + 1 : model) + (sp.d2 ? "+dflash2" : "")).c_str(), text, depths, atoi(arg(argc, argv, "--fill", "0")));
    return 0;
}

// dscmp: the drafter's head logits (rows 1..7) with the tensor-core attention vs the old kernel, same state; prints the
// largest absolute difference relative to the logits' range and the top-1 agreement per row.
//   orinfer M dscmp [--depth 3000] [--text tokens.i32]
int dscmp_main(const char* model, int argc, char** argv) {
    const int depth = atoi(arg(argc, argv, "--depth", "3000"));
    std::vector<int> text;
    if (const char* tf = arg(argc, argv, "--text")) text = read_i32(tf);
    if (text.empty()) { uint32_t r = 777u; text.resize(4096); for (auto& t : text) { r = r * 1664525u + 1013904223u; t = (int) (r % VOCAB); } }
    while ((int) text.size() < depth + 8) { const size_t n = text.size(); text.resize(2 * n); std::copy(text.begin(), text.begin() + n, text.begin() + n); }
    Engine eng(model, depth + 256, false);
    eng.alloc_prefill(ink::PF_TMAX, 1, false);
    eng.reset();
    eng.capture();
    Spec sp(eng, arg(argc, argv, "--drafter", "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf"), depth + 256, model);   // DSpark only
    sp.prefill(text.data(), depth, 0);
    std::vector<float> a((size_t) ds::KMAX * VOCAB_ROWS), b(a.size());
    for (int pass = 0; pass < 2; ++pass) {
        sp.dr.attn_old = pass == 1;
        for (auto& g : sp.dr.g) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        sp.dr.draft(text[depth], depth, sp.h_io + 32);
        CK(cudaStreamSynchronize(eng.st));
        CK(cudaMemcpy((pass ? b : a).data(), sp.dr.base, a.size() * 4, cudaMemcpyDeviceToHost));
    }
    for (int r = 0; r < ds::KMAX; ++r) {
        double md = 0, lo = 1e30, hi = -1e30; int ia = 0, ib = 0;
        for (int i = 0; i < VOCAB; ++i) {
            const float x = a[(size_t) r * VOCAB_ROWS + i], y = b[(size_t) r * VOCAB_ROWS + i];
            md = std::max(md, (double) fabsf(x - y)); lo = std::min(lo, (double) y); hi = std::max(hi, (double) y);
            if (x > a[(size_t) r * VOCAB_ROWS + ia]) ia = i;
            if (y > b[(size_t) r * VOCAB_ROWS + ib]) ib = i;
        }
        printf("row %d: max |new - old| %.4g (old range %.3g .. %.3g), top-1 new %d old %d\n", r + 1, md, lo, hi, ia, ib);
    }
    return 0;
}

// phase marker for nsys (tools/prof_depth.py splits the kernel timeline at these; gridX = phase code)
__global__ void k_mark() {}
// dprof: plain step, verify calls of R rows and the draft graph at given depths (fill_depth beyond --fill), each
// phase between k_mark kernels (code: 1 plain, 10 + R verify R, 20 draft + 1-position injection), timed per call.
// The draft is the default drafter's (DFlash2 when its file exists; --drafter2 none = DSpark).
//   orinfer M dprof --depths 32768,131072 [--fill 4096] [--rows 2,3,4] [--calls 8] [--text tokens.i32] [--drafter2 none|PATH]
int dprof_main(const char* model, int argc, char** argv) {
    auto list = [&](const char* k, const char* def) { std::vector<int> v; std::string l = arg(argc, argv, k, def); size_t p = 0;
        while (p < l.size()) { size_t q = l.find(',', p); if (q == std::string::npos) q = l.size(); v.push_back(atoi(l.substr(p, q - p).c_str())); p = q + 1; } return v; };
    const std::vector<int> depths = list("--depths", "32768"), rows = list("--rows", "2,3,4");
    const int fill = atoi(arg(argc, argv, "--fill", "4096")), calls = atoi(arg(argc, argv, "--calls", "8"));
    const int dmax = *std::max_element(depths.begin(), depths.end());
    std::vector<int> text;
    if (const char* tf = arg(argc, argv, "--text")) text = read_i32(tf);
    if (text.empty()) { uint32_t r = 777u; text.resize(4096); for (auto& t : text) { r = r * 1664525u + 1013904223u; t = (int) (r % VOCAB); } }
    while ((int) text.size() < std::max(dmax, fill) + vr::RMAX) { const size_t n = text.size(); text.resize(2 * n); std::copy(text.begin(), text.begin() + n, text.begin() + n); }
    Engine eng(model, dmax + 256, false);
    eng.alloc_prefill(ink::PF_TMAX, 1, false);
    eng.reset();
    eng.capture();
    Spec sp(eng, arg(argc, argv, "--drafter", "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf"), dmax + 256, model, drafter2_arg(argc, argv));
    auto mark = [&](int code) { k_mark<<<code, 1, 0, eng.st>>>(); CK(cudaStreamSynchronize(eng.st)); };
    auto timed = [&](const char* what, int code, auto fn) {
        mark(code);
        double best = 1e9, sum = 0;
        for (int c = 0; c < calls; ++c) {
            auto t0 = std::chrono::steady_clock::now(); fn(); CK(cudaStreamSynchronize(eng.st));
            const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            best = std::min(best, t); sum += t;
        }
        mark(code);
        printf("  %-10s best %7.2f ms  mean %7.2f ms\n", what, best, sum / calls);
    };
    for (int d : depths) {
        eng.reset(); sp.reset_gate();
        if (d > fill) { sp.prefill(text.data(), fill, 0); sp.fill_depth(fill, d); } else sp.prefill(text.data(), d, 0);
        printf("depth %d%s\n", d, d > fill ? " (filled)" : "");
        timed("plain", 1, [&] { CK(cudaGraphLaunch(sp.graph_tap, eng.st)); pf::k_setpos<<<1, 1, 0, eng.st>>>(eng.s.pos, d); });
        for (int R : rows) {
            for (int r = 0; r < vr::RMAX; ++r) sp.h_io[r] = text[(d + r) % text.size()];
            CK(cudaMemcpy(sp.ver.d_tok, sp.h_io, vr::RMAX * 4, cudaMemcpyHostToDevice));
            char nm[16]; snprintf(nm, sizeof nm, "verify %d", R);
            timed(nm, 10 + R, [&] { sp.ver.run(R); });
        }
        const int anchor = text[d % text.size()];
        timed("draft", 20, [&] { sp.dr.inject(d, 1); sp.dr.draft(anchor, d, sp.h_io + 32); });
    }
    return 0;
}

// sgen: generation through the speculative engine (also --spec off = plain decode, for A/B with the same code)
//   orinfer M sgen -p TEXT [--drafter F] [--spec auto|off|N] [--n 256] [--effort 0.9] [--raw] [--ids] [--temp T --top-k K --top-p P --seed S]
int sgen_main(const char* model, int argc, char** argv) {
    if (!fe::init(model)) { fprintf(stderr, "tokenizer load failed\n"); return 1; }
    const int n_gen = atoi(arg(argc, argv, "--n", "256"));
    const int gctx = atoi(arg(argc, argv, "--ctx", "8192"));
    const bool raw = flag(argc, argv, "--raw"), show_ids = flag(argc, argv, "--ids");
    const std::string effort = arg(argc, argv, "--effort", "0.9"), system = arg(argc, argv, "--system", "");
    const char* dpath = arg(argc, argv, "--drafter", "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf");
    SpecCfg c;
    const std::string sm = arg(argc, argv, "--spec", "auto");
    if (sm == "off") c.mode = SPEC_OFF; else if (sm == "auto") c.mode = SPEC_AUTO; else { c.mode = SPEC_FIXED; c.k = atoi(sm.c_str()); }
    if (const char* km = arg(argc, argv, "--kmax")) c.k = atoi(km);
    c.temp = (float) atof(arg(argc, argv, "--temp", "0"));
    c.top_k = atoi(arg(argc, argv, "--top-k", "0"));
    c.top_p = (float) atof(arg(argc, argv, "--top-p", "1"));
    c.seed = (uint64_t) atoll(arg(argc, argv, "--seed", "1"));
    c.verbose = flag(argc, argv, "--verbose");
    std::string prompt = arg(argc, argv, "-p", "");
    if (const char* pf = arg(argc, argv, "--prompt-file")) { FILE* f = fopen(pf, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", pf); return 1; } char b[65536]; size_t n; prompt.clear(); while ((n = fread(b, 1, sizeof b, f)) > 0) prompt.append(b, n); fclose(f); }
    Engine eng(model, gctx, false);
    eng.alloc_prefill(ink::PF_TMAX, 1, false);
    eng.reset();
    eng.capture();
    Spec sp(eng, dpath, gctx, model, drafter2_arg(argc, argv));
    if (!flag(argc, argv, "--no-calib")) sp.calibrate();
    auto toks = fe::tokenize(raw ? prompt : ink::chat_turn(prompt, true, system, effort), true);
    const int n = (int) toks.size();
    auto t0 = std::chrono::steady_clock::now();
    sp.prefill(toks.data(), n, 0);
    auto t1 = std::chrono::steady_clock::now();
    int pos = n, tok = sp.first_token(c);
    std::vector<int> ids;
    SpecStats st;
    sp.generate(tok, pos, n_gen, c, [&](int t) { ids.push_back(t); if (fe::is_eog(t)) return false; fputs(fe::piece(t).c_str(), stdout); fflush(stdout); return true; }, st);
    auto t2 = std::chrono::steady_clock::now();
    const double ps = std::chrono::duration<double>(t1 - t0).count(), ds_ = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "\n[prefill %d tokens in %.2f s | decode %d tokens in %.2f s = %.2f tok/s | spec %s]\n", n, ps, (int) ids.size(), ds_, ids.size() / std::max(ds_, 1e-9), sm.c_str());
    st.print(stderr);
    if (show_ids) { printf("\n[ids]"); for (int t : ids) printf(" %d", t); printf("\n"); }
    return 0;
}

// ================================================================================================ sampling tests
// chi-square upper tail p-value (Wilson-Hilferty approximation; fine for df >= 3)
static double chi2_pvalue(double x, int df) {
    if (df <= 0) return 1.0;
    const double k = df, z = (std::cbrt(x / k) - (1.0 - 2.0 / (9.0 * k))) / std::sqrt(2.0 / (9.0 * k));
    return 0.5 * std::erfc(z / std::sqrt(2.0));
}
// host copy of smp::k_dist: p over the vocabulary (zeros outside the kept set)
static std::vector<double> host_dist(const float* l, const SpecCfg& c) {
    std::vector<double> p(VOCAB, 0.0);
    const double it = 1.0 / c.temp;
    if (c.top_k == 0 && c.top_p >= 1.f && c.min_p <= 0.f) {
        double m = -1e30; for (int i = 0; i < VOCAB; ++i) m = std::max(m, (double) l[i]);
        double z = 0; for (int i = 0; i < VOCAB; ++i) { p[i] = std::exp(((double) l[i] - m) * it); z += p[i]; }
        for (auto& v : p) v /= z;
        return p;
    }
    const int K = c.top_k > 0 ? std::min(c.top_k, smp::KC) : smp::KC;
    std::vector<int> idx(VOCAB); for (int i = 0; i < VOCAB; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    std::vector<double> q(K); double z = 0;
    for (int j = 0; j < K; ++j) { q[j] = std::exp(((double) l[idx[j]] - l[idx[0]]) * it); z += q[j]; }
    double cum = 0; int keep = K;
    for (int j = 0; j < K; ++j) { cum += q[j] / z; if (cum >= c.top_p) { keep = j + 1; break; } }
    if (c.min_p > 0.f) { int k2 = 1; while (k2 < keep && q[k2] >= c.min_p * q[0]) ++k2; keep = k2; }
    double s = 0; for (int j = 0; j < keep; ++j) s += q[j];
    for (int j = 0; j < keep; ++j) p[idx[j]] = q[j] / s;
    return p;
}
// goodness of fit of counts (n samples) against probabilities p: bins with expected >= 5, the rest pooled
static void gof(const std::map<int, long>& cnt, long n, const std::vector<double>& p, const char* what) {
    double x2 = 0, epool = 0; long opool = 0; int bins = 0;
    for (int t = 0; t < VOCAB; ++t) {
        const double ex = p[t] * n;
        auto it = cnt.find(t);
        const long o = it == cnt.end() ? 0 : it->second;
        if (ex >= 5) { x2 += (o - ex) * (o - ex) / ex; ++bins; } else { epool += ex; opool += o; }
    }
    if (epool >= 5) { x2 += (opool - epool) * (opool - epool) / epool; ++bins; }
    printf("%s: %ld samples, %d bins, chi2 %.1f, df %d, p-value %.3f\n", what, n, bins, x2, bins - 1, chi2_pvalue(x2, bins - 1));
}
// two-sample homogeneity of two token histograms
static void homog(const std::map<int, long>& a, long na, const std::map<int, long>& b, long nb, const char* what) {
    std::map<int, std::pair<long, long>> u;
    for (auto& kv : a) u[kv.first].first += kv.second;
    for (auto& kv : b) u[kv.first].second += kv.second;
    double x2 = 0; int bins = 0; long pa = 0, pb = 0;
    auto add = [&](long oa, long ob) {
        const double tot = oa + ob, ea = tot * na / (double) (na + nb), eb = tot * nb / (double) (na + nb);
        x2 += (oa - ea) * (oa - ea) / ea + (ob - eb) * (ob - eb) / eb; ++bins;
    };
    for (auto& kv : u) { if (kv.second.first + kv.second.second >= 10) add(kv.second.first, kv.second.second); else { pa += kv.second.first; pb += kv.second.second; } }
    if (pa + pb >= 10) add(pa, pb);
    printf("%s: %ld vs %ld samples, %d bins, chi2 %.1f, df %d, p-value %.3f\n", what, na, nb, bins, x2, bins - 1, chi2_pvalue(x2, bins - 1));
}

static void reset_gate_keep_pos(Spec& sp, int n) { sp.reset_gate(); sp.inj_upto = n; }
// stest: (1) kernel level, (2) end to end, (3) reproducibility. See STATUS.md, "Sampling correctness".
//   orinfer M stest -p PROMPT [--raw] [--temp 1 --top-k 0 --top-p 1] [--n1 200000] [--seeds 1000] [--m 6] [--k 3] [--qflat]
// --raw: the prompt without chat format (a broad next-token distribution); --qflat: in (1) replace the drafter's q by
// the uniform distribution over the 64 most likely tokens of p, so that rejections and residual draws dominate.
// --src lookup: lookup drafts (a point mass on one token) instead of the drafter's: (1) draws with the draft fixed to
// the --rank-th most likely token of p (default 2, accepted with probability p(d)), (2) speculative rounds of k lookup
// drafts every round (lookup proposals, padded with repeats when the context has none), (3) the auto gate.
int stest_main(const char* model, int argc, char** argv) {
    if (!fe::init(model)) { fprintf(stderr, "tokenizer load failed\n"); return 1; }
    SpecCfg c;
    c.temp = (float) atof(arg(argc, argv, "--temp", "1"));
    c.top_k = atoi(arg(argc, argv, "--top-k", "0"));
    c.top_p = (float) atof(arg(argc, argv, "--top-p", "1"));
    c.min_p = (float) atof(arg(argc, argv, "--min-p", "0"));
    const long n1 = atol(arg(argc, argv, "--n1", "200000"));
    const int seeds = atoi(arg(argc, argv, "--seeds", "1000")), M = atoi(arg(argc, argv, "--m", "6")), K = atoi(arg(argc, argv, "--k", "3"));
    const std::string prompt = arg(argc, argv, "-p", "Tell me a short story about a fox.");
    const char* dpath = arg(argc, argv, "--drafter", "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf");
    Engine eng(model, 4096, false);
    eng.alloc_prefill(ink::PF_TMAX, 1, false);
    eng.reset();
    eng.capture();
    Spec sp(eng, dpath, 4096, model, drafter2_arg(argc, argv));
    const bool raw = flag(argc, argv, "--raw"), qflat = flag(argc, argv, "--qflat");
    const bool slk = std::string(arg(argc, argv, "--src", "dspark")) == "lookup";
    const int lrank = atoi(arg(argc, argv, "--rank", "2"));
    auto toks = fe::tokenize(raw ? prompt : ink::chat_turn(prompt, true, "", "0.9"), true);
    const int n = (int) toks.size();
    sp.prefill(toks.data(), n, 0);
    // snapshot of the state after the prompt
    const size_t convb = (size_t) NSLOT * CONV_RING * C_TOT * 4;
    float *conv0, *lg0, *frnn0;
    CK(cudaMalloc(&conv0, convb)); CK(cudaMalloc(&lg0, VOCAB * 4)); CK(cudaMalloc(&frnn0, E * 4));
    CK(cudaMemcpy(conv0, eng.s.conv, convb, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(lg0, eng.s.logits, VOCAB * 4, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(frnn0, sp.dr.frnn, E * 4, cudaMemcpyDeviceToDevice));
    auto restore = [&]() {
        CK(cudaMemcpy(eng.s.conv, conv0, convb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(eng.s.logits, lg0, VOCAB * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(sp.dr.frnn, frnn0, E * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(eng.s.pos, &n, 4, cudaMemcpyHostToDevice));
        sp.inj_upto = n;
    };
    printf("stest: prompt %d tokens, temp %.2f top-k %d top-p %.2f min-p %.3f\n", n, c.temp, c.top_k, c.top_p, c.min_p);
    // (1) kernel level: a real verify call of 2 rows after the prompt, the drafter's real q for row 0
    {
        restore();
        sp.seed(7);
        const int x0 = sp.first_token(c);
        float du[ds::KMAX]; for (auto& u : du) u = sp.uni();
        sp.dr.set_temp(c.temp);
        sp.dr.draft(x0, n, sp.h_io + 32, du);
        CK(cudaStreamSynchronize(eng.st));
        std::vector<int> qid(64); std::vector<float> qp(64);
        CK(cudaMemcpy(qid.data(), sp.dr.qid, 64 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qp.data(), sp.dr.qp, 64 * 4, cudaMemcpyDeviceToHost));
        int tk[2] = {x0, sp.dr.drafts()[0]};
        CK(cudaMemcpy(sp.ver.d_tok, tk, 8, cudaMemcpyHostToDevice));
        sp.ver.run(2);
        CK(cudaStreamSynchronize(eng.st));
        std::vector<float> l(VOCAB);
        CK(cudaMemcpy(l.data(), sp.ver.logits(0), VOCAB * 4, cudaMemcpyDeviceToHost));
        const auto p = host_dist(l.data(), c);
        if (qflat) {
            std::vector<int> ix(VOCAB); for (int i = 0; i < VOCAB; ++i) ix[i] = i;
            std::partial_sort(ix.begin(), ix.begin() + 64, ix.end(), [&](int a, int b) { return p[a] > p[b]; });
            for (int j = 0; j < 64; ++j) { qid[j] = ix[j]; qp[j] = 1.f / 64; }
            CK(cudaMemcpy(sp.dr.qid, qid.data(), 64 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(sp.dr.qp, qp.data(), 64 * 4, cudaMemcpyHostToDevice));
        }
        int dlk = -1;
        if (slk) {  // lookup: q = a point mass on the lrank-th most likely token
            std::vector<int> ix(VOCAB); for (int i = 0; i < VOCAB; ++i) ix[i] = i;
            std::partial_sort(ix.begin(), ix.begin() + lrank, ix.end(), [&](int a, int b) { return p[a] > p[b]; });
            dlk = ix[lrank - 1];
            CK(cudaMemcpy(sp.d_ltok, &dlk, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(sp.d_lqid, &dlk, 4, cudaMemcpyHostToDevice));
            printf("(1) lookup draft: token %d, rank %d, p = %.4f\n", dlk, lrank, p[dlk]);
        }
        double overlap = 0; for (int j = 0; j < 64; ++j) if (qid[j] >= 0) overlap += std::min((double) qp[j], p[qid[j]]);
        if (slk) overlap = p[dlk];
        printf("(1) row-0 target vs draft distribution: sum min(p, q) = %.3f (the expected acceptance)\n", overlap);
        std::mt19937_64 g(11);
        std::discrete_distribution<int> qd(qp.begin(), qp.end());
        std::map<int, long> cnt; long acc = 0;
        int* out = sp.h_io + 40;
        for (long i = 0; i < n1; ++i) {
            const int d = slk ? dlk : qid[qd(g)];
            if (slk) sp.sample_rows(c, sp.ver.logits(0), sp.ver.V.rs / 4, 1, out, sp.d_ltok, sp.d_lqid, sp.d_lqp);
            else {
            CK(cudaMemcpyAsync(sp.dr.d_draft, &d, 4, cudaMemcpyHostToDevice, eng.st));
            sp.sample_rows(c, sp.ver.logits(0), sp.ver.V.rs / 4, 1, out);
            }
            CK(cudaStreamSynchronize(eng.st));
            const int t = out[0] == 1 ? d : out[1];
            acc += out[0];
            ++cnt[t];
        }
        printf("(1) acceptance %.3f\n", acc / (double) n1);
        gof(cnt, n1, p, "(1) token after accept/residual vs p");
    }
    // (2) end to end: M tokens after the prompt, plain vs speculative (k drafts every round), `seeds` runs each
    std::vector<std::map<int, long>> hp(M), hs(M);
    std::map<int, long> jp, js;   // joint of the first two tokens (hashed)
    std::vector<int> seq(M);
    for (int mode = 0; mode < 2; ++mode) {
        SpecCfg cc = c; cc.mode = mode == 0 ? SPEC_OFF : SPEC_FIXED; cc.k = K;
        if (slk) cc.src = SRC_LOOKUP;
        SpecStats st;
        for (int sd = 0; sd < seeds; ++sd) {
            restore();
            sp.seed(1000003ull * sd + 17 + mode * 7919ull);
            int pos = n, tok = sp.first_token(cc), j = 0;
            sp.generate(tok, pos, M, cc, [&](int t) { seq[j] = t; (mode ? hs : hp)[j++][t]++; return true; }, st);
            if (M >= 2) (mode ? js : jp)[(int) (((unsigned) seq[0] * 2654435761u) ^ (unsigned) seq[1])]++;
        }
        if (mode) printf("(2) speculative: %d rounds (%d lookup), acceptance %.3f\n", st.rounds, st.rounds_l, st.drafted ? st.accepted / (double) st.drafted : 0.0);
    }
    for (int j = 0; j < M; ++j) { char w[64]; snprintf(w, sizeof w, "(2) position %d, plain vs speculative", j); homog(hp[j], seeds, hs[j], seeds, w); }
    {  // (3) reproducibility: the same seed twice, auto gate, 64 tokens (gate state reset as a server does per request)
        int same = 0; const int NR = 8;
        for (int sd = 0; sd < NR; ++sd) {
            std::vector<int> o[2]; uint64_t dh[2];
            for (int t = 0; t < 2; ++t) {
                restore(); reset_gate_keep_pos(sp, n);
                sp.seed(424242ull + sd);
                SpecCfg cc = c; cc.mode = SPEC_AUTO;
                SpecStats st;
                int pos = n, tok = sp.first_token(cc);
                sp.generate(tok, pos, 64, cc, [&](int x) { o[t].push_back(x); return true; }, st);
                dh[t] = st.dhash;
            }
            same += o[0] == o[1] && dh[0] == dh[1];
        }
        printf("(3) same seed twice (auto gate, 64 tokens): %d of %d seeds identical tokens and gate decisions\n", same, NR);
    }
    if (M >= 2) homog(jp, seeds, js, seeds, "(2) pair (position 0, 1), plain vs speculative");
    return 0;
}

// ================================================================================================ evaluation
// seval: the ninfer-all DSpark eval prompts (orinfer/tools/ninfer_all/spec_eval.sh) through one loaded engine.
//   orinfer M seval [--prompts essay,code,facts] [--modes greedy,t1] [--configs off,auto,1,3] [--n 256] [--effort 0.0] [--reps N]
// configs: off | auto | autoK (auto, at most K drafts) | K (fixed) | autow (auto on the old wall-clock gate, A/B only)
// t1 = temperature 1, top-k 0, top-p 1, seed 1 (as the ninfer-all table). Greedy runs are compared token for token
// with the `off` run of the same prompt (plain decode steps).
static std::vector<std::string> split(const std::string& l) { std::vector<std::string> v; size_t p = 0; while (p <= l.size()) { size_t q = l.find(',', p); if (q == std::string::npos) q = l.size(); if (q > p) v.push_back(l.substr(p, q - p)); p = q + 1; } return v; }
static const char* eval_prompt(const std::string& id) {
    if (id == "essay") return "Write a short essay about the history of the printing press and its effect on science.";
    if (id == "code") return "Write a Python function that merges overlapping intervals, with a docstring and three unit tests.";
    if (id == "facts") return "List ten facts about the planet Mars, one per line.";
    return id.c_str();
}
// @name: the task prompt tools/spec_tasks/name.txt (run from the repository root; a name with '/' is a path)
static std::string eval_text(const std::string& id) {
    if (id.empty() || id[0] != '@') return eval_prompt(id);
    const std::string p = id.find('/') != std::string::npos ? id.substr(1) : "tools/spec_tasks/" + id.substr(1) + ".txt";
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    std::string s; char b[65536]; size_t n;
    while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    fclose(f);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}
int seval_main(const char* model, int argc, char** argv) {
    if (!fe::init(model)) { fprintf(stderr, "tokenizer load failed\n"); return 1; }
    const auto prompts = split(arg(argc, argv, "--prompts", "essay,code,facts"));
    const auto modes = split(arg(argc, argv, "--modes", "greedy,t1"));
    const auto cfgs = split(arg(argc, argv, "--configs", "off,auto,1,3"));
    const int n_gen = atoi(arg(argc, argv, "--n", "256"));
    // --reps N: every config N times with the same seed; all N must give the same tokens and gate decisions
    const int reps = std::max(1, atoi(arg(argc, argv, "--reps", "1")));
    // --seeds S: seeds 1..S (T > 0: different texts; the summary is over all seeds and reps)
    const int nseeds = std::max(1, atoi(arg(argc, argv, "--seeds", "1")));
    // effort 0.0 = what ninfer-all's CLI renders for its default (reasoning_effort "none"), as in its DSpark table
    const std::string effort = arg(argc, argv, "--effort", "0.0");
    const char* dpath = arg(argc, argv, "--drafter", "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf");
    const char* tag = arg(argc, argv, "--tag", "");
    const bool show = flag(argc, argv, "--show");
    const int sctx = atoi(arg(argc, argv, "--ctx", "4096"));
    Engine eng(model, sctx, false);
    eng.alloc_prefill(ink::PF_TMAX, 1, false);
    eng.reset();
    eng.capture();
    Spec sp(eng, dpath, sctx, model, drafter2_arg(argc, argv));
    if (!flag(argc, argv, "--no-calib")) sp.calibrate();
    int fails = 0, runs = 0, rfails = 0, rruns = 0;
    for (const auto& pid : prompts) {
        const auto toks = fe::tokenize(ink::chat_turn(eval_text(pid), true, "", effort), true);
        const int n = (int) toks.size();
        for (const auto& md : modes) {
            std::vector<int> ref;
            for (const auto& cf : cfgs) {
              std::vector<double> tps;
              for (int sd = 1; sd <= nseeds; ++sd) {
              std::vector<int> rep0; uint64_t dh0 = 0;
              for (int rp = 0; rp < reps; ++rp) {
                SpecCfg c;
                if (cf == "off") c.mode = SPEC_OFF; else if (cf == "auto") c.mode = SPEC_AUTO;
                else if (cf == "dspark") { c.mode = SPEC_AUTO; c.src = SRC_DSPARK; }   // DSpark only (no lookup drafts)
                else if (cf == "lookup") { c.mode = SPEC_AUTO; c.src = SRC_LOOKUP; }   // lookup drafts only
                else if (cf == "autow") { c.mode = SPEC_AUTO; c.wallclock_gate = true; }
                else if (cf.rfind("auto", 0) == 0) { c.mode = SPEC_AUTO; c.k = atoi(cf.c_str() + 4); }
                else { c.mode = SPEC_FIXED; c.k = atoi(cf.c_str()); }
                if (cf == "auto" || cf == "dspark" || cf == "lookup") if (const char* kk = arg(argc, argv, "--k")) c.k = atoi(kk);   // DSpark draft cap
                if (md == "t1") { c.temp = 1.f; c.top_k = 0; c.top_p = 1.f; }
                else if (md != "greedy") { fprintf(stderr, "mode %s?\n", md.c_str()); return 1; }
                eng.reset();
                sp.reset_gate();
                sp.seed(sd);
                sp.prefill(toks.data(), n, 0);
                int pos = n, tok = sp.first_token(c);
                std::vector<int> ids;
                SpecStats st;
                const auto t0 = std::chrono::steady_clock::now();
                sp.generate(tok, pos, n_gen, c, [&](int t) { ids.push_back(t); return !fe::is_eog(t); }, st);
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::string same = "-";
                if (cf == "off" && rp == 0 && sd == 1) ref = ids;
                else if (md == "greedy" && !ref.empty() && cf != "off") { same = ids == ref ? "IDENTICAL" : "DIFFER"; if (ids != ref) ++fails; ++runs; }
                uint64_t th = 1469598103934665603ull; for (int x : ids) th = (th ^ (uint64_t) x) * 1099511628211ull;
                std::string rr = "";
                if (rp == 0) { rep0 = ids; dh0 = st.dhash; }
                else { const bool ok = ids == rep0 && st.dhash == dh0; rr = ok ? " REPRO" : (ids == rep0 ? " DECISIONS-DIFFER" : " TOKENS-DIFFER"); ++rruns; if (!ok) ++rfails; }
                tps.push_back(ids.size() / s);
                const int verified = (int) ids.size() - st.plain;
                printf("%s %s %s s%d %-6s %6.2f tok/s  %3zu tokens  rounds %3d (lookup %3d)  tok/round %.2f  acc %.2f  plain %3d  discarded %3d  widths", tag, pid.c_str(), md.c_str(), sd, cf.c_str(),
                       ids.size() / s, ids.size(), st.rounds, st.rounds_l, st.rounds ? (double) verified / st.rounds : 0.0,
                       st.drafted ? (double) st.accepted / st.drafted : 0.0, st.plain, st.wasted_drafts);
                for (int r = 2; r <= vr::RMAX; ++r) printf(" %d", st.width[r]);
                const int nd = st.rounds + st.wasted_drafts;
                printf("  ms/round draft %.1f verify %.1f (launch cpu %.2f + %.2f) | plain %.1f ms/step  %s  tok %08x gate %08x%s\n", nd ? st.ms_draft / nd : 0.0,
                       st.rounds ? st.ms_verify / st.rounds : 0.0, nd ? st.ms_launch_d / nd : 0.0, st.rounds ? st.ms_launch_v / st.rounds : 0.0,
                       st.plain ? st.ms_plain / st.plain : 0.0, same.c_str(), (unsigned) (th & 0xffffffffu), (unsigned) (st.dhash & 0xffffffffu), rr.c_str());
                fflush(stdout);
                if (show) { std::string t; for (int x : ids) t += fe::piece(x); fprintf(stderr, "---- %s %s %s\n%s\n", pid.c_str(), md.c_str(), cf.c_str(), t.c_str()); }
              }
              }
              if (reps * nseeds > 1) {
                  double mn = 1e9, mx = 0, sm = 0; for (double v : tps) { mn = std::min(mn, v); mx = std::max(mx, v); sm += v; }
                  printf("%s %s %s %-6s SUMMARY mean %6.2f tok/s  range %6.2f .. %6.2f  over %d seeds x %d reps\n", tag, pid.c_str(), md.c_str(), cf.c_str(), sm / tps.size(), mn, mx, nseeds, reps);
              }
            }
        }
    }
    printf("%s greedy identity: %d of %d speculative runs identical to plain\n", tag, runs - fails, runs);
    if (flag(argc, argv, "--dump-cal")) {  // with ORINFER_GATE_CALKEEP=1: the confidence calibration accumulated over all runs
        printf("// drafter confidence calibration: {observations, accepted} per bin, greedy then sampled drafts (minus the prior)\n");
        for (int t = 0; t < 2; ++t) {
            const double* n = t ? sp.cal_ns : sp.cal_n; const double* a = t ? sp.cal_as : sp.cal_a;
            printf("    {"); for (int i = 0; i < Spec::NBIN; ++i) printf("%s{%.0f, %.0f}", i ? ", " : "", n[i] - 4.0, a[i] - 4.0 * (i + 0.5) / Spec::NBIN); printf("},\n");
            // (run with ORINFER_GATE_CALW=0 so that the subtracted prior is the 4-observation one)
        }
    }
    if (flag(argc, argv, "--dump-cal")) {  // the lookup tables (spec_lookup_calib.h), minus their prior (ORINFER_LOOKUP_CALW=0)
        printf("// lookup calibration: {observations, accepted} per match-length bin, [greedy, sampled][M, A, D] (minus the prior)\n");
        for (int t = 0; t < 2; ++t)
            for (int tb = 0; tb < 3; ++tb) {
                printf("    {"); for (int i = 0; i < lk::NBIN; ++i) printf("%s{%.0f, %.0f}", i ? ", " : "", sp.lcal_n[t][tb][i] - 4.0, sp.lcal_a[t][tb][i] - 4.0 * kLookupPrior0[tb]); printf("},\n");
            }
    }
    if (rruns) printf("%s reproducibility: %d of %d repeated runs gave the same tokens and gate decisions as the first\n", tag, rruns - rfails, rruns);
    return fails || rfails ? 1 : 0;
}
