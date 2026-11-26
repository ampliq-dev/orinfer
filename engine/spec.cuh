// spec.cuh — speculative decoding, host side. Included by orinfer.cu inside its anonymous namespace, after
// struct Engine (uses Engine, Visit, with_fmt, the format masks). Kernels: spec_rows.cuh (verify), drafter.cuh.
#pragma once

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
        const size_t o_yraw = take(E * 4);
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
        V.yraw = (float*) (arena + o_yraw);
        V.raw = dalloc<float>((size_t) vr::RMAX * NSLOT * C_TOT);
        d_tok = dalloc<int>(vr::RMAX);
        V.tok = d_tok;
        V.feat = feat;
        V.uexp = dalloc<int>(vr::UMAX); V.ucnt = dalloc<int>(vr::UMAX); V.upair = dalloc<int>(vr::UMAX * vr::RMAX); V.nu = dalloc<int>(1);
        printf("verify rows: %.1f MiB per-row scratch x %d\n", off / 1048576.0, vr::RMAX);
    }

    float* logits(int r) const { return (float*) ((char*) V.b.logits + (long) r * V.rs); }
    int* pred(int r) const { return (int*) ((char*) V.b.pred + (long) r * V.rs); }
    static int tap_of(size_t vi) { return vi == 5 ? 0 : vi == 23 ? 1 : vi == 41 ? 2 : -1; }

    void enqueue(int R) { with_nr(R, [&](auto nr) { enqueue_nr<decltype(nr)::value>(R); }); }
    template <int NR>
    void enqueue_nr(int R) {
        using namespace mv;
        V.R = R;
        cudaStream_t st = e.st;
        const long rs = V.rs;
        const Scr& s = V.b;
        const auto& visits = e.visits;
        for (size_t vi = 0; vi < visits.size(); ++vi) {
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
                        vr::k_vr_mvf<F, 2 * E, RP, 1, NR><<<192 / RP, 32, 0, st>>>(f, 192, 64, 128, s.ctlf, s.ctlf + 2 * E, s.ctlf + 4 * E, s.cd, rs, R);
                    else vr::k_vr_mv<F, 2 * E, RP, 8, NR><<<192 / RP / 8, 256, 0, st>>>(f, 192, 64, 128, s.actC, s.actC + ACT_C, s.actC + 2 * ACT_C, s.cd, rs, R);
                });
                with_fmt<CTRL_R, M_CTRL>(L.ctrl_gf, [&](auto f, auto) {
                    using F = decltype(f); constexpr int RP = mv::rpw_for(F::CPR), G = RP == 8 ? 4 : 2;
                    vr::k_vr_ctrl_gf<F, 24, G, NR><<<3 * 2 * E / RP / 24 / G, GT, 0, st>>>(f, 0, 3, V, ga.norm_w[0], ga.norm_w[1], ga.norm_w[2]);
                });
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
            vr::k_vr_attn<<<dim3(HKV, NSPLIT, R), 128, 0, st>>>(V, al);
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
                        vr::k_vr_mvf<F, 2 * E, RP, 1, NR><<<64 / RP, 32, 0, st>>>(f, 64, 64, 64, a, a, a, s.cd + 192, rs, R);
                    } else vr::k_vr_mv<F, 2 * E, RP, 8, NR><<<64 / RP / 8, 256, 0, st>>>(f, 64, 64, 64, s.actC + 3 * ACT_C, s.actC + 3 * ACT_C, s.actC + 3 * ACT_C, s.cd + 192, rs, R);
                });
                with_fmt<CTRL_R, M_CTRL>(L.ctrl_gf, [&](auto f, auto) {
                    using F = decltype(f); constexpr int RP = mv::rpw_for(F::CPR), G = RP == 8 ? 2 : 1;
                    vr::k_vr_ctrl_gf<F, 24, G, NR><<<2 * E / RP / 24 / G, GT, 0, st>>>(f, 3, 1, V, L.ffn_norm, nullptr, nullptr);
                });
            }
            vr::k_vr_router<<<ROUTER_BLOCKS, 192, 0, st>>>(L.router, L.exp_b, V);
            with_fmt<E, M_GU>(L.gu, [&](auto f, auto) {
                const dim3 g(2 * FF / 4 / GU_NW, R * TOPK);
                if (vr_gu_minb == 2) vr::k_vr_gu<decltype(f), 2, NR><<<g, GU_NW * 32, 0, st>>>(f, s.actX, s.actD, rs, V.uexp, V.ucnt, V.upair, V.nu, L.gu.es);
                else vr::k_vr_gu<decltype(f), 1, NR><<<g, GU_NW * 32, 0, st>>>(f, s.actX, s.actD, rs, V.uexp, V.ucnt, V.upair, V.nu, L.gu.es);
            });
            with_fmt<FF, M_DN>(L.dn, [&](auto f, auto) {
                vr::k_vr_dn<decltype(f), 4, NR><<<dim3(E / 8 / 4, R * TOPK), 128, 0, st>>>(f, s.actD, s.dn, rs, V.uexp, V.ucnt, V.upair, V.nu, L.dn.es);
            });
        }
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

    void capture(int R) {
        if (g[R]) return;
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal));
        enqueue(R);
        CK(cudaStreamEndCapture(e.st, &gr));
        CK(cudaGraphInstantiate(&g[R], gr, 0));
        CK(cudaGraphGetNodes(gr, nullptr, &nodes[R]));
        CK(cudaGraphDestroy(gr));
    }
    // tokens already in d_tok
    void run(int R) { capture(R); CK(cudaGraphLaunch(g[R], e.st)); }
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
    int *cand, *ncand, *ticket;
    int *d_anchor, *d_pos0, *d_draft; float* d_conf;
    float *d_u, *d_itemp; int* qid; float* qp;   // sampled drafting: uniforms, 1/T (0 = greedy), drawn-from distributions
    int* h_out = nullptr;   // pinned: [KMAX] drafts then [KMAX] conf (as float bits)
    // injection rows
    char* iarena = nullptr; long irs = 0; int imax = 256;
    float* feat;
    int cap;
    cudaGraphExec_t g = nullptr;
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
            q8(p + "attn_q.weight", ds::DQ, E, c, s); q8(p + "attn_k.weight", ds::DKVD, E, c, s); q8(p + "attn_v.weight", ds::DKVD, E, c, s);
            d.qkv_c = up(c); d.qkv_s = up(s); c.clear(); s.clear();
            q8(p + "attn_output.weight", E, ds::DQ, c, s); d.o_c = up(c); d.o_s = up(s); c.clear(); s.clear();
            q8(p + "ffn_gate.weight", ds::DFF, E, c, s); q8(p + "ffn_up.weight", ds::DFF, E, c, s); d.gu_c = up(c); d.gu_s = up(s); c.clear(); s.clear();
            q8(p + "ffn_down.weight", E, ds::DFF, c, s); d.dn_c = up(c); d.dn_s = up(s);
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
        part = dalloc<float>((size_t) ds::NSPL * ds::B * ds::DH * ds::DPART);
        base = dalloc<float>((size_t) ds::KMAX * VOCAB_ROWS);
        js = dalloc<float>(ds::KMAX * ds::NJ); state = dalloc<float>(ds::RANK); mk = dalloc<float>(ds::RANK); jd = dalloc<float>(ds::NJ);
        score = dalloc<float>(ds::NCMAX); frnn = dalloc<float>(E);
        cand = dalloc<int>((size_t) ds::KMAX * ds::NCMAX); ncand = dalloc<int>(ds::KMAX); ticket = dalloc<int>(4);
        d_anchor = dalloc<int>(1); d_pos0 = dalloc<int>(1); d_draft = dalloc<int>(ds::KMAX); d_conf = dalloc<float>(ds::KMAX);
        d_u = dalloc<float>(ds::KMAX); d_itemp = dalloc<float>(1); qid = dalloc<int>(ds::KMAX * 64); qp = dalloc<float>(ds::KMAX * 64);
        CK(cudaMallocHost(&h_out, 2 * ds::KMAX * 4));
        irs = (long) (((size_t) 3 * ACT_E + ds::NL * ds::CTX_ROWS * 4 + 255) & ~(size_t) 255);
        CK(cudaMalloc(&iarena, (size_t) imax * irs));
        printf("drafter: %s, context cache %d positions\n", path, cap);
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
    void inject(int b, int n) {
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

    void enqueue_draft() {
        cudaStream_t st = e.st;
        ds::k_ds_embed<<<ds::B, GT, 0, st>>>(bp(L[0].attn_norm));
        for (int l = 0; l < ds::NL; ++l) {
            const ds::DLayer& d = L[l];
            const ds::BP p = bp(d.ffn_norm);
            vr::k_vr_mv<mv::FQ8<E>, E, 2, 8, 8><<<ds::QKV_ROWS / 16, 256, 0, st>>>(mv::FQ8<E>{d.qkv_c, d.qkv_s}, ds::QKV_ROWS, ds::QKV_ROWS, ds::QKV_ROWS,
                                                                           br.act, br.act, br.act, br.qkv, brs, ds::B);
            ds::k_ds_qk<<<ds::B, 1024, 0, st>>>(p, d.q_norm, d.k_norm, bk[l], bv[l]);
            ds::k_ds_attn<<<dim3(ds::DKV, ds::NSPL), 256, 0, st>>>(p, d.K, d.V, bk[l], bv[l], l != 1, part);
            ds::k_ds_attn_merge<<<ds::B, GT, 0, st>>>(p, part);
            vr::k_vr_mv<mv::FQ8<ds::DQ>, ds::DQ, 1, 8, 8><<<E / 8, 256, 0, st>>>(mv::FQ8<ds::DQ>{d.o_c, d.o_s}, E, E, E, br.aact, br.aact, br.aact, br.o, brs, ds::B);
            ds::k_ds_resid<<<ds::B, GT, 0, st>>>(p, br.o, 0);
            vr::k_vr_mv<mv::FQ8<E>, E, 2, 8, 8><<<2 * ds::DFF / 16, 256, 0, st>>>(mv::FQ8<E>{d.gu_c, d.gu_s}, 2 * ds::DFF, 2 * ds::DFF, 2 * ds::DFF,
                                                                          br.act, br.act, br.act, br.gu, brs, ds::B);
            ds::k_ds_silu<<<ds::B, GT, 0, st>>>(p);
            vr::k_vr_mv<mv::FQ8<ds::DFF>, ds::DFF, 1, 8, 8><<<E / 8, 256, 0, st>>>(mv::FQ8<ds::DFF>{d.dn_c, d.dn_s}, E, E, E, br.fact, br.fact, br.fact, br.o, brs, ds::B);
            ds::k_ds_resid<<<ds::B, GT, 0, st>>>(bp(l + 1 < ds::NL ? L[l + 1].attn_norm : out_norm), br.o, l + 1 == ds::NL);
        }
        const ds::BP p = bp(nullptr);
        with_fmt<E, M_HEAD>(e.m.head, [&](auto f, auto) {
            using F = decltype(f); constexpr int RP = mv::rpw_for(F::CPR);
            ds::k_ds_head<F, 8><<<VOCAB_ROWS / RP / 8, 256, 0, st>>>(f, p, base);
        });
        ds::k_ds_jst<<<ds::NJ / 8, 256, 0, st>>>(p, jp, jb, frnn, js);
        ds::k_ds_topc<<<ds::KMAX, 1024, 0, st>>>(base, cand, ncand);
        const ds::MkP mp = mkp();
        for (int i = 0; i < ds::KMAX; ++i) {
            ds::k_ds_step_a<<<ds::NJ / 8, 256, 0, st>>>(mp, i);
            ds::k_ds_step_b<<<64, 256, 0, st>>>(mp, i);
        }
        CK(cudaMemcpyAsync(h_out, d_draft, ds::KMAX * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_out + ds::KMAX, d_conf, ds::KMAX * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaGetLastError());
    }
    void capture() {
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal));
        enqueue_draft();
        CK(cudaStreamEndCapture(e.st, &gr));
        CK(cudaGraphInstantiate(&g, gr, 0));
        CK(cudaGraphGetNodes(gr, nullptr, &gnodes));
        CK(cudaGraphDestroy(gr));
    }
    // drafting temperature (0 = greedy argmax drafts)
    void set_temp(float t) { const float it = t > 0.f ? 1.f / t : 0.f; CK(cudaMemcpy(d_itemp, &it, 4, cudaMemcpyHostToDevice)); }
    // KMAX drafts for the block anchored at (anchor, pos0); results in h_out after the stream syncs.
    // h_in: pinned scratch [2 + KMAX]; u: KMAX uniforms for sampled drafting or nullptr
    void draft(int anchor, int pos0, int* h_in, const float* u = nullptr) {
        h_in[0] = anchor; h_in[1] = pos0;
        if (u) memcpy(h_in + 2, u, ds::KMAX * 4);
        CK(cudaMemcpyAsync(d_anchor, h_in, 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(d_pos0, h_in + 1, 4, cudaMemcpyHostToDevice, e.st));
        if (u) CK(cudaMemcpyAsync(d_u, h_in + 2, ds::KMAX * 4, cudaMemcpyHostToDevice, e.st));
        if (!g) capture();
        CK(cudaGraphLaunch(g, e.st));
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
struct SpecCfg {
    int mode = SPEC_AUTO;
    int k = ds::KMAX;          // fixed: drafts per round; auto: the most drafts the gate may verify
    float temp = 0.f; int top_k = 0; float top_p = 1.f;
    uint64_t seed = 1;
    bool verbose = false;
};
struct SpecStats {
    int rounds = 0, plain = 0, wasted_drafts = 0;   // verify rounds, plain steps, drafts thrown away by the gate
    long drafted = 0, accepted = 0, emitted = 0;
    int width[vr::RMAX + 1] = {};                   // verify calls per width
    double ms_draft = 0, ms_verify = 0, ms_plain = 0, ms_inject = 0, ms_total = 0;
    void print(FILE* f) const {
        fprintf(f, "spec: %ld tokens, %d verify rounds (%.2f tokens/round), %d plain steps, %d drafts discarded by the gate\n", emitted, rounds,
                rounds ? (double) (emitted - plain) / rounds : 0.0, plain, wasted_drafts);
        fprintf(f, "spec: drafted %ld accepted %ld (%.1f%%); widths:", drafted, accepted, drafted ? 100.0 * accepted / drafted : 0.0);
        for (int r = 2; r <= vr::RMAX; ++r) fprintf(f, " %d:%d", r, width[r]);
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
    // gate: costs (ms, EMA) and confidence calibration
    double cv[vr::RMAX + 1] = {}, cdraft = 6.0, cplain = 27.0;
    static constexpr int NBIN = 10;
    double cal_n[NBIN], cal_a[NBIN];
    double ratio_ema = 1.0;
    double cal_ns[NBIN], cal_as[NBIN];   // the same for sampled drafts (acceptance min(1, p/q))
    int plain_left = 0, backoff = 8;
    // sampling
    smp::Dist* d_dist = nullptr; float* d_uacc = nullptr; int* d_acc = nullptr; float* h_u = nullptr;
    std::mt19937_64 rng{1};
    void seed(uint64_t s) { rng.seed(s); }
    float uni() { const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(rng); return std::min(u, std::nextafter(1.0f, 0.0f)); }
    static smp::SP sparams(const SpecCfg& c) {
        smp::SP p{}; p.inv_temp = 1.f / c.temp; p.top_k = c.top_k; p.top_p = c.top_p; p.full = c.top_k == 0 && c.top_p >= 1.f; return p;
    }
    // sample rows 0..k (k drafts in dr.d_draft / dr.qid / dr.qp) of logits lg0 (row stride ld floats): out = {accepted, next token}
    void sample_rows(const SpecCfg& c, const float* lg0, long ld, int k, int* out) {
        const smp::SP sp = sparams(c);
        for (int i = 0; i <= k; ++i) h_u[i] = uni();
        CK(cudaMemcpyAsync(d_uacc, h_u, (k + 1) * 4, cudaMemcpyHostToDevice, e.st));
        smp::k_dist<<<k + 1, 1024, 0, e.st>>>(lg0, ld, sp, d_dist);
        smp::AccP A{lg0, ld, sp, d_dist, k, dr.d_draft, dr.qid, dr.qp, d_uacc, d_acc};
        smp::k_accept<<<1, 1024, 0, e.st>>>(A);
        CK(cudaMemcpyAsync(out, d_acc, 8, cudaMemcpyDeviceToHost, e.st));
    }

    static float* ring_alloc() { return dalloc<float>((size_t) vr::NRING * vr::NTAP * E); }
    Spec(Engine& eng, const char* drafter_path, int ctx) : e(eng), feat(ring_alloc()), ver(eng, feat), dr(eng, drafter_path, feat, ctx) {
        stage_f = dalloc<float>((size_t) PF_TMAX * E); stage_h = dalloc<half>((size_t) PF_TMAX * E);
        CK(cudaMallocHost(&h_io, 64 * 4));
        CK(cudaMallocHost(&h_u, 64 * 4));
        CK(cudaMalloc(&d_dist, sizeof(smp::Dist) * vr::RMAX)); d_uacc = dalloc<float>(vr::RMAX + 1); d_acc = dalloc<int>(2);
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
        for (int i = 0; i < NBIN; ++i) { cal_n[i] = cal_ns[i] = 4.0; cal_a[i] = cal_as[i] = 4.0 * (i + 0.5) / NBIN; }  // prior: acceptance = confidence
        for (int r = 1; r <= vr::RMAX; ++r) cv[r] = cplain * (1.0 + 0.35 * (r - 1));
        dr.capture();
        for (int r = 1; r <= vr::RMAX; ++r) ver.capture(r);
        printf("spec: verify graphs %zu..%zu nodes, draft graph %zu nodes\n", ver.nodes[1], ver.nodes[vr::RMAX], dr.gnodes);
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
        e.reset();
        printf("spec calibration: plain %.2f ms; verify", cplain);
        for (int R = 1; R <= vr::RMAX; ++R) printf(" %d:%.2f", R, cv[R]);
        printf(" ms\n");
    }

    // prompt of n tokens at positions pos0.. (as Engine::prefill), features into the drafter context
    void prefill(const int* toks, int n, int pos0) {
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
    int first_token(const SpecCfg& c) {
        if (c.temp <= 0.f) { int t; CK(cudaMemcpy(&t, e.s.pred, 4, cudaMemcpyDeviceToHost)); return t; }
        sample_rows(c, e.s.logits, VOCAB, 0, h_io + 60);
        CK(cudaStreamSynchronize(e.st));
        return h_io[61];
    }

    static int bin(float c) { return std::min(NBIN - 1, std::max(0, (int) (c * NBIN))); }
    // expected committed tokens per round for k drafts given the drafter's confidences
    int pick_width(const SpecCfg& c, double& best_val) {
        double ek = 1.0, run = 1.0;
        int best = 0; best_val = 1.0 / cplain;
        const double* cn = c.temp > 0.f ? cal_ns : cal_n; const double* ca = c.temp > 0.f ? cal_as : cal_a;
        for (int k = 1; k <= std::min(c.k, ds::KMAX); ++k) {
            const int b = bin(dr.conf(k - 1));
            run *= ca[b] / cn[b];
            ek += run;
            const double v = ek / cv[k + 1];
            if (v > best_val * 1.02) { best_val = v; best = k; }
        }
        return best;
    }

    int generate(int& tok, int& pos, int n_max, const SpecCfg& c, const std::function<bool(int)>& emit, SpecStats& S) {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const auto tbeg = clk::now();
        int emitted = 0;
        bool stop = false;
        const bool samp = c.temp > 0.f;
        dr.set_temp(samp ? c.temp : 0.f);
        float du[ds::KMAX];
        while (emitted < n_max && !stop) {
            int k = 0;
            bool drafted = false;
            double t_draft = 0;
            const bool want = c.mode == SPEC_FIXED || (c.mode == SPEC_AUTO && plain_left == 0);
            if (want && pos + ds::B + 1 < dr.cap && pos + vr::RMAX + 1 < e.max_ctx) {
                const auto t0 = clk::now();
                if (inj_upto < pos) { dr.inject(inj_upto, pos - inj_upto); inj_upto = pos; }
                if (samp) for (int j = 0; j < ds::KMAX; ++j) du[j] = uni();
                dr.draft(tok, pos, h_io + 32, samp ? du : nullptr);
                CK(cudaStreamSynchronize(e.st));
                const auto t1 = clk::now();
                t_draft = ms(t0, t1);
                S.ms_draft += t_draft;
                cdraft = 0.8 * cdraft + 0.2 * t_draft;
                drafted = true;
                double val;
                k = c.mode == SPEC_FIXED ? std::min(c.k, ds::KMAX) : pick_width(c, val);
                if (k == 0) ++S.wasted_drafts;
            }
            if (k == 0) {  // plain decode step
                if (c.mode == SPEC_AUTO && plain_left > 0) --plain_left;
                const auto t0 = clk::now();
                h_io[0] = tok;
                CK(cudaMemcpyAsync(e.s.tok, h_io, 4, cudaMemcpyHostToDevice, e.st));
                CK(cudaGraphLaunch(graph_tap, e.st));
                if (samp) { sample_rows(c, e.s.logits, VOCAB, 0, h_io + 2); }
                else CK(cudaMemcpyAsync(h_io + 1, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                if (samp) h_io[1] = h_io[3];
                const double tp = ms(t0, clk::now());
                S.ms_plain += tp; ++S.plain;
                cplain = 0.9 * cplain + 0.1 * tp;
                if (drafted && c.mode == SPEC_AUTO) {  // the probe did not pay
                    ratio_ema = 0.7 * ratio_ema + 0.3 * (cplain / (t_draft + tp));
                }
                ++emitted; ++pos;
                if (!emit(tok)) stop = true;
                tok = h_io[1];
                if (pos - inj_upto >= vr::NRING / 2) { const auto ti = clk::now(); dr.inject(inj_upto, pos - inj_upto); inj_upto = pos; CK(cudaStreamSynchronize(e.st)); S.ms_inject += ms(ti, clk::now()); }
            } else {  // verify the anchor + k drafts
                const int R = k + 1;
                const auto t0 = clk::now();
                h_io[0] = tok;
                for (int j = 0; j < k; ++j) h_io[1 + j] = dr.drafts()[j];
                CK(cudaMemcpyAsync(ver.d_tok, h_io, R * 4, cudaMemcpyHostToDevice, e.st));
                ver.run(R);
                int a = 0;
                if (samp) {
                    sample_rows(c, ver.logits(0), ver.V.rs / 4, k, h_io + 30);
                    CK(cudaStreamSynchronize(e.st));
                    a = h_io[30];
                    for (int j = 0; j < a; ++j) h_io[16 + j] = h_io[1 + j];  // next token after row j
                    h_io[16 + a] = h_io[31];
                } else {
                    CK(cudaMemcpy2DAsync(h_io + 16, 4, ver.pred(0), (size_t) ver.V.rs, 4, R, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    while (a < k && h_io[16 + a] == h_io[1 + a]) ++a;
                }
                // calibration: drafts 1..a accepted, draft a+1 rejected
                double* cn = samp ? cal_ns : cal_n; double* ca = samp ? cal_as : cal_a;
                for (int j = 0; j < std::min(k, a + 1); ++j) { const int b = bin(dr.conf(j)); cn[b] += 1; ca[b] += j < a ? 1 : 0; }
                int kept = 0;
                for (int j = 0; j <= a; ++j) {
                    ++kept; ++emitted;
                    if (!emit(h_io[j])) { stop = true; break; }
                    if (emitted >= n_max) break;
                }
                ver.commit(kept);
                const int ntok = h_io[16 + kept - 1];
                pos += kept; tok = ntok;
                CK(cudaStreamSynchronize(e.st));
                const double tv = ms(t0, clk::now());
                S.ms_verify += tv; ++S.rounds; ++S.width[R]; S.drafted += k; S.accepted += a;
                cv[R] = 0.8 * cv[R] + 0.2 * tv;
                if (c.mode == SPEC_AUTO) ratio_ema = 0.7 * ratio_ema + 0.3 * (kept * cplain / (t_draft + tv));
                if (c.verbose) fprintf(stderr, "[R=%d a=%d %.1f+%.1f ms]", R, a, t_draft, tv);
            }
            if (c.mode == SPEC_AUTO && drafted) {  // macro gate: stop drafting when rounds do not beat plain steps
                if (ratio_ema < 0.98) { plain_left = backoff; backoff = std::min(backoff * 2, 256); ratio_ema = 1.0; }
                else if (ratio_ema > 1.05) backoff = 8;
            }
        }
        S.emitted += emitted;
        S.ms_total += ms(tbeg, clk::now());
        return emitted;
    }
};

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
    if (const char* pf = arg(argc, argv, "--prompt-file")) { FILE* f = fopen(pf, "rb"); char b[65536]; size_t n = fread(b, 1, sizeof b, f); fclose(f); prompt.assign(b, n); }
    Engine eng(model, gctx, false);
    eng.alloc_prefill(ink::PF_TMAX, 1, false);
    eng.reset();
    eng.capture();
    Spec sp(eng, dpath, gctx);
    if (!flag(argc, argv, "--no-calib")) sp.calibrate();
    auto toks = fe::tokenize(raw ? prompt : fe::chat_turn(prompt, true, system, effort), true);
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
