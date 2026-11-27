// vf8bench.cuh — `ornpf vf8bench [--reps N] [--share S]`: the FP8 verify-row kernels (orn_vws.cuh) on synthetic banks of
// the real shapes (no model, ~2 GB): for widths R = 1..4 every row's result (MoE m / x / partials, output projections,
// projections, head) memcmp'd against R calls of the decode kernels, and time per width against one decode call.
// Routing: row r shares S experts with row r - 1 (S = 3 gives unions near the real-text ones: ~13 / 18 / 22 for R = 2..4).
template <class Fn> inline void with_nt(int R, Fn&& fn) {
    if (R == 1) fn(std::integral_constant<int, 1>());
    else if (R == 2) fn(std::integral_constant<int, 2>());
    else if (R == 3) fn(std::integral_constant<int, 3>());
    else fn(std::integral_constant<int, 4>());
}
static int cmd_vf8bench(const Args& a) {
    using namespace dec;
    using vws::RM; using vws::UM;
    const int reps = (int) a.num("reps", 32), share = (int) a.num("share", 3);
    auto mkw = [](long rows, int K, unsigned seed) {
        WQ w; w.fmt = ink::F_F8; w.rows = (int) rows;
        uint8_t* q; float* sc;
        CK(cudaMalloc(&q, rows * K)); CK(cudaMalloc(&sc, rows * 4));
        k_fill_f8<<<1024, 256>>>(q, rows * K, seed); k_fill_f32<<<256, 256>>>(sc, rows, seed + 7, 2e-4f, 2e-3f);
        w.p[0] = q; w.p[1] = sc; return w;
    };
    auto mkb = [](long rows, int K, unsigned seed) {
        WQ b; b.fmt = ink::F_BF16; b.rows = (int) rows; uint16_t* p; CK(cudaMalloc(&p, rows * K * 2));
        k_fill_bf16<<<1024, 256>>>(p, rows * K, seed); b.p[0] = p; return b;
    };
    WQ g = mkw((long) NEXP * FF, E, 1), u = mkw((long) NEXP * FF, E, 2), d = mkw((long) NEXP * E, FF, 3);
    WQ gs = mkw(FF, E, 4), us = mkw(FF, E, 5), ds = mkw(E, FF, 6);
    std::mt19937 rng(5);
    std::vector<int> hid((size_t) reps * RM * TOPK);
    for (int k = 0; k < reps; ++k)
        for (int r = 0; r < RM; ++r) {
            int* row = &hid[((size_t) k * RM + r) * TOPK];
            int n = 0;
            if (r > 0) for (; n < share; ++n) row[n] = row[(n * 3) % TOPK - TOPK];   // previous row's slot (n * 3) % 8
            while (n < TOPK) {
                const int x = (int) (rng() % NEXP);
                bool dup = false; for (int q = 0; q < n; ++q) dup |= row[q] == x;
                if (!dup) row[n++] = x;
            }
        }
    int* ids; CK(cudaMalloc(&ids, hid.size() * 4)); CK(cudaMemcpy(ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice));
    const long PS = 128;
    float *X, *wts, *x0, *actDf, *mA, *xA, *pA, *actE, *outS, *mB, *xB, *pB, *vin;
    CK(cudaMalloc(&X, RM * E * 4)); k_fill_f32<<<32, 256>>>(X, RM * E, 9, -1.f, 1.f);
    CK(cudaMalloc(&vin, RM * GDN_VD * 4)); k_fill_f32<<<32, 256>>>(vin, RM * GDN_VD, 19, -1.f, 1.f);
    CK(cudaMalloc(&x0, RM * E * 4)); k_fill_f32<<<32, 256>>>(x0, RM * E, 14, -2.f, 2.f);
    CK(cudaMalloc(&wts, (size_t) reps * RM * NSLOT * 4)); k_fill_f32<<<64, 256>>>(wts, (long) reps * RM * NSLOT, 11, 0.05f, 0.3f);
    CK(cudaMalloc(&actDf, RM * NSLOT * FF * 4)); CK(cudaMalloc(&mA, RM * E * 4)); CK(cudaMalloc(&xA, RM * E * 4)); CK(cudaMalloc(&pA, RM * PS * 4));
    CK(cudaMalloc(&actE, (size_t) RM * UM * FF * 4)); CK(cudaMalloc(&outS, (size_t) RM * UM * E * 4));
    CK(cudaMalloc(&mB, RM * E * 4)); CK(cudaMalloc(&xB, RM * E * 4)); CK(cudaMalloc(&pB, RM * PS * 4));
    vws::Uni* U; CK(cudaMalloc(&U, sizeof(vws::Uni)));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timeit = [&](auto&& launch) {
        launch(0); CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(e0, st));
        for (int k = 0; k < reps; ++k) launch(k);
        CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); CK(cudaGetLastError());
        return 1000.0 * ms / reps;
    };
    auto ndiff = [&](const float* p, const float* q, size_t n) {
        CK(cudaStreamSynchronize(st));
        std::vector<float> hp(n), hq(n); CK(cudaMemcpy(hp.data(), p, n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hq.data(), q, n * 4, cudaMemcpyDeviceToHost));
        long k = 0; for (size_t i = 0; i < n; ++i) k += memcmp(&hp[i], &hq[i], 4) != 0;
        return k;
    };
    auto rset = [&](float* xr) { CK(cudaMemcpyAsync(xr, x0, RM * E * 4, cudaMemcpyDeviceToDevice, st)); };
    const int LDE = UM * FF, LDS = UM * E;
    long bad = 0;
    // ---- MoE
    auto dec_moe = [&](int k, int r) {
        const int* id = ids + ((size_t) k * RM + r) * TOPK;
        launch_gu_f8(g, u, gs, us, X + r * E, id, actDf + r * NSLOT * FF, st);
        launch_dn_f8(d, ds, actDf + r * NSLOT * FF, id, wts + ((size_t) k * RM + r) * NSLOT, mA + r * E, xA + r * E, pA + r * PS, st);
    };
    auto ver_moe = [&](int k, int R) {
        vws::k_vuni<<<1, 32, 0, st>>>(ids + (size_t) k * RM * TOPK, TOPK, R, U);
        with_nt(R, [&](auto c) {
            constexpr int NT = decltype(c)::value;
            vws::launch_vgu<6, 2, 3, NT>(g, u, gs, us, X, E, U, actE, LDE, st);
            vws::launch_vdn<8, 1, 1, NT, 3>(d, ds, actE, LDE, U, outS, LDS, st);
        });
        vws::k_vdn_sum<<<dim3(E / 16, R), 32, 0, st>>>(outS, LDS, U, wts + (size_t) k * RM * NSLOT, NSLOT, mB, xB, E, pB, PS);
    };
    const double t_moe = timeit([&](int k) { dec_moe(k, 0); });
    printf("MoE: decode (gu_ws + dn_ws) %.1f us per row\n", t_moe);
    for (int R = 1; R <= RM; ++R) {
        rset(xA); rset(xB);
        for (int r = 0; r < R; ++r) dec_moe(1, r);
        ver_moe(1, R);
        const long b = ndiff(mA, mB, (size_t) R * E) + ndiff(xA, xB, (size_t) R * E) + ndiff(pA, pB, (size_t) R * PS);
        bad += b;
        int nu = 0; CK(cudaMemcpy(&nu, U, 4, cudaMemcpyDeviceToHost));
        const double t = timeit([&](int k) { ver_moe(k, R); });
        printf("  R=%d union %2d: %7.1f us = %.2fx one row (+%.2f per extra row); %ld values differ\n", R, nu, t, t / t_moe, R > 1 ? (t / t_moe - 1) / (R - 1) : 0.0, b);
    }
    // ---- output projections (4 copies in rotation)
    for (int bf = 0; bf < 2; ++bf) {
        WQ ow[4]; for (int i = 0; i < 4; ++i) ow[i] = bf ? mkb(E, GDN_VD, 30 + i) : mkw(E, GDN_VD, 20 + i);
        CK(cudaDeviceSynchronize());
        auto dec = [&](int k, int r) {
            if (bf) k_out_ws<true, 8, 8, 1><<<E / 16 / 8, 256, 0, st>>>(ow[k & 3], vin + r * GDN_VD, mA + r * E, xA + r * E, pA + r * PS);
            else k_out_ws<false, 4, 4, 2><<<E / 16 / 4, 128, 0, st>>>(ow[k & 3], vin + r * GDN_VD, mA + r * E, xA + r * E, pA + r * PS);
        };
        auto ver = [&](int k, int R) {
            with_nt(R, [&](auto c) {
                constexpr int NT = decltype(c)::value;
                if (bf) vws::launch_vout<true, 8, 8, 1, NT>(ow[k & 3], vin, GDN_VD, mB, xB, E, pB, PS, st);
                else vws::launch_vout<false, 4, 4, 2, NT>(ow[k & 3], vin, GDN_VD, mB, xB, E, pB, PS, st);
            });
        };
        const double t1 = timeit([&](int k) { dec(k, 0); });
        printf("output projection %s: decode %.1f us\n", bf ? "BF16" : "F8", t1);
        for (int R = 1; R <= RM; ++R) {
            rset(xA); rset(xB);
            for (int r = 0; r < R; ++r) dec(0, r);
            ver(0, R);
            const long b = ndiff(mA, mB, (size_t) R * E) + ndiff(xA, xB, (size_t) R * E) + ndiff(pA, pB, (size_t) R * PS);
            bad += b;
            const double t = timeit([&](int k) { ver(k, R); });
            printf("  R=%d: %7.1f us = %.2fx; %ld differ\n", R, t, t / t1, b);
        }
    }
    // ---- projections (K = E) and head: decode block kernels vs k_vmv
    {
        float *Y1, *Y2; CK(cudaMalloc(&Y1, (size_t) RM * VOCAB * 4)); CK(cudaMalloc(&Y2, (size_t) RM * VOCAB * 4));
        struct Case { const char* name; bool bf; long rows; int copies; };
        const Case cs[3] = {{"GDN projection BF16", true, GDN_PROJ, 2}, {"attention projection F8", false, ATT_PROJ, 2}, {"head BF16", true, VOCAB, 1}};
        const int grid_sel = (int) a.num("mvgrid", 48);
        for (const Case& c : cs) {
            WQ w[2]; for (int i = 0; i < c.copies; ++i) w[i] = c.bf ? mkb(c.rows, E, 41 + i) : mkw(c.rows, E, 43 + i);
            CK(cudaDeviceSynchronize());
            auto dec = [&](int k, int r) {
                if (c.bf) wf8::k_mv_bf16<E, 8, 1, 1, 3><<<c.rows / 16, 256, 0, st>>>(bfw(w[k % c.copies]), X + r * E, E, Y1 + r * c.rows, 0);
                else wf8::k_mv_f8<E, 8, 1, 1, 2, wf8::SC_ROWF><<<c.rows / 16, 256, 0, st>>>(f8w(w[k % c.copies]), X + r * E, E, Y1 + r * c.rows, 0);
            };
            auto ver = [&](int k, int R, int grid) {
                with_nt(R, [&](auto cc) {
                    constexpr int NT = decltype(cc)::value;
                    if (c.bf) vws::launch_vmv<true, 8, 4, 1, NT>(w[k % c.copies], grid, X, E, Y2, c.rows, st);
                    else vws::launch_vmv<false, 8, 4, 1, NT>(w[k % c.copies], grid, X, E, Y2, c.rows, st);
                });
            };
            const double t1 = timeit([&](int k) { dec(k, 0); });
            printf("%s (%ld rows): decode %.1f us\n", c.name, c.rows, t1);
            for (int R = 1; R <= RM; ++R) {
                for (int r = 0; r < R; ++r) dec(0, r);
                ver(0, R, grid_sel);
                const long b = ndiff(Y1, Y2, (size_t) R * c.rows);
                bad += b;
                printf("  R=%d:", R);
                for (int grid : {16, 32, 48, 64, 96}) { const double t = timeit([&](int k) { ver(k, R, grid); }); printf(" grid %d %.1f us = %.2fx;", grid, t, t / t1); }
                printf(" %ld differ\n", b);
            }
            for (int i = 0; i < c.copies; ++i) CK(cudaFree(const_cast<void*>(w[i].p[0])));
            if (!c.bf) for (int i = 0; i < c.copies; ++i) CK(cudaFree(const_cast<void*>(w[i].p[1])));
        }
    }
    printf("RESULT: %s\n", bad ? "MISMATCH" : "bit-identical to the decode kernels");
    return bad != 0;
}
