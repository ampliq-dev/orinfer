// spec_dflash2.cuh — the DFlash2 drafter, host side (kernels: dflash2.cuh). Included by spec.cuh before Drafter.
//
// Drafter2 has the drafting interface of Drafter (inject / draft / set_temp / capture, the pinned h_out with KMAX
// drafts then KMAX confidences, d_draft / qid / qp for the sampler). Drafter::attach() makes the DSpark Drafter
// forward to it, so Spec and the server use it without other changes. Weights: the GGUF made from
// incoai/Inkling-2-Mini-DFlash2 (/data/models/dflash2-Inkling-2-Mini-Q8_0.gguf, see STATUS.md "DFlash2");
// matrices Q8_0, re-laid out for the int8 tensor-core matvec (ds::k_ds_mma); the target's token embedding and a 4-bit
// copy of its head (made by Drafter) are shared.
#pragma once

struct Drafter2 {
    Engine& e;
    df2::Layer L[df2::NL];
    float *hnorm, *onorm;
    int8_t *fc_c; half* fc_s;                 // [E][4E] q8i
    int8_t *sel_c; half* sel_s;               // [RANK][E] q8i
    int8_t *prev_c, *next_c; half *prev_s, *next_s;   // codebooks [VOCAB][RANK] plain Q8_0 planes
    const uint8_t* hq = nullptr; const half* hd = nullptr;   // 4-bit copy of the target head (Drafter's)
    char* barena = nullptr; long brs = 0; df2::Row br{};
    half *bk = nullptr, *bv = nullptr;
    float *part, *mpart, *base;
    int *cand, *ncand, *c16; float* u16;
    int *d_anchor, *d_pos0, *d_draft; float* d_conf;
    float *d_u, *d_itemp; int* qid; float* qp;
    int* h_out = nullptr;                      // pinned: [KMAX] drafts then [KMAX] conf
    char* iarena = nullptr; long irs = 0; int imax = 8;
    float* feat;
    int cap;
    cudaGraphExec_t g[df2::KMAX + 1] = {};
    size_t gnodes = 0;

    template <class T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, v.size() * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }

    static bool is_dflash2(const char* path) {
        gguf::File gf(path);
        for (const auto& t : gf.tensors) if (t.first == "selector_successor.weight") return true;
        return false;
    }

    Drafter2(Engine& eng, const char* path, float* feat_ring, int ctx_cap) : e(eng), feat(feat_ring), cap(ctx_cap) {
        using namespace df2;
        gguf::File gf(path);
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
        auto raw = [&](const gguf::Tensor& t) { std::vector<uint8_t> b(t.bytes); fseek(f, (long) t.offset, SEEK_SET); if (fread(b.data(), 1, t.bytes, f) != t.bytes) { fprintf(stderr, "short read %s\n", t.name.c_str()); exit(1); } return b; };
        auto f32 = [&](const std::string& n, size_t cnt) {
            const auto& t = gf.get(n);
            if (t.type != gguf::F32 || t.bytes != cnt * 4) { fprintf(stderr, "dflash2: %s: unexpected type/size\n", n.c_str()); exit(1); }
            auto b = raw(t); std::vector<float> v(cnt); memcpy(v.data(), b.data(), cnt * 4); return up(v);
        };
        auto q8i = [&](const std::string& n, int rows, int K, std::vector<int8_t>& c, std::vector<half>& s) {
            const auto& t = gf.get(n);
            if (t.type != gguf::Q8_0 || t.ne.size() != 2 || (int) t.ne[0] != K || (int) t.ne[1] != rows) { fprintf(stderr, "dflash2: %s: unexpected shape/type\n", n.c_str()); exit(1); }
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
            if (t.type != gguf::Q8_0 || t.ne.size() != 2 || (int) t.ne[0] != K || (int) t.ne[1] != rows) { fprintf(stderr, "dflash2: %s: unexpected shape/type\n", n.c_str()); exit(1); }
            auto b = raw(t);
            const size_t nb = (size_t) rows * K / 32;
            c.reserve(c.size() + nb * 32); s.reserve(s.size() + nb);
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* p = b.data() + i * 34;
                half h; memcpy(&h, p, 2); s.push_back(h);
                for (int j = 0; j < 32; ++j) c.push_back((int8_t) p[2 + j]);
            }
        };
        if ((int) gf.num["dflash.block_count"] != NL || (int) gf.num["dflash.block_size"] != B || (int) gf.num["dflash.embedding_length"] != E ||
            (int) gf.num["dflash.selector_top_k"] != NCAND || (int) gf.num["dflash.selector_rank"] != RANK || (int) gf.num["dflash.conv_kernel_size"] != 2 ||
            (int) gf.num["dflash.conv_group_size"] != GS) {
            fprintf(stderr, "dflash2: unexpected hyper-parameters\n"); exit(1);
        }
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            df2::Layer& d = L[l];
            d.in_norm = f32(p + "attn_norm.weight", E); d.post_norm = f32(p + "ffn_norm.weight", E);
            d.q_norm = f32(p + "attn_q_norm.weight", df2::HD); d.k_norm = f32(p + "attn_k_norm.weight", df2::HD);
            d.conv_a = f32(p + "attn_conv_base", 4 * E); d.conv_m = f32(p + "ffn_conv_base", 4 * E);
            std::vector<int8_t> c; std::vector<half> s;
            q8i(p + "attn_q.weight", DQ, E, c, s); q8i(p + "attn_k.weight", DKVD, E, c, s); q8i(p + "attn_v.weight", DKVD, E, c, s);
            d.qkv_c = up(c); d.qkv_s = up(s); c.clear(); s.clear();
            q8i(p + "attn_output.weight", E, DQ, c, s); d.o_c = up(c); d.o_s = up(s); c.clear(); s.clear();
            q8i(p + "attn_conv_proj.weight", CONV_ROWS, E, c, s); d.ca_c = up(c); d.ca_s = up(s); c.clear(); s.clear();
            q8i(p + "ffn_conv_proj.weight", CONV_ROWS, E, c, s); d.cm_c = up(c); d.cm_s = up(s); c.clear(); s.clear();
            q8i(p + "ffn_gate.weight", DFF, E, c, s); q8i(p + "ffn_up.weight", DFF, E, c, s); d.gu_c = up(c); d.gu_s = up(s); c.clear(); s.clear();
            q8i(p + "ffn_down.weight", E, DFF, c, s); d.dn_c = up(c); d.dn_s = up(s);
            d.K = dalloc<half>((size_t) cap * DKVD); d.V = dalloc<half>((size_t) cap * DKVD);
        }
        hnorm = f32("enc.output_norm.weight", E); onorm = f32("output_norm.weight", E);
        { std::vector<int8_t> c; std::vector<half> s; q8i("fc.weight", E, FC_K, c, s); fc_c = up(c); fc_s = up(s); }
        { std::vector<int8_t> c; std::vector<half> s; q8i("selector_hidden.weight", RANK, E, c, s); sel_c = up(c); sel_s = up(s); }
        { std::vector<int8_t> c; std::vector<half> s; q8("selector_predecessor.weight", VOCAB, RANK, c, s); prev_c = up(c); prev_s = up(s); }
        { std::vector<int8_t> c; std::vector<half> s; q8("selector_successor.weight", VOCAB, RANK, c, s); next_c = up(c); next_s = up(s); }
        fclose(f);
        size_t off = 0;
        auto take = [&](size_t bytes) { const size_t o = off; off += (bytes + 255) & ~(size_t) 255; return o; };
        const size_t o_x = take(E * 4), o_h = take(E * 4), o_act = take(ACT_E), o_dyn = take(CONV_ROWS * 4), o_qkv = take(QKV_ROWS * 4);
        const size_t o_q = take(DQ * 4), o_aact = take(ACT_DQ), o_o = take(E * 4), o_gu = take(2 * DFF * 4), o_fact = take(ACT_FF);
        const size_t o_hid = take(E * 4), o_hact = take(ACT_E), o_hp = take(RANK * 4);
        brs = (long) off;
        CK(cudaMalloc(&barena, B * off)); CK(cudaMemset(barena, 0, B * off));
        br.x = (float*) (barena + o_x); br.h = (float*) (barena + o_h); br.act = (int8_t*) (barena + o_act); br.dyn = (float*) (barena + o_dyn);
        br.qkv = (float*) (barena + o_qkv); br.q = (float*) (barena + o_q); br.aact = (int8_t*) (barena + o_aact); br.o = (float*) (barena + o_o);
        br.gu = (float*) (barena + o_gu); br.fact = (int8_t*) (barena + o_fact); br.hid = (float*) (barena + o_hid); br.hact = (int8_t*) (barena + o_hact);
        br.hp = (float*) (barena + o_hp);
        bk = dalloc<half>(B * DKVD); bv = dalloc<half>(B * DKVD);
        part = dalloc<float>((size_t) NSPL * B * NH * DPART);
        mpart = dalloc<float>((size_t) 8 * B * QKV_ROWS * 3);
        base = dalloc<float>((size_t) KMAX * VOCAB_ROWS);
        cand = dalloc<int>((size_t) KMAX * ds::NCMAX); ncand = dalloc<int>(KMAX); c16 = dalloc<int>(KMAX * NCAND); u16 = dalloc<float>(KMAX * NCAND);
        d_anchor = dalloc<int>(1); d_pos0 = dalloc<int>(1); d_draft = dalloc<int>(KMAX); d_conf = dalloc<float>(KMAX);
        d_u = dalloc<float>(KMAX); d_itemp = dalloc<float>(1); qid = dalloc<int>(KMAX * 64); qp = dalloc<float>(KMAX * 64);
        CK(cudaMemset(d_itemp, 0, 4));
        CK(cudaMallocHost(&h_out, 2 * KMAX * 4));
        irs = (long) (((size_t) ACT_FC + E * 4 + ACT_E + 2 * DKVD * 4 + 255) & ~(size_t) 255);
        CK(cudaMalloc(&iarena, (size_t) imax * irs));
        printf("dflash2 drafter: %s, context cache %d positions\n", path, cap);
    }
    void use_head(const uint8_t* q, const half* d) { hq = q; hd = d; }

    df2::BP bp() const {
        df2::BP p{}; p.r = br; p.rs = brs; p.anchor = d_anchor; p.pos0 = d_pos0; p.tok_embd = e.m.tok_embd; p.tok_norm = e.m.tok_norm;
        return p;
    }
    // block-row matvec on the tensor cores (as Drafter::mma): Y[n][m] for the B block rows, K split S ways
    template <int K>
    void mma(const int8_t* w, const half* d, int M, const int8_t* act, float* y, int S) {
        if (S == 1) { ds::k_ds_mma<0, K><<<dim3(M / 64, 1), 128, 0, e.st>>>(w, d, M, act, brs, df2::B, y, brs / 4, 0); return; }
        const long ps = (long) df2::B * M;
        ds::k_ds_mma<0, K><<<dim3(M / 64, S), 128, 0, e.st>>>(w, d, M, act, brs, df2::B, mpart, M, ps);
        ds::k_ds_sum<<<dim3((M + 255) / 256, df2::B), 256, 0, e.st>>>(mpart, M, ps, S, M, y, brs / 4);
    }

    // features of positions [b, b + n) (in the ring) into the context cache, 8 rows at a time
    void inject(int b, int n) {
        using namespace df2;
        cudaStream_t st = e.st;
        int8_t* a = (int8_t*) iarena;
        float* y = (float*) (iarena + ACT_FC);
        int8_t* ac = (int8_t*) (iarena + ACT_FC + E * 4);
        float* kv = (float*) (iarena + ACT_FC + E * 4 + ACT_E);
        for (int c0 = 0; c0 < n; c0 += imax) {
            const int m = std::min(imax, n - c0);
            k_cin<<<m, GT, 0, st>>>(feat, b + c0, a, irs);
            ds::k_ds_mma<0, FC_K><<<dim3(E / 64, 1), 128, 0, st>>>(fc_c, fc_s, E, a, irs, m, y, irs / 4, 0);
            k_cnorm<<<m, GT, 0, st>>>(y, irs, hnorm, ac, irs);
            for (int l = 0; l < NL; ++l) {
                const size_t ko = (size_t) DQ * E;   // the k | v rows of the layer's qkv matrix
                ds::k_ds_mma<0, E><<<dim3(2 * DKVD / 64, 1), 128, 0, st>>>(L[l].qkv_c + ko, L[l].qkv_s + ko / 32, 2 * DKVD, ac, irs, m, kv, irs / 4, 0);
                k_cstore<<<m, 512, 0, st>>>(kv, irs, b + c0, L[l].K, L[l].V, L[l].k_norm);
            }
        }
        CK(cudaGetLastError());
    }
    void enqueue_draft(int nk) {
        using namespace df2;
        cudaStream_t st = e.st;
        const BP p = bp();
        k_embed<<<B, GT, 0, st>>>(p, L[0].in_norm);
        for (int l = 0; l < NL; ++l) {
            const df2::Layer& d = L[l];
            mma<E>(d.ca_c, d.ca_s, CONV_ROWS, br.act, br.dyn, 1);
            k_conv<<<B, GT, 0, st>>>(p, br.h, d.conv_a, 0, nullptr, 0);
            mma<E>(d.qkv_c, d.qkv_s, QKV_ROWS, br.act, br.qkv, 2);
            k_qk<<<dim3(B, 2), 1024, 0, st>>>(p, d.q_norm, d.k_norm, bk, bv);
            k_attn<<<dim3(NKV, NSPL), 256, 0, st>>>(p, d.K, d.V, bk, bv, part);
            k_attn_merge<<<B, 1024, 0, st>>>(p, part);
            mma<DQ>(d.o_c, d.o_s, E, br.aact, br.o, 8);
            k_conv<<<B, GT, 0, st>>>(p, br.o, d.conv_a, 1, d.post_norm, 0);
            mma<E>(d.cm_c, d.cm_s, CONV_ROWS, br.act, br.dyn, 1);
            k_conv<<<B, GT, 0, st>>>(p, br.h, d.conv_m, 0, nullptr, 0);
            mma<E>(d.gu_c, d.gu_s, 2 * DFF, br.act, br.gu, 1);
            k_silu<<<B, GT, 0, st>>>(p);
            mma<DFF>(d.dn_c, d.dn_s, E, br.fact, br.o, 8);
            const bool last = l + 1 == NL;
            k_conv<<<B, GT, 0, st>>>(p, br.o, d.conv_m, 1, last ? onorm : L[l + 1].in_norm, last);
        }
        // rows 1..KMAX: target head (4-bit copy) and the selector projection
        const int8_t* h1 = (const int8_t*) ((const char*) br.hact + brs);
        ds::k_ds_mma<1, E><<<dim3(VOCAB_ROWS / 64, 1), 128, 0, st>>>(hq, hd, VOCAB_ROWS, h1, brs, KMAX, base, VOCAB_ROWS, 0);
        ds::k_ds_mma<0, E><<<dim3(RANK / 64, 1), 128, 0, st>>>(sel_c, sel_s, RANK, h1, brs, KMAX, (float*) ((char*) br.hp + brs), brs / 4, 0);
        ds::k_ds_topc<<<nk, 1024, 0, st>>>(base, cand, ncand, NCAND);
        k_top16<<<nk, 256, 0, st>>>(base, cand, ncand, c16, u16);
        SelP S{};
        S.prev_c = prev_c; S.prev_s = prev_s; S.next_c = next_c; S.next_s = next_s;
        S.hp = (const float*) ((const char*) br.hp + brs); S.hrs = brs / 4;
        S.c16 = c16; S.u16 = u16; S.anchor = d_anchor; S.draft = d_draft; S.conf = d_conf; S.u = d_u; S.itemp = d_itemp; S.qid = qid; S.qp = qp;
        k_walk<<<1, NCAND * 32, 0, st>>>(S, nk);
        CK(cudaMemcpyAsync(h_out, d_draft, KMAX * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_out + KMAX, d_conf, KMAX * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaGetLastError());
    }
    void capture(int nk = df2::KMAX) {
        if (g[nk]) return;
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal));
        enqueue_draft(nk);
        CK(cudaStreamEndCapture(e.st, &gr));
        CK(cudaGraphInstantiate(&g[nk], gr, 0));
        CK(cudaGraphGetNodes(gr, nullptr, &gnodes));
        CK(cudaGraphDestroy(gr));
    }
    // timing only (Spec::fill_depth): context rows [0, P) replicated up to D (attention reads only the last WIN rows)
    void fill_depth(int P, int D) {
        for (int l = 0; l < df2::NL; ++l)
            for (int p = P; p < D; p += P) {
                const size_t n = (size_t) std::min(P, D - p) * df2::DKVD * 2;
                CK(cudaMemcpyAsync(L[l].K + (size_t) p * df2::DKVD, L[l].K, n, cudaMemcpyDeviceToDevice, e.st));
                CK(cudaMemcpyAsync(L[l].V + (size_t) p * df2::DKVD, L[l].V, n, cudaMemcpyDeviceToDevice, e.st));
            }
    }
    void set_temp(float t) { const float it = t > 0.f ? 1.f / t : 0.f; CK(cudaMemcpy(d_itemp, &it, 4, cudaMemcpyHostToDevice)); }
    void draft(int anchor, int pos0, int* h_in, const float* u = nullptr, int nk = df2::KMAX) {
        h_in[0] = anchor; h_in[1] = pos0;
        if (u) memcpy(h_in + 2, u, df2::KMAX * 4);
        CK(cudaMemcpyAsync(d_anchor, h_in, 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(d_pos0, h_in + 1, 4, cudaMemcpyHostToDevice, e.st));
        if (u) CK(cudaMemcpyAsync(d_u, h_in + 2, df2::KMAX * 4, cudaMemcpyHostToDevice, e.st));
        capture(nk);
        CK(cudaGraphLaunch(g[nk], e.st));
    }
};
