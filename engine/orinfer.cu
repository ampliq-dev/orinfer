// orinfer.cu — Inkling-2-Mini decode engine for Jetson AGX Orin (sm_87). Token ids in, logits out.
//
//   orinfer <model.gguf> run   --tokens f.i32 --n N [--dump dir] [--force dumpdir] [--logits out.f32] [--gen G] [--eager]
//   orinfer <model.gguf> bench [--tg 128] [--depth D] [--reps 3] [--eager]
#include "kernels.cuh"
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
            const size_t cap = is_swa(il) ? NSWA : (size_t) max_ctx;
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
