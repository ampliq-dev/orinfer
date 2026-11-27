// g4_check.cuh — full-pipeline checks of the prompt paths through Session (g4_serve.cuh):
//
//   g4 pfcheck [--tokens a.i32,b.i32,...] [--chat a.txt,b.txt,...] [--raw-chat] [--gen G] [--ctx C] [--split S]
//       per prompt: token path vs chunk path (Session::prefill with --pf token and the configured mode): end-of-prompt
//       logits KLD / top-1, greedy continuation of G tokens, recurrent state and attention-cache rows; and the chunk
//       path with chunk boundaries every S positions vs one boundary per 2048 (must be bit-identical).
//       --chat files are rendered prompts (tokenized with BOS); --chat-user files are user messages put through the
//       chat template (reasoning on with --think).
//   g4 ckcheck --tokens f.i32 [--a NA] [--d ND] [--gen G] [--ctx C]
//       prompt checkpoints: B = all tokens, A = the first NA, D = the first ND tokens of B plus a different tail.
//       Fresh runs of A, B and D vs runs that restore checkpoints (A then 24 generated tokens then B; regenerate A;
//       D from an interval checkpoint): logits, greedy continuation and state must be bit-identical.
#pragma once
#include <cmath>
#include <sstream>

namespace g4 {

struct SesSnap {
    std::vector<float> S, conv, logits;
    std::vector<uint16_t> kv, ik;
};
static SesSnap ses_snap(Session& ses) {
    Engine& e = ses.e;
    SesSnap s;
    const int n = (int) ses.fed.size();
    CK(cudaStreamSynchronize(e.st));
    for (int il = 0; il < NL; ++il) {
        if (!e.m.L[il].mla) {
            const size_t o = s.S.size(), oc = s.conv.size();
            s.S.resize(o + GDN_S_BYTES / 4); s.conv.resize(oc + GDN_CONV_BYTES / 4);
            CK(cudaMemcpy(s.S.data() + o, e.gst[il].S, GDN_S_BYTES, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s.conv.data() + oc, e.gst[il].conv, GDN_CONV_BYTES, cudaMemcpyDeviceToHost));
        } else {
            const size_t o = s.kv.size(), oi = s.ik.size();
            s.kv.resize(o + (size_t) n * MLA_KV); s.ik.resize(oi + (size_t) n * IDX_D);
            CK(cudaMemcpy(s.kv.data() + o, e.mst[il].kv, (size_t) n * MLA_KV * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s.ik.data() + oi, e.mst[il].ik, (size_t) n * IDX_D * 2, cudaMemcpyDeviceToHost));
        }
    }
    s.logits = ses.logits;
    return s;
}
static float h2f_h(uint16_t h) { __half x; memcpy(&x, &h, 2); return __half2float(x); }
struct VDiff { double rel = 0; long nd = 0; };
template <class T, class Cv> static VDiff vdiff(const std::vector<T>& a, const std::vector<T>& b, Cv cv) {
    VDiff d; double num = 0, den = 0;
    const size_t n = std::min(a.size(), b.size());
    if (a.size() != b.size()) d.nd = -1;
    for (size_t i = 0; i < n; ++i) {
        if (memcmp(&a[i], &b[i], sizeof(T))) { if (d.nd >= 0) ++d.nd; }
        const double x = cv(a[i]), y = cv(b[i]);
        num += (x - y) * (x - y); den += x * x;
    }
    d.rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return d;
}
// returns the number of differing values in total (0 = bit-identical)
static long print_sdiff(const char* what, const SesSnap& a, const SesSnap& b) {
    auto f = [](float v) { return (double) v; };
    auto h = [](uint16_t v) { return (double) h2f_h(v); };
    const VDiff S = vdiff(a.S, b.S, f), c = vdiff(a.conv, b.conv, f), kv = vdiff(a.kv, b.kv, h), ik = vdiff(a.ik, b.ik, h), lg = vdiff(a.logits, b.logits, f);
    printf("  %s: S rel %.2e (%ld differ) | conv rel %.2e (%ld) | kv rel %.2e (%ld) | ik rel %.2e (%ld) | logits rel %.2e (%ld)\n", what, S.rel, S.nd,
           c.rel, c.nd, kv.rel, kv.nd, ik.rel, ik.nd, lg.rel, lg.nd);
    return S.nd + c.nd + kv.nd + ik.nd + lg.nd;
}
struct LCmp { double kld; int t1p, t1q; double gap; };
static LCmp lcmp(const float* lp, const float* lq) {
    double mp = -1e30, mq = -1e30; int ap = 0, aq = 0;
    for (int i = 0; i < VOCAB; ++i) { if (lp[i] > mp) { mp = lp[i]; ap = i; } if (lq[i] > mq) { mq = lq[i]; aq = i; } }
    double sp = 0, sq = 0;
    for (int i = 0; i < VOCAB; ++i) { sp += std::exp((double) lp[i] - mp); sq += std::exp((double) lq[i] - mq); }
    const double lsp = std::log(sp), lsq = std::log(sq);
    double kld = 0, p1 = 0, p2 = 0;
    for (int i = 0; i < VOCAB; ++i) {
        const double a = lp[i] - mp - lsp, b = lq[i] - mq - lsq, pa = std::exp(a);
        kld += pa * (a - b);
        if (pa > p1) { p2 = p1; p1 = pa; } else if (pa > p2) p2 = pa;
    }
    return {kld, ap, aq, p1 - p2};
}
static int amax(const std::vector<float>& l) { int a = 0; for (int i = 1; i < VOCAB; ++i) if (l[i] > l[a]) a = i; return a; }
// greedy G tokens from the session's current logits (fed back through the decode graph); logits that produced each
static std::vector<int> ses_greedy(Session& ses, int G, std::vector<std::vector<float>>* lg) {
    std::vector<int> out;
    for (int k = 0; k < G; ++k) {
        if (lg) lg->push_back(ses.logits);
        const int t = amax(ses.logits);
        out.push_back(t);
        if (k + 1 == G || t == 2 || t == 128001) break;
        ses.feed(t, true);
    }
    return out;
}
static std::vector<std::string> split_list(const std::string& s) {
    std::vector<std::string> r; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) r.push_back(x);
    return r;
}
static std::vector<int> file_i32(const std::string& p) { auto v = read_file(p); std::vector<int> r(v.size() / 4); memcpy(r.data(), v.data(), r.size() * 4); return r; }

static int cmd_pfcheck(const Args& a) {
    apply_rope_flag(a);
    const std::string model = a.str("model", DEF_MODEL);
    struct P { std::string name; std::vector<int> ids; };
    std::vector<P> ps;
    for (auto& f : split_list(a.str("tokens"))) { auto t = file_i32(f); const long n = a.num("n", (long) t.size()); t.resize(std::min<long>(n, t.size())); ps.push_back({f, t}); }
    const bool need_tok = a.has("chat") || a.has("chat-user");
    if (need_tok && !g4fe::init(model.c_str())) { fprintf(stderr, "tokenizer: cannot load %s\n", model.c_str()); return 1; }
    for (auto& f : split_list(a.str("chat"))) { auto v = read_file(f); ps.push_back({f, g4fe::tokenize(std::string(v.begin(), v.end()), true)}); }
    for (auto& f : split_list(a.str("chat-user"))) {
        auto v = read_file(f);
        ps.push_back({f + (a.has("think") ? " (chat, reasoning)" : " (chat)"), g4fe::tokenize(g4fe::chat_prompt(std::string(v.begin(), v.end()), "", a.has("think")), true)});
    }
    const int G = (int) a.num("gen", 32), split = (int) a.num("split", 0);
    size_t maxn = 0; for (auto& p : ps) maxn = std::max(maxn, p.ids.size());
    Engine e;
    e.init(model.c_str(), (int) a.num("ctx", std::max<long>(4096, (long) maxn + G + 16)));
    e.capture_all();
    Session ses(e);
    const int mode = g_pf_mode;
    int all_same = 0, all_n = 0; long split_diffs = 0;
    std::vector<int> splits;
    for (auto& x : split_list(a.str("splits"))) splits.push_back(atoi(x.c_str()));
    for (auto& p : ps) {
        const int n = (int) p.ids.size();
        printf("== %s: %d tokens\n", p.name.c_str(), n);
        if (!splits.empty()) {   // --splits a,b,...: chunk boundaries every S positions vs every 2048 only (no token path)
            ses.pf_mode = mode; ses.ckpt_every = 0;
            ses.prefill(p.ids, false, false);
            const SesSnap s0 = ses_snap(ses);
            for (int S : splits) {
                ses.ckpt_every = S;
                ses.prefill(p.ids, false, false);
                ses.ckpt_every = 0;
                char w[64]; snprintf(w, sizeof w, "chunks every %d vs every 2048", S);
                split_diffs += print_sdiff(w, s0, ses_snap(ses));
            }
            continue;
        }
        ses.pf_mode = 0; ses.ckpt_every = 0;
        auto t0 = std::chrono::steady_clock::now();
        ses.prefill(p.ids, false, false);
        const double tt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        SesSnap st = ses_snap(ses);
        std::vector<std::vector<float>> lt, lc;
        auto gt = ses_greedy(ses, G, &lt);
        ses.pf_mode = mode;
        t0 = std::chrono::steady_clock::now();
        ses.prefill(p.ids, false, false);
        const double tc = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const int nch = ses.last_chunk_pos, ntk = ses.last_token_pos;
        SesSnap sc = ses_snap(ses);
        auto gc = ses_greedy(ses, G, &lc);
        printf("  token path %.2f s (%.1f tok/s); chunk path %.3f s (%.1f tok/s; %d by chunks, %d token by token)\n", tt, n / tt, tc, n / tc, nch, ntk);
        const LCmp c = lcmp(st.logits.data(), sc.logits.data());
        printf("  end-of-prompt logits: KLD %.3e, top-1 token %d chunk %d (token-path top-2 gap %.4f)\n", c.kld, c.t1p, c.t1q, c.gap);
        print_sdiff("chunk vs token state", st, sc);
        int same = 0; const int Gm = (int) std::min(gt.size(), gc.size());
        while (same < Gm && gt[same] == gc[same]) ++same;
        printf("  greedy: identical %d/%d", same, (int) gt.size());
        if (same < Gm) { const LCmp d = lcmp(lt[same].data(), lc[same].data()); printf(" (first difference at step %d: token-path top-2 gap %.4f, KLD %.3e)", same, d.gap, d.kld); }
        printf("\n");
        if (a.has("show") && need_tok) {
            std::string s1, s2; for (int t : gt) s1 += g4fe::piece(t); for (int t : gc) s2 += g4fe::piece(t);
            printf("  token: %s\n  chunk: %s\n", s1.c_str(), s2.c_str());
        }
        all_same += same == (int) gt.size() && gt.size() == gc.size(); ++all_n;
        if (split > 0 && mode > 0) {   // chunk boundaries every `split` positions vs the run above
            ses.ckpt_every = split;
            ses.prefill(p.ids, false, false);
            ses.ckpt_every = 0;
            SesSnap s2 = ses_snap(ses);
            char w[64]; snprintf(w, sizeof w, "chunks every %d vs every 2048", split);
            split_diffs += print_sdiff(w, sc, s2);
        }
    }
    printf("summary: greedy identical for %d of %d prompts; chunk-boundary differences %ld values\n", all_same, all_n, split_diffs);
    return 0;
}

static int cmd_ckcheck(const Args& a) {
    apply_rope_flag(a);
    auto B = file_i32(a.str("tokens"));
    if (a.has("n")) B.resize(std::min<size_t>(B.size(), (size_t) a.num("n", 0)));
    const int nB = (int) B.size(), nA = (int) a.num("a", nB * 2 / 3), nD = (int) a.num("d", nB / 2), G = (int) a.num("gen", 16);
    std::vector<int> A(B.begin(), B.begin() + nA), D(B.begin(), B.begin() + nD);
    for (int i = 0; i < 40; ++i) D.push_back(B[(nD + 97 * i) % nB] == B[nD] ? 1000 + i : B[(nD + 97 * i) % nB]);   // a different tail
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("ctx", std::max(4096, nB + 64 + G)));
    e.capture_all();
    Session ses(e, g_ckpts, g_ckpts, g_ckpt_every);
    printf("prompt path mode %d, checkpoints every %d; |A| = %d, |B| = %d, |D| = %d (first %d of B + 40 others)\n", ses.pf_mode, ses.ckpt_every, nA, nB, (int) D.size(), nD);
    long bad = 0;
    auto fresh = [&](const std::vector<int>& ids, std::vector<int>& g) {
        ses.reset(); ses.drop_ckpts();
        ses.prefill(ids, false, false);
        SesSnap s = ses_snap(ses);
        g = ses_greedy(ses, G, nullptr);
        return s;
    };
    auto report = [&](const char* what, const SesSnap& f, const std::vector<int>& gf, const SesSnap& r, const std::vector<int>& gr, int reuse, const char* src) {
        printf("%s: reused %d (%s)\n", what, reuse, src);
        const long d = print_sdiff("restored vs fresh", f, r);
        const bool gsame = gf == gr;
        printf("  greedy %d tokens identical: %s\n", (int) gf.size(), gsame ? "yes" : "NO");
        bad += d != 0 || !gsame;
    };
    std::vector<int> gA, gB, gD;
    const SesSnap fA = fresh(A, gA), fB = fresh(B, gB), fD = fresh(D, gD);
    // 1. A (end checkpoint), 24 generated tokens, then B: restores A's end checkpoint
    ses.reset(); ses.drop_ckpts();
    ses.prefill(A, true, true);
    ses_greedy(ses, 24, nullptr);
    int r = ses.prefill(B, true, true);
    { const char* src = ses.last_src; SesSnap s = ses_snap(ses); auto g = ses_greedy(ses, G, nullptr); report("B after A + 24 generated", fB, gB, s, g, r, src); }
    // 2. regenerate A (exact match with an end checkpoint: logits from the checkpoint)
    r = ses.prefill(A, true, true);
    { const char* src = ses.last_src; SesSnap s = ses_snap(ses); auto g = ses_greedy(ses, G, nullptr); report("A again (regenerate)", fA, gA, s, g, r, src); }
    // 3. B again after generating from A: live state diverged at |A|; B's end checkpoint is exact
    r = ses.prefill(B, true, true);
    { const char* src = ses.last_src; SesSnap s = ses_snap(ses); auto g = ses_greedy(ses, G, nullptr); report("B again (B's own checkpoint is stale: A's greedy tokens overwrote its rows)", fB, gB, s, g, r, src); }
    // 4. D: shares the first nD tokens with B; the best source is an interval checkpoint at a multiple of ckpt_every <= nD
    r = ses.prefill(D, true, true);
    { const char* src = ses.last_src; SesSnap s = ses_snap(ses); auto g = ses_greedy(ses, G, nullptr); report("D (shared prefix with B)", fD, gD, s, g, r, src); }
    // 5. a conversation: A, its greedy answer, then A + answer + a new tail (a turn that extends the live state);
    //    must equal a cold run of the same prompt (the answer's decode-fed rows are not reused below 2048 positions)
    {
        ses.reset(); ses.drop_ckpts();
        ses.prefill(A, true, true);
        auto ans = ses_greedy(ses, 24, nullptr);
        std::vector<int> T2 = A; T2.insert(T2.end(), ans.begin(), ans.end());
        for (int i = 0; i < 30; ++i) T2.push_back(B[(7 * i + 11) % nB]);
        std::vector<int> g2f; const SesSnap f2 = [&] { Session tmp(e); tmp.prefill(T2, false, false); SesSnap s = ses_snap(tmp); g2f = ses_greedy(tmp, G, nullptr); return s; }();
        ses.reset(); ses.drop_ckpts();
        ses.prefill(A, true, true);
        ses_greedy(ses, 24, nullptr);
        r = ses.prefill(T2, true, true);
        const char* src = ses.last_src; SesSnap s = ses_snap(ses); auto g = ses_greedy(ses, G, nullptr);
        report("turn 2 = A + its answer + new tail (vs cold)", f2, g2f, s, g, r, src);
    }
    // 6. greedy on the device (Session::greedy_device) vs the host loop, from a fresh B: same tokens, same state
    {
        std::vector<int> gh;
        fresh(B, gh);   // host greedy loop: G tokens
        ses.reset(); ses.drop_ckpts();
        ses.prefill(B, false, false);
        std::vector<int> gd{amax(ses.logits)};
        ses.greedy_device(gd[0], G - 1, [&](int t) { gd.push_back(t); return true; });
        const bool same = gh == gd;
        printf("device greedy vs host greedy, %d tokens: %s; fed %zu positions\n", (int) gd.size(), same ? "identical" : "DIFFERENT", ses.fed.size());
        bad += !same;
    }
    printf("checkpoints: %s\n", ses.ckpt_json().c_str());
    printf("summary: %s\n", bad ? "MISMATCH" : "all restored runs bit-identical to fresh runs");
    return bad ? 2 : 0;
}

}  // namespace g4
