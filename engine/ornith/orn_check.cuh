// orn_check.cuh — prompt-checkpoint check (adapted from engine/gigachat4/g4_check.cuh ckcheck, branch g4-decode c6c5821).
//
//   orn ckcheck --tokens f.i32 [--n N] [--a NA] [--d ND] [--gen G] [--ctx C] [--ckpt-every K]
//       B = all tokens, A = the first NA, D = the first ND tokens of B plus a different tail. Fresh runs of A, B, D and
//       of a second turn vs runs that restore checkpoints (A then 24 generated tokens then B; regenerate A; B again
//       with its own checkpoint stale; D from an interval checkpoint; turn 2 = A + its answer + new tail): logits,
//       greedy continuation and state (GDN S, conv ring, KV rows) must be bit-identical.
#pragma once
#include <cmath>

namespace orn {

struct SesSnap {
    std::vector<float> S, conv, logits;
    std::vector<uint16_t> kv;
};
static SesSnap ses_snap(Session& ses) {
    Engine& e = ses.e;
    SesSnap s;
    const int n = (int) ses.fed.size();
    CK(cudaStreamSynchronize(e.st));
    for (int il = 0; il < NL; ++il) {
        if (!e.m.L[il].attn) {
            const size_t o = s.S.size(), oc = s.conv.size();
            s.S.resize(o + GDN_S_BYTES / 4); s.conv.resize(oc + GDN_CONV_BYTES / 4);
            CK(cudaMemcpy(s.S.data() + o, e.gst[il].S, GDN_S_BYTES, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s.conv.data() + oc, e.gst[il].conv, GDN_CONV_BYTES, cudaMemcpyDeviceToHost));
        } else {
            const size_t rows = (size_t) n * ATT_KV * ATT_D, o = s.kv.size();
            s.kv.resize(o + 2 * rows);
            CK(cudaMemcpy(s.kv.data() + o, e.ast[il].k, rows * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s.kv.data() + o + rows, e.ast[il].v, rows * 2, cudaMemcpyDeviceToHost));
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
static long print_sdiff(const char* what, const SesSnap& a, const SesSnap& b) {
    auto f = [](float v) { return (double) v; };
    auto h = [](uint16_t v) { return (double) h2f_h(v); };
    const VDiff S = vdiff(a.S, b.S, f), c = vdiff(a.conv, b.conv, f), kv = vdiff(a.kv, b.kv, h), lg = vdiff(a.logits, b.logits, f);
    printf("  %s: S rel %.2e (%ld differ) | conv rel %.2e (%ld) | kv rel %.2e (%ld) | logits rel %.2e (%ld)\n", what, S.rel, S.nd, c.rel, c.nd,
           kv.rel, kv.nd, lg.rel, lg.nd);
    return (S.nd < 0 ? 1 : S.nd) + (c.nd < 0 ? 1 : c.nd) + (kv.nd < 0 ? 1 : kv.nd) + (lg.nd < 0 ? 1 : lg.nd);
}
static int amax(const std::vector<float>& l) { int a = 0; for (int i = 1; i < VOCAB; ++i) if (l[i] > l[a]) a = i; return a; }
// greedy G tokens from the session's current logits, fed back through the decode graph
static std::vector<int> ses_greedy(Session& ses, int G) {
    std::vector<int> out;
    for (int k = 0; k < G; ++k) {
        const int t = amax(ses.logits);
        out.push_back(t);
        if (k + 1 == G) break;
        ses.feed(t, true);
    }
    return out;
}
static std::vector<int> file_i32(const std::string& p) { auto v = read_file(p); std::vector<int> r(v.size() / 4); memcpy(r.data(), v.data(), r.size() * 4); return r; }

static int ckcheck_with(Engine& e, const Args& a);
static int cmd_ckcheck(const Args& a) {
    apply_flags(a);
    auto B = file_i32(a.str("tokens"));
    if (a.has("n")) B.resize(std::min<size_t>(B.size(), (size_t) a.num("n", 0)));
    Engine e;
    e.out_q8 = g_out_q8;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("ctx", std::max<long>(4096, (long) B.size() + 128 + a.num("gen", 16))));
    e.capture_all();
    return ckcheck_with(e, a);
}
// on a loaded engine (also a line of `orn runs`: --ckcheck --tokens F ...); the graphs must be captured
static int ckcheck_with(Engine& e, const Args& a) {
    auto B = file_i32(a.str("tokens"));
    if (a.has("n")) B.resize(std::min<size_t>(B.size(), (size_t) a.num("n", 0)));
    const int nB = (int) B.size(), nA = (int) a.num("a", nB * 2 / 3), nD = (int) a.num("d", nB / 2), G = (int) a.num("gen", 16);
    std::vector<int> A(B.begin(), B.begin() + nA), D(B.begin(), B.begin() + nD);
    for (int i = 0; i < 40; ++i) D.push_back(B[(nD + 97 * i) % nB] == B[nD] ? 1000 + i : B[(nD + 97 * i) % nB]);   // a different tail
    if (nB + 128 + G > e.max_ctx) { fprintf(stderr, "ckcheck: %d tokens need max_ctx >= %d\n", nB, nB + 128 + G); return 1; }
    Session ses(e, g_ckpts, g_ckpts, g_ckpt_every);
    printf("prompt path %s, checkpoints every %d; |A| = %d, |B| = %d, |D| = %d (first %d of B + 40 others)\n", ses.chunk_mode() ? "chunk" : "token",
           ses.ckpt_every, nA, nB, (int) D.size(), nD);
    long bad = 0;
    auto fresh = [&](const std::vector<int>& ids, std::vector<int>& g) {
        ses.reset(); ses.drop_ckpts();
        ses.prefill(ids, false, false);
        SesSnap s = ses_snap(ses);
        g = ses_greedy(ses, G);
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
    // 1. A (end checkpoint), 24 generated tokens, then B: restores A's end checkpoint (or an interval one)
    ses.reset(); ses.drop_ckpts();
    ses.prefill(A, true, true);
    ses_greedy(ses, 24);
    int r = ses.prefill(B, true, true);
    { const char* src = ses.last_src; SesSnap s = ses_snap(ses); auto g = ses_greedy(ses, G); report("B after A + 24 generated", fB, gB, s, g, r, src); }
    // 2. regenerate A (exact match with an end checkpoint: logits from the checkpoint)
    r = ses.prefill(A, true, true);
    { const char* src = ses.last_src; SesSnap s = ses_snap(ses); auto g = ses_greedy(ses, G); report("A again (regenerate)", fA, gA, s, g, r, src); }
    // 3. B again after generating from A: B's own end checkpoint is stale (A's greedy tokens overwrote its rows)
    r = ses.prefill(B, true, true);
    { const char* src = ses.last_src; SesSnap s = ses_snap(ses); auto g = ses_greedy(ses, G); report("B again (own checkpoint stale)", fB, gB, s, g, r, src); }
    // 4. D: shares the first nD tokens with B; the best source is an interval checkpoint at a multiple of ckpt_every <= nD
    r = ses.prefill(D, true, true);
    { const char* src = ses.last_src; SesSnap s = ses_snap(ses); auto g = ses_greedy(ses, G); report("D (shared prefix with B)", fD, gD, s, g, r, src); }
    // 5. a conversation: A, its greedy answer, then A + answer + a new tail; must equal a cold run of the same prompt
    {
        ses.reset(); ses.drop_ckpts();
        ses.prefill(A, true, true);
        auto ans = ses_greedy(ses, 24);
        std::vector<int> T2 = A; T2.insert(T2.end(), ans.begin(), ans.end());
        for (int i = 0; i < 30; ++i) T2.push_back(B[(7 * i + 11) % nB]);
        std::vector<int> g2f;
        const SesSnap f2 = fresh(T2, g2f);
        ses.reset(); ses.drop_ckpts();
        ses.prefill(A, true, true);
        ses_greedy(ses, 24);
        r = ses.prefill(T2, true, true);
        const char* src = ses.last_src; SesSnap s = ses_snap(ses); auto g = ses_greedy(ses, G);
        report("turn 2 = A + its answer + new tail (vs cold)", f2, g2f, s, g, r, src);
    }
    printf("checkpoints: %s\n", ses.ckpt_json().c_str());
    printf("summary: %s\n", bad ? "MISMATCH" : "all restored runs bit-identical to fresh runs");
    print_mem("ckcheck");
    return bad ? 2 : 0;
}

}  // namespace orn
