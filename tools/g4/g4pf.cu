// g4pf.cu — tests and benchmarks of the GigaChat4 chunk path (engine/gigachat4/g4_prefill.cuh).
//
// Builds g4.cu (both real attention blocks) with its main renamed and adds:
//   g4pf vs     --tokens F [--n N] [--chunk C] [--gen G] [--force DIR] [--rope R] [--max-ctx M] [--out DIR] [--nolall]
//               decode path (token by token, logits of every position) vs the chunk path in the same process:
//               logits KLD / top-1 per position, last-row logits (decode head), GDN state, conv ring, MLA caches,
//               greedy continuation of G tokens after the prompt
//   g4pf chunks --tokens F [--n N] --sizes a,b,c [--max-ctx M] [--lall]
//               the same prompt in chunks of each size: bitwise comparison of S, conv, kv, ik, last logits
//   g4pf run    --tokens F [--n N] [--chunk C] [--force DIR] [--rope R] [--logits F] [--dump DIR] [--max-ctx M]
//               files for tools/g4/cmp_dump.py: all-row logits [N][VOCAB] f32, per-layer dumps [N][n] f32
//   g4pf bench  --pp N [--depth D] [--text F] [--reps R] [--max-ctx M] [--warm W]
//               one chunk of N tokens after D positions (filled untimed in chunks of 2048), median of R
//   g4pf study  --plan FILE [--max-ctx M]   (one model load; each line of FILE is one study:)
//               --tokens F --n N [--gen G] --out DIR [--phases tok,chunk,forced] [--names a,b] [--chunk C]
//               [--force REFDIR] [--rope R]
//               tok: token path (eager) over the prompt + G greedy tokens, per-layer dumps DIR/tok, logits of every
//               row DIR/tok.logits, greedy tokens DIR/tok.gen.i32; chunk: chunk path over the prompt (dumps DIR/chunk),
//               then the same G tokens teacher-forced by decode steps (logits rows n-1.. in DIR/chunk.logits), per-
//               layer state differences against the token path; forced: token path with routing + selection from
//               REFDIR (dumps DIR/forced, DIR/forced.logits)
#define main g4_cli_main
#include "../../engine/gigachat4/g4.cu"
#undef main
#include "../../engine/gigachat4/g4_prefill.cuh"

#include <cmath>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>

namespace g4 {

static std::vector<int> read_i32(const std::string& p) {
    auto v = read_file(p);
    std::vector<int> r(v.size() / 4);
    memcpy(r.data(), v.data(), r.size() * 4);
    return r;
}

struct Snap {
    std::vector<float> S, conv, logits;
    std::vector<uint16_t> kv, ik;
};
static Snap snapshot(Engine& e, int n) {
    Snap s;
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
    s.logits.resize(VOCAB);
    CK(cudaMemcpy(s.logits.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
    return s;
}
static float h2f_host(uint16_t h) { __half x; memcpy(&x, &h, 2); return __half2float(x); }
struct Diff { double rel = 0, maxabs = 0; long ndiff = 0; };
template <class T, class Cv>
static Diff diff_vec(const std::vector<T>& a, const std::vector<T>& b, Cv cv) {
    Diff d; double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (memcmp(&a[i], &b[i], sizeof(T)) != 0) ++d.ndiff;
        const double x = cv(a[i]), y = cv(b[i]);
        num += (x - y) * (x - y); den += x * x;
        d.maxabs = std::max(d.maxabs, std::fabs(x - y));
    }
    d.rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return d;
}
static void print_snap_diff(const char* what, const Snap& a, const Snap& b) {
    auto f = [](float v) { return (double) v; };
    auto h = [](uint16_t v) { return (double) h2f_host(v); };
    const Diff s = diff_vec(a.S, b.S, f), c = diff_vec(a.conv, b.conv, f), kv = diff_vec(a.kv, b.kv, h), ik = diff_vec(a.ik, b.ik, h), lg = diff_vec(a.logits, b.logits, f);
    printf("%s: S rel %.3e max %.3e (%ld of %zu differ) | conv rel %.3e (%ld differ) | kv rel %.3e max %.3e (%ld of %zu differ) | ik rel %.3e (%ld differ) | last logits rel %.3e max %.3e (%ld differ)\n",
           what, s.rel, s.maxabs, s.ndiff, a.S.size(), c.rel, c.ndiff, kv.rel, kv.maxabs, kv.ndiff, a.kv.size(), ik.rel, ik.ndiff, lg.rel, lg.maxabs, lg.ndiff);
}

// KLD(p || q) of two logit rows, top-1 of each, top-2 gap of p (in probability)
struct RowCmp { double kld; int t1p, t1q; double gap; };
static RowCmp cmp_row(const float* lp, const float* lq) {
    double mp = -1e30, mq = -1e30;
    int ap = 0, aq = 0;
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
static int argmax_row(const float* l) { int a = 0; for (int i = 1; i < VOCAB; ++i) if (l[i] > l[a]) a = i; return a; }

// decode path over the prompt: logits of every position (host [n][VOCAB]); graph captured beforehand
static void decode_prompt(Engine& e, const std::vector<int>& toks, int n, std::vector<float>* lall) {
    if (lall) lall->assign((size_t) n * VOCAB, 0.f);
    for (int t = 0; t < n; ++t) {
        CK(cudaMemcpyAsync(e.s.tok, &toks[t], 4, cudaMemcpyHostToDevice, e.st));
        e.step(0);
        if (lall) CK(cudaMemcpyAsync(lall->data() + (size_t) t * VOCAB, e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
    }
    CK(cudaStreamSynchronize(e.st));
}
// greedy continuation by decode steps from the current state, first token = argmax(first): G tokens and the logits
// that produced each
static std::vector<int> greedy(Engine& e, const float* first, int G, std::vector<std::vector<float>>* lg) {
    std::vector<int> out;
    std::vector<float> cur(first, first + VOCAB);
    for (int k = 0; k < G; ++k) {
        if (lg) lg->push_back(cur);
        const int t = argmax_row(cur.data());
        out.push_back(t);
        if (k + 1 == G) break;
        CK(cudaMemcpyAsync(e.s.tok, &t, 4, cudaMemcpyHostToDevice, e.st));
        e.step(0);
        CK(cudaMemcpyAsync(cur.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
    }
    return out;
}

// chunk path over the prompt in chunks of `chunk`; all-row logits into lall (host) if non-null
static double prefill_prompt(Engine& e, const std::vector<int>& toks, int n, int chunk, std::vector<float>* lall, bool want_last = true, int first = 0) {
    int* d_toks = nullptr;
    CK(cudaMalloc(&d_toks, (size_t) n * 4));
    CK(cudaMemcpy(d_toks, toks.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
    float* d_l = nullptr;
    if (lall) {
        lall->assign((size_t) n * VOCAB, 0.f);
        CK(cudaMalloc(&d_l, (size_t) std::min(std::max(chunk, first), n) * VOCAB * 4));
        pf4::dbg().logits_all = d_l;
    }
    CK(cudaStreamSynchronize(e.st));
    auto t0 = std::chrono::steady_clock::now();
    for (int c0 = 0; c0 < n;) {   // first chunk of `first` tokens (if > 0), then chunks of `chunk`
        const int len = std::min(c0 == 0 && first > 0 ? first : chunk, n - c0);
        g4_prefill(e, d_toks + c0, len, want_last && c0 + len == n, e.st);
        if (lall) CK(cudaMemcpyAsync(lall->data() + (size_t) c0 * VOCAB, d_l, (size_t) len * VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        c0 += len;
    }
    CK(cudaStreamSynchronize(e.st));
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    pf4::dbg().logits_all = nullptr;
    if (d_l) CK(cudaFree(d_l));
    CK(cudaFree(d_toks));
    return dt;
}

static std::vector<int> load_tokens(const Args& a, int& n) {
    auto toks = read_i32(a.str("tokens"));
    n = (int) std::min<long>((long) toks.size(), a.num("n", (long) toks.size()));
    return toks;
}

static int cmd_vs(const Args& a) {
    apply_rope_flag(a);
    int n; auto toks = load_tokens(a, n);
    const int chunk = (int) a.num("chunk", std::min(n, 2048));
    const int G = (int) a.num("gen", 0);
    const bool lall = !a.has("nolall");
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", std::max(4096, n + G + 8)));
    if (a.has("force")) load_forced(e, a.str("force"), n + G);
    e.reset();
    e.capture(0);
    // decode path
    e.reset();
    std::vector<float> Ld;
    auto t0 = std::chrono::steady_clock::now();
    decode_prompt(e, toks, n, lall ? &Ld : nullptr);
    const double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Snap sd = snapshot(e, n);
    std::vector<std::vector<float>> gld, glp;
    auto gd = greedy(e, sd.logits.data(), G, &gld);
    // chunk path
    e.reset();
    std::vector<float> Lp;
    const double tp = prefill_prompt(e, toks, n, chunk, lall ? &Lp : nullptr);
    Snap sp = snapshot(e, n);
    auto gp = greedy(e, sp.logits.data(), G, &glp);
    printf("prompt %d tokens: decode path %.2f s (%s logits), chunk path %.3f s in chunks of %d (eager, incl. all-row head: %s)\n", n, td,
           lall ? "all" : "last", tp, chunk, lall ? "yes" : "no");
    if (lall) {
        double ks = 0, kmax = 0; int agree = 0, kmax_t = 0;
        std::vector<double> kv;
        std::vector<int> bad;
        for (int t = 0; t < n; ++t) {
            const RowCmp c = cmp_row(Ld.data() + (size_t) t * VOCAB, Lp.data() + (size_t) t * VOCAB);
            ks += c.kld; if (c.kld > kmax) { kmax = c.kld; kmax_t = t; }
            agree += c.t1p == c.t1q;
            if (c.t1p != c.t1q) bad.push_back(t);
            kv.push_back(c.kld);
        }
        std::vector<double> ksrt = kv; std::sort(ksrt.begin(), ksrt.end());
        printf("all positions (chunk head f16 GEMM vs decode head): KLD mean %.3e median %.3e p90 %.3e p99 %.3e max %.3e (t=%d), top-1 %d/%d (%.2f %%)\n", ks / n,
               ksrt[n / 2], ksrt[(size_t) (n * 0.9)], ksrt[(size_t) (n * 0.99)], kmax, kmax_t, agree, n, 100.0 * agree / n);
        printf("  KLD by position block of 100:");
        for (int b0 = 0; b0 < n; b0 += 100) { double a = 0; int c = 0; for (int t = b0; t < std::min(n, b0 + 100); ++t) { a += kv[t]; ++c; } printf(" %.2e", a / c); }
        printf("\n  top-1 mismatches at:");
        for (int t : bad) { const RowCmp c = cmp_row(Ld.data() + (size_t) t * VOCAB, Lp.data() + (size_t) t * VOCAB); printf(" %d(gap %.3f)", t, c.gap); }
        printf("\n");
    }
    {
        const RowCmp c = cmp_row(sd.logits.data(), sp.logits.data());
        printf("last row (decode head on both): KLD %.3e, top-1 decode %d chunk %d, top-2 gap %.4f\n", c.kld, c.t1p, c.t1q, c.gap);
    }
    print_snap_diff("chunk vs decode state", sd, sp);
    if (G) {
        int same = 0;
        while (same < G && gd[same] == gp[same]) ++same;
        printf("greedy %d: identical prefix %d/%d\n  decode:", G, same, G);
        for (int t : gd) printf(" %d", t);
        printf("\n  chunk: ");
        for (int t : gp) printf(" %d", t);
        printf("\n");
        if (same < G) {
            const RowCmp c = cmp_row(gld[same].data(), glp[same].data());
            printf("  first difference at step %d: decode top-2 gap %.4f, KLD there %.3e\n", same, c.gap, c.kld);
        }
    }
    if (a.has("out")) {
        const std::string o = a.str("out");
        mkdir(o.c_str(), 0755);
        if (lall) {
            FILE* f = fopen((o + "/chunk.logits").c_str(), "wb"); fwrite(Lp.data(), 4, Lp.size(), f); fclose(f);
            f = fopen((o + "/decode.logits").c_str(), "wb"); fwrite(Ld.data(), 4, Ld.size(), f); fclose(f);
        }
    }
    return 0;
}

static int cmd_chunks(const Args& a) {
    apply_rope_flag(a);
    int n; auto toks = load_tokens(a, n);
    std::vector<int> sizes, firsts;   // entry "a/b": first chunk of a tokens, then chunks of b
    { std::stringstream ss(a.str("sizes", "2048")); std::string x;
      while (std::getline(ss, x, ',')) { const size_t sl = x.find('/'); if (sl == std::string::npos) { firsts.push_back(0); sizes.push_back(atoi(x.c_str())); }
                                         else { firsts.push_back(atoi(x.substr(0, sl).c_str())); sizes.push_back(atoi(x.substr(sl + 1).c_str())); } } }
    const bool lall = a.has("lall");
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", std::max(4096, n + 8)));
    if (a.has("force")) load_forced(e, a.str("force"), n);
    std::vector<Snap> snaps;
    std::vector<std::vector<float>> L(sizes.size());
    for (size_t k = 0; k < sizes.size(); ++k) {
        e.reset();
        const double dt = prefill_prompt(e, toks, n, sizes[k], lall ? &L[k] : nullptr, true, firsts[k]);
        snaps.push_back(snapshot(e, n));
        printf("chunks of %d (first %d): %.3f s\n", sizes[k], firsts[k] ? firsts[k] : sizes[k], dt);
        if (k > 0) {
            char w[96]; snprintf(w, sizeof w, "chunks %d/%d vs %d/%d", firsts[k] ? firsts[k] : sizes[k], sizes[k], firsts[0] ? firsts[0] : sizes[0], sizes[0]);
            print_snap_diff(w, snaps[0], snaps[k]);
            if (lall) {
                long nd = 0; double mx = 0;
                for (size_t i = 0; i < L[0].size(); ++i) { if (memcmp(&L[0][i], &L[k][i], 4)) ++nd; mx = std::max(mx, (double) std::fabs(L[0][i] - L[k][i])); }
                printf("  all-row logits: %ld of %zu differ, max abs %.3e\n", nd, L[0].size(), mx);
            }
        }
    }
    return 0;
}

static int cmd_pfrun(const Args& a) {
    apply_rope_flag(a);
    int n; auto toks = load_tokens(a, n);
    const int chunk = (int) a.num("chunk", std::min(n, 2048));
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", std::max(4096, n + 8)));
    if (a.has("force")) load_forced(e, a.str("force"), n);
    e.reset();
    Dumper dmp;
    int c0_cur = 0;
    if (a.has("dump")) {
        dmp.dir = a.str("dump"); dmp.T = n;
        pf4::dbg().dump = [&](const char* name, int il, const float* d, int T, int len) {
            auto& ent = dmp.f[Dumper::key(name, il)];
            if (ent.second.empty()) { ent.first = len; ent.second.assign((size_t) n * len, 0.f); }
            for (int t = 0; t < T; ++t) CK(cudaMemcpy(ent.second.data() + (size_t) (c0_cur + t) * len, d + (size_t) t * len, len * 4, cudaMemcpyDeviceToHost));
        };
    }
    std::vector<float> L;
    int* d_toks = nullptr; CK(cudaMalloc(&d_toks, (size_t) n * 4));
    CK(cudaMemcpy(d_toks, toks.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
    float* d_l = nullptr;
    if (a.has("logits")) { CK(cudaMalloc(&d_l, (size_t) std::min(std::max(chunk, (int) a.num("first", 0)), n) * VOCAB * 4)); pf4::dbg().logits_all = d_l; L.assign((size_t) n * VOCAB, 0.f); }
    const int first = (int) a.num("first", 0);
    for (int c0 = 0, len = 0; c0 < n; c0 += len) {
        len = std::min(c0 == 0 && first > 0 ? first : chunk, n - c0);
        c0_cur = c0;
        g4_prefill(e, d_toks + c0, len, c0 + len == n, e.st);
        if (d_l) CK(cudaMemcpyAsync(L.data() + (size_t) c0 * VOCAB, d_l, (size_t) len * VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
    }
    if (d_l) { FILE* f = fopen(a.str("logits").c_str(), "wb"); fwrite(L.data(), 4, L.size(), f); fclose(f); }
    if (a.has("dump")) { dmp.write(); printf("dumps in %s\n", dmp.dir.c_str()); }
    std::vector<float> last(VOCAB);
    CK(cudaMemcpy(last.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
    printf("%d tokens in chunks of %d; last-row argmax %d\n", n, chunk, argmax_row(last.data()));
    return 0;
}

static int cmd_pfbench(const Args& a) {
    apply_rope_flag(a);
    std::vector<int> pps;
    { std::stringstream ss(a.str("pp", "512")); std::string x; while (std::getline(ss, x, ',')) pps.push_back(atoi(x.c_str())); }
    const int D = (int) a.num("depth", 0), R = (int) a.num("reps", 3), W = (int) a.num("warm", 1);
    int N = 0; for (int x : pps) N = std::max(N, x);
    const int need = D + N;
    std::vector<int> toks;
    if (a.has("text")) {
        auto t = read_i32(a.str("text"));
        while ((int) toks.size() < need) toks.insert(toks.end(), t.begin(), t.end());
        toks.resize(need);
    } else {
        std::mt19937 rng(1234);
        std::uniform_int_distribution<int> u(1000, 120000);
        for (int i = 0; i < need; ++i) toks.push_back(u(rng));
    }
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", std::max(4096, need + 8)));
    e.reset();
    int* d_toks = nullptr; CK(cudaMalloc(&d_toks, (size_t) need * 4));
    CK(cudaMemcpy(d_toks, toks.data(), (size_t) need * 4, cudaMemcpyHostToDevice));
    auto tf0 = std::chrono::steady_clock::now();
    for (int c0 = 0; c0 < D; c0 += 2048) g4_prefill(e, d_toks + c0, std::min(2048, D - c0), false, e.st);
    CK(cudaStreamSynchronize(e.st));
    if (D) printf("depth fill: %d tokens in %.2f s (%.1f tok/s, chunks of 2048)\n", D, std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count(),
                  D / std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int Np : pps) {
        std::vector<float> ms;
        for (int r = 0; r < W + R; ++r) {
            CK(cudaMemcpy(e.s.pos, &D, 4, cudaMemcpyHostToDevice));
            if (r >= W) nvtxRangePushA("timed");
            CK(cudaEventRecord(e0, e.st));
            for (int c0 = 0; c0 < Np; c0 += 2048) g4_prefill(e, d_toks + D + c0, std::min(2048, Np - c0), c0 + 2048 >= Np, e.st);
            CK(cudaEventRecord(e1, e.st));
            if (r >= W) nvtxRangePop();
            CK(cudaEventSynchronize(e1));
            float t = 0; CK(cudaEventElapsedTime(&t, e0, e1));
            if (r >= W) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        const float med = ms[ms.size() / 2];
        printf("pp%d @ depth %d (%s): %.2f ms per chunk, %.1f tok/s  (min %.2f, max %.2f, %d reps)\n", Np, D, a.has("text") ? "text" : "random", med,
               1000.0 * Np / med, ms.front(), ms.back(), R);
        fflush(stdout);
    }
    // --tg N [--tgreps K]: decode benchmark in the same process (one model load): K timed loops of N graph tokens from
    // position 0, as `g4 bench`
    // --tgab: the decode benchmark twice, first with the generic FFN kernels (G4_FFN_GENERIC), then the default ones
    for (int ab = a.has("tgab") ? 0 : 1; a.has("tg") && ab < 2; ++ab) {
        const int N = (int) a.num("tg", 128), K = (int) a.num("tgreps", 3);
        if (a.has("tgab")) { dec::ffn_generic() = ab == 0; printf("FFN kernels: %s\n", ab == 0 ? "generic (k_ffn_gu_fx / k_ffn_dn_fx)" : "default"); }
        e.reset();
        e.capture(1);
        int tok = 1;
        CK(cudaMemcpy(e.s.tok, &tok, 4, cudaMemcpyHostToDevice));
        for (int i = 0; i < 4; ++i) CK(cudaGraphLaunch(e.graph, e.st));
        CK(cudaStreamSynchronize(e.st));
        for (int k = 0; k < K; ++k) {
            e.reset();
            CK(cudaMemcpy(e.s.tok, &tok, 4, cudaMemcpyHostToDevice));
            CK(cudaEventRecord(e0, e.st));
            for (int i = 0; i < N; ++i) CK(cudaGraphLaunch(e.graph, e.st));
            CK(cudaEventRecord(e1, e.st));
            CK(cudaEventSynchronize(e1));
            float t = 0; CK(cudaEventElapsedTime(&t, e0, e1));
            printf("tg%d run %d: %.3f ms/token, %.2f tok/s\n", N, k + 1, t / N, 1000.f * N / t);
            fflush(stdout);
        }
        // logits after the last run (N greedy-fed tokens from the same start): the two kernel sets must agree bit for bit
        static std::vector<float> lab[2];
        lab[ab].resize(VOCAB);
        CK(cudaMemcpy(lab[ab].data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        if (ab == 1 && a.has("tgab")) {
            long nd = 0; for (int i = 0; i < VOCAB; ++i) nd += memcmp(&lab[0][i], &lab[1][i], 4) != 0;
            printf("logits after %d greedy tokens, generic vs default FFN kernels: %ld of %d differ\n", N, nd, VOCAB);
        }
    }
    {   // peak memory of the process
        FILE* f = fopen("/proc/self/status", "r"); char line[256];
        while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "VmHWM", 5)) printf("%s", line);
        if (f) fclose(f);
    }
    return 0;
}

// GDN path A/B: gdn.cuh gdn_enqueue_rows (mode 1) vs g4_pf_gdn.cuh (mode 0) on the same prompt: must be bit-identical
static int cmd_gdnab(const Args& a) {
    apply_rope_flag(a);
    int n; auto toks = load_tokens(a, n);
    const int chunk = (int) a.num("chunk", std::min(n, 2048));
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", std::max(4096, n + 8)));
    std::vector<float> L1, L0;
    e.reset(); pf4::gdn_mode() = 1;
    const double t1 = prefill_prompt(e, toks, n, chunk, &L1);
    Snap s1 = snapshot(e, n);
    e.reset(); pf4::gdn_mode() = 0;
    const double t0 = prefill_prompt(e, toks, n, chunk, &L0);
    Snap s0 = snapshot(e, n);
    printf("GDN rows path %.3f s, chunk GDN path %.3f s (%d tokens, chunks of %d)\n", t1, t0, n, chunk);
    print_snap_diff("GDN chunk kernels vs gdn_enqueue_rows", s1, s0);
    long nd = 0;
    for (size_t i = 0; i < L1.size(); ++i) nd += memcmp(&L1[i], &L0[i], 4) != 0;
    printf("  all-row logits: %ld of %zu differ\n", nd, L1.size());
    return 0;
}

// ---------------------------------------------------------------------------------------------- unit (no model)
// Row invariance of the chunk kernels whose blocks hold several tokens: the same token must give the same bytes
// whatever its index inside the launch (chunk start not a multiple of the block's token count). Random weights and
// inputs; each kernel runs on rows [0, T) and on rows [s, T) for shifts s, and the overlapping rows are compared.
template <class T> static T* dput(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T))); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> static std::vector<T> dget(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
static uint16_t bf16_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) (u >> 16); }
static int cmd_unit(const Args& a) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int T = 64;
    auto rnd = [&](size_t n, float sc, float off = 0.f) { std::vector<float> v(n); for (auto& x : v) x = off + sc * nd(rng); return v; };
    auto bfv = [&](size_t n, float sc) { std::vector<uint16_t> v(n); for (auto& x : v) x = bf16_bits(sc * nd(rng)); return v; };
    auto mkgn = [&]() { GNW g; g.d = E; g.w = dput(rnd(E, 0.1f, 1.f)); g.up = dput(bfv(16 * E, 0.05f)); g.down = dput(bfv((size_t) E * 16, 0.3f)); return g; };
    GNW g1 = mkgn(), g2 = mkgn();
    auto x0 = rnd((size_t) T * E, 1.f), m0 = rnd((size_t) T * E, 1.f), dout = rnd((size_t) T * TOPK * E, 1.f), wts = rnd((size_t) T * TOPK, 0.2f, 0.3f);
    std::vector<int> pidx((size_t) T * TOPK);
    for (size_t i = 0; i < pidx.size(); ++i) pidx[i] = (int) ((i * 7919) % pidx.size());
    float* d_m = dput(m0); float* d_dout = dput(dout); float* d_w = dput(wts); int* d_p = dput(pidx);
    float* d_x = nullptr; half* d_ah = nullptr; float* d_af = nullptr;
    CK(cudaMalloc(&d_x, (size_t) T * E * 4)); CK(cudaMalloc(&d_ah, (size_t) T * E * 2)); CK(cudaMalloc(&d_af, (size_t) T * E * 4));
    int fails = 0;
    auto report = [&](const char* what, int s, long nd_, long n) { printf("  %-28s shift %d: %ld of %ld differ\n", what, s, nd_, n); if (nd_) ++fails; };
    for (int moe = 0; moe < 2; ++moe) {
        std::vector<float> ref_x, ref_af;
        for (int s = 0; s < 8; ++s) {
            CK(cudaMemcpy(d_x, x0.data(), (size_t) T * E * 4, cudaMemcpyHostToDevice));
            const int n = T - s;
            const size_t o = (size_t) s * E;
            if (moe) pf4::k_gn_post_pre<true, pf4::GN_TOK><<<(n + pf4::GN_TOK - 1) / pf4::GN_TOK, pf4::GNT>>>(d_m + o, d_dout, d_p + s * TOPK, d_w + s * TOPK, g1, g2, d_x + o, d_ah + o, d_af + o, n);
            else pf4::k_gn_post_pre<false, pf4::GN_TOK><<<(n + pf4::GN_TOK - 1) / pf4::GN_TOK, pf4::GNT>>>(d_m + o, nullptr, nullptr, nullptr, g1, g2, d_x + o, d_ah + o, d_af + o, n);
            CK(cudaDeviceSynchronize());
            auto hx = dget(d_x, (size_t) T * E), haf = dget(d_af, (size_t) T * E);
            if (s == 0) { ref_x = hx; ref_af = haf; continue; }
            long nd_ = 0;
            for (size_t i = o; i < hx.size(); ++i) nd_ += memcmp(&hx[i], &ref_x[i], 4) != 0 || memcmp(&haf[i], &ref_af[i], 4) != 0;
            report(moe ? "k_gn_post_pre<MoE>" : "k_gn_post_pre", s, nd_, (long) (hx.size() - o));
        }
    }
    {   // router: 8-token tiles
        auto W = bfv((size_t) NEXP * E, 0.05f);
        uint16_t* d_W = dput(W);
        float* d_rp = nullptr; CK(cudaMalloc(&d_rp, (size_t) T * NEXP * 4));
        float* d_a = dput(x0);
        std::vector<float> ref;
        for (int s = 0; s < 8; ++s) {
            const int n = T - s;
            pf4::k_router_t<<<dim3((n + pf4::RPT - 1) / pf4::RPT, NEXP / pf4::RPE), 128>>>(d_a + (size_t) s * E, d_W, d_rp + (size_t) s * NEXP, n);
            CK(cudaDeviceSynchronize());
            auto h = dget(d_rp, (size_t) T * NEXP);
            if (s == 0) { ref = h; continue; }
            long nd_ = 0;
            for (size_t i = (size_t) s * NEXP; i < h.size(); ++i) nd_ += memcmp(&h[i], &ref[i], 4) != 0;
            report("k_router_t", s, nd_, (long) (h.size() - (size_t) s * NEXP));
        }
    }
    {   // attention: pairs of queries (k_pf_attn2) at both parities vs one query per block (k_pf_attn), depth 0
        const int NQ = 96;
        std::vector<half> kv((size_t) NQ * MLA_KV), Q((size_t) NQ * MLA_H * MLA_KV);
        for (auto& v : kv) v = __float2half(0.5f * nd(rng));
        for (auto& v : Q) v = __float2half(0.08f * nd(rng));
        half* d_kv = dput(kv); half* d_Q = dput(Q);
        half* d_lat = nullptr; CK(cudaMalloc(&d_lat, (size_t) NQ * MLA_H * MLA_KVR * 2));
        std::vector<int> pv(2, 0); int* d_pos = dput(pv);
        static bool attr = false;
        if (!attr) {
            CK(cudaFuncSetAttribute(pfm::k_pf_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pfm::AT_SMEM));
            CK(cudaFuncSetAttribute(pfm::k_pf_attn2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pfm::A2_SMEM));
            attr = true;
        }
        pfm::AtC ac{d_pos, d_kv, d_Q, nullptr, 0, d_lat};
        pfm::k_pf_attn<<<NQ, pfm::AT_T, pfm::AT_SMEM>>>(ac);
        CK(cudaDeviceSynchronize());
        auto ref = dget(d_lat, (size_t) NQ * MLA_H * MLA_KVR);
        for (int s = 0; s < 2; ++s) {
            pv[0] = s; CK(cudaMemcpy(d_pos, pv.data(), 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_lat, 0, (size_t) NQ * MLA_H * MLA_KVR * 2));
            pfm::At2 a2{d_pos, d_kv, d_Q + (size_t) s * MLA_H * MLA_KV, NQ - s, d_lat + (size_t) s * MLA_H * MLA_KVR};
            pfm::k_pf_attn2<<<(NQ - s + 1) / 2, pfm::AT_T, pfm::A2_SMEM>>>(a2);
            CK(cudaDeviceSynchronize());
            auto h = dget(d_lat, (size_t) NQ * MLA_H * MLA_KVR);
            long nd_ = 0;
            for (size_t i = (size_t) s * MLA_H * MLA_KVR; i < h.size(); ++i) nd_ += memcmp(&h[i], &ref[i], 2) != 0;
            report("k_pf_attn2 vs k_pf_attn", s, nd_, (long) (h.size() - (size_t) s * MLA_H * MLA_KVR));
        }
    }
    {   // FP8 / BF16 GEMM tiles (native FP8 file): token tiles 16 / 32 / 64 and token offsets give identical rows;
        // accuracy against FP64 products of the exact weights and the f16 activations
        const int R = 256, TT = 64;
        std::vector<uint8_t> q((size_t) R * E);
        for (auto& c : q) { c = (uint8_t) (rng() & 0xFF); if ((c & 0x7F) == 0x7F) c ^= 1; }
        std::vector<float> sc((size_t) (R / 128) * (E / 128));
        for (auto& v : sc) v = std::ldexp(1.f + 0.5f * std::fabs(nd(rng)), -9 - (int) (rng() % 4));
        auto bw = bfv((size_t) R * E, 0.03f);
        std::vector<half> xh((size_t) TT * E);
        for (auto& v : xh) v = __float2half(nd(rng));
        uint8_t* d_q = dput(q); float* d_sc = dput(sc); uint16_t* d_bw = dput(bw); half* d_xh = dput(xh);
        float* d_y = nullptr; CK(cudaMalloc(&d_y, (size_t) TT * R * 4));
        for (int f = 0; f < 2; ++f) {
            WQ w{}; w.fmt = f == 0 ? F_F8 : F_BF16; w.rows = R;
            if (f == 0) { w.p[0] = d_q; w.p[1] = (const uint8_t*) d_sc; } else w.p[0] = (const uint8_t*) d_bw;
            const int sh = pfg::wshift(w, E);
            std::vector<float> ref;
            for (int bn : {64, 32, 16}) for (int s0 : {0, 1, 7}) {
                pfg::GemmP g{};
                g.w = pfg::planes(w); g.M = R; g.X = d_xh + (size_t) s0 * E; g.ldx = E; g.T = TT - s0; g.Y = d_y + (size_t) s0 * R; g.ldy = R;
                g.epi = pfg::EPI_F32; g.shift = sh;
                CK(cudaMemset(d_y, 0, (size_t) TT * R * 4));
                if (f == 0) pfg::gemm_launch<F_F8, E>(g, (TT - s0 + bn - 1) / bn, bn, 0);
                else pfg::gemm_launch<F_BF16, E>(g, (TT - s0 + bn - 1) / bn, bn, 0);
                CK(cudaDeviceSynchronize());
                auto h = dget(d_y, (size_t) TT * R);
                if (ref.empty()) {
                    ref = h;
                    double se = 0, sr = 0;   // vs FP64 of exact weights x the f16 activations
                    for (int t = 0; t < TT; ++t) for (int r = 0; r < R; ++r) {
                        double acc = 0;
                        for (int c = 0; c < E; ++c) {
                            const double wv = f == 0 ? wf8::e4m3_ref(q[(size_t) r * E + c]) * sc[(r / 128) * (E / 128) + c / 128]
                                                     : [&] { const uint32_t u = (uint32_t) bw[(size_t) r * E + c] << 16; float fv; memcpy(&fv, &u, 4); return (double) fv; }();
                            acc += wv * (double) __half2float(xh[(size_t) t * E + c]);
                        }
                        const double d = h[(size_t) t * R + r] - acc; se += d * d; sr += acc * acc;
                    }
                    printf("  %s GEMM tile vs FP64 (f16 activations): shift %d, rel RMS %.3e\n", f == 0 ? "F8" : "BF16", sh, std::sqrt(se / sr));
                    continue;
                }
                long nd_ = 0;
                for (size_t i = (size_t) s0 * R; i < h.size(); ++i) nd_ += memcmp(&h[i], &ref[i], 4) != 0;
                char what[64]; snprintf(what, sizeof what, "%s GEMM bn %d vs bn 64", f == 0 ? "F8" : "BF16", bn);
                report(what, s0, nd_, (long) (h.size() - (size_t) s0 * R));
            }
        }
    }
    printf("unit: %s\n", fails ? "FAIL" : "all row-invariant");
    return fails ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------- study (one load)
// per-layer state differences of two snapshots (layer order as in snapshot())
static void print_layer_state_diff(const Engine& e, const Snap& a, const Snap& b, int n) {
    auto f = [](float v) { return (double) v; };
    auto h = [](uint16_t v) { return (double) h2f_host(v); };
    auto rng = [](auto& v, size_t o, size_t len) { return std::vector<typename std::decay_t<decltype(v)>::value_type>(v.begin() + o, v.begin() + o + len); };
    size_t oS = 0, oc = 0, okv = 0, oik = 0;
    printf("  per-layer state, chunk vs token path (rel RMS):");
    for (int il = 0; il < NL; ++il) {
        if (!e.m.L[il].mla) {
            const size_t nS = GDN_S_BYTES / 4, nc = GDN_CONV_BYTES / 4;
            const Diff s = diff_vec(rng(a.S, oS, nS), rng(b.S, oS, nS), f), c = diff_vec(rng(a.conv, oc, nc), rng(b.conv, oc, nc), f);
            printf("%s L%d S %.2e conv %.2e", il % 4 == 0 ? "\n   " : " |", il, s.rel, c.rel);
            oS += nS; oc += nc;
        } else {
            const size_t nk = (size_t) n * MLA_KV, ni = (size_t) n * IDX_D;
            const Diff k = diff_vec(rng(a.kv, okv, nk), rng(b.kv, okv, nk), h), i = diff_vec(rng(a.ik, oik, ni), rng(b.ik, oik, ni), h);
            printf(" | L%d kv %.2e ik %.2e", il, k.rel, i.rel);
            okv += nk; oik += ni;
        }
    }
    printf("\n");
}
static void unforce(Engine& e) {
    e.s.forced = nullptr;
    for (int il = 0; il <= NL; ++il) e.sel_all[il] = nullptr;
    e.sel_T = 0;
}
static void set_names(Dumper& d, const std::string& names) {
    std::stringstream ss(names); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) d.only.insert(x);
}
// token path, eager, over toks[0..n) then G tokens: greedy from its own logits (cont empty) or cont[k] (teacher-forced);
// logits of every row -> lf; per-layer dumps into d (rows 0..n+G)
static std::vector<int> token_run(Engine& e, const std::vector<int>& toks, int n, int G, const std::vector<int>& cont, Dumper* d, FILE* lf) {
    e.reset();
    e.D = d;
    std::vector<float> lg(VOCAB);
    std::vector<int> gen;
    int next = 0;
    for (int t = 0; t < n + G; ++t) {
        const int tok = t < n ? toks[t] : (cont.empty() ? next : cont[t - n]);
        if (t >= n) gen.push_back(tok);
        if (d) d->t = t;
        CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
        e.step(0);
        CK(cudaMemcpyAsync(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        if (lf) fwrite(lg.data(), 4, VOCAB, lf);
        next = argmax_row(lg.data());
    }
    e.D = nullptr;
    return gen;
}
static int cmd_study_one(Engine& e, const Args& a) {
    {
        const std::string r = a.str("rope", "hf32");
        if (r != "hf32" && r != "f64" && r != "ggml32") { fprintf(stderr, "--rope: hf32 | f64 | ggml32\n"); return 1; }
        mla::mla_rope_mode() = r == "f64" ? 1 : r == "ggml32" ? 2 : 0;
    }
    int n; auto toks = load_tokens(a, n);
    const int G = (int) a.num("gen", 0);
    const int chunk = (int) a.num("chunk", std::min(n, 2048));
    const std::string out = a.str("out"), phases = a.str("phases", "tok,chunk"), names = a.str("names", "l_out,attn_out,ffn_out");
    if (out.empty()) { fprintf(stderr, "study: --out needed\n"); return 1; }
    if (n + G + 1 > e.max_ctx) { fprintf(stderr, "study: n + gen exceed max-ctx\n"); return 1; }
    mkdir(out.c_str(), 0755);
    auto has = [&](const char* p) { return ("," + phases + ",").find("," + std::string(p) + ",") != std::string::npos; };
    printf("== study %s: %d tokens + %d, rope %s, phases %s\n", out.c_str(), n, G, a.str("rope", "hf32").c_str(), phases.c_str());
    fflush(stdout);
    unforce(e);
    std::vector<int> gd;
    Snap sd;
    std::vector<std::vector<float>> Ltail;   // token path logits of rows n-1 .. n+G-1
    if (has("tok")) {
        auto t0 = std::chrono::steady_clock::now();
        Dumper dmp; dmp.dir = out + "/tok"; dmp.T = n + G; set_names(dmp, names);
        FILE* lf = fopen((out + "/tok.logits").c_str(), "wb");
        // prompt first (state snapshot at n), then the greedy continuation
        gd = token_run(e, toks, n, 0, {}, &dmp, lf);
        sd = snapshot(e, n);
        std::vector<float> cur = sd.logits;
        e.D = &dmp;
        for (int k = 0; k < G; ++k) {
            Ltail.push_back(cur);
            const int t = argmax_row(cur.data());
            gd.push_back(t);
            dmp.t = n + k;
            CK(cudaMemcpyAsync(e.s.tok, &t, 4, cudaMemcpyHostToDevice, e.st));
            e.step(0);
            CK(cudaMemcpyAsync(cur.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            fwrite(cur.data(), 4, VOCAB, lf);
        }
        Ltail.push_back(cur);
        e.D = nullptr;
        fclose(lf);
        dmp.write();
        FILE* g = fopen((out + "/tok.gen.i32").c_str(), "wb"); fwrite(gd.data(), 4, gd.size(), g); fclose(g);
        printf("token path: %d rows in %.1f s (eager, dumps %s); greedy:", n + G, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), names.c_str());
        for (int t : gd) printf(" %d", t);
        printf("\n");
        fflush(stdout);
    }
    if (has("chunk")) {
        auto t0 = std::chrono::steady_clock::now();
        Dumper dmp; dmp.dir = out + "/chunk"; dmp.T = n + G; set_names(dmp, names);
        int c0_cur = 0;
        pf4::dbg().dump = [&](const char* name, int il, const float* d, int T, int len) {
            if (dmp.skip(name)) return;
            auto& ent = dmp.f[Dumper::key(name, il)];
            if (ent.second.empty()) { ent.first = len; ent.second.assign((size_t) dmp.T * len, 0.f); }
            for (int t = 0; t < T; ++t) CK(cudaMemcpy(ent.second.data() + (size_t) (c0_cur + t) * len, d + (size_t) t * len, len * 4, cudaMemcpyDeviceToHost));
        };
        e.reset();
        e.D = nullptr;
        int* d_toks = nullptr; CK(cudaMalloc(&d_toks, (size_t) n * 4));
        CK(cudaMemcpy(d_toks, toks.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        for (int c0 = 0, len = 0; c0 < n; c0 += len) {
            len = std::min(chunk, n - c0);
            c0_cur = c0;
            g4_prefill(e, d_toks + c0, len, c0 + len == n, e.st);
            CK(cudaStreamSynchronize(e.st));
        }
        CK(cudaFree(d_toks));
        pf4::dbg().dump = nullptr;
        Snap sp = snapshot(e, n);
        // continuation: the token path's greedy tokens teacher-forced (own greedy if no token phase)
        FILE* lf = fopen((out + "/chunk.logits").c_str(), "wb");
        std::vector<float> cur = sp.logits;
        std::vector<int> own;
        std::vector<std::vector<float>> Lc;
        e.D = &dmp;
        for (int k = 0; k < G; ++k) {
            fwrite(cur.data(), 4, VOCAB, lf);
            Lc.push_back(cur);
            own.push_back(argmax_row(cur.data()));
            const int t = gd.size() == (size_t) G ? gd[k] : own.back();
            dmp.t = n + k;
            CK(cudaMemcpyAsync(e.s.tok, &t, 4, cudaMemcpyHostToDevice, e.st));
            e.step(0);
            CK(cudaMemcpyAsync(cur.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
        }
        fwrite(cur.data(), 4, VOCAB, lf);
        e.D = nullptr;
        fclose(lf);
        dmp.write();
        printf("chunk path: %d rows in %.1f s (chunks of %d, then %d teacher-forced decode steps)\n", n + G, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), chunk, G);
        if (has("tok")) {
            print_snap_diff("  end-of-prompt state, chunk vs token", sd, sp);
            print_layer_state_diff(e, sd, sp, n);
            printf("  continuation (same tokens fed to both): step: KLD(token||chunk), token top-1/top-2 gap (logit), chunk top-1\n");
            int first = -1;
            for (int k = 0; k < G; ++k) {
                const std::vector<float>& lc = Lc[k];
                const RowCmp c = cmp_row(Ltail[k].data(), lc.data());
                const float* lt = Ltail[k].data();
                int a1 = argmax_row(lt), a2 = a1 == 0 ? 1 : 0;
                for (int i = 0; i < VOCAB; ++i) if (i != a1 && lt[i] > lt[a2]) a2 = i;
                if (c.t1p != c.t1q && first < 0) first = k;
                printf("   %2d: KLD %.3e  token %d/%d gap %.4f  chunk %d (its logit gap %d-%d %.4f)%s\n", k, c.kld, a1, a2, lt[a1] - lt[a2], c.t1q, a1, c.t1q,
                       lc[c.t1q] - lc[a1], c.t1p != c.t1q ? "  <- differs" : "");
            }
            printf("  first step where the chunk path would choose differently: %d\n", first);
        }
        fflush(stdout);
    }
    if (has("forced")) {
        if (!a.has("force")) { fprintf(stderr, "study: forced phase needs --force\n"); return 1; }
        load_forced(e, a.str("force"), n);
        Dumper dmp; dmp.dir = out + "/forced"; dmp.T = n; set_names(dmp, names);
        FILE* lf = fopen((out + "/forced.logits").c_str(), "wb");
        auto t0 = std::chrono::steady_clock::now();
        token_run(e, toks, n, 0, {}, &dmp, lf);
        fclose(lf);
        dmp.write();
        unforce(e);
        printf("forced token path: %d rows in %.1f s\n", n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        fflush(stdout);
    }
    return 0;
}
static int cmd_study(const Args& a) {
    apply_rope_flag(a);
    std::vector<std::vector<std::string>> plan;
    {
        std::ifstream f(a.str("plan"));
        if (!f) { fprintf(stderr, "study: cannot read --plan\n"); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line); std::string w; std::vector<std::string> v{"study"};
            while (ss >> w) v.push_back(w);
            if (v.size() > 1 && v[1][0] != '#') plan.push_back(v);
        }
    }
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", 4096));
    for (auto& v : plan) {
        std::vector<char*> av;
        for (auto& s : v) av.push_back(const_cast<char*>(s.c_str()));
        Args la((int) av.size(), av.data(), 1);
        if (cmd_study_one(e, la)) return 1;
    }
    FILE* f = fopen("/proc/self/status", "r"); char line[256];
    while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "VmHWM", 5)) printf("%s", line);
    if (f) fclose(f);
    return 0;
}

// ---------------------------------------------------------------------------------------------- score (one load)
// Weight-quality measurement, the design of the Ornith engine's `orn score` (ornith-decode 485b2f6) so that both
// models' numbers are computed the same way: per scored token the log-probability of the actual next token and
// whether it is the argmax (ties -> lower id). Rows go through the chunk path (chunks of <= 2,048) from a fresh
// context per document; the head is the chunk path's own all-row head (f16 rows, tensor-core GEMM over the head's
// weight tiles, softcap, f32 logits); k_score (copied from orn.cu) reduces each row on the GPU.
//   g4pf score --list FILE --score-out DIR [--doc-max 8192] [--model M]      (or dreg ... --score FILE --score-out DIR)
//   list file: one "<category> <tokens.i32>" per line (# comments); a token file longer than doc_max is cut into
//   consecutive documents of at most doc_max tokens. Output: DIR/<category>.lp (float32, log p of token t + 1 given
//   tokens 0..t of its document, in list order), DIR/<category>.hit (uint8 1 = argmax), DIR/summary.txt.
//   Comparison: tools/orn/score_cmp.py of that branch (copied as tools/g4/score_cmp.py).
__global__ void __launch_bounds__(256) k_score(const float* __restrict__ lg, const int* __restrict__ tgt, float* lp, uint8_t* hit) {
    const float* l = lg + (size_t) blockIdx.x * VOCAB;
    __shared__ float smx[8], ssum[8]; __shared__ int sid[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float mx = -INFINITY; int id = 1 << 30;
    for (int i = threadIdx.x; i < VOCAB; i += 256) { const float v = l[i]; if (v > mx) { mx = v; id = i; } }   // first max (lowest id)
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mx, o); const int oi = __shfl_xor_sync(0xffffffffu, id, o);
        if (ov > mx || (ov == mx && oi < id)) { mx = ov; id = oi; }
    }
    if (lane == 0) { smx[warp] = mx; sid[warp] = id; }
    __syncthreads();
    mx = smx[0]; id = sid[0];
    for (int w = 1; w < 8; ++w) if (smx[w] > mx || (smx[w] == mx && sid[w] < id)) { mx = smx[w]; id = sid[w]; }
    float s = 0.f;
    for (int i = threadIdx.x; i < VOCAB; i += 256) s += expf(l[i] - mx);
    s = dec::warp_sum(s);
    if (lane == 0) ssum[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0; for (int w = 0; w < 8; ++w) t += ssum[w];
        const int tg = tgt[blockIdx.x];
        lp[blockIdx.x] = (float) ((double) l[tg] - (double) mx - log(t));
        hit[blockIdx.x] = id == tg;
    }
}
static int score_run(Engine& e, const std::string& list, const std::string& out, int doc_max) {
    if (doc_max + 1 > e.max_ctx) { fprintf(stderr, "score: doc_max %d needs max_ctx > %d\n", doc_max, doc_max); return 1; }
    if (system(("mkdir -p '" + out + "'").c_str())) {}
    float* lg = dalloc<float>((size_t) 2048 * VOCAB);
    float* dlp = dalloc<float>(doc_max);
    uint8_t* dhit = dalloc<uint8_t>(doc_max);
    int* dt = dalloc<int>(doc_max);
    FILE* lf = fopen(list.c_str(), "r");
    if (!lf) { fprintf(stderr, "score: cannot read %s\n", list.c_str()); return 1; }
    struct Acc { long n = 0, hits = 0; double nll = 0; int docs = 0; };
    std::map<std::string, Acc> acc;
    std::vector<std::string> order;
    std::map<std::string, std::pair<FILE*, FILE*>> outs;
    char line[4096];
    const auto t0 = std::chrono::steady_clock::now();
    while (fgets(line, sizeof line, lf)) {
        char cat[256], path[3800];
        if (line[0] == '#' || sscanf(line, "%255s %3799s", cat, path) != 2) continue;
        auto toks = read_i32(path);
        const long n = (long) toks.size();
        if (!outs.count(cat)) {
            order.push_back(cat);
            outs[cat] = {fopen((out + "/" + cat + ".lp").c_str(), "wb"), fopen((out + "/" + cat + ".hit").c_str(), "wb")};
        }
        Acc& A = acc[cat];
        for (long d0 = 0; d0 < n; d0 += doc_max) {
            const int L = (int) std::min<long>(doc_max, n - d0);
            if (L < 2) continue;
            CK(cudaMemcpy(dt, toks.data() + d0, (size_t) L * 4, cudaMemcpyHostToDevice));
            e.reset();
            pf4::dbg().logits_all = lg;
            for (int p = 0; p < L; p += 2048) {
                const int T = std::min(2048, L - p);
                g4_prefill(e, dt + p, T, false, e.st);
                const int ns = std::min(T, L - 1 - p);   // rows with a next token in the document
                if (ns > 0) k_score<<<ns, 256, 0, e.st>>>(lg, dt + p + 1, dlp + p, dhit + p);
                CK(cudaGetLastError());
            }
            pf4::dbg().logits_all = nullptr;
            std::vector<float> hl(L - 1); std::vector<uint8_t> hh(L - 1);
            CK(cudaStreamSynchronize(e.st));
            CK(cudaMemcpy(hl.data(), dlp, (size_t) (L - 1) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hh.data(), dhit, (size_t) (L - 1), cudaMemcpyDeviceToHost));
            fwrite(hl.data(), 4, L - 1, outs[cat].first); fwrite(hh.data(), 1, L - 1, outs[cat].second);
            for (int i = 0; i < L - 1; ++i) { A.nll -= hl[i]; A.hits += hh[i]; }
            A.n += L - 1; A.docs++;
        }
    }
    fclose(lf);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    FILE* sf = fopen((out + "/summary.txt").c_str(), "w");
    Acc all;
    for (auto& c : order) {
        fclose(outs[c].first); fclose(outs[c].second);
        const Acc& A = acc[c];
        all.n += A.n; all.hits += A.hits; all.nll += A.nll; all.docs += A.docs;
        for (FILE* f : {stdout, sf})
            fprintf(f, "score %-10s docs %3d tokens %7ld  NLL %.5f  PPL %.4f  top-1 %.4f\n", c.c_str(), A.docs, A.n, A.nll / A.n, exp(A.nll / A.n), (double) A.hits / A.n);
    }
    for (FILE* f : {stdout, sf})
        fprintf(f, "score %-10s docs %3d tokens %7ld  NLL %.5f  PPL %.4f  top-1 %.4f  (%.1f s)\n", "all", all.docs, all.n, all.nll / std::max(1L, all.n),
                exp(all.nll / std::max(1L, all.n)), (double) all.hits / std::max(1L, all.n), secs);
    fclose(sf);
    CK(cudaFree(lg)); CK(cudaFree(dlp)); CK(cudaFree(dhit)); CK(cudaFree(dt));
    return 0;
}
static int cmd_score(const Args& a) {
    apply_rope_flag(a);
    const int dmax = (int) a.num("doc-max", 8192);
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", dmax + 8));
    return score_run(e, a.str("list"), a.str("score-out"), dmax);
}

// ---------------------------------------------------------------------------------------------- dreg (one load)
// Decode regression and A/B of scheduling options in one process:
//   g4pf dreg --model M --opts 0,7 [--s1 F --force1 DIR] [--s2 F --n2 512 --force2 DIR] [--gen 256] [--tg 128 --tgreps 2]
//             [--hashdir DIR] [--noseq]   (--noseq: timing only)
// For every option mask: S1 forced (rope f64, if --force1), S1 free + --gen greedy tokens (rope hf32), s2 first n2
// forced (rope f64, if --force2) and free, all through the captured decode graph with the logits of every row hashed
// (FNV-1a 64 over the bytes); then the decode timing (tg from position 0, device-fed greedy). Masks after the first are
// compared row by row with the first. --hashdir: one file per mask with every row hash and the greedy tokens.
static uint64_t fnv_row(const float* p) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < (size_t) VOCAB * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static std::vector<uint64_t> dreg_seq(Engine& e, const std::vector<int>& toks, int n, int G, const std::string& force, int rope,
                                      std::vector<int>* gen, FILE* hf = nullptr) {
    mla::mla_rope_mode() = rope;
    unforce(e);
    if (!force.empty()) load_forced(e, force, n);
    e.reset();
    e.capture(0);
    std::vector<float> lg(VOCAB);
    std::vector<uint64_t> h;
    int next = 0;
    for (int t = 0; t < n + G; ++t) {
        const int tok = t < n ? toks[t] : next;
        if (t >= n && gen) gen->push_back(tok);
        CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
        e.step(0);
        CK(cudaMemcpyAsync(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        h.push_back(fnv_row(lg.data()));
        next = argmax_row(lg.data());
        if (hf) {   // output-normed state (head input) of this row
            std::vector<float> ho(E);
            CK(cudaMemcpy(ho.data(), e.s.hout, E * 4, cudaMemcpyDeviceToHost));
            fwrite(ho.data(), 4, E, hf);
        }
    }
    unforce(e);
    mla::mla_rope_mode() = 0;
    return h;
}
static int cmd_dreg(const Args& a) {
    apply_rope_flag(a);
    // variants MASK[:KB[:POL]] (OPT_PF size and L2 policy; defaults g4pf_kb / g4pf_pol)
    std::vector<int> opts, okb, opol, ohm;   // ohm: head mode (timing only: 1 = screened head, K = 1)
    std::vector<std::string> oname;
    {
        std::stringstream ss(a.str("opts", "0")); std::string x;
        while (std::getline(ss, x, ',')) {
            int v[4] = {0, dec::g4pf_kb(), dec::g4pf_pol(), 0};
            std::stringstream s2(x); std::string y; int k = 0;
            while (std::getline(s2, y, ':') && k < 4) v[k++] = atoi(y.c_str());
            opts.push_back(v[0]); okb.push_back(v[1]); opol.push_back(v[2]); ohm.push_back(v[3]); oname.push_back(x);
        }
    }
    auto setv = [&](int oi) { dec::g4opt() = opts[oi]; dec::g4pf_kb() = okb[oi]; dec::g4pf_pol() = opol[oi]; };
    const std::string s1 = a.str("s1", "/data/orinfer-gref-out/tok/s1.i32"), s2 = a.str("s2", "/data/orinfer-giga-ref/s2/tokens.i32");
    const int G = (int) a.num("gen", 256), n2 = (int) a.num("n2", 512);
    auto t1 = read_i32(s1), t2 = read_i32(s2);
    const int n1 = (int) t1.size();
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", 4096));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    struct Res { std::vector<std::string> name; std::vector<std::vector<uint64_t>> h; std::vector<int> gen; };
    std::vector<Res> res;
    for (int oi = 0; oi < (int) opts.size() && !a.has("noseq"); ++oi) {
        setv(oi);
        Res r;
        auto t0 = std::chrono::steady_clock::now();
        if (a.has("force1")) { r.name.push_back("s1_forced"); r.h.push_back(dreg_seq(e, t1, n1, 0, a.str("force1"), 1, nullptr)); }
        FILE* hf = oi == 0 && a.has("hout") ? fopen(a.str("hout").c_str(), "wb") : nullptr;   // --hout F: head inputs of the free runs
        r.name.push_back("s1_free+gen"); r.h.push_back(dreg_seq(e, t1, n1, G, "", 0, &r.gen, hf));
        if (a.has("force2")) { r.name.push_back("s2_forced"); r.h.push_back(dreg_seq(e, t2, n2, 0, a.str("force2"), 1, nullptr)); }
        r.name.push_back("s2_free"); r.h.push_back(dreg_seq(e, t2, n2, 0, "", 0, nullptr, hf));
        if (hf) fclose(hf);
        printf("opts %s: sequences in %.1f s; greedy after S1:", oname[oi].c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        for (int k = 0; k < std::min<int>(16, r.gen.size()); ++k) printf(" %d", r.gen[k]);
        printf(" ...\n");
        if (a.has("hashdir")) {
            if (system(("mkdir -p '" + a.str("hashdir") + "'").c_str())) {}
            FILE* f = fopen((a.str("hashdir") + "/opt" + oname[oi] + ".hash").c_str(), "w");
            if (!f) { fprintf(stderr, "dreg: cannot write into %s\n", a.str("hashdir").c_str()); exit(1); }
            for (size_t s = 0; s < r.h.size(); ++s) for (size_t t = 0; t < r.h[s].size(); ++t) fprintf(f, "%s %zu %016llx\n", r.name[s].c_str(), t, (unsigned long long) r.h[s][t]);
            fprintf(f, "gen"); for (int x : r.gen) fprintf(f, " %d", x); fprintf(f, "\n");
            fclose(f);
        }
        if (oi > 0) {
            for (size_t s = 0; s < r.h.size(); ++s) {
                long nd = 0; int first = -1;
                for (size_t t = 0; t < r.h[s].size(); ++t) if (r.h[s][t] != res[0].h[s][t]) { ++nd; if (first < 0) first = (int) t; }
                printf("  %-12s opts %s vs %s: %ld of %zu rows differ%s\n", r.name[s].c_str(), oname[oi].c_str(), oname[0].c_str(), nd, r.h[s].size(),
                       nd ? (" (first " + std::to_string(first) + ")").c_str() : "");
            }
        }
        fflush(stdout);
        res.push_back(std::move(r));
    }
    // decode timing per mask (alternating, tgreps rounds)
    const int N = (int) a.num("tg", 0), K = (int) a.num("tgreps", 2);
    if (N > 0) {
        if (std::string(getenv("G4_NO_CLK_CHECK") ? "" : "x").size()) {
            FILE* f = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq", "r"); char b[32] = {0};
            if (f) { if (fgets(b, sizeof b, f)) {} fclose(f); }
            printf("scaling_min_freq %s", b);
        }
        std::vector<cudaGraphExec_t> gs;
        for (size_t oi = 0; oi < opts.size(); ++oi) { setv((int) oi); e.set_head_mode(ohm[oi]); e.reset(); e.capture(1); gs.push_back(e.graph); }
        int tok = 1;
        for (int k = 0; k < K; ++k)
            for (size_t oi = 0; oi < opts.size(); ++oi) {
                e.reset();
                CK(cudaMemcpy(e.s.tok, &tok, 4, cudaMemcpyHostToDevice));
                for (int i = 0; i < 4; ++i) CK(cudaGraphLaunch(gs[oi], e.st));
                e.reset();
                CK(cudaMemcpy(e.s.tok, &tok, 4, cudaMemcpyHostToDevice));
                CK(cudaEventRecord(e0, e.st));
                for (int i = 0; i < N; ++i) CK(cudaGraphLaunch(gs[oi], e.st));
                CK(cudaEventRecord(e1, e.st));
                CK(cudaEventSynchronize(e1));
                float t = 0; CK(cudaEventElapsedTime(&t, e0, e1));
                printf("tg%d opts %-10s round %d: %.3f ms/token, %.2f tok/s\n", N, oname[oi].c_str(), k + 1, t / N, 1000.f * N / t);
                fflush(stdout);
            }
    }
    if (a.has("score")) score_run(e, a.str("score"), a.str("score-out"), (int) a.num("doc-max", 8192));   // same load (needs --max-ctx > doc-max)
    FILE* f = fopen("/proc/self/status", "r"); char line[256];
    while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "VmHWM", 5)) printf("%s", line);
    if (f) fclose(f);
    return 0;
}

// ---------------------------------------------------------------------------------------------- hscheck (one load)
// Screened head vs full head (native FP8 file):
//   g4pf hscheck --model M [--s1 F] [--s2 F --n2 512] [--gen 256] [--ks 1,40,1024]
// Pass "full" (head_mode 0) over S1 + greedy continuation (own tokens) and the first n2 tokens of s2 (teacher-forced)
// records per row the K largest logits (index and bits, ties -> lower id) for every K of --ks and the tokens two host
// samplers draw (temp 1, top-p 0.95, seed 7; temp 0.5, top-k 40, min-p 0.05, seed 11). Pass "screen K" (head_mode 1)
// repeats it with the screen's K: the K largest must be identical (indices and bits), as must the greedy tokens and,
// at K = 1024 / 40, the sampled tokens. Also: candidates per row (finite logits) and the time per pass.
static std::vector<std::pair<int, float>> topk_row(const float* l, int K) {
    std::vector<int> idx(VOCAB);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    std::vector<std::pair<int, float>> r(K);
    for (int i = 0; i < K; ++i) r[i] = {idx[i], l[idx[i]]};
    return r;
}
static int cmd_hscheck(const Args& a) {
    apply_rope_flag(a);
    const std::string s1 = a.str("s1", "/data/orinfer-gref-out/tok/s1.i32"), s2 = a.str("s2", "/data/orinfer-giga-ref/s2/tokens.i32");
    const int G = (int) a.num("gen", 256), n2 = (int) a.num("n2", 512);
    std::vector<int> ks;
    { std::stringstream ss(a.str("ks", "1,40,1024")); std::string x; while (std::getline(ss, x, ',')) ks.push_back(atoi(x.c_str())); }
    auto t1 = read_i32(s1), t2 = read_i32(s2);
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", 4096));
    if (!e.fx) { fprintf(stderr, "hscheck: the screened head exists for the BF16 head (native FP8 file) only\n"); return 1; }
    struct Pass { std::vector<std::vector<std::vector<std::pair<int, float>>>> top; std::vector<int> greedy, samp1, samp2, ncand; double sec = 0; };
    auto run = [&](int mode, int K) {
        Pass P; P.top.resize(ks.size());
        e.set_head_mode(mode);
        if (mode) e.set_head_k(K);
        g4fe::SamplerCfg c1; c1.temp = 1.f; c1.top_p = 0.95f; c1.seed = 7;
        g4fe::SamplerCfg c2; c2.temp = 0.5f; c2.top_k = 40; c2.min_p = 0.05f; c2.seed = 11;
        g4fe::Sampler sm1, sm2; sm1.reset(c1, VOCAB); sm2.reset(c2, VOCAB);
        std::vector<float> lg(VOCAB), tmp(VOCAB);
        auto t0 = std::chrono::steady_clock::now();
        for (int seq = 0; seq < 2; ++seq) {
            const std::vector<int>& toks = seq == 0 ? t1 : t2;
            const int n = seq == 0 ? (int) t1.size() : n2, g = seq == 0 ? G : 0;
            e.reset();
            e.capture(0);
            int next = 0;
            for (int t = 0; t < n + g; ++t) {
                const int tok = t < n ? toks[t] : next;
                CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
                e.step(0);
                CK(cudaMemcpyAsync(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                next = argmax_row(lg.data());
                if (seq == 0 && t >= n - 1) P.greedy.push_back(next);
                int nc = 0; for (int i = 0; i < VOCAB; ++i) nc += std::isfinite(lg[i]) ? 1 : 0;
                P.ncand.push_back(nc);
                for (size_t ki = 0; ki < ks.size(); ++ki) if (!mode || ks[ki] <= K) P.top[ki].push_back(topk_row(lg.data(), ks[ki]));
                tmp = lg; P.samp1.push_back(sm1.sample(tmp));
                tmp = lg; P.samp2.push_back(sm2.sample(tmp));
            }
        }
        P.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return P;
    };
    Pass F = run(0, 0);
    printf("full head: %zu rows in %.1f s\n", F.ncand.size(), F.sec);
    int fails = 0;
    for (int K : ks) {
        Pass S = run(1, K);
        std::vector<int> nc = S.ncand; std::sort(nc.begin(), nc.end());
        double mean = 0; for (int x : nc) mean += x; mean /= nc.size();
        long bad = 0, badrows = 0;
        for (size_t ki = 0; ki < ks.size(); ++ki) {
            if (ks[ki] > K) continue;
            for (size_t r = 0; r < S.top[ki].size(); ++r) {
                long b = 0;
                for (int i = 0; i < ks[ki]; ++i)
                    if (S.top[ki][r][i].first != F.top[ki][r][i].first || memcmp(&S.top[ki][r][i].second, &F.top[ki][r][i].second, 4)) ++b;
                bad += b; badrows += b != 0;
            }
        }
        const bool g_ok = S.greedy == F.greedy;
        const bool s1_ok = S.samp1 == F.samp1, s2_ok = S.samp2 == F.samp2;
        printf("screen K=%d: %zu rows in %.1f s; candidates per row mean %.0f, p50 %d, p90 %d, p99 %d, max %d; top-k (k <= K) entries differing %ld (rows %ld); "
               "greedy %s; sampler top-p 0.95 %s; sampler top-k 40 %s\n", K, S.ncand.size(), S.sec, mean, nc[nc.size() / 2], nc[nc.size() * 9 / 10],
               nc[nc.size() * 99 / 100], nc.back(), bad, badrows, g_ok ? "identical" : "DIFFERS", K >= 1024 ? (s1_ok ? "identical" : "DIFFERS") : "(n/a)",
               K >= 40 ? (s2_ok ? "identical" : "DIFFERS") : "(n/a)");
        fails += bad != 0 || !g_ok || (K >= 1024 && !s1_ok) || (K >= 40 && !s2_ok);
        fflush(stdout);
    }
    printf("hscheck: %s\n", fails ? "FAILED" : "passed");
    FILE* f = fopen("/proc/self/status", "r"); char line[256];
    while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "VmHWM", 5)) printf("%s", line);
    if (f) fclose(f);
    return fails != 0;
}

}  // namespace g4

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g4pf {vs|chunks|run|bench} [options] (see tools/g4/g4pf.cu)\n"); return 1; }
    const std::string c = argv[1];
    g4::Args a(argc, argv, 2);
    g4::pf4::allow_deep() = true;   // the tests and benches exercise the selection path
    if (c == "unit") return g4::cmd_unit(a);
    if (c == "vs") return g4::cmd_vs(a);
    if (c == "chunks") return g4::cmd_chunks(a);
    if (c == "run") return g4::cmd_pfrun(a);
    if (c == "bench") return g4::cmd_pfbench(a);
    if (c == "gdnab") return g4::cmd_gdnab(a);
    if (c == "study") return g4::cmd_study(a);
    if (c == "dreg") return g4::cmd_dreg(a);
    if (c == "hscheck") return g4::cmd_hscheck(a);
    if (c == "score") return g4::cmd_score(a);
    if (c == "tok") return g4::cmd_tok(a);
    fprintf(stderr, "unknown command %s\n", c.c_str());
    return 1;
}
