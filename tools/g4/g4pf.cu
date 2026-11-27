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
#define main g4_cli_main
#include "../../engine/gigachat4/g4.cu"
#undef main
#include "../../engine/gigachat4/g4_prefill.cuh"

#include <cmath>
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
static double prefill_prompt(Engine& e, const std::vector<int>& toks, int n, int chunk, std::vector<float>* lall, bool want_last = true) {
    int* d_toks = nullptr;
    CK(cudaMalloc(&d_toks, (size_t) n * 4));
    CK(cudaMemcpy(d_toks, toks.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
    float* d_l = nullptr;
    if (lall) {
        lall->assign((size_t) n * VOCAB, 0.f);
        CK(cudaMalloc(&d_l, (size_t) std::min(chunk, n) * VOCAB * 4));
        pf4::dbg().logits_all = d_l;
    }
    CK(cudaStreamSynchronize(e.st));
    auto t0 = std::chrono::steady_clock::now();
    for (int c0 = 0; c0 < n; c0 += chunk) {
        const int len = std::min(chunk, n - c0);
        g4_prefill(e, d_toks + c0, len, want_last && c0 + len == n, e.st);
        if (lall) CK(cudaMemcpyAsync(lall->data() + (size_t) c0 * VOCAB, d_l, (size_t) len * VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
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
    std::vector<int> sizes;
    { std::stringstream ss(a.str("sizes", "2048")); std::string x; while (std::getline(ss, x, ',')) sizes.push_back(atoi(x.c_str())); }
    const bool lall = a.has("lall");
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", std::max(4096, n + 8)));
    if (a.has("force")) load_forced(e, a.str("force"), n);
    std::vector<Snap> snaps;
    std::vector<std::vector<float>> L(sizes.size());
    for (size_t k = 0; k < sizes.size(); ++k) {
        e.reset();
        const double dt = prefill_prompt(e, toks, n, sizes[k], lall ? &L[k] : nullptr);
        snaps.push_back(snapshot(e, n));
        printf("chunks of %d: %.3f s\n", sizes[k], dt);
        if (k > 0) {
            char w[96]; snprintf(w, sizeof w, "chunks %d vs %d", sizes[k], sizes[0]);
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
    if (a.has("logits")) { CK(cudaMalloc(&d_l, (size_t) std::min(chunk, n) * VOCAB * 4)); pf4::dbg().logits_all = d_l; L.assign((size_t) n * VOCAB, 0.f); }
    for (int c0 = 0; c0 < n; c0 += chunk) {
        const int len = std::min(chunk, n - c0);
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

}  // namespace g4

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g4pf {vs|chunks|run|bench} [options] (see tools/g4/g4pf.cu)\n"); return 1; }
    const std::string c = argv[1];
    g4::Args a(argc, argv, 2);
    g4::pf4::allow_deep() = true;   // the tests and benches exercise the selection path
    if (c == "vs") return g4::cmd_vs(a);
    if (c == "chunks") return g4::cmd_chunks(a);
    if (c == "run") return g4::cmd_pfrun(a);
    if (c == "bench") return g4::cmd_pfbench(a);
    if (c == "gdnab") return g4::cmd_gdnab(a);
    if (c == "tok") return g4::cmd_tok(a);
    fprintf(stderr, "unknown command %s\n", c.c_str());
    return 1;
}
