// muse.cu — CLI for Muse Glimmer 1.5 30B (text) + DFlash2 speculative decoding.
#include "muse_engine.h"
#include "../tok/tok.h"
#include <chrono>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>

using namespace muse;

static double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct Args {
    std::map<std::string, std::string> v;
    std::set<std::string> f;
    bool has(const std::string& k) const { return v.count(k) || f.count(k); }
    std::string str(const std::string& k, const std::string& d = "") const {
        auto it = v.find(k); return it == v.end() ? d : it->second;
    }
    int num(const std::string& k, int d = 0) const {
        auto it = v.find(k); return it == v.end() ? d : atoi(it->second.c_str());
    }
    float flt(const std::string& k, float d = 0.f) const {
        auto it = v.find(k); return it == v.end() ? d : (float) atof(it->second.c_str());
    }
};
static Args parse_args(int argc, char** argv, int start) {
    Args a;
    for (int i = start; i < argc; ++i) {
        std::string s = argv[i];
        if (s.size() == 2 && s[0] == '-' && s[1] != '-') s = "-" + s;
        if (s.size() > 2 && s[0] == '-' && s[1] == '-') {
            auto eq = s.find('=');
            if (eq != std::string::npos) { a.v[s.substr(0, eq)] = s.substr(eq + 1); continue; }
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                std::string nx = argv[i + 1];
                // flags that never take a value
                if (s == "--bench" || s == "--smpcheck" || s == "--no-spec" || s == "--print-ids" ||
                    s == "--ignore-eog" || s == "--print-text" || s == "--no-bos" || s == "--help") {
                    a.f.insert(s);
                } else {
                    a.v[s] = nx; ++i;
                }
            } else {
                a.f.insert(s);
            }
        }
    }
    return a;
}

static std::vector<int> read_i32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    f.seekg(0, std::ios::end);
    const size_t n = (size_t) f.tellg() / 4;
    f.seekg(0, std::ios::beg);
    std::vector<int> v(n);
    f.read((char*) v.data(), n * 4);
    return v;
}
static void write_i32(const std::string& path, const std::vector<int>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char*) v.data(), v.size() * 4);
}
static void write_f32(const std::string& path, const float* p, size_t n) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char*) p, n * 4);
}

// Draw one of top-K candidates from the target logits row (mutates logits row).
static float dist_at(const HostDist& D, int t, double* out = nullptr) {
    for (size_t i = 0; i < D.id.size(); ++i) {
        if (D.id[i] == t) { if (out) *out = D.p[i]; return (float) D.p[i]; }
    }
    if (out) *out = 0.0;
    return 0.f;
}

// exact rejection sampling step: target distributions P[0..R-1] and draft q[0..k-1] / drafts d[0..k-1]
static int accept_round(const std::vector<HostDist>& P, int k, const std::vector<int>& d,
                        const std::vector<HostDist>& q, std::mt19937_64& rng, int& next_tok) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<double> w;
    for (int a = 0; a <= k; ++a) {
        if (a == k) { next_tok = draw_dist(P[a], rng); return k; }
        double pv = 0.0, qv = 0.0;
        dist_at(P[a], d[a], &pv);
        dist_at(q[a], d[a], &qv);
        if (qv <= 0.0) {
            // impossible draft token: reject
        } else if (uni(rng) * qv < pv) {
            continue;
        }
        w.assign(P[a].id.size(), 0.0);
        double ws = 0.0;
        for (size_t i = 0; i < P[a].id.size(); ++i) {
            const double pq = dist_at(q[a], P[a].id[i]);
            w[i] = std::max(0.0, P[a].p[i] - pq);
            ws += w[i];
        }
        if (ws <= 0.0) {
            next_tok = draw_dist(P[a], rng);
        } else {
            std::discrete_distribution<int> dd(w.begin(), w.end());
            next_tok = P[a].id[dd(rng)];
        }
        return a;
    }
    return 0;
}

// draft proposal walk over selector lattice
static int selector_walk(const int* cand, const float* scores, int anchor, int kmax, bool sampled, float temp,
                         std::mt19937_64& rng, std::vector<int>& drafts, std::vector<HostDist>& qd) {
    drafts.clear(); qd.clear();
    int pred_idx = 0;
    for (int i = 0; i < kmax; ++i) {
        const int* cnd = cand + i * DF_TOPK;
        const float* sc = scores + (i * DF_TOPK + pred_idx) * DF_TOPK;
        int c = 0;
        float best = sc[0];
        for (int j = 1; j < DF_TOPK; ++j) if (sc[j] > best) { best = sc[j]; c = j; }
        if (!sampled) {
            drafts.push_back(cnd[c]);
            pred_idx = c;
        } else {
            double mx = sc[0];
            for (int j = 1; j < DF_TOPK; ++j) mx = std::max(mx, (double) sc[j]);
            double p[DF_TOPK], sum = 0.0;
            for (int j = 0; j < DF_TOPK; ++j) { p[j] = exp(((double) sc[j] - mx) / temp); sum += p[j]; }
            for (int j = 0; j < DF_TOPK; ++j) p[j] /= sum;
            // deterministic by token id
            int ord[DF_TOPK];
            for (int j = 0; j < DF_TOPK; ++j) ord[j] = j;
            std::sort(ord, ord + DF_TOPK, [&](int a, int b) { return cnd[a] < cnd[b]; });
            std::uniform_real_distribution<double> uni(0.0, 1.0);
            double u = uni(rng);
            int pick = ord[DF_TOPK - 1];
            for (int j = 0; j < DF_TOPK; ++j) {
                u -= p[ord[j]];
                if (u < 0.0) { pick = ord[j]; break; }
            }
            HostDist Q;
            for (int j = 0; j < DF_TOPK; ++j) { Q.id.push_back(cnd[j]); Q.p.push_back(p[j]); }
            qd.push_back(Q);
            drafts.push_back(cnd[pick]);
            pred_idx = pick;
        }
    }
    return (int) drafts.size();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: muse gen --model M [--dflash D] (--tokens FILE | --prompt TEXT) [-n N] [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--drafts K] [--no-spec] [--dump-logits F] [--print-ids] [--bench] [--ignore-eog]\n");
        return 1;
    }
    int argi = 1;
    std::string mode = "gen";
    if (argv[1][0] != '-') { mode = argv[1]; argi = 2; }
    Args a = parse_args(argc, argv, argi);
    if (mode == "help" || a.has("--help")) { printf("see usage in source\n"); return 0; }
    const std::string model_path = a.str("--model");
    if (model_path.empty()) { fprintf(stderr, "--model required\n"); return 1; }
    const bool no_spec = a.has("--no-spec");
    const std::string dflash_path = a.str("--dflash");
    const bool spec = !no_spec && !dflash_path.empty();
    const int ctx_cap = a.num("--ctx", 131072);
    const int max_new = a.num("--n", a.num("--gen", 32));
    SamplerCfg sc;
    sc.temp = a.flt("--temp", 0.f);
    sc.top_k = a.num("--top-k", 20);
    sc.top_p = a.flt("--top-p", 0.95f);
    sc.seed = (uint64_t) strtoull(a.str("--seed", "11").c_str(), nullptr, 10);
    if (sc.top_k < 1) sc.top_k = 1;
    if (sc.top_k > 64) sc.top_k = 64;
    const int drafts_max = std::min(15, std::max(0, a.num("--drafts", 15)));
    const bool ignore_eog = a.has("--ignore-eog");
    const bool bench = a.has("--bench") || mode == "bench";
    const bool smpcheck = a.has("--smpcheck") || mode == "smpcheck";

    if (mode == "egpu-worker") {
        const std::string role = a.str("--egpu-role");
        const std::string socket_path = a.str("--egpu-socket");
        const int split = a.num("--egpu-split", 28);
        if ((role != "prefix" && role != "suffix") || socket_path.empty()) {
            fprintf(stderr, "muse egpu-worker needs --egpu-role prefix|suffix --egpu-socket PATH --egpu-split K --ctx N --model M\n");
            return 1;
        }
        if (split < 1 || split >= NL) { fprintf(stderr, "bad --egpu-split %d\n", split); return 1; }
        Engine w;
        w.first_layer = role == "prefix" ? 0 : split;
        w.last_layer = role == "prefix" ? split : NL;
        w.external_x = role == "suffix";
        w.skip_head = role == "prefix";
        w.init(ctx_cap, false, model_path.c_str(), nullptr);
        return run_egpu_worker(w, role.c_str(), socket_path.c_str());
    }

    // tokenizer
    std::unique_ptr<otok::Tokenizer> toker;
    if (!a.str("--tokens").empty() || a.str("--prompt").empty() || a.has("--print-text") || a.has("--ignore-eog") || true) {
        std::string err;
        toker = otok::Tokenizer::load(model_path, &err);
        if (!toker) { fprintf(stderr, "tokenizer load failed: %s\n", err.c_str()); return 1; }
    }

    std::vector<int> prompt;
    if (!a.str("--tokens").empty()) {
        prompt = read_i32(a.str("--tokens"));
    } else {
        const std::string text = a.str("--prompt");
        prompt = toker->tokenize(text, !a.has("--no-bos"), true);
    }
    if (prompt.empty()) { fprintf(stderr, "empty prompt\n"); return 1; }
    if (mode == "tokenize") {
        for (size_t i = 0; i < prompt.size(); ++i) printf("%s%d", i ? " " : "", prompt[i]);
        printf("\n");
        return 0;
    }

    Engine e;
    const double t_load0 = now_s();
    e.init(ctx_cap, spec, model_path.c_str(), spec ? dflash_path.c_str() : nullptr);
    const double t_load = now_s() - t_load0;
    {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        long vmhwm = 0, vmav = 0;
        FILE* mf = fopen("/proc/self/status", "r");
        if (mf) { char line[256]; while (fgets(line, sizeof line, mf)) { if (!strncmp(line, "VmHWM:", 6)) vmhwm = atol(line + 6); } fclose(mf); }
        mf = fopen("/proc/meminfo", "r");
        if (mf) { char line[256]; while (fgets(line, sizeof line, mf)) { if (!strncmp(line, "MemAvailable:", 13)) vmav = atol(line + 13); } fclose(mf); }
        fprintf(stderr, "muse: load %.2f s, ctx %d, spec %s, arena %.3f GiB, device used %.3f/%.3f GiB, VmHWM %.1f MB, MemAvailable %.1f MB\n",
                t_load, ctx_cap, spec ? "on" : "off", (e.wbytes + e.dwbytes) / (double)(1ull << 30),
                (tot - fr) / (double)(1ull << 30), tot / (double)(1ull << 30), vmhwm / 1024.0, vmav / 1024.0);
    }

    if ((int) prompt.size() + max_new + 32 > ctx_cap) {
        fprintf(stderr, "prompt %zu + gen %d exceeds ctx %d\n", prompt.size(), max_new, ctx_cap);
        return 1;
    }

    std::mt19937_64 rng(sc.seed);
    const bool sampled = sc.temp > 0.f;

    // prefill
    const double t_pf0 = now_s();
    e.prefill(prompt.data(), (int) prompt.size(), 0);
    const double t_pf = now_s() - t_pf0;
    fprintf(stderr, "prefill: %zu tok in %.1f ms = %.2f tok/s\n", prompt.size(), t_pf * 1000.0, prompt.size() / t_pf);

    // dump last-row logits before any mutation
    if (!a.str("--dump-logits").empty()) {
        std::vector<float> L(VOCAB);
        CK(cudaMemcpy(L.data(), e.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        write_f32(a.str("--dump-logits"), L.data(), L.size());
    }

    auto get_first = [&]() -> int {
        if (!sampled) {
            launch_argmax_rows(e.logits, VOCAB, 1, e.d_argmax, e.st);
            CK(cudaMemcpyAsync(e.h_args, e.d_argmax, 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            return e.h_args[0];
        } else {
            if (sc.top_k > 1) {
                launch_topk_rows(e.logits, VOCAB, 1, sc.top_k, e.topk_ids, e.topk_vals, 1, e.st);
                std::vector<int> ids(sc.top_k); std::vector<float> vals(sc.top_k);
                CK(cudaMemcpyAsync(ids.data(), e.topk_ids, sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaMemcpyAsync(vals.data(), e.topk_vals, sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                HostDist D; make_dist(sc, ids.data(), vals.data(), sc.top_k, D);
                return draw_dist(D, rng);
            } else {
                launch_argmax_rows(e.logits, VOCAB, 1, e.d_argmax, e.st);
                CK(cudaMemcpyAsync(e.h_args, e.d_argmax, 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                return e.h_args[0];
            }
        }
    };

    int tok = get_first();
    const double t_first = now_s();
    if (bench) fprintf(stderr, "prefill+first: %.1f ms\n", (t_first - t_pf0) * 1000.0);

    if (smpcheck) {
        if (!(sc.temp > 0.f)) { fprintf(stderr, "smpcheck needs --temp > 0\n"); return 1; }
        if (!spec || !e.has_dflash) { fprintf(stderr, "smpcheck needs --dflash\n"); return 1; }
        const int pos = (int) prompt.size();
        // draft q for the first proposed token (anchor = pending tok at pos)
        std::vector<int> dcand(DF_KMAX * DF_TOPK);
        std::vector<float> dscores((size_t) DF_KMAX * DF_TOPK * DF_TOPK);
        e.launch_draft(tok, pos, dcand.data(), dscores.data());
        std::mt19937_64 srng(sc.seed ^ 0x9e3779b97f4a7c15ull);
        std::vector<int> dr; std::vector<HostDist> qd;
        selector_walk(dcand.data(), dscores.data(), tok, 1, true, sc.temp, srng, dr, qd);
        // target distribution at the same position: plain decode row 0 with tok at pos
        int tv1[1] = {tok};
        e.launch_target(1, pos, tv1);
        CK(cudaStreamSynchronize(e.st));
        launch_topk_rows(e.logits, VOCAB, 1, sc.top_k, e.topk_ids, e.topk_vals, 1, e.st);
        std::vector<int> tids(sc.top_k); std::vector<float> tvals(sc.top_k);
        CK(cudaMemcpy(tids.data(), e.topk_ids, sc.top_k * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tvals.data(), e.topk_vals, sc.top_k * 4, cudaMemcpyDeviceToHost));
        HostDist P0; make_dist(sc, tids.data(), tvals.data(), sc.top_k, P0);
        const HostDist& Q0 = qd[0];
        // sanity: q probabilities sum to 1
        double qsum = 0; for (double v : Q0.p) qsum += v;
        fprintf(stderr, "smpcheck: P0 support %zu, q support %zu (sum %.6f)\n", P0.id.size(), Q0.id.size(), qsum);
        // Monte Carlo of the exact rejection step with accept_round(k=1)
        const long trials = 200000;
        std::vector<double> freq(P0.id.size(), 0.0);
        std::vector<HostDist> Pd(2); Pd[0] = P0; Pd[1] = P0;
        std::discrete_distribution<int> qd_draw(Q0.p.begin(), Q0.p.end());
        for (long it = 0; it < trials; ++it) {
            const int d0 = Q0.id[qd_draw(srng)];
            std::vector<int> d = {d0};
            std::vector<HostDist> q = {Q0};
            int nx = -1;
            const int a = accept_round(Pd, 1, d, q, srng, nx);
            const int out = (a == 1) ? d0 : nx;
            for (size_t i = 0; i < P0.id.size(); ++i) if (P0.id[i] == out) { freq[i] += 1.0 / trials; break; }
        }
        double tv = 0, maxdp = 0;
        for (size_t i = 0; i < P0.id.size(); ++i) {
            const double dd = fabs(freq[i] - P0.p[i]);
            tv += dd; if (dd > maxdp) maxdp = dd;
        }
        tv *= 0.5;
        printf("smpcheck: temp %.2f top-k %d top-p %.3f trials %ld TV %.5f max|dP| %.5f\n",
               sc.temp, sc.top_k, sc.top_p, trials, tv, maxdp);
        return 0;
    }

    std::vector<int> out_tokens;
    long n_rounds = 0, n_drafted = 0, n_accepted = 0, n_kept = 0, n_plain = 0;
    int pos = (int) prompt.size();
    if (a.has("--start-pos")) {
        int sp = a.num("--start-pos", pos);
        if (sp > pos) {
            if (sp + max_new + 32 > ctx_cap) { fprintf(stderr, "--start-pos %d exceeds ctx %d\n", sp, ctx_cap); return 1; }
            fprintf(stderr, "muse: synthetic start pos %d (KV beyond prompt is zeroed; timing only)\n", sp);
            pos = sp;
        }
    }
    bool stop = false;
    const double t_dec0 = now_s();
    int emitted = 0;

    auto emit_tok = [&](int t) {
        out_tokens.push_back(t);
        ++emitted;
    };
    auto should_stop = [&](int t) {
        if (emitted >= max_new) return true;
        if (!ignore_eog && toker->is_eog(t)) return true;
        return false;
    };

    if (spec && e.has_dflash) {
        // Draft buffer host side
        std::vector<int> draft_cand(DF_KMAX * DF_TOPK);
        std::vector<float> draft_scores((size_t) DF_KMAX * DF_TOPK * DF_TOPK);
        std::vector<HostDist> qd, Pd;
        std::vector<int> ids, toks;
        std::vector<float> vals;
        std::vector<int> drafts;
        while (!stop) {
            // emit pending tok
            emit_tok(tok);
            if (should_stop(tok)) break;
            const int kmax = std::min({drafts_max, ctx_cap - 1 - pos, max_new - emitted});
            if (kmax <= 0) {
                // plain fallback
                int tv[1] = {tok};
                e.launch_target(1, pos, tv);
                if (!sampled) {
                    CK(cudaMemcpyAsync(e.h_args, e.d_argmax, 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    int nt = e.h_args[0];
                    e.commit_kv(pos, 1); e.inject_draft(pos, 1);
                    pos += 1; ++n_plain; tok = nt;
                } else {
                    launch_topk_rows(e.logits, VOCAB, 1, sc.top_k, e.topk_ids, e.topk_vals, 1, e.st);
                    ids.resize(sc.top_k); vals.resize(sc.top_k);
                    CK(cudaMemcpyAsync(ids.data(), e.topk_ids, sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaMemcpyAsync(vals.data(), e.topk_vals, sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    HostDist D; make_dist(sc, ids.data(), vals.data(), sc.top_k, D);
                    int nt = draw_dist(D, rng);
                    e.commit_kv(pos, 1); e.inject_draft(pos, 1);
                    pos += 1; ++n_plain; tok = nt;
                }
                continue;
            }
            // draft
            e.launch_draft(tok, pos, draft_cand.data(), draft_scores.data());
            drafts.clear(); qd.clear();
            selector_walk(draft_cand.data(), draft_scores.data(), tok, kmax, sampled, sc.temp, rng, drafts, qd);
            // verify
            toks.clear(); toks.push_back(tok);
            for (int i = 0; i < kmax; ++i) toks.push_back(drafts[i]);
            const int R = kmax + 1;
            e.launch_target(R, pos, toks.data());
            int a = 0, next_tok = -1;
            if (!sampled) {
                CK(cudaMemcpyAsync(e.h_args, e.d_argmax, R * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                while (a < kmax && e.h_args[a] == drafts[a]) ++a;
                next_tok = e.h_args[a];
            } else {
                launch_topk_rows(e.logits, VOCAB, R, sc.top_k, e.topk_ids, e.topk_vals, 1, e.st);
                ids.resize((size_t) R * sc.top_k); vals.resize((size_t) R * sc.top_k);
                CK(cudaMemcpyAsync(ids.data(), e.topk_ids, (size_t) R * sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaMemcpyAsync(vals.data(), e.topk_vals, (size_t) R * sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                Pd.resize(R);
                for (int r = 0; r < R; ++r) make_dist(sc, ids.data() + r * sc.top_k, vals.data() + r * sc.top_k, sc.top_k, Pd[r]);
                a = accept_round(Pd, kmax, drafts, qd, rng, next_tok);
            }
            const int kept = 1 + a;
            ++n_rounds; n_drafted += kmax; n_accepted += a; n_kept += kept;
            // emit accepted drafts
            bool done = false;
            for (int j = 0; j < a; ++j) {
                emit_tok(drafts[j]);
                if (should_stop(drafts[j])) { done = true; break; }
            }
            if (done) break;
            e.commit_kv(pos, kept);
            e.inject_draft(pos, kept);
            pos += kept;
            tok = next_tok;
        }
    } else {
        // plain generation
        while (!stop) {
            emit_tok(tok);
            if (should_stop(tok)) break;
            int tv[1] = {tok};
            e.launch_target(1, pos, tv);
            CK(cudaStreamSynchronize(e.st));
            int nt;
            if (!sampled) {
                CK(cudaMemcpyAsync(e.h_args, e.d_argmax, 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                nt = e.h_args[0];
            } else {
                launch_topk_rows(e.logits, VOCAB, 1, sc.top_k, e.topk_ids, e.topk_vals, 1, e.st);
                std::vector<int> ids(sc.top_k); std::vector<float> vals(sc.top_k);
                CK(cudaMemcpyAsync(ids.data(), e.topk_ids, sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaMemcpyAsync(vals.data(), e.topk_vals, sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                HostDist D; make_dist(sc, ids.data(), vals.data(), sc.top_k, D);
                nt = draw_dist(D, rng);
            }
            e.commit_kv(pos, 1);
            if (spec) e.inject_draft(pos, 1);
            pos += 1; ++n_plain;
            tok = nt;
        }
    }
    const double t_dec = now_s() - t_dec0;
    if (bench) {
        fprintf(stderr, "decode: %d tok in %.1f ms = %.2f tok/s\n", emitted, t_dec * 1000.0, emitted / t_dec);
        if (spec && e.has_dflash)
            fprintf(stderr, "spec: rounds %ld drafted %ld accepted %ld kept %ld tokens/round %.2f acceptance %.3f\n",
                    n_rounds, n_drafted, n_accepted, n_kept, n_rounds ? (double) n_kept / n_rounds : 0.0,
                    n_drafted ? (double) n_accepted / n_drafted : 0.0);
        fprintf(stderr, "stats: plain_steps %ld rounds %ld\n", n_plain, n_rounds);
    }
    if (!a.str("--out-tokens").empty()) write_i32(a.str("--out-tokens"), out_tokens);
    if (a.has("--print-ids")) {
        for (size_t i = 0; i < out_tokens.size(); ++i) printf("%s%d", i ? " " : "", out_tokens[i]);
        printf("\n");
    }
    if (a.has("--print-text") || (!a.has("--print-ids") && a.str("--out-tokens").empty() && !bench)) {
        otok::StreamDecoder dec(*toker);
        std::string s;
        for (int t : out_tokens) s += dec.push(t);
        s += dec.flush();
        printf("%s\n", s.c_str());
    }
    return 0;
}
