// mbench.cpp — one-load, multi-mode depth benchmark for Muse + DFlash2.
//   mbench <model.gguf> <dflash.gguf> <tokens.i32> <ctx> <gen> <drafts> [start_pos]
// Prefills the prompt once, snapshots KV/feature/drafter/state, then runs four modes:
// plain greedy, spec greedy, plain T=1, spec T=1 and prints timings/stats + greedy equality.
#include "../../engine/muse/muse_engine.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

using namespace muse;

static double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}
static std::vector<int> read_i32(const char* p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot read %s\n", p); exit(1); }
    f.seekg(0, std::ios::end); size_t n = (size_t) f.tellg() / 4; f.seekg(0);
    std::vector<int> v(n); f.read((char*) v.data(), n * 4); return v;
}
static float dist_at(const HostDist& D, int t, double* out = nullptr) {
    for (size_t i = 0; i < D.id.size(); ++i)
        if (D.id[i] == t) { if (out) *out = D.p[i]; return (float) D.p[i]; }
    if (out) *out = 0.0;
    return 0.f;
}
static int accept_round(const std::vector<HostDist>& P, int k, const std::vector<int>& d,
                        const std::vector<HostDist>& q, std::mt19937_64& rng, int& next_tok) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<double> w;
    for (int a = 0; a <= k; ++a) {
        if (a == k) { next_tok = draw_dist(P[a], rng); return k; }
        double pv = 0.0, qv = 0.0;
        dist_at(P[a], d[a], &pv); dist_at(q[a], d[a], &qv);
        if (qv > 0.0 && uni(rng) * qv < pv) continue;
        w.assign(P[a].id.size(), 0.0);
        double ws = 0.0;
        for (size_t i = 0; i < P[a].id.size(); ++i) {
            const double pq = dist_at(q[a], P[a].id[i]);
            w[i] = std::max(0.0, P[a].p[i] - pq);
            ws += w[i];
        }
        if (ws <= 0.0) next_tok = draw_dist(P[a], rng);
        else { std::discrete_distribution<int> dd(w.begin(), w.end()); next_tok = P[a].id[dd(rng)]; }
        return a;
    }
    return 0;
}
static int selector_walk(const int* cand, const float* scores, int anchor, int kmax, bool sampled, float temp,
                         std::mt19937_64& rng, std::vector<int>& drafts, std::vector<HostDist>& qd) {
    drafts.clear(); qd.clear();
    int pred_idx = 0;
    for (int i = 0; i < kmax; ++i) {
        const int* cnd = cand + i * DF_TOPK;
        const float* sc = scores + (i * DF_TOPK + pred_idx) * DF_TOPK;
        int c = 0; float best = sc[0];
        for (int j = 1; j < DF_TOPK; ++j) if (sc[j] > best) { best = sc[j]; c = j; }
        if (!sampled) { drafts.push_back(cnd[c]); pred_idx = c; }
        else {
            double mx = sc[0];
            for (int j = 1; j < DF_TOPK; ++j) mx = std::max(mx, (double) sc[j]);
            double p[DF_TOPK], sum = 0.0;
            for (int j = 0; j < DF_TOPK; ++j) { p[j] = exp(((double) sc[j] - mx) / temp); sum += p[j]; }
            for (int j = 0; j < DF_TOPK; ++j) p[j] /= sum;
            int ord[DF_TOPK];
            for (int j = 0; j < DF_TOPK; ++j) ord[j] = j;
            std::sort(ord, ord + DF_TOPK, [&](int a, int b) { return cnd[a] < cnd[b]; });
            std::uniform_real_distribution<double> uni(0.0, 1.0);
            double u = uni(rng);
            int pick = ord[DF_TOPK - 1];
            for (int j = 0; j < DF_TOPK; ++j) { u -= p[ord[j]]; if (u < 0.0) { pick = ord[j]; break; } }
            HostDist Q;
            for (int j = 0; j < DF_TOPK; ++j) { Q.id.push_back(cnd[j]); Q.p.push_back(p[j]); }
            qd.push_back(Q);
            drafts.push_back(cnd[pick]); pred_idx = pick;
        }
    }
    return (int) drafts.size();
}

struct ModeRes {
    double t_dec = 0; int emitted = 0;
    long rounds = 0, drafted = 0, accepted = 0, kept = 0, plain_steps = 0;
    std::vector<int> toks;
    uint64_t hash = 1469598103934665603ull;
};

static ModeRes run_mode(Engine& e, int pos0, int gen, int drafts_max, int ctx_cap, bool use_spec, bool sampled,
                        const SamplerCfg& sc, uint64_t seed) {
    ModeRes R;
    e.snapshot_load();
    std::mt19937_64 rng(seed);
    int pos = pos0;
    int tok = 0;
    if (!sampled) {
        launch_argmax_rows(e.logits, VOCAB, 1, e.d_argmax, e.st);
        CK(cudaMemcpyAsync(e.h_args, e.d_argmax, 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        tok = e.h_args[0];
    } else {
        launch_topk_rows(e.logits, VOCAB, 1, sc.top_k, e.topk_ids, e.topk_vals, 1, e.st);
        std::vector<int> ids(sc.top_k); std::vector<float> vals(sc.top_k);
        CK(cudaMemcpyAsync(ids.data(), e.topk_ids, sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(vals.data(), e.topk_vals, sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        HostDist D; make_dist(sc, ids.data(), vals.data(), sc.top_k, D);
        tok = draw_dist(D, rng);
    }
    const double t0 = now_s();
    int emitted = 0;
    auto emit_tok = [&](int t) {
        R.toks.push_back(t);
        R.hash ^= (uint64_t) t; R.hash *= 1099511628211ull;
        ++emitted;
        if (emitted >= gen) return true;
        return false;
    };
    if (use_spec) {
        std::vector<int> dcand(DF_KMAX * DF_TOPK);
        std::vector<float> dscores((size_t) DF_KMAX * DF_TOPK * DF_TOPK);
        std::vector<HostDist> qd, Pd;
        std::vector<int> ids, toks, drafts;
        std::vector<float> vals;
        while (emitted < gen) {
            if (emit_tok(tok)) break;
            const int kmax = std::min({drafts_max, ctx_cap - 1 - pos, gen - emitted});
            if (kmax <= 0) {
                int tv[1] = {tok};
                e.launch_target(1, pos, tv);
                if (!sampled) {
                    CK(cudaMemcpyAsync(e.h_args, e.d_argmax, 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    int nt = e.h_args[0];
                    e.commit_kv(pos, 1); e.inject_draft(pos, 1); pos += 1; ++R.plain_steps; tok = nt;
                } else {
                    launch_topk_rows(e.logits, VOCAB, 1, sc.top_k, e.topk_ids, e.topk_vals, 1, e.st);
                    ids.resize(sc.top_k); vals.resize(sc.top_k);
                    CK(cudaMemcpyAsync(ids.data(), e.topk_ids, sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaMemcpyAsync(vals.data(), e.topk_vals, sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    HostDist D; make_dist(sc, ids.data(), vals.data(), sc.top_k, D);
                    int nt = draw_dist(D, rng);
                    e.commit_kv(pos, 1); e.inject_draft(pos, 1); pos += 1; ++R.plain_steps; tok = nt;
                }
                continue;
            }
            e.launch_draft(tok, pos, dcand.data(), dscores.data());
            drafts.clear(); qd.clear();
            selector_walk(dcand.data(), dscores.data(), tok, kmax, sampled, sc.temp, rng, drafts, qd);
            toks.clear(); toks.push_back(tok);
            for (int i = 0; i < kmax; ++i) toks.push_back(drafts[i]);
            const int RR = kmax + 1;
            e.launch_target(RR, pos, toks.data());
            int a = 0, next_tok = -1;
            if (!sampled) {
                CK(cudaMemcpyAsync(e.h_args, e.d_argmax, RR * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                while (a < kmax && e.h_args[a] == drafts[a]) ++a;
                next_tok = e.h_args[a];
            } else {
                launch_topk_rows(e.logits, VOCAB, RR, sc.top_k, e.topk_ids, e.topk_vals, 1, e.st);
                ids.resize((size_t) RR * sc.top_k); vals.resize((size_t) RR * sc.top_k);
                CK(cudaMemcpyAsync(ids.data(), e.topk_ids, (size_t) RR * sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaMemcpyAsync(vals.data(), e.topk_vals, (size_t) RR * sc.top_k * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                Pd.resize(RR);
                for (int r = 0; r < RR; ++r) make_dist(sc, ids.data() + r * sc.top_k, vals.data() + r * sc.top_k, sc.top_k, Pd[r]);
                a = accept_round(Pd, kmax, drafts, qd, rng, next_tok);
            }
            const int kept = 1 + a;
            ++R.rounds; R.drafted += kmax; R.accepted += a; R.kept += kept;
            bool done = false;
            for (int j = 0; j < a; ++j) { if (emit_tok(drafts[j])) { done = true; break; } }
            if (done) break;
            e.commit_kv(pos, kept);
            e.inject_draft(pos, kept);
            pos += kept; tok = next_tok;
        }
    } else {
        while (emitted < gen) {
            if (emit_tok(tok)) break;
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
            pos += 1; ++R.plain_steps; tok = nt;
        }
    }
    R.t_dec = now_s() - t0;
    R.emitted = emitted;
    return R;
}

int main(int argc, char** argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s model.gguf dflash.gguf tokens.i32 ctx gen drafts [start_pos]\n", argv[0]);
        return 1;
    }
    const char* model = argv[1];
    const char* dflash = argv[2];
    std::vector<int> prompt = read_i32(argv[3]);
    const int ctx_cap = atoi(argv[4]);
    const int gen = atoi(argv[5]);
    const int drafts_max = atoi(argv[6]);
    int start_pos = argc > 7 ? atoi(argv[7]) : (int) prompt.size();
    Engine e;
    const double t_load0 = now_s();
    e.init(ctx_cap, true, model, dflash);
    const double t_load = now_s() - t_load0;
    {
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        long vmhwm = 0, vmav = 0;
        FILE* mf = fopen("/proc/self/status", "r");
        if (mf) { char line[256]; while (fgets(line, sizeof line, mf)) if (!strncmp(line, "VmHWM:", 6)) vmhwm = atol(line + 6); fclose(mf); }
        mf = fopen("/proc/meminfo", "r");
        if (mf) { char line[256]; while (fgets(line, sizeof line, mf)) if (!strncmp(line, "MemAvailable:", 13)) vmav = atol(line + 13); fclose(mf); }
        fprintf(stderr, "mbench: load %.2f s arena %.3f GiB device used %.3f/%.3f GiB VmHWM %.1f MB MemAvailable %.1f MB\n",
                t_load, (e.wbytes + e.dwbytes) / (double)(1ull << 30), (tot - fr) / (double)(1ull << 30),
                tot / (double)(1ull << 30), vmhwm / 1024.0, vmav / 1024.0);
    }
    const double t_pf0 = now_s();
    e.prefill(prompt.data(), (int) prompt.size(), 0);
    const double t_pf = now_s() - t_pf0;
    fprintf(stderr, "mbench: prefill %zu tok in %.1f ms = %.2f tok/s\n", prompt.size(), t_pf * 1000.0, prompt.size() / t_pf);
    e.snapshot_save();
    int pos0 = start_pos;
    if (pos0 > (int) prompt.size()) fprintf(stderr, "mbench: synthetic start_pos %d\n", pos0);
    SamplerCfg sc; sc.temp = 1.f; sc.top_k = 20; sc.top_p = 0.95f; sc.seed = 11;
    const char* names[4] = {"plain_greedy", "spec_greedy", "plain_T1", "spec_T1"};
    ModeRes res[4];
    for (int m = 0; m < 4; ++m) {
        const bool sp = (m == 1 || m == 3), samp = (m >= 2);
        const double tr0 = now_s();
        res[m] = run_mode(e, pos0, gen, drafts_max, ctx_cap, sp, samp, sc, 11);
        const double tr = now_s() - tr0;
        printf("MODE %s tok=%d time_ms=%.1f tok_s=%.2f rounds=%ld drafted=%ld accepted=%ld kept=%ld tokens_round=%.2f accept=%.3f plain_steps=%ld hash=%016llx total_ms=%.1f\n",
               names[m], res[m].emitted, res[m].t_dec * 1000.0, res[m].emitted / res[m].t_dec,
               res[m].rounds, res[m].drafted, res[m].accepted, res[m].kept,
               res[m].rounds ? (double) res[m].kept / res[m].rounds : 0.0,
               res[m].drafted ? (double) res[m].accepted / res[m].drafted : 0.0,
               res[m].plain_steps, (unsigned long long) res[m].hash, tr * 1000.0);
        fflush(stdout);
    }
    bool ident = res[0].toks.size() == res[1].toks.size() &&
                 std::equal(res[0].toks.begin(), res[0].toks.end(), res[1].toks.begin());
    printf("GREEDY_SPEC_EQ_PLAIN %s (%zu/%zu)\n", ident ? "IDENTICAL" : "DIFFERENT",
           res[0].toks.size(), res[1].toks.size());
    return 0;
}
