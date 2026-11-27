// spectest.cpp — unit test of the sampled speculation rule (spec_sample.h) against exact probabilities.
// A synthetic target model p(x | last two tokens) and a different draft model q over V tokens; the generation loop
// of Spec::generate (drafts drawn from q with the round-start counts, accept_round against p, plain steps when k = 0,
// k drawn per round from 0..3) emits L tokens; the empirical distribution of the L-token sequence over N runs is
// compared with the exact plain-sampler distribution (chi-square, Wilson-Hilferty p-value, total variation), for
// several sampler settings (temperature, top_k, top_p, min_p, penalties, bias) and a far / near draft model. Two broken rules must fail (power).
//   g++ -O2 -std=c++17 engine/spectest.cpp -o build/spectest && build/spectest [N]
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include "spec_sample.h"

struct Cfg {
    float temp = 1.f; int top_k = 0; float top_p = 1.f, min_p = 0.f, presence = 0.f, frequency = 0.f;
    std::vector<std::pair<int, float>> bias;
};
constexpr int V = 6, L = 3, KMAX = 3;
static std::vector<float> Lp, Lq;   // [V][V][V] logits by (prev2, prev1)
static const float* ctx(const std::vector<float>& T, int p2, int p1) { return &T[((size_t) p2 * V + p1) * V]; }

static void exact(const Cfg& c, std::vector<double>& P) {
    P.assign((size_t) std::pow(V, L), 0.0);
    std::vector<int> cnt(V);
    specs::SDist D;
    for (size_t cell = 0; cell < P.size(); ++cell) {
        std::fill(cnt.begin(), cnt.end(), 0); cnt[0] = 1;
        int p2 = 0, p1 = 0; double pr = 1; size_t r = cell;
        int x[L]; for (int i = L - 1; i >= 0; --i) { x[i] = (int) (r % V); r /= V; }
        for (int i = 0; i < L && pr > 0; ++i) {
            specs::sampler_dist(c, cnt, ctx(Lp, p2, p1), V, D);
            pr *= specs::dist_at(D, x[i]);
            ++cnt[x[i]]; p2 = p1; p1 = x[i];
        }
        P[cell] = pr;
    }
}

// mode 0: the rule as used; 1: verify against a q other than the one drafts were drawn from; 2: verify rows ignore
// the drafts accepted earlier in the round (penalty counts frozen at the round start); 3: plain sampling only
static void run(const Cfg& c, int mode, int N, uint64_t seed, std::vector<double>& H, long& drafted, long& accepted) {
    H.assign((size_t) std::pow(V, L), 0.0);
    std::mt19937_64 rs(seed), rp(seed * 7 + 1), rk(seed * 13 + 5);
    Cfg cw = c; cw.temp = c.temp * 1.4f;
    std::vector<int> cnt(V), cnt0;
    std::vector<specs::SDist> qd(KMAX), qw(KMAX);
    specs::SDist D;
    drafted = accepted = 0;
    for (int n = 0; n < N; ++n) {
        std::fill(cnt.begin(), cnt.end(), 0); cnt[0] = 1;
        int out[L + KMAX + 1], m = 0, p2 = 0, y = 0;
        while (m < L) {
            int k = mode == 3 ? 0 : (int) (rk() % (KMAX + 1));
            k = std::min(k, L - m - 1);
            if (k <= 0) {
                specs::sampler_dist(c, cnt, ctx(Lp, p2, y), V, D);
                const int nx = specs::draw(D, rp);
                out[m++] = nx; ++cnt[nx]; p2 = y; y = nx;
                continue;
            }
            int d[KMAX];
            int a2 = p2, a1 = y;
            for (int i = 0; i < k; ++i) {
                specs::sampler_dist(c, cnt, ctx(Lq, a2, a1), V, qd[i]);
                d[i] = specs::draw(qd[i], rs);
                if (mode == 1) specs::sampler_dist(cw, cnt, ctx(Lq, a2, a1), V, qw[i]);
                a2 = a1; a1 = d[i];
            }
            cnt0 = cnt;
            int nx = -1;
            const int a = specs::accept_round(k, d, mode == 1 ? qw.data() : qd.data(), [&](int r, specs::SDist& P) {
                const int t1 = r == 0 ? y : d[r - 1], t2 = r == 0 ? p2 : (r == 1 ? y : d[r - 2]);
                specs::sampler_dist(c, mode == 2 ? cnt0 : cnt, ctx(Lp, t2, t1), V, P);
            }, cnt, rs, nx);
            drafted += k; accepted += a;
            for (int i = 0; i <= a; ++i) { const int t = i < a ? d[i] : nx; out[m++] = t; ++cnt[t]; p2 = y; y = t; }
        }
        size_t cell = 0;
        for (int i = 0; i < L; ++i) cell = cell * V + out[i];
        H[cell] += 1;
    }
}

struct Res { double x2, df, pval, tv; };
static Res compare(const std::vector<double>& H, const std::vector<double>& P, int N) {
    double x2 = 0, rest_o = 0, rest_e = 0, tv = 0; int cells = 0;
    for (size_t i = 0; i < P.size(); ++i) {
        const double e = P[i] * N;
        tv += std::fabs(H[i] / N - P[i]);
        if (e >= 5) { x2 += (H[i] - e) * (H[i] - e) / e; ++cells; } else { rest_o += H[i]; rest_e += e; }
    }
    if (rest_e >= 5) { x2 += (rest_o - rest_e) * (rest_o - rest_e) / rest_e; ++cells; }
    else if (rest_o > 0 && rest_e == 0) x2 += 1e9;   // a sequence of probability 0 was emitted
    const double df = std::max(1, cells - 1);
    const double z = (std::cbrt(x2 / df) - (1 - 2 / (9 * df))) / std::sqrt(2 / (9 * df));
    return {x2, df, 0.5 * std::erfc(z / std::sqrt(2.0)), tv / 2};
}

int main(int argc, char** argv) {
    const int N = argc > 1 ? atoi(argv[1]) : 400000;
    std::mt19937_64 g(12345);
    std::normal_distribution<float> nd(0.f, 1.f);
    Lp.resize((size_t) V * V * V); Lq.resize(Lp.size());
    for (size_t i = 0; i < Lp.size(); ++i) Lp[i] = 1.5f * nd(g);
    std::vector<std::pair<std::string, Cfg>> cfgs;
    { Cfg c; cfgs.push_back({"T=1", c}); }
    { Cfg c; c.temp = 0.5f; cfgs.push_back({"T=0.5", c}); }
    { Cfg c; c.top_p = 0.8f; c.min_p = 0.05f; cfgs.push_back({"T=1 top_p=0.8 min_p=0.05", c}); }
    { Cfg c; c.temp = 0.5f; c.top_k = 3; cfgs.push_back({"T=0.5 top_k=3", c}); }
    { Cfg c; c.presence = 0.6f; c.frequency = 0.4f; c.bias = {{2, 1.5f}}; cfgs.push_back({"T=1 presence=0.6 frequency=0.4 bias", c}); }
    { Cfg c; c.temp = 0.7f; c.top_p = 0.9f; c.presence = 0.8f; cfgs.push_back({"T=0.7 top_p=0.9 presence=0.8", c}); }
    const double ALPHA = 1e-3;
    int fails = 0;
    printf("V=%d L=%d N=%d per run; pass: chi-square p > %.0e (rule, plain); broken rules must give p < %.0e\n", V, L, N, ALPHA, ALPHA);
    for (int far = 1; far >= 0; --far) {
    // far: a poor draft (noise 1.2, misses and over-weights tokens; ~20 % accepted); near: noise 0.25 (~80 %)
    for (size_t i = 0; i < Lp.size(); ++i) {
        Lq[i] = Lp[i] + (far ? 1.2f : 0.25f) * nd(g);
        if (far && g() % 7 == 0) Lq[i] -= 30.f;
        if (far && g() % 9 == 0) Lq[i] += 3.f;
    }
    printf("-- %s draft\n", far ? "far" : "near");
    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        std::vector<double> P, H;
        exact(cfgs[ci].second, P);
        for (int mode : {0, 3, 1, 2}) {
            long dr, ac;
            run(cfgs[ci].second, mode, N, 1000 + far * 100 + ci * 10 + mode, H, dr, ac);
            const Res r = compare(H, P, N);
            const bool want_pass = mode == 0 || mode == 3;
            const bool pen = cfgs[ci].second.presence != 0.f || cfgs[ci].second.frequency != 0.f;
            if (mode == 2 && !pen) continue;   // counts matter only with penalties
            const bool ok = want_pass ? r.pval > ALPHA : r.pval < ALPHA;
            if (!ok) ++fails;
            static const char* mn[] = {"rule", "wrong-q", "frozen-counts", "plain"};
            printf("%-38s %-13s chi2 %9.1f df %3.0f p %.3g TV %.4f accept %.3f (%ld drafts)  %s\n", cfgs[ci].first.c_str(), mn[mode],
                   r.x2, r.df, r.pval, r.tv, dr ? (double) ac / dr : 0.0, dr, ok ? "ok" : "FAIL");
        }
    }
    }
    printf("%s (%d failures)\n", fails ? "FAILED" : "PASSED", fails);
    return fails ? 1 : 0;
}
