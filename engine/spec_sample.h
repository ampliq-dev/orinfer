// spec_sample.h — the sampled speculation rule, host side: the plain sampler's target distribution as a sparse list,
// a draw from it, and the accept / reject step of one verify round. Shared by Spec::generate (GigaChat4, Ornith) and
// the unit test engine/spectest.cpp, which checks the emitted-sequence distribution against the exact one.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace specs {

struct SDist { std::vector<int> id; std::vector<double> p; };

// Probabilities (unnormalised) of the plain sampler over its sorted candidates vals[0..K) (descending, ties by
// index): softmax at T, then min_p, then top_p; returns how many candidates are kept. Same arithmetic as
// Sampler::sample, which draws std::discrete_distribution over p[0..keep).
template <class Cfg>
inline int finish_probs(const Cfg& c, const float* vals, int K, std::vector<double>& p) {
    p.resize(K);
    const double m = vals[0];
    for (int i = 0; i < K; ++i) p[i] = std::exp((vals[i] - m) / c.temp);
    int keep = K;
    if (c.min_p > 0.f) { for (int i = 0; i < K; ++i) if (p[i] < c.min_p * p[0]) { keep = std::max(1, i); break; } }
    if (c.top_p < 1.f) {
        double s2 = 0; for (int i = 0; i < keep; ++i) s2 += p[i];
        double cum = 0;
        for (int i = 0; i < keep; ++i) { cum += p[i] / s2; if (cum >= c.top_p) { keep = i + 1; break; } }
    }
    return keep;
}

// penalty of a token generated cnt times; the product is rounded on its own (no fused multiply-add), so the host
// sampler and the GPU candidate step (gpu_sample.cuh) subtract the same float whatever the compiler contracts
template <class Cfg>
inline float pen_of(const Cfg& c, int cnt) { volatile float f = c.frequency * (float) cnt; return c.presence + f; }

// a draw of the plain sampler from its sorted candidates
template <class Cfg>
inline int sample_cands(const Cfg& c, const int* ids, const float* vals, int K, std::mt19937_64& rng) {
    static thread_local std::vector<double> p;
    const int keep = finish_probs(c, vals, K, p);
    std::discrete_distribution<int> d(p.begin(), p.begin() + keep);
    return ids[d(rng)];
}

// candidate count of the plain sampler: top_k, else the 1024 largest
template <class Cfg>
inline int cand_k(const Cfg& c, int n) { return (c.top_k > 0 && c.top_k < n) ? c.top_k : std::min(n, 1024); }

// host candidates: logits after bias and penalties, the K largest sorted (descending, ties by lower index)
template <class Cfg>
inline int host_cands(const Cfg& c, const std::vector<int>& counts, const float* lg0, int n, std::vector<int>& ids, std::vector<float>& vals) {
    static thread_local std::vector<float> lg;
    lg.assign(lg0, lg0 + n);
    for (auto& b : c.bias) if (b.first >= 0 && b.first < n) lg[b.first] += b.second;
    if (c.presence != 0.f || c.frequency != 0.f)
        for (int i = 0; i < n; ++i) if (counts[i]) lg[i] -= pen_of(c, counts[i]);
    const int k = cand_k(c, n);
    static thread_local std::vector<int> idx;
    idx.resize(n);
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); };
    if (k < n) std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), cmp); else std::sort(idx.begin(), idx.end(), cmp);
    ids.assign(idx.begin(), idx.begin() + k);
    vals.resize(k);
    for (int i = 0; i < k; ++i) vals[i] = lg[ids[i]];
    return k;
}

// sparse distribution from sorted candidates
template <class Cfg>
inline void dist_from_cands(const Cfg& c, const int* ids, const float* vals, int K, SDist& D) {
    const int keep = finish_probs(c, vals, K, D.p);
    D.p.resize(keep);
    double s = 0;
    for (int i = 0; i < keep; ++i) s += D.p[i];
    for (int i = 0; i < keep; ++i) D.p[i] /= s;
    D.id.assign(ids, ids + keep);
}

// the target distribution of the plain sampler for logits lg0[0..n)
template <class Cfg>
inline void sampler_dist(const Cfg& c, const std::vector<int>& counts, const float* lg0, int n, SDist& D) {
    static thread_local std::vector<int> ids;
    static thread_local std::vector<float> vals;
    const int K = host_cands(c, counts, lg0, n, ids, vals);
    dist_from_cands(c, ids.data(), vals.data(), K, D);
}

inline double dist_at(const SDist& D, int t) { for (size_t i = 0; i < D.id.size(); ++i) if (D.id[i] == t) return D.p[i]; return 0.0; }
inline int draw(const SDist& D, std::mt19937_64& rng) { std::discrete_distribution<int> dd(D.p.begin(), D.p.end()); return D.id[dd(rng)]; }

// One sampled verify round. Drafts d[0..k) were drawn from q[0..k). target(a, P) fills P with the target distribution
// of verify row a; while it runs, counts holds the accepted drafts d[0..a) (penalties). Draft a is accepted with
// probability min(1, p/q); on the first rejection the token is drawn from the residual max(0, p - q) (normalised);
// if all k are accepted the bonus token is drawn from row k. Returns the number accepted a and the next token nx;
// counts is left as it was on entry (the caller counts emitted tokens itself).
template <class F>
inline int accept_round(int k, const int* d, const SDist* q, F&& target, std::vector<int>& counts, std::mt19937_64& rng, int& nx) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    static thread_local SDist P;
    static thread_local std::vector<double> w;
    int a = 0;
    for (;; ++a) {
        target(a, P);
        if (a == k) { nx = draw(P, rng); break; }
        const double p = dist_at(P, d[a]), qq = dist_at(q[a], d[a]);
        if (uni(rng) * qq < p) { ++counts[d[a]]; continue; }
        w.assign(P.id.size(), 0.0);
        double ws = 0;
        for (size_t i = 0; i < P.id.size(); ++i) { w[i] = std::max(0.0, P.p[i] - dist_at(q[a], P.id[i])); ws += w[i]; }
        if (ws <= 0) nx = draw(P, rng);
        else { std::discrete_distribution<int> dd(w.begin(), w.end()); nx = P.id[dd(rng)]; }
        break;
    }
    for (int i = 0; i < a; ++i) --counts[d[i]];
    return a;
}

}  // namespace specs
