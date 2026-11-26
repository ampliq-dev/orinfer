// lookup.h — drafts taken from the context (lookup drafting), host side, no GPU work.
//
// When the model quotes a document, rewrites code with small edits, repeats identifiers or fills structured output,
// the next tokens often already occur earlier in the prompt or in what it has generated. The proposer matches the
// tail of the token sequence (ending with the pending token) against earlier tokens and proposes what followed the
// best earlier occurrence: the longest backward match among the most recent occurrences of the last NG tokens, the
// most recent one on ties. No drafter pass is needed.
//
// Token history: one entry per position, as the engine state (prompt, then every fed token). Negative entries are
// image rows (the server's mm::Seq / kv layout): an n-gram containing one is never indexed or matched, and a
// continuation stops before one, so a lookup draft never contains or crosses an image position.
//
// Acceptance model (deterministic, for the gate): the conditional acceptance of draft j (given drafts < j accepted)
// is the calibrated acceptance of match length m + j - 1 (m = backward match length of the proposal): once j - 1
// drafts are accepted the match is that much longer. Bins LK_BIN, separate tables for greedy and sampled rounds,
// a prior measured on held-out prompts (spec_calib.h, kLookupPrior) entered as pseudo-observations, updated with the
// request's own outcomes, reset per request like the DSpark calibration.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace lk {

constexpr int NG = 3;          // key length (tokens, the pending token included)
constexpr int MAXCAND = 16;    // most recent occurrences of the key examined
constexpr int MCAP = 64;       // backward match length cap
constexpr int NBIN = 10;
constexpr int LK_BIN[NBIN + 1] = {0, 3, 4, 5, 7, 10, 15, 25, 50, 100, 1 << 30};   // match length bins [b_i, b_i+1)
inline int bin_of(int m) { int i = 0; while (i + 1 < NBIN && m >= LK_BIN[i + 1]) ++i; return i; }

struct Lookup {
    std::vector<int> h;                                   // h[p] = token at position p (negative: image row)
    std::unordered_map<uint64_t, std::vector<int>> idx;   // key of the NG tokens ending at p -> positions p, ascending
    static uint64_t key_at(const int* t) {                // t[0..NG)
        uint64_t k = 1469598103934665603ull;
        for (int i = 0; i < NG; ++i) k = (k ^ (uint64_t) (uint32_t) t[i]) * 1099511628211ull;
        return k;
    }
    bool indexable(int p) const {                         // the NG tokens ending at p are all text
        if (p + 1 < NG) return false;
        for (int i = p - NG + 1; i <= p; ++i) if (h[i] < 0) return false;
        return true;
    }
    int size() const { return (int) h.size(); }
    void clear() { h.clear(); idx.clear(); }
    void push(int t) {
        h.push_back(t);
        const int p = (int) h.size() - 1;
        if (indexable(p)) idx[key_at(&h[p - NG + 1])].push_back(p);
    }
    void truncate(int n) {
        if (n < 0) n = 0;
        while ((int) h.size() > n) {
            const int p = (int) h.size() - 1;
            if (indexable(p)) {
                auto it = idx.find(key_at(&h[p - NG + 1]));
                if (it != idx.end()) { if (!it->second.empty() && it->second.back() == p) it->second.pop_back(); if (it->second.empty()) idx.erase(it); }
            }
            h.pop_back();
        }
    }
    // positions [0, n) of the history become t[0..n): the common prefix is kept, the rest replaced
    void sync(const int* t, int n) {
        int c = 0;
        const int m = std::min(n, (int) h.size());
        while (c < m && h[c] == t[c]) ++c;
        truncate(c);
        for (int i = c; i < n; ++i) push(t[i]);
    }
    // positions [p0, p0 + n) = t[0..n) (a prefill chunk or fed tokens); a gap before p0 is filled with -1 (unknown)
    void put(int p0, const int* t, int n) {
        truncate(std::min(p0, size()));
        while (size() < p0) push(-1);
        for (int i = 0; i < n; ++i) push(t[i]);
    }
    // draft continuation of the history followed by the pending token `tok` (not in h): up to kmax tokens into out,
    // returns their number; *mlen = the backward match length (>= NG) of the chosen occurrence
    int propose(int tok, int kmax, int* out, int* mlen) const {
        *mlen = 0;
        const int n = (int) h.size() + 1;                 // the sequence s = h + [tok]
        if (kmax <= 0 || n < NG + 1 || tok < 0) return 0;
        auto s = [&](int i) { return i == n - 1 ? tok : h[i]; };
        int kt[NG];
        for (int i = 0; i < NG; ++i) { kt[i] = s(n - NG + i); if (kt[i] < 0) return 0; }
        auto it = idx.find(key_at(kt));
        if (it == idx.end()) return 0;
        const std::vector<int>& c = it->second;
        int best = -1, bm = 0;
        for (int j = (int) c.size() - 1, seen = 0; j >= 0 && seen < MAXCAND; --j, ++seen) {
            const int i = c[j];                           // an occurrence ending at i < n - 1 (all of h qualifies)
            bool same = true;                             // hash collision guard
            for (int q = 0; q < NG; ++q) if (h[i - NG + 1 + q] != kt[q]) { same = false; break; }
            if (!same) continue;
            int m = NG;
            while (m < MCAP && i - m >= 0 && h[i - m] >= 0 && h[i - m] == s(n - 1 - m)) ++m;
            if (m > bm) { bm = m; best = i; }
        }
        if (best < 0) return 0;
        int k = 0;
        for (int j = best + 1; j < n && k < kmax; ++j) { const int t = s(j); if (t < 0) break; out[k++] = t; }
        *mlen = bm;
        return k;
    }
};

}  // namespace lk
