// g4_front.cpp — see g4_front.h. Tokenizer: the engine's own (engine/tok, otok::Tokenizer), which reads the
// vocabulary from the GGUF metadata and is identical to the reference tokenizer for this model (engine/tok/README.md).
#include "g4_front.h"
#include "../tok/tok.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>

namespace g4fe {
static std::unique_ptr<otok::Tokenizer> g_tok;

bool init(const char* path) {
    std::string err;
    g_tok = otok::Tokenizer::load(path, &err);
    if (!g_tok) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return false; }
    return true;
}
int n_vocab() { return g_tok->n_vocab(); }

std::vector<int> tokenize(const std::string& text, bool add_special) {
    auto t = g_tok->tokenize(text, add_special, true);
    return std::vector<int>(t.begin(), t.end());
}

std::string piece(int tok) { return std::string(g_tok->piece(tok)); }
bool is_eog(int tok) { return g_tok->is_eog(tok); }
bool is_control(int tok) { return tok >= 0 && tok < g_tok->n_vocab() && g_tok->is_control(tok); }

std::string chat_prompt(const std::string& user, const std::string& system, bool reasoning) {
    std::string s = "system<|role_sep|>\n" + system + "<|message_sep|>\n\n";
    s += "user<|role_sep|>\n" + user + "<|message_sep|>\n\n";
    s += reasoning ? "assistant<|role_sep|>\n<think>" : "assistant<|role_sep|>\n<think></think>\n\n";
    return s;
}

int Sampler::sample(std::vector<float>& lg) {
    const int n = (int) lg.size();
    for (auto& b : c.bias) if (b.first >= 0 && b.first < n) lg[b.first] += b.second;
    if (c.presence != 0.f || c.frequency != 0.f)
        for (int i = 0; i < n; ++i)
            if (counts[i]) lg[i] -= c.presence + c.frequency * (float) counts[i];
    if (c.temp <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    // candidates: top_k, else at most 1024 (as the Inkling GPU sampler caps top-p / min-p; a full sort of 128k
    // logits per token would cost ~20 ms)
    int k = (c.top_k > 0 && c.top_k < n) ? c.top_k : std::min(n, 1024);
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    if (k < n) std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    else std::sort(idx.begin(), idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    std::vector<double> p(k);
    const double m = lg[idx[0]];
    double sum = 0;
    for (int i = 0; i < k; ++i) { p[i] = std::exp((lg[idx[i]] - m) / c.temp); sum += p[i]; }
    int keep = k;
    if (c.min_p > 0.f) { for (int i = 0; i < k; ++i) if (p[i] < c.min_p * p[0]) { keep = std::max(1, i); break; } }
    if (c.top_p < 1.f) {
        double s2 = 0; for (int i = 0; i < keep; ++i) s2 += p[i];
        double cum = 0;
        for (int i = 0; i < keep; ++i) { cum += p[i] / s2; if (cum >= c.top_p) { keep = i + 1; break; } }
    }
    std::discrete_distribution<int> d(p.begin(), p.begin() + keep);
    return idx[d(rng)];
}

std::string Utf8Stream::push(const std::string& bytes) {
    pend += bytes;
    // find the longest prefix of complete UTF-8 sequences
    size_t i = 0, ok = 0;
    while (i < pend.size()) {
        const unsigned char c = (unsigned char) pend[i];
        const size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (i + len > pend.size()) break;
        i += len; ok = i;
    }
    std::string out = pend.substr(0, ok);
    pend.erase(0, ok);
    return out;
}
}  // namespace g4fe
