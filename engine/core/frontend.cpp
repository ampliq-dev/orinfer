// frontend.cpp — see frontend.h.
#include "frontend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace fe {
namespace {
std::unique_ptr<core::Tokenizer> g_tok;
std::string g_path;
}

bool init(const char* path) {
    if (g_tok) return true;
    g_tok = core::load_tokenizer(path);
    g_path = path;
    return g_tok != nullptr;
}

const core::Tokenizer& tok() { return *g_tok; }
std::vector<int> tokenize(const std::string& text, bool add_special) { return g_tok->encode(text, true, add_special); }
std::string piece(int tok) { return g_tok->piece(tok, true); }
bool is_eog(int tok) { return g_tok->is_eog(tok); }
const void* model() { return g_tok ? g_tok->native_handle() : nullptr; }
const std::string& model_path() { return g_path; }

int Sampler::sample(const float* lg, int n) {
    if (temp <= 0.f) return (int) (std::max_element(lg, lg + n) - lg);
    const int k = std::min(top_k > 0 ? top_k : n, n);
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    std::vector<double> p(k);
    const double m = lg[idx[0]];
    double sum = 0;
    for (int i = 0; i < k; ++i) { p[i] = std::exp((lg[idx[i]] - m) / temp); sum += p[i]; }
    double cum = 0; int keep = k;
    for (int i = 0; i < k; ++i) { cum += p[i] / sum; if (cum >= top_p) { keep = i + 1; break; } }
    std::discrete_distribution<int> d(p.begin(), p.begin() + keep);
    return idx[d(rng)];
}
}  // namespace fe
