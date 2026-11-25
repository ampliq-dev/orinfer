// frontend.cpp — see frontend.h. Links libllama from /data/llama.cpp/build/bin (unmodified).
#include "frontend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace fe {
static llama_model* g_model = nullptr;
static const llama_vocab* g_vocab = nullptr;

static void quiet_log(ggml_log_level, const char*, void*) {}

bool init(const char* path) {
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    g_model = llama_model_load_from_file(path, mp);
    if (!g_model) return false;
    g_vocab = llama_model_get_vocab(g_model);
    return true;
}

const llama_model* model() { return g_model; }

std::vector<int> tokenize(const std::string& text, bool add_special) {
    std::vector<llama_token> t(text.size() + 16);
    int n = llama_tokenize(g_vocab, text.c_str(), (int) text.size(), t.data(), (int) t.size(), add_special, true);
    if (n < 0) { t.resize(-n); n = llama_tokenize(g_vocab, text.c_str(), (int) text.size(), t.data(), (int) t.size(), add_special, true); }
    t.resize(n);
    return std::vector<int>(t.begin(), t.end());
}

std::string piece(int tok) {
    char buf[256];
    int n = llama_token_to_piece(g_vocab, tok, buf, sizeof buf, 0, true);
    return n > 0 ? std::string(buf, n) : std::string();
}

bool is_eog(int tok) { return llama_vocab_is_eog(g_vocab, tok); }

std::string chat_turn(const std::string& user, bool first, const std::string& system, const std::string& effort) {
    std::string s;
    if (first) {
        if (!system.empty()) s += "<|message_system|><|content_text|>" + system + "<|end_message|>";
        s += "<|message_system|><|content_text|>Thinking effort level: " + effort + "<|end_message|>";
    }
    s += "<|message_user|><|content_text|>" + user + "<|end_message|><|message_model|>";
    return s;
}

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
