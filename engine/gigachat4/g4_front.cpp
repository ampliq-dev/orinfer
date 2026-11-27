// g4_front.cpp — see g4_front.h. Links libllama from /data/llama.cpp-gigachat4/build/bin (unmodified, read-only).
#include "g4_front.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace g4fe {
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
int n_vocab() { return llama_vocab_n_tokens(g_vocab); }

std::vector<int> tokenize(const std::string& text, bool add_special) {
    std::vector<llama_token> t(text.size() + 16);
    int n = llama_tokenize(g_vocab, text.c_str(), (int) text.size(), t.data(), (int) t.size(), add_special, true);
    if (n < 0) { t.resize(-n); n = llama_tokenize(g_vocab, text.c_str(), (int) text.size(), t.data(), (int) t.size(), add_special, true); }
    t.resize(std::max(n, 0));
    return std::vector<int>(t.begin(), t.end());
}

std::string piece(int tok) {
    char buf[512];
    int n = llama_token_to_piece(g_vocab, tok, buf, sizeof buf, 0, true);
    return n > 0 ? std::string(buf, n) : std::string();
}
bool is_eog(int tok) { return llama_vocab_is_eog(g_vocab, tok); }
bool is_control(int tok) { return llama_vocab_is_control(g_vocab, tok); }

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
