// g4_front.cpp — see g4_front.h. Tokenizer: the engine's own (engine/tok, otok::Tokenizer), which reads the
// vocabulary from the GGUF metadata and is identical to the reference tokenizer for this model (engine/tok/README.md).
#include "g4_front.h"
#include "../tok/tok.h"
#include "../spec_sample.h"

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
    if (c.temp <= 0.f) {
        for (auto& b : c.bias) if (b.first >= 0 && b.first < n) lg[b.first] += b.second;
        if (c.presence != 0.f || c.frequency != 0.f)
            for (int i = 0; i < n; ++i)
                if (counts[i]) lg[i] -= specs::pen_of(c, counts[i]);
        return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    }
    // candidates (spec_sample.h): top_k, else at most 1024 (a full sort of the vocabulary per token would cost
    // ~20 ms); the GPU path (gpu_sample.cuh) computes the same candidates on the device
    static thread_local std::vector<int> ids;
    static thread_local std::vector<float> vals;
    const int K = specs::host_cands(c, counts, lg.data(), n, ids, vals);
    return specs::sample_cands(c, ids.data(), vals.data(), K, rng);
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
