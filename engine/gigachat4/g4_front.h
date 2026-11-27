// g4_front.h — GigaChat4 tokenizer (libllama of /data/llama.cpp-gigachat4, vocab only), chat prompt, host sampler.
// Interim: a native tokenizer (engine/tok/) will replace the libllama dependency.
#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace g4fe {
bool init(const char* gguf_path);
int n_vocab();
// add_special: BOS (id 1) at the start; special tokens in the text are always parsed (as llama-server does)
std::vector<int> tokenize(const std::string& text, bool add_special);
std::string piece(int tok);          // control tokens rendered as their text
bool is_eog(int tok);
bool is_control(int tok);
// one user turn with an empty system message, as the model's template renders it (the template's leading <s> is
// left out: the tokenizer adds BOS); reasoning on ends with "<think>", off with "<think></think>\n\n"
std::string chat_prompt(const std::string& user, const std::string& system, bool reasoning);

struct SamplerCfg {
    float temp = 0.f;        // 0 = greedy
    int top_k = 0;           // 0 = off
    float top_p = 1.f, min_p = 0.f;
    float presence = 0.f, frequency = 0.f;   // over the tokens generated so far
    std::vector<std::pair<int, float>> bias;
    uint64_t seed = 1;
};
struct Sampler {
    SamplerCfg c;
    std::mt19937_64 rng;
    std::vector<int> counts;  // generated-token counts (penalties)
    void reset(const SamplerCfg& cfg, int vocab) { c = cfg; rng.seed(cfg.seed); counts.assign(vocab, 0); }
    int sample(std::vector<float>& logits);  // modifies logits (bias, penalties)
    void accept(int tok) { if (tok >= 0 && tok < (int) counts.size()) ++counts[tok]; }
};

// streamed text: holds back incomplete UTF-8 sequences
struct Utf8Stream {
    std::string pend;
    std::string push(const std::string& bytes);  // returns the complete characters
    std::string flush() { std::string r; r.swap(pend); return r; }
};
}  // namespace g4fe
