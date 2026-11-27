// orn_front.h — Ornith-1.5 front end: native tokenizer (engine/tok, otok::Tokenizer; reads only the GGUF header),
// chat prompt of the publisher's template (orig-meta/chat_template.jinja), host sampler.
#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace ornfe {
bool init(const char* gguf_path);
int n_vocab();
// add_special: the vocabulary's own rule (Ornith: no BOS, no EOS); special tokens written in the text are parsed
// (as llama-server tokenizes a rendered prompt)
std::vector<int> tokenize(const std::string& text, bool add_special);
std::string piece(int tok);          // control tokens rendered as their text
bool is_eog(int tok);
bool is_control(int tok);
std::vector<int> eog_ids();
// one user turn (optional system message) as the publisher's template renders it with add_generation_prompt:
//   [<|im_start|>system\n{system}<|im_end|>\n] <|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n
// reasoning off (enable_thinking=false) ends with "<think>\n\n</think>\n\n" instead of "<think>\n"
std::string chat_prompt(const std::string& user, const std::string& system, bool reasoning);

struct SamplerCfg {
    float temp = 0.f;        // 0 = greedy
    int top_k = 0;           // 0 = off
    float top_p = 1.f, min_p = 0.f;
    float presence = 0.f, frequency = 0.f;   // over the tokens generated so far
    std::vector<std::pair<int, float>> bias;
    uint64_t seed = 1;
    int spec_k = -1;         // speculation: drafts per round, -1 = the gate (request "speculation": "k1".."k4" fixes it)
};
struct Sampler {
    SamplerCfg c;
    std::mt19937_64 rng;
    std::vector<int> counts;  // generated-token counts (penalties)
    void reset(const SamplerCfg& cfg, int vocab) { c = cfg; rng.seed(cfg.seed); counts.assign(vocab, 0); }
    int sample(std::vector<float>& logits);  // greedy: modifies logits (bias, penalties)
    void accept(int tok) { if (tok >= 0 && tok < (int) counts.size()) ++counts[tok]; }
};

// streamed text: holds back incomplete UTF-8 sequences (otok::StreamDecoder rule)
struct Utf8Stream {
    std::string pend;
    std::string push(const std::string& bytes);
    std::string flush();
};
}  // namespace ornfe
