// frontend.h — tokenizer (libllama, vocab only), Inkling-2 chat format, host-side sampling.
#pragma once
#include <random>
#include <string>
#include <vector>

struct llama_model;
namespace fe {
bool init(const char* gguf_path);
const llama_model* model();                    // the vocab-only model (vision.cpp hands it to libmtmd)
std::vector<int> tokenize(const std::string& text, bool add_special);
std::string piece(int tok);                    // with special tokens rendered
bool is_eog(int tok);
// one turn of the chat format (text only); effort printed like the template does
std::string chat_turn(const std::string& user, bool first, const std::string& system, const std::string& effort);
struct Sampler {
    float temp = 0.f; int top_k = 40; float top_p = 0.95f; std::mt19937 rng{1};
    int sample(const float* logits, int n);    // temp == 0 -> argmax
};
}  // namespace fe
