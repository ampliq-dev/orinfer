// frontend.h — the process's tokenizer (core/tokenizer.h, loaded once from the model file) behind the short calls the
// engine uses, plus host-side sampling. Calls may come from several threads only if tok().thread_safe(). Model independent; the chat format belongs to the model module
// (Inkling: inkling/ink_chat.h).
#pragma once
#include "tokenizer.h"

#include <random>
#include <string>
#include <vector>

namespace fe {
bool init(const char* gguf_path);              // core::load_tokenizer(gguf_path), once per process
const core::Tokenizer& tok();                  // after init
std::vector<int> tokenize(const std::string& text, bool add_special);   // = tok().encode(text, true, add_special)
std::string piece(int tok);                    // with special tokens rendered
bool is_eog(int tok);
const void* model();                           // the llama backend's vocab-only llama_model, nullptr with the native one
const std::string& model_path();               // the GGUF given to init
struct Sampler {
    float temp = 0.f; int top_k = 40; float top_p = 0.95f; std::mt19937 rng{1};
    int sample(const float* logits, int n);    // temp == 0 -> argmax
};
}  // namespace fe
