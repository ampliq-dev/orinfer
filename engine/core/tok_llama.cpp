// tok_llama.cpp — core::Tokenizer over libllama (vocab-only load, CPU), Makefile TOKENIZER=llama. Links libllama of
// /data/llama.cpp (beb9d49, unmodified). The calls and arguments are those of the former engine/frontend.cpp, so
// token ids are unchanged. A vocabulary libllama does not know (e.g. gigachat4 in that tree) fails to load.
#include "tokenizer.h"

#include "llama.h"

#include <cstdio>

namespace core {
namespace {
void quiet_log(ggml_log_level, const char*, void*) {}

class LlamaTokenizer final : public Tokenizer {
public:
    explicit LlamaTokenizer(llama_model* m) : m_(m), v_(llama_model_get_vocab(m)) {}
    // the vocab-only model stays loaded until the process exits (as before: libmtmd may hold it)

    std::vector<int> encode(const std::string& text, bool parse_special, bool add_bos) const override {
        std::vector<llama_token> t(text.size() + 16);
        int n = llama_tokenize(v_, text.c_str(), (int) text.size(), t.data(), (int) t.size(), add_bos, parse_special);
        if (n < 0) { t.resize(-n); n = llama_tokenize(v_, text.c_str(), (int) text.size(), t.data(), (int) t.size(), add_bos, parse_special); }
        t.resize(n);
        return std::vector<int>(t.begin(), t.end());
    }
    std::string piece(int id, bool render_special) const override {
        char buf[256];
        int n = llama_token_to_piece(v_, id, buf, sizeof buf, 0, render_special);
        if (n >= 0) return std::string(buf, n);
        std::string s(-n, '\0');
        n = llama_token_to_piece(v_, id, &s[0], (int) s.size(), 0, render_special);
        s.resize(n > 0 ? n : 0);
        return s;
    }
    std::string decode(const std::vector<int>& ids, bool render_special) const override {
        std::vector<llama_token> t(ids.begin(), ids.end());
        std::string s(ids.size() * 8 + 16, '\0');
        int n = llama_detokenize(v_, t.data(), (int) t.size(), &s[0], (int) s.size(), false, render_special);
        if (n < 0) { s.assign(-n, '\0'); n = llama_detokenize(v_, t.data(), (int) t.size(), &s[0], (int) s.size(), false, render_special); }
        s.resize(n > 0 ? n : 0);
        return s;
    }
    int n_vocab() const override { return llama_vocab_n_tokens(v_); }
    bool is_eog(int id) const override { return llama_vocab_is_eog(v_, id); }
    int bos() const override { return llama_vocab_bos(v_); }
    int eos() const override { return llama_vocab_eos(v_); }
    int eot() const override { return llama_vocab_eot(v_); }
    int find(const std::string& text) const override {
        const auto t = encode(text, true, false);
        return t.size() == 1 && piece(t[0], true) == text ? t[0] : -1;
    }
    const char* backend() const override { return "llama"; }
    const void* native_handle() const override { return m_; }

private:
    llama_model* m_;
    const llama_vocab* v_;
};
}  // namespace

std::unique_ptr<Tokenizer> load_tokenizer(const char* path) {
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model* m = llama_model_load_from_file(path, mp);
    if (!m) { fprintf(stderr, "tokenizer (libllama): cannot load the vocabulary of %s\n", path); return nullptr; }
    return std::unique_ptr<Tokenizer>(new LlamaTokenizer(m));
}

}  // namespace core
