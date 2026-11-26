// tok_llama.cpp — core::Tokenizer over libllama (vocab-only load, CPU), Makefile TOKENIZER=llama. Links libllama of
// /data/llama.cpp (beb9d49, unmodified). The calls and arguments are those of the former engine/frontend.cpp, so
// token ids are unchanged. A vocabulary libllama does not know (e.g. gigachat4 in that tree) fails to load.
// Two guards against libllama aborting the process: ids outside [0, n_vocab) never reach it (they render as ""), and
// long inputs are tokenized on a thread with a large stack (llama.cpp's inkling2 word splitter recurses once per
// character: one word of ~26,100 characters overflows the default 8 MB stack).
#include "tokenizer.h"

#include "llama.h"

#include <pthread.h>

#include <cstdio>

namespace core {
namespace {
void quiet_log(ggml_log_level, const char*, void*) {}

class LlamaTokenizer final : public Tokenizer {
public:
    explicit LlamaTokenizer(llama_model* m) : m_(m), v_(llama_model_get_vocab(m)), n_(llama_vocab_n_tokens(v_)) {
        for (int i = 0; i < n_; ++i) if (llama_vocab_is_eog(v_, i)) eog_.push_back(i);
    }
    // the vocab-only model stays loaded until the process exits (as before: libmtmd may hold it)

    std::vector<int> encode(const std::string& text, bool parse_special, bool add_special) const override {
        if (text.size() <= kSmall) return encode_here(text, parse_special, add_special);
        // ~320 bytes of stack per character of one word in the reference splitter; reserve 512 per input byte
        struct Job { const LlamaTokenizer* t; const std::string* s; bool ps, as; std::vector<int> out; } job{this, &text, parse_special, add_special, {}};
        pthread_attr_t at; pthread_attr_init(&at);
        pthread_attr_setstacksize(&at, std::max<size_t>(64u << 20, text.size() * 512));
        pthread_t th;
        auto run = [](void* p) -> void* { Job* j = (Job*) p; j->out = j->t->encode_here(*j->s, j->ps, j->as); return nullptr; };
        if (pthread_create(&th, &at, run, &job) != 0) { pthread_attr_destroy(&at); return encode_here(text, parse_special, add_special); }
        pthread_join(th, nullptr);
        pthread_attr_destroy(&at);
        return job.out;
    }
    std::string piece(int id, bool render_special) const override {
        if (id < 0 || id >= n_) return std::string();
        char buf[256];
        int n = llama_token_to_piece(v_, id, buf, sizeof buf, 0, render_special);
        if (n >= 0) return std::string(buf, n);
        std::string s(-n, '\0');
        n = llama_token_to_piece(v_, id, &s[0], (int) s.size(), 0, render_special);
        s.resize(n > 0 ? n : 0);
        return s;
    }
    std::string decode(const std::vector<int>& ids, bool render_special) const override {
        std::vector<llama_token> t;
        t.reserve(ids.size());
        for (int i : ids) if (i >= 0 && i < n_) t.push_back(i);
        std::string s(t.size() * 8 + 16, '\0');
        int n = llama_detokenize(v_, t.data(), (int) t.size(), &s[0], (int) s.size(), false, render_special);
        if (n < 0) { s.assign(-n, '\0'); n = llama_detokenize(v_, t.data(), (int) t.size(), &s[0], (int) s.size(), false, render_special); }
        s.resize(n > 0 ? n : 0);
        return s;
    }
    int n_vocab() const override { return n_; }
    bool is_eog(int id) const override { return id >= 0 && id < n_ && llama_vocab_is_eog(v_, id); }
    std::vector<int> eog_ids() const override { return eog_; }
    int special(TokRole r) const override {
        llama_token t = -1;
        switch (r) {
            case TokRole::BOS: t = llama_vocab_bos(v_); break;
            case TokRole::EOS: t = llama_vocab_eos(v_); break;
            case TokRole::EOT: t = llama_vocab_eot(v_); break;
            case TokRole::SEP: t = llama_vocab_sep(v_); break;
            case TokRole::NL: t = llama_vocab_nl(v_); break;
            case TokRole::PAD: t = llama_vocab_pad(v_); break;
            case TokRole::MASK: t = llama_vocab_mask(v_); break;
            case TokRole::FIM_PRE: t = llama_vocab_fim_pre(v_); break;
            case TokRole::FIM_SUF: t = llama_vocab_fim_suf(v_); break;
            case TokRole::FIM_MID: t = llama_vocab_fim_mid(v_); break;
            case TokRole::FIM_PAD: t = llama_vocab_fim_pad(v_); break;
            case TokRole::FIM_REP: t = llama_vocab_fim_rep(v_); break;
            case TokRole::FIM_SEP: t = llama_vocab_fim_sep(v_); break;
            default: t = -1;   // EOM, UNK: not in libllama's public API
        }
        return t >= 0 && t < n_ ? t : -1;
    }
    bool add_bos_flag() const override { return llama_vocab_get_add_bos(v_); }
    int find(const std::string& text) const override {
        const auto t = encode(text, true, false);
        return t.size() == 1 && piece(t[0], true) == text ? t[0] : -1;
    }
    bool thread_safe() const override { return false; }
    const char* backend() const override { return "llama"; }
    const void* native_handle() const override { return m_; }

private:
    static constexpr size_t kSmall = 16384;   // bytes: below this, the calling thread's stack is enough
    std::vector<int> encode_here(const std::string& text, bool parse_special, bool add_special) const {
        std::vector<llama_token> t(text.size() + 16);
        int n = llama_tokenize(v_, text.c_str(), (int) text.size(), t.data(), (int) t.size(), add_special, parse_special);
        if (n < 0) { t.resize(-n); n = llama_tokenize(v_, text.c_str(), (int) text.size(), t.data(), (int) t.size(), add_special, parse_special); }
        t.resize(n);
        return std::vector<int>(t.begin(), t.end());
    }
    llama_model* m_;
    const llama_vocab* v_;
    int n_;
    std::vector<int> eog_;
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
