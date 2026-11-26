// tok_native.cpp — the "native" backend of core::Tokenizer (engine/core/tokenizer.h on branch `core`):
// the engine's tokenizer interface over otok::Tokenizer, no llama.cpp. Same results as core/tok_llama.cpp for every
// call (tools/tok/corecheck.cpp compares the two through the interface).
//
// Build: compile with -Iengine/core (for tokenizer.h) together with engine/tok/{tok,pretok,unicode}.cpp; the Makefile
// branch TOKENIZER=native sets TOK_O to these objects and TOK_LIB empty. Define OTOK_NO_CORE_FACTORY to leave out
// core::load_tokenizer (the comparison tool links both backends).
#include "tokenizer.h"

#include "tok.h"

#include <cstdio>

namespace otok {
static_assert((int) Role::FIM_SEP == (int) core::TokRole::FIM_SEP && (int) Role::NL == (int) core::TokRole::NL, "role order");

class CoreTokenizer final : public core::Tokenizer {
public:
    explicit CoreTokenizer(std::unique_ptr<otok::Tokenizer> t) : t_(std::move(t)) {}

    // add_special = llama_tokenize's: BOS only if the vocabulary's add_bos flag is set, EOS if add_eos
    std::vector<int> encode(const std::string& text, bool parse_special, bool add_special) const override {
        const std::vector<token> v = t_->tokenize(text, add_special, parse_special);
        return std::vector<int>(v.begin(), v.end());
    }
    std::string piece(int id, bool render_special) const override { return t_->piece(id, render_special); }
    std::string decode(const std::vector<int>& ids, bool render_special) const override {
        const std::vector<token> v(ids.begin(), ids.end());
        return t_->detokenize(v, false, render_special);
    }
    int n_vocab() const override { return t_->n_vocab(); }
    bool is_eog(int id) const override { return t_->is_eog(id); }
    std::vector<int> eog_ids() const override { const auto& e = t_->eog_ids(); return std::vector<int>(e.begin(), e.end()); }
    int special(core::TokRole r) const override { return t_->special((Role) (int) r); }   // same enumerator order
    bool add_bos_flag() const override { return t_->add_bos(); }
    // as core/tok_llama.cpp defines it: the text tokenizes (special tokens parsed, nothing added) to exactly one
    // token whose rendered piece is the text
    int find(const std::string& text) const override {
        const std::vector<token> v = t_->tokenize(text, false, true);
        return v.size() == 1 && t_->piece(v[0]) == text ? v[0] : -1;
    }
    bool thread_safe() const override { return true; }
    const char* backend() const override { return "native"; }
    const void* native_handle() const override { return nullptr; }

    const otok::Tokenizer& impl() const { return *t_; }

private:
    std::unique_ptr<otok::Tokenizer> t_;
};

std::unique_ptr<core::Tokenizer> make_core_tokenizer(const char* path) {
    std::string err;
    auto t = otok::Tokenizer::load(path, &err);
    if (!t) { fprintf(stderr, "tokenizer (native): cannot load the vocabulary of %s: %s\n", path, err.c_str()); return nullptr; }
    return std::unique_ptr<core::Tokenizer>(new CoreTokenizer(std::move(t)));
}

}  // namespace otok

#ifndef OTOK_NO_CORE_FACTORY
namespace core {
std::unique_ptr<Tokenizer> load_tokenizer(const char* gguf_path) { return otok::make_core_tokenizer(gguf_path); }
}  // namespace core
#endif
