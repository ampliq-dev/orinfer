// tokenizer.h — the tokenizer interface of the core. One implementation per backend, chosen at build time
// (Makefile TOKENIZER=...):
//   native (default): engine/tok/ — reads vocabulary, merges, token types and special tokens from the GGUF itself;
//          ids identical to the reference llama.cpp trees (engine/tok/README.md);
//   llama:  libllama of /data/llama.cpp, vocab-only load (core/tok_llama.cpp); kept for tests and as the reference.
// Host only. Everything a model module, the CLI or the server needs from a tokenizer goes through this interface.
//
// Contract for every backend:
//  - ids: piece / decode / is_eog / attributes accept any int; ids outside [0, n_vocab()) render as "" (decode skips
//    them) and are not end-of-generation. Ids returned by encode / special / find are always in range.
//  - threads: every method is const; concurrent calls are allowed when thread_safe() is true (native); otherwise the
//    caller serialises calls (llama: serve.cuh's g_tok_mu).
//  - text is raw bytes (embedded NULs allowed); output of piece / decode is raw bytes and may be invalid or partial
//    UTF-8 — streaming to clients goes through Utf8Stream.
#pragma once
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace core {

// special-token roles (llama.cpp's set)
enum class TokRole { BOS, EOS, EOT, EOM, UNK, SEP, PAD, MASK, NL, FIM_PRE, FIM_SUF, FIM_MID, FIM_PAD, FIM_REP, FIM_SEP };

struct Tokenizer {
    virtual ~Tokenizer() = default;

    // text -> ids = llama_tokenize(text, add_special, parse_special). parse_special: control / unknown token text
    // (e.g. "<|end_message|>") becomes its single id, otherwise it is tokenized as text (user-defined added tokens
    // match either way). add_special: prepend BOS if the vocabulary's add_bos flag (add_bos_flag()) is set, append
    // EOS if its add_eos flag is set; nothing else (Inkling: no effect; GigaChat4: one BOS at the start).
    virtual std::vector<int> encode(const std::string& text, bool parse_special, bool add_special) const = 0;
    // id -> its bytes = llama_token_to_piece(id, lstrip 0, render_special): control / unknown tokens render as their
    // text only with render_special (true everywhere in the engine today), user-defined ones always, unused ones as "".
    virtual std::string piece(int id, bool render_special = true) const = 0;
    // ids -> bytes = llama_detokenize(ids, remove_special = false, unparse_special = render_special)
    virtual std::string decode(const std::vector<int>& ids, bool render_special = true) const = 0;

    virtual int n_vocab() const = 0;                      // tokens in the vocabulary (logit rows may be padded beyond)
    virtual bool is_eog(int id) const = 0;               // in eog_ids()
    virtual std::vector<int> eog_ids() const = 0;        // llama.cpp's end-of-generation set, sorted
    virtual int special(TokRole role) const = 0;         // id of a role, -1 if none (unset roles detected as llama.cpp does)
    int bos() const { return special(TokRole::BOS); }
    int eos() const { return special(TokRole::EOS); }
    int eot() const { return special(TokRole::EOT); }
    virtual bool add_bos_flag() const = 0;               // the vocabulary asks for BOS (what add_special adds)
    // the single token the text stands for: text tokenizes (special tokens parsed, nothing added) to exactly one id
    // whose rendered piece equals text (decoded text: " the", not the GGUF entry "Ġthe"), else -1
    virtual int find(const std::string& text) const = 0;

    virtual bool thread_safe() const = 0;
    // backend name ("llama", "native") and an opaque backend handle: for the llama backend the vocab-only
    // `llama_model*` (Inkling's libmtmd reference encoder reuses it), nullptr otherwise
    virtual const char* backend() const = 0;
    virtual const void* native_handle() const { return nullptr; }
};

// the build's backend for a GGUF; nullptr (message on stderr) if the file's vocabulary cannot be loaded
std::unique_ptr<Tokenizer> load_tokenizer(const char* gguf_path);

// Streaming text rule of the engine (serve.cuh's Utf8, byte for byte; engine/tok's StreamDecoder is the same rule):
// push() returns every complete UTF-8 character seen so far; a byte that cannot start a sequence, or a lead byte
// whose sequence is broken by a non-continuation byte, becomes U+FFFD (one per byte); an incomplete sequence at the
// end is held until the next push; flush() returns U+FFFD if bytes are still held. (Overlong and surrogate sequences
// count as complete characters and pass through, as the engine has always done.)
class Utf8Stream {
public:
    std::string push(const std::string& bytes) {
        pend_ += bytes;
        std::string out;
        size_t i = 0;
        while (i < pend_.size()) {
            const unsigned char c = pend_[i];
            const int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
            if (len == 0) { out += kRepl; ++i; continue; }
            bool ok = true;
            const size_t have = std::min(pend_.size() - i, (size_t) len);
            for (size_t j = 1; j < have; ++j) if ((pend_[i + j] & 0xC0) != 0x80) ok = false;
            if (!ok) { out += kRepl; ++i; continue; }
            if (have < (size_t) len) break;  // incomplete: wait for more bytes
            out.append(pend_, i, len);
            i += len;
        }
        pend_.erase(0, i);
        return out;
    }
    std::string flush() { std::string o = pend_.empty() ? "" : kRepl; pend_.clear(); return o; }
    void reset() { pend_.clear(); }
private:
    static constexpr const char* kRepl = "\xEF\xBF\xBD";
    std::string pend_;
};

}  // namespace core
