// tokenizer.h — the tokenizer interface of the core. One implementation per backend, chosen at build time
// (Makefile TOKENIZER=...):
//   llama  (today's default): libllama of /data/llama.cpp, vocab-only load (core/tok_llama.cpp);
//   native (planned, branch `tokenizer`, engine/tok/): reads vocabulary, merges, token types and special tokens from
//          the GGUF itself; to become the default, with `llama` kept as a build option for tests.
// Host only. Everything a model module, the CLI or the server needs from a tokenizer goes through this interface;
// nothing else in the engine may include llama.h for tokenization.
#pragma once
#include <memory>
#include <string>
#include <vector>

namespace core {

struct Tokenizer {
    virtual ~Tokenizer() = default;

    // text -> ids. parse_special: text such as "<|end_message|>" becomes its special token (otherwise it is tokenized
    // as plain text); add_bos: prepend BOS (and whatever else the vocabulary's add-special flags ask for, as
    // llama_tokenize's add_special does).
    virtual std::vector<int> encode(const std::string& text, bool parse_special, bool add_bos) const = 0;
    // id -> its text (bytes; may be an incomplete UTF-8 sequence). render_special: control / special tokens print as
    // their text (true everywhere in the engine today), otherwise as "".
    virtual std::string piece(int id, bool render_special = true) const = 0;
    // ids -> text (no leading-space stripping); render_special as for piece
    virtual std::string decode(const std::vector<int>& ids, bool render_special = true) const = 0;

    virtual int n_vocab() const = 0;
    virtual bool is_eog(int id) const = 0;           // any end-of-generation token
    virtual int bos() const = 0;                     // -1 if the vocabulary has none
    virtual int eos() const = 0;
    virtual int eot() const = 0;
    // the id of a token by its exact text (special tokens included), -1 if there is no single such token
    virtual int find(const std::string& text) const = 0;

    // backend name ("llama", "native") and an opaque backend handle: for the llama backend the vocab-only
    // `llama_model*` (Inkling's libmtmd reference encoder reuses it), nullptr otherwise
    virtual const char* backend() const = 0;
    virtual const void* native_handle() const { return nullptr; }
};

// the build's backend for a GGUF; nullptr (message on stderr) if the file's vocabulary cannot be loaded
std::unique_ptr<Tokenizer> load_tokenizer(const char* gguf_path);

// Streaming detokenizer: pieces in, complete UTF-8 out. push() returns the longest prefix of what it has seen that
// ends on a UTF-8 character boundary and keeps the rest (at most 3 bytes of an unfinished sequence); flush() returns
// whatever is held (possibly invalid UTF-8) at the end of a stream. Bytes are never altered or dropped.
class Utf8Stream {
public:
    std::string push(const std::string& bytes) {
        held_ += bytes;
        const size_t n = complete_prefix(held_);
        std::string out = held_.substr(0, n);
        held_.erase(0, n);
        return out;
    }
    std::string flush() { std::string out; out.swap(held_); return out; }
    void reset() { held_.clear(); }
    // length of the longest prefix of s that does not end inside a UTF-8 sequence (invalid bytes count as complete)
    static size_t complete_prefix(const std::string& s) {
        const size_t n = s.size();
        for (size_t back = 1; back <= 4 && back <= n; ++back) {
            const unsigned char c = (unsigned char) s[n - back];
            if ((c & 0xC0) == 0x80) continue;                 // continuation byte: look further back
            const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            return need > back ? n - back : n;               // lead byte whose sequence is not complete yet
        }
        return n;
    }
private:
    std::string held_;
};

}  // namespace core
