// tok.h — native tokenizer for orinfer: reads the vocabulary of a GGUF file and tokenizes / detokenizes exactly like
// the llama.cpp tree that is the reference for the file's pre-tokenizer (see README.md: "Exactness"). C++17, standard
// library only. All methods of a loaded Tokenizer are const and keep no hidden state: concurrent calls from any number
// of threads are safe. A StreamDecoder is per stream (not shared between threads).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace otok {

using token = int32_t;
constexpr token NO_TOKEN = -1;

// token attributes, same bit values as llama.h's llama_token_attr
enum Attr : uint32_t {
    ATTR_UNDEFINED = 0,
    ATTR_UNKNOWN = 1u << 0,
    ATTR_UNUSED = 1u << 1,
    ATTR_NORMAL = 1u << 2,
    ATTR_CONTROL = 1u << 3,  // a "special" token: rendered only on request, matched in text only when parse_special
    ATTR_USER_DEFINED = 1u << 4,  // an added token that is not special: always matched in text and always rendered
    ATTR_BYTE = 1u << 5,
    ATTR_NORMALIZED = 1u << 6,
    ATTR_LSTRIP = 1u << 7,
    ATTR_RSTRIP = 1u << 8,
    ATTR_SINGLE_WORD = 1u << 9,
};

// special-token roles (the ids llama.cpp keeps per vocabulary); NO_TOKEN when the file has none
enum class Role { BOS, EOS, EOT, EOM, UNK, SEP, PAD, MASK, NL, FIM_PRE, FIM_SUF, FIM_MID, FIM_PAD, FIM_REP, FIM_SEP };

struct LoadOptions {
    // Default (false): split words exactly like the reference llama.cpp tree. True: for the o200k-family names
    // ("inkling2", "gpt-4o", ...) use the cased o200k splitter (real Unicode letter case, as the publisher's
    // tokenizer.json / tiktoken do) instead of llama.cpp beb9d49's case-insensitive one. No effect on other names.
    // See README "llama.cpp vs the publisher's tokenizer".
    bool publisher_split = false;
};

struct LoadStats {
    double seconds = 0;          // wall time of Tokenizer::load
    size_t file_bytes_read = 0;  // bytes of the GGUF header actually read (the tensors are never touched)
    size_t heap_bytes = 0;       // approximate heap held by the tokenizer
};

class Tokenizer {
public:
    // Reads only the GGUF metadata (header + key/value section) and builds the tokenizer. Returns nullptr and sets
    // *err on failure: unreadable file, no vocabulary, unsupported tokenizer model, or a pre-tokenizer name this
    // library does not implement (never guessed).
    static std::unique_ptr<Tokenizer> load(const std::string& gguf_path, std::string* err = nullptr,
                                           LoadStats* stats = nullptr, const LoadOptions& opt = LoadOptions());
    ~Tokenizer();

    // text -> ids, = llama_tokenize(vocab, text, len, ..., add_special, parse_special).
    //  add_special:   prepend BOS if the vocabulary's add_bos flag is set, append EOS if add_eos is set (nothing else).
    //  parse_special: control (and unknown) tokens written in the text become their single id; when false they are
    //                 tokenized as ordinary text. User-defined (non-special added) tokens are matched in both modes.
    // Input is arbitrary bytes (embedded NULs allowed); invalid UTF-8 bytes are tokenized as U+FFFD, like llama.cpp.
    std::vector<token> tokenize(std::string_view text, bool add_special, bool parse_special) const;

    // id -> bytes, = llama_token_to_piece(vocab, id, buf, n, lstrip = 0, special). special = true renders control
    // and unknown tokens as their text (what the engine streams); false renders them as "". Unused / undefined
    // tokens render as "". Out-of-range ids render as "".
    std::string_view piece(token id) const;    // special = true (cached; valid while the Tokenizer lives)
    std::string piece(token id, bool special) const;

    // ids -> text, = llama_detokenize(vocab, ids, n, ..., remove_special, unparse_special): concatenated pieces
    // (unparse_special as `special` above), remove_special drops a leading BOS / trailing EOS when add_bos / add_eos,
    // then the vocabulary's clean_spaces rules. Bytes are returned as they are (may end inside a UTF-8 character).
    std::string detokenize(const token* ids, size_t n, bool remove_special = false, bool unparse_special = true) const;
    std::string detokenize(const std::vector<token>& ids, bool remove_special = false, bool unparse_special = true) const {
        return detokenize(ids.data(), ids.size(), remove_special, unparse_special);
    }

    int32_t n_vocab() const;                    // number of tokens in tokenizer.ggml.tokens (llama_vocab_n_tokens)
    token special(Role r) const;                // id for a role, NO_TOKEN if none
    token find(std::string_view text) const;    // exact token text -> id (any type), NO_TOKEN if absent
    std::string_view text(token id) const;      // raw token text as stored in the GGUF ("" if out of range)
    uint32_t attr(token id) const;              // Attr bits after llama.cpp's load-time fixups
    bool is_eog(token id) const;                // end-of-generation (llama_vocab_is_eog)
    bool is_control(token id) const { return attr(id) & ATTR_CONTROL; }
    const std::vector<token>& eog_ids() const;  // sorted
    bool add_bos() const;
    bool add_eos() const;
    bool clean_spaces() const;
    const std::string& pre_name() const;        // tokenizer.ggml.pre
    const std::string& model_name() const;      // tokenizer.ggml.model

    struct Impl;
private:
    explicit Tokenizer(std::unique_ptr<Impl> p);
    std::unique_ptr<Impl> p_;
};

// Streaming text of generated ids: push() returns only whole UTF-8 characters and holds back the bytes of an
// incomplete one until the next push; a malformed byte becomes U+FFFD. Byte-for-byte the rule of the engine's
// serve.cuh Utf8 struct (see README.md). One object per stream.
class StreamDecoder {
public:
    explicit StreamDecoder(const Tokenizer& t) : t_(&t) {}
    std::string push(token id) { return push_bytes(t_->piece(id)); }  // piece with special = true
    std::string push_bytes(std::string_view bytes);
    std::string flush();      // end of stream: U+FFFD if bytes are still held back, else ""
    size_t pending() const { return pend_.size(); }
    void reset() { pend_.clear(); }
private:
    const Tokenizer* t_;
    std::string pend_;
};

}  // namespace otok
