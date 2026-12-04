// tok.cpp — see tok.h. The vocabulary setup, special-token partition, BPE and detokenization follow
// llama.cpp src/llama-vocab.cpp (beb9d49; the GigaChat4 PR tree 0541e50e2f is identical in these paths except where
// noted), restricted to BPE vocabularies with the pre-tokenizers listed in pre_config().
#include "tok.h"

#include "pretok.h"
#include "unicode.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace otok {

namespace {

// ------------------------------------------------------------------------------------------------ GGUF metadata
enum GType : uint32_t { G_U8 = 0, G_I8, G_U16, G_I16, G_U32, G_I32, G_F32, G_BOOL, G_STR, G_ARR, G_U64, G_I64, G_F64 };

struct GValue {
    uint32_t type = 0;
    uint64_t u = 0;      // unsigned / bool scalars
    int64_t i = 0;       // signed scalars
    std::string s;       // string scalar
    uint32_t arr_type = 0;
    uint64_t arr_n = 0;
    std::string sbuf;               // string array: concatenated
    std::vector<uint64_t> soff;     // string array: offsets (n + 1)
    std::vector<uint8_t> raw;       // numeric array: little-endian elements
    std::string_view str_at(size_t k) const { return {sbuf.data() + soff[k], (size_t) (soff[k + 1] - soff[k])}; }
};

class Reader {
public:
    explicit Reader(const std::string& path) {
        f_ = fopen(path.c_str(), "rb");
        if (!f_) throw std::runtime_error("cannot open " + path);
        buf_.resize(1 << 20);
    }
    ~Reader() { if (f_) fclose(f_); }
    void read(void* dst, size_t n) {
        char* d = (char*) dst;
        while (n) {
            if (pos_ == len_) refill();
            const size_t k = std::min(n, len_ - pos_);
            memcpy(d, buf_.data() + pos_, k);
            pos_ += k; d += k; n -= k;
        }
    }
    void skip(uint64_t n) {
        while (n) {
            if (pos_ == len_) refill();
            const size_t k = (size_t) std::min<uint64_t>(n, len_ - pos_);
            pos_ += k; n -= k;
        }
    }
    uint32_t u32() { uint32_t v; read(&v, 4); return v; }
    uint64_t u64() { uint64_t v; read(&v, 8); return v; }
    size_t bytes_read() const { return total_; }
private:
    void refill() {
        len_ = fread(buf_.data(), 1, buf_.size(), f_);
        pos_ = 0;
        total_ += len_;
        if (len_ == 0) throw std::runtime_error("GGUF: unexpected end of file in the metadata");
    }
    FILE* f_ = nullptr;
    std::vector<char> buf_;
    size_t pos_ = 0, len_ = 0, total_ = 0;
};

int scalar_size(uint32_t t) {
    switch (t) {
        case G_U8: case G_I8: case G_BOOL: return 1;
        case G_U16: case G_I16: return 2;
        case G_U32: case G_I32: case G_F32: return 4;
        case G_U64: case G_I64: case G_F64: return 8;
    }
    return -1;
}

// reads the key/value section; keeps the keys `want` accepts, skips the rest; never reads the tensor directory
std::map<std::string, GValue> read_gguf_kv(const std::string& path, size_t* bytes_read) {
    Reader r(path);
    char magic[4];
    r.read(magic, 4);
    if (memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file: " + path);
    const uint32_t version = r.u32();
    if (version < 2 || version > 3) throw std::runtime_error("unsupported GGUF version " + std::to_string(version));
    r.u64();  // tensor count
    const uint64_t nkv = r.u64();
    std::map<std::string, GValue> kv;
    auto rstr = [&](std::string& out) { const uint64_t n = r.u64(); out.resize(n); if (n) r.read(&out[0], n); };
    auto want = [](const std::string& k) { return k.rfind("tokenizer.ggml.", 0) == 0 || k == "general.name" || k == "general.architecture"; };
    std::string key;
    for (uint64_t i = 0; i < nkv; ++i) {
        rstr(key);
        const uint32_t t = r.u32();
        const bool keep = want(key);
        GValue v;
        v.type = t;
        if (t == G_STR) {
            if (keep) rstr(v.s); else r.skip(r.u64());
        } else if (t == G_ARR) {
            v.arr_type = r.u32();
            v.arr_n = r.u64();
            if (v.arr_type == G_STR) {
                if (keep) {
                    v.soff.reserve(v.arr_n + 1);
                    v.soff.push_back(0);
                    for (uint64_t j = 0; j < v.arr_n; ++j) {
                        const uint64_t n = r.u64();
                        const size_t at = v.sbuf.size();
                        v.sbuf.resize(at + n);
                        if (n) r.read(&v.sbuf[at], n);
                        v.soff.push_back(v.sbuf.size());
                    }
                } else {
                    for (uint64_t j = 0; j < v.arr_n; ++j) r.skip(r.u64());
                }
            } else {
                const int sz = scalar_size(v.arr_type);
                if (sz < 0) throw std::runtime_error("GGUF: bad array type for " + key);
                if (keep) { v.raw.resize(v.arr_n * sz); if (!v.raw.empty()) r.read(v.raw.data(), v.raw.size()); }
                else r.skip(v.arr_n * sz);
            }
        } else {
            const int sz = scalar_size(t);
            if (sz < 0) throw std::runtime_error("GGUF: bad value type for " + key);
            uint8_t b[8] = {};
            r.read(b, sz);
            switch (t) {
                case G_U8: case G_BOOL: v.u = b[0]; break;
                case G_I8: v.i = (int8_t) b[0]; break;
                case G_U16: { uint16_t x; memcpy(&x, b, 2); v.u = x; break; }
                case G_I16: { int16_t x; memcpy(&x, b, 2); v.i = x; break; }
                case G_U32: { uint32_t x; memcpy(&x, b, 4); v.u = x; break; }
                case G_I32: { int32_t x; memcpy(&x, b, 4); v.i = x; break; }
                case G_U64: { uint64_t x; memcpy(&x, b, 8); v.u = x; break; }
                case G_I64: { int64_t x; memcpy(&x, b, 8); v.i = x; break; }
                default: break;  // floats: not used by the tokenizer
            }
        }
        if (keep) kv[key] = std::move(v);
    }
    if (bytes_read) *bytes_read = r.bytes_read();
    return kv;
}

// ------------------------------------------------------------------------------------------------ hash tables
inline uint64_t hash_bytes(const char* p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) { h ^= (uint8_t) p[i]; h *= 0x100000001b3ull; }
    h ^= h >> 32; h *= 0xd6e8feb86659fd93ull; h ^= h >> 32;
    return h;
}
inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
    return x;
}

// interned byte strings: id -> bytes and bytes -> id
struct StrTable {
    std::string buf;
    std::vector<uint32_t> off{0};
    std::vector<int32_t> slots;
    uint64_t mask = 0;
    size_t size() const { return off.size() - 1; }
    std::string_view get(int32_t id) const { return {buf.data() + off[id], (size_t) (off[id + 1] - off[id])}; }
    void reserve_slots(size_t n) {
        size_t cap = 16;
        while (cap < n * 2) cap <<= 1;
        if (cap <= slots.size()) return;
        slots.assign(cap, -1);
        mask = cap - 1;
        for (size_t id = 0; id < size(); ++id) place((int32_t) id);
    }
    void place(int32_t id) {
        const std::string_view s = get(id);
        uint64_t h = hash_bytes(s.data(), s.size()) & mask;
        while (slots[h] >= 0) h = (h + 1) & mask;
        slots[h] = id;
    }
    int32_t find(std::string_view s) const {
        if (slots.empty()) return -1;
        uint64_t h = hash_bytes(s.data(), s.size()) & mask;
        while (true) {
            const int32_t id = slots[h];
            if (id < 0) return -1;
            if (get(id) == s) return id;
            h = (h + 1) & mask;
        }
    }
    // appends unconditionally (caller checked find)
    int32_t add(std::string_view s) {
        if ((size() + 1) * 2 > slots.size()) reserve_slots(std::max<size_t>(size() + 1, slots.size()));
        buf.append(s.data(), s.size());
        off.push_back((uint32_t) buf.size());
        const int32_t id = (int32_t) size() - 1;
        place(id);
        return id;
    }
    int32_t intern(const std::string& s) { const int32_t id = find(s); return id >= 0 ? id : add(s); }
    size_t heap() const { return buf.capacity() + off.capacity() * 4 + slots.capacity() * 4; }
};

// (left symbol, right symbol) -> (merge rank, merged symbol)
struct PairMap {
    struct Slot { uint64_t key; int32_t rank; int32_t res; };
    std::vector<Slot> slots;
    uint64_t mask = 0;
    size_t n = 0;
    static constexpr uint64_t EMPTY = ~0ull;
    void reserve(size_t want) {
        size_t cap = 16;
        while (cap < want * 2) cap <<= 1;
        slots.assign(cap, Slot{EMPTY, 0, 0});
        mask = cap - 1;
    }
    static uint64_t key(int32_t a, int32_t b) { return ((uint64_t) (uint32_t) a << 32) | (uint32_t) b; }
    // keeps the first insertion (std::unordered_map::emplace in llama.cpp)
    void emplace(int32_t a, int32_t b, int32_t rank, int32_t res) {
        const uint64_t k = key(a, b);
        uint64_t h = hash_u64(k) & mask;
        while (slots[h].key != EMPTY) {
            if (slots[h].key == k) return;
            h = (h + 1) & mask;
        }
        slots[h] = Slot{k, rank, res};
        ++n;
    }
    const Slot* find(int32_t a, int32_t b) const {
        const uint64_t k = key(a, b);
        uint64_t h = hash_u64(k) & mask;
        while (true) {
            const Slot& s = slots[h];
            if (s.key == k) return &s;
            if (s.key == EMPTY) return nullptr;
            h = (h + 1) & mask;
        }
    }
};

inline bool c_isspace(unsigned char c) { return c == ' ' || (c >= 0x09 && c <= 0x0D); }

// per pre-tokenizer settings, as set in llama_vocab::impl::load() for that name (BPE vocabularies)
struct PreConfig {
    Splitter splitter;
    bool clean_spaces;
    bool ignore_merges;
    bool add_bos;
    bool bos_null;  // special_bos_id = LLAMA_TOKEN_NULL
};
bool pre_config(const std::string& pre, PreConfig& c) {
    // beb9d49: "inkling2" -> GPT4O, special_bos_id = NULL, clean_spaces = false, ignore_merges = true
    if (pre == "inkling2") { c = {Splitter::O200K_COLLAPSED, false, true, false, true}; return true; }
    // beb9d49: "gpt-4o", "llama4", "kanana2", "talkie" -> GPT4O, clean_spaces = false
    if (pre == "gpt-4o" || pre == "llama4" || pre == "kanana2" || pre == "talkie") { c = {Splitter::O200K_COLLAPSED, false, false, false, false}; return true; }
    // PR 0541e50e2f: "gigachat4" -> GIGACHAT4 (custom o200k splitter), clean_spaces = false
    if (pre == "gigachat4") { c = {Splitter::O200K_CASED, false, false, false, false}; return true; }
    // beb9d49: "qwen35" -> QWEN35, clean_spaces = false
    if (pre == "qwen35") { c = {Splitter::QWEN35, false, false, false, false}; return true; }
    // llama.cpp 59b7165 (Qwen4): "qwen4" -> QWEN35, ignore_merges = true, clean_spaces = false
    if (pre == "qwen4") { c = {Splitter::QWEN35, false, true, false, false}; return true; }
    return false;
}

}  // namespace

// ================================================================================================ Impl
struct Tokenizer::Impl {
    std::string model, pre, arch, name;
    int32_t n_tokens = 0;
    StrTable syms;                 // [0, n_tokens) = token texts; above: merge strings that are not tokens
    std::vector<uint32_t> attrs;   // per token
    PairMap merges;
    int32_t byte_sym[256];         // symbol of the byte-level character of each byte
    int32_t raw_byte_tok[256];     // token whose text is that single raw byte (byte fallback), -1 if none
    PreConfig cfg{};
    bool add_bos = false, add_eos = false, add_space_prefix = false, clean_spaces = true;
    token role[16];
    std::vector<token> eog;
    std::vector<uint8_t> eog_flag;
    std::vector<token> special_cache;            // llama.cpp cache_special_tokens order
    std::vector<std::vector<int32_t>> first_byte;  // byte -> indices into special_cache (ascending)
    std::string piece_buf;
    std::vector<uint32_t> piece_off;
    std::string empty;

    void load(const std::string& path, LoadStats* st, const LoadOptions& opt);
    void build_specials();
    void build_pieces();
    std::string piece_uncached(token id) const;

    struct Frag { bool is_tok; token tok; size_t off, len; };
    void partition(std::string_view text, bool parse_special, std::vector<Frag>& out) const;
    void bpe_text(std::string_view text, std::vector<token>& out) const;
    void bpe_word(const std::string& bytes, std::vector<token>& out) const;
    std::vector<token> tokenize(std::string_view text, bool add_special, bool parse_special, bool use_specials = true) const;
    std::string_view cached_piece(token id) const {
        return {piece_buf.data() + piece_off[id], (size_t) (piece_off[id + 1] - piece_off[id])};
    }
};

static const char* const k_role_keys[] = {
    "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id", "tokenizer.ggml.unknown_token_id", "tokenizer.ggml.seperator_token_id",
    "tokenizer.ggml.padding_token_id", "tokenizer.ggml.mask_token_id", nullptr /* NL */,
    "tokenizer.ggml.fim_pre_token_id", "tokenizer.ggml.fim_suf_token_id", "tokenizer.ggml.fim_mid_token_id",
    "tokenizer.ggml.fim_pad_token_id", "tokenizer.ggml.fim_rep_token_id", "tokenizer.ggml.fim_sep_token_id",
};

void Tokenizer::Impl::load(const std::string& path, LoadStats* st, const LoadOptions& opt) {
    size_t nread = 0;
    std::map<std::string, GValue> kv = read_gguf_kv(path, &nread);
    if (st) st->file_bytes_read = nread;
    auto get_str = [&](const char* k, std::string& out) -> bool {
        auto it = kv.find(k);
        if (it == kv.end()) return false;
        if (it->second.type != G_STR) throw std::runtime_error(std::string("key ") + k + " has wrong type");
        out = it->second.s;
        return true;
    };
    auto get_bool = [&](const char* k, bool& out) -> bool {
        auto it = kv.find(k);
        if (it == kv.end()) return false;
        if (it->second.type != G_BOOL) throw std::runtime_error(std::string("key ") + k + " has wrong type");
        out = it->second.u != 0;
        return true;
    };
    auto get_u32 = [&](const char* k, uint32_t& out) -> bool {
        auto it = kv.find(k);
        if (it == kv.end()) return false;
        if (it->second.type != G_U32) throw std::runtime_error(std::string("key ") + k + " has wrong type");
        out = (uint32_t) it->second.u;
        return true;
    };
    get_str("general.architecture", arch);
    get_str("general.name", name);
    if (!get_str("tokenizer.ggml.model", model)) throw std::runtime_error("no tokenizer.ggml.model in " + path);
    get_str("tokenizer.ggml.pre", pre);
    if (model != "gpt2") throw std::runtime_error("unsupported tokenizer model '" + model + "' (only gpt2 / BPE is implemented)");
    if (pre.empty()) throw std::runtime_error("no tokenizer.ggml.pre in " + path + " (llama.cpp would fall back to 'default'; not implemented)");
    if (!pre_config(pre, cfg)) throw std::runtime_error("unknown pre-tokenizer '" + pre + "'");
    if (opt.publisher_split && cfg.splitter == Splitter::O200K_COLLAPSED) cfg.splitter = Splitter::O200K_CASED;

    // flags (llama_vocab::impl::load: BPE defaults, then the pre-tokenizer's, then the file's)
    clean_spaces = cfg.clean_spaces;
    add_bos = cfg.add_bos;
    add_eos = false;
    add_space_prefix = false;
    bool remove_extra_ws = false;
    get_bool("tokenizer.ggml.add_space_prefix", add_space_prefix);
    get_bool("tokenizer.ggml.remove_extra_whitespaces", remove_extra_ws);
    get_bool("tokenizer.ggml.clean_spaces", clean_spaces);
    {
        std::string scheme;
        if (get_str("tokenizer.ggml.metaspace.prepend_scheme", scheme) && scheme != "never")
            throw std::runtime_error("metaspace prepend_scheme '" + scheme + "' is not implemented");
    }

    // tokens
    auto itok = kv.find("tokenizer.ggml.tokens");
    if (itok == kv.end() || itok->second.type != G_ARR || itok->second.arr_type != G_STR)
        throw std::runtime_error("cannot find tokenizer vocab in " + path);
    const GValue& toks = itok->second;
    n_tokens = (int32_t) toks.arr_n;
    const int32_t* toktypes = nullptr;
    auto itt = kv.find("tokenizer.ggml.token_type");
    if (itt != kv.end()) {
        if (itt->second.type != G_ARR || itt->second.arr_type != G_I32) throw std::runtime_error("invalid gguf type for tokenizer.ggml.token_type");
        if (itt->second.arr_n < toks.arr_n) throw std::runtime_error("Index out of array bounds for toktypes");
        toktypes = (const int32_t*) itt->second.raw.data();
    }
    syms.buf.reserve(toks.sbuf.size() + toks.sbuf.size() / 2);
    syms.reserve_slots(toks.arr_n * 2);
    attrs.assign(n_tokens, ATTR_NORMAL);
    for (int32_t i = 0; i < n_tokens; ++i) {
        std::string_view w = toks.str_at(i);
        w = w.substr(0, w.find('\0'));  // llama.cpp reads the C string
        std::string tmp;
        if (w.empty()) { tmp = "[EMPTY_" + std::to_string(i) + "]"; w = tmp; }
        if (syms.find(w) >= 0) throw std::runtime_error("duplicate token text at id " + std::to_string(i) + " (llama.cpp aborts)");
        syms.add(w);
        if (toktypes) {
            switch (toktypes[i]) {
                case 2: attrs[i] = ATTR_UNKNOWN; break;
                case 5: attrs[i] = ATTR_UNUSED; break;
                case 1: attrs[i] = ATTR_NORMAL; break;
                case 3: attrs[i] = ATTR_CONTROL; break;
                case 4: attrs[i] = ATTR_USER_DEFINED; break;
                case 6: attrs[i] = ATTR_BYTE; break;
                default: attrs[i] = ATTR_UNDEFINED; break;
            }
        }
    }

    // merges: rank = index; the pair splits at the first space after the first byte; first occurrence wins
    auto im = kv.find("tokenizer.ggml.merges");
    if (im == kv.end()) throw std::runtime_error("cannot find tokenizer merges in model file");
    if (im->second.type != G_ARR || im->second.arr_type != G_STR) throw std::runtime_error("invalid gguf type for tokenizer.ggml.merges");
    {
        const GValue& mg = im->second;
        merges.reserve(mg.arr_n);
        std::string l, r, lr;
        for (uint64_t i = 0; i < mg.arr_n; ++i) {
            std::string_view w = mg.str_at(i);
            w = w.substr(0, w.find('\0'));
            const size_t sep = w.empty() ? std::string_view::npos : w.find(' ', 1);
            if (sep == std::string_view::npos) continue;  // pair ("", ""): no symbol is ever empty
            l.assign(w.data(), sep);
            r.assign(w.data() + sep + 1, w.size() - sep - 1);
            if (l.empty() || r.empty()) continue;      // can never match a (non-empty) symbol
            lr = l + r;
            const int32_t a = syms.intern(l), b = syms.intern(r), c = syms.intern(lr);
            merges.emplace(a, b, (int32_t) i, c);
        }
    }
    for (int b = 0; b < 256; ++b) {
        std::string s;
        uni::append_utf8(s, uni::byte_to_cpt((uint8_t) b));
        byte_sym[b] = syms.intern(s);
        const int32_t t = syms.find(std::string(1, (char) b));
        raw_byte_tok[b] = (t >= 0 && t < n_tokens) ? t : -1;
    }

    // special ids: BPE defaults (bos = eos = 11, the rest none), the pre-tokenizer's, then the file's
    for (token& t : role) t = NO_TOKEN;
    role[(int) Role::BOS] = cfg.bos_null ? NO_TOKEN : 11;
    role[(int) Role::EOS] = 11;
    for (int k = 0; k < 15; ++k) {
        if (!k_role_keys[k]) continue;
        token& id = role[k];
        if (id >= 0 && id >= n_tokens) id = NO_TOKEN;  // default out of range: disabled
        uint32_t v;
        if (!get_u32(k_role_keys[k], v)) continue;
        if (v < (uint32_t) n_tokens) id = (token) v;   // else: llama.cpp keeps the default
    }
    // deprecated FIM keys (applied after, like llama.cpp's list order)
    {
        const std::pair<const char*, Role> dep[] = {{"tokenizer.ggml.prefix_token_id", Role::FIM_PRE},
                                                    {"tokenizer.ggml.suffix_token_id", Role::FIM_SUF},
                                                    {"tokenizer.ggml.middle_token_id", Role::FIM_MID}};
        for (auto& d : dep) {
            uint32_t v;
            if (get_u32(d.first, v) && v < (uint32_t) n_tokens) role[(int) d.second] = (token) v;
        }
    }
    {
        bool b;
        if (get_bool("tokenizer.ggml.add_bos_token", b)) add_bos = b;
        if (get_bool("tokenizer.ggml.add_eos_token", b)) add_eos = b;
    }

    // auto-detect roles by token text (only for roles the file leaves unset). llama.cpp takes the first match in
    // the iteration order of its std::unordered_map<std::string, int>; when a role has several candidates we
    // rebuild that map the same way to get the same order.
    auto text_of = [&](token id) { return syms.get(id); };
    struct RoleList { Role r; std::vector<const char*> texts; };
    const std::vector<RoleList> lists = {
        {Role::EOT, {"<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<EOT>", "_<EOT>", "[EOT]", "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>", "<end_of_utterance>"}},
        {Role::EOM, {"<|eom_id|>"}},
        {Role::FIM_PRE, {"<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "begin\xEF\xBD\x9C>", "<PRE>", "\xE2\x96\x81<PRE>", "<|code_prefix|>", "<|prefix|>", "<|plamo:fim_prefix|>"}},
        {Role::FIM_SUF, {"<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "hole\xEF\xBD\x9C>", "<SUF>", "\xE2\x96\x81<SUF>", "<|code_suffix|>", "<|suffix|>", "<|plamo:fim_suffix|>"}},
        {Role::FIM_MID, {"<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "end\xEF\xBD\x9C>", "<MID>", "\xE2\x96\x81<MID>", "<|code_middle|>", "<|middle|>", "<|plamo:fim_middle|>"}},
        {Role::FIM_PAD, {"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"}},
        {Role::FIM_REP, {"<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"}},
        {Role::FIM_SEP, {"<|file_sep|>", "<|plamo:file_separator|>"}},
    };
    std::vector<token> iter_order;  // built lazily
    for (const RoleList& rl : lists) {
        token& id = role[(int) rl.r];
        if (id != NO_TOKEN) continue;
        std::vector<token> cands;
        for (const char* t : rl.texts) { const int32_t x = syms.find(t); if (x >= 0 && x < n_tokens) cands.push_back(x); }
        if (cands.empty()) continue;
        token pick = cands[0];
        if (cands.size() > 1) {
            if (iter_order.empty()) {
                std::unordered_map<std::string, int> m;
                m.reserve(n_tokens);
                for (int32_t i = 0; i < n_tokens; ++i) m[std::string(text_of(i))] = i;
                for (auto& e : m) iter_order.push_back(e.second);
            }
            for (token t : iter_order)
                if (std::find(cands.begin(), cands.end(), t) != cands.end()) { pick = t; break; }
        }
        id = pick;
        attrs[id] |= ATTR_CONTROL;
    }
    // control tokens whose text contains "unused" are unused
    for (int32_t i = 0; i < n_tokens; ++i)
        if ((attrs[i] & ATTR_CONTROL) && !(attrs[i] & ATTR_UNUSED) && text_of(i).find("unused") != std::string_view::npos)
            attrs[i] |= ATTR_UNUSED;

    // end-of-generation set
    std::set<token> eogs;
    for (Role r : {Role::FIM_PAD, Role::FIM_REP, Role::FIM_SEP}) if (role[(int) r] != NO_TOKEN) eogs.insert(role[(int) r]);
    static const char* const eog_texts[] = {
        "<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>",
        "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>",
        "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>",
        "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>", "[e~[", "<|ifm|im_end|>"};
    for (const char* t : eog_texts) {
        const int32_t x = syms.find(t);
        if (x >= 0 && x < n_tokens) { eogs.insert(x); attrs[x] |= ATTR_CONTROL; }
    }
    // gpt-oss: always render these
    for (const char* t : {"<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"}) {
        const int32_t x = syms.find(t);
        if (x >= 0 && x < n_tokens) attrs[x] = ATTR_USER_DEFINED;
    }
    for (Role r : {Role::EOS, Role::EOT, Role::EOM}) if (role[(int) r] != NO_TOKEN) eogs.insert(role[(int) r]);
    {
        bool has_return = false, has_call = false, has_end = false, has_flush = false;
        token end_id = NO_TOKEN;
        for (token t : eogs) {
            if (t < 0 || t >= n_tokens) continue;
            const std::string_view s = text_of(t);
            if (s == "<|return|>") has_return = true;
            else if (s == "<|call|>" || s == "<|calls|>") has_call = true;
            else if (s == "<|flush|>") has_flush = true;
            else if (s == "<|end|>") { has_end = true; end_id = t; }
        }
        if ((has_return && has_call && has_end) || (has_call && has_flush && has_end)) { eogs.erase(end_id); attrs[end_id] = ATTR_USER_DEFINED; }
    }
    {
        bool has_normal_s_marker = syms.find("<rfl:parameter name=\"") >= 0 && syms.find("<rfl:parameter name=\"") < n_tokens;
        bool has_s = false;
        token s_id = NO_TOKEN;
        for (token t : eogs) {
            if (t < 0 || t >= n_tokens) continue;
            const std::string_view s = text_of(t);
            if (s == "<|tool_response>" || s == "<|plamo:eos|>") has_normal_s_marker = true;
            else if (s == "</s>") { has_s = true; s_id = t; }
        }
        if (has_normal_s_marker && has_s) { eogs.erase(s_id); attrs[s_id] = ATTR_NORMAL; }
    }
    eog.assign(eogs.begin(), eogs.end());
    eog_flag.assign(n_tokens, 0);
    for (token t : eog) if (t >= 0 && t < n_tokens) eog_flag[t] = 1;

    build_specials();
    build_pieces();

    // per-token attributes by model name (llama.cpp sets these after the caches; they affect only the partition)
    {
        std::string lname = name;
        for (char& ch : lname) ch = (char) std::tolower((unsigned char) ch);
        auto set_attr = [&](const char* t, uint32_t a, bool v) {
            const int32_t x = syms.find(t);
            if (x < 0 || x >= n_tokens) throw std::runtime_error(std::string("token ") + t + " missing (llama.cpp throws)");
            attrs[x] = v ? (attrs[x] | a) : (attrs[x] & ~a);
        };
        auto contains = [](const std::string& s, std::initializer_list<const char*> l) {
            for (const char* x : l) if (s.find(x) != std::string::npos) return true;
            return false;
        };
        if (contains(pre, {"jina-v2-de", "jina-v2-es", "jina-v2-code", "mmbert"}) || contains(arch, {"nomic-bert-moe", "jina-bert-v3"})) {
            if (syms.find("<mask>") >= 0) set_attr("<mask>", ATTR_LSTRIP, true);
        } else if (contains(lname, {"phi-3", "phi3"})) {
            for (token t : special_cache) attrs[t] |= ATTR_RSTRIP;
            set_attr("</s>", ATTR_RSTRIP, true);
            for (const char* t : {"<unk>", "<s>", "<|endoftext|>"}) set_attr(t, ATTR_RSTRIP, false);
        } else if (contains(lname, {"modern-bert"})) {
            if (syms.find("[MASK]") >= 0) set_attr("[MASK]", ATTR_LSTRIP, true);
        }
    }

    // newline token: tokenize("\n") before any special token is known
    {
        const std::vector<token> nl = tokenize("\n", false, false, /*use_specials=*/false);
        role[(int) Role::NL] = nl.empty() ? role[(int) Role::PAD] : nl[0];
    }
    (void) remove_extra_ws;  // read like llama.cpp; only SPM vocabularies use it
}

void Tokenizer::Impl::build_specials() {
    special_cache.clear();
    for (token id = 0; id < n_tokens; ++id)
        if (attrs[id] & (ATTR_CONTROL | ATTR_USER_DEFINED | ATTR_UNKNOWN)) special_cache.push_back(id);
    // same call as llama.cpp (std::sort is not stable: equal lengths keep the order this library produces, which
    // is the order llama.cpp gets with the same standard library; see README)
    std::sort(special_cache.begin(), special_cache.end(),
              [&](token a, token b) { return syms.get(a).size() > syms.get(b).size(); });
    first_byte.assign(256, {});
    for (size_t k = 0; k < special_cache.size(); ++k) {
        const std::string_view s = syms.get(special_cache[k]);
        first_byte[(uint8_t) s[0]].push_back((int32_t) k);
    }
}

std::string Tokenizer::Impl::piece_uncached(token id) const {
    const uint32_t a = attrs[id];
    const std::string_view text = syms.get(id);
    if (a & (ATTR_UNKNOWN | ATTR_CONTROL | ATTR_USER_DEFINED)) return std::string(text);
    if (a & ATTR_NORMAL) {
        // llama_decode_text
        std::string out;
        std::vector<uint32_t> cpts;
        uni::decode(text, cpts);
        for (uint32_t c : cpts) {
            const int b = uni::cpt_to_byte(c);
            if (b >= 0) { out.push_back((char) b); continue; }
            std::string u;
            uni::append_utf8(u, c);
            out += "[UNK_BYTE_0x";
            char hx[3];
            for (unsigned char ch : u) { snprintf(hx, sizeof hx, "%02x", ch); out += hx; }
            out.append(text.data(), text.size());
            out += "]";
        }
        return out;
    }
    if (a & ATTR_BYTE) {
        if (text.size() < 3) return std::string();
        const std::string hex(text.substr(3, 2));
        return std::string(1, (char) strtol(hex.c_str(), nullptr, 16));
    }
    return std::string();
}

void Tokenizer::Impl::build_pieces() {
    piece_off.assign(1, 0);
    piece_off.reserve(n_tokens + 1);
    piece_buf.clear();
    for (token id = 0; id < n_tokens; ++id) {
        piece_buf += piece_uncached(id);
        piece_off.push_back((uint32_t) piece_buf.size());
    }
    piece_buf.shrink_to_fit();
}

// llama_vocab::impl::tokenizer_st_partition, computed from the occurrences instead of rescanning the text once per
// special token: for each special token in priority order, its occurrences from left to right are taken when the
// whole occurrence still lies in unconsumed text (exactly the fragments llama.cpp would still search).
void Tokenizer::Impl::partition(std::string_view text, bool parse_special, std::vector<Frag>& out) const {
    out.clear();
    const size_t n = text.size();
    struct Occ { int32_t k; uint32_t pos; };
    std::vector<Occ> occ;
    const unsigned char* u = (const unsigned char*) text.data();
    for (size_t i = 0; i < n; ++i) {
        const std::vector<int32_t>& g = first_byte[u[i]];
        if (g.empty()) continue;
        for (int32_t k : g) {
            const token id = special_cache[k];
            if (!parse_special && (attrs[id] & (ATTR_CONTROL | ATTR_UNKNOWN))) continue;
            const std::string_view s = syms.get(id);
            if (s.size() <= n - i && memcmp(u + i, s.data(), s.size()) == 0) occ.push_back({k, (uint32_t) i});
        }
    }
    if (occ.empty()) { out.push_back({false, NO_TOKEN, 0, n}); return; }
    std::stable_sort(occ.begin(), occ.end(), [](const Occ& a, const Occ& b) { return a.k < b.k; });
    std::vector<uint8_t> state(n, 0);  // 0 free text, 1 token, 2 removed by lstrip/rstrip
    struct Hit { size_t pos, len; token id; };
    std::vector<Hit> hits;
    for (const Occ& o : occ) {
        const token id = special_cache[o.k];
        const size_t len = syms.get(id).size(), p = o.pos;
        bool free = true;
        for (size_t j = p; j < p + len; ++j) if (state[j]) { free = false; break; }
        if (!free) continue;
        for (size_t j = p; j < p + len; ++j) state[j] = 1;
        hits.push_back({p, len, id});
        if (attrs[id] & ATTR_LSTRIP)
            for (size_t j = p; j > 0 && state[j - 1] == 0 && c_isspace(u[j - 1]); --j) state[j - 1] = 2;
        if ((attrs[id] & ATTR_RSTRIP) && p + len < n && state[p + len] == 0)
            for (size_t j = p + len; j < n && state[j] == 0 && c_isspace(u[j]); ++j) state[j] = 2;
    }
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.pos < b.pos; });
    size_t h = 0, i = 0;
    while (i < n) {
        if (h < hits.size() && hits[h].pos == i) { out.push_back({true, hits[h].id, i, hits[h].len}); i += hits[h].len; ++h; continue; }
        if (state[i] == 2) { ++i; continue; }
        size_t j = i;
        while (j < n && state[j] == 0) ++j;
        out.push_back({false, NO_TOKEN, i, j - i});
        i = j;
    }
}

// one pre-tokenized word (raw UTF-8 bytes) -> ids: llm_tokenizer_bpe_session::tokenize for that word
void Tokenizer::Impl::bpe_word(const std::string& bytes, std::vector<token>& out) const {
    const size_t n = bytes.size();
    const unsigned char* b = (const unsigned char*) bytes.data();
    if (cfg.ignore_merges) {
        std::string enc;
        enc.reserve(n * 2);
        for (size_t i = 0; i < n; ++i) uni::append_utf8(enc, uni::byte_to_cpt(b[i]));
        const int32_t t = syms.find(enc);
        if (t >= 0 && t < n_tokens) { out.push_back(t); return; }
    }
    struct Sym { int32_t sym, prev, next; };
    struct Big { int32_t rank, left, right, lsym, rsym, res; };
    struct Cmp { bool operator()(const Big& l, const Big& r) const { return l.rank > r.rank || (l.rank == r.rank && l.left > r.left); } };
    std::vector<Sym> s(n);
    for (size_t i = 0; i < n; ++i) s[i] = {byte_sym[b[i]], (int32_t) i - 1, i + 1 == n ? -1 : (int32_t) i + 1};
    std::priority_queue<Big, std::vector<Big>, Cmp> q;
    auto add = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) return;
        const PairMap::Slot* m = merges.find(s[l].sym, s[r].sym);
        if (!m) return;
        q.push({m->rank, l, r, s[l].sym, s[r].sym, m->res});
    };
    for (size_t i = 1; i < n; ++i) add((int32_t) i - 1, (int32_t) i);
    while (!q.empty()) {
        const Big g = q.top();
        q.pop();
        Sym& L = s[g.left];
        Sym& R = s[g.right];
        if (L.sym != g.lsym || R.sym != g.rsym) continue;  // stale (a side was merged since)
        L.sym = g.res;
        R.sym = -1;
        L.next = R.next;
        if (R.next >= 0) s[R.next].prev = g.left;
        add(L.prev, g.left);
        add(g.left, L.next);
    }
    for (int32_t i = 0; i != -1; i = s[i].next) {
        const int32_t sy = s[i].sym;
        if (sy < n_tokens) { out.push_back(sy); continue; }
        for (unsigned char ch : syms.get(sy)) if (raw_byte_tok[ch] >= 0) out.push_back(raw_byte_tok[ch]);
    }
}

void Tokenizer::Impl::bpe_text(std::string_view text, std::vector<token>& out) const {
    std::vector<uint32_t> cpts, lens;
    uni::decode(text, cpts);
    split_words(cfg.splitter, cpts.data(), cpts.size(), lens);
    std::string word;
    size_t at = 0;
    for (uint32_t len : lens) {
        word.clear();
        for (size_t i = at; i < at + len; ++i) uni::append_utf8(word, cpts[i]);
        at += len;
        if (word.size() == 1) {  // fast path, same result: a single byte symbol
            const int32_t sy = byte_sym[(unsigned char) word[0]];
            if (sy < n_tokens) { out.push_back(sy); continue; }
        }
        bpe_word(word, out);
    }
}

std::vector<token> Tokenizer::Impl::tokenize(std::string_view text, bool add_special, bool parse_special, bool use_specials) const {
    std::vector<token> out;
    out.reserve(text.size() / 3 + 4);
    if (add_special && add_bos && role[(int) Role::BOS] != NO_TOKEN) out.push_back(role[(int) Role::BOS]);
    if (!text.empty()) {
        if (!use_specials) {
            bpe_text(text, out);
        } else {
            std::vector<Frag> frags;
            partition(text, parse_special, frags);
            for (const Frag& f : frags) {
                if (f.is_tok) out.push_back(f.tok);
                else bpe_text(text.substr(f.off, f.len), out);
            }
        }
    }
    if (add_special && add_eos && role[(int) Role::EOS] != NO_TOKEN) out.push_back(role[(int) Role::EOS]);
    return out;
}

// ================================================================================================ Tokenizer
Tokenizer::Tokenizer(std::unique_ptr<Impl> p) : p_(std::move(p)) {}
Tokenizer::~Tokenizer() = default;

std::unique_ptr<Tokenizer> Tokenizer::load(const std::string& path, std::string* err, LoadStats* st, const LoadOptions& opt) {
    const auto t0 = std::chrono::steady_clock::now();
    try {
        auto impl = std::make_unique<Impl>();
        impl->load(path, st, opt);
        if (st) {
            st->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const Impl& I = *impl;
            size_t h = I.syms.heap() + I.attrs.capacity() * 4 + I.merges.slots.capacity() * sizeof(PairMap::Slot) +
                       I.piece_buf.capacity() + I.piece_off.capacity() * 4 + I.eog_flag.capacity() + I.special_cache.capacity() * 4;
            st->heap_bytes = h;
        }
        return std::unique_ptr<Tokenizer>(new Tokenizer(std::move(impl)));
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return nullptr;
    }
}

std::vector<token> Tokenizer::tokenize(std::string_view text, bool add_special, bool parse_special) const {
    return p_->tokenize(text, add_special, parse_special);
}

std::string_view Tokenizer::piece(token id) const {
    if (id < 0 || id >= p_->n_tokens) return {};
    return p_->cached_piece(id);
}

std::string Tokenizer::piece(token id, bool special) const {
    if (id < 0 || id >= p_->n_tokens) return {};
    if (!special && (p_->attrs[id] & (ATTR_UNKNOWN | ATTR_CONTROL))) return {};
    return std::string(p_->cached_piece(id));
}

std::string Tokenizer::detokenize(const token* ids, size_t n, bool remove_special, bool unparse_special) const {
    const Impl& I = *p_;
    bool remove_space = I.add_space_prefix;
    if (remove_special && I.add_bos && n > 0 && ids[0] == I.role[(int) Role::BOS]) { remove_space = false; ++ids; --n; }
    if (remove_special && I.add_eos && n > 0 && ids[n - 1] == I.role[(int) Role::EOS]) --n;
    std::string text;
    for (size_t i = 0; i < n; ++i) {
        const token id = ids[i];
        std::string_view p;
        if (id >= 0 && id < I.n_tokens && (unparse_special || !(I.attrs[id] & (ATTR_UNKNOWN | ATTR_CONTROL)))) p = I.cached_piece(id);
        if (remove_space && !p.empty() && p[0] == ' ') p.remove_prefix(1);
        remove_space = false;
        text.append(p.data(), p.size());
    }
    if (I.clean_spaces && !text.empty()) {
        // the three passes of llama_vocab::impl::detokenize
        std::string& t = text;
        int32_t total = (int32_t) t.size();
        const int32_t total1 = total;
        total = total ? 1 : 0;
        for (int32_t i = 1; i < total1; ++i) {
            const char x = t[i];
            if (t[i - 1] == ' ' && (x == '?' || x == '!' || x == '.' || x == ',')) total--;
            t[total++] = x;
        }
        const int32_t total2 = total;
        total = total ? 1 : 0;
        for (int32_t i = 1; i < total2; ++i) {
            const char x = t[i];
            if (x == '\'' && i + 1 < total2 && t[i - 1] == ' ' && t[i + 1] == ' ') { total--; t[++i] = '\0'; }
            t[total++] = x;
        }
        const int32_t total3 = total;
        total = total ? 1 : 0;
        for (int32_t i = 1; i < total3; ++i) {
            const char x = t[i];
            if (t[i - 1] == ' ' && x == '\'' && i + 1 < total3) {
                const char x1 = t[i + 1];
                if (x1 == 't' || x1 == 'd') {
                } else if (x1 == 's' || x1 == 'm') {
                    total--;
                } else if (i + 2 < total3) {
                    const char x2 = t[i + 2];
                    if ((x1 == 'r' && x2 == 'e') || (x1 == 'v' && x2 == 'e')) total--;
                }
            }
            t[total++] = x;
        }
        t.resize(total);
    }
    return text;
}

int32_t Tokenizer::n_vocab() const { return p_->n_tokens; }
token Tokenizer::special(Role r) const { return p_->role[(int) r]; }
token Tokenizer::find(std::string_view text) const {
    const int32_t t = p_->syms.find(text);
    return t >= 0 && t < p_->n_tokens ? t : NO_TOKEN;
}
std::string_view Tokenizer::text(token id) const {
    if (id < 0 || id >= p_->n_tokens) return {};
    return p_->syms.get(id);
}
uint32_t Tokenizer::attr(token id) const { return id >= 0 && id < p_->n_tokens ? p_->attrs[id] : 0; }
bool Tokenizer::is_eog(token id) const { return id >= 0 && id < p_->n_tokens && p_->eog_flag[id]; }
const std::vector<token>& Tokenizer::eog_ids() const { return p_->eog; }
bool Tokenizer::add_bos() const { return p_->add_bos; }
bool Tokenizer::add_eos() const { return p_->add_eos; }
bool Tokenizer::clean_spaces() const { return p_->clean_spaces; }
const std::string& Tokenizer::pre_name() const { return p_->pre; }
const std::string& Tokenizer::model_name() const { return p_->model; }

// ================================================================================================ StreamDecoder
// serve.cuh Utf8::push / flush, statement for statement
std::string StreamDecoder::push_bytes(std::string_view bytes) {
    static constexpr const char* REPL = "\xEF\xBF\xBD";
    pend_.append(bytes.data(), bytes.size());
    std::string out;
    size_t i = 0;
    while (i < pend_.size()) {
        const unsigned char c = pend_[i];
        const int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (len == 0) { out += REPL; ++i; continue; }
        bool ok = true;
        const size_t have = std::min(pend_.size() - i, (size_t) len);
        for (size_t j = 1; j < have; ++j) if ((pend_[i + j] & 0xC0) != 0x80) ok = false;
        if (!ok) { out += REPL; ++i; continue; }
        if (have < (size_t) len) break;
        out.append(pend_, i, len);
        i += len;
    }
    pend_.erase(0, i);
    return out;
}

std::string StreamDecoder::flush() {
    std::string o = pend_.empty() ? "" : "\xEF\xBF\xBD";
    pend_.clear();
    return o;
}

}  // namespace otok
