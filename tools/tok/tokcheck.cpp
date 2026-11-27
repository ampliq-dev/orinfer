// tokcheck.cpp — differential test of the native tokenizer (engine/tok) against llama.cpp's libllama (the reference
// tree it is linked with), in one process, both loading the same GGUF vocab-only.
//
//   tokcheck <gguf> vocab                          every id: piece (special on/off), attributes, EOG, roles, flags
//   tokcheck <gguf> corpus <records.bin> [dir]     every record: tokenize in 4 modes, detokenize 4 ways, streaming
//   tokcheck <gguf> specials [dir]                 generated: every special / added token in every position
//   tokcheck <gguf> fuzz <seed> <seconds> [dir]    random inputs and random id sequences for a fixed time
//   tokcheck <gguf> bench <records.bin>            timing of both on each record (no comparison)
//
// records.bin: concatenated [uint32 length][bytes]. Mismatches are written to <dir> (default: no files) and counted;
// the exit status is 1 if any mismatch was found. Everything runs on a thread with a 4 GB stack: llama.cpp's std::regex
// path recurses once per character of a pre-token (it overflows an 8 MB stack near 26k characters), so the reference
// is given room to answer; see README "Not covered".
#include "../../engine/tok/tok.h"
#include "utf8_oracle.h"

#include "llama.h"

#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

void quiet_log(ggml_log_level, const char*, void*) {}

struct Ref {
    llama_model* m = nullptr;
    const llama_vocab* v = nullptr;
    bool load(const char* path) {
        llama_log_set(quiet_log, nullptr);
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.vocab_only = true;
        mp.n_gpu_layers = 0;
        m = llama_model_load_from_file(path, mp);
        if (!m) return false;
        v = llama_model_get_vocab(m);
        return true;
    }
    std::vector<int> tok(const std::string& s, bool add, bool parse) const {
        std::vector<llama_token> t(s.size() + 16);
        int n = llama_tokenize(v, s.data(), (int) s.size(), t.data(), (int) t.size(), add, parse);
        if (n < 0) { t.resize(-n); n = llama_tokenize(v, s.data(), (int) s.size(), t.data(), (int) t.size(), add, parse); }
        t.resize(n);
        return std::vector<int>(t.begin(), t.end());
    }
    std::string piece(int id, bool special) const {
        char buf[256];
        int n = llama_token_to_piece(v, id, buf, sizeof buf, 0, special);
        if (n >= 0) return std::string(buf, n);
        std::string b(-n, '\0');
        n = llama_token_to_piece(v, id, &b[0], (int) b.size(), 0, special);
        return b.substr(0, n);
    }
    std::string detok(const std::vector<int>& ids, bool rs, bool us) const {
        std::string out(ids.size() * 8 + 64, '\0');
        int n = llama_detokenize(v, ids.data(), (int) ids.size(), &out[0], (int) out.size(), rs, us);
        if (n < 0) { out.resize(-n); n = llama_detokenize(v, ids.data(), (int) ids.size(), &out[0], (int) out.size(), rs, us); }
        out.resize(n);
        return out;
    }
    int n_vocab() const { return llama_vocab_n_tokens(v); }
};

std::vector<std::string> read_records(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<std::string> out;
    if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
    while (true) {
        uint32_t n;
        if (!f.read((char*) &n, 4)) break;
        std::string s(n, '\0');
        if (n && !f.read(&s[0], n)) { fprintf(stderr, "truncated record in %s\n", path); exit(2); }
        out.push_back(std::move(s));
    }
    return out;
}

std::string hexdump(const std::string& s, size_t max = 400) {
    std::string o;
    char b[4];
    for (size_t i = 0; i < s.size() && i < max; ++i) { snprintf(b, sizeof b, "%02x", (unsigned char) s[i]); o += b; }
    if (s.size() > max) o += "...";
    return o;
}

struct Checker {
    const Ref& ref;
    const otok::Tokenizer& tk;
    std::string dir;
    // counters
    size_t inputs = 0, bytes = 0, tokens[4] = {0, 0, 0, 0}, mm_tok[4] = {0, 0, 0, 0};
    size_t detok_cases = 0, mm_detok = 0, stream_steps = 0, mm_stream = 0, id_seqs = 0;
    size_t dumped = 0;

    void dump(const char* kind, const std::string& input, const std::string& note) {
        if (dir.empty() || dumped >= 200) return;
        const std::string fn = dir + "/mm_" + std::to_string(dumped++) + "_" + kind;
        std::ofstream(fn + ".bin", std::ios::binary).write(input.data(), input.size());
        std::ofstream(fn + ".txt") << note << "\n";
    }

    static std::string ids_str(const std::vector<int>& v, size_t at, size_t span = 6) {
        std::string s;
        const size_t a = at > span ? at - span : 0;
        for (size_t i = a; i < v.size() && i < at + span; ++i) s += (i == at ? "[" : "") + std::to_string(v[i]) + (i == at ? "] " : " ");
        return s;
    }

    // tokenize in the four modes; returns the (add_special, parse_special) = (1,1) and (0,0) ids
    void check_text(const std::string& s, std::vector<int>* ids11 = nullptr, std::vector<int>* ids00 = nullptr) {
        ++inputs;
        bytes += s.size();
        for (int mode = 0; mode < 4; ++mode) {
            const bool add = mode & 1, parse = mode & 2;
            const std::vector<int> r = ref.tok(s, add, parse);
            const std::vector<int32_t> m32 = tk.tokenize(s, add, parse);
            const std::vector<int> m(m32.begin(), m32.end());
            tokens[mode] += r.size();
            if (r != m) {
                ++mm_tok[mode];
                size_t at = 0;
                while (at < r.size() && at < m.size() && r[at] == m[at]) ++at;
                const std::string note = "tokenize add_special=" + std::to_string(add) + " parse_special=" + std::to_string(parse) +
                                         " len=" + std::to_string(s.size()) + " first diff at " + std::to_string(at) +
                                         "\n ref: " + ids_str(r, at) + "\n nat: " + ids_str(m, at) + "\n hex: " + hexdump(s);
                if (mm_tok[0] + mm_tok[1] + mm_tok[2] + mm_tok[3] <= 5) fprintf(stderr, "MISMATCH %s\n", note.c_str());
                dump("tok", s, note);
            }
            if (mode == 3 && ids11) *ids11 = r;
            if (mode == 0 && ids00) *ids00 = r;
        }
    }

    void check_ids(const std::vector<int>& ids, const std::string& ctx) {
        ++id_seqs;
        const std::vector<int32_t> ids32(ids.begin(), ids.end());
        for (int k = 0; k < 4; ++k) {
            const bool rs = k & 1, us = k & 2;
            const std::string r = ref.detok(ids, rs, us), m = tk.detokenize(ids32, rs, us);
            ++detok_cases;
            if (r != m) {
                ++mm_detok;
                const std::string note = "detokenize remove_special=" + std::to_string(rs) + " unparse_special=" + std::to_string(us) +
                                         " n=" + std::to_string(ids.size()) + "\n ref: " + hexdump(r) + "\n nat: " + hexdump(m) + "\n ctx: " + ctx;
                if (mm_detok <= 5) fprintf(stderr, "MISMATCH %s\n", note.c_str());
                std::string blob;
                for (int x : ids) blob.append((const char*) &x, 4);
                dump("detok", blob, note);
            }
        }
        // streaming: the engine pushes piece(id, special = true) of each id into Utf8
        oracle::Utf8 o;
        otok::StreamDecoder d(tk);
        bool bad = false;
        for (size_t i = 0; i < ids.size() && !bad; ++i) {
            ++stream_steps;
            const std::string a = o.push(ref.piece(ids[i], true)), b = d.push(ids[i]);
            if (a != b) bad = true;
        }
        if (!bad && o.flush() != d.flush()) bad = true;
        if (bad) {
            ++mm_stream;
            std::string blob;
            for (int x : ids) blob.append((const char*) &x, 4);
            dump("stream", blob, "stream mismatch, ctx: " + ctx);
        }
    }

    size_t mismatches() const { return mm_tok[0] + mm_tok[1] + mm_tok[2] + mm_tok[3] + mm_detok + mm_stream; }

    void report(const char* what) const {
        printf("%s: inputs %zu, bytes %zu, tokens(add,parse) 00:%zu 10:%zu 01:%zu 11:%zu\n", what, inputs, bytes, tokens[0], tokens[1], tokens[2], tokens[3]);
        printf("%s: tokenize mismatches 00:%zu 10:%zu 01:%zu 11:%zu | detokenize cases %zu mismatches %zu | id sequences %zu, stream steps %zu, stream mismatches %zu\n",
               what, mm_tok[0], mm_tok[1], mm_tok[2], mm_tok[3], detok_cases, mm_detok, id_seqs, stream_steps, mm_stream);
        printf("%s: TOTAL MISMATCHES %zu\n", what, mismatches());
    }
};

// ------------------------------------------------------------------------------------------------ vocab
int cmd_vocab(const Ref& ref, const otok::Tokenizer& tk) {
    size_t bad = 0;
    const int n = ref.n_vocab();
    printf("n_vocab ref %d native %d\n", n, tk.n_vocab());
    if (n != tk.n_vocab()) ++bad;
    size_t pieces = 0;
    for (int id = 0; id < n; ++id) {
        for (int sp = 0; sp < 2; ++sp) {
            const std::string r = ref.piece(id, sp), m = tk.piece(id, sp);
            ++pieces;
            if (r != m) { if (bad < 10) fprintf(stderr, "piece %d special=%d ref %s nat %s\n", id, sp, hexdump(r).c_str(), hexdump(m).c_str()); ++bad; }
        }
        if ((uint32_t) llama_vocab_get_attr(ref.v, id) != tk.attr(id)) { if (bad < 10) fprintf(stderr, "attr %d ref %u nat %u\n", id, (unsigned) llama_vocab_get_attr(ref.v, id), tk.attr(id)); ++bad; }
        if (llama_vocab_is_eog(ref.v, id) != tk.is_eog(id)) { fprintf(stderr, "eog %d\n", id); ++bad; }
        if (llama_vocab_is_control(ref.v, id) != tk.is_control(id)) { fprintf(stderr, "control %d\n", id); ++bad; }
        if (std::string(llama_vocab_get_text(ref.v, id)) != std::string(tk.text(id))) { fprintf(stderr, "text %d\n", id); ++bad; }
        // a single id through detokenize and the stream
        const std::vector<int> one{id};
        const std::vector<int32_t> one32{id};
        for (int k = 0; k < 4; ++k) if (ref.detok(one, k & 1, k & 2) != tk.detokenize(one32, k & 1, k & 2)) { fprintf(stderr, "detok single %d k=%d\n", id, k); ++bad; }
    }
    using otok::Role;
    const std::pair<const char*, std::pair<int, int>> roles[] = {
        {"bos", {llama_vocab_bos(ref.v), tk.special(Role::BOS)}}, {"eos", {llama_vocab_eos(ref.v), tk.special(Role::EOS)}},
        {"eot", {llama_vocab_eot(ref.v), tk.special(Role::EOT)}}, {"sep", {llama_vocab_sep(ref.v), tk.special(Role::SEP)}},
        {"nl", {llama_vocab_nl(ref.v), tk.special(Role::NL)}}, {"pad", {llama_vocab_pad(ref.v), tk.special(Role::PAD)}},
        {"fim_pre", {llama_vocab_fim_pre(ref.v), tk.special(Role::FIM_PRE)}}, {"fim_suf", {llama_vocab_fim_suf(ref.v), tk.special(Role::FIM_SUF)}},
        {"fim_mid", {llama_vocab_fim_mid(ref.v), tk.special(Role::FIM_MID)}}, {"fim_pad", {llama_vocab_fim_pad(ref.v), tk.special(Role::FIM_PAD)}},
        {"fim_rep", {llama_vocab_fim_rep(ref.v), tk.special(Role::FIM_REP)}}, {"fim_sep", {llama_vocab_fim_sep(ref.v), tk.special(Role::FIM_SEP)}},
        {"add_bos", {llama_vocab_get_add_bos(ref.v), tk.add_bos()}}, {"add_eos", {llama_vocab_get_add_eos(ref.v), tk.add_eos()}},
    };
    for (auto& r : roles) {
        printf("  %-8s ref %7d native %7d%s\n", r.first, r.second.first, r.second.second, r.second.first == r.second.second ? "" : "  MISMATCH");
        if (r.second.first != r.second.second) ++bad;
    }
    printf("eog ids:");
    for (int t : tk.eog_ids()) printf(" %d", t);
    printf("\nvocab: %zu pieces compared, %zu mismatches\n", pieces, bad);
    return bad ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ inputs
void append_cpt(std::string& s, uint32_t c) {
    if (c < 0x80) s += (char) c;
    else if (c < 0x800) { s += (char) (0xC0 | (c >> 6)); s += (char) (0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { s += (char) (0xE0 | (c >> 12)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F)); }
    else { s += (char) (0xF0 | (c >> 18)); s += (char) (0x80 | ((c >> 12) & 0x3F)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F)); }
}

std::vector<std::string> special_texts(const otok::Tokenizer& tk) {
    std::vector<std::string> v;
    for (int id = 0; id < tk.n_vocab(); ++id)
        if (tk.attr(id) & (otok::ATTR_CONTROL | otok::ATTR_USER_DEFINED | otok::ATTR_UNKNOWN)) v.emplace_back(tk.text(id));
    return v;
}

// every special / added token alone, with text on each side, next to each other, typed partially, repeated,
// with whitespace around (lstrip / rstrip behaviour), inside words and numbers
int cmd_specials(Checker& ck) {
    const std::vector<std::string> sp = special_texts(ck.tk);
    const char* ctx[] = {"", " ", "  ", "\n", "\n\n", "\t", "a", "A", "Привет", "мир ", " hello", "123", "!", "<", "|>", "\xE4\xB8\xAD", "\xC3", " \n ", "'s", "\xEF\xBC\x9C"};
    size_t n0 = ck.inputs;
    for (size_t i = 0; i < sp.size(); ++i) {
        const std::string& s = sp[i];
        std::vector<int> a, b;
        for (const char* l : ctx) for (const char* r : ctx) { ck.check_text(std::string(l) + s + r, &a, &b); ck.check_ids(a, "specials"); }
        ck.check_text(s + s);
        ck.check_text(s + s + s + " " + s);
        for (size_t k = 1; k < s.size(); ++k) {  // partially typed: prefixes, suffixes, cut in the middle
            ck.check_text(s.substr(0, k));
            ck.check_text(s.substr(k));
            ck.check_text("x" + s.substr(0, k) + s);
            ck.check_text(s.substr(0, k) + "\n" + s.substr(k));
        }
        for (size_t j = 0; j < sp.size(); ++j) {  // every ordered pair, adjacent and separated
            ck.check_text(s + sp[j]);
            if (j % 7 == i % 7) ck.check_text(s + " " + sp[j] + "\n" + s);
        }
    }
    printf("specials: %zu special/added token texts, %zu generated inputs\n", sp.size(), ck.inputs - n0);
    ck.report("specials");
    return ck.mismatches() ? 1 : 0;
}

struct Gen {
    std::mt19937_64 rng;
    const otok::Tokenizer& tk;
    std::vector<std::string> sp;
    std::vector<std::string> pool;  // snippets from the corpus
    explicit Gen(uint64_t seed, const otok::Tokenizer& t) : rng(seed), tk(t), sp(special_texts(t)) {}
    uint64_t u(uint64_t n) { return n ? rng() % n : 0; }
    uint32_t cpt() {
        static const uint32_t ranges[][2] = {
            {0x20, 0x7E}, {0x00, 0x1F}, {0x7F, 0xFF}, {0x100, 0x24F}, {0x370, 0x3FF}, {0x400, 0x4FF}, {0x500, 0x52F},
            {0x530, 0x58F}, {0x590, 0x5FF}, {0x600, 0x6FF}, {0x900, 0x97F}, {0xE00, 0xE7F}, {0x1100, 0x11FF},
            {0x1E00, 0x1EFF}, {0x2000, 0x206F}, {0x2070, 0x209F}, {0x20A0, 0x20CF}, {0x2100, 0x214F}, {0x2150, 0x218F},
            {0x2190, 0x23FF}, {0x2460, 0x24FF}, {0x2E80, 0x2FDF}, {0x3000, 0x303F}, {0x3040, 0x30FF}, {0x3400, 0x4DBF},
            {0x4E00, 0x9FFF}, {0xAC00, 0xD7A3}, {0xD800, 0xDFFF}, {0xE000, 0xF8FF}, {0xF900, 0xFAFF}, {0xFB00, 0xFDFF},
            {0xFE00, 0xFE0F}, {0xFE30, 0xFE4F}, {0xFF00, 0xFFEF}, {0xFFF0, 0xFFFF}, {0x10000, 0x1007F}, {0x1D400, 0x1D7FF},
            {0x1F300, 0x1FAFF}, {0x1F1E6, 0x1F1FF}, {0x1F3FB, 0x1F3FF}, {0x20000, 0x2A6DF}, {0xE0000, 0xE007F},
            {0xF0000, 0x10FFFF}, {0x300, 0x36F}, {0x1AB0, 0x1AFF}, {0x0, 0x10FFFF}};
        static const uint32_t singles[] = {0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0x200B, 0x200C,
                                           0x200D, 0x2060, 0xFEFF, 0x17F, 0x130, 0x131, 0x212A, 0x1C5, 0x2163, 0xB2,
                                           0x660, 0x6F0, 0xFF10, 0x301, 0x308, 0x20E3, 0xFE0F, 0x2019, 0x27, 0x2F, 0xD, 0xA, 0xB, 0xC, 0x1C, 0x1F};
        if (u(4) == 0) return singles[u(sizeof singles / sizeof singles[0])];
        const auto& r = ranges[u(sizeof ranges / sizeof ranges[0])];
        return r[0] + (uint32_t) u(r[1] - r[0] + 1);
    }
    std::string piece_text() {  // decoded text of random vocabulary ids: realistic sub-words in every script
        std::string s;
        const int k = 1 + (int) u(8);
        for (int i = 0; i < k; ++i) s += tk.piece((int32_t) u(tk.n_vocab()), false);
        return s;
    }
    std::string chunk() {
        switch (u(14)) {
            case 0: case 1: { std::string s; const int k = 1 + (int) u(12); for (int i = 0; i < k; ++i) append_cpt(s, cpt()); return s; }
            case 2: case 3: return piece_text();
            case 4: return sp.empty() ? std::string() : sp[u(sp.size())];
            case 5: { if (sp.empty()) return ""; const std::string& t = sp[u(sp.size())]; const size_t a = u(t.size()); return t.substr(a, 1 + u(t.size() - a)); }
            case 6: { std::string s; const int k = 1 + (int) u(6); for (int i = 0; i < k; ++i) s += (char) (unsigned char) u(256); return s; }
            case 7: { static const char* ws[] = {" ", "  ", "\t", "\n", "\r\n", "\r", "\n\n", " \n", "\xC2\xA0", "\xE3\x80\x80", "\xE2\x80\xA8", "\x0B", "\x0C", "\xC2\x85"}; std::string s; const int k = 1 + (int) u(5); for (int i = 0; i < k; ++i) s += ws[u(14)]; return s; }
            case 8: { std::string s; const int k = 1 + (int) u(9); for (int i = 0; i < k; ++i) s += (char) ('0' + u(10)); if (u(2)) s += ".,:/-"[u(5)]; return s; }
            case 9: { static const char* c[] = {"'s", "'S", "'t", "'re", "'VE", "'m", "'ll", "'LL", "'d", "'D", "'\xC5\xBF", "'", "''", "\xE2\x80\x99s"}; return c[u(14)]; }
            case 10: case 11: return pool.empty() ? piece_text() : pool[u(pool.size())];
            case 12: { std::string s(1 + u(40), " -=_*#./\\|\"'`~"[u(14)]); return s; }
            default: { static const char* w[] = {"Hello", "WORLD", "iPhone", "HTMLParser", "Привет", "МИР", "приветМир", "ÉCOLE", "École", "straße", "ǅemal", "ΣΊΣΥΦΟΣ", "日本語", "中文ABC", "a\xCC\x81", "e\xCC\x81\xCC\x82", "x86_64", "C++", "foo.bar()", "naïve"}; return w[u(20)]; }
        }
    }
    std::string text() {
        std::string s;
        const int k = (int) u(u(10) == 0 ? 400 : 40);
        for (int i = 0; i < k; ++i) s += chunk();
        return s;
    }
    std::vector<int> ids() {
        std::vector<int> v;
        const int k = 1 + (int) u(40);
        for (int i = 0; i < k; ++i) v.push_back((int) u(tk.n_vocab()));
        return v;
    }
};

int cmd_fuzz(Checker& ck, uint64_t seed, double seconds, const std::vector<std::string>& pool) {
    Gen g(seed, ck.tk);
    for (const std::string& s : pool) {  // short snippets of the corpus as building blocks
        for (size_t at = 0; at + 1 < s.size() && g.pool.size() < 20000; at += 997) g.pool.push_back(s.substr(at, 1 + g.u(200)));
    }
    const auto t0 = Clock::now();
    size_t rounds = 0;
    while (secs(t0) < seconds) {
        std::vector<int> a;
        ck.check_text(g.text(), &a);
        ck.check_ids(a, "fuzz text");
        ck.check_ids(g.ids(), "fuzz ids");
        ++rounds;
    }
    printf("fuzz: seed %llu, %.0f s, %zu rounds\n", (unsigned long long) seed, secs(t0), rounds);
    ck.report("fuzz");
    return ck.mismatches() ? 1 : 0;
}

int cmd_corpus(Checker& ck, const std::vector<std::string>& recs) {
    for (size_t i = 0; i < recs.size(); ++i) {
        std::vector<int> a, b;
        ck.check_text(recs[i], &a, &b);
        ck.check_ids(a, "corpus record " + std::to_string(i));
        ck.check_ids(b, "corpus record " + std::to_string(i) + " (plain)");
    }
    ck.report("corpus");
    return ck.mismatches() ? 1 : 0;
}

int cmd_bench(const Ref& ref, const otok::Tokenizer& tk, const std::vector<std::string>& recs) {
    for (size_t i = 0; i < recs.size(); ++i) {
        const std::string& s = recs[i];
        double tr = 1e30, tn = 1e30;
        size_t n = 0;
        for (int rep = 0; rep < 3; ++rep) {
            auto t0 = Clock::now();
            n = ref.tok(s, true, true).size();
            tr = std::min(tr, secs(t0));
            t0 = Clock::now();
            const size_t m = tk.tokenize(s, true, true).size();
            tn = std::min(tn, secs(t0));
            if (m != n) printf("  (token count differs: %zu vs %zu)\n", n, m);
        }
        printf("bench record %zu: %zu bytes, %zu tokens, llama.cpp %.4f s (%.2f MB/s), native %.4f s (%.2f MB/s), speedup %.1fx\n", i, s.size(), n,
               tr, s.size() / tr / 1e6, tn, s.size() / tn / 1e6, tr / tn);
    }
    return 0;
}

struct Args { int argc; char** argv; int rc = 0; };

void* run(void* p) {
    Args& a = *(Args*) p;
    const char* path = a.argv[1];
    const std::string cmd = a.argv[2];
    Ref ref;
    auto t0 = Clock::now();
    if (!ref.load(path)) { fprintf(stderr, "llama.cpp failed to load %s\n", path); a.rc = 2; return nullptr; }
    const double t_ref = secs(t0);
    std::string err;
    otok::LoadStats st;
    auto tk = otok::Tokenizer::load(path, &err, &st);
    if (!tk) { fprintf(stderr, "native load failed: %s\n", err.c_str()); a.rc = 2; return nullptr; }
    printf("model %s: pre '%s', n_vocab %d; load llama.cpp %.3f s, native %.3f s (%zu header bytes read, ~%.1f MB heap)\n", path,
           tk->pre_name().c_str(), tk->n_vocab(), t_ref, st.seconds, st.file_bytes_read, st.heap_bytes / 1048576.0);
    Checker ck{ref, *tk, ""};
    if (cmd == "vocab") a.rc = cmd_vocab(ref, *tk);
    else if (cmd == "corpus" && a.argc >= 4) { if (a.argc >= 5) ck.dir = a.argv[4]; a.rc = cmd_corpus(ck, read_records(a.argv[3])); }
    else if (cmd == "specials") { if (a.argc >= 4) ck.dir = a.argv[3]; a.rc = cmd_specials(ck); }
    else if (cmd == "fuzz" && a.argc >= 5) {
        if (a.argc >= 6) ck.dir = a.argv[5];
        std::vector<std::string> pool;
        if (a.argc >= 7) pool = read_records(a.argv[6]);
        a.rc = cmd_fuzz(ck, strtoull(a.argv[3], nullptr, 10), atof(a.argv[4]), pool);
    } else if (cmd == "bench" && a.argc >= 4) a.rc = cmd_bench(ref, *tk, read_records(a.argv[3]));
    else { fprintf(stderr, "bad command\n"); a.rc = 2; }
    fflush(stdout);
    return nullptr;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: tokcheck <gguf> vocab | corpus <records.bin> [dir] | specials [dir] | fuzz <seed> <seconds> [dir] [pool.bin] | bench <records.bin>\n");
        return 2;
    }
    Args a{argc, argv};
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, (size_t) 4 << 30);
    pthread_t th;
    if (pthread_create(&th, &attr, run, &a) != 0) { fprintf(stderr, "pthread_create failed\n"); return 2; }
    pthread_join(th, nullptr);
    return a.rc;
}
