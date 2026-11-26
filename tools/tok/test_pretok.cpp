// test_pretok.cpp — checks the closed-form O200K_COLLAPSED splitter (engine/tok/pretok.cpp) against what llama.cpp
// beb9d49 actually runs for that pre-tokenizer: the GPT4O expression, collapsed by the code of unicode_regex_split()
// (copied below), matched by std::regex with the same flags and iteration as unicode_regex_split_stl(). Random code
// point strings over an alphabet that hits every collapsed class and every literal the expression names.
//
//   test_pretok <seed> <count> [maxlen]
#include "../../engine/tok/pretok.h"
#include "../../engine/tok/unicode.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <regex>
#include <string>
#include <vector>

namespace {
const std::string GPT4O =
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// unicode_regex_split(): the collapsed expression
std::string collapse_regex(const std::string& regex_expr) {
    enum { NUMBER = 0x2, LETTER = 0x4, PUNCTUATION = 0x20, ACCENT_MARK = 0x10, SYMBOL = 0x40 };
    static const std::map<std::string, int> k_ucat_enum = {
        {"\\p{N}", NUMBER}, {"\\p{L}", LETTER}, {"\\p{P}", PUNCTUATION}, {"\\p{M}", ACCENT_MARK}, {"\\p{S}", SYMBOL},
        {"\\p{Lu}", LETTER}, {"\\p{Ll}", LETTER}, {"\\p{Lt}", LETTER}, {"\\p{Lm}", LETTER}, {"\\p{Lo}", LETTER}};
    static const std::map<int, int> k_ucat_cpt = {{NUMBER, 0xD1}, {LETTER, 0xD2}, {PUNCTUATION, 0xD3}, {ACCENT_MARK, 0xD4}, {SYMBOL, 0xD5}};
    static const std::map<int, std::string> k_ucat_map = {
        {NUMBER, "\x30-\x39"}, {LETTER, "\x41-\x5A\x61-\x7A"},
        {PUNCTUATION, "\x21-\x23\x25-\x2A\x2C-\x2F\x3A-\x3B\x3F-\x40\\\x5B-\\\x5D\x5F\\\x7B\\\x7D"}, {ACCENT_MARK, ""},
        {SYMBOL, "\\\x24\\\x2B\x3C-\x3E\x5E\x60\\\x7C\\\x7E"}};
    std::string out;
    bool inside = false;
    for (size_t i = 0; i < regex_expr.size(); ++i) {
        if (regex_expr[i] == '[' && (i == 0 || regex_expr[i - 1] != '\\')) { out += '['; inside = true; continue; }
        if (inside && regex_expr[i] == ']' && regex_expr[i - 1] != '\\') { out += ']'; inside = false; continue; }
        if (regex_expr[i + 0] == '\\' && i + 3 < regex_expr.size() && regex_expr[i + 1] == 'p' && regex_expr[i + 2] == '{') {
            const size_t cb = regex_expr.find('}', i + 3);
            if (cb != std::string::npos && cb <= i + 10) {
                const std::string pat = regex_expr.substr(i, cb - i + 1);
                if (k_ucat_enum.count(pat)) {
                    if (!inside) out += '[';
                    out += (char) k_ucat_cpt.at(k_ucat_enum.at(pat));
                    out += k_ucat_map.at(k_ucat_enum.at(pat));
                    if (!inside) out += ']';
                    i = cb;
                    continue;
                }
            }
        }
        out += regex_expr[i];
    }
    return out;
}

// unicode_regex_split(): the collapsed text
std::string collapse_text(const std::vector<uint32_t>& cpts) {
    std::string t(cpts.size(), '\0');
    for (size_t i = 0; i < cpts.size(); ++i) {
        if (cpts[i] < 128) { t[i] = (char) cpts[i]; continue; }
        const uint16_t f = otok::uni::flags(cpts[i]);
        if (f & otok::uni::WHITESPACE) { t[i] = 0x0B; continue; }
        switch (f & otok::uni::MASK_CATEGORIES) {
            case otok::uni::NUMBER: t[i] = (char) 0xD1; break;
            case otok::uni::LETTER: t[i] = (char) 0xD2; break;
            case otok::uni::PUNCTUATION: t[i] = (char) 0xD3; break;
            case otok::uni::ACCENT_MARK: t[i] = (char) 0xD4; break;
            case otok::uni::SYMBOL: t[i] = (char) 0xD5; break;
            default: t[i] = (char) 0xD0;
        }
    }
    return t;
}

// unicode_regex_split_stl() for one range
std::vector<uint32_t> split_stl(const std::string& text, const std::regex& expr) {
    std::vector<uint32_t> out;
    std::sregex_iterator it(text.begin(), text.end(), expr), end;
    int64_t start_idx = 0;
    for (; it != end; ++it) {
        const auto& m = *it;
        if (m.position() > start_idx) out.push_back((uint32_t) (m.position() - start_idx));
        out.push_back((uint32_t) m.length());
        start_idx = m.position() + m.length();
    }
    if (start_idx < (int64_t) text.size()) out.push_back((uint32_t) (text.size() - start_idx));
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    const uint64_t seed = argc > 1 ? strtoull(argv[1], nullptr, 10) : 1;
    const long count = argc > 2 ? atol(argv[2]) : 100000;
    const int maxlen = argc > 3 ? atoi(argv[3]) : 24;
    const std::regex expr(collapse_regex(GPT4O), std::regex_constants::optimize | std::regex_constants::nosubs);
    // one or more code points per collapsed class, and every literal of the expression
    const uint32_t alpha[] = {'a', 'z', 'q', 's', 't', 'r', 'e', 'v', 'm', 'l', 'd', 'A', 'Z', 'Q', 'S', 'T', 'R', 'E', 'V', 'M', 'L', 'D',
                              '0', '9', '\'', '/', ' ', '\t', '\r', '\n', 0x0B, 0x0C, '.', '!', '_', '<', '$', 0x00, 0x1C, 0x7F,
                              0x0434, 0x0414, 0x4E2D, 0x01C5, 0x02B0, 0x0301, 0x20E3, 0x0661, 0x2163, 0x00B2, 0x00AB, 0x20AC,
                              0x00A0, 0x0085, 0x3000, 0x2028, 0x200B, 0xFFFD, 0xE000, 0xD800, 0x1F600, 0x017F};
    const size_t na = sizeof alpha / sizeof alpha[0];
    std::mt19937_64 rng(seed);
    long bad = 0;
    for (long k = 0; k < count; ++k) {
        const int len = 1 + (int) (rng() % maxlen);
        std::vector<uint32_t> c(len);
        for (auto& x : c) x = alpha[rng() % na];
        std::vector<uint32_t> mine;
        otok::split_words(otok::Splitter::O200K_COLLAPSED, c.data(), c.size(), mine);
        const std::vector<uint32_t> ref = split_stl(collapse_text(c), expr);
        if (mine != ref) {
            if (++bad <= 10) {
                fprintf(stderr, "mismatch:");
                for (uint32_t x : c) fprintf(stderr, " %X", x);
                fprintf(stderr, "\n  regex:");
                for (uint32_t x : ref) fprintf(stderr, " %u", x);
                fprintf(stderr, "\n  mine: ");
                for (uint32_t x : mine) fprintf(stderr, " %u", x);
                fprintf(stderr, "\n");
            }
        }
    }
    printf("test_pretok: seed %llu, %ld strings (1..%d code points), %ld mismatches\n", (unsigned long long) seed, count, maxlen, bad);
    return bad ? 1 : 0;
}
