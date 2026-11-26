// pretok.cpp — see pretok.h.
#include "pretok.h"

#include "unicode.h"

#include <algorithm>
#include <string>

namespace otok {

namespace {

// ------------------------------------------------------------------------------------------------ O200K_COLLAPSED
// llama.cpp beb9d49 has no custom splitter for the GPT4O expression
//   [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?
//  |[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|...|'[dD])?
//  |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// so unicode_regex_split() runs it with std::regex (ECMAScript, backtracking) over the "collapsed" text: a code
// point < 128 stays itself, any other becomes 0x0B if it is whitespace, else one byte per category
// (N 0xD1, L 0xD2, P 0xD3, M 0xD4, S 0xD5, anything else 0xD0), and \p{L} -> [\xD2A-Za-z], \p{N} -> [\xD10-9],
// \p{M} -> [\xD4]. The matcher below gives the match std::regex_search finds at each position (first alternative
// that succeeds, each quantifier greedy with backtracking), in closed form. Above ASCII every letter counts as both
// "upper" ([^a-z]) and "lower" ([^A-Z]). tools/tok/test_pretok.cpp checks it against std::regex itself.

inline unsigned char collapse(uint32_t c) {
    if (c < 128) return (unsigned char) c;
    const uint16_t f = uni::flags(c);
    if (f & uni::WHITESPACE) return 0x0B;
    switch (f & uni::MASK_CATEGORIES) {
        case uni::NUMBER: return 0xD1;
        case uni::LETTER: return 0xD2;
        case uni::PUNCTUATION: return 0xD3;
        case uni::ACCENT_MARK: return 0xD4;
        case uni::SYMBOL: return 0xD5;
        default: return 0xD0;
    }
}

enum : uint8_t { C_L = 1, C_N = 2, C_M = 4, C_S = 8, C_LOWER = 16, C_UPPER = 32, C_RN = 64 };
struct ClassTab {
    uint8_t t[256];
    ClassTab() {
        for (int c = 0; c < 256; ++c) {
            uint8_t v = 0;
            if (c == 0xD2 || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) v |= C_L;
            if (c == 0xD1 || (c >= '0' && c <= '9')) v |= C_N;
            if (c == 0xD4) v |= C_M;
            if (c == ' ' || (c >= 0x09 && c <= 0x0D)) v |= C_S;  // \s of std::regex in the "C" locale
            if (c >= 'a' && c <= 'z') v |= C_LOWER;
            if (c >= 'A' && c <= 'Z') v |= C_UPPER;
            if (c == '\r' || c == '\n') v |= C_RN;
            t[c] = v;
        }
    }
};
const ClassTab& ctab() { static const ClassTab t; return t; }

struct Collapsed {
    const unsigned char* s;
    size_t E;
    const uint8_t* t;
    uint8_t k(size_t i) const { return t[s[i]]; }
    bool P(size_t i) const { return i < E && !(k(i) & (C_RN | C_L | C_N)); }                  // [^\r\n\p{L}\p{N}]
    bool U(size_t i) const { return i < E && (k(i) & (C_L | C_M)) && !(k(i) & C_LOWER); }     // (?=[LM])[^a-z]
    bool W(size_t i) const { return i < E && (k(i) & (C_L | C_M)) && !(k(i) & C_UPPER); }     // (?=[LM])[^A-Z]
    bool X(size_t i) const { return i < E && !(k(i) & (C_S | C_L | C_N)); }                   // [^\s\p{L}\p{N}]
    bool S(size_t i) const { return i < E && (k(i) & C_S); }
    bool N(size_t i) const { return i < E && (k(i) & C_N); }
    size_t contraction(size_t e) const {
        if (e < E && s[e] == '\'' && e + 1 < E) {
            const unsigned char a = s[e + 1];
            if (a == 's' || a == 'S' || a == 't' || a == 'T' || a == 'm' || a == 'M' || a == 'd' || a == 'D') return e + 2;
            if (e + 2 < E) {
                const unsigned char b = s[e + 2];
                if ((a == 'r' || a == 'R') && (b == 'e' || b == 'E')) return e + 3;
                if ((a == 'v' || a == 'V') && (b == 'e' || b == 'E')) return e + 3;
                if ((a == 'l' || a == 'L') && (b == 'l' || b == 'L')) return e + 3;
            }
        }
        return e;
    }
    // match length at p (0 = no match)
    size_t match(size_t p) const {
        const bool pre = P(p);
        // alternative 1: prefix? U* W+ contraction?
        for (int tp = pre ? 1 : 0; tp >= 0; --tp) {
            const size_t q = p + tp;
            size_t u = 0;
            while (U(q + u)) ++u;
            for (size_t kk = u + 1; kk-- > 0;) {
                if (W(q + kk)) {
                    size_t e = q + kk;
                    while (W(e)) ++e;
                    return contraction(e) - p;
                }
            }
        }
        // alternative 2: prefix? U+ W* contraction?
        for (int tp = pre ? 1 : 0; tp >= 0; --tp) {
            const size_t q = p + tp;
            size_t e = q;
            while (U(e)) ++e;
            if (e > q) {
                while (W(e)) ++e;
                return contraction(e) - p;
            }
        }
        // \p{N}{1,3}
        if (N(p)) {
            size_t e = p + 1;
            while (e < p + 3 && N(e)) ++e;
            return e - p;
        }
        //  ?[^\s\p{L}\p{N}]+[\r\n/]*
        for (int sp = (s[p] == ' ') ? 1 : 0; sp >= 0; --sp) {
            size_t e = p + sp;
            if (!X(e)) continue;
            while (X(e)) ++e;
            while (e < E && (s[e] == '\r' || s[e] == '\n' || s[e] == '/')) ++e;
            return e - p;
        }
        if (S(p)) {
            size_t r = 0;
            while (S(p + r)) ++r;
            // \s*[\r\n]+ : the last \r or \n of the whitespace run ends the match
            for (size_t kk = r; kk-- > 0;)
                if (s[p + kk] == '\r' || s[p + kk] == '\n') return kk + 1;
            // \s+(?!\S)
            if (p + r == E) return r;
            if (r >= 2) return r - 1;
            // \s+
            return r;
        }
        return 0;
    }
};

void split_o200k_collapsed(const uint32_t* cpts, size_t n, std::vector<uint32_t>& out) {
    std::string col(n, '\0');
    for (size_t i = 0; i < n; ++i) col[i] = (char) collapse(cpts[i]);
    Collapsed m{(const unsigned char*) col.data(), n, ctab().t};
    size_t gap = 0;  // start of unmatched text (cannot happen with this expression; kept like llama.cpp)
    size_t p = 0;
    while (p < n) {
        const size_t len = m.match(p);
        if (len == 0) { ++p; continue; }
        if (p > gap) out.push_back((uint32_t) (p - gap));
        out.push_back((uint32_t) len);
        p += len;
        gap = p;
    }
    if (gap < n) out.push_back((uint32_t) (n - gap));
}

// ------------------------------------------------------------------------------------------------ custom splitters
// Ports of llama.cpp's hand-written splitters, kept statement for statement (one range: offsets = {n}).

struct Range {
    const uint32_t* cpts;
    size_t ini, end;
    static constexpr uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
    uint32_t cpt(size_t pos) const { return (ini <= pos && pos < end) ? cpts[pos] : OUT_OF_RANGE; }
    uint16_t flags(size_t pos) const { return (ini <= pos && pos < end) ? uni::flags(cpts[pos]) : 0; }
};

// PR tree 0541e50e2f: unicode_regex_split_custom_llama3(text, offsets, o200k = true)
void split_o200k_cased(const uint32_t* cpts, size_t n, std::vector<uint32_t>& bpe_offsets) {
    const Range R{cpts, 0, n};
    const size_t offset_ini = 0, offset_end = n;
    size_t prev_end = offset_ini;
    auto add_token = [&](size_t end) -> size_t {
        const size_t len = end - prev_end;
        if (len > 0) bpe_offsets.push_back((uint32_t) len);
        prev_end = end;
        return len;
    };
    auto contraction_end = [&](size_t pos) -> size_t {
        if (R.cpt(pos) == '\'' && pos + 1 < offset_end) {
            const uint32_t next = uni::tolower(R.cpt(pos + 1));
            if (next == 's' || next == 't' || next == 'm' || next == 'd' || next == 0x017F) return pos + 2;
            if (pos + 2 < offset_end) {
                const uint32_t last = uni::tolower(R.cpt(pos + 2));
                if ((next == 'r' && last == 'e') || (next == 'v' && last == 'e') || (next == 'l' && last == 'l')) return pos + 3;
            }
        }
        return pos;
    };
    auto is_upper_class = [&](size_t pos) {
        const uint16_t f = R.flags(pos);
        return ((f & uni::LETTER) && !(f & uni::LOWERCASE)) || (f & uni::ACCENT_MARK);
    };
    auto is_lower_class = [&](size_t pos) {
        const uint16_t f = R.flags(pos);
        return ((f & uni::LETTER) && !(f & uni::UPPERCASE) && !(f & uni::TITLECASE)) || (f & uni::ACCENT_MARK);
    };
    for (size_t pos = offset_ini; pos < offset_end;) {
        const uint32_t cpt = R.cpt(pos);
        const uint16_t flags = R.flags(pos);
        {
            size_t word = pos;
            if (cpt != '\r' && cpt != '\n' && !(flags & uni::LETTER) && !(flags & uni::NUMBER)) ++word;
            size_t end = word;
            size_t last_lower = pos;
            while (is_upper_class(end)) {
                if (is_lower_class(end)) last_lower = end + 1;
                ++end;
            }
            if (is_lower_class(end)) {
                while (is_lower_class(end)) ++end;
            } else if (last_lower > word) {
                end = last_lower;
            } else if (flags & uni::ACCENT_MARK) {
                end = pos + 1;
                word = pos;
            }
            if (end > word) {
                pos = contraction_end(end);
                add_token(pos);
                continue;
            }
        }
        // \p{N}{1,3}
        if (flags & uni::NUMBER) {
            size_t ini = pos;
            while (R.flags(pos) & uni::NUMBER) {
                if (++pos - ini >= 3) { add_token(pos); ini = pos; }
            }
            add_token(pos);
            continue;
        }
        // <space>?[^\s\p{L}\p{N}]+[\r\n/]*
        uint16_t flags2 = (cpt == ' ' ? R.flags(pos + 1) : flags);
        if (!(flags2 & (uni::WHITESPACE | uni::LETTER | uni::NUMBER)) && flags) {
            pos += (cpt == ' ');
            while (!(flags2 & (uni::WHITESPACE | uni::LETTER | uni::NUMBER)) && flags2) flags2 = R.flags(++pos);
            uint32_t cpt2 = R.cpt(pos);
            while (cpt2 == '\r' || cpt2 == '\n' || cpt2 == '/') cpt2 = R.cpt(++pos);
            add_token(pos);
            continue;
        }
        size_t num_whitespaces = 0, last_end_r_or_n = 0;
        while (R.flags(pos + num_whitespaces) & uni::WHITESPACE) {
            const uint32_t cpt2 = R.cpt(pos + num_whitespaces);
            if (cpt2 == '\r' || cpt2 == '\n') last_end_r_or_n = pos + num_whitespaces + 1;
            num_whitespaces++;
        }
        if (last_end_r_or_n > 0) { pos = last_end_r_or_n; add_token(pos); continue; }               // \s*[\r\n]+
        if (num_whitespaces > 1 && R.cpt(pos + num_whitespaces) != Range::OUT_OF_RANGE) {          // \s+(?!\S)
            pos += num_whitespaces - 1; add_token(pos); continue;
        }
        if (num_whitespaces > 0) { pos += num_whitespaces; add_token(pos); continue; }            // \s+
        add_token(++pos);  // no match
    }
}

// beb9d49: unicode_regex_split_custom_qwen35
void split_qwen35(const uint32_t* cpts, size_t n, std::vector<uint32_t>& bpe_offsets) {
    const Range R{cpts, 0, n};
    const size_t offset_ini = 0, offset_end = n;
    size_t prev_end = offset_ini;
    auto add_token = [&](size_t end) -> size_t {
        const size_t len = end - prev_end;
        if (len > 0) bpe_offsets.push_back((uint32_t) len);
        prev_end = end;
        return len;
    };
    for (size_t pos = offset_ini; pos < offset_end;) {
        const uint32_t cpt = R.cpt(pos);
        const uint16_t flags = R.flags(pos);
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == '\'' && pos + 1 < offset_end) {
            const uint32_t cpt_next = uni::tolower(R.cpt(pos + 1));
            if (cpt_next == 's' || cpt_next == 't' || cpt_next == 'm' || cpt_next == 'd') { pos += add_token(pos + 2); continue; }
            if (pos + 2 < offset_end) {
                const uint32_t cpt_next_next = uni::tolower(R.cpt(pos + 2));
                if ((cpt_next == 'r' && cpt_next_next == 'e') || (cpt_next == 'v' && cpt_next_next == 'e') ||
                    (cpt_next == 'l' && cpt_next_next == 'l')) { pos += add_token(pos + 3); continue; }
            }
        }
        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || (flags & uni::NUMBER))) {
            if ((flags & (uni::LETTER | uni::ACCENT_MARK)) || (R.flags(pos + 1) & (uni::LETTER | uni::ACCENT_MARK))) {
                pos++;
                while (R.flags(pos) & (uni::LETTER | uni::ACCENT_MARK)) pos++;
                add_token(pos);
                continue;
            }
        }
        // \p{N}
        if (flags & uni::NUMBER) { pos++; add_token(pos); continue; }
        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        uint16_t flags2 = (cpt == ' ' ? R.flags(pos + 1) : flags);
        const uint16_t stop = uni::WHITESPACE | uni::LETTER | uni::ACCENT_MARK | uni::NUMBER;
        if (!(flags2 & stop) && flags) {
            pos += (cpt == ' ');
            while (!(flags2 & stop) && flags2) flags2 = R.flags(++pos);
            uint32_t cpt2 = R.cpt(pos);
            while (cpt2 == '\r' || cpt2 == '\n') cpt2 = R.cpt(++pos);
            add_token(pos);
            continue;
        }
        size_t num_whitespaces = 0, last_end_r_or_n = 0;
        while (R.flags(pos + num_whitespaces) & uni::WHITESPACE) {
            const uint32_t cpt2 = R.cpt(pos + num_whitespaces);
            if (cpt2 == '\r' || cpt2 == '\n') last_end_r_or_n = pos + num_whitespaces + 1;
            num_whitespaces++;
        }
        if (last_end_r_or_n > 0) { pos = last_end_r_or_n; add_token(pos); continue; }
        if (num_whitespaces > 1 && R.cpt(pos + num_whitespaces) != Range::OUT_OF_RANGE) {
            pos += num_whitespaces - 1; add_token(pos); continue;
        }
        if (num_whitespaces > 0) { pos += num_whitespaces; add_token(pos); continue; }
        add_token(++pos);
    }
}

}  // namespace

void split_words(Splitter s, const uint32_t* cpts, size_t n, std::vector<uint32_t>& out) {
    if (n == 0) return;
    switch (s) {
        case Splitter::O200K_COLLAPSED: split_o200k_collapsed(cpts, n, out); break;
        case Splitter::O200K_CASED: split_o200k_cased(cpts, n, out); break;
        case Splitter::QWEN35: split_qwen35(cpts, n, out); break;
    }
}

}  // namespace otok
