// unicode.cpp — see unicode.h.
#include "unicode.h"

#include <algorithm>
#include <array>

namespace otok::uni {

namespace {
#include "unicode_tables.inc"

constexpr uint32_t NCPT = 0x110000;
constexpr uint32_t BLK = 256;

// two-level table: block index per 256 code points -> deduplicated 256-entry blocks
struct FlagTable {
    std::vector<uint16_t> index;  // NCPT / BLK
    std::vector<uint16_t> blocks;
    FlagTable() {
        std::vector<uint16_t> full(NCPT, 0);
        const size_t nr = sizeof(g4_flags) / sizeof(g4_flags[0]);
        for (size_t i = 0; i < nr; ++i) {
            const uint32_t a = g4_flags[i][0], b = i + 1 < nr ? g4_flags[i + 1][0] : NCPT;
            for (uint32_t c = a; c < b; ++c) full[c] = (uint16_t) g4_flags[i][1];
        }
        index.resize(NCPT / BLK);
        for (uint32_t k = 0; k < NCPT / BLK; ++k) {
            const uint16_t* src = &full[k * BLK];
            size_t found = blocks.size();
            for (size_t j = 0; j < blocks.size(); j += BLK)
                if (std::equal(src, src + BLK, blocks.begin() + j)) { found = j; break; }
            if (found == blocks.size()) blocks.insert(blocks.end(), src, src + BLK);
            index[k] = (uint16_t) (found / BLK);
        }
    }
};
const FlagTable& table() { static const FlagTable t; return t; }

struct ByteMap {
    uint32_t b2c[256];
    std::array<int16_t, 324> c2b;  // byte cpts are < 0x144
    ByteMap() {
        c2b.fill(-1);
        bool direct[256] = {};
        for (int c = 0x21; c <= 0x7E; ++c) direct[c] = true;
        for (int c = 0xA1; c <= 0xAC; ++c) direct[c] = true;
        for (int c = 0xAE; c <= 0xFF; ++c) direct[c] = true;
        int n = 0;
        for (int c = 0; c < 256; ++c) b2c[c] = direct[c] ? (uint32_t) c : (uint32_t) (256 + n++);
        for (int c = 0; c < 256; ++c) c2b[b2c[c]] = (int16_t) c;
    }
};
const ByteMap& bytemap() { static const ByteMap m; return m; }
}  // namespace

uint16_t flags(uint32_t cpt) {
    if (cpt >= NCPT) return 0;
    const FlagTable& t = table();
    return t.blocks[(size_t) t.index[cpt / BLK] * BLK + cpt % BLK];
}

uint32_t tolower(uint32_t cpt) {
    const size_t n = sizeof(g4_lower) / sizeof(g4_lower[0]);
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (g4_lower[mid][0] < cpt) lo = mid + 1; else hi = mid;
    }
    return lo < n && g4_lower[lo][0] == cpt ? g4_lower[lo][1] : cpt;
}

void decode(std::string_view s, std::vector<uint32_t>& out) {
    out.clear();
    out.reserve(s.size());
    const size_t n = s.size();
    const unsigned char* u = (const unsigned char*) s.data();
    size_t i = 0;
    auto cont = [&](size_t k) { return (u[k] & 0xC0) == 0x80; };
    while (i < n) {
        const unsigned c = u[i];
        if (!(c & 0x80)) { out.push_back(c); i += 1; continue; }
        uint32_t r = 0xFFFFFFFF;
        if (!(c & 0x40)) {
        } else if (!(c & 0x20)) {
            if (i + 1 < n && cont(i + 1)) {
                const uint32_t v = ((c & 0x1F) << 6) | (u[i + 1] & 0x3F);
                if (v >= 0x80) { r = v; out.push_back(v); i += 2; }
            }
        } else if (!(c & 0x10)) {
            if (i + 2 < n && cont(i + 1) && cont(i + 2)) {
                const uint32_t v = ((c & 0x0F) << 12) | ((u[i + 1] & 0x3F) << 6) | (u[i + 2] & 0x3F);
                if (v >= 0x800) { r = v; out.push_back(v); i += 3; }
            }
        } else if (!(c & 0x08)) {
            if (i + 3 < n && cont(i + 1) && cont(i + 2) && cont(i + 3)) {
                const uint32_t v = ((c & 0x07) << 18) | ((u[i + 1] & 0x3F) << 12) | ((u[i + 2] & 0x3F) << 6) | (u[i + 3] & 0x3F);
                if (v >= 0x10000 && v <= 0x10FFFF) { r = v; out.push_back(v); i += 4; }
            }
        }
        if (r == 0xFFFFFFFF) { out.push_back(0xFFFD); i += 1; }
    }
}

void append_utf8(std::string& out, uint32_t cpt) {
    if (cpt <= 0x7F) { out.push_back((char) cpt); return; }
    if (cpt <= 0x7FF) { out.push_back((char) (0xC0 | ((cpt >> 6) & 0x1F))); out.push_back((char) (0x80 | (cpt & 0x3F))); return; }
    if (cpt <= 0xFFFF) {
        out.push_back((char) (0xE0 | ((cpt >> 12) & 0x0F)));
        out.push_back((char) (0x80 | ((cpt >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (cpt & 0x3F)));
        return;
    }
    out.push_back((char) (0xF0 | ((cpt >> 18) & 0x07)));
    out.push_back((char) (0x80 | ((cpt >> 12) & 0x3F)));
    out.push_back((char) (0x80 | ((cpt >> 6) & 0x3F)));
    out.push_back((char) (0x80 | (cpt & 0x3F)));
}

uint32_t byte_to_cpt(uint8_t b) { return bytemap().b2c[b]; }
int cpt_to_byte(uint32_t cpt) { return cpt < 324 ? bytemap().c2b[cpt] : -1; }

}  // namespace otok::uni
