// unicode.h — code point properties and UTF-8 helpers of the native tokenizer (internal). Semantics are those of
// llama.cpp's src/unicode.cpp; the property table is generated from llama.cpp (tools/tok/gen_unicode.cpp).
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace otok::uni {

enum : uint16_t {
    UNDEFINED = 0x0001,
    NUMBER = 0x0002,       // \p{N}
    LETTER = 0x0004,       // \p{L}
    SEPARATOR = 0x0008,    // \p{Z}
    ACCENT_MARK = 0x0010,  // \p{M}
    PUNCTUATION = 0x0020,  // \p{P}
    SYMBOL = 0x0040,       // \p{S}
    CONTROL = 0x0080,      // \p{C}
    MASK_CATEGORIES = 0x00FF,
    WHITESPACE = 0x0100,
    LOWERCASE = 0x0200,    // \p{Ll}
    UPPERCASE = 0x0400,    // \p{Lu}
    NFD = 0x0800,
    TITLECASE = 0x1000,    // \p{Lt}
};

// unicode_cpt_flags_from_cpt(cpt).as_uint(); 0 for cpt >= 0x110000
uint16_t flags(uint32_t cpt);
// unicode_tolower
uint32_t tolower(uint32_t cpt);
// unicode_cpts_from_utf8: every byte that does not start a valid sequence becomes one U+FFFD
void decode(std::string_view s, std::vector<uint32_t>& out);
// unicode_cpt_to_utf8 (cpt <= 0x10FFFF)
void append_utf8(std::string& out, uint32_t cpt);
// GPT-2 byte <-> printable code point mapping (unicode_byte_to_utf8 / unicode_cpt_to_byte); -1 if not a byte cpt
uint32_t byte_to_cpt(uint8_t b);
int cpt_to_byte(uint32_t cpt);

}  // namespace otok::uni
