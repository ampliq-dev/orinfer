// pretok.h — pre-tokenizers (word splitters) of the native tokenizer (internal). Each one reproduces, on code points,
// the split a specific llama.cpp code path makes; see pretok.cpp for which and README.md for the list.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace otok {

enum class Splitter {
    // llama.cpp beb9d49, LLAMA_VOCAB_PRE_TYPE_GPT4O ("inkling2", "gpt-4o", ...): the lookahead form of the o200k
    // regex run by std::regex on llama.cpp's "collapsed" text (one byte per code point, case lost above ASCII)
    O200K_COLLAPSED,
    // llama.cpp PR tree 0541e50e2f, unicode_regex_split_custom_llama3(o200k = true) ("gigachat4"): the o200k regex
    // with real letter case (Lu/Ll/Lt from the Unicode table)
    O200K_CASED,
    // llama.cpp beb9d49, unicode_regex_split_custom_qwen35 ("qwen35")
    QWEN35,
};

// Split cpts[0, n) into words; appends each word's length in code points to `out` (sum = n).
void split_words(Splitter s, const uint32_t* cpts, size_t n, std::vector<uint32_t>& out);

}  // namespace otok
