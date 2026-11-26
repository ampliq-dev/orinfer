// mm.h — a mixed prompt: token ids plus spans of precomputed input embeddings (image positions).
// Header-only, no dependencies, so the engine (ink_engine.cu) and the front ends can share it.
#pragma once
#include <cstddef>
#include <vector>

namespace mm {
constexpr int EMB_DIM = 2304;  // = ink::E, the language model's input width

// toks[i] >= 0: a token id. toks[i] < 0: position i takes input embedding row -1-toks[i] of emb, used raw
// (no token_embd_norm, as llama.cpp does for embedding inputs). Positions are consecutive either way.
struct Seq {
    std::vector<int> toks;
    std::vector<float> emb;  // [rows][EMB_DIM]
    int rows() const { return (int) (emb.size() / EMB_DIM); }
    int size() const { return (int) toks.size(); }
    void add_tokens(const std::vector<int>& t) { toks.insert(toks.end(), t.begin(), t.end()); }
    void add_token(int t) { toks.push_back(t); }
    void add_embeddings(const float* e, int n) {
        const int r0 = rows();
        for (int j = 0; j < n; ++j) toks.push_back(-1 - (r0 + j));
        emb.insert(emb.end(), e, e + (size_t) n * EMB_DIM);
    }
    void clear() { toks.clear(); emb.clear(); }
};
}  // namespace mm
