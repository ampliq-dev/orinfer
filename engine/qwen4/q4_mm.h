// q4_mm.h — a mixed prompt for the Qwen4 engine: token ids plus image spans, with the M-RoPE position of every index
// (llama.cpp / mtmd for qwen3vl_merger + qwen4exp IMROPE): a text token takes (p, p, p) and advances p by 1; an image
// of grid gx x gy starting at rope position p0 takes (p0, p0 + y, p0 + x) for its row r = y * gx + x and advances p to
// p0 + max(gx, gy). Image rows carry the token <|image_pad|> for the PLE hash (qwen4exp.ple.image_token_id).
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

namespace q4mm {

constexpr int IMG_PAD = 248056, VIS_START = 248053, VIS_END = 248054;

struct Seq {
    std::vector<int> toks;           // ids; image rows hold IMG_PAD
    std::vector<int4> rp;            // (t, h, w) rope position per index
    std::vector<const float*> rowp;  // image rows: the embedding row (host, [2048] f32); text: nullptr
    std::vector<int> nxt;            // rope position a text token at this index would take (after a whole image)
    int next_rp = 0;                 // rope position of the token after the sequence

    int size() const { return (int) toks.size(); }
    void add_tokens(const int* t, int n) {
        for (int i = 0; i < n; ++i) {
            toks.push_back(t[i]); rp.push_back(make_int4(next_rp, next_rp, next_rp, 0)); rowp.push_back(nullptr);
            nxt.push_back(next_rp); ++next_rp;
        }
    }
    void add_tokens(const std::vector<int>& t) { add_tokens(t.data(), (int) t.size()); }
    // emb: [gx * gy][2048] rows (may be nullptr when the rows are never prefilled, e.g. inside a reused prefix)
    void add_image(const float* emb, int gx, int gy, int dim) {
        const int p0 = next_rp, np = std::max(gx, gy);
        for (int r = 0; r < gx * gy; ++r) {
            toks.push_back(IMG_PAD); rp.push_back(make_int4(p0, p0 + r / gx, p0 + r % gx, 0));
            rowp.push_back(emb ? emb + (size_t) r * dim : nullptr); nxt.push_back(p0 + np);
        }
        next_rp = p0 + np;
    }
    // rope position of a text token at index j minus j (j = size(): the next token)
    int rdelta_at(int j) const { return (j >= size() ? next_rp : nxt[j]) - j; }
};

}  // namespace q4mm
