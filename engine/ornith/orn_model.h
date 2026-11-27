// orn_model.h — Ornith-1.5-35B-A3B: device weight structs and loader interface (adapted from g4_model.h).
#pragma once
#include <string>
#include <vector>

#include "orn_cfg.h"

namespace orn {

// one segment of a concatenated projection: rows [row0, row0 + w.rows) of the output vector, one format
struct Seg { int row0; WQ w; };
constexpr int MAX_SEG = 4;

struct Layer {
    bool attn = false;
    const float* attn_norm = nullptr;   // [E] pre-mixer RMSNorm (1 + w stored)
    const float* ffn_norm = nullptr;    // [E] pre-FFN RMSNorm (GGUF post_attention_norm)
    Seg proj[MAX_SEG]; int nproj = 0; int proj_rows = 0;  // GDN: qkv|z|beta|alpha (12352); attention: q+gate|k|v (9216); K = E
    WQ out;                             // ssm_out / attn_output: E x 4096 (Q4_K; BF16 / F8 / Q8_0 in the FP8-derived files)
    GdnW gdn;
    AttW att;
    // MoE: gate/up NEXP*FF x E (expert e = rows [e*FF, e*FF+FF)), down NEXP*E x FF; shared gate/up FF x E, down E x FF
    WQ gate, up, down;
    WQ sh_gate, sh_up, sh_down;
    const uint16_t* router = nullptr;   // [NEXP][E] bf16 bits (ffn_gate_inp, exactly bf16)
    const float* sh_gate_inp = nullptr; // [E] f32 (ffn_gate_inp_shexp)
};

// every GGUF tensor as loaded: where its rows live (for the dequantization check and the byte counter)
struct TensorRec {
    std::string name;
    int type;          // GGUF type
    int K;             // ne0
    long rows;         // product of ne1.. (1 for vectors)
    int store;         // 0: planes (w), 1: f32 copy (f32; also the per-row scale of an F8_E4M3 weight), 2: bf16 bits of an
                       // F32 matrix (bf), 4: f32 widened from a BF16 vector (f32)
    WQ w;
    const float* f32 = nullptr;
    const uint16_t* bf = nullptr;
    size_t file_bytes = 0;
};

struct Model {
    Layer L[NL + 1];          // L[40] = MTP block (attention + MoE); its nextn.* tensors below
    WQ tok_embd;              // Q4_K, VOCAB rows
    const float* out_norm = nullptr;
    WQ head;                  // Q6_K, VOCAB rows
    WQ mtp_eh;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shead_norm = nullptr;
    double* inv_freq = nullptr;  // [32] FP64 RoPE frequencies theta^(-2i/64), device
    std::vector<TensorRec> recs;
    void* arena = nullptr;
    size_t arena_bytes = 0, file_tensor_bytes = 0;
};

// mask: bit il loads layer il (bit 40 = the MTP block with its nextn.* tensors); globals: embedding, output norm,
// head. The full load (ALL_LAYERS, globals) checks that every tensor of the file was placed.
constexpr uint64_t ALL_LAYERS = (1ull << (NL + 1)) - 1, TRUNK_LAYERS = (1ull << NL) - 1;
void load_model(const char* path, Model& m, uint64_t mask = ALL_LAYERS, bool globals = true, int verbose = 1);
const char* fmt_name(int f);
int fmt_of_type(int t);

uint64_t deq_hash(const TensorRec& r);
void deq_row(const TensorRec& r, long row, float* host);

}  // namespace orn
