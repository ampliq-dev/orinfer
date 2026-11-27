// g4_model.h — GigaChat4-37B-A4B: device weight structs and loader interface.
#pragma once
#include <string>
#include <vector>

#include "iface.h"

namespace g4 {

using ink::WQ;

constexpr int NEXP = 192, TOPK = 8, FF = 768, FF0 = 8192 /* dense FFN of layer 0 and of the MTP block */;
constexpr int NSLOT = TOPK + 1;   // 8 routed experts + the shared expert as slot 8
constexpr float ROUTED_SCALE = 2.5f, SWIGLU_LIM = 10.f, SOFTCAP = 30.f;
constexpr float ALPHA_Q = 1.2909944487358056f, ALPHA_KV = 2.23606797749979f;
constexpr int MTP_LAYER = 32;

inline bool is_mla(int il) { return il % 4 == 3 || il == MTP_LAYER; }

// F_F8 (iface.h): FP8 E4M3 with 128 x 128 F32 block scales (native FP8 GGUF): p[0] codes [rows][K] (bytes as in the file),
// p[1] scales [ceil(rows / 128)][K / 128] (the file's <base>.weight_scale_blk, a multiplier). Not an ink::Fmt value:
// plane sizes and row views of every format go through fplanes() / frows() below.
void fplanes(int fmt, size_t R, size_t K, size_t (&b)[4]);
WQ frows(const WQ& w, size_t K, long r0);   // view from row r0 (F_F8: r0 must be a multiple of 128)

// one segment of a concatenated projection: rows [row0, row0 + w.rows) of the output vector, one format
struct Seg { int row0; WQ w; };
constexpr int MAX_SEG = 4;

struct Layer {
    bool mla = false;
    GNW attn_norm, post_attn_norm, ffn_norm, post_ffw_norm;
    Seg proj[MAX_SEG]; int nproj = 0; int proj_rows = 0;  // GDN_PROJ or MLA_PROJ rows, K = E
    WQ out;                                               // ssm_out / attn_output: E x 4096
    GdnW gdn;
    MlaW mla_w;
    // FFN. Dense (layer 0, MTP): gate/up FF0 x E, down E x FF0. MoE: gate/up NEXP*FF x E (expert e = rows
    // [e*FF, e*FF+FF)), down NEXP*E x FF; shared expert gate/up FF x E, down E x FF.
    bool dense = false;
    WQ gate, up, down;
    WQ sh_gate, sh_up, sh_down;
    const uint16_t* router = nullptr;  // [NEXP][E] bf16 bits (ffn_gate_inp, exactly bf16)
    const float* exp_b = nullptr;      // [NEXP] selection bias (exp_probs_b)
};

// every GGUF tensor as loaded: where its rows live (for the dequantization check and the byte counter)
struct TensorRec {
    std::string name;
    int type;          // GGUF type
    int K;             // ne0
    long rows;         // product of ne1.. (1 for vectors)
    int store;         // 0: planes (w), 1: f32 copy (f32), 2: bf16 bits (bf)
    WQ w;              // store 0: planes offset to the tensor's first row
    const float* f32 = nullptr;
    const uint16_t* bf = nullptr;
    size_t file_bytes = 0;
};

struct Model {
    Layer L[NL + 1];          // L[32] = MTP block (its attention/FFN; the nextn.* tensors below)
    WQ tok_embd;              // Q4_K, VOCAB rows
    GNW out_norm;
    WQ head;                  // Q6_K, VOCAB rows
    // MTP extras
    WQ mtp_eh, mtp_head, mtp_embd;
    GNW mtp_enorm, mtp_hnorm, mtp_shead_norm;
    double* rope_freq = nullptr;  // [32] FP64 YaRN frequencies
    std::vector<TensorRec> recs;
    void* arena = nullptr;
    size_t arena_bytes = 0, file_tensor_bytes = 0;
};

// mask: bit il loads layer il (bit 32 = the MTP block with its nextn.* tensors, 0.45 GB); globals: embedding,
// output norm, head. The full load (ALL_LAYERS, globals) checks that every tensor of the file was placed.
constexpr uint64_t ALL_LAYERS = (1ull << (NL + 1)) - 1, TRUNK_LAYERS = (1ull << NL) - 1;
void load_model(const char* path, Model& m, uint64_t mask = ALL_LAYERS, bool globals = true, int verbose = 1);
const char* fmt_name(int f);
int fmt_of_type(int t);

// GPU check: hash of every loaded tensor dequantized to f32 from the arena (see g4_model.cu, deq_hash)
uint64_t deq_hash(const TensorRec& r);
void deq_row(const TensorRec& r, long row, float* host);  // debug: one dequantized row (planes only)

}  // namespace g4
