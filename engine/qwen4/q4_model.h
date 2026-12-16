// q4_model.h — Qwen4-35B-A3B: device weight structs and loader interface (adapted from the Ornith module).
#pragma once
#include <string>
#include <vector>

#include "q4_cfg.h"

namespace qw {

// one segment of a concatenated projection: rows [row0, row0 + w.rows) of the output vector, one format
struct Seg { int row0; WQ w; };
constexpr int MAX_SEG = 4;

// one hyper-connection mixer: per-stream RMSNorm weight (folded 1 + w) [HC][E], down | inject rows (HC_DI x HCD),
// up (HCD x HC_LR)
struct HcW {
    const float* norm = nullptr;
    WQ di;     // HC_DI rows x K = HCD (the head mixer: HC_LR rows, no inject)
    WQ up;     // HCD rows x K = HC_LR
};

struct Layer {
    bool attn = false;
    HcW hca, hcf;                       // before the mixer, before the FFN
    Seg proj[MAX_SEG]; int nproj = 0; int proj_rows = 0;  // GDN: qkv|z|beta|alpha (12352); attention: q+gate|k|v (9216); K = E
    WQ out;                             // ssm_out / attn_output: E x 4096
    WQ idx;                             // attention: indexer q (512 rows) | raw k (128 rows), BF16, K = E
    GdnW gdn;
    AttW att;
    // MoE: gate/up NEXP*FF x E (expert e = rows [e*FF, e*FF+FF)), down NEXP*E x FF; shared gate/up FF x E, down E x FF
    WQ gate, up, down;
    WQ sh_gate, sh_up, sh_down;
    const uint16_t* router = nullptr;   // [NEXP][E] bf16 bits (ffn_gate_inp, exactly bf16; checked at load)
    const float* sh_gate_inp = nullptr; // [E] f32 (ffn_gate_inp_shexp)
};

// PLE module of layer PLE_LAYER
struct PleW {
    WQ kv;                              // BF16: key (HCD rows) | value (E rows), K = PLE_IN
    const float *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr;   // [HC][E] each
    const float* conv = nullptr;        // [HCD][PLE_K] f32 (file F16 {4, 8192}); tap k reads (3 - k) * 3 positions back
};

// every GGUF tensor as loaded: where its rows live (for the dequantization check and the byte counter)
struct TensorRec {
    std::string name;
    int type;          // GGUF type
    int K;             // ne0
    long rows;         // product of ne1.. (1 for vectors)
    int store;         // 0: planes (w), 1: f32 copy (f32), 2: bf16 bits of an F32 matrix (bf), 4: f32 widened from a
                       // BF16 vector (f32), 5: f32 widened from an F16 vector
    WQ w;
    const float* f32 = nullptr;
    const uint16_t* bf = nullptr;
    size_t file_bytes = 0;
};

struct Model {
    Layer L[NL + 1];          // L[40] = MTP block (attention + MoE); its nextn.* tensors below
    PleW ple;
    WQ tok_embd;              // IQ4_NL, VOCAB rows
    HcW out_hc;               // head mixer (output_hc_*: down HC_LR rows, no inject)
    WQ head;                  // Q6_K, VOCAB rows
    WQ mtp_eh;                // E x 2E
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr;   // [E], [HC][E]
    HcW mtp_hc;               // MTP head mixer (nextn.hc_head_*)
    double* inv_freq = nullptr;  // [32] FP64 RoPE frequencies theta^(-2i/64), device
    std::vector<TensorRec> recs;
    void* arena = nullptr;
    size_t arena_bytes = 0, file_tensor_bytes = 0;
};

// mask: bit il loads layer il (bit 40 = the MTP block with its nextn.* tensors); globals: embedding, head mixer,
// head, PLE. The full load (ALL_LAYERS, globals) checks that every tensor of the file was placed.
constexpr uint64_t ALL_LAYERS = (1ull << (NL + 1)) - 1, TRUNK_LAYERS = (1ull << NL) - 1;
// mtp_path (optional): load the MTP blk.40.* tensors from another GGUF (e.g. the published Dec-7 MTP head).
// All other tensors (trunk, embedding, output head) come from path.
void load_model(const char* path, Model& m, uint64_t mask = ALL_LAYERS, bool globals = true, int verbose = 1, const char* mtp_path = nullptr);
const char* fmt_name(int f);
int fmt_of_type(int t);

uint64_t deq_hash(const TensorRec& r);
void deq_row(const TensorRec& r, long row, float* host);

}  // namespace qw
