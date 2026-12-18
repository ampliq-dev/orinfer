// m5_cfg.h — Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview): model constants, weight formats, contracts.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define M5_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace m5 {

// ---------------------------------------------------------------- model constants (params.json)
constexpr int E = 3072, VOCAB = 262144, NL = 40;
constexpr float EPS = 1e-5f, IDX_EPS = 1e-6f;
constexpr int ATT_H = 16, ATT_KV = 1, ATT_D = 256;
constexpr int ATT_QD = ATT_H * ATT_D /*4096*/, ATT_KVD = ATT_KV * ATT_D /*256*/;
constexpr int IDX_H = 4, IDX_D = 128, IDX_TOPK = 2048;
constexpr int HC = 3;
constexpr int NEXP = 512, TOPK = 10, FF_EXP = 4096, LD = 768, FF_DENSE = 12288;
constexpr float SQRELU_CLAMP = 16.0f, ROUTED_SCALE = 3.16f, MAX_FORGET = 0.1f;
constexpr int GDN_H = 24, GDN_QK_D = 128, GDN_V_D = 64, GDN_NH = 3, GDN_CONV = 4;
constexpr int GDN_QD = GDN_H * GDN_QK_D /*3072*/, GDN_KD = GDN_NH * GDN_H * GDN_QK_D /*9216*/;
constexpr int GDN_VD = GDN_H * GDN_NH * GDN_V_D /*4608*/, GDN_CH = GDN_QD + GDN_KD + GDN_VD /*16896*/;
constexpr int GDN_OUT = GDN_H * GDN_V_D /*1536*/, GDN_BETA = GDN_H * GDN_NH /*72*/;
constexpr size_t GDN_S_ELEMS = (size_t) GDN_H * GDN_QK_D * GDN_V_D;
constexpr size_t GDN_HIST_ELEMS = (size_t) GDN_CH * 3;
constexpr int RMAX = 4;

// ---------------------------------------------------------------- weight formats (device planes)
// F32   : w f32   [rows][K]
// Q8_0  : codes i8 [rows][K]            scales f16 [rows][K/32]
// Q6_0  : codes u8 [rows][K/32*24] packed 6-bit signed x8 groups of 4 per 3 bytes; scales f16 [rows][K/32]
// BF16  : w u16   [rows][K]
// FP8   : codes u8 [rows][K] (E4M3), scales f16 [rows][K/32]; weight = E4M3 * scale
// MXFP4 : OCP packed codes u8 [rows][K/2]: 32-value block = 16 bytes, byte j holds value 2j
//         (low nibble) and 2j+1 (high nibble), E2M1 LUT {0,+-.5,+-1,+-1.5,+-2,+-3,+-4,+-6};
//         scales u8 [rows][K/32] UE8M0, weight = E2M1 * 2^(e-127).
enum Fmt { F_NONE = -1, F_F32 = 0, F_Q8_0, F_BF16, F_MXFP4, F_FP8, F_Q6_0 };
inline const char* fmt_name(int f) {
    switch (f) { case F_F32: return "F32"; case F_Q8_0: return "Q8_0"; case F_BF16: return "BF16"; case F_MXFP4: return "MXFP4"; case F_FP8: return "FP8"; case F_Q6_0: return "Q6_0"; default: return "none"; }
}
struct WQ {
    int fmt = F_NONE;
    const void* p[4] = {nullptr, nullptr, nullptr, nullptr};
    int rows = 0;
};
inline void plane_bytes(int f, size_t R, size_t K, size_t (&b)[4]) {
    b[0] = b[1] = b[2] = b[3] = 0;
    switch (f) {
        case F_F32: b[0] = R * K * 4; break;
        case F_Q8_0: b[0] = R * K; b[1] = R * (K / 32) * 2; break;
        case F_BF16: b[0] = R * K * 2; break;
        case F_MXFP4: b[0] = R * (K / 2); b[1] = R * (K / 32); break;
        case F_FP8: b[0] = R * K; b[1] = R * (K / 32) * 2; break;
        case F_Q6_0: b[0] = R * (K / 32) * 24; b[1] = R * (K / 32) * 2; break;
        default: fprintf(stderr, "plane_bytes: bad fmt %d\n", f); exit(1);
    }
}
inline WQ wq_rows(const WQ& w, size_t K, long r0) {
    WQ o = w;
    size_t b[4]; plane_bytes(w.fmt, 1, K, b);
    for (int i = 0; i < 4; ++i) if (o.p[i]) o.p[i] = (const uint8_t*) o.p[i] + (size_t) r0 * b[i];
    o.rows = w.rows - (int) r0;
    return o;
}

struct HcW { const float* read = nullptr; const float* write = nullptr; const float* retain = nullptr; };  // [HC], raw logits
struct GdnW {
    WQ q, k, v, decay, beta, gate, out;
    const float *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;  // [channels][4] f32, tap 3 = current
    const float *a = nullptr;       // A_log (raw; kernel computes -exp)
    const float *dt_bias = nullptr, *o_norm = nullptr;
};
struct AttW {
    WQ q, k, v, out;
    WQ idx_wq, idx_wk, idx_w;        // K=E; rows 512 / 128 / 4
    const float *idx_q_norm = nullptr, *idx_q_norm_b = nullptr;   // [E]
    const float *idx_k_norm = nullptr, *idx_k_norm_b = nullptr;   // [IDX_D]
};
struct MoeW {
    WQ gate_inp;                     // [NEXP][E] BF16
    const float* exp_b = nullptr;    // [NEXP] F32
    WQ latent_down;                  // [LD][E]
    WQ latent_up;                    // [E][LD]
    const float* routed_norm = nullptr;  // [LD]
    WQ up_exps;                      // [NEXP*FF_EXP][LD] MXFP4
    WQ down_exps;                    // [NEXP*LD][FF_EXP] MXFP4
    WQ up_shexp;                     // [FF_EXP][E]
    WQ down_shexp;                   // [E][FF_EXP]
};
struct Layer {
    bool attn = false;      // true: NoPE MQA + indexer; false: Gated DeltaProduct
    int ffn = 0;            // 0 none, 1 dense, 2 MoE
    HcW hc_attn, hc_ffn, hc_moe;      // hc_moe only read (shortcut)
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *pre_exp_norm = nullptr;
    GdnW gdn; AttW att;
    WQ ffn_up, ffn_down;    // dense FFN
    MoeW moe;
};
struct Mtp {
    bool present = false;
    WQ eh_proj;             // [E][2E]
    const float *enorm = nullptr, *hnorm = nullptr, *shared_head_norm = nullptr;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *pre_exp_norm = nullptr;
    AttW att; MoeW moe;
};
struct TensorRec {
    std::string name;       // internal name
    int fmt = F_NONE;       // F_F32 (vector), F_BF16 (matrix), F_MXFP4 (matrix)
    int K = 0, rows = 0;
    int store = 0;          // 0 matrix WQ, 1 f32 vector
    WQ w; const float* f32 = nullptr;
    size_t bytes = 0;
};
struct Model {
    Layer L[NL];
    Mtp mtp;
    WQ tok_embd, head;
    HcW out_hc;
    const float* out_norm = nullptr;
    bool has_mtp = false;
    void* arena = nullptr;
    size_t arena_bytes = 0, file_tensor_bytes = 0;
    std::vector<TensorRec> recs;
    std::string source;     // "pack" or "safetensors"
};

}  // namespace m5
