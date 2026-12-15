// q4_cfg.h — Qwen4-35B-A3B (GGUF arch qwen4exp) decode: model constants and the contracts between the layer
// pipeline (q4.cu, loader, hyper-connection kernels, FFN, head) and the two mixers (gdn.cuh: Gated DeltaNet;
// attn.cuh: gated grouped-query attention with the QSA block selection). Math: tools/q4/REF.md.
//
// The body is the Ornith-1.5 (qwen35moe) layout — same widths, same GDN, same attention, same MoE — plus:
//   * hyper-connections: the residual is HC = 4 streams of E; before each mixer / FFN an "hc mix" collapses them
//     (per-stream RMSNorm, low-rank gate, mean), after it an "hc combine" adds the block output to every stream
//     with its own weight 2 * sigmoid(inject_s);
//   * QSA: attention layers keep an indexer (4 heads x 128) that scores blocks of 4 cached positions; a token
//     attends to the top 512 complete blocks plus its incomplete tail (dense causal while <= 512 blocks exist);
//   * PLE: an n-gram hash embedding (16 rows of 128 values of a 160M-row IQ4_NL table) mixed in before layer 1;
//   * GDN output gate sigmoid(z) (Ornith: SiLU(z)).
//
// Conventions as in the Ornith module: one token per call, enqueue functions only launch kernels
// (graph-capturable, shapes independent of the position, position read from device memory), deterministic
// reductions. q8_1 activation layout: int8 qs[K], then half2 ds[K/32] = (d, d * sum(q)).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "base/model.h"  // ink::WQ, ink::F_* formats, ink::plane_bytes, CK()

namespace qw {

using ink::WQ;

// ------------------------------------------------------------------------------------------ model constants
constexpr int E = 2048, VOCAB = 248320, NL = 40;
constexpr float EPS = 1e-6f;
constexpr int MTP_LAYER = 40;
inline bool is_attn(int il) { return il % 4 == 3 || il == MTP_LAYER; }   // attention at 3, 7, ..., 39 (+ MTP)

// hyper-connections
constexpr int HC = 4, HCD = HC * E /*8192*/, HC_LR = 256, HC_DI = HC_LR + HC /*260: down rows | inject rows*/;

// MoE (every layer): softmax top-8 of 256, renormalised; shared expert gated by sigmoid(x . w_shgate)
constexpr int NEXP = 256, TOPK = 8, FF = 512;
constexpr int NSLOT = TOPK + 1;   // 8 routed experts + the shared expert as slot 8

// Gated DeltaNet (value head h reads key head h % 16, gate sigmoid(z))
constexpr int GDN_NK = 16, GDN_NV = 32, GDN_D = 128, GDN_CONV = 4;
constexpr int GDN_QKV = 2 * GDN_NK * GDN_D + GDN_NV * GDN_D;  // 8192 conv channels: q 2048 | k 2048 | v 4096
constexpr int GDN_VD = GDN_NV * GDN_D;                        // 4096
// GDN proj [GDN_PROJ]: qkv (pre-conv, 8192) | z (4096) | beta logits (32) | alpha (32)
// (file: attn_qkv_gate = qkv | z, ssm_beta_alpha = beta | alpha)
constexpr int GDN_P_QKV = 0, GDN_P_Z = GDN_QKV, GDN_P_BETA = GDN_P_Z + GDN_VD, GDN_P_ALPHA = GDN_P_BETA + GDN_NV;
constexpr int GDN_PROJ = GDN_P_ALPHA + GDN_NV;  // 12352

// Full attention: 16 query heads, 2 KV heads, head dim 256, sigmoid output gate per element, q/k RMSNorm,
// NEOX RoPE on dims 0..63 (theta 1e7; for text the interleaved M-RoPE reduces to 1-D)
constexpr int ATT_H = 16, ATT_KV = 2, ATT_D = 256, ATT_G = ATT_H / ATT_KV, ATT_ROT = 64;
constexpr double ROPE_THETA = 1e7;
// attention proj [ATT_PROJ]: per head h rows [512h, 512h + 256) = q_h, [512h + 256, 512h + 512) = gate_h | k (512) | v (512)
constexpr int ATT_P_Q = 0, ATT_P_K = ATT_H * 2 * ATT_D, ATT_P_V = ATT_P_K + ATT_KV * ATT_D;
constexpr int ATT_PROJ = ATT_P_V + ATT_KV * ATT_D;   // 9216
constexpr int ATT_OD = ATT_H * ATT_D;                // 4096 = attention output width (= GDN_VD)
static_assert(ATT_OD == GDN_VD, "both mixers feed a 2048 x 4096 output projection");

// QSA indexer: q 4 heads x 128 (BF16 projection), raw key 128 (BF16); RMSNorm + the same RoPE (dims 0..63);
// blocks of KPOOL positions [4b, 4b + 4) pooled = rope(rms(mean of the 4 raw keys) * k_norm, position 4b);
// score_b = sum_h relu(q_h . pooled_b) / sqrt(128); attend to the top IDX_TOPB visible blocks + the tail.
constexpr int IDX_H = 4, IDX_D = 128, KPOOL = 4, IDX_TOPK = 2048, IDX_TOPB = IDX_TOPK / KPOOL /*512*/;
constexpr int IDX_PROJ = IDX_H * IDX_D + IDX_D;      // 640: q (512) | raw k (128), f32 from the BF16 matvec

// PLE (layer 1): 16 hashed heads x 128 = 2048 input values; key E -> HCD, value E -> E (BF16); conv over HCD
// channels, kernel 4, dilation 3 (history 9 positions)
constexpr int PLE_LAYER = 1, PLE_NH = 16, PLE_HD = 128, PLE_IN = PLE_NH * PLE_HD, PLE_K = 4, PLE_DIL = 3;
constexpr int PLE_HIST = (PLE_K - 1) * PLE_DIL;      // 9
constexpr int PLE_RING = 16;                         // ring rows (>= PLE_HIST + 1, power of two)

constexpr int PROJ_MAX = GDN_PROJ > ATT_PROJ ? GDN_PROJ : ATT_PROJ;

__host__ __device__ constexpr int q8_bytes(int K) { return K + K / 8; }

// ========================================================================================== Gated DeltaNet
struct GdnW {
    const float* conv = nullptr;     // [8192][4] f32, tap 3 multiplies the current token's input (GGUF {4,8192})
    const float* dt_bias = nullptr;  // [32]
    const float* a = nullptr;        // [32] = -exp(A_log)   (ssm_a)
    const float* norm = nullptr;     // [128] per-head output RMSNorm weight (ssm_norm, plain w)
};
// Recurrent state of one layer: S [32][128][128] f32 (h, i = key, j = value);
// conv [4][8192] f32 ring of pre-conv qkv rows, row (p & 3) = input of position p.
struct GdnState {
    float* S = nullptr;
    float* conv = nullptr;
    void* spec = nullptr;
};
constexpr size_t GDN_S_BYTES = (size_t) GDN_NV * GDN_D * GDN_D * 4;      // 2 MiB
constexpr size_t GDN_CONV_BYTES = (size_t) GDN_CONV * GDN_QKV * 4;       // 128 KiB

struct GdnIO {
    const int* pos = nullptr;      // device, position of this token
    const float* proj = nullptr;   // device [GDN_PROJ] f32
    int8_t* out_q8 = nullptr;      // device q8_1 of o (4096): rms(o_h) * norm * sigmoid(z_h), value-head (tiled) order
    float* out_f32 = nullptr;      // device [4096] f32 of the same vector, or nullptr
    void* scratch = nullptr;
    int layer = -1;
};
inline size_t gdn_scratch_bytes();
inline void gdn_enqueue(const GdnW& w, GdnState& st, const GdnIO& io, cudaStream_t s);

// ========================================================================================== attention
struct AttW {
    const float* q_norm = nullptr;   // [256] (1 + w stored)
    const float* k_norm = nullptr;   // [256]
    const double* inv_freq = nullptr;// [32] theta^(-2i/64) in FP64 (device)
    const float* iq_norm = nullptr;  // [128] indexer q RMSNorm weight
    const float* ik_norm = nullptr;  // [128] indexer pooled-key RMSNorm weight
};
// KV cache of one layer, f16: k [max_ctx][2][256] (normed + roped), v [max_ctx][2][256];
// indexer: raw keys [max_ctx][128] f32, pooled keys [max_ctx / 4][128] f32 (normed + roped)
// Opt-in compressed cache (--kv): codes + per-row/per-block scales in KvQState, see q4_kvq.cuh.
enum KvFormat { KV_F16 = 0, KV_FP8 = 1, KV_I8 = 2, KV_Q3 = 3, KV_Q2 = 4, KV_Q4 = 5 };
struct KvQState {
    uint8_t* k = nullptr; uint8_t* v = nullptr;       // K/V code rows [max_ctx][ATT_KV]
    uint8_t* ikr = nullptr; uint8_t* ikp = nullptr;   // indexer code rows [max_ctx] / [max_ctx/4]
    float2* ksc = nullptr; float2* vsc = nullptr;     // scales (x = scale, y = min for Q2/Q3)
    float2* ikrsc = nullptr; float2* ikpsc = nullptr;
};
struct AttState {
    half* k = nullptr;
    half* v = nullptr;
    float* ikr = nullptr;
    float* ikp = nullptr;
    int kv_fmt = 0;                  // 0 = F16 (default); otherwise KvFormat for K/V
    int idx_fmt = 0;                 // 0 = F16; otherwise KvFormat for raw/pooled indexer keys
    KvQState q;
    int max_ctx = 0;
    int4* rpt = nullptr;             // [max_ctx] M-RoPE position (t, h, w, -) of every cache index (shared by all layers)
};
// M-RoPE (llama.cpp IMROPE, sections 11 / 11 / 10 / 0 over the 32 rotated pairs): pair i takes the t, h or w component
// by i % 3. Text positions have t = h = w (plain RoPE); image rows (t, t + y, t + x).
__device__ __forceinline__ int mrope_pos(int4 p, int i) { const int s = i % 3; return s == 0 ? p.x : s == 1 ? p.y : p.z; }
struct AttIO {
    const int* pos = nullptr;      // device: cache index of this token (its rows are written there)
    const int* rpos = nullptr;     // device: rope position (text: = pos)
    const float* proj = nullptr;   // device [ATT_PROJ] f32
    const float* iproj = nullptr;  // device [IDX_PROJ] f32 (indexer q | raw k)
    float* iq = nullptr;           // device [IDX_H][IDX_D] normed + roped indexer query (out)
    int8_t* out_q8 = nullptr;      // device q8_1 of concat_h(o_h) * sigmoid(gate) (4096)
    float* out_f32 = nullptr;      // device [4096] f32 of the same, or nullptr
    void* scratch = nullptr;       // attn_scratch_bytes()
    int layer = -1;
};

}  // namespace qw
