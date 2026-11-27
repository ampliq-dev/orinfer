// orn_cfg.h — Ornith-1.5-35B-A3B (arch qwen35moe) decode: model constants and the contracts between the layer
// pipeline (orn.cu, loader, norms, projections, FFN, head) and the two mixers (gdn.cuh: Gated DeltaNet; attn.cuh:
// gated grouped-query attention). Math: docs/ornith-spec.md on branch ornith.
//
// Conventions as in the GigaChat4 module (engine/gigachat4/iface.h): one token per call, enqueue functions only
// launch kernels (graph-capturable, shapes independent of the position, position read from device memory),
// deterministic reductions. q8_1 activation layout: int8 qs[K], then half2 ds[K/32] = (d, d * sum(q)).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "base/model.h"  // ink::WQ, ink::F_* formats, ink::plane_bytes, CK()

namespace orn {

using ink::WQ;

// ------------------------------------------------------------------------------------------ model constants
constexpr int E = 2048, VOCAB = 248320, NL = 40;
constexpr float EPS = 1e-6f;
constexpr int MTP_LAYER = 40;
inline bool is_attn(int il) { return il % 4 == 3 || il == MTP_LAYER; }   // full attention at 3, 7, ..., 39 (+ MTP)

// MoE (every layer): softmax top-8 of 256, renormalised; shared expert gated by sigmoid(x . w_shgate)
constexpr int NEXP = 256, TOPK = 8, FF = 512;
constexpr int NSLOT = TOPK + 1;   // 8 routed experts + the shared expert as slot 8

// Gated DeltaNet (= GigaChat4's block dimensions; value head h reads key head h % 16, gate SiLU(z))
constexpr int GDN_NK = 16, GDN_NV = 32, GDN_D = 128, GDN_CONV = 4;
constexpr int GDN_QKV = 2 * GDN_NK * GDN_D + GDN_NV * GDN_D;  // 8192 conv channels: q 2048 | k 2048 | v 4096
constexpr int GDN_VD = GDN_NV * GDN_D;                        // 4096
// GDN proj [GDN_PROJ]: qkv (pre-conv, 8192) | z (4096, tiled value-head order) | beta logits (32) | alpha (32)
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

constexpr int PROJ_MAX = GDN_PROJ > ATT_PROJ ? GDN_PROJ : ATT_PROJ;

__host__ __device__ constexpr int q8_bytes(int K) { return K + K / 8; }

// ========================================================================================== Gated DeltaNet
struct GdnW {
    const float* conv = nullptr;     // [8192][4] f32, tap 3 multiplies the current token's input (GGUF {4,8192})
    const float* dt_bias = nullptr;  // [32]
    const float* a = nullptr;        // [32] = -exp(A_log)   (ssm_a)
    const float* norm = nullptr;     // [128] per-head output RMSNorm weight (ssm_norm, plain w)
};
// Recurrent state of one layer (iface.h of the GigaChat4 module): S [32][128][128] f32 (h, i = key, j = value);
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
    int8_t* out_q8 = nullptr;      // device q8_1 of o (4096): rms(o_h) * norm * silu(z_h), value-head (tiled) order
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
};
// KV cache of one layer, f16: k [max_ctx][2][256] (normed + roped), v [max_ctx][2][256]
struct AttState {
    half* k = nullptr;
    half* v = nullptr;
    int max_ctx = 0;
};
struct AttIO {
    const int* pos = nullptr;      // device: cache index of this token (its rows are written there)
    const int* rpos = nullptr;     // device: rope position (text: = pos)
    const float* proj = nullptr;   // device [ATT_PROJ] f32
    int8_t* out_q8 = nullptr;      // device q8_1 of concat_h(o_h) * sigmoid(gate) (4096)
    float* out_f32 = nullptr;      // device [4096] f32 of the same, or nullptr
    void* scratch = nullptr;       // attn_scratch_bytes()
    int layer = -1;
};

}  // namespace orn
