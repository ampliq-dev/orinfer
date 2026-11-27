// iface.h — GigaChat4 decode: the contract between the layer pipeline (g4.cu, loader, norms, projections,
// FFN, head) and the two attention blocks (gdn.cuh: Gated DeltaNet, mla.cuh: sparse MLA + indexer + top-k).
//
// One token per call. Every enqueue function:
//   - only launches kernels on the given stream (no allocation, no host synchronisation, no host reads of
//     device data), with launch shapes that do not depend on the position, so it can be captured into the
//     per-token CUDA graph and replayed;
//   - reads the position of the token from device memory (*pos, 0-based; the context after this token is
//     pos + 1 positions);
//   - is deterministic (fixed reduction orders, no order-dependent atomics on values).
//
// Data flow of one attention sub-layer (the pipeline owns everything outside the brackets):
//   x --GatedNorm(attn_norm)--> a --concatenated projection (one matvec, rows below)--> proj (f32)
//     [ block: proj -> ... -> out_q8 (q8_1 of the 4096-vector that feeds the output projection) ]
//   out_q8 --output projection (ssm_out / attn_output, 2560 x 4096)--> GatedNorm(post_attention_norm) --> x +=
//
// q8_1 activation layout (mv.cuh mv::Act<K>): int8 qs[K], then half2 ds[K/32] = (d, d * sum(q)) per group of 32,
// llama.cpp quantize_q8_1 semantics (d = amax/127, q = round(v/d)); K + K/8 bytes, 16-byte aligned.
//
// Weight matrices are ink::WQ (model.h): format + up to 4 device planes laid out as described in mv.cuh,
// row-major, rows = output features, K = input features; quantized blocks are bit-identical to the GGUF.
// GatedNorm gate weights are stored as BF16 bit patterns (uint16_t); the loader checks that every F32 value of
// those tensors is exactly representable (it is, for every gate tensor of the file) and refuses otherwise.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "base/model.h"  // ink::WQ, ink::F_* formats, ink::plane_bytes, CK()

namespace g4 {

// ------------------------------------------------------------------------------------------ model constants
constexpr int E = 2560, VOCAB = 128256, NL = 32;
constexpr float EPS = 1e-6f;

// Gated DeltaNet
constexpr int GDN_NK = 16, GDN_NV = 32, GDN_D = 128, GDN_CONV = 4;
constexpr int GDN_QKV = 2 * GDN_NK * GDN_D + GDN_NV * GDN_D;  // 8192 conv channels: q 2048 | k 2048 | v 4096
constexpr int GDN_VD = GDN_NV * GDN_D;                        // 4096

// MLA + DSA
constexpr int MLA_H = 32, MLA_QR = 1536, MLA_KVR = 512, MLA_DN = 128, MLA_DR = 64, MLA_DV = 128;
constexpr int MLA_QHD = MLA_DN + MLA_DR;           // 192 per query head: [nope 128 | rope 64]
constexpr int MLA_KV = MLA_KVR + MLA_DR;           // 576 cache values per position: [c 512 | k_rope 64]
constexpr int IDX_H = 64, IDX_D = 128, IDX_TOPK = 2048;

// ------------------------------------------------------------------------------------------ concatenated
// projection outputs (f32, written by the pipeline, read by the block). Raw matvec results: no bias, no
// activation applied.
//
// GDN proj [GDN_PROJ]: qkv (pre-conv, 8192) | z (4096, value-head order) | beta logits (32) | alpha (32)
constexpr int GDN_P_QKV = 0, GDN_P_Z = GDN_QKV, GDN_P_BETA = GDN_P_Z + GDN_VD, GDN_P_ALPHA = GDN_P_BETA + GDN_NV;
constexpr int GDN_PROJ = GDN_P_ALPHA + GDN_NV;  // 12352
// MLA proj [MLA_PROJ]: q_a (1536, before its GatedNorm) | kv_a (576 = c_raw 512 | k_rope_raw 64) |
//                      gate (4096, before the sigmoid) | indexer k (128, before its RMSNorm) | indexer w (64, unscaled)
constexpr int MLA_P_QA = 0, MLA_P_KVA = MLA_QR, MLA_P_GATE = MLA_P_KVA + MLA_KV, MLA_P_IK = MLA_P_GATE + MLA_H * MLA_DV,
              MLA_P_IW = MLA_P_IK + IDX_D;
constexpr int MLA_PROJ = MLA_P_IW + IDX_H;  // 6400

__host__ __device__ constexpr int q8_bytes(int K) { return K + K / 8; }

// weight format of the native FP8 file (not an ink::Fmt value): FP8 E4M3 codes p[0] [rows][K] + F32 128 x 128 block
// scales p[1] [ceil(rows / 128)][K / 128] (fp8.cuh SC_BLK)
constexpr int F_F8 = 16;

// ------------------------------------------------------------------------------------------ GatedNorm weights
// y = rms(x) * w;  g = sigmoid(down · silu(up · y));  out = 2 * y * g      (spec §2; eps 1e-6)
struct GNW {
    const float* w = nullptr;       // [d] f32
    const uint16_t* up = nullptr;   // [16][d] bf16 bits (row r = gate_up row r; GGUF {d,16})
    const uint16_t* down = nullptr; // [d][16] bf16 bits (row i = gate_down row i; GGUF {16,d})
    int d = 0;
};

// ========================================================================================== Gated DeltaNet
struct GdnW {
    const float* conv = nullptr;     // [8192][4] f32, tap 3 multiplies the current token's input (GGUF {4,8192})
    const float* dt_bias = nullptr;  // [32]
    const float* a = nullptr;        // [32] = -exp(A_log)   (ssm_a)
    const float* norm = nullptr;     // [128] per-head output RMSNorm weight (ssm_norm)
};

// Recurrent state of one layer; allocated (and zeroed at sequence start) by the pipeline.
//   S:    [32][128][128] f32, element (h, i, j) at S[(h * 128 + i) * 128 + j], i = key dim, j = value dim
//         (the reference's S[h][k_i][v_j]: S_h <- e^g S_h; S_h += k delta^T; o = S_h^T q)
//   conv: [4][8192] f32 ring of pre-conv qkv rows, row (p & 3) holds the input of position p; the step at
//         position p reads rows p-3..p-1 and writes row p. Zero rows = before the sequence start.
struct GdnState {
    float* S = nullptr;
    float* conv = nullptr;
    void* spec = nullptr;  // per-layer speculation stash of gdn_spec_bytes(R_max) (verify rows awaiting commit),
                           // persistent across calls; nullptr = no speculation (one-token decode does not use it)
};
constexpr size_t GDN_S_BYTES = (size_t) GDN_NV * GDN_D * GDN_D * 4;      // 2 MiB
constexpr size_t GDN_CONV_BYTES = (size_t) GDN_CONV * GDN_QKV * 4;       // 128 KiB

struct GdnIO {
    const int* pos = nullptr;      // device, position of this token
    const float* proj = nullptr;   // device [GDN_PROJ] f32
    int8_t* out_q8 = nullptr;      // device q8_1 of o (4096): rms(o_h)*norm * sigmoid(z_h) * 2, value-head order
    float* out_f32 = nullptr;      // device [4096] f32 of the same vector, or nullptr (debug / dumps)
    void* scratch = nullptr;       // device, gdn_scratch_bytes(); shared by all layers (one layer runs at a time)
    int layer = -1;                // layer index (debug only)
};

// defined in gdn.cuh
inline size_t gdn_scratch_bytes();
inline void gdn_enqueue(const GdnW& w, GdnState& st, const GdnIO& io, cudaStream_t s);

// ========================================================================================== sparse MLA
struct MlaW {
    GNW q_a_norm;           // d = 1536; its output is multiplied by alpha_q = sqrt(2560/1536)
    GNW kv_a_norm;          // d = 512;  its output is multiplied by alpha_kv = sqrt(2560/512) (the cached latent)
    ink::WQ q_b;            // 6144 x 1536 (Q4_K): head h = rows [192h, 192h+192) = [q_nope 128 | q_rope 64]
    ink::WQ iq_b;           // 8192 x 1536 (Q4_K): indexer head j = rows [128j, 128j+128)
    // q_b and iq_b are adjacent in one allocation (iq_b's planes directly follow q_b's), so one matvec over
    // qb_cat (14336 rows) computes both
    ink::WQ qb_cat;
    ink::WQ k_b;            // 16384 x 128 (Q5_0): row (h*512 + c) = k_b[h][c][0..128)   q_abs_h[c] = sum_d q_nope_h[d] * row
    ink::WQ v_b;            // 4096 x 512 (Q4_K): row (h*128 + d) = v_b[h][d][0..512)    o_h[d] = sum_c lat_h[c] * row
    const float* ik_norm = nullptr;    // [128] indexer key RMSNorm weight
    const double* rope_freq = nullptr; // [32] YaRN frequencies f_i (spec §6.1) in FP64, as the FP64 reference uses them;
                                       // the same for the main rope (interleaved pairs) and the indexer (NEOX, first 64)
};

// Per-layer caches; allocated by the pipeline for max_ctx positions. Rows of positions > pos are never read.
//   kv: [max_ctx][576] f16: [c (512) = GatedNorm(c_raw) * alpha_kv | k_rope (64) roped, interleaved pairs]
//   ik: [max_ctx][128] f16: rms(ik_raw) * ik_norm, NEOX-roped on dims 0..63
struct MlaState {
    half* kv = nullptr;
    half* ik = nullptr;
    int max_ctx = 0;
};

struct MlaIO {
    const int* pos = nullptr;      // device, position of this token (its cache rows are written at pos)
    const float* proj = nullptr;   // device [MLA_PROJ] f32
    int8_t* out_q8 = nullptr;      // device q8_1 of (concat_h o_h) * sigmoid(gate)  (4096)
    float* out_f32 = nullptr;      // device [4096] f32 of the same vector, or nullptr
    const int* force_sel = nullptr;// device [2048] absolute positions to attend to (-1 = unused entry, any order),
                                   // replacing the indexer's top-k; nullptr = free-running selection
    int* sel_out = nullptr;        // device [2048] or nullptr: the positions attended to (any order, -1 padded)
    void* scratch = nullptr;       // device, mla_scratch_bytes(max_ctx); shared by all MLA layers
    int layer = -1;                // layer index (debug only)
};

// defined in mla.cuh
inline size_t mla_scratch_bytes(int max_ctx);
inline void mla_enqueue(const MlaW& w, MlaState& st, const MlaIO& io, cudaStream_t s);

}  // namespace g4
