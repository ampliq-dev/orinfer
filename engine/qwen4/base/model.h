// model.h — Inkling-2-Mini constants, device weight structs, loader interface.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace ink {

constexpr int E = 2304, H = 24, HKV = 8, HD = 128, QD = H * HD /*3072*/, KVD = HKV * HD /*1024*/;
constexpr int NREL = 16, EXT = 1024, NSWA = 1024, NCONV = 4;
constexpr int NEXP = 128, TOPK = 8, FF = 1152;
constexpr int NPHYS = 24, CORE0 = 6, CORE1 = 18, PASSES = 3, BLOCK = 6, NVISIT = 48, NSLOT = 48;
constexpr int VOCAB = 200058, VOCAB_ROWS = 200064 /* head rows computed, multiple of 8 */;
constexpr int CTRL_R = 64;
// prefill chunk limit; the SWA KV ring holds window + chunk so a chunk never overwrites keys its own
// earlier queries still need
constexpr int PF_TMAX = 2048, SWA_RING = NSWA + PF_TMAX;
constexpr int C_TOT = 2 * KVD + 2 * E;  // conv history channels: K | V | attn-out | ffn-out
constexpr float EPS = 1e-6f, QK_CLIP = 22.627416610717773f, REL_CLIP = 8.0f;
constexpr float LOG_FLOOR = 8192.f, LOG_ALPHA = 0.10000000149011612f;
constexpr float SITU_B = 4.0f, SITU_LB = 25.0f, W_SCALE = 8.0f, SOFTCAP = 30.0f;

inline bool is_swa(int il) { return il % 6 != 5; }

// concatenated attention input projection, row segments (by activation):
//   seg0 (input 0): q [0,3072) gate [3072,6144) rel [6144,6528) sink [6528,6552)
//   seg1 (input 1): k [6552,7576) (+ kconv 32 rows on full layers)
//   seg2 (input 2): v (+ vconv 32 rows)
constexpr int CAT_Q = 0, CAT_G = 3072, CAT_R = 6144, CAT_S = 6528, CAT_K = 6552, CAT_SEG0 = 6552;
struct CatLayout {
    int k, kconv, v, vconv, rows;  // row offsets; kconv/vconv = -1 on SWA layers
};
inline CatLayout cat_layout(int il) {
    CatLayout c;
    c.k = CAT_K;
    if (is_swa(il)) { c.kconv = -1; c.v = CAT_K + KVD; c.vconv = -1; c.rows = c.v + KVD; }
    else { c.kconv = CAT_K + KVD; c.v = c.kconv + 32; c.vconv = c.v + KVD; c.rows = c.vconv + 32; }
    return c;
}

struct Q8M { int8_t* codes; half* scales; int rows; };           // Q8_0 planes
struct Q4KM { uint8_t* qs; uint8_t* meta; };                      // Q4_K planes (expert bank)
struct Q50M { uint8_t* qs; uint32_t* qh; half* d; };              // Q5_0 planes (expert bank)

// device weight formats (planes: see mv.cuh). The GGUF type of each tensor picks one; blocks are moved, never
// re-quantized. BF16 also holds F32 tensors whose values are exactly bf16 (checked at load).
// F_F8: E4M3 code bytes [rows][K] + one F32 scale per row (w = e4m3(code) * scale[row]; Ornith's native FP8 file)
enum Fmt { F_NONE = -1, F_Q8_0 = 0, F_Q4_K, F_Q5_0, F_NVFP4, F_Q5_K, F_Q6_K, F_IQ4_XS, F_IQ4_NL, F_BF16, F_F8, F_IQ3_XXS };
const char* fmt_name(int f);
// a matrix (or a row range of one) in some format: up to 4 plane pointers, already offset to its first row
struct WQ {
    int fmt = F_NONE;
    const void* p[4] = {nullptr, nullptr, nullptr, nullptr};
    int rows = 0;
    const float* es = nullptr;  // per-expert output scale (NVFP4 experts) or nullptr
};
// plane sizes of an R x K matrix in a device format
inline void plane_bytes(int fmt, size_t R, size_t K, size_t (&b)[4]) {
    b[0] = b[1] = b[2] = b[3] = 0;
    switch (fmt) {
        case F_Q8_0: b[0] = R * K; b[1] = R * K / 32 * 2; break;
        case F_Q4_K: b[0] = R * K / 2; b[1] = R * K / 256 * 16; break;
        case F_Q5_0: b[0] = R * K / 2; b[1] = R * K / 32 * 4; b[2] = R * K / 32 * 2; break;
        case F_NVFP4: b[0] = R * K / 2; b[1] = R * K / 16; break;
        case F_Q5_K: b[0] = R * K / 2; b[1] = R * K / 32 * 4; b[2] = R * K / 256 * 16; break;
        case F_Q6_K: b[0] = R * K / 2; b[1] = R * K / 4; b[2] = R * K / 16; b[3] = R * K / 256 * 2; break;
        case F_IQ4_XS: b[0] = R * K / 2; b[1] = R * K / 256 * 8; break;
        case F_IQ4_NL: b[0] = R * K / 2; b[1] = R * K / 32 * 2; break;
        case F_BF16: b[0] = R * K * 2; break;
        case F_F8: b[0] = R * K; b[1] = R * 4; break;
        case F_IQ3_XXS: b[0] = R * K / 4; b[1] = R * K / 8; b[2] = R * K / 128; break;
        default: fprintf(stderr, "plane_bytes: bad format %d\n", fmt); exit(1);
    }
}

// the same matrix starting at row r0 (all planes are row-major)
inline WQ wq_rows(const WQ& w, size_t K, long r0) {
    WQ o = w;
    size_t b[4]; plane_bytes(w.fmt, 1, K, b);
    for (int i = 0; i < 4; ++i) if (o.p[i]) o.p[i] = (const uint8_t*) o.p[i] + r0 * b[i];
    o.rows = w.rows - (int) r0;
    return o;
}
// one row segment of the concatenated attention input projection (cat_layout row space)
struct CatSeg { int row0, rows, act; WQ w; };
constexpr int MAX_SEG = 8;

struct Layer {
    Q8M cat, o;
    CatSeg seg[MAX_SEG]; int nseg = 0;  // cat as segments: merged Q8_0 row ranges of `cat` + other-format tensors
    WQ ctrl_down;    // 256 x 4608: q|k|v|ffn controllers (loop layers only); Q8_0 or BF16
    WQ ctrl_gf;      // 18432 x 64: per controller 4608 rows, gain/forget interleaved (row 2i gain, 2i+1 forget)
    WQ gu;           // 128 experts x 2304 rows, rows reordered [g0 g1 u0 u1 g2 g3 u2 u3 ...]
    WQ dn;           // 128 experts x 2304 rows, K = 1152
    float *q_clip, *rel_clip, *rel_bias, *k_conv, *v_conv, *attn_post_conv, *ffn_post_conv;
    float *attn_norm, *q_norm, *k_norm, *v_norm;  // attn_norm on SWA layers, q/k/v on full layers
    float *attn_res_query;  // [nq][E] (nullptr on layer 0)
    float *ffn_res_query, *ffn_norm, *router, *exp_b, *msg_query;
};

struct Model {
    Layer L[NPHYS];
    uint8_t* tok_embd;  // raw GGUF Q8_0 blocks, 72 blocks x 34 B per row
    float* tok_norm;
    WQ head;         // Q8_0 or Q6_K, VOCAB_ROWS rows
    float *out_norm, *out_res_query;
    void* arena = nullptr;
    size_t arena_bytes = 0;
};

void load_model(const char* path, Model& m);

}  // namespace ink
