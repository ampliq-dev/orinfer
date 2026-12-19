// muse_cfg.h — Muse Glimmer 1.5 30B dimensions and shared constants.
#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define MUSE_HD __host__ __device__
#else
#define MUSE_HD
#endif

namespace muse {

constexpr int E        = 6656;    // hidden
constexpr int NL       = 52;      // layers
constexpr int NH       = 32;      // query heads
constexpr int NKV      = 2;       // kv heads
constexpr int HD       = 128;     // head_dim
constexpr int DQ       = NH * HD; // 4096
constexpr int DKV      = NKV * HD;// 256
constexpr int FF       = 19968;   // SwiGLU intermediate
constexpr int VOCAB    = 202048;
constexpr int WIN      = 2048;    // sliding window (local layers)
constexpr int NLOC     = 39;      // local layers (3 of every 4)
constexpr int NGLB     = 13;      // global layers (every forth, starting at 3)
constexpr int RMAX     = 16;      // max target batch (anchor + 15 drafts)
constexpr int BQ       = 8;       // query tokens per attention block
constexpr int FK       = 32;      // attention key tile
constexpr int FRING    = 2048;    // target feature ring (positions)
constexpr int NTAP     = 5;       // dflash target taps
constexpr int TAP_LAYERS[NTAP] = {2, 14, 26, 38, 50};
constexpr int TMAX_PF  = 512;     // prefill chunk size (also staging rows)
constexpr int NBUF_ROWS = TMAX_PF;

constexpr int DF_NL    = 5;
constexpr int DF_NH    = 32;
constexpr int DF_NKV   = 8;
constexpr int DF_FF    = 19968;
constexpr int DF_HD    = 128;
constexpr int DF_DQ    = DF_NH * DF_HD;   // 4096
constexpr int DF_DKV   = DF_NKV * DF_HD;  // 1024
constexpr int DF_B     = 16;              // block size
constexpr int DF_KMAX  = 15;              // draft tokens per block
constexpr int DF_FC_K  = NTAP * E;        // 33280
constexpr int DF_RANK  = 256;
constexpr int DF_TOPK  = 16;
constexpr int DF_NG    = E / 16;          // conv groups 416
constexpr int DF_CONV_ROWS = 2 * 2 * DF_NG; // 1664
constexpr int DF_MASK_TOK = 201818;
constexpr int DF_WIN   = 2048;

constexpr float RMS_EPS      = 1e-5f;
constexpr float POST_NORM_EPS = 1e-8f;
constexpr float ROPE_THETA   = 500000.f;
constexpr float LOGIT_SCALE  = 0.1961161345243454f;
constexpr float LOGIT_CAP    = 20.f;

MUSE_HD inline bool is_local_layer(int il) { return (il & 3) != 3; }
MUSE_HD inline int local_idx(int il) { return (il >> 2) * 3 + (il & 3); }
MUSE_HD inline int global_idx(int il) { return il >> 2; }
MUSE_HD inline int tap_idx(int il) {
    if (il == 2) return 0;
    if (il == 14) return 1;
    if (il == 26) return 2;
    if (il == 38) return 3;
    if (il == 50) return 4;
    return -1;
}

} // namespace muse
