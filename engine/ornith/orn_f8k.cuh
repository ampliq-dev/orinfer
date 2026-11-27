// orn_f8k.cuh — decode kernels for the FP8-derived files (native F8_E4M3 + per-row scale, BF16), built on the shared
// block matvecs of fp8.cuh (namespace wf8: tensor cores, F32 activations split into f16 hi + lo for FP8 (SPLIT 2) and
// bf16 hi + mid + lo for BF16 (SPLIT 3), weights exact, deterministic split-K). One token per call (NT = 1).
// Every kernel here takes F32 activations: no q8_1 rounding anywhere on this path.
//
//   k_embed_bf16     x = token_embd[tok] (BF16 row) + partials of x^2
//   k_out_w          output projection (E rows, K = 4096) + residual + partials; F8 or BF16 weight
//   k_ffn_gu_f8      gate and up of the 8 routed experts and the shared one (slot 8) in one block per 16 rows
//                    (two row tiles: gate, up), SwiGLU -> f32 down input [NSLOT][FF]
//   k_ffn_dn_f8      down of the 9 slots, summed in slot order with the router weights, + residual + partials
// Projections and the head use wf8::k_mv_f8 / wf8::k_mv_bf16 directly.
#pragma once
#include "orn_kernels.cuh"
#include "fp8.cuh"

namespace orn {
namespace dec {

constexpr int F8_SPLIT = 2, BF_SPLIT = 3;
// warps per block (first choice from the header's measurements: retune for K = 2048 / 4096 / 512)
constexpr int NW_PROJ = 8, NW_OUT = 8, NW_GU = 8, NW_DN = 4, NW_HEAD = 8;

__host__ __device__ inline wf8::F8W f8w(const WQ& w) { wf8::F8W f; f.q = (const uint8_t*) w.p[0]; f.s = w.p[1]; return f; }
__host__ __device__ inline wf8::BFW bfw(const WQ& w) { wf8::BFW b; b.w = (const uint16_t*) w.p[0]; return b; }

__global__ void __launch_bounds__(NT_N) k_embed_bf16(Scr s, const uint16_t* __restrict__ emb) {
    const int i = blockIdx.x * NT_N + threadIdx.x;
    const float v = bf2f(emb[(long) *s.tok * E + i]);
    s.x[i] = v;
    const float p = block_sum<NT_N / 32>(v * v);
    if (threadIdx.x == 0) s.partA[blockIdx.x] = p;
}

// m = W xin (E rows, 16 per block); x += m; partials of x^2 per block (grid E / 16 = 128)
template <int K, int NW, bool F8>
__global__ void __launch_bounds__(NW * 32) k_out_w(WQ w, const float* __restrict__ xin, float* __restrict__ m, float* __restrict__ x,
                                                   float* parts) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, 1>()];
    __shared__ float out[16];
    const long row0 = (long) blockIdx.x * 16;
    if constexpr (F8) wf8::mv_block_f8<K, NW, 1, 1, F8_SPLIT, wf8::SC_ROWF>(f8w(w), row0, xin, K, red, out);
    else wf8::mv_block_bf16<K, NW, 1, 1, BF_SPLIT>(bfw(w), row0, xin, K, red, out);
    float p = 0.f;
    if (threadIdx.x < 16) {
        const long r = row0 + threadIdx.x;
        m[r] = out[threadIdx.x];
        const float xn = x[r] + out[threadIdx.x];
        x[r] = xn; p = xn * xn;
    }
    p = block_sum<NW>(p);
    if (threadIdx.x == 0) parts[blockIdx.x] = p;
}
constexpr int OUTW_BLOCKS = E / 16;

// grid (FF / 16, NSLOT)
template <int NW>
__global__ void __launch_bounds__(NW * 32) k_ffn_gu_f8(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ xin, const int* ids, float* actDf) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, 2>()];
    __shared__ float out[32];
    const int slot = blockIdx.y;
    const bool sh = slot == TOPK;
    const long r0 = (sh ? 0 : (long) ids[slot] * FF) + blockIdx.x * 16;
    const wf8::F8W wt[2] = {f8w(sh ? gs : g), f8w(sh ? us : u)};
    const long rr[2] = {r0, r0};
    wf8::mv_block_f8<E, NW, 2, 1, F8_SPLIT, wf8::SC_ROWF>(wt, rr, xin, E, red, out);
    if (threadIdx.x < 16) actDf[slot * FF + blockIdx.x * 16 + threadIdx.x] = silu(out[threadIdx.x]) * out[16 + threadIdx.x];
}

// grid E / 16
template <int NW>
__global__ void __launch_bounds__(NW * 32) k_ffn_dn_f8(WQ d, WQ ds, const float* __restrict__ actDf, const int* ids, const float* wts,
                                                       float* __restrict__ m, float* __restrict__ x, float* parts) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, 1>()];
    __shared__ float out[16];
    const long row0 = (long) blockIdx.x * 16;
    float acc = 0.f;
    for (int sl = 0; sl < NSLOT; ++sl) {
        const bool sh = sl == TOPK;
        wf8::mv_block_f8<FF, NW, 1, 1, F8_SPLIT, wf8::SC_ROWF>(f8w(sh ? ds : d), (sh ? 0 : (long) ids[sl] * E) + row0, actDf + sl * FF, FF,
                                                              red, out);
        if (threadIdx.x < 16) acc += wts[sl] * out[threadIdx.x];
    }
    float p = 0.f;
    if (threadIdx.x < 16) {
        const long r = row0 + threadIdx.x;
        m[r] = acc;
        const float xn = x[r] + acc;
        x[r] = xn; p = xn * xn;
    }
    p = block_sum<NW>(p);
    if (threadIdx.x == 0) parts[blockIdx.x] = p;
}

// y[0 .. w.rows) = W xin, F8 (per-row F32 scales) or BF16, K = E
inline void mv_e(const WQ& w, const float* xin, float* y, cudaStream_t st) {
    if (w.fmt == F_F8) wf8::k_mv_f8<E, NW_PROJ, 1, 1, F8_SPLIT, wf8::SC_ROWF><<<w.rows / 16, NW_PROJ * 32, 0, st>>>(f8w(w), xin, E, y, 0);
    else wf8::k_mv_bf16<E, NW_PROJ, 1, 1, BF_SPLIT><<<w.rows / 16, NW_PROJ * 32, 0, st>>>(bfw(w), xin, E, y, 0);
}

}  // namespace dec
}  // namespace orn
