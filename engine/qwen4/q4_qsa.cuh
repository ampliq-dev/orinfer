// q4_qsa.cuh — QSA block selection (attention layers), shared by the token path (attn.cuh) and the chunk path
// (q4_pf_attn.cuh). Math (tools/q4/REF.md, llama.cpp qwen4exp.cpp):
//   position p sees the complete blocks b with 4b + 3 <= p: nvis = (p + 1) / 4;
//   score_b = sum_h relu(iq_h . ikp_b) (the 1 / sqrt(128) factor does not change the order and is left out);
//   nvis <= IDX_TOPB: every block (dense causal); else the IDX_TOPB highest scores, ties -> lower block first;
//   plus the tail positions [4 nvis, p].
// One block of SEL_T threads per selecting row; scores in dynamic shared memory up to SMEM_SC blocks (positions up to
// 131,072), the blocks beyond that in a per-row global slot (ovf(), allocated by the engine when max_ctx needs it; it
// stays in L2 for one row). Selection = exact radix select of the IDX_TOPB-th largest score (scores are >= 0, so
// their bit patterns order like the values), then one ordered pass that takes every block above the threshold and
// the first `need` blocks equal to it.
#pragma once
#include "q4_cfg.h"

#include <algorithm>

namespace qw {
namespace qsa {

constexpr int SEL_T = 1024, SEL_W = SEL_T / 32;
constexpr int MAX_SEL_CTX = 262144;  // positions (cache size limit of the engine)
constexpr int SMEM_SC = 32768;       // scores kept in shared memory (128 KB)
inline size_t sel_smem(int max_ctx) { return (size_t) std::min(max_ctx / KPOOL, SMEM_SC) * 4; }
// global overflow slots: row slot r at ovf() + r * ovf_stride() (floats), rows of a chunk up to PF_TMAX
inline float*& ovf() { static float* p = nullptr; return p; }
inline size_t& ovf_stride() { static size_t n = 0; return n; }
inline size_t ovf_floats(int max_ctx) { return max_ctx / KPOOL > SMEM_SC ? (size_t) (max_ctx / KPOOL - SMEM_SC) : 0; }

// score of block i: shared memory below SMEM_SC, the row's global slot above
struct Sc {
    float* sh; float* g;
    __device__ __forceinline__ float& operator[](int i) const { return i < SMEM_SC ? sh[i] : g[i - SMEM_SC]; }
};

// scores of blocks [0, nvis) for the normed + roped indexer query iq [IDX_H][IDX_D] -> sc (shared). Warp per block.
__device__ __forceinline__ void scores(const float* __restrict__ iq, const float* __restrict__ ikp, int nvis, const Sc& sc) {
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    float q[IDX_H][4];
#pragma unroll
    for (int h = 0; h < IDX_H; ++h) {
        const float4 v = reinterpret_cast<const float4*>(iq + h * IDX_D)[l];
        q[h][0] = v.x; q[h][1] = v.y; q[h][2] = v.z; q[h][3] = v.w;
    }
    for (int b = w; b < nvis; b += SEL_W) {
        const float4 k = __ldg(reinterpret_cast<const float4*>(ikp + (size_t) b * IDX_D) + l);
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < IDX_H; ++h) {
            float d = q[h][0] * k.x + q[h][1] * k.y + q[h][2] * k.z + q[h][3] * k.w;
#pragma unroll
            for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            s += fmaxf(d, 0.f);
        }
        if (l == 0) sc[b] = s;
    }
}

// threshold bits of the K-th largest of sc[0, n) and the number of entries strictly above it
__device__ __forceinline__ void kth(const Sc& sc, int n, int K, unsigned& thr, int& above) {
    __shared__ int hist[256];
    __shared__ unsigned s_pref;
    __shared__ int s_k;
    if (threadIdx.x == 0) { s_pref = 0u; s_k = K; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int sh = 24 - 8 * pass;
        const unsigned hmask = pass == 0 ? 0u : 0xFFFFFFFFu << (sh + 8);
        for (int i = threadIdx.x; i < 256; i += SEL_T) hist[i] = 0;
        __syncthreads();
        const unsigned pref = s_pref;
        for (int i = threadIdx.x; i < n; i += SEL_T) {
            const unsigned u = __float_as_uint(sc[i]);
            if ((u & hmask) == pref) atomicAdd(&hist[(u >> sh) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {   // from the top bin down: the bin holding the k-th largest
            int k = s_k, d = 255;
            for (; d > 0; --d) { if (hist[d] >= k) break; k -= hist[d]; }
            s_k = k;
            s_pref = pref | ((unsigned) d << sh);
        }
        __syncthreads();
    }
    thr = s_pref;
    above = K - s_k;   // s_k = how many of the threshold value are still needed
}

// ordered pass over blocks [0, n): calls take(b, rank) for every selected block, rank = its index among the selected
// ones (ascending block order). Every thread must call it.
template <class Take>
__device__ __forceinline__ void select_pass(const Sc& sc, int n, unsigned thr, int need, Take take) {
    __shared__ int wt[SEL_W], ws[SEL_W];
    __shared__ int base_t, base_s;
    if (threadIdx.x == 0) { base_t = 0; base_s = 0; }
    __syncthreads();
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    for (int c0 = 0; c0 < n; c0 += SEL_T) {
        const int b = c0 + threadIdx.x;
        const unsigned u = b < n ? __float_as_uint(sc[b]) : 0u;
        const bool tie = b < n && u == thr, gt = b < n && u > thr;
        const unsigned bt = __ballot_sync(0xffffffffu, tie);
        if (l == 0) wt[w] = __popc(bt);
        __syncthreads();
        int pre_t = base_t;
        for (int k = 0; k < w; ++k) pre_t += wt[k];
        pre_t += __popc(bt & ((1u << l) - 1u));
        const bool sel = gt || (tie && pre_t < need);
        const unsigned bs = __ballot_sync(0xffffffffu, sel);
        if (l == 0) ws[w] = __popc(bs);
        __syncthreads();
        int pre_s = base_s;
        for (int k = 0; k < w; ++k) pre_s += ws[k];
        pre_s += __popc(bs & ((1u << l) - 1u));
        if (sel) take(b, pre_s);
        __syncthreads();
        if (threadIdx.x == 0) {
            int a = 0, s = 0;
            for (int k = 0; k < SEL_W; ++k) { a += wt[k]; s += ws[k]; }
            base_t += a; base_s += s;
        }
        __syncthreads();
    }
}

// token path: the position list of the token at *pos_p -> list[0, *nsel); *nsel = -1 when the row is dense
__global__ void __launch_bounds__(SEL_T) k_sel_tok(const float* __restrict__ iq, const float* __restrict__ ikp, const int* pos_p, int* list, int* nsel,
                                                   float* ovf) {
    extern __shared__ float sh[];
    const Sc sc{sh, ovf};
    const int p = *pos_p, nvis = (p + 1) / KPOOL;
    if (nvis <= IDX_TOPB) { if (threadIdx.x == 0) *nsel = -1; return; }
    scores(iq, ikp, nvis, sc);
    __syncthreads();
    unsigned thr; int above;
    kth(sc, nvis, IDX_TOPB, thr, above);
    select_pass(sc, nvis, thr, IDX_TOPB - above, [&](int b, int r) {
#pragma unroll
        for (int k = 0; k < KPOOL; ++k) list[r * KPOOL + k] = b * KPOOL + k;
    });
    const int ntail = p - KPOOL * nvis + 1;
    if (threadIdx.x < ntail) list[IDX_TOPB * KPOOL + threadIdx.x] = KPOOL * nvis + threadIdx.x;
    if (threadIdx.x == 0) *nsel = IDX_TOPB * KPOOL + ntail;
}

// chunk path: rows t of the chunk (position pos0 + t) -> bitmap rows bits[t][wpr] over blocks (only rows that select;
// the attention kernel treats rows with nvis <= IDX_TOPB as dense and never reads their bitmap). iq [T][IDX_H][IDX_D].
__global__ void __launch_bounds__(SEL_T) k_sel_rows(const float* __restrict__ iq, const float* __restrict__ ikp, const int* pos0_p, int wpr, unsigned* bits,
                                                    float* ovf, size_t ovf_stride) {
    extern __shared__ float sh[];
    const int t = blockIdx.x, p = *pos0_p + t, nvis = (p + 1) / KPOOL;
    const Sc sc{sh, ovf ? ovf + (size_t) t * ovf_stride : nullptr};
    if (nvis <= IDX_TOPB) return;
    unsigned* row = bits + (size_t) t * wpr;
    for (int i = threadIdx.x; i < wpr; i += SEL_T) row[i] = 0u;
    scores(iq + (size_t) t * IDX_H * IDX_D, ikp, nvis, sc);
    __syncthreads();
    unsigned thr; int above;
    kth(sc, nvis, IDX_TOPB, thr, above);
    select_pass(sc, nvis, thr, IDX_TOPB - above, [&](int b, int) { atomicOr(&row[b >> 5], 1u << (b & 31)); });
}

}  // namespace qsa
}  // namespace qw
