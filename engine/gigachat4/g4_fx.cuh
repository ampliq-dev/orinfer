// g4_fx.cuh — GigaChat4 decode kernels for the native FP8 file (FP8 E4M3 128x128-block and BF16 weights) with F32
// activations between kernels. Built on fp8.cuh (tensor-core matvecs; activations split into f16 / bf16 parts inside
// the kernels, f32 accumulation, fixed-order reductions). Same data flow and partials as g4_kernels.cuh:
//   embedding (BF16 row) -> pre finish (writes s.xnf f32) -> projection (k_proj_fx, segments FP8 | BF16) -> block
//   -> output projection (k_out_f8, f32 block output s.vf, partials) -> post / pre finish -> router (unchanged) ->
//   gate/up (k_ffn_gu_fx: FP8 routed slots, BF16 shared / dense slot, clipped SwiGLU, f32 down inputs) ->
//   down (k_ffn_dn_fx, slot order, partials) -> ... -> head (k_head_bf, softcap).
#pragma once
#include "g4_kernels.cuh"
#include "fp8.cuh"
#include "q8f.cuh"

namespace g4 {
namespace dec {

inline wf8::F8W f8w(const WQ& w, int K) {
    wf8::F8W f; f.q = (const uint8_t*) w.p[0]; f.s = w.p[1]; f.lds = K / 128; f.br = 128; return f;
}
inline wf8::BFW bfw(const WQ& w) { return wf8::BFW{(const uint16_t*) w.p[0]}; }
__device__ __forceinline__ wf8::F8W f8w_d(const WQ& w, int K) {
    wf8::F8W f; f.q = (const uint8_t*) w.p[0]; f.s = w.p[1]; f.lds = K / 128; f.br = 128; return f;
}
// Q8_0 (llama.cpp's requantized file): codes int8 [rows][K] + half scales [rows][K / 32] (loader relayout)
__host__ __device__ __forceinline__ wq8::Q8W q8w(const WQ& w) { return wq8::Q8W{(const int8_t*) w.p[0], (const half*) w.p[1]}; }
// one 16-row tile (RT = 1) of an FP8 / Q8_0 / BF16 matrix with f32 activation x (one token)
template <int K, int NW>
__device__ __forceinline__ void mv_tile_any(const WQ& w, long row, const float* x, float* red, float* out) {
    if (w.fmt == F_F8) wf8::mv_block_f8<K, NW, 1, 1, 2, wf8::SC_BLK>(f8w_d(w, K), row, x, 0, red, out);
    else if (w.fmt == F_Q8_0) wq8::mv_block_q8<K, NW, 1, 1, 2>(q8w(w), row, x, 0, red, out);
    else wf8::mv_block_bf16<K, NW, 1, 1, 3>(wf8::BFW{(const uint16_t*) w.p[0]}, row, x, 0, red, out);
}

// warps per block (measured with fp8test bench): K = 2560 projections and gate/up 10, K = 768 down 6 (BF16 12 would
// be faster alone, but one block runs both), K = 4096 output projection 4, K = 8192 dense down 16
constexpr int PJ_NW = 10, GU_NW_F = 10, DN_NW_F = 6, OUT_NW_F = 4, DD_NW_F = 16, HD_NW_F = 10;

// x = token_embd[tok] (BF16 row); partials of the next GatedNorm
__global__ void __launch_bounds__(GN_T) k_embed_bf(Scr s, const uint16_t* __restrict__ emb, GNW next) {
    const int i = blockIdx.x * GN_T + threadIdx.x;
    const float v = bf2f(emb[(long) *s.tok * E + i]);
    s.x[i] = v;
    float p[NP];
    elem_parts(next, i, v, p);
    block_parts(p, s.partA + blockIdx.x * NP);
}

// partials of GatedNorm g over rows [row0, row0 + n) with values v (shared), fixed order; threads t < NP
__device__ __forceinline__ void rows_parts(const float* v, int row0, int n, const GNW& g, float* parts) {
    const int t = threadIdx.x;
    if (t < NP) {
        float p = 0.f;
        for (int r = 0; r < n; ++r) {
            const float y = v[r];
            p = t < 16 ? __fmaf_rn(bf2f(g.up[t * E + row0 + r]), __fmul_rn(g.w[row0 + r], y), p) : __fmaf_rn(y, y, p);
        }
        parts[t] = p;
    }
}

// ------------------------------------------------------------------------------------------ projection
// segments of FP8 / BF16 rows (K = E), f32 activation, f32 out; one 16-row tile per block
struct SegX {
    int nseg; int blk0[MAX_SEG + 1]; int row0[MAX_SEG]; WQ w[MAX_SEG];
    const float* x; float* y;
};
__global__ void __launch_bounds__(PJ_NW * 32) k_proj_fx(SegX P) {
    __shared__ __align__(16) float red[wf8::red_floats<PJ_NW, 1>()];
    __shared__ float out[16];
    int s = 0;
    while (s + 1 < P.nseg && (int) blockIdx.x >= P.blk0[s + 1]) ++s;
    const WQ& w = P.w[s];
    const long row = (long) (blockIdx.x - P.blk0[s]) * 16;
    mv_tile_any<E, PJ_NW>(w, row, P.x, red, out);
    if (threadIdx.x < 16) P.y[P.row0[s] + row + threadIdx.x] = out[threadIdx.x];
}
inline int seg_blocks_fx(const WQ& w) { return w.rows / 16; }

// ------------------------------------------------------------------------------------------ output projection
// E rows x 4096 FP8, f32 block output, partials of GatedNorm g per block (E / 16 parts)
__global__ void __launch_bounds__(OUT_NW_F * 32) k_out_f8(WQ w, const float* __restrict__ x, float* __restrict__ y, GNW g, float* parts) {
    __shared__ __align__(16) float red[wf8::red_floats<OUT_NW_F, 1>()];
    __shared__ float out[16];
    const int row0 = blockIdx.x * 16;
    mv_tile_any<GDN_VD, OUT_NW_F>(w, row0, x, red, out);
    if (threadIdx.x < 16) y[row0 + threadIdx.x] = out[threadIdx.x];
    rows_parts(out, row0, 16, g, parts + blockIdx.x * NP);
}

// ------------------------------------------------------------------------------------------ FFN
// gate/up of 16 rows of slot blockIdx.y (k < TOPK: routed expert ids[k], FP8 banks; TOPK: shared expert, BF16;
// ids == nullptr: the dense FFN, BF16, FW = FF0), clipped SwiGLU -> actD[slot][FW] f32
template <int FW>
__global__ void __launch_bounds__(GU_NW_F * 32) k_ffn_gu_fx(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ x, const int* ids, float* actD) {
    __shared__ __align__(16) float red[wf8::red_floats<GU_NW_F, 2>()];
    __shared__ float out[32];
    const int slot = blockIdx.y;
    const bool sh = slot == TOPK;
    const long r = (sh || ids == nullptr ? 0 : (long) ids[slot] * FW) + blockIdx.x * 16;
    const WQ& wg = sh ? gs : g;
    const WQ& wu = sh ? us : u;
    const long r0[2] = {r, r};
    if (wg.fmt == F_F8) {
        const wf8::F8W wt[2] = {f8w_d(wg, E), f8w_d(wu, E)};
        wf8::mv_block_f8<E, GU_NW_F, 2, 1, 2, wf8::SC_BLK>(wt, r0, x, 0, red, out);
    } else if (wg.fmt == F_Q8_0) {
        const wq8::Q8W wt[2] = {q8w(wg), q8w(wu)};
        wq8::mv_block_q8<E, GU_NW_F, 2, 1, 2>(wt, r0, x, 0, red, out);
    } else {
        const wf8::BFW wt[2] = {wf8::BFW{(const uint16_t*) wg.p[0]}, wf8::BFW{(const uint16_t*) wu.p[0]}};
        wf8::mv_block_bf16<E, GU_NW_F, 2, 1, 3>(wt, r0, x, 0, red, out);
    }
    if (threadIdx.x < 16) {
        const float gg = fminf(out[threadIdx.x], SWIGLU_LIM);
        const float uu = fminf(fmaxf(out[16 + threadIdx.x], -SWIGLU_LIM), SWIGLU_LIM);
        actD[(long) slot * FW + blockIdx.x * 16 + threadIdx.x] = silu(gg) * uu;
    }
}

// down of NS slots summed in slot order (routed weighted by wts, shared / dense weight 1) into m[E]; partials of g.
// MoE: K = FF, routed FP8 bank rows ids[k] * E + row, shared BF16. Dense: NS = 1, BF16, K = FF0.
template <int K, int NW, int NS>
__global__ void __launch_bounds__(NW * 32) k_ffn_dn_fx(WQ d, WQ ds, const float* __restrict__ actD, const int* ids, const float* wts, float* __restrict__ m,
                                                       GNW g, float* parts) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, 1>()];
    __shared__ float out[16];
    __shared__ float acc_s[16];
    const int row0 = blockIdx.x * 16;
    float acc = 0.f;
    for (int sl = 0; sl < NS; ++sl) {
        const bool sh = NS == 1 || sl == TOPK;
        const WQ& w = sh ? ds : d;
        const float* xs = actD + (long) sl * K;
        mv_tile_any<K, NW>(w, sh ? (long) row0 : (long) ids[sl] * E + row0, xs, red, out);
        if (threadIdx.x < 16) acc = __fmaf_rn(sh ? 1.f : wts[sl], out[threadIdx.x], acc);
    }
    if (threadIdx.x < 16) { m[row0 + threadIdx.x] = acc; acc_s[threadIdx.x] = acc; }
    __syncthreads();
    rows_parts(acc_s, row0, 16, g, parts + blockIdx.x * NP);
}

// MoE gate/up and down with the routed format fixed at compile time (FP8 or Q8_0 banks, BF16 shared expert). The
// generic kernels above carry all three formats, which costs registers (128 + a 224-byte stack frame for gate/up, one
// resident block per SM) and serialises the nine slots of the down in one block. Measured with fxbench (exclusive,
// synthetic banks of the real shapes): FP8 gate/up 299 -> 226 us, down 132 -> 117 us; Q8_0 347 -> 260 and 174 -> 135 us.
// Every per-slot value is computed by the same block function with the same template arguments, and the slot sum is
// the same fmaf chain in the same order: outputs are bit-identical to k_ffn_gu_fx / k_ffn_dn_fx (fxbench checks it).
// The shared slot (BF16, twice the bytes per block) is scheduled first (blockIdx.y = 0) so it does not form the tail.
inline bool& ffn_generic() { static bool v = getenv("G4_FFN_GENERIC") != nullptr; return v; }   // A/B (env or g4pf bench --tgab)
inline bool ffn_moe_split(const Layer& L) {
    return !ffn_generic() && (L.gate.fmt == F_F8 || L.gate.fmt == F_Q8_0) && L.up.fmt == L.gate.fmt && L.down.fmt == L.gate.fmt &&
           L.sh_gate.fmt == F_BF16 && L.sh_up.fmt == F_BF16 && L.sh_down.fmt == F_BF16;
}
// y0: first slot index of this launch in the order (shared, routed 0..7): the plain launch has gridDim.y = 9, y0 = 0;
// OPT_SIDE launches the shared slot alone (y = 1, y0 = 0) on the side stream and the routed ones with y = 8, y0 = 1.
template <int RF>
__global__ void __launch_bounds__(GU_NW_F * 32, 2) k_ffn_gu_moe(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ x, const int* ids, float* actD,
                                                                  int y0 = 0) {
    __shared__ __align__(16) float red[wf8::red_floats<GU_NW_F, 2>()];
    __shared__ float out[32];
    const int slot = ((int) blockIdx.y + y0 + TOPK) % NSLOT;
    const bool sh = slot == TOPK;
    const long r = (sh ? 0 : (long) ids[slot] * FF) + blockIdx.x * 16;
    const long r0[2] = {r, r};
    if (!sh) {
        if constexpr (RF == F_F8) {
            const wf8::F8W wt[2] = {f8w_d(g, E), f8w_d(u, E)};
            wf8::mv_block_f8<E, GU_NW_F, 2, 1, 2, wf8::SC_BLK>(wt, r0, x, 0, red, out);
        } else {
            const wq8::Q8W wt[2] = {q8w(g), q8w(u)};
            wq8::mv_block_q8<E, GU_NW_F, 2, 1, 2>(wt, r0, x, 0, red, out);
        }
    } else {
        const wf8::BFW wt[2] = {wf8::BFW{(const uint16_t*) gs.p[0]}, wf8::BFW{(const uint16_t*) us.p[0]}};
        wf8::mv_block_bf16<E, GU_NW_F, 2, 1, 3>(wt, r0, x, 0, red, out);
    }
    if (threadIdx.x < 16) {
        const float gg = fminf(out[threadIdx.x], SWIGLU_LIM);
        const float uu = fminf(fmaxf(out[16 + threadIdx.x], -SWIGLU_LIM), SWIGLU_LIM);
        actD[(long) slot * FF + blockIdx.x * 16 + threadIdx.x] = silu(gg) * uu;
    }
}
// one 16-row tile of one slot per block -> outS[slot][E]
// SUM (OPT_DNSUM): the last of the nine blocks of row tile blockIdx.x to finish (counter tick[blockIdx.x], reset by it)
// also does what k_ffn_dn_sum does for that tile (same slot-order fmaf chain, same partials), reading the other slots
// through L2. The arrivals may come from two launches (OPT_SIDE: shared slot on the side stream); the routed blocks
// run after the router, so whichever block arrives ninth sees wts complete.
struct DnSum { const float* wts; float* m; GNW g; float* parts; int* tick; };
template <int RF, bool SUM = false>
__global__ void __launch_bounds__(DN_NW_F * 32) k_ffn_dn_slots(WQ d, WQ ds, const float* __restrict__ actD, const int* ids, float* __restrict__ outS,
                                                                int y0 = 0, DnSum S = DnSum{}) {
    __shared__ __align__(16) float red[wf8::red_floats<DN_NW_F, 1>()];
    __shared__ float out[16];
    const int sl = ((int) blockIdx.y + y0 + TOPK) % NSLOT;
    const bool sh = sl == TOPK;
    const int row0 = blockIdx.x * 16;
    const float* xs = actD + (long) sl * FF;
    if (sh) wf8::mv_block_bf16<FF, DN_NW_F, 1, 1, 3>(wf8::BFW{(const uint16_t*) ds.p[0]}, (long) row0, xs, 0, red, out);
    else if constexpr (RF == F_F8) wf8::mv_block_f8<FF, DN_NW_F, 1, 1, 2, wf8::SC_BLK>(f8w_d(d, FF), (long) ids[sl] * E + row0, xs, 0, red, out);
    else wq8::mv_block_q8<FF, DN_NW_F, 1, 1, 2>(q8w(d), (long) ids[sl] * E + row0, xs, 0, red, out);
    if (threadIdx.x < 16) outS[(long) sl * E + row0 + threadIdx.x] = out[threadIdx.x];
    if constexpr (SUM) {
        __shared__ int last;
        __shared__ float acc_s[16];
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) last = atomicAdd(S.tick + blockIdx.x, 1) == NSLOT - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (threadIdx.x < 16) {
            float acc = 0.f;
            for (int k = 0; k < NSLOT; ++k) acc = __fmaf_rn(k == TOPK ? 1.f : __ldcg(S.wts + k), __ldcg(outS + (long) k * E + row0 + threadIdx.x), acc);
            S.m[row0 + threadIdx.x] = acc;
            acc_s[threadIdx.x] = acc;
        }
        if (threadIdx.x == 0) S.tick[blockIdx.x] = 0;
        __syncthreads();
        rows_parts(acc_s, row0, 16, S.g, S.parts + blockIdx.x * NP);
    }
}
// slot-order weighted sum (routed wts[k], shared 1) into m[E] and the partials of GatedNorm g, 16 rows per block
__global__ void __launch_bounds__(32) k_ffn_dn_sum(const float* __restrict__ outS, const float* wts, float* __restrict__ m, GNW g, float* parts) {
    __shared__ float acc_s[16];
    const int row0 = blockIdx.x * 16;
    if (threadIdx.x < 16) {
        float acc = 0.f;
        for (int sl = 0; sl < NSLOT; ++sl) acc = __fmaf_rn(sl == TOPK ? 1.f : wts[sl], outS[(long) sl * E + row0 + threadIdx.x], acc);
        m[row0 + threadIdx.x] = acc;
        acc_s[threadIdx.x] = acc;
    }
    __syncthreads();
    rows_parts(acc_s, row0, 16, g, parts + blockIdx.x * NP);
}

// ------------------------------------------------------------------------------------------ head
__global__ void __launch_bounds__(HD_NW_F * 32) k_head_bf(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y) {
    __shared__ __align__(16) float red[wf8::red_floats<HD_NW_F, 1>()];
    __shared__ float out[16];
    const long row0 = (long) blockIdx.x * 16;
    wf8::mv_block_bf16<E, HD_NW_F, 1, 1, 3>(wf8::BFW{W}, row0, x, 0, red, out);
    if (threadIdx.x < 16) y[row0 + threadIdx.x] = SOFTCAP * tanhf(out[threadIdx.x] / SOFTCAP);
}

}  // namespace dec
}  // namespace g4
