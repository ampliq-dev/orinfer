// g4_verify.cuh — verify rows for speculative decoding (included by g4_spec.cuh): R consecutive tokens at positions
// pos .. pos+R-1 through the whole pipeline in one pass. Every row's logits must be bit-identical to the plain decode
// step of the same token at the same position, and after commit(n) the recurrent state and both caches must be exactly
// what n plain steps leave.
//
// How bit-identity is kept:
//   - small per-row kernels (embedding, GatedNorm finishes, router, argmax) are the decode kernels themselves, launched
//     once per row with that row's scratch pointers, on forked streams inside the graph (same compiled code);
//   - weight-heavy kernels are multi-row versions that load each weight tile once and run the decode kernel's per-row
//     arithmetic for every row (the same mv:: tile functions; FP8 / BF16 block functions with NT tokens, whose rows are
//     bit-identical to NT = 1); every expression outside those is copied from the decode kernel;
//   - the attention blocks have their own verify entry points: gdn_enqueue_spec / gdn_commit (stash and replay) and
//     mla_enqueue_rows (rows bit-identical to one-row calls; rejected cache rows lie beyond the committed position and
//     are rewritten before anything reads them);
//   - routed experts: the union of the R rows' experts is formed on the device; each distinct expert is read once and
//     applied to the rows that chose it; each row's down outputs are summed in its own slot order.
// The whole-pipeline check is `g4 vcheck` (memcmp of logits against plain steps, state after commit).
#pragma once
#include <type_traits>

namespace g4 {
constexpr int VR_MAX = 8;                         // rows per verify call (MLA_RMAX; GDN stash R_max)
constexpr int VU_MAX = TOPK * VR_MAX + 1;         // distinct experts of one call + the shared expert (entry 0)

namespace vk {
using namespace dec;

__global__ void k_vpos(const int* pos, int* vpos) { if (threadIdx.x < VR_MAX) vpos[threadIdx.x] = *pos + threadIdx.x; }
__global__ void k_pos_add_dev(int* pos, const int* n) { *pos += *n; }

// union of the experts of R rows: entry 0 = the shared expert (slot TOPK in every row), entries 1.. = distinct routed
// experts in increasing id order; uslot[u][r] = slot of entry u in row r, or -1
struct Uni { int nu; int exp[VU_MAX]; signed char slot[VU_MAX][VR_MAX]; };
__global__ void k_union(const int* ids, int ldi, int R, Uni* U) {
    if (threadIdx.x) return;
    int ex[VU_MAX - 1]; int n = 0;
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < TOPK; ++k) {
            const int x = ids[r * ldi + k];
            int j = 0;
            while (j < n && ex[j] < x) ++j;
            if (j < n && ex[j] == x) continue;
            for (int q = n; q > j; --q) ex[q] = ex[q - 1];
            ex[j] = x; ++n;
        }
    U->nu = n + 1;
    U->exp[0] = -1;
    for (int r = 0; r < VR_MAX; ++r) U->slot[0][r] = r < R ? TOPK : -1;
    for (int j = 0; j < n; ++j) {
        U->exp[j + 1] = ex[j];
        for (int r = 0; r < VR_MAX; ++r) {
            int s = -1;
            if (r < R) for (int k = 0; k < TOPK; ++k) if (ids[r * ldi + k] == ex[j]) s = k;
            U->slot[j + 1][r] = (signed char) s;
        }
    }
}

// ------------------------------------------------------------------------------------------ 4-bit file
// concatenated projection (k_mv_seg) for R rows: activation row r at a + r * lda, output row r at y + r * ldy
struct SegPR {
    int nseg; int blk0[MAX_SEG + 1]; int row0[MAX_SEG]; WQ w[MAX_SEG];
    const int8_t* a; int lda; float* y; int ldy; int R;
};
template <class F>
__device__ __forceinline__ void seg_rows_r(const F& f, int lb, int rows, const SegPR& P, float* ybase) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int wg = lb * SEG_NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, (long) wg * RPW, t);
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = 0; r < P.R; ++r) {
        float out[RPW];
        mv::tile_dot<F, E, RPW>(f, t, mv::Act<E>{P.a + (size_t) r * P.lda}, out);
        float* y = ybase + (size_t) r * P.ldy;
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i && wg * RPW + i < rows) y[wg * RPW + i] = out[i];
    }
}
__global__ void __launch_bounds__(SEG_NW * 32) k_mv_seg_r(SegPR P) {
    int s = 0;
    while (s + 1 < P.nseg && (int) blockIdx.x >= P.blk0[s + 1]) ++s;
    const WQ& w = P.w[s];
    const int lb = blockIdx.x - P.blk0[s];
    float* y = P.y + P.row0[s];
    if (w.fmt == F_Q4_K) seg_rows_r(mv::FQ4K<E>::mk(w.p[0], w.p[1], 0, 0), lb, w.rows, P, y);
    else if (w.fmt == F_Q6_K) seg_rows_r(mv::FQ6K<E>::mk(w.p[0], w.p[1], w.p[2], w.p[3]), lb, w.rows, P, y);
}

// output projection (k_mv_part_q4kf2<4096, R_, MODE>) for NT rows: x row t at x + t * GDN_VD, y row t at y + t * E,
// partials row t at parts + t * MAX_PARTS * NP. Per row the arithmetic of the decode kernel, written out the same way.
template <int K, int R_, int MODE, int NT>
__global__ void __launch_bounds__(256) k_out_q4_r(WQ w, const float* __restrict__ x, float* __restrict__ y, GNW g, float* parts) {
    constexpr int CPR = K / 32;
    static_assert(CPR == 8 * 16, "K = 4096");
    static_assert(R_ % 2 == 0 && R_ <= 256, "R");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, hl = lane >> 4;
    const int kc = warp * 16 + (lane & 15), sb = kc >> 3, j = (kc & 7) >> 1, h = kc & 1;
    const int ol = sb * 256 + 64 * j + 16 * h, oh = ol + 32;
    const int row0 = blockIdx.x * R_;
    const uint8_t* qs = (const uint8_t*) w.p[0];
    const uint8_t* meta = (const uint8_t*) w.p[1];
    float gl[NT], gh[NT], slo[NT], shi[NT];
    int XL[NT][8], XH[NT][8];
    float xl[NT][16], xh[NT][16];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float* xt = x + (size_t) t * K;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(xt + ol) + q), b = __ldg(reinterpret_cast<const float4*>(xt + oh) + q);
            xl[t][4 * q] = a.x; xl[t][4 * q + 1] = a.y; xl[t][4 * q + 2] = a.z; xl[t][4 * q + 3] = a.w;
            xh[t][4 * q] = b.x; xh[t][4 * q + 1] = b.y; xh[t][4 * q + 2] = b.z; xh[t][4 * q + 3] = b.w;
        }
        gl[t] = 0.f; gh[t] = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) { gl[t] += xl[t][k]; gh[t] += xh[t][k]; }
        slo[t] = 0.f; shi[t] = 0.f;
        if constexpr (MODE == 1) {
            float ml = 0.f, mh = 0.f;
#pragma unroll
            for (int k = 0; k < 16; ++k) { ml = fmaxf(ml, fabsf(xl[t][k])); mh = fmaxf(mh, fabsf(xh[t][k])); }
            slo[t] = ml / 32767.f; shi[t] = mh / 32767.f;
            const float il = ml > 0.f ? 32767.f / ml : 0.f, ih = mh > 0.f ? 32767.f / mh : 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int a0 = __float2int_rn(xl[t][2 * k] * il), a1 = __float2int_rn(xl[t][2 * k + 1] * il);
                const int b0 = __float2int_rn(xh[t][2 * k] * ih), b1 = __float2int_rn(xh[t][2 * k + 1] * ih);
                XL[t][k] = (a0 & 0xFFFF) | (a1 << 16);
                XH[t][k] = (b0 & 0xFFFF) | (b1 << 16);
            }
        }
    }
    __shared__ float sh[NT][8][R_];
    __shared__ float outs[NT][R_];
#pragma unroll 2
    for (int i = 0; i < R_ / 2; ++i) {
        const int row = row0 + 2 * i + hl;
        const int4 c = mv::ldg_stream(reinterpret_cast<const int4*>(qs + (size_t) row * (K / 2)) + kc);
        const int4 mm = __ldg(reinterpret_cast<const int4*>(meta + ((size_t) row * (K / 256) + sb) * 16));
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(&mm) + 4;
        int s0, m0, s1, m1;
        mv::q4k_sm(2 * j, sc, s0, m0);
        mv::q4k_sm(2 * j + 1, sc, s1, m1);
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&mm.x));
        const uint32_t cw[4] = {(uint32_t) c.x, (uint32_t) c.y, (uint32_t) c.z, (uint32_t) c.w};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float dl = 0.f, dh = 0.f;
            if constexpr (MODE == 1) {
                int il = 0, ih = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int lo = (int) (cw[q] & 0x0F0F0F0Fu), hi = (int) ((cw[q] >> 4) & 0x0F0F0F0Fu);
                    il = __dp2a_lo(XL[t][2 * q], lo, il); il = __dp2a_hi(XL[t][2 * q + 1], lo, il);
                    ih = __dp2a_lo(XH[t][2 * q], hi, ih); ih = __dp2a_hi(XH[t][2 * q + 1], hi, ih);
                }
                dl = slo[t] * (float) il; dh = shi[t] * (float) ih;
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t lo = cw[q] & 0x0F0F0F0Fu, hi = (cw[q] >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t sel = 0x7540u | b;
                        const float vl = __int_as_float(__byte_perm(lo, 0x4B000000u, sel)) - 8388608.f;
                        const float vh = __int_as_float(__byte_perm(hi, 0x4B000000u, sel)) - 8388608.f;
                        dl = fmaf(vl, xl[t][4 * q + b], dl);
                        dh = fmaf(vh, xh[t][4 * q + b], dh);
                    }
                }
            }
            float acc = dm.x * ((float) s0 * dl + (float) s1 * dh) - dm.y * ((float) m0 * gl[t] + (float) m1 * gh[t]);
#pragma unroll
            for (int o = 8; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if ((lane & 15) == 0) sh[t][warp][2 * i + hl] = acc;
        }
    }
    __syncthreads();
    for (int t = 0; t < NT; ++t) {
        if (threadIdx.x < R_) {
            float v = 0.f;
#pragma unroll
            for (int ww = 0; ww < 8; ++ww) v += sh[t][ww][threadIdx.x];
            y[(size_t) t * E + row0 + threadIdx.x] = v;
            outs[t][threadIdx.x] = v;
        }
    }
    __syncthreads();
    for (int tt = 0; tt < NT; ++tt) {
        if (threadIdx.x < NP) {
            const int t = threadIdx.x;
            float p = 0.f;
            for (int r = 0; r < R_; ++r) {
                const int row = row0 + r;
                const float o = outs[tt][r];
                p += t < 16 ? bf2f(g.up[t * E + row]) * (g.w[row] * o) : o * o;
            }
            parts[(size_t) tt * MAX_PARTS * NP + blockIdx.x * NP + t] = p;
        }
    }
}

// gate/up over the union entries (k_ffn_gu): block (32 rows of the FF dim, entry u); u = 0: shared expert (or the dense
// FFN when dense), else routed expert U.exp[u]; every row that chose the entry gets its q8_1 down input at slot s
struct FfnR {
    const int8_t* a; int lda;        // q8_1 activation rows
    int8_t* actD; int ldd;           // down inputs: row r slot s at actD + r * ldd + s * ACT
    const Uni* U; int R;
};
template <class F, int FW>
__global__ void __launch_bounds__(GU_NW * 32, 1) k_ffn_gu_u(F g, F u, F gs, F us, FfnR P, int dense) {
    constexpr int RPW = 2;
    static_assert(mv::rpw_for(F::CPR) == RPW, "gate/up: 2 rows per warp");
    constexpr int ACT = q8_bytes(FW);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ue = blockIdx.y;
    const int nu = dense ? 1 : P.U->nu;
    if (ue >= nu) return;
    const bool sh = ue == 0;
    const long row0 = (sh ? 0 : (long) P.U->exp[ue] * FW) + blockIdx.x * 32 + warp * RPW;
    __shared__ float o_s[2][VR_MAX][32];
    // one tile live at a time (gate, then up): each row's dot is the decode kernel's tile_dot on the same tile
#pragma unroll 1
    for (int gu = 0; gu < 2; ++gu) {
        const F f = gu == 0 ? (sh && !dense ? gs : g) : (sh && !dense ? us : u);
        mv::Tile<F, RPW> t;
        mv::tile_load<F, E, RPW>(f, row0, t);
#pragma unroll 1
        for (int r = 0; r < P.R; ++r) {
            const int slot = dense ? 0 : P.U->slot[ue][r];
            if (slot < 0) continue;
            float o[RPW];
            mv::tile_dot<F, E, RPW>(f, t, mv::Act<E>{P.a + (size_t) r * P.lda}, o);
            if (lane < RPW) o_s[gu][r][warp * RPW + lane] = lane ? o[1] : o[0];
        }
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll 1
    for (int r = 0; r < P.R; ++r) {
        const int slot = dense ? 0 : P.U->slot[ue][r];
        if (slot < 0) continue;
        const float gg = fminf(o_s[0][r][lane], SWIGLU_LIM);
        const float uu = fminf(fmaxf(o_s[1][r][lane], -SWIGLU_LIM), SWIGLU_LIM);
        q8_group(P.actD + (size_t) r * P.ldd + slot * ACT, FW, blockIdx.x, silu(gg) * uu);
    }
}

// down over the union entries: block (NW warps x RPW rows of E, entry u) -> per-row, per-slot outputs in outS
// (row r slot s at outS + (r * NSLOT + s) * E); the slot-order sum is k_ffn_dn_sum_r
template <class F, int FW, int NW>
__global__ void __launch_bounds__(NW * 32) k_ffn_dn_u(F d, F ds, FfnR P, float* __restrict__ outS, int dense) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    constexpr int ACT = q8_bytes(FW);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ue = blockIdx.y;
    if (ue >= (dense ? 1 : P.U->nu)) return;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    const bool sh = ue == 0;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, FW, RPW>(sh ? ds : d, (sh ? 0 : (long) P.U->exp[ue] * E) + row0, t);
#pragma unroll 1
    for (int r = 0; r < P.R; ++r) {
        const int sl = dense ? 0 : P.U->slot[ue][r];
        if (sl < 0) continue;
        float out[RPW];
        mv::tile_dot<F, FW, RPW>(sh ? ds : d, t, mv::Act<FW>{P.actD + (size_t) r * P.ldd + sl * ACT}, out);
        float* o = outS + ((size_t) r * NSLOT + sl) * E;
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) o[row0 + i] = out[i];
    }
}
// each row's down outputs summed in slot order (routed weighted, shared / dense weight 1) and the partials of g, with
// the block / warp / row layout of the decode kernel k_ffn_dn<F, FW, NS, NW> (blockIdx.y = row)
template <int RPW, int NW>
__global__ void __launch_bounds__(NW * 32) k_ffn_dn_sum_r(const float* __restrict__ outS, const float* wts, int ldw, float* __restrict__ m, GNW g,
                                                         float* parts, int dense) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    float acc[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) acc[i] = 0.f;
    const int ns = dense ? 1 : NSLOT;
    for (int sl = 0; sl < ns; ++sl) {
        const bool sh = dense || sl == TOPK;
        const float wt = sh ? 1.f : wts[r * ldw + sl];
        const float* o = outS + ((size_t) r * NSLOT + sl) * E + row0;
#pragma unroll
        for (int i = 0; i < RPW; ++i) acc[i] += wt * o[i];
    }
    float* mr = m + (size_t) r * E;
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i) mr[row0 + i] = acc[i];
    __shared__ float sh[NW][NP];
    if (lane < NP) {
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int rr = row0 + i;
            p += lane < 16 ? bf2f(g.up[lane * E + rr]) * (g.w[rr] * acc[i]) : acc[i] * acc[i];
        }
        sh[warp][lane] = p;
    }
    __syncthreads();
    if (threadIdx.x < NP) {
        float p = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) p += sh[w][threadIdx.x];
        parts[(size_t) r * MAX_PARTS * NP + blockIdx.x * NP + threadIdx.x] = p;
    }
}

// head (k_head) for R rows: activation row r at a + r * lda, logits row r at y + r * VOCAB
template <class F>
__global__ void __launch_bounds__(HEAD_NW * 32) k_head_r(F f, const int8_t* a, int lda, int R, float* __restrict__ y) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int row0 = (blockIdx.x * HEAD_NW + (threadIdx.x >> 5)) * RPW;
    if (row0 >= VOCAB) return;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, row0, t);
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float out[RPW];
        mv::tile_dot<F, E, RPW>(f, t, mv::Act<E>{a + (size_t) r * lda}, out);
        float* yr = y + (size_t) r * VOCAB;
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (lane == i && row0 + i < VOCAB) yr[row0 + i] = SOFTCAP * tanhf(out[i] / SOFTCAP);
    }
}

// ------------------------------------------------------------------------------------------ FP8 file
// The block functions take NT tokens per weight load with every token's result bit-identical to NT = 1 (fp8.cuh):
// FP8 NT <= 4 (SPLIT 2), BF16 NT <= 2 (SPLIT 3). nt rows of X (stride ldx) -> out[r * nt + t] for 16 RT rows.
template <int K, int NW, int RT, int NT>
__device__ __forceinline__ void blk_nt(const WQ* w, const long* r0, const float* X, long ldx, float* red, float* out) {
    if (w[0].fmt == F_F8) {
        wf8::F8W wt[RT];
#pragma unroll
        for (int i = 0; i < RT; ++i) wt[i] = f8w_d(w[i], K);
        wf8::mv_block_f8<K, NW, RT, NT, 2, wf8::SC_BLK>(wt, r0, X, ldx, red, out);
    } else {
        wf8::BFW wt[RT];
#pragma unroll
        for (int i = 0; i < RT; ++i) wt[i] = wf8::BFW{(const uint16_t*) w[i].p[0]};
        if constexpr (NT <= 2) {
            wf8::mv_block_bf16<K, NW, RT, NT, 3>(wt, r0, X, ldx, red, out);
        } else {   // pairs of tokens (BF16 SPLIT 3 holds two per mma), gathered into out
            __shared__ float tmp[RT * 16 * 2];
#pragma unroll
            for (int t0 = 0; t0 < NT; t0 += 2) {
                const int n = NT - t0 >= 2 ? 2 : 1;
                if (n == 2) wf8::mv_block_bf16<K, NW, RT, 2, 3>(wt, r0, X + t0 * ldx, ldx, red, tmp);
                else wf8::mv_block_bf16<K, NW, RT, 1, 3>(wt, r0, X + t0 * ldx, ldx, red, tmp);
                for (int o = threadIdx.x; o < RT * 16 * n; o += NW * 32) out[(o / n) * NT + t0 + o % n] = tmp[o];
                __syncthreads();
            }
        }
    }
}
// run fn.template operator()<NT>() for the compile-time NT equal to n (1..4)
template <class Fn> __device__ __forceinline__ void with_nt(int n, Fn&& fn) {
    if (n == 1) fn(std::integral_constant<int, 1>());
    else if (n == 2) fn(std::integral_constant<int, 2>());
    else if (n == 3) fn(std::integral_constant<int, 3>());
    else fn(std::integral_constant<int, 4>());
}

// concatenated projection (k_proj_fx) for R rows
struct SegXR {
    int nseg; int blk0[MAX_SEG + 1]; int row0[MAX_SEG]; WQ w[MAX_SEG];
    const float* x; float* y; int ldy; int R;
};
__global__ void __launch_bounds__(PJ_NW * 32) k_proj_fx_r(SegXR P) {
    __shared__ __align__(16) float red[wf8::red_floats<PJ_NW, 1>()];
    __shared__ float out[16 * 4];
    int s = 0;
    while (s + 1 < P.nseg && (int) blockIdx.x >= P.blk0[s + 1]) ++s;
    const WQ& w = P.w[s];
    const long row = (long) (blockIdx.x - P.blk0[s]) * 16;
    for (int t0 = 0; t0 < P.R; t0 += 4) {
        const int n = min(4, P.R - t0);
        with_nt(n, [&](auto c) {
            constexpr int NT = decltype(c)::value;
            blk_nt<E, PJ_NW, 1, NT>(&w, &row, P.x + (size_t) t0 * E, E, red, out);
            for (int o = threadIdx.x; o < 16 * NT; o += PJ_NW * 32)
                P.y[(size_t) (t0 + o % NT) * P.ldy + P.row0[s] + row + o / NT] = out[o];
            __syncthreads();
        });
    }
}

// output projection (k_out_f8) for R rows, partials per row
__global__ void __launch_bounds__(OUT_NW_F * 32) k_out_f8_r(WQ w, const float* __restrict__ x, float* __restrict__ y, GNW g, float* parts, int R) {
    __shared__ __align__(16) float red[wf8::red_floats<OUT_NW_F, 1>()];
    __shared__ float out[16 * 4];
    __shared__ float o1[16];
    const int row0 = blockIdx.x * 16;
    const long r0 = row0;
    for (int t0 = 0; t0 < R; t0 += 4) {
        const int n = min(4, R - t0);
        with_nt(n, [&](auto c) {
            constexpr int NT = decltype(c)::value;
            blk_nt<GDN_VD, OUT_NW_F, 1, NT>(&w, &r0, x + (size_t) t0 * GDN_VD, GDN_VD, red, out);
            for (int t = 0; t < NT; ++t) {
                if (threadIdx.x < 16) { o1[threadIdx.x] = out[threadIdx.x * NT + t]; y[(size_t) (t0 + t) * E + row0 + threadIdx.x] = o1[threadIdx.x]; }
                __syncthreads();
                rows_parts(o1, row0, 16, g, parts + (size_t) (t0 + t) * MAX_PARTS * NP + blockIdx.x * NP);
                __syncthreads();
            }
        });
    }
}

// routed + shared gate/up over the union entries (k_ffn_gu_moe), dense (k_ffn_gu_fx<FF0>) with dense = 1:
// block (16 rows of the FF dim, entry u); outputs of row t at actD + t * ldd + slot * FW
template <int FW>
__global__ void __launch_bounds__(GU_NW_F * 32) k_ffn_gu_fx_r(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ x, const Uni* U, int R, float* actD,
                                                             int ldd, int dense) {
    __shared__ __align__(16) float red[wf8::red_floats<GU_NW_F, 2>()];
    __shared__ float out[32 * 4];
    const int ue = blockIdx.y;
    if (ue >= (dense ? 1 : U->nu)) return;
    const bool sh = ue == 0 && !dense;
    const long r = (ue == 0 ? 0 : (long) U->exp[ue] * FW) + blockIdx.x * 16;
    const long r0[2] = {r, r};
    const WQ w2[2] = {sh ? gs : g, sh ? us : u};
    for (int t0 = 0; t0 < R; t0 += 4) {
        const int n = min(4, R - t0);
        with_nt(n, [&](auto c) {
            constexpr int NT = decltype(c)::value;
            blk_nt<E, GU_NW_F, 2, NT>(w2, r0, x + (size_t) t0 * E, E, red, out);
            if (threadIdx.x < 16 * NT) {
                const int t = threadIdx.x / 16, j = threadIdx.x % 16;
                const int slot = dense ? 0 : U->slot[ue][t0 + t];
                if (slot >= 0) {
                    const float gg = fminf(out[j * NT + t], SWIGLU_LIM);
                    const float uu = fminf(fmaxf(out[(16 + j) * NT + t], -SWIGLU_LIM), SWIGLU_LIM);
                    actD[(size_t) (t0 + t) * ldd + (long) slot * FW + blockIdx.x * 16 + j] = silu(gg) * uu;
                }
            }
            __syncthreads();
        });
    }
}

// routed + shared down over the union entries (k_ffn_dn_slots): block (16 rows of E, entry u); the inputs of the
// rows that chose u are gathered into shared memory; outputs row t slot s at outS + t * NSLOT * E + s * E
__global__ void __launch_bounds__(DN_NW_F * 32) k_ffn_dn_fx_r(WQ d, WQ ds, const float* __restrict__ actD, int ldd, const Uni* U, int R, float* __restrict__ outS) {
    __shared__ __align__(16) float red[wf8::red_floats<DN_NW_F, 1>()];
    __shared__ float out[16 * 4];
    __shared__ __align__(16) float xs[4][FF];
    const int ue = blockIdx.y;
    if (ue >= U->nu) return;
    const bool sh = ue == 0;
    const int row0 = blockIdx.x * 16;
    const long r0 = sh ? (long) row0 : (long) U->exp[ue] * E + row0;
    const WQ w = sh ? ds : d;
    for (int t0 = 0; t0 < R; t0 += 4) {
        const int n = min(4, R - t0);
        for (int i = threadIdx.x; i < n * FF; i += DN_NW_F * 32) {
            const int t = i / FF, k = i % FF;
            const int sl = U->slot[ue][t0 + t];
            xs[t][k] = sl >= 0 ? actD[(size_t) (t0 + t) * ldd + (long) sl * FF + k] : 0.f;
        }
        __syncthreads();
        with_nt(n, [&](auto c) {
            constexpr int NT = decltype(c)::value;
            blk_nt<FF, DN_NW_F, 1, NT>(&w, &r0, &xs[0][0], FF, red, out);
            if (threadIdx.x < 16 * NT) {
                const int t = threadIdx.x / 16, j = threadIdx.x % 16;
                const int sl = U->slot[ue][t0 + t];
                if (sl >= 0) outS[(size_t) (t0 + t) * NSLOT * E + (long) sl * E + row0 + j] = out[j * NT + t];
            }
            __syncthreads();
        });
    }
}

// dense down (k_ffn_dn_fx<FF0, DD_NW_F, 1>) for R rows with partials
__global__ void __launch_bounds__(DD_NW_F * 32) k_ffn_dn0_fx_r(WQ d, const float* __restrict__ actD, int ldd, float* __restrict__ m, GNW g, float* parts, int R) {
    __shared__ __align__(16) float red[wf8::red_floats<DD_NW_F, 1>()];
    __shared__ float out[16 * 4];
    __shared__ float acc_s[16];
    const int row0 = blockIdx.x * 16;
    const long r0 = row0;
    for (int t0 = 0; t0 < R; t0 += 4) {
        const int n = min(4, R - t0);
        with_nt(n, [&](auto c) {
            constexpr int NT = decltype(c)::value;
            blk_nt<FF0, DD_NW_F, 1, NT>(&d, &r0, actD + (size_t) t0 * ldd, ldd, red, out);
            for (int t = 0; t < NT; ++t) {
                float acc = 0.f;
                if (threadIdx.x < 16) { acc = __fmaf_rn(1.f, out[threadIdx.x * NT + t], acc); m[(size_t) (t0 + t) * E + row0 + threadIdx.x] = acc; acc_s[threadIdx.x] = acc; }
                __syncthreads();
                rows_parts(acc_s, row0, 16, g, parts + (size_t) (t0 + t) * MAX_PARTS * NP + blockIdx.x * NP);
                __syncthreads();
            }
        });
    }
}

// BF16 head (k_head_bf) for R rows, pairs of tokens per weight load
__global__ void __launch_bounds__(HD_NW_F * 32) k_head_bf_r(const uint16_t* __restrict__ W, const float* __restrict__ x, int R, float* __restrict__ y) {
    __shared__ __align__(16) float red[wf8::red_floats<HD_NW_F, 1>()];
    __shared__ float out[16 * 2];
    const long row0 = (long) blockIdx.x * 16;
    for (int t0 = 0; t0 < R; t0 += 2) {
        const int n = min(2, R - t0);
        if (n == 2) wf8::mv_block_bf16<E, HD_NW_F, 1, 2, 3>(wf8::BFW{W}, row0, x + (size_t) t0 * E, E, red, out);
        else wf8::mv_block_bf16<E, HD_NW_F, 1, 1, 3>(wf8::BFW{W}, row0, x + (size_t) t0 * E, E, red, out);
        if (threadIdx.x < 16 * n) {
            const int t = threadIdx.x / 16, j = threadIdx.x % 16;
            y[(size_t) (t0 + t) * VOCAB + row0 + j] = SOFTCAP * tanhf(out[j * n + t] / SOFTCAP);
        }
        __syncthreads();
    }
}
}  // namespace vk

// ------------------------------------------------------------------------------------------ Verify
struct Verify {
    Engine& e;
    int R_max = VR_MAX;
    // per-row buffers (row r at base + r * stride)
    int *vpos = nullptr, *vtok = nullptr, *vpred = nullptr, *nacc = nullptr;
    float *X, *partA, *partB, *xnf, *proj, *vf, *M, *probs, *logit_r, *wts, *actDf, *dnS, *hout, *logits, *bmax;
    int8_t *actE, *actV, *actD;
    int *ids, *ticket, *bidx;
    vk::Uni* uni = nullptr;
    static constexpr int PSTR = MAX_PARTS * NP;
    static constexpr int ACTD_STR = (NSLOT * ACT_D > ACT_D0 ? NSLOT * ACT_D : ACT_D0);
    static constexpr int ACTDF_STR = (NSLOT * FF > FF0 ? NSLOT * FF : FF0);
    cudaStream_t sr[VR_MAX] = {};
    cudaEvent_t ev_fork = nullptr, ev_join[VR_MAX] = {};
    cudaGraphExec_t g[VR_MAX + 1] = {};
    std::vector<GdnState*> gdn_layers;
    bool fork_rows = true;      // per-row small kernels on parallel graph branches (false: one after another)
    long long launches = 0;

    explicit Verify(Engine& en) : e(en) {
        auto da = [](size_t n) { void* p; CK(cudaMalloc(&p, n)); CK(cudaMemset(p, 0, n)); return p; };
        const int Rm = VR_MAX;
        vpos = (int*) da(Rm * 4); vtok = (int*) da(Rm * 4); vpred = (int*) da(Rm * 4); nacc = (int*) da(4);
        X = (float*) da((size_t) Rm * E * 4); partA = (float*) da((size_t) Rm * PSTR * 4); partB = (float*) da((size_t) Rm * PSTR * 4);
        xnf = (float*) da((size_t) Rm * E * 4); proj = (float*) da((size_t) Rm * GDN_PROJ * 4);
        vf = (float*) da((size_t) Rm * GDN_VD * 4); M = (float*) da((size_t) Rm * E * 4);
        probs = (float*) da((size_t) Rm * NEXP * 4); logit_r = (float*) da((size_t) Rm * NEXP * 4); wts = (float*) da((size_t) Rm * TOPK * 4);
        actDf = (float*) da((size_t) Rm * ACTDF_STR * 4); dnS = (float*) da((size_t) Rm * NSLOT * E * 4);
        hout = (float*) da((size_t) Rm * E * 4); logits = (float*) da((size_t) Rm * VOCAB * 4); bmax = (float*) da((size_t) Rm * AM_BLOCKS * 4);
        actE = (int8_t*) da((size_t) Rm * ACT_E); actV = (int8_t*) da((size_t) Rm * ACT_V); actD = (int8_t*) da((size_t) Rm * ACTD_STR);
        ids = (int*) da((size_t) Rm * TOPK * 4); ticket = (int*) da((size_t) Rm * 4 * 4); bidx = (int*) da((size_t) Rm * AM_BLOCKS * 4);
        uni = (vk::Uni*) da(sizeof(vk::Uni));
        for (int il = 0; il < NL; ++il)
            if (!e.m.L[il].mla) {
                GdnState& gs = e.gst[il];
                if (!gs.spec) gs.spec = da(gdn_spec_bytes(VR_MAX));
                gdn_layers.push_back(&gs);
            }
        for (int r = 1; r < VR_MAX; ++r) CK(cudaStreamCreateWithFlags(&sr[r], cudaStreamNonBlocking));
        sr[0] = e.st;
        CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        for (auto& v : ev_join) CK(cudaEventCreateWithFlags(&v, cudaEventDisableTiming));
        CK(cudaDeviceSynchronize());
    }
    // the decode scratch set of row r (for the per-row decode kernels)
    Scr row(int r) const {
        Scr s = e.s;
        s.pos = vpos + r; s.tok = vtok + r; s.pred = vpred + r;
        s.x = X + (size_t) r * E; s.partA = partA + (size_t) r * PSTR; s.partB = partB + (size_t) r * PSTR;
        s.actE = actE + (size_t) r * ACT_E; s.xnf = xnf + (size_t) r * E;
        s.proj = nullptr;   // layer-dependent stride: never used by the per-row kernels
        s.actV = actV + (size_t) r * ACT_V; s.vf = vf + (size_t) r * GDN_VD; s.m = M + (size_t) r * E;
        s.probs = probs + (size_t) r * NEXP; s.logit_r = logit_r + (size_t) r * NEXP;
        s.ids = ids + (size_t) r * TOPK; s.wts = wts + (size_t) r * TOPK; s.ticket = ticket + (size_t) r * 4;
        s.actD = actD + (size_t) r * ACTD_STR; s.actDf = actDf + (size_t) r * ACTDF_STR; s.dnS = dnS + (size_t) r * NSLOT * E;
        s.hout = hout + (size_t) r * E; s.logits = logits + (size_t) r * VOCAB;
        s.bmax = bmax + (size_t) r * AM_BLOCKS; s.bidx = bidx + (size_t) r * AM_BLOCKS;
        s.forced = nullptr; s.ring = nullptr;
        return s;
    }
    // run fn(r, stream) for every row: forked branches of the graph (or one after another on the main stream)
    template <class Fn> void rows(int R, Fn&& fn) {
        if (!fork_rows || R == 1) { for (int r = 0; r < R; ++r) fn(r, e.st); return; }
        CK(cudaEventRecord(ev_fork, e.st));
        for (int r = 1; r < R; ++r) CK(cudaStreamWaitEvent(sr[r], ev_fork, 0));
        for (int r = 0; r < R; ++r) fn(r, sr[r]);
        for (int r = 1; r < R; ++r) { CK(cudaEventRecord(ev_join[r], sr[r])); CK(cudaStreamWaitEvent(e.st, ev_join[r], 0)); }
    }
    void pre_rows(int R, const GNW& gw, bool yf = true) {
        rows(R, [&](int r, cudaStream_t s) {
            Scr S = row(r);
            GnFin a{}; a.src = S.x; a.parts = S.partA; a.nparts = GN_B; a.g = gw; a.act = S.actE; a.yf = yf ? S.xnf : nullptr;
            k_gn_fin<false><<<GN_B, GN_T, 0, s>>>(a);
        });
    }
    void pre_rows_to(int R, const GNW& gw, float* yf_base) {
        rows(R, [&](int r, cudaStream_t s) {
            Scr S = row(r);
            GnFin a{}; a.src = S.x; a.parts = S.partA; a.nparts = GN_B; a.g = gw; a.act = S.actE; a.yf = yf_base + (size_t) r * E;
            k_gn_fin<false><<<GN_B, GN_T, 0, s>>>(a);
        });
    }
    void post_rows(int R, int nparts, const GNW& gw, const GNW& next) {
        rows(R, [&](int r, cudaStream_t s) {
            Scr S = row(r);
            GnFin a{}; a.src = S.m; a.parts = S.partB; a.nparts = nparts; a.g = gw; a.x = S.x; a.next = next; a.parts_out = S.partA; a.yout = nullptr;
            k_gn_fin<true><<<GN_B, GN_T, 0, s>>>(a);
        });
    }

    // R rows: tokens vtok[0..R) at positions *e.s.pos .. +R-1 -> logits / pred / hout per row; nothing committed
    void enqueue(int R) {
        using namespace vk;
        const Model& m = e.m;
        cudaStream_t st = e.st;
        k_vpos<<<1, 32, 0, st>>>(e.s.pos, vpos);
        rows(R, [&](int r, cudaStream_t s) {
            Scr S = row(r);
            if (e.fx) k_embed_bf<<<GN_B, GN_T, 0, s>>>(S, (const uint16_t*) m.tok_embd.p[0], m.L[0].attn_norm);
            else k_embed<<<GN_B, GN_T, 0, s>>>(S, m.tok_embd, m.L[0].attn_norm);
        });
        for (int il = 0; il < NL; ++il) layer(il, R, e.s.pos);
        tail(R);
    }
    // decoder layer il for R rows at positions *pos .. (x / partA rows hold the attn_norm input); il = MTP_LAYER: the
    // MTP block (its own MLA caches; next norm = shared-head norm)
    void layer(int il, int R, const int* pos) {
        using namespace vk;
        const Model& m = e.m;
        cudaStream_t st = e.st;
        {
            const Layer& L = m.L[il];
            const int ldp = L.proj_rows;
            pre_rows(R, L.attn_norm);
            if (e.fx) {
                if (e.fxq8) { fprintf(stderr, "verify: the Q8_0 file is not supported\n"); exit(1); }
                SegXR P{}; P.nseg = L.nproj; P.x = xnf; P.y = proj; P.ldy = ldp; P.R = R;
                int nb = 0;
                for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks_fx(L.proj[k].w); }
                P.blk0[L.nproj] = nb;
                k_proj_fx_r<<<nb, PJ_NW * 32, 0, st>>>(P);
                CK(cudaGetLastError());
            } else {
                SegPR P{}; P.nseg = L.nproj; P.a = actE; P.lda = ACT_E; P.y = proj; P.ldy = ldp; P.R = R;
                int nb = 0;
                for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
                P.blk0[L.nproj] = nb;
                k_mv_seg_r<<<nb, SEG_NW * 32, 0, st>>>(P);
                CK(cudaGetLastError());
            }
            if (!L.mla) {
                gdn_enqueue_spec(L.gdn, e.gst[il], VR_MAX, proj, ldp, R, pos, actV, vf, st);
            } else {
                MlaIO io; io.pos = pos; io.proj = proj; io.out_q8 = actV; io.out_f32 = vf;
                io.force_sel = nullptr; io.sel_out = nullptr; io.scratch = e.mla_scr; io.layer = il;
                mla_enqueue_rows(L.mla_w, e.mst[il], io, R, st);
            }
            CK(cudaGetLastError());
            int out_parts = E / 8;
            if (e.fx) {
                out_parts = E / 16;
                k_out_f8_r<<<out_parts, OUT_NW_F * 32, 0, st>>>(L.out, vf, M, L.post_attn_norm, partB, R);
            } else {
            if (!e.out_x16 || e.out_q8 || e.out_rows != 64) { fprintf(stderr, "verify: only --out x16 (64 rows) is built\n"); exit(1); }
            out_parts = E / 64;
            for (int r0 = 0; r0 < R; r0 += 4) {
                const int nt = std::min(4, R - r0);
                const float* xr = vf + (size_t) r0 * GDN_VD; float* yr = M + (size_t) r0 * E; float* pr = partB + (size_t) r0 * PSTR;
                if (nt == 1) k_out_q4_r<GDN_VD, 64, 1, 1><<<out_parts, 256, 0, st>>>(L.out, xr, yr, L.post_attn_norm, pr);
                else if (nt == 2) k_out_q4_r<GDN_VD, 64, 1, 2><<<out_parts, 256, 0, st>>>(L.out, xr, yr, L.post_attn_norm, pr);
                else if (nt == 3) k_out_q4_r<GDN_VD, 64, 1, 3><<<out_parts, 256, 0, st>>>(L.out, xr, yr, L.post_attn_norm, pr);
                else k_out_q4_r<GDN_VD, 64, 1, 4><<<out_parts, 256, 0, st>>>(L.out, xr, yr, L.post_attn_norm, pr);
            }
            }
            CK(cudaGetLastError());
            post_rows(R, out_parts, L.post_attn_norm, L.ffn_norm);
            pre_rows(R, L.ffn_norm);
            int nparts = 0;
            FfnR P{}; P.a = actE; P.lda = ACT_E; P.actD = actD; P.ldd = ACTD_STR; P.U = uni; P.R = R;
            if (e.fx && L.dense) {
                k_ffn_gu_fx_r<FF0><<<dim3(FF0 / 16, 1), GU_NW_F * 32, 0, st>>>(L.gate, L.up, L.gate, L.up, xnf, uni, R, actDf, ACTDF_STR, 1);
                CK(cudaGetLastError());
                nparts = E / 16;
                k_ffn_dn0_fx_r<<<nparts, DD_NW_F * 32, 0, st>>>(L.down, actDf, ACTDF_STR, M, L.post_ffw_norm, partB, R);
            } else if (e.fx) {
                if (!ffn_moe_split(L)) { fprintf(stderr, "verify: FP8 MoE needs the split kernels (unset G4_FFN_GENERIC)\n"); exit(1); }
                rows(R, [&](int r, cudaStream_t s) { k_router<<<RT_BLOCKS, RT_NW * 32, 0, s>>>(row(r), L.router, L.exp_b, il); });
                k_union<<<1, 32, 0, st>>>(ids, TOPK, R, uni);
                k_ffn_gu_fx_r<FF><<<dim3(FF / 16, TOPK * R + 1), GU_NW_F * 32, 0, st>>>(L.gate, L.up, L.sh_gate, L.sh_up, xnf, uni, R, actDf, ACTDF_STR, 0);
                CK(cudaGetLastError());
                k_ffn_dn_fx_r<<<dim3(E / 16, TOPK * R + 1), DN_NW_F * 32, 0, st>>>(L.down, L.sh_down, actDf, ACTDF_STR, uni, R, dnS);
                CK(cudaGetLastError());
                nparts = E / 16;
                rows(R, [&](int r, cudaStream_t s) {
                    Scr S = row(r);
                    k_ffn_dn_sum<<<nparts, 32, 0, s>>>(S.dnS, S.wts, S.m, L.post_ffw_norm, S.partB);
                });
            } else if (L.dense) {
                auto gq = mv::FQ4K<E>::mk(L.gate.p[0], L.gate.p[1], 0, 0), uq = mv::FQ4K<E>::mk(L.up.p[0], L.up.p[1], 0, 0);
                k_ffn_gu_u<mv::FQ4K<E>, FF0><<<dim3(FF0 / 32, 1), GU_NW * 32, 0, st>>>(gq, uq, gq, uq, P, 1);
                CK(cudaGetLastError());
                with_fmt<FF0>(L.down, [&](auto d) {
                    using F = decltype(d);
                    constexpr int RPW = mv::rpw_for(F::CPR);
                    nparts = E / (8 * RPW);
                    k_ffn_dn_u<F, FF0, 8><<<dim3(nparts, 1), 256, 0, st>>>(d, d, P, dnS, 1);
                    k_ffn_dn_sum_r<RPW, 8><<<dim3(nparts, R), 256, 0, st>>>(dnS, wts, TOPK, M, L.post_ffw_norm, partB, 1);
                });
            } else {
                rows(R, [&](int r, cudaStream_t s) { k_router<<<RT_BLOCKS, RT_NW * 32, 0, s>>>(row(r), L.router, L.exp_b, il); });
                k_union<<<1, 32, 0, st>>>(ids, TOPK, R, uni);
                auto gq = mv::FQ4K<E>::mk(L.gate.p[0], L.gate.p[1], 0, 0), uq = mv::FQ4K<E>::mk(L.up.p[0], L.up.p[1], 0, 0);
                auto gs = mv::FQ4K<E>::mk(L.sh_gate.p[0], L.sh_gate.p[1], 0, 0), us = mv::FQ4K<E>::mk(L.sh_up.p[0], L.sh_up.p[1], 0, 0);
                k_ffn_gu_u<mv::FQ4K<E>, FF><<<dim3(FF / 32, TOPK * R + 1), GU_NW * 32, 0, st>>>(gq, uq, gs, us, P, 0);
                CK(cudaGetLastError());
                const WQ& dsw = L.sh_down;
                with_fmt<FF>(L.down, [&](auto d) {
                    using F = decltype(d);
                    constexpr int RPW = mv::rpw_for(F::CPR);
                    nparts = E / (8 * RPW);
                    const F dsh = F::mk(dsw.p[0], dsw.p[1], dsw.p[2], dsw.p[3]);
                    k_ffn_dn_u<F, FF, 8><<<dim3(nparts, TOPK * R + 1), 256, 0, st>>>(d, dsh, P, dnS, 0);
                    k_ffn_dn_sum_r<RPW, 8><<<dim3(nparts, R), 256, 0, st>>>(dnS, wts, TOPK, M, L.post_ffw_norm, partB, 0);
                });
            }
            CK(cudaGetLastError());
            post_rows(R, nparts, L.post_ffw_norm, il == MTP_LAYER ? m.mtp_shead_norm : il + 1 < NL ? m.L[il + 1].attn_norm : m.out_norm);
        }
    }
    // output norm, head, argmax of R rows
    void tail(int R) {
        using namespace vk;
        const Model& m = e.m;
        cudaStream_t st = e.st;
        pre_rows_to(R, m.out_norm, hout);
        if (e.fx) {
            k_head_bf_r<<<VOCAB / 16, HD_NW_F * 32, 0, st>>>((const uint16_t*) m.head.p[0], hout, R, logits);
            CK(cudaGetLastError());
        } else {
            auto f = mv::FQ6K<E>::mk(m.head.p[0], m.head.p[1], m.head.p[2], m.head.p[3]);
            const int rows_per_block = HEAD_NW * mv::rpw_for(E / 32);
            k_head_r<mv::FQ6K<E>><<<(VOCAB + rows_per_block - 1) / rows_per_block, HEAD_NW * 32, 0, st>>>(f, actE, ACT_E, R, logits);
            CK(cudaGetLastError());
        }
        rows(R, [&](int r, cudaStream_t s) { k_argmax<<<AM_BLOCKS, 256, 0, s>>>(row(r), 0, 0); });
        CK(cudaGetLastError());
    }
    bool warmed = false;
    void capture(int R) {
        if (g[R]) return;
        if (!warmed) {   // the attention blocks set kernel attributes on their first call: one eager call outside capture
            int saved = 0;
            CK(cudaMemcpy(&saved, e.s.pos, 4, cudaMemcpyDeviceToHost));
            enqueue(1);
            CK(cudaStreamSynchronize(e.st));
            warmed = true;   // nothing committed: the GDN state is untouched; MLA rows beyond pos are rewritten later
        }
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal));
        enqueue(R);
        CK(cudaStreamEndCapture(e.st, &gr));
        CK(cudaGraphInstantiate(&g[R], gr, 0));
        size_t n = 0; CK(cudaGraphGetNodes(gr, nullptr, &n));
        fprintf(stderr, "verify graph R=%d: %zu nodes\n", R, n);
        CK(cudaGraphDestroy(gr));
    }
    void capture_all(int rmax) { for (int R = 1; R <= rmax; ++R) capture(R); }
    // tokens must be in vtok (set_tokens); launches the graph (async)
    void run(int R) { capture(R); CK(cudaGraphLaunch(g[R], e.st)); }
    void set_tokens(const int* t, int R) { CK(cudaMemcpyAsync(vtok, t, R * 4, cudaMemcpyHostToDevice, e.st)); }
    // keep the first n rows (1..R): GDN replay, pos += n
    void commit(int n) {
        CK(cudaMemcpyAsync(nacc, &n, 4, cudaMemcpyHostToDevice, e.st));
        gdn_commit(gdn_layers.data(), (int) gdn_layers.size(), VR_MAX, nacc, e.st);
        vk::k_pos_add_dev<<<1, 1, 0, e.st>>>(e.s.pos, nacc);
        CK(cudaGetLastError());
    }
    const float* row_logits(int r) const { return logits + (size_t) r * VOCAB; }
    const float* row_hout(int r) const { return hout + (size_t) r * E; }
};

}  // namespace g4
