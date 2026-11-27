// orn_vr.cuh — verify rows for speculative decoding (R <= RMAX consecutive tokens of one sequence in one pass).
//
// Bar: every row's result is bit-identical to the decode step of the same token at the same position. Weight tiles
// are loaded once per call and dotted against each row's activation with exactly the decode kernels' arithmetic:
// `tile_dot_rows` = mv::tile_dot for several activations (the per-chunk weight decoding is shared, the float
// expression per row is token for token the format's own `dot`, same chunk order, same masked adds, same butterfly).
// This file starts with the routed experts: the union of the rows' experts is built once; each expert's tiles are
// loaded once and dotted against every (row, slot) that picked it; the down projection keeps decode's slot-order sum
// per row. `orn routes` records the trunk's routing on a token file; `orn xbench` times and memcmp-checks the expert
// path against R decode calls on that routing.
#pragma once
#include <type_traits>

namespace orn {
namespace vr {

constexpr int RMAX = 4;
constexpr int UMAX = RMAX * TOPK + 1;   // union entries (routed + the shared expert)

// ------------------------------------------------------------------------------------------ prepared dots
// PD<F>: f.dot(r, a, kc) split into prep (weight decoding, once per chunk) and dot (per activation); the float
// expression of dot() is the format's own, so dot(prep(r)) == f.dot(r) bit for bit. (Inkling verify path, ink_verify.cuh.)
template <class F> struct PD {
    using P = typename F::R;
    static __device__ __forceinline__ P prep(const F&, const typename F::R& r, int) { return r; }
    template <int K> static __device__ __forceinline__ float dot(const F& f, const P& p, mv::Act<K> a, int kc) { return f.dot(p, a, kc); }
};
template <int K0> struct PD<mv::FQ4K<K0>> {
    struct P { int wl[4], wh[4]; int sc0, m0, sc1, m1; float dx, dy; };
    static __device__ __forceinline__ P prep(const mv::FQ4K<K0>&, const typename mv::FQ4K<K0>::R& r, int kc) {
        P p;
        const int g = (kc & 7) >> 1;
        const unsigned A = (unsigned) r.m.y, B = (unsigned) r.m.z, C = (unsigned) r.m.w;
        const int t0 = (2 * g) & 3, sh0 = 8 * t0, sh1 = sh0 + 8;
        const unsigned a0 = (A >> sh0) & 0xFF, b0 = (B >> sh0) & 0xFF, c0 = (C >> sh0) & 0xFF;
        const unsigned a1 = (A >> sh1) & 0xFF, b1 = (B >> sh1) & 0xFF, c1 = (C >> sh1) & 0xFF;
        const bool lo = g < 2;
        p.sc0 = lo ? (a0 & 63) : ((c0 & 0xF) | ((a0 >> 6) << 4));
        p.m0  = lo ? (b0 & 63) : ((c0 >> 4) | ((b0 >> 6) << 4));
        p.sc1 = lo ? (a1 & 63) : ((c1 & 0xF) | ((a1 >> 6) << 4));
        p.m1  = lo ? (b1 & 63) : ((c1 >> 4) | ((b1 >> 6) << 4));
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&r.m.x));
        p.dx = dmf.x; p.dy = dmf.y;
        const int w[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) { p.wl[i] = w[i] & 0x0F0F0F0F; p.wh[i] = (w[i] >> 4) & 0x0F0F0F0F; }
        return p;
    }
    template <int K> static __device__ __forceinline__ float dot(const mv::FQ4K<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int sb = kc >> 3, g = (kc & 7) >> 1, h = kc & 1;
        const int blo = sb * 8 + 2 * g;
        const int4* ap = reinterpret_cast<const int4*>(a.qs + blo * 32 + h * 16);
        const int4 xl = ap[0], xh = ap[2];
        const int al[4] = {xl.x, xl.y, xl.z, xl.w}, ah[4] = {xh.x, xh.y, xh.z, xh.w};
        int dl = 0, dh = 0, sl = 0, sh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dl = __dp4a(p.wl[i], al[i], dl); dh = __dp4a(p.wh[i], ah[i], dh);
            sl = __dp4a(0x01010101, al[i], sl); sh = __dp4a(0x01010101, ah[i], sh);
        }
        const float d8l = __low2float(a.ds()[blo]), d8h = __low2float(a.ds()[blo + 1]);
        return p.dx * (d8l * (float) (dl * p.sc0) + d8h * (float) (dh * p.sc1)) -
               p.dy * (d8l * (float) (sl * p.m0) + d8h * (float) (sh * p.m1));
    }
};
template <int K0> struct PD<mv::FQ6K<K0>> {
    struct P { int v[8]; int sc0, sc1; float d; };
    static __device__ __forceinline__ P prep(const mv::FQ6K<K0>&, const typename mv::FQ6K<K0>::R& r, int) {
        P p;
#pragma unroll
        for (int i = 0; i < 4; ++i) mv::FQ6K<K0>::codes(r, i, p.v[i], p.v[4 + i]);
        p.sc0 = (int8_t) (r.s & 0xFF); p.sc1 = (int8_t) ((r.s >> 8) & 0xFF); p.d = __half2float(r.d);
        return p;
    }
    template <int K> static __device__ __forceinline__ float dot(const mv::FQ6K<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int4* ap = reinterpret_cast<const int4*>(a.qs + kc * 32);
        const int4 x0 = ap[0], x1 = ap[1];
        const int lo[4] = {x0.x, x0.y, x0.z, x0.w}, hi[4] = {x1.x, x1.y, x1.z, x1.w};
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { s0 = __dp4a(p.v[i], lo[i], s0); s1 = __dp4a(p.v[4 + i], hi[i], s1); }
        return p.d * __low2float(a.ds()[kc]) * (float) (p.sc0 * s0 + p.sc1 * s1);
    }
};

// mv::tile_dot for NR activations (the first nr used); row r accumulates exactly as tile_dot does
template <class F, int K, int RPW, int NR>
__device__ __forceinline__ void tile_dot_rows(const F& f, const mv::Tile<F, RPW>& t, const int8_t* const (&a)[NR], int nr, float (&out)[RPW][NR]) {
    constexpr int CPR = F::CPR;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r) out[i][r] = 0.f;
#pragma unroll
    for (int it = 0; it < mv::Tile<F, RPW>::ITER; ++it) {
        const int c = lane + 32 * it;
        const int rl = c / CPR;
        const int lo = (32 * it) / CPR, hi = (32 * it + 31) / CPR;
        const typename PD<F>::P pp = PD<F>::prep(f, t.r[it], c % CPR);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r < nr) {
                const float v = PD<F>::template dot<K>(f, pp, mv::Act<K>{a[r]}, c % CPR);
#pragma unroll
                for (int i = 0; i < RPW; ++i)
                    if (i >= lo && i <= hi) out[i][r] += (rl == i) ? v : 0.f;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r)
            if (r < nr) {
#pragma unroll
                for (int o = 16; o; o >>= 1) out[i][r] += __shfl_xor_sync(0xffffffffu, out[i][r], o);
            }
}

// ------------------------------------------------------------------------------------------ expert union
// built from the rows' top-8 ids: entry u = expert e[u] (-1: the shared expert, used by every row in slot 8) with
// cnt[u] (row, slot) pairs pair[u][p] = row * NSLOT + slot; order of first appearance (row-major), shared last
struct Union {
    int n;
    int e[UMAX];
    int cnt[UMAX];
    int pair[UMAX][RMAX];
};
// ids: row r's ids at ids0 + r * ids_stride (ints)
__global__ void k_vr_union(const int* ids0, long ids_stride, int R, Union* U) {
    __shared__ int sid[RMAX * TOPK];
    __shared__ Union su;
    const int t = threadIdx.x;
    if (t < R * TOPK) sid[t] = ids0[(t / TOPK) * ids_stride + t % TOPK];
    __syncthreads();
    if (t == 0) {
        int n = 0;
        for (int i = 0; i < R * TOPK; ++i) {
            const int ex = sid[i];
            int u = 0;
            while (u < n && su.e[u] != ex) ++u;
            if (u == n) { su.e[n] = ex; su.cnt[n] = 0; ++n; }
            su.pair[u][su.cnt[u]++] = (i / TOPK) * NSLOT + i % TOPK;
        }
        su.e[n] = -1; su.cnt[n] = R;
        for (int r = 0; r < R; ++r) su.pair[n][r] = r * NSLOT + TOPK;
        su.n = n + 1;
    }
    __syncthreads();
    const int* src = reinterpret_cast<const int*>(&su);
    int* dst = reinterpret_cast<int*>(U);
    for (int i = t; i < (int) (sizeof(Union) / 4); i += blockDim.x) dst[i] = src[i];
}

// gate/up: block (32-row group of FF, union entry u); 16 warps x 2 rows; tiles loaded once, dotted for every pair of
// u; SwiGLU and q8_1 of each pair's 32 down inputs exactly as k_ffn_gu. Per-row buffers: act (q8_1 of the FFN input)
// at act0 + r * act_stride, down inputs at actD0 + r * actD_stride + slot * ACT_D.
template <class F, int NR>
__global__ void __launch_bounds__(GU_NW * 32, 2) k_vr_gu(F g, F u, F gs, F us, const int8_t* act0, long act_stride, const Union* U,
                                                        int8_t* actD0, long actD_stride) {
    constexpr int RPW = 2;
    const int ue = blockIdx.y;
    if (ue >= U->n) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ex = U->e[ue], np = U->cnt[ue];
    const bool sh = ex < 0;
    const long row0 = (sh ? 0 : (long) ex * FF) + blockIdx.x * 32 + warp * RPW;
    const F fg = sh ? gs : g;
    const F fu = sh ? us : u;
    const int8_t* ar[NR];
#pragma unroll
    for (int p = 0; p < NR; ++p) ar[p] = act0 + (long) (U->pair[ue][p < np ? p : 0] / NSLOT) * act_stride;
    float og[RPW][NR], ou[RPW][NR];
    {   // one weight tile live at a time (two spill at 64 registers)
        mv::Tile<F, RPW> tg;
        mv::tile_load<F, E, RPW>(fg, row0, tg);
        tile_dot_rows<F, E, RPW, NR>(fg, tg, ar, np, og);
    }
    {
        mv::Tile<F, RPW> tu;
        mv::tile_load<F, E, RPW>(fu, row0, tu);
        tile_dot_rows<F, E, RPW, NR>(fu, tu, ar, np, ou);
    }
    __shared__ float v[NR][32];
#pragma unroll
    for (int p = 0; p < NR; ++p)
        if (p < np && lane < RPW) v[p][warp * RPW + lane] = silu(lane ? og[1][p] : og[0][p]) * (lane ? ou[1][p] : ou[0][p]);
    __syncthreads();
    for (int p = warp; p < np; p += GU_NW) {
        const int pr = U->pair[ue][p];
        q8_group(actD0 + (long) (pr / NSLOT) * actD_stride + (pr % NSLOT) * ACT_D, FF, blockIdx.x, v[p][lane]);
    }
}

// down: decode's grid (E / (NW * RPW) blocks); each warp walks the union (one tile load per expert), keeps every
// pair's dot in shared memory, then sums each row's 9 slots in slot order with its weights exactly as k_ffn_dn
// (acc += wt * out), adds into the row's residual and writes the row's partials of x^2.
template <class F, int NW, int R>
__global__ void __launch_bounds__(NW * 32) k_vr_dn(F d, F ds, const int8_t* actD0, long actD_stride, const Union* U, const float* wts0,
                                                   long wts_stride, float* m0, float* x0, long x_stride, float* parts0, long parts_stride) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    __shared__ float dn[NW][R * NSLOT][RPW];
    const int n = U->n;
    for (int ue = 0; ue < n; ++ue) {
        const int ex = U->e[ue], np = U->cnt[ue];
        const bool sh = ex < 0;
        mv::Tile<F, RPW> t;
        mv::tile_load<F, FF, RPW>(sh ? ds : d, (sh ? 0 : (long) ex * E) + row0, t);
        const int8_t* ar[R];
#pragma unroll
        for (int p = 0; p < R; ++p) { const int pr = U->pair[ue][p < np ? p : 0]; ar[p] = actD0 + (long) (pr / NSLOT) * actD_stride + (pr % NSLOT) * ACT_D; }
        float out[RPW][R];
        tile_dot_rows<F, FF, RPW, R>(sh ? ds : d, t, ar, np, out);
        if (lane == 0)
#pragma unroll
            for (int p = 0; p < R; ++p)
                if (p < np)
#pragma unroll
                    for (int i = 0; i < RPW; ++i) dn[warp][U->pair[ue][p]][i] = out[i][p];
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float* wts = wts0 + r * wts_stride;
        float acc[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) acc[i] = 0.f;
        for (int sl = 0; sl < NSLOT; ++sl) {
            const float wt = wts[sl];
#pragma unroll
            for (int i = 0; i < RPW; ++i) acc[i] += wt * dn[warp][r * NSLOT + sl][i];
        }
        float* m = m0 + r * x_stride; float* x = x0 + r * x_stride;
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (lane == i) { m[row0 + i] = acc[i]; const float xn = x[row0 + i] + acc[i]; x[row0 + i] = xn; p = xn * xn; }
        p = block_sum<NW>(p);
        if (threadIdx.x == 0) parts0[r * parts_stride + blockIdx.x] = p;
        __syncthreads();
    }
}

}  // namespace vr

// enqueue the routed + shared experts of R rows (Q4_K / Q6_K / Q8_0 banks, q8_1 activations): union, gate/up, down.
// Row buffers: act (q8_1 [ACT_E]), ids [TOPK], wts [NSLOT], actD [NSLOT][ACT_D], m / x [E], parts — each at base + r * stride.
struct VrExpIO {
    const int8_t* act; long act_s;
    const int* ids; long ids_s;
    const float* wts; long wts_s;
    int8_t* actD; long actD_s;
    float *m, *x; long x_s;
    float* parts; long parts_s;
    vr::Union* U;
};
inline int& vr_part() { static int v = 0; return v; }   // timing tests only: 1 = gate/up only, 2 = down only
template <int R>
inline int vr_experts_q(const Layer& L, const VrExpIO& io, cudaStream_t st) {
    vr::k_vr_union<<<1, 32, 0, st>>>(io.ids, io.ids_s, R, io.U);
    CK(cudaGetLastError());
    if (vr_part() != 2) with_fmt<E>(L.gate, [&](auto g) {
        using F = decltype(g);
        const F u = F::mk(L.up.p[0], L.up.p[1], L.up.p[2], L.up.p[3]);
        const F gs = F::mk(L.sh_gate.p[0], L.sh_gate.p[1], L.sh_gate.p[2], L.sh_gate.p[3]);
        const F us = F::mk(L.sh_up.p[0], L.sh_up.p[1], L.sh_up.p[2], L.sh_up.p[3]);
        vr::k_vr_gu<F, R><<<dim3(FF / 32, R * TOPK + 1), GU_NW * 32, 0, st>>>(g, u, gs, us, io.act, io.act_s, io.U, io.actD, io.actD_s);
    });
    CK(cudaGetLastError());
    int nparts = 0;
    const WQ& ds = L.sh_down;
    if (vr_part() != 1) with_fmt<FF>(L.down, [&](auto d) {
        using F = decltype(d);
        constexpr int RPW = mv::rpw_for(F::CPR);
        nparts = E / (8 * RPW);
        const F dsh = F::mk(ds.p[0], ds.p[1], ds.p[2], ds.p[3]);
        vr::k_vr_dn<F, 8, R><<<nparts, 256, 0, st>>>(d, dsh, io.actD, io.actD_s, io.U, io.wts, io.wts_s, io.m, io.x, io.x_s, io.parts, io.parts_s);
    });
    CK(cudaGetLastError());
    return nparts;
}
inline int vr_experts(int R, const Layer& L, const VrExpIO& io, cudaStream_t st) {
    switch (R) {
        case 1: return vr_experts_q<1>(L, io, st);
        case 2: return vr_experts_q<2>(L, io, st);
        case 3: return vr_experts_q<3>(L, io, st);
        default: return vr_experts_q<4>(L, io, st);
    }
}


// ========================================================================================== the verify pass (4-bit file)
namespace vr {
// multi-row matvec kernels: decode's k_mv_seg / k_mv_res / k_head with R activations (tile loaded once)
template <class F, int NR>
__device__ __forceinline__ void seg_rows_r(const F& f, int lb, int rows, const int8_t* a0, long as, float* y0, long ys, int R) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int wg = lb * SEG_NW + (threadIdx.x >> 5);
    if (wg * RPW >= rows) return;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, (long) wg * RPW, t);
    const int8_t* ar[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) ar[r] = a0 + (long) r * as;
    float out[RPW][NR];
    tile_dot_rows<F, E, RPW, NR>(f, t, ar, R, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (r >= R) break;
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i && wg * RPW + i < rows) y0[r * ys + wg * RPW + i] = out[i][r];
    }
}
template <int NR>
__global__ void __launch_bounds__(SEG_NW * 32) k_vr_seg(SegP P, long as, long ys, int R) {
    int s = 0;
    while (s + 1 < P.nseg && (int) blockIdx.x >= P.blk0[s + 1]) ++s;
    const WQ& w = P.w[s];
    const int lb = blockIdx.x - P.blk0[s];
    float* y = P.y + P.row0[s];
    if (w.fmt == F_Q4_K) seg_rows_r<mv::FQ4K<E>, NR>(mv::FQ4K<E>::mk(w.p[0], w.p[1], 0, 0), lb, w.rows, P.a, as, y, ys, R);
    else if (w.fmt == F_Q8_0) seg_rows_r<mv::FQ8<E>, NR>(mv::FQ8<E>::mk(w.p[0], w.p[1], 0, 0), lb, w.rows, P.a, as, y, ys, R);
    else if (w.fmt == F_Q6_K) seg_rows_r<mv::FQ6K<E>, NR>(mv::FQ6K<E>::mk(w.p[0], w.p[1], w.p[2], w.p[3]), lb, w.rows, P.a, as, y, ys, R);
}
template <class F, int K, int NW, int NR>
__global__ void __launch_bounds__(NW * 32) k_vr_mvres(F f, const int8_t* a0, long as, float* m0, float* x0, long xs, float* parts0, long ps, int R) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, K, RPW>(f, row0, t);
    const int8_t* ar[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) ar[r] = a0 + (long) r * as;
    float out[RPW][NR];
    tile_dot_rows<F, K, RPW, NR>(f, t, ar, R, out);
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (r >= R) break;
        float* m = m0 + r * xs; float* x = x0 + r * xs;
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (lane == i) { m[row0 + i] = out[i][r]; const float xn = x[row0 + i] + out[i][r]; x[row0 + i] = xn; p = xn * xn; }
        p = block_sum<NW>(p);
        if (threadIdx.x == 0) parts0[r * ps + blockIdx.x] = p;
        __syncthreads();
    }
}
template <class F, int NR>
__global__ void __launch_bounds__(HEAD_NW * 32) k_vr_head(F f, const int8_t* a0, long as, float* y0, int R) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int row0 = (blockIdx.x * HEAD_NW + (threadIdx.x >> 5)) * RPW;
    if (row0 >= VOCAB) return;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, row0, t);
    const int8_t* ar[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) ar[r] = a0 + (long) r * as;
    float out[RPW][NR];
    tile_dot_rows<F, E, RPW, NR>(f, t, ar, R, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (r >= R) break;
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i && row0 + i < VOCAB) y0[(long) r * VOCAB + row0 + i] = out[i][r];
    }
}
// row positions: pos[r] = *spos + r, rpos[r] = *srpos + r
__global__ void k_vr_setpos(const int* spos, const int* srpos, int* pos, int* rpos, int R) {
    const int r = threadIdx.x;
    if (r < R) { pos[r] = *spos + r; rpos[r] = *srpos + r; }
}
}  // namespace vr

// per-row scratch: every field is [RMAX][n] contiguous, row r = base + r * n (strides below)
struct VScr {
    Scr row[vr::RMAX];
    int *pos, *rpos, *tok, *pred;   // [RMAX]
    vr::Union* U;
    static constexpr long SX = E, SP = MAX_PARTS, SA = ACT_E, SPJ = PROJ_MAX, SV = ACT_V, SVF = GDN_VD;
    void init() {
        auto f = [](auto*& base, long n) { using T = std::remove_reference_t<decltype(*base)>; base = zalloc<T>((size_t) vr::RMAX * n); };
        Scr b{};
        int *ticket;
        f(pos, 1); f(rpos, 1); f(tok, 1); f(pred, 1);
        f(b.x, SX); f(b.partA, SP); f(b.partB, SP); f(b.actE, SA); f(b.xnf, SX); f(b.proj, SPJ); f(b.actV, SV); f(b.vf, SVF); f(b.m, SX);
        f(b.logit_r, NEXP + 1); f(b.ids, TOPK); f(b.wts, NSLOT); f(ticket, 4); f(b.actD, NSLOT * ACT_D); f(b.actDf, NSLOT * FF);
        f(b.dnS, (long) NSLOT * E); f(b.hout, SX); f(b.logits, VOCAB); f(b.bmax, AM_BLOCKS); f(b.bidx, AM_BLOCKS);
        U = zalloc<vr::Union>(1);
        for (int r = 0; r < vr::RMAX; ++r) {
            Scr& s = row[r];
            s.pos = pos + r; s.rpos = rpos + r; s.tok = tok + r; s.pred = pred + r;
            s.x = b.x + r * SX; s.partA = b.partA + r * SP; s.partB = b.partB + r * SP; s.actE = b.actE + r * SA; s.xnf = b.xnf + r * SX;
            s.proj = b.proj + r * SPJ; s.actV = b.actV + r * SV; s.vf = b.vf + r * SVF; s.m = b.m + r * SX;
            s.logit_r = b.logit_r + r * (NEXP + 1); s.ids = b.ids + r * TOPK; s.wts = b.wts + r * NSLOT; s.ticket = ticket + r * 4;
            s.actD = b.actD + r * NSLOT * ACT_D; s.actDf = b.actDf + r * NSLOT * FF; s.dnS = b.dnS + (long) r * NSLOT * E;
            s.hout = b.hout + r * SX; s.logits = b.logits + (long) r * VOCAB; s.bmax = b.bmax + r * AM_BLOCKS; s.bidx = b.bidx + r * AM_BLOCKS;
            s.forced = nullptr;
        }
    }
};

// R rows (tokens v.tok[0..R-1] at the engine's position .. + R - 1): logits of every row (v.row[r].logits, pred), the
// rows' output-normed states (hout, MTP input); GDN layers speculative (stash), KV rows written at their positions;
// e.s.pos not advanced. vr_commit(n) then makes the state that of n plain steps.
inline void vr_enqueue_f8(Engine& e, VScr& v, int R);   // orn_vr8.cuh (native FP8 file)
inline void vr_enqueue(Engine& e, VScr& v, int R) {
    if (e.m.L[0].gate.fmt == F_F8) { vr_enqueue_f8(e, v, R); return; }
    if (e.m.L[0].gate.fmt != F_Q4_K || e.m.head.fmt != F_Q6_K) { fprintf(stderr, "verify: formats of this file not supported\n"); exit(1); }
    cudaStream_t st = e.st;
    vr::k_vr_setpos<<<1, 32, 0, st>>>(e.s.pos, e.s.rpos, v.pos, v.rpos, R);
    for (int r = 0; r < R; ++r) {
        if (e.m.tok_embd.fmt == F_BF16) k_embed_bf16<<<N_B, NT_N, 0, st>>>(v.row[r], (const uint16_t*) e.m.tok_embd.p[0]);
        else k_embed<<<N_B, NT_N, 0, st>>>(v.row[r], e.m.tok_embd);
    }
    CK(cudaGetLastError());
    const float* parts = v.row[0].partA; int nparts = N_B;   // row r's partials: parts + r * SP
    const Scr& b = v.row[0];
    for (int il = 0; il < NL; ++il) {
        const Layer& L = e.m.L[il];
        for (int r = 0; r < R; ++r) k_norm<<<N_B, NT_N, 0, st>>>(v.row[r].x, parts + r * VScr::SP, nparts, L.attn_norm, v.row[r].actE, v.row[r].xnf);
        {
            SegP Pp{}; Pp.nseg = L.nproj; Pp.a = b.actE; Pp.y = b.proj;
            int nb = 0;
            for (int k = 0; k < L.nproj; ++k) { Pp.blk0[k] = nb; Pp.row0[k] = L.proj[k].row0; Pp.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
            Pp.blk0[L.nproj] = nb;
            switch (R) {
                case 1: vr::k_vr_seg<1><<<nb, SEG_NW * 32, 0, st>>>(Pp, VScr::SA, VScr::SPJ, R); break;
                case 2: vr::k_vr_seg<2><<<nb, SEG_NW * 32, 0, st>>>(Pp, VScr::SA, VScr::SPJ, R); break;
                case 3: vr::k_vr_seg<3><<<nb, SEG_NW * 32, 0, st>>>(Pp, VScr::SA, VScr::SPJ, R); break;
                default: vr::k_vr_seg<4><<<nb, SEG_NW * 32, 0, st>>>(Pp, VScr::SA, VScr::SPJ, R); break;
            }
        }
        CK(cudaGetLastError());
        if (!L.attn) {
            gdn_enqueue_spec(L.gdn, e.gst[il], vr::RMAX, b.proj, (int) VScr::SPJ, R, v.pos, b.actV, b.vf, st);
        } else {
            for (int r = 0; r < R; ++r) {
                AttIO io; io.pos = v.pos + r; io.rpos = v.rpos + r; io.proj = v.row[r].proj; io.out_q8 = v.row[r].actV; io.out_f32 = v.row[r].vf;
                io.scratch = e.att_scr; io.layer = il;
                attn_enqueue(L.att, e.ast[il], io, st);
            }
        }
        CK(cudaGetLastError());
        // output projection (q8_1 activations; the 4-bit default)
        {
            auto f = mv::FQ4K<GDN_VD>::mk(L.out.p[0], L.out.p[1], 0, 0);
            switch (R) {
                case 1: vr::k_vr_mvres<mv::FQ4K<GDN_VD>, GDN_VD, 8, 1><<<E / 8, 256, 0, st>>>(f, b.actV, VScr::SV, b.m, b.x, VScr::SX, b.partB, VScr::SP, R); break;
                case 2: vr::k_vr_mvres<mv::FQ4K<GDN_VD>, GDN_VD, 8, 2><<<E / 8, 256, 0, st>>>(f, b.actV, VScr::SV, b.m, b.x, VScr::SX, b.partB, VScr::SP, R); break;
                case 3: vr::k_vr_mvres<mv::FQ4K<GDN_VD>, GDN_VD, 8, 3><<<E / 8, 256, 0, st>>>(f, b.actV, VScr::SV, b.m, b.x, VScr::SX, b.partB, VScr::SP, R); break;
                default: vr::k_vr_mvres<mv::FQ4K<GDN_VD>, GDN_VD, 8, 4><<<E / 8, 256, 0, st>>>(f, b.actV, VScr::SV, b.m, b.x, VScr::SX, b.partB, VScr::SP, R); break;
            }
        }
        CK(cudaGetLastError());
        for (int r = 0; r < R; ++r) {
            k_norm<<<N_B, NT_N, 0, st>>>(v.row[r].x, v.row[r].partB, E / 8, L.ffn_norm, v.row[r].actE, v.row[r].xnf);
            k_router<<<RT_BLOCKS, RT_NW * 32, 0, st>>>(v.row[r], L.router, L.sh_gate_inp, il);
        }
        CK(cudaGetLastError());
        VrExpIO io{b.actE, VScr::SA, b.ids, TOPK, b.wts, NSLOT, b.actD, NSLOT * ACT_D, b.m, b.x, VScr::SX, b.partA, VScr::SP, v.U};
        nparts = vr_experts(R, L, io, st);
        parts = b.partA;
    }
    // output norm + head of every row, argmax per row (no feed, no advance)
    for (int r = 0; r < R; ++r) k_norm<<<N_B, NT_N, 0, st>>>(v.row[r].x, parts + r * VScr::SP, nparts, e.m.out_norm, v.row[r].actE, v.row[r].hout);
    auto f = mv::FQ6K<E>::mk(e.m.head.p[0], e.m.head.p[1], e.m.head.p[2], e.m.head.p[3]);
    const int rpb = HEAD_NW * mv::rpw_for(E / 32), nb = (VOCAB + rpb - 1) / rpb;
    switch (R) {
        case 1: vr::k_vr_head<mv::FQ6K<E>, 1><<<nb, HEAD_NW * 32, 0, st>>>(f, b.actE, VScr::SA, b.logits, R); break;
        case 2: vr::k_vr_head<mv::FQ6K<E>, 2><<<nb, HEAD_NW * 32, 0, st>>>(f, b.actE, VScr::SA, b.logits, R); break;
        case 3: vr::k_vr_head<mv::FQ6K<E>, 3><<<nb, HEAD_NW * 32, 0, st>>>(f, b.actE, VScr::SA, b.logits, R); break;
        default: vr::k_vr_head<mv::FQ6K<E>, 4><<<nb, HEAD_NW * 32, 0, st>>>(f, b.actE, VScr::SA, b.logits, R); break;
    }
    CK(cudaGetLastError());
    for (int r = 0; r < R; ++r) k_argmax<<<AM_BLOCKS, 256, 0, st>>>(v.row[r], 0, 0);
    CK(cudaGetLastError());
}
// accept the first n rows (device int n_dev): GDN replay of n stashed rows, pos / rpos += n
__global__ void k_pos_add_dev(int* pos, int* rpos, const int* n) { *pos += *n; *rpos += *n; }
inline void vr_commit(Engine& e, const int* n_dev) {
    static std::vector<GdnState*> L;
    if (L.empty()) for (int il = 0; il < NL; ++il) if (!e.m.L[il].attn) L.push_back(&e.gst[il]);
    gdn_commit(L.data(), (int) L.size(), vr::RMAX, n_dev, e.st);
    k_pos_add_dev<<<1, 1, 0, e.st>>>(e.s.pos, e.s.rpos, n_dev);
    CK(cudaGetLastError());
}
inline void vr_alloc_spec(Engine& e) {
    for (int il = 0; il < NL; ++il) if (!e.m.L[il].attn && !e.gst[il].spec) e.gst[il].spec = zalloc<uint8_t>(gdn_spec_bytes(vr::RMAX));
}

// ------------------------------------------------------------------------------------------ orn vtest
// Verify rows vs plain decode steps, bit for bit. Tokens from --tokens F (a prompt of --depth tokens is fed first by
// plain steps), then for each width R in --widths and each accept count n = 0..R: from the same state (GDN layers
// saved / restored), R plain steps record logits; the verify call's logits must equal them row by row (memcmp), and
// after vr_commit(n) the state (GDN S + conv ring of every layer, KV rows of the n positions, pos) must equal the state
// after n plain steps; finally one plain step after the commit must give the same logits as the plain step n.
static void vbench_core(Engine& e, VScr& v, const std::vector<int>& toks, int depth, int reps, int fill);
static int cmd_vtest(const Args& a) {
    apply_flags(a);
    Engine e; e.out_q8 = g_out_q8;
    auto tv = read_file(a.str("tokens"));
    std::vector<int> toks(tv.size() / 4); memcpy(toks.data(), tv.data(), tv.size());
    std::vector<int> depths;
    { std::string v = a.str("depths", "0"); size_t q = 0; while (q < v.size()) { size_t z = v.find(',', q); if (z == std::string::npos) z = v.size(); depths.push_back(atoi(v.substr(q, z - q).c_str())); q = z + 1; } }
    int dmax = 0; for (int d : depths) dmax = std::max(dmax, d);
    int bmax = 0;
    if (a.has("bench")) { std::string bv = a.str("bench"); size_t q = 0; while (q < bv.size()) { size_t z = bv.find(',', q); if (z == std::string::npos) z = bv.size(); bmax = std::max(bmax, atoi(bv.substr(q, z - q).c_str())); q = z + 1; } }
    e.init(a.str("model", DEF_MODEL).c_str(), std::max(std::max(2048, dmax + 64), bmax + 512));
    e.capture(0);
    vr_alloc_spec(e);
    VScr v; v.init();
    int* d_n = zalloc<int>(1);
    std::vector<int> gl; for (int il = 0; il < NL; ++il) if (!e.m.L[il].attn) gl.push_back(il);
    const size_t ckb = gl.size() * GDN_CKPT_BYTES;
    uint8_t *ck0 = zalloc<uint8_t>(ckb), *ckA = zalloc<uint8_t>(ckb), *ckB = zalloc<uint8_t>(ckb);
    auto save = [&](uint8_t* dst) { for (size_t j = 0; j < gl.size(); ++j) gdn_save(e.gst[gl[j]], dst + j * GDN_CKPT_BYTES, e.st); };
    auto restore = [&](const uint8_t* src) { for (size_t j = 0; j < gl.size(); ++j) gdn_restore(e.gst[gl[j]], src + j * GDN_CKPT_BYTES, e.st); };
    auto setpos = [&](int p) { CK(cudaMemcpyAsync(e.s.pos, &p, 4, cudaMemcpyHostToDevice, e.st)); CK(cudaMemcpyAsync(e.s.rpos, &p, 4, cudaMemcpyHostToDevice, e.st)); };
    auto plain = [&](int tok) { CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st)); e.step(0); };
    auto kv_rows = [&](int p0, int n, std::vector<char>& out) {   // KV rows [p0, p0 + n) of every attention layer
        const size_t rb = (size_t) ATT_KV * ATT_D * 2;
        out.assign(0, 0);
        for (int il = 0; il < NL; ++il) if (e.m.L[il].attn) {
            const size_t o = out.size(); out.resize(o + 2 * n * rb);
            CK(cudaMemcpy(out.data() + o, (const char*) e.ast[il].k + p0 * rb, n * rb, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out.data() + o + n * rb, (const char*) e.ast[il].v + p0 * rb, n * rb, cudaMemcpyDeviceToHost));
        }
    };
    auto host = [&](const void* d, size_t n) { std::vector<char> h(n); CK(cudaStreamSynchronize(e.st)); CK(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost)); return h; };
    int fails = 0, checks = 0;
    std::vector<int> widths;
    { std::string w = a.str("widths", "1,2,3,4"); size_t q = 0; while (q < w.size()) { size_t z = w.find(',', q); if (z == std::string::npos) z = w.size(); widths.push_back(atoi(w.substr(q, z - q).c_str())); q = z + 1; } }
    for (int depth : depths) {
        if (depth + 8 > (int) toks.size()) { fprintf(stderr, "vtest: %zu tokens < depth %d + 8\n", toks.size(), depth); return 1; }
        e.reset();
        for (int t = 0; t < depth; ++t) plain(toks[t]);
        CK(cudaStreamSynchronize(e.st));
        save(ck0);
        for (int R : widths) {
            // R plain steps from the saved state: logits rows, states after n steps
            std::vector<std::vector<char>> pl(R), st_after(R + 1), kv_after(R + 1);
            restore(ck0); setpos(depth);
            st_after[0] = host(ck0, ckb);
            for (int r = 0; r < R; ++r) {
                plain(toks[depth + r]);
                pl[r] = host(e.s.logits, VOCAB * 4);
                save(ckA); st_after[r + 1] = host(ckA, ckb);
                kv_rows(depth, r + 1, kv_after[r + 1]);
            }
            for (int n = 0; n <= R; ++n) {
                restore(ck0); setpos(depth);
                CK(cudaMemcpyAsync(v.tok, toks.data() + depth, R * 4, cudaMemcpyHostToDevice, e.st));
                vr_enqueue(e, v, R);
                int rows_bad = 0;
                for (int r = 0; r < R; ++r) {
                    auto h = host(v.row[r].logits, VOCAB * 4);
                    rows_bad += memcmp(h.data(), pl[r].data(), VOCAB * 4) != 0;
                }
                CK(cudaMemcpyAsync(d_n, &n, 4, cudaMemcpyHostToDevice, e.st));
                vr_commit(e, d_n);
                save(ckB);
                auto sb = host(ckB, ckb);
                const bool st_ok = memcmp(sb.data(), st_after[n].data(), ckb) == 0;
                std::vector<char> kv; bool kv_ok = true;
                if (n) { kv_rows(depth, n, kv); kv_ok = kv == kv_after[n]; }
                int pos_now = 0; CK(cudaMemcpy(&pos_now, e.s.pos, 4, cudaMemcpyDeviceToHost));
                // one plain step after the commit (n < R: the token the plain path saw at that position)
                bool next_ok = true;
                if (n < R) { plain(toks[depth + n]); auto h = host(e.s.logits, VOCAB * 4); next_ok = memcmp(h.data(), pl[n].data(), VOCAB * 4) == 0; }
                const bool ok = rows_bad == 0 && st_ok && kv_ok && pos_now == depth + n && next_ok;
                ++checks; fails += !ok;
                printf("depth %5d R=%d accept %d: logits rows differing %d / %d, GDN state %s, KV rows %s, pos %s, next plain step %s -> %s\n", depth, R, n,
                       rows_bad, R, st_ok ? "equal" : "DIFFERENT", kv_ok ? "equal" : "DIFFERENT", pos_now == depth + n ? "ok" : "WRONG",
                       next_ok ? "equal" : "DIFFERENT", ok ? "PASS" : "FAIL");
                fflush(stdout);
            }
        }
    }
    printf("vtest: %d / %d PASS\n", checks - fails, checks);
    fflush(stdout);
    if (a.has("bench")) {
        std::string bv = a.str("bench"); size_t q = 0;
        while (q < bv.size()) { size_t z = bv.find(',', q); if (z == std::string::npos) z = bv.size(); vbench_core(e, v, toks, atoi(bv.substr(q, z - q).c_str()), (int) a.num("reps", 20), 256); q = z + 1; }
    }
    print_mem("vtest");
    return fails ? 1 : 0;
}


// ------------------------------------------------------------------------------------------ orn vbench
// time of a plain step vs a verify pass of R rows (+ commit of 0 rows, so every call starts from the same state; the
// commit of n rows is timed separately), tokens from --tokens (real text: realistic routing), at --depth D (fast depth:
// position set, attention reads D cached rows).
namespace vr8 { inline bool& vr_screen(); }
static void vbench_core(Engine& e, VScr& v, const std::vector<int>& toks, int depth, int reps, int fill) {
    int* d_n = zalloc<int>(1);
    e.reset();
    const int real = std::min(depth, fill);   // real tokens first (state), then fast depth
    for (int t = 0; t < real; ++t) { CK(cudaMemcpyAsync(e.s.tok, &toks[t % toks.size()], 4, cudaMemcpyHostToDevice, e.st)); e.step(0); }
    CK(cudaStreamSynchronize(e.st));
    CK(cudaMemcpy(e.s.pos, &depth, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(e.s.rpos, &depth, 4, cudaMemcpyHostToDevice));
    std::vector<int> gl; for (int il = 0; il < NL; ++il) if (!e.m.L[il].attn) gl.push_back(il);
    uint8_t* ck = zalloc<uint8_t>(gl.size() * GDN_CKPT_BYTES);
    for (size_t j = 0; j < gl.size(); ++j) gdn_save(e.gst[gl[j]], ck + j * GDN_CKPT_BYTES, e.st);
    auto restore = [&]() { for (size_t j = 0; j < gl.size(); ++j) gdn_restore(e.gst[gl[j]], ck + j * GDN_CKPT_BYTES, e.st); };
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timed = [&](cudaGraphExec_t g, int n) {
        CK(cudaGraphLaunch(g, e.st));
        CK(cudaEventRecord(e0, e.st));
        for (int i = 0; i < n; ++i) CK(cudaGraphLaunch(g, e.st));
        CK(cudaEventRecord(e1, e.st)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); return ms / n;
    };
    auto capture = [&](const std::function<void()>& f) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal)); f(); CK(cudaStreamEndCapture(e.st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g)); return ge;
    };
    const int tok0 = toks[real % toks.size()];
    CK(cudaMemcpy(e.s.tok, &tok0, 4, cudaMemcpyHostToDevice));
    auto plain1 = [&]() { CK(cudaGraphLaunch(e.head_mode && e.graph_hs ? e.graph_hs : e.graph, e.st)); k_set2<<<1, 1, 0, e.st>>>(e.s.pos, depth, e.s.rpos, depth); };
    plain1();
    CK(cudaEventRecord(e0, e.st));
    for (int i = 0; i < reps; ++i) plain1();
    CK(cudaEventRecord(e1, e.st)); CK(cudaEventSynchronize(e1));
    float tp; CK(cudaEventElapsedTime(&tp, e0, e1)); tp /= reps;
    restore();
    printf("depth %d: plain step %.3f ms\n", depth, tp);
    int zero = 0; CK(cudaMemcpy(d_n, &zero, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(v.tok, toks.data() + real % toks.size(), vr::RMAX * 4, cudaMemcpyHostToDevice));
    static std::vector<GdnState*> L; L.clear(); for (int il : gl) L.push_back(&e.gst[il]);
    for (int R = 1; R <= vr::RMAX; ++R) { vr_enqueue(e, v, R); CK(cudaStreamSynchronize(e.st)); restore(); }   // attributes outside capture
    for (int R = 1; R <= vr::RMAX; ++R) {
        cudaGraphExec_t gv = capture([&]() { vr_enqueue(e, v, R); vr_commit(e, d_n); });
        const float tv_ = timed(gv, reps);
        int nR = R; CK(cudaMemcpy(d_n, &nR, 4, cudaMemcpyHostToDevice));
        cudaGraphExec_t gc = capture([&]() { gdn_commit(L.data(), (int) L.size(), vr::RMAX, d_n, e.st); });
        const float tc = timed(gc, 5);
        CK(cudaMemcpy(d_n, &zero, 4, cudaMemcpyHostToDevice));
        restore();
        CK(cudaStreamSynchronize(e.st));
        printf("depth %d: verify R=%d %.3f ms (%.3f x plain step) + commit of %d rows %.3f ms -> %.3f ms = %.3f x plain\n", depth, R, tv_, tv_ / tp, R, tc,
               tv_ + tc, (tv_ + tc) / tp);
        fflush(stdout);
        CK(cudaGraphExecDestroy(gv)); CK(cudaGraphExecDestroy(gc));
    }
    CK(cudaFree(d_n)); CK(cudaFree(ck));
}
static int cmd_vbench(const Args& a) {
    apply_flags(a);
    Engine e; e.out_q8 = g_out_q8;
    std::vector<int> depths;
    { std::string v = a.str("depths", a.str("depth", "256")); size_t q = 0; while (q < v.size()) { size_t z = v.find(',', q); if (z == std::string::npos) z = v.size(); depths.push_back(atoi(v.substr(q, z - q).c_str())); q = z + 1; } }
    int dmax = 0; for (int d : depths) dmax = std::max(dmax, d);
    e.init(a.str("model", DEF_MODEL).c_str(), std::max(4096, dmax + 512));
    e.capture(0);
    if (a.num("head-screen", 0) != 0) {   // plain step and verify rows with the screened head (K = 1)
        e.enable_head_screen();
        if (e.hs_on) { e.graph_hs = e.capture_one(0, true, true); e.head_mode = 1; e.set_head_k(1); vr8::vr_screen() = true; }
    }
    vr_alloc_spec(e);
    VScr v; v.init();
    auto tv = read_file(a.str("tokens"));
    std::vector<int> toks(tv.size() / 4); memcpy(toks.data(), tv.data(), tv.size());
    for (int d : depths) vbench_core(e, v, toks, d, (int) a.num("reps", 20), (int) a.num("fill", 256));
    print_mem("vbench");
    return 0;
}

// ------------------------------------------------------------------------------------------ orn routes
// the trunk's expert ids [T][NL][TOPK] on a token file (eager decode steps through enqueue_layer, the trunk's kernels)
static int cmd_routes(const Args& a) {
    apply_flags(a);
    Engine e; e.out_q8 = g_out_q8;
    std::vector<std::string> files;
    { std::string v = a.str("tokens"); size_t q = 0; while (q < v.size()) { size_t z = v.find(',', q); if (z == std::string::npos) z = v.size(); files.push_back(v.substr(q, z - q)); q = z + 1; } }
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("ctx", 2048));
    for (const auto& f : files) {
        auto tv = read_file(f);
        std::vector<int> toks(tv.size() / 4); memcpy(toks.data(), tv.data(), tv.size());
        const int T = (int) toks.size();
        int* d = zalloc<int>((size_t) T * NL * TOPK);
        e.reset();
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpyAsync(e.s.tok, &toks[t], 4, cudaMemcpyHostToDevice, e.st));
            if (e.m.tok_embd.fmt == F_BF16) k_embed_bf16<<<N_B, NT_N, 0, e.st>>>(e.s, (const uint16_t*) e.m.tok_embd.p[0]);
            else k_embed<<<N_B, NT_N, 0, e.st>>>(e.s, e.m.tok_embd);
            const float* parts = e.s.partA; int nparts = N_B;
            for (int il = 0; il < NL; ++il) {
                LayerCtx c{&e.m.L[il], il, &e.s, &e.gst[il], &e.ast[il], e.gdn_scr, e.att_scr, e.out_q8, e.st};
                enqueue_layer(c, parts, nparts, nullptr, [&]() { CK(cudaMemcpyAsync(d + ((size_t) t * NL + il) * TOPK, e.s.ids, TOPK * 4, cudaMemcpyDeviceToDevice, e.st)); });
            }
            k_advance<<<1, 1, 0, e.st>>>(e.s.pos, e.s.rpos);
        }
        std::vector<int> h((size_t) T * NL * TOPK);
        CK(cudaStreamSynchronize(e.st));
        CK(cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost));
        const std::string out = f.substr(0, f.size() - 4) + ".routes.i32";
        FILE* o = fopen(out.c_str(), "wb"); fwrite(h.data(), 4, h.size(), o); fclose(o);
        printf("%s: %d tokens -> %s\n", f.c_str(), T, out.c_str());
        CK(cudaFree(d));
    }
    return 0;
}

// ------------------------------------------------------------------------------------------ orn xbench
// Unit level, one model process with layers --layers A-B loaded (no globals needed): for each routes file and each
// width R, windows of R consecutive tokens (every --stride tokens) at every loaded layer:
//   single: R decode calls (k_ffn_gu + k_ffn_dn) with each row's ids; multi: vr_experts on the union.
// Inputs: random q8_1 activations per row (fixed seed), the routing from the file, softmax-like weights. Checks: the
// multi-row path's down inputs (actD), m, x and partials of every row equal the single-row ones byte for byte.
// Timing: both sequences captured as graphs, cudaEvents; bytes = expert tiles touched.
__global__ void k_fill_act(int8_t* act, int K, uint32_t seed) {   // q8_1-shaped random activation
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < K) { uint32_t h = (i + 1) * 2654435761u ^ seed; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; act[i] = (int8_t) ((int) (h & 0xFF) - 128) / 2; }
    if (i < K / 32) reinterpret_cast<half2*>(act + K)[i] = __floats2half2_rn(0.01f + 0.001f * (i % 7), 0.f);
}
static int cmd_xbench(const Args& a) {
    apply_flags(a);
    int l0 = 0, l1 = 7;
    { std::string v = a.str("layers", "0-7"); sscanf(v.c_str(), "%d-%d", &l0, &l1); }
    uint64_t mask = 0; for (int il = l0; il <= l1; ++il) mask |= 1ull << il;
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, mask, false);
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::vector<std::string> files;
    { std::string v = a.str("routes"); size_t q = 0; while (q < v.size()) { size_t z = v.find(',', q); if (z == std::string::npos) z = v.size(); files.push_back(v.substr(q, z - q)); q = z + 1; } }
    const int stride = (int) a.num("stride", 4), maxw = (int) a.num("windows", 64);
    const std::string part = a.str("part", "all");   // timing of gate/up only (gu), down only (dn), or both
    // per-row buffers (RMAX rows), single-row path writes into a second set
    const long xs = E, ps = MAX_PARTS, ds_ = NSLOT * ACT_D;
    int8_t* act = zalloc<int8_t>((size_t) vr::RMAX * ACT_E);
    float* wts = zalloc<float>((size_t) vr::RMAX * NSLOT);
    float *x1 = zalloc<float>(vr::RMAX * xs), *m1 = zalloc<float>(vr::RMAX * xs), *p1 = zalloc<float>(vr::RMAX * ps);
    float *x2 = zalloc<float>(vr::RMAX * xs), *m2 = zalloc<float>(vr::RMAX * xs), *p2 = zalloc<float>(vr::RMAX * ps);
    int8_t *d1 = zalloc<int8_t>(vr::RMAX * ds_), *d2 = zalloc<int8_t>(vr::RMAX * ds_);
    vr::Union* U = zalloc<vr::Union>(1);
    for (int r = 0; r < vr::RMAX; ++r) k_fill_act<<<(ACT_E + 255) / 256, 256, 0, st>>>(act + (size_t) r * ACT_E, E, 1234u + 77u * r);
    { std::vector<float> w((size_t) vr::RMAX * NSLOT); for (size_t i = 0; i < w.size(); ++i) w[i] = (i % NSLOT == TOPK) ? 0.4f : 0.3f / (1 + i % NSLOT); CK(cudaMemcpy(wts, w.data(), w.size() * 4, cudaMemcpyHostToDevice)); }
    Scr s1{}; alloc_scr(s1);   // decode kernels' scratch (one row at a time)
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (const auto& f : files) {
        auto rv = read_file(f);
        const int T = (int) (rv.size() / 4 / (NL * TOPK));
        const int* rt = (const int*) rv.data();
        int* dids = zalloc<int>((size_t) T * NL * TOPK);
        CK(cudaMemcpy(dids, rt, rv.size(), cudaMemcpyHostToDevice));
        for (int R = 1; R <= vr::RMAX; ++R) {
            std::vector<int> starts;
            for (int t = 0; t + R <= T - 4 && (int) starts.size() < maxw; t += stride) starts.push_back(t);
            double bytes1 = 0, bytesR = 0, uni = 0;
            long mism = 0, checked = 0;
            float ms1 = 0, msR = 0;
            auto enq = [&](int path, int t0, int il) {
                const Layer& L = m.L[il];
                if (path == 0) {
                    for (int r = 0; r < R; ++r) {
                        const int* ids = dids + ((size_t) (t0 + r) * NL + il) * TOPK;
                        if (vr_part() != 2) with_fmt<E>(L.gate, [&](auto gg) {
                            using F = decltype(gg);
                            const F u = F::mk(L.up.p[0], L.up.p[1], L.up.p[2], L.up.p[3]);
                            const F gs = F::mk(L.sh_gate.p[0], L.sh_gate.p[1], L.sh_gate.p[2], L.sh_gate.p[3]);
                            const F us = F::mk(L.sh_up.p[0], L.sh_up.p[1], L.sh_up.p[2], L.sh_up.p[3]);
                            k_ffn_gu<F, FF><<<dim3(FF / 32, NSLOT), GU_NW * 32, 0, st>>>(gg, u, gs, us, act + (size_t) r * ACT_E, ids, d1 + r * ds_);
                        });
                        if (vr_part() != 1) with_fmt<FF>(L.down, [&](auto dd) {
                            using F = decltype(dd);
                            constexpr int RPW = mv::rpw_for(F::CPR);
                            const F dsh = F::mk(L.sh_down.p[0], L.sh_down.p[1], L.sh_down.p[2], L.sh_down.p[3]);
                            k_ffn_dn<F, FF, 8><<<E / (8 * RPW), 256, 0, st>>>(dd, dsh, d1 + r * ds_, ids, wts + r * NSLOT, m1 + r * xs, x1 + r * xs, p1 + r * ps);
                        });
                    }
                } else {
                    VrExpIO io{act, ACT_E, dids + ((size_t) t0 * NL + il) * TOPK, (long) NL * TOPK, wts, NSLOT, d2, ds_, m2, x2, xs, p2, ps, U};
                    vr_experts(R, L, io, st);
                }
                CK(cudaGetLastError());
            };
            auto cmpb = [&](const void* p, const void* q, size_t n) {
                std::vector<char> u1(n), u2(n);
                CK(cudaMemcpy(u1.data(), p, n, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(u2.data(), q, n, cudaMemcpyDeviceToHost));
                ++checked; if (memcmp(u1.data(), u2.data(), n)) ++mism;
            };
            // correctness: every (window, layer), fresh residuals, single then multi, compare each row
            for (int t0 : starts)
                for (int il = l0; il <= l1; ++il) {
                    for (float* z : {x1, x2}) CK(cudaMemsetAsync(z, 0, vr::RMAX * xs * 4, st));
                    enq(0, t0, il); enq(1, t0, il);
                    CK(cudaStreamSynchronize(st));
                    for (int r = 0; r < R; ++r) {
                        cmpb(d1 + r * ds_, d2 + r * ds_, ds_);
                        cmpb(m1 + r * xs, m2 + r * xs, E * 4);
                        cmpb(x1 + r * xs, x2 + r * xs, E * 4);
                        cmpb(p1 + r * ps, p2 + r * ps, (E / 16) * 4);
                    }
                }
            // timing: each path over all (window, layer) captured as one graph
            vr_part() = part == "gu" ? 1 : part == "dn" ? 2 : 0;
            for (int path = 0; path < 2; ++path) {
                cudaGraph_t g; cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int t0 : starts) for (int il = l0; il <= l1; ++il) enq(path, t0, il);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                CK(cudaGraphLaunch(ge, st));   // warm
                CK(cudaEventRecord(e0, st));
                for (int k = 0; k < 3; ++k) CK(cudaGraphLaunch(ge, st));
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
                (path ? msR : ms1) = ms / 3;
                CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
            }
            vr_part() = 0;
            // bytes: expert tiles touched per (window, layer)
            for (int t0 : starts)
                for (int il = l0; il <= l1; ++il) {
                    const Layer& L = m.L[il];
                    auto pb = [](int fmt, size_t Rr, size_t K) { size_t b[4]; ink::plane_bytes(fmt, Rr, K, b); return (double) (b[0] + b[1] + b[2] + b[3]); };
                    const double eb = pb(L.gate.fmt, FF, E) * 2 + pb(L.down.fmt, E, FF);
                    std::vector<int> v;
                    for (int r = 0; r < R; ++r) for (int k = 0; k < TOPK; ++k) v.push_back(rt[((size_t) (t0 + r) * NL + il) * TOPK + k]);
                    std::sort(v.begin(), v.end()); const int un = (int) (std::unique(v.begin(), v.end()) - v.begin());
                    bytes1 += eb * (R * TOPK + R);   // decode: 8 routed + shared per row
                    bytesR += eb * (un + 1);
                    uni += un;
                }
            const double nwl = (double) starts.size() * (l1 - l0 + 1);
            printf("%-48s R=%d: union %.2f experts (x%.2f), single %.3f ms, multi %.3f ms per (window, layer): ratio %.3f (bytes ratio %.3f); "
                   "multi vs one decode call %.2fx; %.1f / %.1f GB/s; byte-identical %ld / %ld\n",
                   f.c_str() + (f.rfind('/') == std::string::npos ? 0 : f.rfind('/') + 1), R, uni / nwl, uni / nwl / 8, ms1 / nwl, msR / nwl,
                   msR / ms1, bytesR / bytes1, msR / (ms1 / R), bytes1 / (ms1 / 1e3) / 1e9 / 1.0, bytesR / (msR / 1e3) / 1e9, checked - mism, checked);
            fflush(stdout);
        }
        CK(cudaFree(dids));
    }
    return 0;
}

}  // namespace orn
