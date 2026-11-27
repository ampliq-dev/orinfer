// orn_vws.cuh — verify rows on the native FP8 file: the decode's warp-streaming kernels (orn_f8k.cuh, ws::) with
// NT <= 4 tokens per weight load, token count fixed at compile time.
//
// Arithmetic. The decode kernels feed one token through the B fragment of mma.m16n8k16: F8 (f16 hi / lo split) uses
// columns 2 tok + part, BF16 (bf16 hi / mid / lo split) columns 3 tok + part; the unused columns repeat token 0. A
// column's accumulation depends only on its own B column (the premise of fp8.cuh), so putting tokens 1..NT-1 into the
// free columns leaves token 0's chain unchanged, and token t's chain is the one a one-token call computes on token t.
// F8: NT <= 4 fit in one mma (lane t4 then holds token t4's two columns). BF16: two tokens per mma; NT 3-4 run a second
// column group on the same weight fragment (lanes t4 = 0 / 1 of group q hold tokens 2q / 2q + 1; column 3 of a token
// with an odd index sits on lane 1, columns 4-5 on lane 2, summed in the header's order p0 + p1 + p2 by shuffles).
// Chains, chain order, reduction order, scale and epilogue expressions are those of ws::stream and the ws kernels, so
// every token's result is bit-identical to the decode kernels (checked by `ornpf vf8bench` on synthetic banks and by
// `orn vtest` on the model).
//
// Schedule (the GigaChat4 g4_vfx.cuh design): NT is a template parameter; experts over the union of the rows' experts
// (entry 0 = the shared expert, entries 1.. = distinct routed experts), every entry computed for all NT tokens; gate/up
// writes actE[t][entry][FF], the down reads it with a plain stride and writes outS[t][entry][E]; a per-row kernel sums
// the row's 9 slots in slot order through ent[t][slot] (the decode's fmaf chain), adds the residual and forms the
// partials.
#pragma once

namespace orn {
namespace vws {
using namespace dec;

constexpr int RM = 4;                 // rows per verify call
constexpr int UM = RM * TOPK + 1;     // union entries

struct Uni { int nu; int exp[UM]; unsigned char ent[RM][NSLOT]; };
// union of R rows' top-8 (ids of row r at ids + r * ldi): entry 0 = shared (slot TOPK of every row), then distinct
// routed experts in increasing id order; ent[r][s] = entry of slot s of row r
__global__ void k_vuni(const int* ids, int ldi, int R, Uni* U) {
    if (threadIdx.x) return;
    int ex[UM - 1]; int n = 0;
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
    for (int j = 0; j < n; ++j) U->exp[j + 1] = ex[j];
    for (int r = 0; r < R; ++r) {
        U->ent[r][TOPK] = 0;
        for (int k = 0; k < TOPK; ++k) {
            const int x = ids[r * ldi + k];
            int j = 0;
            while (ex[j] != x) ++j;
            U->ent[r][k] = (unsigned char) (j + 1);
        }
    }
}

// fragment layout for NT tokens: entry ((u * 2 + h) * NC + col) * 4 + t4, EW uint4 each (F8: b0[4], b1[4]; BF16:
// b00 b01 b10 b11); NT = 1 is the decode's layout
template <bool BF, int NT> struct FRN {
    static constexpr int NC = BF ? 3 * NT : 2 * NT;
    static constexpr int EW = BF ? 1 : 2;
    static constexpr int HS = NC * 4 * EW;
    static constexpr int PER_UNIT = 2 * HS;
    static constexpr int NG = BF ? (NT + 1) / 2 : 1;
    __device__ static int lane_off(int q, int g, int t4) {
        if constexpr (!BF) return EW * ((min(g >> 1, NT - 1) * 2 + (g & 1)) * 4 + t4);
        else {
            const int nq = min(2, NT - 2 * q);
            return ((2 * q + min(g / 3, nq - 1)) * 3 + g % 3) * 4 + t4;
        }
    }
    // token whose row sums lane t4 holds in group q, or -1
    __device__ static int lane_tok(int q, int t4) {
        if constexpr (!BF) return t4 < NT ? t4 : -1;
        else { const int t = 2 * q + t4; return (t4 < 2 && t < NT) ? t : -1; }
    }
};
template <bool BF, int NT, int KU> __host__ __device__ constexpr int frag_bytes() { return KU * FRN<BF, NT>::PER_UNIT * 16; }

// fragments of NT activation rows (row t at X + t * ldx, K = KU units) into sh
template <bool BF, int KU, int NT>
__device__ __forceinline__ void frag_build(const float* __restrict__ X, long ldx, uint4* sh, int tid, int nth) {
    using F = FRN<BF, NT>;
    constexpr int NE = KU * 2 * F::NC * 4;
    for (int e = tid; e < NE; e += nth) {
        const int t4 = e & 3, col = (e >> 2) % F::NC, h = (e / (4 * F::NC)) & 1, u = e / (8 * F::NC);
        if constexpr (!BF) {
            const int tok = col >> 1, part = col & 1;
            const float4* xp = reinterpret_cast<const float4*>(X + tok * ldx + u * 128 + h * 64 + 16 * t4);
            float v[16];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 f = xp[q];
                v[4 * q] = f.x; v[4 * q + 1] = f.y; v[4 * q + 2] = f.z; v[4 * q + 3] = f.w;
            }
            unsigned b0[4], b1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                b0[j] = wf8::split_h2(v[4 * j], v[4 * j + 2], part);
                b1[j] = wf8::split_h2(v[4 * j + 1], v[4 * j + 3], part);
            }
            sh[2 * e] = make_uint4(b0[0], b0[1], b0[2], b0[3]);
            sh[2 * e + 1] = make_uint4(b1[0], b1[1], b1[2], b1[3]);
        } else {
            const int tok = col / 3, part = col % 3;
            const float4* xp = reinterpret_cast<const float4*>(X + tok * ldx + u * 64 + h * 32 + 8 * t4);
            const float4 f0 = xp[0], f1 = xp[1];
            sh[e] = make_uint4(wf8::split_b2(f0.x, f0.y, part), wf8::split_b2(f0.z, f0.w, part), wf8::split_b2(f1.x, f1.y, part),
                               wf8::split_b2(f1.z, f1.w, part));
        }
    }
}

// one k-unit into the chain accumulators of the NG column groups (ws::unit_mma per group)
template <bool BF, int NT>
__device__ __forceinline__ void unit_mma(float (&acc)[FRN<BF, NT>::NG][4], const int4 (&w)[4], const uint4* fr, const int (&off)[FRN<BF, NT>::NG]) {
    using F = FRN<BF, NT>;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int4 A = w[2 * h], B = w[2 * h + 1];
        if constexpr (!BF) {
            const uint4 f0 = fr[off[0] + F::HS * h], f1 = fr[off[0] + F::HS * h + 1];
            const unsigned b0[4] = {f0.x, f0.y, f0.z, f0.w}, b1[4] = {f1.x, f1.y, f1.z, f1.w};
            const unsigned wa[4] = {(unsigned) A.x, (unsigned) A.y, (unsigned) A.z, (unsigned) A.w};
            const unsigned wb[4] = {(unsigned) B.x, (unsigned) B.y, (unsigned) B.z, (unsigned) B.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned la, ha, lb, hb;
                wf8::e4m3x4_h2(wa[j], la, ha);
                wf8::e4m3x4_h2(wb[j], lb, hb);
                wf8::mma_f16(acc[0], la, lb, ha, hb, b0[j], b1[j]);
            }
        } else {
#pragma unroll
            for (int q = 0; q < F::NG; ++q) {
                const uint4 f = fr[off[q] + F::HS * h];
                wf8::mma_bf16(acc[q], (unsigned) A.x, (unsigned) B.x, (unsigned) A.y, (unsigned) B.y, f.x, f.y);
                wf8::mma_bf16(acc[q], (unsigned) A.z, (unsigned) B.z, (unsigned) A.w, (unsigned) B.w, f.z, f.w);
            }
        }
    }
}

// fold finished chains into the row sums (ws::fold; BF16: lane 0 of a group = its first token, lane 1 = its second)
template <bool BF, int NT>
__device__ __forceinline__ void fold(const float (&acc)[FRN<BF, NT>::NG][4], float (&s0)[FRN<BF, NT>::NG], float (&s1)[FRN<BF, NT>::NG], int t4) {
    if constexpr (!BF) {
        s0[0] = __fadd_rn(s0[0], __fadd_rn(acc[0][0], acc[0][1]));
        s1[0] = __fadd_rn(s1[0], __fadd_rn(acc[0][2], acc[0][3]));
    } else {
#pragma unroll
        for (int q = 0; q < FRN<BF, NT>::NG; ++q) {
            const float q0 = __shfl_down_sync(0xffffffffu, acc[q][0], 1), q1 = __shfl_down_sync(0xffffffffu, acc[q][1], 1);
            const float q2 = __shfl_down_sync(0xffffffffu, acc[q][2], 1), q3 = __shfl_down_sync(0xffffffffu, acc[q][3], 1);
            const float v0 = t4 == 0 ? __fadd_rn(__fadd_rn(acc[q][0], acc[q][1]), q0) : __fadd_rn(__fadd_rn(acc[q][1], q0), q1);
            const float v1 = t4 == 0 ? __fadd_rn(__fadd_rn(acc[q][2], acc[q][3]), q2) : __fadd_rn(__fadd_rn(acc[q][3], q2), q3);
            s0[q] = __fadd_rn(s0[q], v0);
            s1[q] = __fadd_rn(s1[q], v1);
        }
    }
}

// ws::stream for NT tokens: frag(t) = tile t's fragment base (unit 0, no lane offset); fin(t, s0[NG], s1[NG])
template <bool BF, int K, int NWL, int D, int NT, class Base, class Frag, class Pre, class Fin>
__device__ __forceinline__ void stream(int nt, Base base, Frag frag, Pre pre, Fin fin) {
    using F = FRN<BF, NT>;
    constexpr int NG = F::NG;
    constexpr int KU = BF ? K / 64 : K / 128, UPC = KU / NWL;
    constexpr long RS = BF ? 2L * K : (long) K;
    static_assert(KU % NWL == 0, "vws::stream: k-units a multiple of the chains");
    static_assert(D >= 1 && D <= KU, "vws::stream: 1 <= D <= k-units");
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    int off[NG];
#pragma unroll
    for (int q = 0; q < NG; ++q) off[q] = F::lane_off(q, g, t4);
    auto unit_of = [](int i) { return (i % UPC) * NWL + i / UPC; };
    int4 ring[D][4];
    const uint8_t* cb = base(0);
#pragma unroll
    for (int i = 0; i < D; ++i) ws::ld_unit<RS>(ring[i], cb, unit_of(i));
    pre();
    int slot = 0;
    for (int t = 0; t < nt; ++t) {
        const uint8_t* nb = t + 1 < nt ? base(t + 1) : nullptr;
        const uint4* fr = frag(t);
        float s0[NG], s1[NG], acc[NG][4];
#pragma unroll
        for (int q = 0; q < NG; ++q) s0[q] = s1[q] = 0.f;
#pragma unroll
        for (int i = 0; i < KU; ++i) {
            const int sl = KU % D == 0 ? i % D : (slot + i) % D;
            int4 cur[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) cur[k] = ring[sl][k];
            if (i + D < KU) ws::ld_unit<RS>(ring[sl], cb, unit_of(i + D));
            else if (nb) ws::ld_unit<RS>(ring[sl], nb, unit_of(i + D - KU));
            if (i % UPC == 0) {
#pragma unroll
                for (int q = 0; q < NG; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
            }
            unit_mma<BF, NT>(acc, cur, fr + unit_of(i) * F::PER_UNIT, off);
            if (i % UPC == UPC - 1) fold<BF, NT>(acc, s0, s1, t4);
        }
        if (KU % D) slot = (slot + KU) % D;
        fin(t, s0, s1);
        cb = nb;
    }
}

// token tk's 16 row values on lanes 0..15 (lane l = row l of the tile)
template <bool BF, int NT>
__device__ __forceinline__ float rows_tok(const float (&s0)[FRN<BF, NT>::NG], const float (&s1)[FRN<BF, NT>::NG], int tk, int lane) {
    const int q = BF ? tk >> 1 : 0, src = 4 * (lane & 7) + (BF ? (tk & 1) : tk);
    const float a = __shfl_sync(0xffffffffu, s0[q], src), b = __shfl_sync(0xffffffffu, s1[q], src);
    return lane < 8 ? a : b;
}

// ------------------------------------------------------------------------------------------------ kernels
// dynamic shared memory: fragments; set the attribute once per instantiation
template <class Kern> inline void smem_attr(Kern k, int bytes) {
    if (bytes > 48 * 1024) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

// y[t * ldy + r] = W x_t for r < rows (K = E), F8 per-row F32 scale or BF16; warp i runs the contiguous tiles
// [i T / Wt, (i + 1) T / Wt) as one stream. Rows bit-identical to wf8::k_mv_f8<E,8,1,1,2,SC_ROWF> / k_mv_bf16<E,8,1,1,3>.
template <bool BF, int W, int D, int MINB, int NT>
__global__ void __launch_bounds__(W * 32, MINB) k_vmv(WQ w, int rows, const float* __restrict__ X, long ldx, float* __restrict__ Y, long ldy) {
    using F = FRN<BF, NT>;
    constexpr int K = E, KU = BF ? K / 64 : K / 128;
    extern __shared__ uint4 fr[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t4 = lane & 3;
    const long T = rows / 16, Wt = (long) gridDim.x * W, wi = (long) blockIdx.x * W + warp;
    const int t0 = (int) (wi * T / Wt), nt = (int) ((wi + 1) * T / Wt) - t0;
    const uint8_t* q = (const uint8_t*) w.p[0];
    const float* sc = (const float*) w.p[1];
    auto pre = [&] { frag_build<BF, KU, NT>(X, ldx, fr, threadIdx.x, W * 32); __syncthreads(); };
    auto fin = [&](int t, const float (&s0)[F::NG], const float (&s1)[F::NG]) {
        const long r = (long) (t0 + t) * 16 + gq;
#pragma unroll
        for (int qg = 0; qg < F::NG; ++qg) {
            const int tk = F::lane_tok(qg, t4);
            if (tk < 0) continue;
            if constexpr (BF) { Y[tk * ldy + r] = s0[qg]; Y[tk * ldy + r + 8] = s1[qg]; }
            else { Y[tk * ldy + r] = __fmul_rn(s0[qg], __fmul_rn(sc[r], 256.f)); Y[tk * ldy + r + 8] = __fmul_rn(s1[qg], __fmul_rn(sc[r + 8], 256.f)); }
        }
    };
    if (nt > 0) stream<BF, K, 8, D, NT>(nt, [&](int t) { return q + ((long) (t0 + t) * 16 + gq) * (BF ? 2L * K : (long) K) + 16 * t4; },
                                       [&](int) { return (const uint4*) fr; }, pre, fin);
    else pre();
}
template <bool BF, int W, int D, int MINB, int NT>
inline void launch_vmv(const WQ& w, int grid, const float* X, long ldx, float* Y, long ldy, cudaStream_t st) {
    constexpr int SB = frag_bytes<BF, NT, BF ? E / 64 : E / 128>();
    static bool once = (smem_attr(k_vmv<BF, W, D, MINB, NT>, SB), true); (void) once;
    k_vmv<BF, W, D, MINB, NT><<<grid, W * 32, SB, st>>>(w, w.rows, X, ldx, Y, ldy);
}

// output projection (E rows, K = 4096) + residual + partials per token: a warp runs one 16-row tile (k_out_ws per token)
template <bool BF, int W, int D, int MINB, int NT>
__global__ void __launch_bounds__(W * 32, MINB) k_vout(WQ w, const float* __restrict__ X, long ldx, float* __restrict__ m0, float* __restrict__ x0, long xs,
                                                      float* __restrict__ parts0, long ps) {
    using F = FRN<BF, NT>;
    constexpr int K = GDN_VD, KU = BF ? K / 64 : K / 128;
    extern __shared__ uint4 fr[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t4 = lane & 3;
    const int tile = blockIdx.x * W + warp;
    const long row0 = (long) tile * 16;
    float o0[F::NG], o1[F::NG];
    stream<BF, K, 8, D, NT>(
        1, [&](int) { return (const uint8_t*) w.p[0] + (row0 + gq) * (BF ? 2L * K : (long) K) + 16 * t4; }, [&](int) { return (const uint4*) fr; },
        [&] { frag_build<BF, KU, NT>(X, ldx, fr, threadIdx.x, W * 32); __syncthreads(); },
        [&](int, const float (&s0)[F::NG], const float (&s1)[F::NG]) {
#pragma unroll
            for (int qg = 0; qg < F::NG; ++qg) {
                if constexpr (BF) { o0[qg] = s0[qg]; o1[qg] = s1[qg]; }
                else {
                    const float* sc = (const float*) w.p[1];
                    o0[qg] = __fmul_rn(s0[qg], __fmul_rn(sc[row0 + gq], 256.f));
                    o1[qg] = __fmul_rn(s1[qg], __fmul_rn(sc[row0 + gq + 8], 256.f));
                }
            }
        });
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        const float out = rows_tok<BF, NT>(o0, o1, tk, lane);
        float p = 0.f;
        if (lane < 16) {
            const long r = row0 + lane;
            m0[tk * xs + r] = out;
            const float xn = x0[tk * xs + r] + out;
            x0[tk * xs + r] = xn; p = xn * xn;
        }
        p = warp_sum(p);
        if (lane == 0) parts0[tk * ps + tile] = p;
    }
}
template <bool BF, int W, int D, int MINB, int NT>
inline void launch_vout(const WQ& w, const float* X, long ldx, float* m0, float* x0, long xs, float* parts0, long ps, cudaStream_t st) {
    constexpr int SB = frag_bytes<BF, NT, BF ? GDN_VD / 64 : GDN_VD / 128>();
    static bool once = (smem_attr(k_vout<BF, W, D, MINB, NT>, SB), true); (void) once;
    k_vout<BF, W, D, MINB, NT><<<E / 16 / W, W * 32, SB, st>>>(w, X, ldx, m0, x0, xs, parts0, ps);
}

// expert gate/up over the union: job j = (entry j / 32, tile j % 32), one warp per job (gate tile, up tile as one stream);
// all NT tokens -> actE[t * lde + entry * FF + ...]. Grid ceil((NT * TOPK + 1) * 32 / W); blocks past the union exit.
template <int W, int D, int MINB, int NT>
__global__ void __launch_bounds__(W * 32, MINB) k_vgu(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ X, long ldx, const Uni* __restrict__ U,
                                                     float* __restrict__ actE, int lde) {
    using F = FRN<false, NT>;
    constexpr int KU = E / 128;
    extern __shared__ uint4 fr[];
    const int nj = U->nu * (FF / 16);
    if ((int) blockIdx.x * W >= nj) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t4 = lane & 3;
    const int j = blockIdx.x * W + warp;
    auto pre = [&] { frag_build<false, KU, NT>(X, ldx, fr, threadIdx.x, W * 32); __syncthreads(); };
    if (j >= nj) { pre(); return; }
    const int ue = j / (FF / 16), tile = j % (FF / 16);
    const bool sh = ue == 0;
    const long r = (sh ? 0 : (long) U->exp[ue] * FF) + tile * 16 + gq;
    float gv0 = 0.f, gv1 = 0.f;
    stream<false, E, 8, D, NT>(
        2, [&](int t) { return (const uint8_t*) (t ? (sh ? us.p[0] : u.p[0]) : (sh ? gs.p[0] : g.p[0])) + r * E + 16 * t4; },
        [&](int) { return (const uint4*) fr; }, pre,
        [&](int t, const float (&s0)[1], const float (&s1)[1]) {
            const float* sc = (const float*) (t ? (sh ? us.p[1] : u.p[1]) : (sh ? gs.p[1] : g.p[1]));
            const float o0 = __fmul_rn(s0[0], __fmul_rn(sc[r], 256.f)), o1 = __fmul_rn(s1[0], __fmul_rn(sc[r + 8], 256.f));
            if (!t) { gv0 = o0; gv1 = o1; }
            else if (t4 < NT) {
                float* dst = actE + (size_t) t4 * lde + (size_t) ue * FF + tile * 16 + gq;
                dst[0] = silu(gv0) * o0;
                dst[8] = silu(gv1) * o1;
            }
        });
}
template <int W, int D, int MINB, int NT>
inline void launch_vgu(const WQ& g, const WQ& u, const WQ& gs, const WQ& us, const float* X, long ldx, const Uni* U, float* actE, int lde, cudaStream_t st) {
    constexpr int SB = frag_bytes<false, NT, E / 128>();
    static bool once = (smem_attr(k_vgu<W, D, MINB, NT>, SB), true); (void) once;
    k_vgu<W, D, MINB, NT><<<((NT * TOPK + 1) * (FF / 16) + W - 1) / W, W * 32, SB, st>>>(g, u, gs, us, X, ldx, U, actE, lde);
}

// expert down over the union: block (W tiles of 16 rows of E, entries C by + [0, C)); a warp streams its tile through the
// block's entries; all NT tokens -> outS[t * lds + entry * E + ...] (scaled, unweighted)
template <int W, int D, int MINB, int NT, int C>
__global__ void __launch_bounds__(W * 32, MINB) k_vdn(WQ d, WQ ds, const float* __restrict__ actE, int lde, const Uni* __restrict__ U,
                                                     float* __restrict__ outS, int lds) {
    using F = FRN<false, NT>;
    constexpr int KU = FF / 128;
    extern __shared__ uint4 fr[];
    const int c0 = blockIdx.y * C, nu = U->nu;
    if (c0 >= nu) return;
    const int nc = min(C, nu - c0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t4 = lane & 3;
    const int tile = blockIdx.x * W + warp;
    const long row0 = (long) tile * 16;
    auto rbase = [&](int i) -> long { const int ue = c0 + i; return (ue == 0 ? 0 : (long) U->exp[ue] * E) + row0 + gq; };
    stream<false, FF, 4, D, NT>(
        nc, [&](int i) { return (const uint8_t*) (c0 + i == 0 ? ds.p[0] : d.p[0]) + rbase(i) * FF + 16 * t4; },
        [&](int i) { return (const uint4*) fr + i * KU * F::PER_UNIT; },
        [&] {
            for (int i = 0; i < nc; ++i) frag_build<false, KU, NT>(actE + (size_t) (c0 + i) * FF, lde, fr + i * KU * F::PER_UNIT, threadIdx.x, W * 32);
            __syncthreads();
        },
        [&](int i, const float (&s0)[1], const float (&s1)[1]) {
            if (t4 < NT) {
                const float* sc = (const float*) (c0 + i == 0 ? ds.p[1] : d.p[1]);
                const long r = rbase(i);
                float* dst = outS + (size_t) t4 * lds + (size_t) (c0 + i) * E + row0 + gq;
                dst[0] = __fmul_rn(s0[0], __fmul_rn(sc[r], 256.f));
                dst[8] = __fmul_rn(s1[0], __fmul_rn(sc[r + 8], 256.f));
            }
        });
}
template <int W, int D, int MINB, int NT, int C>
inline void launch_vdn(const WQ& d, const WQ& ds, const float* actE, int lde, const Uni* U, float* outS, int lds, cudaStream_t st) {
    constexpr int SB = C * frag_bytes<false, NT, FF / 128>();
    static bool once = (smem_attr(k_vdn<W, D, MINB, NT, C>, SB), true); (void) once;
    k_vdn<W, D, MINB, NT, C><<<dim3(E / 16 / W, (NT * TOPK + 1 + C - 1) / C), W * 32, SB, st>>>(d, ds, actE, lde, U, outS, lds);
}

// row t = blockIdx.y, tile = blockIdx.x: the 9 slots in slot order (k_ffn_dn_ws's fmaf chain), residual, partials
__global__ void __launch_bounds__(32) k_vdn_sum(const float* __restrict__ outS, int lds, const Uni* __restrict__ U, const float* __restrict__ wts0, long wst,
                                                float* __restrict__ m0, float* __restrict__ x0, long xs, float* __restrict__ parts0, long ps) {
    const int t = blockIdx.y, tile = blockIdx.x, lane = threadIdx.x;
    const long row0 = (long) tile * 16;
    float p = 0.f;
    if (lane < 16) {
        const float* w = wts0 + t * wst;
        const float* o = outS + (size_t) t * lds + row0 + lane;
        float acc = 0.f;
#pragma unroll
        for (int sl = 0; sl < NSLOT; ++sl) acc = __fmaf_rn(w[sl], o[(size_t) U->ent[t][sl] * E], acc);
        const long r = row0 + lane;
        m0[t * xs + r] = acc;
        const float xn = x0[t * xs + r] + acc;
        x0[t * xs + r] = xn; p = xn * xn;
    }
    p = warp_sum(p);
    if (lane == 0) parts0[t * ps + tile] = p;
}

}  // namespace vws
}  // namespace orn
