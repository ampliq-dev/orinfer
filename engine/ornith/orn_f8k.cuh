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
//   k_*_ws           the same three as warp-streaming kernels (bit-identical, faster; in use, see below)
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

// Down with the slots in parallel (as GigaChat4 a5a4b77 k_ffn_dn_slots + k_ffn_dn_sum): k_ffn_dn_f8 runs the 9 slots
// one after another inside each block (128 blocks of 4 warps). Here one block per (16-row tile, slot) writes the slot's
// unweighted rows to outS[NSLOT][E]; k_ffn_dn_sum forms the same slot-order fmaf chain, the residual and the partials
// (16 rows per block: the same 128 partials). The per-slot values come from the same block function with the same
// template arguments, so m, x and the partials are bit-identical to k_ffn_dn_f8 (checked: bench --ab-ffn compares the
// logits). Measured (ornpf f8bench, synthetic banks of the real shapes, and the nsys budget of the token graph): with
// K = 512 a slot is only 8 KB per block, and the parallel version is slower (slots<4,1> + sum 171 us, <4,4> 110 us, in
// sequence 73 us; graph 172 vs 90 us). Default: in sequence (ffn_serial() = true); ORN_FFN_SLOTS=1 / --ffn-slots
// selects the parallel version.
inline bool& ffn_serial() { static bool v = getenv("ORN_FFN_SLOTS") == nullptr; return v; }
// RT tiles of 16 rows per block (grid E / (16 RT) x NSLOT): a row's arithmetic does not depend on RT (same split-K
// over the NW warps, same reduction order), so every RT gives the same bits.
template <int NW, int RT = 1>
__global__ void __launch_bounds__(NW * 32) k_ffn_dn_f8_slots(WQ d, WQ ds, const float* __restrict__ actDf, const int* ids, float* __restrict__ outS) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, RT>()];
    __shared__ float out[16 * RT];
    const int sl = ((int) blockIdx.y + TOPK) % NSLOT;   // the shared slot first
    const bool sh = sl == TOPK;
    const long row0 = (long) blockIdx.x * 16 * RT;
    wf8::mv_block_f8<FF, NW, RT, 1, F8_SPLIT, wf8::SC_ROWF>(f8w(sh ? ds : d), (sh ? 0 : (long) ids[sl] * E) + row0, actDf + sl * FF, FF, red, out);
    if (threadIdx.x < 16 * RT) outS[(long) sl * E + row0 + threadIdx.x] = out[threadIdx.x];
}
// gate/up with T2 row tiles of each matrix per block (grid FF / (16 T2) x NSLOT, shared slot first) and MINB blocks
// per SM in the launch bounds; per-row arithmetic as k_ffn_gu_f8<NW> (same NW: same bits)
template <int NW, int T2, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) k_ffn_gu_f8t(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ xin, const int* ids, float* actDf) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, 2 * T2>()];
    __shared__ float out[32 * T2];
    const int slot = ((int) blockIdx.y + TOPK) % NSLOT;
    const bool sh = slot == TOPK;
    const long r0 = (sh ? 0 : (long) ids[slot] * FF) + blockIdx.x * 16 * T2;
    wf8::F8W wt[2 * T2]; long rr[2 * T2];
#pragma unroll
    for (int k = 0; k < T2; ++k) { wt[k] = f8w(sh ? gs : g); wt[T2 + k] = f8w(sh ? us : u); rr[k] = rr[T2 + k] = r0 + 16 * k; }
    wf8::mv_block_f8<E, NW, 2 * T2, 1, F8_SPLIT, wf8::SC_ROWF>(wt, rr, xin, E, red, out);
    if (threadIdx.x < 16 * T2) actDf[slot * FF + blockIdx.x * 16 * T2 + threadIdx.x] = silu(out[threadIdx.x]) * out[16 * T2 + threadIdx.x];
}
__global__ void __launch_bounds__(32) k_ffn_dn_sum(const float* __restrict__ outS, const float* wts, float* __restrict__ m, float* __restrict__ x,
                                                   float* parts) {
    const long row0 = (long) blockIdx.x * 16;
    float p = 0.f;
    if (threadIdx.x < 16) {
        float acc = 0.f;
        for (int sl = 0; sl < NSLOT; ++sl) acc = __fmaf_rn(wts[sl], outS[(long) sl * E + row0 + threadIdx.x], acc);
        const long r = row0 + threadIdx.x;
        m[r] = acc;
        const float xn = x[r] + acc;
        x[r] = xn; p = xn * xn;
    }
    p = block_sum<1>(p);
    if (threadIdx.x == 0) parts[blockIdx.x] = p;
}

// ================================================================================================ warp-streaming kernels
// Same arithmetic as fp8.cuh's mv_block_f8 / mv_block_bf16 (NT = 1), different physical layout. The block function
// splits K over NW warps ("chains": warp c takes k-units c, c + NW, ... in ascending order, accumulating in one mma
// C fragment), then sums the chains in shared memory in chain order (lane t4 = 0 of a C fragment holds columns 0..1 =
// the hi / lo activation parts of rows g and g + 8; BF16 SPLIT 3 also needs column 2, held by lane t4 = 1). Here one
// warp computes all NW chains of a 16-row tile itself (acc[NW][4]: chain c = k-unit u % NW, same instruction
// sequence, same accumulation order) and sums them in registers in the same order: bit-identical rows, no shared-
// memory reduction and no __syncthreads per tile. Each warp runs a list of tiles as one continuous stream of k-units
// (128 bytes per row each: 128 FP8 / 64 BF16 columns) with a ring of D units in flight that runs across tile
// boundaries, so loading and multiplying overlap inside the warp. The activation fragments (f16 hi / lo or bf16
// hi / mid / lo of x, the same split_h2 / split_b2 calls) are built once per block into shared memory.
namespace ws {

constexpr int UB = 128;   // bytes per row per k-unit

// a lane's 4 int4 of k-unit u of a 16-row tile; p = byte address of (row0 + g, byte 16 t4), RS = row stride in bytes
template <long RS>
__device__ __forceinline__ void ld_unit(int4 (&w)[4], const uint8_t* p, int u) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) w[2 * h + rr] = wf8::ld_stream(p + rr * 8 * RS + u * UB + h * 64);
}

// fragment layout (uint4): F8 entry ((u * 2 + h) * 2 + part) * 4 + t4 = 2 uint4 (b0[4], b1[4]); BF16 entry
// ((u * 2 + h) * 3 + part) * 4 + t4 = 1 uint4 (b00, b01, b10, b11)
template <bool BF> struct FR {
    static constexpr int PER_UNIT = BF ? 24 : 32, H = BF ? 12 : 16;
    __device__ static int lane_off(int g, int t4) { return BF ? (g % 3) * 4 + t4 : 2 * ((g & 1) * 4 + t4); }
};
template <bool BF, int KU>
__device__ __forceinline__ void frag_build(const float* __restrict__ x, uint4* sh, int tid, int nth) {
    if constexpr (!BF) {
        for (int e = tid; e < KU * 16; e += nth) {
            const int t4 = e & 3, part = (e >> 2) & 1, h = (e >> 3) & 1, u = e >> 4;
            const float4* xp = reinterpret_cast<const float4*>(x + u * 128 + h * 64 + 16 * t4);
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
        }
    } else {
        for (int e = tid; e < KU * 24; e += nth) {
            const int t4 = e & 3, q = e >> 2, part = q % 3, h = (q / 3) & 1, u = q / 6;
            const float4* xp = reinterpret_cast<const float4*>(x + u * 64 + h * 32 + 8 * t4);
            const float4 f0 = xp[0], f1 = xp[1];
            sh[e] = make_uint4(wf8::split_b2(f0.x, f0.y, part), wf8::split_b2(f0.z, f0.w, part), wf8::split_b2(f1.x, f1.y, part),
                               wf8::split_b2(f1.z, f1.w, part));
        }
    }
}

// one k-unit into chain accumulator acc (instruction sequence of mv_block_f8 / mv_block_bf16 for one unit)
template <bool BF>
__device__ __forceinline__ void unit_mma(float (&acc)[4], const int4 (&w)[4], const uint4* fr) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int4 A = w[2 * h], B = w[2 * h + 1];
        if constexpr (!BF) {
            const uint4 f0 = fr[16 * h], f1 = fr[16 * h + 1];
            const unsigned b0[4] = {f0.x, f0.y, f0.z, f0.w}, b1[4] = {f1.x, f1.y, f1.z, f1.w};
            const unsigned wa[4] = {(unsigned) A.x, (unsigned) A.y, (unsigned) A.z, (unsigned) A.w};
            const unsigned wb[4] = {(unsigned) B.x, (unsigned) B.y, (unsigned) B.z, (unsigned) B.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned la, ha, lb, hb;
                wf8::e4m3x4_h2(wa[j], la, ha);
                wf8::e4m3x4_h2(wb[j], lb, hb);
                wf8::mma_f16(acc, la, lb, ha, hb, b0[j], b1[j]);
            }
        } else {
            const uint4 f = fr[12 * h];
            wf8::mma_bf16(acc, (unsigned) A.x, (unsigned) B.x, (unsigned) A.y, (unsigned) B.y, f.x, f.y);
            wf8::mma_bf16(acc, (unsigned) A.z, (unsigned) B.z, (unsigned) A.w, (unsigned) B.w, f.z, f.w);
        }
    }
}

// fold one finished chain into the row sums in chain order (mv_block_*'s reduction: s += p0 + p1 [+ p2]); valid on
// lanes t4 == 0: s0 = row g, s1 = row g + 8 (unscaled; all lanes must call: BF16 takes column 2 from lane t4 = 1)
template <bool BF>
__device__ __forceinline__ void fold(const float (&acc)[4], float& s0, float& s1) {
    if constexpr (!BF) {
        s0 = __fadd_rn(s0, __fadd_rn(acc[0], acc[1]));
        s1 = __fadd_rn(s1, __fadd_rn(acc[2], acc[3]));
    } else {
        const float q0 = __shfl_down_sync(0xffffffffu, acc[0], 1), q1 = __shfl_down_sync(0xffffffffu, acc[2], 1);
        s0 = __fadd_rn(s0, __fadd_rn(__fadd_rn(acc[0], acc[1]), q0));
        s1 = __fadd_rn(s1, __fadd_rn(__fadd_rn(acc[2], acc[3]), q1));
    }
}

// The stream: nt >= 1 tiles of 16 rows, K columns, NWL chains, D units in flight. Units of a tile are visited chain
// by chain (chain c: units c, c + NWL, ... in ascending order), so one accumulator is live and each finished chain is
// folded into the row sums at once, in chain order. base(t): lane's byte address of tile t (row0 + g, byte 16 t4);
// frag(t): lane's fragment pointer for unit 0 of tile t's activation; pre(): called once after the first D loads are
// issued (fragment build + __syncthreads); fin(t, s0, s1): consumes tile t's unscaled row sums.
template <bool BF, int K, int NWL, int D, class Base, class Frag, class Pre, class Fin>
__device__ __forceinline__ void stream(int nt, Base base, Frag frag, Pre pre, Fin fin) {
    constexpr int KU = BF ? K / 64 : K / 128, UPC = KU / NWL;
    constexpr long RS = BF ? 2L * K : (long) K;
    static_assert(KU % NWL == 0, "ws::stream: k-units a multiple of the chains");
    static_assert(D >= 1 && D <= KU, "ws::stream: 1 <= D <= k-units");
    auto unit_of = [](int i) { return (i % UPC) * NWL + i / UPC; };
    int4 ring[D][4];
    const uint8_t* cb = base(0);
#pragma unroll
    for (int i = 0; i < D; ++i) ld_unit<RS>(ring[i], cb, unit_of(i));
    pre();
    int slot = 0;   // ring slot of the current step (static when KU % D == 0)
    for (int t = 0; t < nt; ++t) {
        const uint8_t* nb = t + 1 < nt ? base(t + 1) : nullptr;
        const uint4* fr = frag(t);
        float s0 = 0.f, s1 = 0.f, acc[4];
#pragma unroll
        for (int i = 0; i < KU; ++i) {
            const int sl = KU % D == 0 ? i % D : (slot + i) % D;
            int4 cur[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) cur[k] = ring[sl][k];
            if (i + D < KU) ld_unit<RS>(ring[sl], cb, unit_of(i + D));
            else if (nb) ld_unit<RS>(ring[sl], nb, unit_of(i + D - KU));
            if (i % UPC == 0) acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
            unit_mma<BF>(acc, cur, fr + unit_of(i) * FR<BF>::PER_UNIT);
            if (i % UPC == UPC - 1) fold<BF>(acc, s0, s1);
        }
        if (KU % D) slot = (slot + KU) % D;
        fin(t, s0, s1);
        cb = nb;
    }
}

// lanes 0..15 get row `lane` of the tile from (s0, s1) on lanes t4 == 0
__device__ __forceinline__ float rows_to_lanes(float s0, float s1, int lane) {
    const float a = __shfl_sync(0xffffffffu, s0, 4 * (lane & 7)), b = __shfl_sync(0xffffffffu, s1, 4 * (lane & 7));
    return lane < 8 ? a : b;
}

}  // namespace ws

// gate/up of the 9 slots: job j = (slot j / 32, 16-row tile j % 32); a warp runs JPW consecutive jobs as one stream of
// 2 JPW tiles (gate tile, up tile). Grid NSLOT * FF / 16 / (W * JPW). Rows bit-identical to k_ffn_gu_f8<8>.
constexpr int GU_JOBS = NSLOT * FF / 16;
template <int W, int D, int JPW, int MINB>
__global__ void __launch_bounds__(W * 32, MINB) k_ffn_gu_ws(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ xin, const int* __restrict__ ids,
                                                           float* __restrict__ actDf) {
    constexpr int KU = E / 128;
    __shared__ uint4 fr[KU * ws::FR<false>::PER_UNIT];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t4 = lane & 3;
    const int j0 = (blockIdx.x * W + warp) * JPW;
    auto row_of = [&](int t, int& slot, int& tile, bool& sh) -> long {
        const int j = j0 + (t >> 1);
        slot = j / (FF / 16); tile = j % (FF / 16); sh = slot == TOPK;
        return (sh ? 0 : (long) ids[slot] * FF) + tile * 16 + gq;
    };
    auto base = [&](int t) -> const uint8_t* {
        int slot, tile; bool sh;
        const long r = row_of(t, slot, tile, sh);
        const void* q = (t & 1) ? (sh ? us.p[0] : u.p[0]) : (sh ? gs.p[0] : g.p[0]);
        return (const uint8_t*) q + r * E + 16 * t4;
    };
    auto frag = [&](int) { return fr + ws::FR<false>::lane_off(gq, t4); };
    auto pre = [&] { ws::frag_build<false, KU>(xin, fr, threadIdx.x, W * 32); __syncthreads(); };
    float gv0 = 0.f, gv1 = 0.f;
    auto fin = [&](int t, float s0, float s1) {
        if (t4 == 0) {
            int slot, tile; bool sh;
            const long r = row_of(t, slot, tile, sh);
            const float* sc = (const float*) ((t & 1) ? (sh ? us.p[1] : u.p[1]) : (sh ? gs.p[1] : g.p[1]));
            const float o0 = __fmul_rn(s0, __fmul_rn(sc[r], 256.f)), o1 = __fmul_rn(s1, __fmul_rn(sc[r + 8], 256.f));
            if (!(t & 1)) { gv0 = o0; gv1 = o1; }
            else {
                float* dst = actDf + slot * FF + tile * 16 + gq;
                dst[0] = silu(gv0) * o0;
                dst[8] = silu(gv1) * o1;
            }
        }
    };
    ws::stream<false, E, 8, D>(2 * JPW, base, frag, pre, fin);
}

// gate/up with gate and up tiles in separate warps: block of W warps = W / 2 jobs (warp w < W / 2: gate tile of job
// w, else up tile of job w - W / 2); the up warps form SiLU(gate) * up after a __syncthreads. Grid 2 GU_JOBS / W.
template <int W, int D, int MINB>
__global__ void __launch_bounds__(W * 32, MINB) k_ffn_gu_ws2(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ xin, const int* __restrict__ ids,
                                                            float* __restrict__ actDf) {
    static_assert(W % 2 == 0, "W even");
    constexpr int KU = E / 128;
    __shared__ uint4 fr[KU * ws::FR<false>::PER_UNIT];
    __shared__ float gsh[W / 2][16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t4 = lane & 3;
    const bool up = warp >= W / 2;
    const int jw = up ? warp - W / 2 : warp, j = blockIdx.x * (W / 2) + jw;
    const int slot = j / (FF / 16), tile = j % (FF / 16);
    const bool sh = slot == TOPK;
    const long r = (sh ? 0 : (long) ids[slot] * FF) + tile * 16 + gq;
    const uint8_t* q = (const uint8_t*) (up ? (sh ? us.p[0] : u.p[0]) : (sh ? gs.p[0] : g.p[0]));
    const float* sc = (const float*) (up ? (sh ? us.p[1] : u.p[1]) : (sh ? gs.p[1] : g.p[1]));
    float o0 = 0.f, o1 = 0.f;
    ws::stream<false, E, 8, D>(
        1, [&](int) { return q + r * E + 16 * t4; }, [&](int) { return fr + ws::FR<false>::lane_off(gq, t4); },
        [&] { ws::frag_build<false, KU>(xin, fr, threadIdx.x, W * 32); __syncthreads(); },
        [&](int, float s0, float s1) {
            if (t4 == 0) { o0 = __fmul_rn(s0, __fmul_rn(sc[r], 256.f)); o1 = __fmul_rn(s1, __fmul_rn(sc[r + 8], 256.f)); }
        });
    if (!up && t4 == 0) { gsh[jw][gq] = o0; gsh[jw][gq + 8] = o1; }
    __syncthreads();
    if (up && t4 == 0) {
        float* dst = actDf + slot * FF + tile * 16 + gq;
        dst[0] = silu(gsh[jw][gq]) * o0;
        dst[8] = silu(gsh[jw][gq + 8]) * o1;
    }
}

// down of the 9 slots in slot order + residual + partials: a warp runs one 16-row tile of E over the 9 slots (one
// stream of 9 tiles of K = FF). Grid E / 16 / W. m, x, parts bit-identical to k_ffn_dn_f8<4>.
template <int W, int D, int MINB>
__global__ void __launch_bounds__(W * 32, MINB) k_ffn_dn_ws(WQ d, WQ ds, const float* __restrict__ actDf, const int* __restrict__ ids,
                                                           const float* __restrict__ wts, float* __restrict__ m, float* __restrict__ x,
                                                           float* __restrict__ parts) {
    constexpr int KU = FF / 128;
    __shared__ uint4 fr[NSLOT * KU * ws::FR<false>::PER_UNIT];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t4 = lane & 3;
    const int tile = blockIdx.x * W + warp;
    const long row0 = (long) tile * 16;
    auto rbase = [&](int sl) -> long { return (sl == TOPK ? 0 : (long) ids[sl] * E) + row0 + gq; };
    auto base = [&](int sl) -> const uint8_t* { return (const uint8_t*) (sl == TOPK ? ds.p[0] : d.p[0]) + rbase(sl) * FF + 16 * t4; };
    auto frag = [&](int sl) { return fr + sl * KU * ws::FR<false>::PER_UNIT + ws::FR<false>::lane_off(gq, t4); };
    auto pre = [&] { ws::frag_build<false, NSLOT * KU>(actDf, fr, threadIdx.x, W * 32); __syncthreads(); };
    float a0 = 0.f, a1 = 0.f;
    auto fin = [&](int sl, float s0, float s1) {
        if (t4 == 0) {
            const float* sc = (const float*) (sl == TOPK ? ds.p[1] : d.p[1]);
            const long r = rbase(sl);
            const float w = wts[sl];
            a0 = __fmaf_rn(w, __fmul_rn(s0, __fmul_rn(sc[r], 256.f)), a0);
            a1 = __fmaf_rn(w, __fmul_rn(s1, __fmul_rn(sc[r + 8], 256.f)), a1);
        }
    };
    ws::stream<false, FF, 4, D>(NSLOT, base, frag, pre, fin);
    const float acc = ws::rows_to_lanes(a0, a1, lane);
    float p = 0.f;
    if (lane < 16) {
        const long r = row0 + lane;
        m[r] = acc;
        const float xn = x[r] + acc;
        x[r] = xn; p = xn * xn;
    }
    p = warp_sum(p);
    if (lane == 0) parts[tile] = p;
}

// output projection (E rows, K = 4096, F8 or BF16) + residual + partials: a warp runs one 16-row tile. Grid E / 16 / W.
// m, x, parts bit-identical to k_out_w<4096, 8, F8>.
template <bool BF, int W, int D, int MINB>
__global__ void __launch_bounds__(W * 32, MINB) k_out_ws(WQ w, const float* __restrict__ xin, float* __restrict__ m, float* __restrict__ x,
                                                        float* __restrict__ parts) {
    constexpr int K = GDN_VD, KU = BF ? K / 64 : K / 128;
    __shared__ uint4 fr[KU * ws::FR<BF>::PER_UNIT];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t4 = lane & 3;
    const int tile = blockIdx.x * W + warp;
    const long row0 = (long) tile * 16;
    auto base = [&](int) -> const uint8_t* { return (const uint8_t*) w.p[0] + (row0 + gq) * (BF ? 2L * K : (long) K) + 16 * t4; };
    auto frag = [&](int) { return fr + ws::FR<BF>::lane_off(gq, t4); };
    auto pre = [&] { ws::frag_build<BF, KU>(xin, fr, threadIdx.x, W * 32); __syncthreads(); };
    float o0 = 0.f, o1 = 0.f;
    auto fin = [&](int, float s0, float s1) {
        if constexpr (BF) { o0 = s0; o1 = s1; }
        else if (t4 == 0) {
            const float* sc = (const float*) w.p[1];
            o0 = __fmul_rn(s0, __fmul_rn(sc[row0 + gq], 256.f));
            o1 = __fmul_rn(s1, __fmul_rn(sc[row0 + gq + 8], 256.f));
        }
    };
    ws::stream<BF, K, 8, D>(1, base, frag, pre, fin);
    const float out = ws::rows_to_lanes(o0, o1, lane);
    float p = 0.f;
    if (lane < 16) {
        const long r = row0 + lane;
        m[r] = out;
        const float xn = x[r] + out;
        x[r] = xn; p = xn * xn;
    }
    p = warp_sum(p);
    if (lane == 0) parts[tile] = p;
}

// plain y[r] = W x for r < rows (rows % 16 == 0), K = E, F8 (per-row F32 scale) or BF16: warp i of the grid runs the
// tiles i, i + Wt, i + 2 Wt, ... (IL) or the contiguous tiles [i T / Wt, (i + 1) T / Wt) of the T = rows / 16 tiles as
// one stream (Wt = gridDim.x * W warps).
// Rows bit-identical to wf8::k_mv_f8<E, 8, 1, 1, 2, SC_ROWF> / wf8::k_mv_bf16<E, 8, 1, 1, 3> (8 chains).
template <bool BF, int W, int D, int MINB, bool IL = false>
__global__ void __launch_bounds__(W * 32, MINB) k_mv_ws(WQ w, int rows, const float* __restrict__ xin, float* __restrict__ y) {
    constexpr int K = E, KU = BF ? K / 64 : K / 128;
    __shared__ uint4 fr[KU * ws::FR<BF>::PER_UNIT];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t4 = lane & 3;
    const long T = rows / 16, Wt = (long) gridDim.x * W, wi = (long) blockIdx.x * W + warp;
    const int t0 = IL ? (int) wi : (int) (wi * T / Wt), ts = IL ? (int) Wt : 1;
    const int nt = IL ? (int) ((T - wi + Wt - 1) / Wt) : (int) ((wi + 1) * T / Wt) - t0;
    const uint8_t* q = (const uint8_t*) w.p[0];
    const float* sc = (const float*) w.p[1];
    auto frag = [&](int) { return fr + ws::FR<BF>::lane_off(gq, t4); };
    auto pre = [&] { ws::frag_build<BF, KU>(xin, fr, threadIdx.x, W * 32); __syncthreads(); };
    auto fin = [&](int t, float s0, float s1) {
        if (t4 == 0) {
            const long r = (long) (t0 + t * ts) * 16 + gq;
            if constexpr (BF) { y[r] = s0; y[r + 8] = s1; }
            else { y[r] = __fmul_rn(s0, __fmul_rn(sc[r], 256.f)); y[r + 8] = __fmul_rn(s1, __fmul_rn(sc[r + 8], 256.f)); }
        }
    };
    if (nt > 0) {
        ws::stream<BF, K, 8, D>(nt, [&](int t) { return q + ((long) (t0 + t * ts) * 16 + gq) * (BF ? 2L * K : (long) K) + 16 * t4; }, frag, pre, fin);
    } else pre();
}

// Kernels in use (ornpf f8bench, synthetic banks of the real shapes, exclusive; all bit-identical to the block kernels):
//   gate/up  k_ffn_gu_ws<6,2,1,3>  110.6 us (k_ffn_gu_f8t<8,2,1> 153.8)   96 registers, 3 blocks of 6 warps per SM
//   down     k_ffn_dn_ws<8,1,1>     58.8 us (k_ffn_dn_f8<4> 70.6)         106 registers, 1 block of 8 warps per SM
//   out F8   k_out_ws<F8,4,4,2>     51.4 us (k_out_w 58.2)                158 registers, 2 blocks of 4 warps per SM
//   out BF16 k_out_ws<BF16,8,8,1>  101.0 us (k_out_w 113.8)               210 registers, 1 block of 8 warps per SM
// f8_ws() = false (ORN_F8_BLOCK=1, orn --f8-block) selects the block kernels (A/B and regression).
inline bool& f8_ws() { static bool v = getenv("ORN_F8_BLOCK") == nullptr; return v; }
inline void launch_out_f8(const WQ& w, const float* xin, float* m, float* x, float* parts, cudaStream_t st) {
    const bool bf = w.fmt == F_BF16;
    if (f8_ws()) {
        if (bf) k_out_ws<true, 8, 8, 1><<<E / 16 / 8, 8 * 32, 0, st>>>(w, xin, m, x, parts);
        else k_out_ws<false, 4, 4, 2><<<E / 16 / 4, 4 * 32, 0, st>>>(w, xin, m, x, parts);
    } else {
        if (bf) k_out_w<GDN_VD, NW_OUT, false><<<OUTW_BLOCKS, NW_OUT * 32, 0, st>>>(w, xin, m, x, parts);
        else k_out_w<GDN_VD, NW_OUT, true><<<OUTW_BLOCKS, NW_OUT * 32, 0, st>>>(w, xin, m, x, parts);
    }
}
inline void launch_gu_f8(const WQ& g, const WQ& u, const WQ& gs, const WQ& us, const float* xin, const int* ids, float* actDf, cudaStream_t st) {
    if (f8_ws()) k_ffn_gu_ws<6, 2, 1, 3><<<GU_JOBS / 6, 6 * 32, 0, st>>>(g, u, gs, us, xin, ids, actDf);
    else k_ffn_gu_f8t<NW_GU, 2, 1><<<dim3(FF / 32, NSLOT), NW_GU * 32, 0, st>>>(g, u, gs, us, xin, ids, actDf);
}
// down in slot order (the slots-in-parallel variant stays behind ffn_serial() = false)
inline void launch_dn_f8(const WQ& d, const WQ& ds, const float* actDf, const int* ids, const float* wts, float* m, float* x, float* parts,
                         cudaStream_t st) {
    if (f8_ws()) k_ffn_dn_ws<8, 1, 1><<<E / 16 / 8, 8 * 32, 0, st>>>(d, ds, actDf, ids, wts, m, x, parts);
    else k_ffn_dn_f8<NW_DN><<<E / 16, NW_DN * 32, 0, st>>>(d, ds, actDf, ids, wts, m, x, parts);
}

// y[0 .. w.rows) = W xin, F8 (per-row F32 scales) or BF16, K = E
inline void mv_e(const WQ& w, const float* xin, float* y, cudaStream_t st) {
    if (w.fmt == F_F8) wf8::k_mv_f8<E, NW_PROJ, 1, 1, F8_SPLIT, wf8::SC_ROWF><<<w.rows / 16, NW_PROJ * 32, 0, st>>>(f8w(w), xin, E, y, 0);
    else wf8::k_mv_bf16<E, NW_PROJ, 1, 1, BF_SPLIT><<<w.rows / 16, NW_PROJ * 32, 0, st>>>(bfw(w), xin, E, y, 0);
}

}  // namespace dec
}  // namespace orn
