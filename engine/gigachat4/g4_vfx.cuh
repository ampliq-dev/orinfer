// g4_vfx.cuh — verify-row kernels of the FP8 file whose cost matters (MoE gate/up and down, projections, output
// projection), plus the expert union shared with the 4-bit path. Included by g4_verify.cuh and by vfxbench.cu
// (synthetic banks, no model: bitwise check against the decode kernels and time per width).
//
// Same arithmetic as the decode kernels of g4_fx.cuh (k_ffn_gu_moe, k_ffn_dn_slots, k_ffn_dn_sum, k_proj_fx, k_out_f8):
// the same block functions with NT tokens per weight load (fp8.cuh: a token's result does not depend on NT), the same
// epilogue expressions. What differs is only the schedule:
//   - NT is a template parameter and the routed format is fixed at compile time (the runtime NT / format dispatch of
//     the first version cost 135-168 registers and one resident block per SM: 1.49x a plain step at one row);
//   - widths above 4 run as several launches of <= 4 tokens (t0 = first token of the launch), each over the union of
//     its own rows' experts (U + t0 / 4; entry indices are per chunk);
//   - MoE: every distinct expert of the call (union entry ue) is computed for all tokens of the launch; gate/up writes
//     row t's activation of entry ue at actE[t][ue][FF] (also for pairs the row did not choose: dropped later), so
//     the down reads it with a plain stride (no gather) and writes outS[t][ue][E]; the sum walks each row's slots in
//     decode order through ent[t][slot].
#pragma once
#include <type_traits>

namespace g4 {
constexpr int VR_MAX = 8;                         // rows per verify call (MLA_RMAX; GDN stash R_max)
constexpr int VU_MAX = TOPK * VR_MAX + 1;         // distinct experts of one call + the shared expert (entry 0)

namespace vk {
using namespace dec;

// union of the experts of R rows: entry 0 = the shared expert (slot TOPK in every row), entries 1.. = distinct routed
// experts in increasing id order; slot[u][r] = slot of entry u in row r, or -1; ent[r][s] = entry of slot s of row r
struct Uni { int nu; int exp[VU_MAX]; signed char slot[VU_MAX][VR_MAX]; unsigned char ent[VR_MAX][NSLOT]; };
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
    for (int r = 0; r < VR_MAX; ++r) { U->slot[0][r] = r < R ? TOPK : -1; U->ent[r][TOPK] = 0; }
    for (int j = 0; j < n; ++j) {
        U->exp[j + 1] = ex[j];
        for (int r = 0; r < VR_MAX; ++r) {
            int s = -1;
            if (r < R) for (int k = 0; k < TOPK; ++k) if (ids[r * ldi + k] == ex[j]) s = k;
            U->slot[j + 1][r] = (signed char) s;
            if (s >= 0) U->ent[r][s] = (unsigned char) (j + 1);
        }
    }
}

// BF16 block for 3-4 tokens with one weight load: SPLIT 3 holds two tokens per mma, so every weight fragment feeds
// two mma groups (group q: tokens 2q, 2q+1, laid out exactly as wf8::mv_block_bf16<.., NT = 2 or 1, 3>), each with
// its own accumulators and its own region of red (2 x red_floats<NW, RT>), reduced in the same order: every token's
// result is bit-identical to the one- and two-token block.
template <int K, int NW, int RT, int NT>
__device__ __forceinline__ void mv_block_bf16_x2(const wf8::BFW* wt, const long* row0, const float* X, long ldx, float* red, float* out) {
    static_assert(K % 64 == 0 && NT >= 3 && NT <= 4, "BF16 x2 block: K % 64, NT 3..4");
    constexpr int SPLIT = 3;
    constexpr int KU = K / 64;
    constexpr int KUW = (KU + NW - 1) / NW;
    constexpr int PD = KUW < (4 / RT) ? KUW : (4 / RT);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int part = g % SPLIT;
    const float* xt[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int nq = q == 0 ? 2 : NT - 2;
        xt[q] = X + (long) (2 * q + min(g / SPLIT, nq - 1)) * ldx + 8 * t4;
    }
    float acc[2][RT][4];
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int i = 0; i < RT; ++i) acc[q][i][0] = acc[q][i][1] = acc[q][i][2] = acc[q][i][3] = 0.f;

    for (int u0 = 0; u0 < KUW; u0 += PD) {
        int4 wr[PD][RT][2][2];
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (u0 + i < KUW && ku < KU) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int rr = 0; rr < 2; ++rr)
                            wr[i][rt][h][rr] = wf8::ld_stream(wt[rt].w + (row0[rt] + g + 8 * rr) * K + ku * 64 + h * 32 + 8 * t4);
            }
        }
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (!(u0 + i < KUW && ku < KU)) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float4* xp = reinterpret_cast<const float4*>(xt[q] + ku * 64 + h * 32);
                    const float4 f0 = xp[0], f1 = xp[1];
                    const unsigned b00 = wf8::split_b2(f0.x, f0.y, part), b01 = wf8::split_b2(f0.z, f0.w, part);
                    const unsigned b10 = wf8::split_b2(f1.x, f1.y, part), b11 = wf8::split_b2(f1.z, f1.w, part);
#pragma unroll
                    for (int rt = 0; rt < RT; ++rt) {
                        const int4 A = wr[i][rt][h][0], B = wr[i][rt][h][1];
                        wf8::mma_bf16(acc[q][rt], (unsigned) A.x, (unsigned) B.x, (unsigned) A.y, (unsigned) B.y, b00, b01);
                        wf8::mma_bf16(acc[q][rt], (unsigned) A.z, (unsigned) B.z, (unsigned) A.w, (unsigned) B.w, b10, b11);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            float* rw = red + q * wf8::red_floats<NW, RT>() + ((warp * RT + rt) * 16) * 8;
            rw[g * 8 + 2 * t4] = acc[q][rt][0];
            rw[g * 8 + 2 * t4 + 1] = acc[q][rt][1];
            rw[(g + 8) * 8 + 2 * t4] = acc[q][rt][2];
            rw[(g + 8) * 8 + 2 * t4 + 1] = acc[q][rt][3];
        }
    __syncthreads();
    for (int o = threadIdx.x; o < RT * 16 * NT; o += NW * 32) {
        const int r = o / NT, t = o % NT, q = t >> 1, tq = t & 1;
        float s = 0.f;
        for (int wi = 0; wi < NW; ++wi) {
            const float* p = red + q * wf8::red_floats<NW, RT>() + (wi * RT * 16 + r) * 8 + tq * SPLIT;
            float v = p[0];
            v = __fadd_rn(v, p[1]);
            v = __fadd_rn(v, p[2]);
            s = __fadd_rn(s, v);
        }
        out[o] = s;
    }
    __syncthreads();
}
// red floats a kernel needs for blocks of NT tokens (the BF16 x2 block uses two regions)
template <int NW, int RT, int NT> __host__ __device__ constexpr int red_nt() { return wf8::red_floats<NW, RT>() * (NT > 2 ? 2 : 1); }

// BF16 block for NT tokens (SPLIT 3): NT <= 2 the decode block, NT 3-4 the x2 block; red holds red_nt<NW, RT, NT>()
template <int K, int NW, int RT, int NT>
__device__ __forceinline__ void bf_nt(const wf8::BFW* wt, const long* r0, const float* X, long ldx, float* red, float* out) {
    if constexpr (NT <= 2) wf8::mv_block_bf16<K, NW, RT, NT, 3>(wt, r0, X, ldx, red, out);
    else mv_block_bf16_x2<K, NW, RT, NT>(wt, r0, X, ldx, red, out);
}
template <int K, int NW, int RT, int NT>
__device__ __forceinline__ void f8_nt(const WQ* w, const long* r0, const float* X, long ldx, float* red, float* out) {
    wf8::F8W wt[RT];
#pragma unroll
    for (int i = 0; i < RT; ++i) wt[i] = f8w_d(w[i], K);
    wf8::mv_block_f8<K, NW, RT, NT, 2, wf8::SC_BLK>(wt, r0, X, ldx, red, out);
}

// MoE gate/up: block (16 rows of FF, union entry ue = blockIdx.y; entry 0 = BF16 shared, scheduled first);
// tokens t0 .. t0+NT-1 (x rows at x + t * E) -> actE[t * lde + ue * FF + ...]
template <int NT>
__global__ void __launch_bounds__(GU_NW_F * 32, 2) k_vgu(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ x, const Uni* U, int t0,
                                                        float* actE, int lde) {
    __shared__ __align__(16) float red[red_nt<GU_NW_F, 2, NT>()];
    __shared__ float out[32 * NT];
    const int ue = blockIdx.y;
    if (ue >= U->nu) return;
    const long r = (ue == 0 ? 0 : (long) U->exp[ue] * FF) + blockIdx.x * 16;
    const long r0[2] = {r, r};
    const float* X = x + (size_t) t0 * E;
    if (ue) {
        const WQ w2[2] = {g, u};
        f8_nt<E, GU_NW_F, 2, NT>(w2, r0, X, E, red, out);
    } else {
        const wf8::BFW wt[2] = {wf8::BFW{(const uint16_t*) gs.p[0]}, wf8::BFW{(const uint16_t*) us.p[0]}};
        bf_nt<E, GU_NW_F, 2, NT>(wt, r0, X, E, red, out);
    }
    if (threadIdx.x < 16 * NT) {
        const int t = threadIdx.x / 16, j = threadIdx.x % 16;
        const float gg = fminf(out[j * NT + t], SWIGLU_LIM);
        const float uu = fminf(fmaxf(out[(16 + j) * NT + t], -SWIGLU_LIM), SWIGLU_LIM);
        actE[(size_t) (t0 + t) * lde + (size_t) ue * FF + blockIdx.x * 16 + j] = silu(gg) * uu;
    }
}
// MoE down: block (16 rows of E, entry ue) -> outS[t * lds + ue * E + ...]
template <int NT>
__global__ void __launch_bounds__(DN_NW_F * 32) k_vdn(WQ d, WQ ds, const float* __restrict__ actE, int lde, const Uni* U, int t0,
                                                      float* __restrict__ outS, int lds) {
    __shared__ __align__(16) float red[red_nt<DN_NW_F, 1, NT>()];
    __shared__ float out[16 * NT];
    const int ue = blockIdx.y;
    if (ue >= U->nu) return;
    const int row0 = blockIdx.x * 16;
    const float* X = actE + (size_t) t0 * lde + (size_t) ue * FF;
    if (ue) {
        const long r0 = (long) U->exp[ue] * E + row0;
        f8_nt<FF, DN_NW_F, 1, NT>(&d, &r0, X, lde, red, out);
    } else {
        const long r0 = row0;
        const wf8::BFW wt{(const uint16_t*) ds.p[0]};
        bf_nt<FF, DN_NW_F, 1, NT>(&wt, &r0, X, lde, red, out);
    }
    if (threadIdx.x < 16 * NT) {
        const int t = threadIdx.x / 16, j = threadIdx.x % 16;
        outS[(size_t) (t0 + t) * lds + (size_t) ue * E + row0 + j] = out[j * NT + t];
    }
}
// row r = blockIdx.y: slot-order weighted sum (k_ffn_dn_sum) into m[r][E] and the partials of g; U[c] = union of
// the launch chunk c (rows 4c .. 4c+3)
__global__ void __launch_bounds__(32) k_vdn_sum(const float* __restrict__ outS, int lds, const Uni* U, const float* wts, float* __restrict__ m,
                                                GNW g, float* parts, int pstr) {
    __shared__ float acc_s[16];
    const int r = blockIdx.y;
    const int row0 = blockIdx.x * 16;
    if (threadIdx.x < 16) {
        float acc = 0.f;
        for (int sl = 0; sl < NSLOT; ++sl)
            acc = __fmaf_rn(sl == TOPK ? 1.f : wts[r * TOPK + sl], outS[(size_t) r * lds + (size_t) U[r >> 2].ent[r & 3][sl] * E + row0 + threadIdx.x], acc);
        m[(size_t) r * E + row0 + threadIdx.x] = acc;
        acc_s[threadIdx.x] = acc;
    }
    __syncthreads();
    rows_parts(acc_s, row0, 16, g, parts + (size_t) r * pstr + blockIdx.x * NP);
}

// concatenated projection (k_proj_fx) for tokens t0 .. t0+NT-1; segment format at run time (FP8 or BF16)
struct SegXV {
    int nseg; int blk0[MAX_SEG + 1]; int row0[MAX_SEG]; WQ w[MAX_SEG];
    const float* x; float* y; int ldy; int t0;
};
template <int NT>
__global__ void __launch_bounds__(PJ_NW * 32) k_vproj(SegXV P) {
    __shared__ __align__(16) float red[red_nt<PJ_NW, 1, NT>()];
    __shared__ float out[16 * NT];
    int s = 0;
    while (s + 1 < P.nseg && (int) blockIdx.x >= P.blk0[s + 1]) ++s;
    const WQ& w = P.w[s];
    const long row = (long) (blockIdx.x - P.blk0[s]) * 16;
    const float* X = P.x + (size_t) P.t0 * E;
    if (w.fmt == F_F8) f8_nt<E, PJ_NW, 1, NT>(&w, &row, X, E, red, out);
    else { const wf8::BFW wt{(const uint16_t*) w.p[0]}; bf_nt<E, PJ_NW, 1, NT>(&wt, &row, X, E, red, out); }
    if (threadIdx.x < 16 * NT) {
        const int t = threadIdx.x % NT, j = threadIdx.x / NT;
        P.y[(size_t) (P.t0 + t) * P.ldy + P.row0[s] + row + j] = out[j * NT + t];
    }
}

// output projection (k_out_f8: FP8 or BF16 at run time) for tokens t0 .. t0+NT-1, partials per row (stride pstr)
template <int NT>
__global__ void __launch_bounds__(OUT_NW_F * 32) k_vout(WQ w, const float* __restrict__ x, float* __restrict__ y, GNW g, float* parts, int pstr, int t0) {
    __shared__ __align__(16) float red[red_nt<OUT_NW_F, 1, NT>()];
    __shared__ float out[16 * NT];
    __shared__ float o1[NT][16];
    const int row0 = blockIdx.x * 16;
    const long r0 = row0;
    const float* X = x + (size_t) t0 * GDN_VD;
    if (w.fmt == F_F8) f8_nt<GDN_VD, OUT_NW_F, 1, NT>(&w, &r0, X, GDN_VD, red, out);
    else { const wf8::BFW wt{(const uint16_t*) w.p[0]}; bf_nt<GDN_VD, OUT_NW_F, 1, NT>(&wt, &r0, X, GDN_VD, red, out); }
    if (threadIdx.x < 16 * NT) {
        const int t = threadIdx.x / 16, j = threadIdx.x % 16;
        o1[t][j] = out[j * NT + t];
        y[(size_t) (t0 + t) * E + row0 + j] = o1[t][j];
    }
    __syncthreads();
#pragma unroll 1
    for (int t = 0; t < NT; ++t) rows_parts(o1[t], row0, 16, g, parts + (size_t) (t0 + t) * pstr + blockIdx.x * NP);
}

// BF16 head (k_head_bf: softcap) for tokens t0 .. t0+NT-1, one weight load for up to 4 tokens
template <int NT>
__global__ void __launch_bounds__(HD_NW_F * 32) k_vhead(const uint16_t* __restrict__ W, const float* __restrict__ x, int t0, float* __restrict__ y) {
    __shared__ __align__(16) float red[red_nt<HD_NW_F, 1, NT>()];
    __shared__ float out[16 * NT];
    const long row0 = (long) blockIdx.x * 16;
    const wf8::BFW wt{W};
    bf_nt<E, HD_NW_F, 1, NT>(&wt, &row0, x + (size_t) t0 * E, E, red, out);
    if (threadIdx.x < 16 * NT) {
        const int t = threadIdx.x / 16, j = threadIdx.x % 16;
        y[(size_t) (t0 + t) * VOCAB + row0 + j] = SOFTCAP * tanhf(out[j * NT + t] / SOFTCAP);
    }
}

// host: launch fn(integral_constant<NT>, t0) for the chunks of <= 4 tokens of width R
template <class Fn> inline void by_chunks(int R, Fn&& fn) {
    for (int t0 = 0; t0 < R; t0 += 4) {
        const int n = std::min(4, R - t0);
        if (n == 1) fn(std::integral_constant<int, 1>(), t0);
        else if (n == 2) fn(std::integral_constant<int, 2>(), t0);
        else if (n == 3) fn(std::integral_constant<int, 3>(), t0);
        else fn(std::integral_constant<int, 4>(), t0);
    }
}
}  // namespace vk
}  // namespace g4
