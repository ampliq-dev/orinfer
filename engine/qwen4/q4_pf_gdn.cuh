// q4_pf_gdn.cuh — Ornith-1.5 Gated DeltaNet over a chunk (prefill), sm_87.
//
// COPIED from engine/gigachat4/g4_pf_gdn.cuh (branch g4-decode c6c5821) with exactly the two changes gdn.cuh of this
// module has against GigaChat4's (orn gdn.cuh header): key head of value head h is h & 15, and the output gate is
// rms(o) * norm * SiLU(z) (expression copied from orn gdn.cuh's output stage). Every other expression is unchanged,
// so the chunk path's GDN block stays bit-identical to T decode steps (gdn_enqueue) on the same projection rows.
// Original header follows.
//
// g4_pf_gdn.cuh — GigaChat4 Gated DeltaNet over a chunk of T consecutive tokens (prefill), sm_87.
//
// The decode block's T-row scan (gdn.cuh gdn_enqueue_rows) builds each row's record (conv + SiLU, L2 norms, gates)
// inside the sequential loop. Here the work is split so that only the recurrence itself is sequential:
//   1 k_pf_gdn_rec   all rows in parallel (grid T/8 x 32 heads): the row records of gdn.cuh (q | k | v | beta | decay |
//                    k.q partials), written to global memory [T][32][ROWF] f32. Conv history comes from the chunk's
//                    own projection rows and, for its first three rows, from the conv ring.
//   2 k_pf_gdn_scan  32 blocks (one per value head): state in registers, gdn.cuh gdn_core() once per row in order,
//                    records prefetched with cp.async (double-buffered tiles of 16 rows); raw o rows [T][32][128] f32
//                    to global memory; the state is stored once at the end.
//   3 k_pf_gdn_out   all rows in parallel: per-head RMSNorm x ssm_norm x sigmoid(z) x 2 -> f16 row (+ f32).
//   4 gdn::k_gdn_ring (the decode block's kernel): ring rows of the last min(T, 4) positions.
// Bit-identity: the record arithmetic (phases a and b of gdn.cuh k_gdn) and the output arithmetic are copied
// expression for expression from gdn.cuh, with the same explicit round-to-nearest intrinsics, and the recurrence is
// gdn.cuh's own gdn_core(). Every value therefore equals what T calls of gdn_enqueue (or one gdn_enqueue_rows call)
// produce from the same projection rows: state, conv ring and f32 output (checked memcmp by g4pf gdn).
#pragma once
#include "gdn.cuh"

namespace qw {
namespace pfgdn {

using gdn::NT;
using gdn::ROWF;
using gdn::RQ; using gdn::RK; using gdn::RV; using gdn::RBETA; using gdn::RDEC; using gdn::RKQ;
constexpr int TILE = 8;

struct RecP {
    const float* proj; int stride; int T; const int* pos;
    const float* ring; GdnW w;
    float* rec;      // [T][32][ROWF]
};
struct RecSm {
    float rec[TILE][ROWF];
    float red[TILE][8];
    float xt[TILE][3 * GDN_D];
    float b[TILE], al[TILE];
};
// block (tile of 8 rows, value head h): phases a and b of gdn.cuh k_gdn for those rows
__global__ void __launch_bounds__(NT) k_pf_gdn_rec(RecP p) {
    __shared__ __align__(16) RecSm sm;
    const int h = blockIdx.y, kh = h & (GDN_NK - 1), tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int r0 = blockIdx.x * TILE, nr = min(TILE, p.T - r0);
    const int pos = *p.pos;
    const int part = tid >> 7, e = tid & 127;
    const int ch = part == 0 ? kh * GDN_D + e : part == 1 ? GDN_NK * GDN_D + kh * GDN_D + e : 2 * GDN_NK * GDN_D + h * GDN_D + e;
    float4 cw = make_float4(0.f, 0.f, 0.f, 0.f);
    float h1 = 0.f, h2 = 0.f, h3 = 0.f;
    if (tid < 3 * GDN_D) {
        cw = *reinterpret_cast<const float4*>(p.w.conv + ch * 4);
        // input at chunk row q (< r0): proj row q if q >= 0, else ring row of position pos + q (zero before 0)
        auto hist = [&](int q) -> float {
            if (q >= 0) return p.proj[(size_t) q * p.stride + ch];
            const int pp = pos + q;
            return pp >= 0 ? p.ring[(pp & 3) * GDN_QKV + ch] : 0.f;
        };
        h1 = hist(r0 - 1); h2 = hist(r0 - 2); h3 = hist(r0 - 3);
        for (int rr = 0; rr < nr; ++rr) sm.xt[rr][tid] = p.proj[(size_t) (r0 + rr) * p.stride + ch];
    } else if (tid - 3 * GDN_D < nr) {
        const int rr = tid - 3 * GDN_D;
        sm.b[rr] = p.proj[(size_t) (r0 + rr) * p.stride + GDN_P_BETA + h];
        sm.al[rr] = p.proj[(size_t) (r0 + rr) * p.stride + GDN_P_ALPHA + h];
    }
    const float dtb = p.w.dt_bias[h], aa = p.w.a[h];
    __syncthreads();
    // ---- phase a (gdn.cuh): conv + SiLU, q/k sums of squares, gates
    if (tid < 3 * GDN_D) {
        for (int rr = 0; rr < nr; ++rr) {
            const float x = sm.xt[rr][tid];
            float acc = __fmul_rn(cw.x, h3);
            acc = __fmaf_rn(cw.y, h2, acc);
            acc = __fmaf_rn(cw.z, h1, acc);
            acc = __fmaf_rn(cw.w, x, acc);
            h3 = h2; h2 = h1; h1 = x;
            const float y = __fdiv_rn(acc, __fadd_rn(1.f, expf(-acc)));
            sm.rec[rr][tid] = y;
            if (part < 2) {
                const float ss = gdn::wsum(__fmul_rn(y, y));
                if (l == 0) sm.red[rr][w] = ss;
            }
        }
    } else if (tid - 3 * GDN_D < nr) {
        const int rr = tid - 3 * GDN_D;
        const float b = sm.b[rr];
        const float al = __fadd_rn(sm.al[rr], dtb);
        const float sp = al > 20.f ? al : log1pf(expf(al));
        sm.rec[rr][RBETA] = gdn::sigm(b);
        sm.rec[rr][RDEC] = expf(__fmul_rn(aa, sp));
    }
    __syncthreads();
    // ---- phase b (gdn.cuh): L2 norms, k.q partials
    {
        const int g = tid >> 7, e2 = tid & 127, wg = (tid >> 5) & 3;
        for (int rr = g; rr < nr; rr += 4) {
            const float* rd = sm.red[rr];
            const float sq = __fadd_rn(__fadd_rn(rd[0], rd[1]), __fadd_rn(rd[2], rd[3]));
            const float sk = __fadd_rn(__fadd_rn(rd[4], rd[5]), __fadd_rn(rd[6], rd[7]));
            const float iq = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(sq, EPS)));
            const float ik = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(sk, EPS)));
            const float q = __fmul_rn(__fmul_rn(sm.rec[rr][RQ + e2], iq), gdn::INV_SQRT_D);
            const float k = __fmul_rn(sm.rec[rr][RK + e2], ik);
            sm.rec[rr][RQ + e2] = q;
            sm.rec[rr][RK + e2] = k;
            const float kq = gdn::wsum(__fmul_rn(k, q));
            if (l == 0) sm.rec[rr][RKQ + wg] = kq;
        }
    }
    __syncthreads();
    float4* dst = reinterpret_cast<float4*>(p.rec);
    for (int idx = tid; idx < nr * (ROWF / 4); idx += NT) {
        const int rr = idx / (ROWF / 4), q4 = idx % (ROWF / 4);
        dst[((size_t) (r0 + rr) * GDN_NV + h) * (ROWF / 4) + q4] = reinterpret_cast<const float4*>(sm.rec[rr])[q4];
    }
}

// ---- the sequential scan
struct ScanP { const float* rec; int T; float* S; float* o; };
constexpr int ST = 16;   // rows per staged record tile of the scan (dynamic smem, 2 tiles + o)
constexpr size_t SCAN_SMEM = (2 * ST * ROWF + ST * GDN_D) * 4;
__global__ void __launch_bounds__(NT, 2) k_pf_gdn_scan(ScanP p) {
    extern __shared__ __align__(16) float scan_sm[];
    float (*rec)[ST][ROWF] = reinterpret_cast<float (*)[ST][ROWF]>(scan_sm);          // [2][ST][ROWF]
    float (*o)[GDN_D] = reinterpret_cast<float (*)[GDN_D]>(scan_sm + 2 * ST * ROWF); // [ST][GDN_D]
    const int h = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int rg = l & 15, j0 = 4 * (2 * w + (l >> 4));
    float* Sh = p.S + (size_t) h * GDN_D * GDN_D;
    auto stage = [&](int r0, int buf) {
        const int nr = min(ST, p.T - r0);
        for (int idx = tid; idx < nr * (ROWF / 4); idx += NT) {
            const int rr = idx / (ROWF / 4), q4 = idx % (ROWF / 4);
            gdn::cp16(&rec[buf][rr][q4 * 4], p.rec + ((size_t) (r0 + rr) * GDN_NV + h) * ROWF + q4 * 4);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    float4 S[8];
    gdn::load_S(S, Sh, rg, j0);
    int buf = 0;
    for (int r0 = 0; r0 < p.T; r0 += ST) {
        const int nr = min(ST, p.T - r0);
        if (r0 + ST < p.T) { stage(r0 + ST, buf ^ 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        for (int rr = 0; rr < nr; ++rr) gdn::gdn_core(S, rec[buf][rr], rg, j0, o[rr]);
        __syncthreads();
        // raw o rows of this tile -> global [T][32][128]
        for (int idx = tid; idx < nr * (GDN_D / 4); idx += NT) {
            const int rr = idx / (GDN_D / 4), q4 = idx % (GDN_D / 4);
            reinterpret_cast<float4*>(p.o + ((size_t) (r0 + rr) * GDN_NV + h) * GDN_D)[q4] = reinterpret_cast<const float4*>(o[rr])[q4];
        }
        buf ^= 1;
        // the next iteration's first barrier orders these reads of o / rec[buf] before their next writes
    }
    gdn::store_S(S, Sh, rg, j0);
}

// ---- output stage (Ornith gate: x SiLU(z)): block (4 heads, row); warp w: head 4 blockIdx.x + w / 4, quarter ww = w & 3
struct OutP { const float* o; const float* proj; int stride; const float* norm; half* out_h; float* out_f32; };
__global__ void __launch_bounds__(512) k_pf_gdn_out(OutP p) {
    __shared__ float red3[4][4];
    const int r = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int hl = w >> 2, h = blockIdx.x * 4 + hl, ww = w & 3, j = 32 * ww + l;
    const float o = p.o[((size_t) r * GDN_NV + h) * GDN_D + j];
    const float z = p.proj[(size_t) r * p.stride + GDN_P_Z + h * GDN_D + j];
    const float ss = gdn::wsum(__fmul_rn(o, o));
    if (l == 0) red3[hl][ww] = ss;
    __syncthreads();
    const float* rd = red3[hl];
    const float s2 = __fadd_rn(__fadd_rn(rd[0], rd[1]), __fadd_rn(rd[2], rd[3]));
    const float rs = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fmul_rn(s2, 1.f / GDN_D), EPS)));
    const float y = __fmul_rn(__fmul_rn(__fmul_rn(o, rs), p.norm[j]), gdn::sigm(z));   // Qwen4: sigmoid(z) (Ornith: SiLU(z))
    if (p.out_f32) p.out_f32[(size_t) r * GDN_VD + h * GDN_D + j] = y;
    p.out_h[(size_t) r * GDN_VD + h * GDN_D + j] = __float2half_rn(y);
}

// T rows at positions *pos ..: S and the ring updated as T decode steps would; f16 (+ f32) output rows.
// rec: [T][32][ROWF] f32 scratch, o: [T][4096] f32 scratch.
inline void gdn_chunk(const GdnW& w, GdnState& st, const float* proj, int stride, int T, const int* pos, float* rec, float* o,
                      half* out_h, float* out_f32, cudaStream_t s) {
    RecP rp{proj, stride, T, pos, st.conv, w, rec};
    k_pf_gdn_rec<<<dim3((T + TILE - 1) / TILE, GDN_NV), NT, 0, s>>>(rp);
    ScanP sp{rec, T, st.S, o};
    static bool attr = false;
    if (!attr) { CK(cudaFuncSetAttribute(k_pf_gdn_scan, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) SCAN_SMEM)); attr = true; }
    k_pf_gdn_scan<<<GDN_NV, NT, SCAN_SMEM, s>>>(sp);
    OutP op{o, proj, stride, w.norm, out_h, out_f32};
    k_pf_gdn_out<<<dim3(GDN_NV / 4, T), 512, 0, s>>>(op);
    gdn::k_gdn_ring<<<GDN_QKV / 256, 256, 0, s>>>(proj, stride, T, pos, st.conv);
    CK(cudaGetLastError());
}

}  // namespace pfgdn
}  // namespace qw
