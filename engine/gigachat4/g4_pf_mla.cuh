// g4_pf_mla.cuh — GigaChat4 sparse MLA over a chunk of T consecutive tokens (prefill), sm_87.
//
// Per chunk and MLA layer (positions pos0 .. pos0 + T - 1; every kernel reads pos0 from device memory):
//   1 k_pf_mla_glue1  per token: q_a GatedNorm x alpha_q -> f16 row (input of the q_b | iq_b GEMM); kv GatedNorm x
//                     alpha_kv -> latent cache c (f16); k_rope -> cache; indexer key -> ik cache; iw; rope cos/sin.
//                     The arithmetic is the decode block's (mla.cuh gn_block / rope_cs and the same expressions);
//                     only the q latent leaves as f16 instead of q8_1.
//   2 GEMM            q_b | iq_b (qb_cat, 14336 x 1536 Q4_K) on the tensor cores (g4_pf_gemm.cuh) -> f32 [T][14336]
//   3 k_mla_glue2     the decode kernel itself (mla.cuh), one grid row per token: q_abs = k_b[h] q_nope (f32),
//                     rope of q_rope / iq, f16 query rows [q_abs | q_rope] (scale folded in) and f16 iq
//   4 selection       only for rows with more than 2048 positions: the decode kernels k_idx_scan, k_topk_a/b/c,
//                     run over groups of up to MLA_PF_G rows (each row's scores, threshold and list are those of
//                     the one-row decode call for the same query and caches: bit-identical by construction)
//   5 k_pf_attn       one block per query token, all 32 heads, every attended position: the decode attention's
//                     tile loop (mla.cuh k_mla_attn: 32-key tiles, QK over 576 dims in 4 fixed-order accumulators,
//                     f32 online softmax, P rounded to f16, PV on mma) over the whole key list instead of a
//                     128-entry split; keys are positions 0..p (rows with p < 2048) or the row's selection list.
//                     Output: the normalized latent o_h / l_h (f32, [T][32][512]).
//   6 k_pf_mla_out    v_b[h] (Q4_K dequantized exactly, f32 activation; mla.cuh k_mla_out's arithmetic) x
//                     sigmoid(gate) -> f16 row for the attention output GEMM (+ optional f32)
// Every row's result depends only on its own query, its own key list and the caches, never on which chunk or
// which other rows it was computed with.
#pragma once
#include "mla.cuh"
#include "g4_pf_gemm.cuh"

namespace g4 {
namespace pfm {

using mla::cp16;
using mla::cp_commit;
using mla::cp_wait;
using mla::ldsm_x4;
using mla::ldsm_x4_t;
using mla::mma16816;

// ------------------------------------------------------------------------------------------ 1: glue1
struct G1C {
    const int* pos; const float* proj; int ldp; GNW qn, kvn; const float* ik_norm; const double* freq; int rope_mode; float theta_scale;
    half* kv; half* ik; int max_ctx;
    half* qa;       // [T][1536]
    float* iw;      // [T][64]
    float* rope;    // [T][64]
};
__global__ void __launch_bounds__(mla::G1_T) k_pf_mla_glue1(G1C p) {
    using namespace mla;
    __shared__ float sh[MLA_QR + 16 + 8 + 256];
    const int r = blockIdx.y, b = blockIdx.x, tid = threadIdx.x;
    const int pos = *p.pos + r;
    const float* x = p.proj + (size_t) r * p.ldp;
    const bool wr = pos < p.max_ctx;
    if (b < G1_QB) {
        const float v = gn_block<MLA_QR>(x + MLA_P_QA, p.qn, b * 128, (float) MLA_ALPHA_Q, sh);
        if (tid < 128) p.qa[(size_t) r * MLA_QR + b * 128 + tid] = __float2half_rn(v);
        return;
    }
    if (b < G1_QB + G1_KB) {
        const int e0 = (b - G1_QB) * 128;
        const float v = gn_block<MLA_KVR>(x + MLA_P_KVA, p.kvn, e0, (float) MLA_ALPHA_KV, sh);
        if (tid < 128 && wr) p.kv[(size_t) pos * MLA_KV + e0 + tid] = __float2half_rn(v);
        return;
    }
    float* cs = sh;  // [32][2]
    if (tid < 32) {
        float cn, sn;
        rope_cs(p.rope_mode, pos, tid, p.freq, p.theta_scale, cn, sn);
        cs[2 * tid] = cn; cs[2 * tid + 1] = sn;
        p.rope[(size_t) r * 64 + 2 * tid] = cn;
        p.rope[(size_t) r * 64 + 2 * tid + 1] = sn;
    }
    __syncthreads();
    if (tid < 32) {  // k_rope: interleaved pairs (2i, 2i+1)
        const float a = x[MLA_P_KVA + MLA_KVR + 2 * tid], bb = x[MLA_P_KVA + MLA_KVR + 2 * tid + 1];
        const float c = cs[2 * tid], s = cs[2 * tid + 1];
        if (wr) {
            p.kv[(size_t) pos * MLA_KV + MLA_KVR + 2 * tid] = __float2half_rn(a * c - bb * s);
            p.kv[(size_t) pos * MLA_KV + MLA_KVR + 2 * tid + 1] = __float2half_rn(a * s + bb * c);
        }
    }
    if (tid < IDX_H) p.iw[(size_t) r * IDX_H + tid] = x[MLA_P_IW + tid] * (float) IDX_WSCALE;
    float* ys = sh + 64;
    float v = tid < IDX_D ? x[MLA_P_IK + tid] : 0.f;
    const float ss = bsum<G1_T>(v * v, sh + 64 + 128);
    const float rs = rsqrtf(ss / (float) IDX_D + EPS);
    if (tid < IDX_D) ys[tid] = v * rs * p.ik_norm[tid];
    __syncthreads();
    if (tid < IDX_D && wr) {
        float o;
        if (tid < 32) o = ys[tid] * cs[2 * tid] - ys[tid + 32] * cs[2 * tid + 1];
        else if (tid < 64) o = ys[tid] * cs[2 * (tid - 32)] + ys[tid - 32] * cs[2 * (tid - 32) + 1];
        else o = ys[tid];
        p.ik[(size_t) pos * IDX_D + tid] = __float2half_rn(o);
    }
}

// ------------------------------------------------------------------------------------------ 5: attention
constexpr int AT_T = 256, AT_TILE = 32, AT_STAGES = 3, AT_LD = MLA_KV + 8, AT_LDP = AT_TILE + 8;
constexpr size_t AT_SMEM = (size_t) MLA_H * AT_LD * 2 + (size_t) AT_STAGES * AT_TILE * AT_LD * 2 + (size_t) MLA_H * (AT_TILE + 1) * 4 +
                           (size_t) MLA_H * AT_LDP * 2 + MLA_H * 4 + MLA_H * 4;
struct AtC {
    const int* pos;     // position of row 0
    const half* kv;     // latent cache [max_ctx][576]
    const half* Q;      // [T][32][576]
    const int* sel;     // [T][2048] ascending positions, -1 padded (read for rows with > 2048 positions only)
    int row0;           // first row of this launch
    float* lat;         // [T][32][512] normalized latent output
};
__global__ void __launch_bounds__(AT_T) k_pf_attn(AtC p) {
    extern __shared__ __align__(16) unsigned char smem[];
    half* Qs = reinterpret_cast<half*>(smem);                                   // [32][AT_LD]
    half* Ks = Qs + MLA_H * AT_LD;                                              // [STAGES][32][AT_LD]
    float* Ss = reinterpret_cast<float*>(Ks + AT_STAGES * AT_TILE * AT_LD);    // [32][33]
    half* Ps = reinterpret_cast<half*>(Ss + MLA_H * (AT_TILE + 1));            // [32][AT_LDP]
    float* corr = reinterpret_cast<float*>(Ps + MLA_H * AT_LDP);               // [32]
    float* lsh = corr + MLA_H;                                                  // [32]
    const int r = p.row0 + blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int pq = *p.pos + r;                       // query position
    const int n = min(pq + 1, IDX_TOPK);             // attended positions
    const int* sel = (pq + 1 > IDX_TOPK) ? p.sel + (size_t) r * IDX_TOPK : nullptr;
    const int ntl = sel ? (n + AT_TILE - 1) / AT_TILE : (pq / AT_TILE) + 1;
    auto key_of = [&](int e) -> int {                // list entry e -> position (-1 = none)
        if (sel) return sel[e];
        return e <= pq ? e : -1;
    };
    {   // Q -> smem (first cp.async group, together with tile 0)
        const half* Q = p.Q + (size_t) r * MLA_H * MLA_KV;
        for (int c = tid; c < MLA_H * (MLA_KV / 8); c += AT_T) {
            const int h = c / (MLA_KV / 8), ch = c % (MLA_KV / 8);
            cp16(Qs + h * AT_LD + ch * 8, Q + h * MLA_KV + ch * 8, 16);
        }
    }
    auto load = [&](int t, int stage) {
        half* dst = Ks + (size_t) stage * AT_TILE * AT_LD;
        for (int c = tid; c < AT_TILE * (MLA_KV / 8); c += AT_T) {
            const int row = c / (MLA_KV / 8), ch = c % (MLA_KV / 8);
            const int kp = key_of(t * AT_TILE + row);
            cp16(dst + row * AT_LD + ch * 8, p.kv + (size_t) (kp >= 0 ? kp : 0) * MLA_KV + ch * 8, kp >= 0 ? 16 : 0);
        }
    };
#pragma unroll
    for (int s = 0; s < AT_STAGES - 1; ++s) { if (s < ntl) load(s, s); cp_commit(); }
    float o[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int j = 0; j < 8; ++j) o[mt][j][0] = o[mt][j][1] = o[mt][j][2] = o[mt][j][3] = 0.f;
    float m_[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, l_[4] = {0.f, 0.f, 0.f, 0.f};
    const int qmt = warp & 1, qnt = warp >> 1;
    for (int t = 0; t < ntl; ++t) {
        if (t + AT_STAGES - 1 < ntl) load(t + AT_STAGES - 1, (t + AT_STAGES - 1) % AT_STAGES);
        cp_commit();
        cp_wait<AT_STAGES - 1>();
        __syncthreads();
        const half* Kt = Ks + (size_t) (t % AT_STAGES) * AT_TILE * AT_LD;
        {   // S = Q K^T: 16 heads x 8 keys per warp, K = 576 in 36 steps of 16 (fixed order)
            float d[4][4] = {};
#pragma unroll 3
            for (int k = 0; k < MLA_KV / 16; k += 4) {
#pragma unroll
                for (int kk = 0; kk < 4; kk += 2) {
                    unsigned a0[4], a1[4], bq[4];
                    ldsm_x4(a0, Qs + (qmt * 16 + (lane & 15)) * AT_LD + (k + kk) * 16 + (lane >> 4) * 8);
                    ldsm_x4(a1, Qs + (qmt * 16 + (lane & 15)) * AT_LD + (k + kk + 1) * 16 + (lane >> 4) * 8);
                    ldsm_x4(bq, Kt + (qnt * 8 + (lane & 7)) * AT_LD + (k + kk) * 16 + (lane >> 3) * 8);
                    mma16816(d[kk], a0, bq[0], bq[1]);
                    mma16816(d[kk + 1], a1, bq[2], bq[3]);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) d[0][e] = (d[0][e] + d[1][e]) + (d[2][e] + d[3][e]);
            const int h0 = qmt * 16 + gid, c0 = qnt * 8 + tig * 2;
            Ss[h0 * (AT_TILE + 1) + c0] = d[0][0]; Ss[h0 * (AT_TILE + 1) + c0 + 1] = d[0][1];
            Ss[(h0 + 8) * (AT_TILE + 1) + c0] = d[0][2]; Ss[(h0 + 8) * (AT_TILE + 1) + c0 + 1] = d[0][3];
        }
        __syncthreads();
        {   // online softmax, warp w: heads 4w .. 4w+3, lane = key of the tile
            const bool valid = key_of(t * AT_TILE + lane) >= 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int h = warp * 4 + j;
                const float s = valid ? Ss[h * (AT_TILE + 1) + lane] : -INFINITY;
                const float mx = mla::wmax(s);
                const float mn = fmaxf(m_[j], mx);
                const float cf = mn == -INFINITY ? 1.f : __expf(m_[j] - mn);
                const half ph = __float2half_rn(valid ? __expf(s - mn) : 0.f);
                Ps[h * AT_LDP + lane] = ph;
                l_[j] = l_[j] * cf + mla::wsum(__half2float(ph));
                m_[j] = mn;
                if (lane == 0) corr[h] = cf;
            }
        }
        __syncthreads();
        {   // O = O * corr + P V: warp w owns latent columns [64 w, 64 w + 64), both m-tiles
            float cr[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) { cr[mt][0] = corr[mt * 16 + gid]; cr[mt][1] = corr[mt * 16 + gid + 8]; }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o[mt][j][0] *= cr[mt][0]; o[mt][j][1] *= cr[mt][0];
                    o[mt][j][2] *= cr[mt][1]; o[mt][j][3] *= cr[mt][1];
                }
#pragma unroll
            for (int kk = 0; kk < AT_TILE / 16; ++kk) {
                unsigned pa[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) ldsm_x4(pa[mt], Ps + (mt * 16 + (lane & 15)) * AT_LDP + kk * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int dp = 0; dp < 4; ++dp) {
                    unsigned vb[4];
                    ldsm_x4_t(vb, Kt + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * AT_LD + warp * 64 + dp * 16 + (lane >> 4) * 8);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma16816(o[mt][2 * dp], pa[mt], vb[0], vb[1]);
                        mma16816(o[mt][2 * dp + 1], pa[mt], vb[2], vb[3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) lsh[warp * 4 + j] = 1.f / l_[j];
    }
    __syncthreads();
    float* lat = p.lat + (size_t) r * MLA_H * MLA_KVR;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int h = mt * 16 + gid;
        const float i0 = lsh[h], i1 = lsh[h + 8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = warp * 64 + j * 8 + tig * 2;
            *reinterpret_cast<float2*>(lat + (size_t) h * MLA_KVR + c) = make_float2(o[mt][j][0] * i0, o[mt][j][1] * i0);
            *reinterpret_cast<float2*>(lat + (size_t) (h + 8) * MLA_KVR + c) = make_float2(o[mt][j][2] * i1, o[mt][j][3] * i1);
        }
    }
}


// ------------------------------------------------------------------------------------------ 5b: attention, 2 queries
// Rows with at most 2048 positions (every earlier position attended): two consecutive query tokens per block share
// each 32-key tile (64 query rows = 2 tokens x 32 heads). The per-row arithmetic is k_pf_attn's exactly (same QK
// k-steps and accumulators, same softmax expressions, same PV order), so a row's result does not depend on whether
// it was computed here or by k_pf_attn. For the first token of a pair the last tile can lie wholly beyond its own
// position: all its scores are masked, the correction factor is exactly 1 and P is 0, which leaves m, l and O
// unchanged (an O element that is exactly -0 could turn into +0; values are unaffected).
constexpr int A2_STAGES = 2, A2_M = 2 * MLA_H;
constexpr size_t A2_SMEM = (size_t) A2_M * AT_LD * 2 + (size_t) A2_STAGES * AT_TILE * AT_LD * 2 + (size_t) A2_M * (AT_TILE + 1) * 4 +
                           (size_t) A2_M * AT_LDP * 2 + A2_M * 4 + A2_M * 4;
struct At2 { const int* pos; const half* kv; const half* Q; int nrows; float* lat; };
__global__ void __launch_bounds__(AT_T, 1) k_pf_attn2(At2 p) {
    extern __shared__ __align__(16) unsigned char smem[];
    half* Qs = reinterpret_cast<half*>(smem);                                   // [64][AT_LD]
    half* Ks = Qs + A2_M * AT_LD;                                               // [STAGES][32][AT_LD]
    float* Ss = reinterpret_cast<float*>(Ks + A2_STAGES * AT_TILE * AT_LD);    // [64][33]
    half* Ps = reinterpret_cast<half*>(Ss + A2_M * (AT_TILE + 1));             // [64][AT_LDP]
    float* corr = reinterpret_cast<float*>(Ps + A2_M * AT_LDP);                // [64]
    float* lsh = corr + A2_M;                                                   // [64]
    const int ra = 2 * blockIdx.x, nq = min(2, p.nrows - ra);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int pa = *p.pos + ra;                      // position of the first token; the second is pa + 1
    const int ntl = (pa + nq - 1) / AT_TILE + 1;
    {
        for (int c = tid; c < A2_M * (MLA_KV / 8); c += AT_T) {
            const int row = c / (MLA_KV / 8), ch = c % (MLA_KV / 8);
            const int tk = min(row >> 5, nq - 1);
            cp16(Qs + row * AT_LD + ch * 8, p.Q + ((size_t) (ra + tk) * MLA_H + (row & 31)) * MLA_KV + ch * 8, 16);
        }
    }
    const int plast = pa + nq - 1;
    auto load = [&](int t, int stage) {
        half* dst = Ks + (size_t) stage * AT_TILE * AT_LD;
        for (int c = tid; c < AT_TILE * (MLA_KV / 8); c += AT_T) {
            const int row = c / (MLA_KV / 8), ch = c % (MLA_KV / 8);
            const int kp = t * AT_TILE + row;
            cp16(dst + row * AT_LD + ch * 8, p.kv + (size_t) (kp <= plast ? kp : 0) * MLA_KV + ch * 8, kp <= plast ? 16 : 0);
        }
    };
#pragma unroll
    for (int s = 0; s < A2_STAGES - 1; ++s) { if (s < ntl) load(s, s); cp_commit(); }
    float o[4][8][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int j = 0; j < 8; ++j) o[mt][j][0] = o[mt][j][1] = o[mt][j][2] = o[mt][j][3] = 0.f;
    float m_[8], l_[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { m_[j] = -INFINITY; l_[j] = 0.f; }
    const int qmt = warp & 3, qnp = warp >> 2;       // QK: m-tile, pair of n8 tiles (keys 16 qnp .. +16)
    for (int t = 0; t < ntl; ++t) {
        if (t + A2_STAGES - 1 < ntl) load(t + A2_STAGES - 1, (t + A2_STAGES - 1) % A2_STAGES);
        cp_commit();
        cp_wait<A2_STAGES - 1>();
        __syncthreads();
        const half* Kt = Ks + (size_t) (t % A2_STAGES) * AT_TILE * AT_LD;
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) {   // S = Q K^T for n8 tile 2 qnp + nn, as k_pf_attn
            const int qnt = 2 * qnp + nn;
            float d[4][4] = {};
#pragma unroll 3
            for (int k = 0; k < MLA_KV / 16; k += 4) {
#pragma unroll
                for (int kk = 0; kk < 4; kk += 2) {
                    unsigned a0[4], a1[4], bq[4];
                    ldsm_x4(a0, Qs + (qmt * 16 + (lane & 15)) * AT_LD + (k + kk) * 16 + (lane >> 4) * 8);
                    ldsm_x4(a1, Qs + (qmt * 16 + (lane & 15)) * AT_LD + (k + kk + 1) * 16 + (lane >> 4) * 8);
                    ldsm_x4(bq, Kt + (qnt * 8 + (lane & 7)) * AT_LD + (k + kk) * 16 + (lane >> 3) * 8);
                    mma16816(d[kk], a0, bq[0], bq[1]);
                    mma16816(d[kk + 1], a1, bq[2], bq[3]);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) d[0][e] = (d[0][e] + d[1][e]) + (d[2][e] + d[3][e]);
            const int h0 = qmt * 16 + gid, c0 = qnt * 8 + tig * 2;
            Ss[h0 * (AT_TILE + 1) + c0] = d[0][0]; Ss[h0 * (AT_TILE + 1) + c0 + 1] = d[0][1];
            Ss[(h0 + 8) * (AT_TILE + 1) + c0] = d[0][2]; Ss[(h0 + 8) * (AT_TILE + 1) + c0 + 1] = d[0][3];
        }
        __syncthreads();
        {   // online softmax, warp w: rows 8w .. 8w+7, lane = key of the tile
            const int key = t * AT_TILE + lane;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h = warp * 8 + j;
                const bool valid = key <= pa + (h >> 5);
                const float s = valid ? Ss[h * (AT_TILE + 1) + lane] : -INFINITY;
                const float mx = mla::wmax(s);
                const float mn = fmaxf(m_[j], mx);
                const float cf = mn == -INFINITY ? 1.f : __expf(m_[j] - mn);
                const half ph = __float2half_rn(valid ? __expf(s - mn) : 0.f);
                Ps[h * AT_LDP + lane] = ph;
                l_[j] = l_[j] * cf + mla::wsum(__half2float(ph));
                m_[j] = mn;
                if (lane == 0) corr[h] = cf;
            }
        }
        __syncthreads();
        {   // O = O * corr + P V: warp w owns latent columns [64 w, 64 w + 64), all 4 m-tiles
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const float c0 = corr[mt * 16 + gid], c1 = corr[mt * 16 + gid + 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[mt][j][0] *= c0; o[mt][j][1] *= c0; o[mt][j][2] *= c1; o[mt][j][3] *= c1; }
            }
#pragma unroll
            for (int kk = 0; kk < AT_TILE / 16; ++kk) {
                unsigned pa_[4][4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) ldsm_x4(pa_[mt], Ps + (mt * 16 + (lane & 15)) * AT_LDP + kk * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int dp = 0; dp < 4; ++dp) {
                    unsigned vb[4];
                    ldsm_x4_t(vb, Kt + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * AT_LD + warp * 64 + dp * 16 + (lane >> 4) * 8);
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        mma16816(o[mt][2 * dp], pa_[mt], vb[0], vb[1]);
                        mma16816(o[mt][2 * dp + 1], pa_[mt], vb[2], vb[3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) lsh[warp * 8 + j] = 1.f / l_[j];
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int tk = mt >> 1;
        if (tk >= nq) continue;
        float* lat = p.lat + (size_t) (ra + tk) * MLA_H * MLA_KVR;
        const int h = (mt & 1) * 16 + gid, row = mt * 16 + gid;
        const float i0 = lsh[row], i1 = lsh[row + 8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = warp * 64 + j * 8 + tig * 2;
            *reinterpret_cast<float2*>(lat + (size_t) h * MLA_KVR + c) = make_float2(o[mt][j][0] * i0, o[mt][j][1] * i0);
            *reinterpret_cast<float2*>(lat + (size_t) (h + 8) * MLA_KVR + c) = make_float2(o[mt][j][2] * i1, o[mt][j][3] * i1);
        }
    }
}

// ------------------------------------------------------------------------------------------ 6: v_b + gate
struct OutC { const float* proj; int ldp; const uint8_t* vb_qs; const uint8_t* vb_meta; const float* lat; half* out_h; float* out_f32; };
// block (h, token): 128 rows of v_b[h] against the token's latent of head h (mla.cuh k_mla_out, OUT_Q = 1, without
// the split merge), x sigmoid(gate)
__global__ void __launch_bounds__(256) k_pf_mla_out(OutC p) {
    using mla::bytef;
    constexpr int OUT_ROWS = MLA_DV, OUT_IT = OUT_ROWS / 16;
    const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float lat[MLA_KVR + MLA_KVR / 16];
    __shared__ float gsum[MLA_KVR / 16];
    __shared__ float ov[OUT_ROWS];
    const int half_ = lane >> 4, kc = lane & 15;
    const int sb = kc >> 3, gq = (kc & 7) >> 1, hq = kc & 1;
    int4 q[OUT_IT], mt[OUT_IT];
#pragma unroll
    for (int it = 0; it < OUT_IT; ++it) {
        const long row = (long) h * MLA_DV + warp * (2 * OUT_IT) + it * 2 + half_;
        q[it] = __ldg(reinterpret_cast<const int4*>(p.vb_qs + row * (MLA_KVR / 2)) + kc);
        mt[it] = __ldg(reinterpret_cast<const int4*>(p.vb_meta + row * 2 * 16) + sb);
    }
    const float* L = p.lat + ((size_t) r * MLA_H + h) * MLA_KVR;
#pragma unroll
    for (int cc = 0; cc < MLA_KVR / 256; ++cc) {
        const int c = tid + 256 * cc;
        lat[c + c / 16] = L[c];
    }
    __syncthreads();
    if (tid < MLA_KVR / 16) {
        float g = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) g += lat[tid * 17 + j];
        gsum[tid] = g;
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < OUT_IT; ++it) {
        const int dl_ = warp * (2 * OUT_IT) + it * 2 + half_;
        const unsigned A = (unsigned) mt[it].y, B = (unsigned) mt[it].z, C = (unsigned) mt[it].w;
        auto byte = [](unsigned w, int i) { return (w >> (8 * i)) & 0xFFu; };
        auto sm = [&](int j, int& d, int& m) {
            const unsigned qj = j < 4 ? byte(A, j) : byte(B, j - 4);
            const unsigned qj4 = j < 4 ? byte(B, j) : byte(C, j - 4);
            const unsigned qjm4 = j < 4 ? 0u : byte(A, j - 4);
            if (j < 4) { d = (int) (qj & 63); m = (int) (qj4 & 63); }
            else { d = (int) ((qj4 & 0xF) | ((qjm4 >> 6) << 4)); m = (int) ((qj4 >> 4) | ((qj >> 6) << 4)); }
        };
        int sc0, m0, sc1, m1;
        sm(2 * gq, sc0, m0);
        sm(2 * gq + 1, sc1, m1);
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&mt[it].x));
        const float dl = dm.x * (float) sc0, ml = dm.y * (float) m0, dh = dm.x * (float) sc1, mh = dm.y * (float) m1;
        const int base = sb * 256 + gq * 64 + hq * 16;
        const float* xl = lat + base + base / 16;
        const float* xh = lat + (base + 32) + (base + 32) / 16;
        const uint32_t w[4] = {(uint32_t) q[it].x, (uint32_t) q[it].y, (uint32_t) q[it].z, (uint32_t) q[it].w};
        float sl = 0.f, sh_ = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = w[i] & 0x0F0F0F0Fu, hi = (w[i] >> 4) & 0x0F0F0F0Fu;
            sl = fmaf(bytef<0>(lo, 0.f), xl[4 * i + 0], sl); sl = fmaf(bytef<1>(lo, 0.f), xl[4 * i + 1], sl);
            sl = fmaf(bytef<2>(lo, 0.f), xl[4 * i + 2], sl); sl = fmaf(bytef<3>(lo, 0.f), xl[4 * i + 3], sl);
            sh_ = fmaf(bytef<0>(hi, 0.f), xh[4 * i + 0], sh_); sh_ = fmaf(bytef<1>(hi, 0.f), xh[4 * i + 1], sh_);
            sh_ = fmaf(bytef<2>(hi, 0.f), xh[4 * i + 2], sh_); sh_ = fmaf(bytef<3>(hi, 0.f), xh[4 * i + 3], sh_);
        }
        float acc = dl * sl - ml * gsum[base / 16];
        acc = fmaf(dh, sh_, acc) - mh * gsum[(base + 32) / 16];
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (kc == 0) ov[dl_] = acc;
    }
    __syncthreads();
    if (tid < OUT_ROWS) {
        const int d = h * MLA_DV + tid;
        const float g = p.proj[(size_t) r * p.ldp + MLA_P_GATE + d];
        const float v = ov[tid] / (1.f + expf(-g));
        if (p.out_f32) p.out_f32[(size_t) r * (MLA_H * MLA_DV) + d] = v;
        p.out_h[(size_t) r * (MLA_H * MLA_DV) + d] = __float2half_rn(v);
    }
}

}  // namespace pfm
}  // namespace g4
