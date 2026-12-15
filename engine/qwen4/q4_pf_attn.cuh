// q4_pf_attn.cuh — Ornith-1.5 gated GQA attention over a chunk of T consecutive tokens (prefill), sm_87.
// Math as attn.cuh (docs/ornith-spec.md §6): q/k RMSNorm over 256 (weights 1 + w as stored), NEOX RoPE on dims 0..63
// with FP64 angles from the integer rope position, f16 K/V cache, softmax(q.k / 16) v over positions <= own, output
// x sigmoid(gate).
//
//   1 k_pf_att_pre  grid (T, 18) x 256: per row, the 16 query heads -> normed, roped, x 1/16 -> f16 Q rows; the 2 KV
//                   heads -> normed + roped k and the raw v -> f16 cache rows at the row's cache index. Arithmetic of
//                   attn.cuh k_att_pre (one row per block).
//   2 k_pf_attn     flash attention on the f16 tensor cores (mma.m16n8k16, f32 accumulate). Block = (16 query tokens,
//                   KV head j): its 128 mma rows are the 16 tokens x the 8 query heads of KV head j, so every K/V tile
//                   is read once for all 8 heads (the decode kernel v2 does the same per position). Warp w owns tokens
//                   2w, 2w+1 (row r < 8: token 2w, head r; r >= 8: token 2w+1, head r - 8). Key tiles of FK keys at
//                   absolute positions [j0, j0 + FK), j0 = 0, FK, 2 FK, ... (cp.async, double buffered); per tile
//                   S = Q K^T (Q fragments from shared memory), causal mask, online softmax (row max / sum over the 4
//                   lanes of a row), O += P V (P rounded to f16, V via ldmatrix.trans). Output O / l x sigmoid(gate)
//                   -> f16 rows (+ f32).
// Chunk-split independence by construction: a row's work is the same sequence of absolutely aligned key tiles from
// position 0 up to its own position, whatever chunk or query tile it belongs to. Tiles after its own position are
// skipped per warp or are exact no-ops for the row (all keys masked: max unchanged, correction factor 1 by
// construction, probabilities 0, keys beyond the chunk's last position zero-filled).
#pragma once
#include "q4_cfg.h"
#include "q4_kvq.cuh"

namespace qw {
namespace pfatt {

constexpr int PT = 256;                  // k_pf_att_pre threads (one per dim)
constexpr int BQ = 16;                   // query tokens per block
constexpr int FK = 32;                   // keys per tile
constexpr int AT = 256;                  // k_pf_attn threads (8 warps)
constexpr int LDQ = ATT_D + 8;           // smem row stride (halves): 528 B, ldmatrix conflict-free
constexpr int QROWS = BQ * ATT_G;        // 128
constexpr int TM_WORDS = (1048576 / FK + 31) / 32;   // QSA: needed-tile mask (tiles of FK keys up to 1,048,576 positions)
constexpr size_t AT_SMEM = (size_t) (QROWS * LDQ + 2 * 2 * FK * LDQ) * sizeof(half) + TM_WORDS * 4;   // Q + 2 x (K, V) + mask = 136,192 B

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- 1: q / k / v rows
struct PreP {
    AttW w; AttState st;
    const int* pos; const int* rpos;    // device: cache index / rope position of row 0
    const float* proj; int ldp; int T;
    half* Q;                            // [T][16][256]
};
__global__ void __launch_bounds__(PT) k_pf_att_pre(PreP p) {
    const int r = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const bool isq = b < ATT_H;
    const int j = b - ATT_H;
    const float* pr = p.proj + (size_t) r * p.ldp;
    const float raw = isq ? pr[ATT_P_Q + b * 2 * ATT_D + t] : pr[ATT_P_K + j * ATT_D + t];
    __shared__ float red[PT / 32];
    __shared__ float y[ATT_D];
    __shared__ float cs[ATT_ROT / 2][2];
    const float ss = wsum(__fmul_rn(raw, raw));
    if ((t & 31) == 0) red[t >> 5] = ss;
    const int4 rp = p.st.rpt[*p.pos + r];   // filled by the host for the chunk rows
    if (t < ATT_ROT / 2) {
        double a = (double) mrope_pos(rp, t) * p.w.inv_freq[t];
        a -= 6.283185307179586 * rint(a / 6.283185307179586);
        double s, c;
        sincos(a, &s, &c);
        cs[t][0] = (float) c; cs[t][1] = (float) s;
    }
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < PT / 32; ++k) tot = __fadd_rn(tot, red[k]);
    const float rs = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float) ATT_D), EPS));
    y[t] = __fmul_rn(__fmul_rn(raw, rs), isq ? p.w.q_norm[t] : p.w.k_norm[t]);
    __syncthreads();
    float v = y[t];
    if (t < ATT_ROT) {
        const int i = t & (ATT_ROT / 2 - 1);
        const float c = cs[i][0], s = cs[i][1];
        v = t < ATT_ROT / 2 ? __fsub_rn(__fmul_rn(y[t], c), __fmul_rn(y[t + ATT_ROT / 2], s))
                            : __fadd_rn(__fmul_rn(y[t], c), __fmul_rn(y[t - ATT_ROT / 2], s));
    }
    if (isq) {
        p.Q[((size_t) r * ATT_H + b) * ATT_D + t] = __float2half_rn(__fmul_rn(v, 0.0625f));   // 1/sqrt(256), exact
    } else {
        const size_t row = ((size_t) (*p.pos + r) * ATT_KV + j) * ATT_D + t;
        p.st.k[row] = __float2half_rn(v);
        p.st.v[row] = __float2half_rn(pr[ATT_P_V + j * ATT_D + t]);
    }
}

// compressed cache write (quantize on write)
template <int FMT>
__global__ void __launch_bounds__(PT) k_pf_att_pre_q(PreP p) {
    const int r = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const bool isq = b < ATT_H;
    const int j = b - ATT_H;
    const float* pr = p.proj + (size_t) r * p.ldp;
    const float raw = isq ? pr[ATT_P_Q + b * 2 * ATT_D + t] : pr[ATT_P_K + j * ATT_D + t];
    __shared__ float red[PT / 32];
    __shared__ float y[ATT_D];
    __shared__ float cs[ATT_ROT / 2][2];
    __shared__ uint8_t qsh[ATT_D];
    const float ss = wsum(__fmul_rn(raw, raw));
    if ((t & 31) == 0) red[t >> 5] = ss;
    const int4 rp = p.st.rpt[*p.pos + r];
    if (t < ATT_ROT / 2) {
        double a = (double) mrope_pos(rp, t) * p.w.inv_freq[t];
        a -= 6.283185307179586 * rint(a / 6.283185307179586);
        double s, c;
        sincos(a, &s, &c);
        cs[t][0] = (float) c; cs[t][1] = (float) s;
    }
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < PT / 32; ++k) tot = __fadd_rn(tot, red[k]);
    const float rs = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float) ATT_D), EPS));
    y[t] = __fmul_rn(__fmul_rn(raw, rs), isq ? p.w.q_norm[t] : p.w.k_norm[t]);
    __syncthreads();
    float v = y[t];
    if (t < ATT_ROT) {
        const int i = t & (ATT_ROT / 2 - 1);
        const float c = cs[i][0], s = cs[i][1];
        v = t < ATT_ROT / 2 ? __fsub_rn(__fmul_rn(y[t], c), __fmul_rn(y[t + ATT_ROT / 2], s))
                            : __fadd_rn(__fmul_rn(y[t], c), __fmul_rn(y[t - ATT_ROT / 2], s));
    }
    if (isq) {
        p.Q[((size_t) r * ATT_H + b) * ATT_D + t] = __float2half_rn(__fmul_rn(v, 0.0625f));
    } else {
        const long row = (long) (*p.pos + r) * ATT_KV + j;
        kvq::store_row<FMT, ATT_D>(v, t, p.st.q.k, p.st.q.ksc, row, red, qsh);
        kvq::store_row<FMT, ATT_D>(pr[ATT_P_V + j * ATT_D + t], t, p.st.q.v, p.st.q.vsc, row, red, qsh);
    }
}

// ---- 2: flash attention
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], const half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ void cp16(void* sdst, const void* g, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(g), "r"(ok ? 16 : 0));
}

struct AttP {
    const half* Q;                       // [T][16][256]
    const half* K; const half* V;        // cache [max_ctx][2][256]
    const int* pos; int T;
    const float* proj; int ldp;          // gate at ATT_P_Q + h * 512 + 256
    half* out_h; float* out_f32;         // [T][4096]
    const unsigned* bits; int wpr;       // QSA: per-row block bitmaps (rows with nvis > IDX_TOPB), or nullptr
};
__global__ void __launch_bounds__(AT, 1) k_pf_attn(AttP p) {
    extern __shared__ __align__(16) half asm_[];
    half* Qs = asm_;                                 // [QROWS][LDQ]
    half* KV = asm_ + QROWS * LDQ;                   // [2 buffers][K, V][FK][LDQ]
    const int t0 = blockIdx.x * BQ, j = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int nq = min(BQ, p.T - t0);
    const int pos0 = *p.pos;
    const int plast = pos0 + t0 + nq - 1;            // last key any row of this block needs
    // Q tile: row R = 16 w + r -> token 2w + (r >> 3), head 8 j + (r & 7)
    for (int i = tid; i < QROWS * (ATT_D / 8); i += AT) {
        const int R = i / (ATT_D / 8), c = (i % (ATT_D / 8)) * 8;
        const int tl = (R >> 4) * 2 + ((R >> 3) & 1), hh = R & 7;
        int4 v = make_int4(0, 0, 0, 0);
        if (tl < nq) v = *reinterpret_cast<const int4*>(p.Q + ((size_t) (t0 + tl) * ATT_H + j * ATT_G + hh) * ATT_D + c);
        *reinterpret_cast<int4*>(Qs + R * LDQ + c) = v;
    }
    auto issue = [&](int j0, int buf) {
        half* Kd = KV + (size_t) buf * 2 * FK * LDQ;
        half* Vd = Kd + FK * LDQ;
        for (int i = tid; i < FK * (ATT_D / 8); i += AT) {
            const int key = i / (ATT_D / 8), c = (i % (ATT_D / 8)) * 8;
            const int kp = j0 + key;
            const bool ok = kp <= plast;
            const size_t off = ((size_t) (ok ? kp : 0) * ATT_KV + j) * ATT_D + c;
            cp16(Kd + key * LDQ + c, p.K + off, ok);
            cp16(Vd + key * LDQ + c, p.V + off, ok);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const int tl0 = 2 * warp;                         // this warp's first token
    const bool wvalid = tl0 < nq;
    const int pw = pos0 + t0 + min(tl0 + 1, nq - 1);  // last position of this warp's tokens
    const int prow[2] = {pos0 + t0 + tl0, pos0 + t0 + tl0 + 1};
    const bool rvalid[2] = {tl0 < nq, tl0 + 1 < nq};
    // QSA: rows that select read their bitmap for keys in complete blocks (block < nvis); tail keys always pass
    const unsigned* rbits[2] = {nullptr, nullptr};
    int rnvis[2] = {0, 0};
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        rnvis[hr] = (prow[hr] + 1) / KPOOL;
        if (p.bits && rvalid[hr] && rnvis[hr] > IDX_TOPB) rbits[hr] = p.bits + (size_t) (t0 + tl0 + hr) * p.wpr;
    }
    float o[ATT_D / 8][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < ATT_D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    const int ntile = plast / FK + 1;
    // QSA (every row of the block selects): only the key tiles some row needs -- its selected blocks or its tail -- are
    // loaded, and a warp skips the tiles none of its two rows needs. A tile whose keys are all masked for a row leaves
    // that row's m, l and o exactly unchanged (corr 1, probabilities 0), so skipping it changes no bit.
    unsigned* tmask = reinterpret_cast<unsigned*>(KV + (size_t) 2 * 2 * FK * LDQ);
    const bool sparse = p.bits && (pos0 + t0 + 1) / KPOOL > IDX_TOPB;
    if (sparse) {
        for (int i = tid; i < (ntile + 31) / 32; i += AT) tmask[i] = 0u;
        __syncthreads();
        for (int r = 0; r < nq; ++r) {
            const int pr = pos0 + t0 + r, nv = (pr + 1) / KPOOL;
            const unsigned* rb = p.bits + (size_t) (t0 + r) * p.wpr;
            for (int w = tid; w < (nv + 31) / 32; w += AT) {   // bitmap word w = blocks [32 w, 32 w + 32) = tiles 4 w .. 4 w + 3
                const unsigned u = rb[w];
                if (u) {
                    const unsigned m = ((u & 0xFFu) ? 1u : 0u) | ((u & 0xFF00u) ? 2u : 0u) | ((u & 0xFF0000u) ? 4u : 0u) | ((u & 0xFF000000u) ? 8u : 0u);
                    atomicOr(&tmask[w >> 3], m << ((4 * w) & 31));
                }
            }
            for (int tt = KPOOL * nv / FK + tid; tt <= pr / FK; tt += AT) atomicOr(&tmask[tt >> 5], 1u << (tt & 31));   // tail keys
        }
        __syncthreads();
    }
    auto next = [&](int t) {   // the next tile to process after t (ntile: none)
        if (!sparse) return t + 1;
        int i = t + 1;
        while (i < ntile) {
            const unsigned u = tmask[i >> 5] >> (i & 31);
            if (u) return i + __ffs(u) - 1;
            i = (i | 31) + 1;
        }
        return ntile;
    };
    int cur = next(-1);
    issue(cur * FK, 0);
    for (int it = 0; cur < ntile; ++it) {
        const int j0 = cur * FK, buf = it & 1;
        const int nx = next(cur);
        if (nx < ntile) { issue(nx * FK, buf ^ 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        bool need = wvalid && j0 <= pw;
        if (need && sparse) {
            bool a = false;
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int kp = j0 + lane, b = kp / KPOOL;
                a |= rvalid[hr] && kp <= prow[hr] && (b >= rnvis[hr] || ((rbits[hr][b >> 5] >> (b & 31)) & 1u));
            }
            need = __any_sync(0xffffffffu, a);
        }
        if (need) {
            const half* Ks = KV + (size_t) buf * 2 * FK * LDQ;
            const half* Vs = Ks + FK * LDQ;
            float sc[FK / 8][4];
#pragma unroll
            for (int i = 0; i < FK / 8; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
            for (int k = 0; k < ATT_D / 16; ++k) {
                unsigned a[4];
                ldsm_x4(a, Qs + (warp * 16 + (lane & 15)) * LDQ + k * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int np = 0; np < FK / 16; ++np) {
                    unsigned r[4];
                    ldsm_x4(r, Ks + (np * 16 + (lane & 7) + (lane >> 4) * 8) * LDQ + k * 16 + ((lane >> 3) & 1) * 8);
                    mma16816(sc[2 * np], a, r[0], r[1]);
                    mma16816(sc[2 * np + 1], a, r[2], r[3]);
                }
            }
            // causal mask, row max
            float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < FK / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int hr = e >> 1, kp = j0 + nt * 8 + tig * 2 + (e & 1);
                    bool ok = rvalid[hr] && kp <= prow[hr];
                    if (ok && rbits[hr]) { const int b = kp / KPOOL; ok = b >= rnvis[hr] || ((rbits[hr][b >> 5] >> (b & 31)) & 1u); }
                    const float v = ok ? sc[nt][e] : -INFINITY;
                    sc[nt][e] = v;
                    mx[hr] = fmaxf(mx[hr], v);
                }
            float corr[2];
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 1));
                mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 2));
                const float mn = fmaxf(m[hr], mx[hr]);
                corr[hr] = mn == m[hr] ? 1.f : __expf(__fsub_rn(m[hr], mn));   // exactly 1 when the max does not move
                m[hr] = mn;
            }
            float rs[2] = {0.f, 0.f};
#pragma unroll
            for (int nt = 0; nt < FK / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int hr = e >> 1;
                    const float pv = sc[nt][e] == -INFINITY ? 0.f : __expf(__fsub_rn(sc[nt][e], m[hr]));
                    sc[nt][e] = pv;
                    rs[hr] = __fadd_rn(rs[hr], pv);
                }
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                rs[hr] = __fadd_rn(rs[hr], __shfl_xor_sync(0xffffffffu, rs[hr], 1));
                rs[hr] = __fadd_rn(rs[hr], __shfl_xor_sync(0xffffffffu, rs[hr], 2));
                l[hr] = __fmaf_rn(l[hr], corr[hr], rs[hr]);
            }
            if (corr[0] != 1.f || corr[1] != 1.f) {
#pragma unroll
                for (int i = 0; i < ATT_D / 8; ++i) {
                    o[i][0] = __fmul_rn(o[i][0], corr[0]); o[i][1] = __fmul_rn(o[i][1], corr[0]);
                    o[i][2] = __fmul_rn(o[i][2], corr[1]); o[i][3] = __fmul_rn(o[i][3], corr[1]);
                }
            }
#pragma unroll
            for (int kk = 0; kk < FK / 16; ++kk) {
                const unsigned a[4] = {pack2(sc[2 * kk][0], sc[2 * kk][1]), pack2(sc[2 * kk][2], sc[2 * kk][3]),
                                       pack2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
                for (int dp = 0; dp < ATT_D / 16; ++dp) {
                    unsigned r[4];
                    ldsm_x4_t(r, Vs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDQ + dp * 16 + (lane >> 4) * 8);
                    mma16816(o[2 * dp], a, r[0], r[1]);
                    mma16816(o[2 * dp + 1], a, r[2], r[3]);
                }
            }
        }
        __syncthreads();   // buffer buf is refilled by the next iteration's issue
        cur = nx;
    }
    // output: O / l x sigmoid(gate)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        if (!rvalid[hr]) continue;
        const int t = t0 + tl0 + hr, h = j * ATT_G + gid;
        const float* gp = p.proj + (size_t) t * p.ldp + ATT_P_Q + h * 2 * ATT_D + ATT_D;
        const float inv = __fdiv_rn(1.f, l[hr]);
#pragma unroll
        for (int dt = 0; dt < ATT_D / 8; ++dt)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int d = dt * 8 + tig * 2 + c;
                const float g = gp[d];
                const float y = __fmul_rn(__fmul_rn(o[dt][2 * hr + c], inv), __fdiv_rn(1.f, __fadd_rn(1.f, expf(-g))));
                const size_t i = (size_t) t * ATT_OD + h * ATT_D + d;
                if (p.out_f32) p.out_f32[i] = y;
                p.out_h[i] = __float2half_rn(y);
            }
    }
}

struct AttPq {
    const half* Q;
    const uint8_t* Kc; const float2* Ks;
    const uint8_t* Vc; const float2* Vs;
    const int* pos; int T;
    const float* proj; int ldp;
    half* out_h; float* out_f32;
    const unsigned* bits; int wpr;
};
template <int FMT>
__global__ void __launch_bounds__(AT, 1) k_pf_attn_q(AttPq p) {
    extern __shared__ __align__(16) half asm_[];
    half* Qs = asm_;
    half* KV = asm_ + QROWS * LDQ;
    const int t0 = blockIdx.x * BQ, j = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int nq = min(BQ, p.T - t0);
    const int pos0 = *p.pos;
    const int plast = pos0 + t0 + nq - 1;
    for (int i = tid; i < QROWS * (ATT_D / 8); i += AT) {
        const int R = i / (ATT_D / 8), c = (i % (ATT_D / 8)) * 8;
        const int tl = (R >> 4) * 2 + ((R >> 3) & 1), hh = R & 7;
        int4 v = make_int4(0, 0, 0, 0);
        if (tl < nq) v = *reinterpret_cast<const int4*>(p.Q + ((size_t) (t0 + tl) * ATT_H + j * ATT_G + hh) * ATT_D + c);
        *reinterpret_cast<int4*>(Qs + R * LDQ + c) = v;
    }
    auto fill = [&](int j0) {
        half* Kd = KV;
        half* Vd = KV + FK * LDQ;
        for (int i = tid; i < FK * (ATT_D / 8); i += AT) {
            const int key = i / (ATT_D / 8), c = (i % (ATT_D / 8)) * 8;
            const int kp = j0 + key;
            uint4 ok = make_uint4(0, 0, 0, 0), ov = make_uint4(0, 0, 0, 0);
            if (kp <= plast) {
                const long row = (long) kp * ATT_KV + j;
                float kf[8], vf[8], tmp[8];
                kvq::load8(FMT, p.Kc, p.Ks, row, c, ATT_D, tmp);
                for (int k = 0; k < 8; ++k) { kf[k] = tmp[k]; }
                kvq::load8(FMT, p.Vc, p.Vs, row, c, ATT_D, tmp);
                for (int k = 0; k < 8; ++k) { vf[k] = tmp[k]; }
                ok.x = pack2(kf[0], kf[1]); ok.y = pack2(kf[2], kf[3]); ok.z = pack2(kf[4], kf[5]); ok.w = pack2(kf[6], kf[7]);
                ov.x = pack2(vf[0], vf[1]); ov.y = pack2(vf[2], vf[3]); ov.z = pack2(vf[4], vf[5]); ov.w = pack2(vf[6], vf[7]);
            }
            *reinterpret_cast<uint4*>(Kd + key * LDQ + c) = ok;
            *reinterpret_cast<uint4*>(Vd + key * LDQ + c) = ov;
        }
    };
    const int tl0 = 2 * warp;
    const bool wvalid = tl0 < nq;
    const int pw = pos0 + t0 + min(tl0 + 1, nq - 1);
    const int prow[2] = {pos0 + t0 + tl0, pos0 + t0 + tl0 + 1};
    const bool rvalid[2] = {tl0 < nq, tl0 + 1 < nq};
    const unsigned* rbits[2] = {nullptr, nullptr};
    int rnvis[2] = {0, 0};
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        rnvis[hr] = (prow[hr] + 1) / KPOOL;
        if (p.bits && rvalid[hr] && rnvis[hr] > IDX_TOPB) rbits[hr] = p.bits + (size_t) (t0 + tl0 + hr) * p.wpr;
    }
    float o[ATT_D / 8][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < ATT_D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    const int ntile = plast / FK + 1;
    unsigned* tmask = reinterpret_cast<unsigned*>(KV + (size_t) 2 * 2 * FK * LDQ);
    const bool sparse = p.bits && (pos0 + t0 + 1) / KPOOL > IDX_TOPB;
    if (sparse) {
        for (int i = tid; i < (ntile + 31) / 32; i += AT) tmask[i] = 0u;
        __syncthreads();
        for (int r = 0; r < nq; ++r) {
            const int pr = pos0 + t0 + r, nv = (pr + 1) / KPOOL;
            const unsigned* rb = p.bits + (size_t) (t0 + r) * p.wpr;
            for (int w = tid; w < (nv + 31) / 32; w += AT) {
                const unsigned u = rb[w];
                if (u) {
                    const unsigned mm = ((u & 0xFFu) ? 1u : 0u) | ((u & 0xFF00u) ? 2u : 0u) | ((u & 0xFF0000u) ? 4u : 0u) | ((u & 0xFF000000u) ? 8u : 0u);
                    atomicOr(&tmask[w >> 3], mm << ((4 * w) & 31));
                }
            }
            for (int tt = KPOOL * nv / FK + tid; tt <= pr / FK; tt += AT) atomicOr(&tmask[tt >> 5], 1u << (tt & 31));
        }
        __syncthreads();
    }
    auto next = [&](int t) {
        if (!sparse) return t + 1;
        int i = t + 1;
        while (i < ntile) {
            const unsigned u = tmask[i >> 5] >> (i & 31);
            if (u) return i + __ffs(u) - 1;
            i = (i | 31) + 1;
        }
        return ntile;
    };
    for (int cur = next(-1); cur < ntile; cur = next(cur)) {
        const int j0 = cur * FK;
        fill(j0);
        __syncthreads();
        bool need = wvalid && j0 <= pw;
        if (need && sparse) {
            bool a = false;
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int kp = j0 + lane, b = kp / KPOOL;
                a |= rvalid[hr] && kp <= prow[hr] && (b >= rnvis[hr] || ((rbits[hr][b >> 5] >> (b & 31)) & 1u));
            }
            need = __any_sync(0xffffffffu, a);
        }
        if (need) {
            const half* Ks = KV;
            const half* Vs = KV + FK * LDQ;
            float sc[FK / 8][4];
#pragma unroll
            for (int i = 0; i < FK / 8; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
            for (int k = 0; k < ATT_D / 16; ++k) {
                unsigned a[4];
                ldsm_x4(a, Qs + (warp * 16 + (lane & 15)) * LDQ + k * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int np = 0; np < FK / 16; ++np) {
                    unsigned r[4];
                    ldsm_x4(r, Ks + (np * 16 + (lane & 7) + (lane >> 4) * 8) * LDQ + k * 16 + ((lane >> 3) & 1) * 8);
                    mma16816(sc[2 * np], a, r[0], r[1]);
                    mma16816(sc[2 * np + 1], a, r[2], r[3]);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < FK / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int hr = e >> 1, kp = j0 + nt * 8 + tig * 2 + (e & 1);
                    bool ok = rvalid[hr] && kp <= prow[hr];
                    if (ok && rbits[hr]) { const int b = kp / KPOOL; ok = b >= rnvis[hr] || ((rbits[hr][b >> 5] >> (b & 31)) & 1u); }
                    const float v = ok ? sc[nt][e] : -INFINITY;
                    sc[nt][e] = v;
                    mx[hr] = fmaxf(mx[hr], v);
                }
            float corr[2];
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 1));
                mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 2));
                const float mn = fmaxf(m[hr], mx[hr]);
                corr[hr] = mn == m[hr] ? 1.f : __expf(__fsub_rn(m[hr], mn));
                m[hr] = mn;
            }
            float rs[2] = {0.f, 0.f};
#pragma unroll
            for (int nt = 0; nt < FK / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int hr = e >> 1;
                    const float pv = sc[nt][e] == -INFINITY ? 0.f : __expf(__fsub_rn(sc[nt][e], m[hr]));
                    sc[nt][e] = pv;
                    rs[hr] = __fadd_rn(rs[hr], pv);
                }
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                rs[hr] = __fadd_rn(rs[hr], __shfl_xor_sync(0xffffffffu, rs[hr], 1));
                rs[hr] = __fadd_rn(rs[hr], __shfl_xor_sync(0xffffffffu, rs[hr], 2));
                l[hr] = __fmaf_rn(l[hr], corr[hr], rs[hr]);
            }
            if (corr[0] != 1.f || corr[1] != 1.f) {
#pragma unroll
                for (int i = 0; i < ATT_D / 8; ++i) {
                    o[i][0] = __fmul_rn(o[i][0], corr[0]); o[i][1] = __fmul_rn(o[i][1], corr[0]);
                    o[i][2] = __fmul_rn(o[i][2], corr[1]); o[i][3] = __fmul_rn(o[i][3], corr[1]);
                }
            }
#pragma unroll
            for (int kk = 0; kk < FK / 16; ++kk) {
                const unsigned a[4] = {pack2(sc[2 * kk][0], sc[2 * kk][1]), pack2(sc[2 * kk][2], sc[2 * kk][3]),
                                       pack2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
                for (int dp = 0; dp < ATT_D / 16; ++dp) {
                    unsigned r[4];
                    ldsm_x4_t(r, Vs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDQ + dp * 16 + (lane >> 4) * 8);
                    mma16816(o[2 * dp], a, r[0], r[1]);
                    mma16816(o[2 * dp + 1], a, r[2], r[3]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        if (!rvalid[hr]) continue;
        const int t = t0 + tl0 + hr, h = j * ATT_G + gid;
        const float* gp = p.proj + (size_t) t * p.ldp + ATT_P_Q + h * 2 * ATT_D + ATT_D;
        const float inv = __fdiv_rn(1.f, l[hr]);
#pragma unroll
        for (int dt = 0; dt < ATT_D / 8; ++dt)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int d = dt * 8 + tig * 2 + c;
                const float g = gp[d];
                const float y = __fmul_rn(__fmul_rn(o[dt][2 * hr + c], inv), __fdiv_rn(1.f, __fadd_rn(1.f, expf(-g))));
                const size_t i = (size_t) t * ATT_OD + h * ATT_D + d;
                if (p.out_f32) p.out_f32[i] = y;
                p.out_h[i] = __float2half_rn(y);
            }
    }
}

template <int FMT>
inline void attn_chunk_q(const AttW& w, AttState& st, const float* proj, int ldp, int T, const int* pos, const int* rpos, half* Q,
                         half* out_h, float* out_f32, cudaStream_t s, const unsigned* bits, int wpr) {
    static bool attr = false;
    if (!attr) { CK(cudaFuncSetAttribute(k_pf_attn_q<FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) AT_SMEM)); attr = true; }
    PreP pp{w, st, pos, rpos, proj, ldp, T, Q};
    k_pf_att_pre_q<FMT><<<dim3(T, ATT_H + ATT_KV), PT, 0, s>>>(pp);
    AttPq ap{Q, st.q.k, st.q.ksc, st.q.v, st.q.vsc, pos, T, proj, ldp, out_h, out_f32, bits, wpr};
    k_pf_attn_q<FMT><<<dim3((T + BQ - 1) / BQ, ATT_KV), AT, AT_SMEM, s>>>(ap);
    CK(cudaGetLastError());
}

// T rows at cache indices *pos .. (rope positions from st.rpt; rpos unused): K/V rows written to the cache, gated output rows.
inline void attn_chunk(const AttW& w, AttState& st, const float* proj, int ldp, int T, const int* pos, const int* rpos, half* Q,
                       half* out_h, float* out_f32, cudaStream_t s, const unsigned* bits = nullptr, int wpr = 0) {
    if (st.kv_fmt != 0) {
        switch (st.kv_fmt) {
            case KV_FP8: attn_chunk_q<KV_FP8>(w, st, proj, ldp, T, pos, rpos, Q, out_h, out_f32, s, bits, wpr); return;
            case KV_I8: attn_chunk_q<KV_I8>(w, st, proj, ldp, T, pos, rpos, Q, out_h, out_f32, s, bits, wpr); return;
            case KV_Q3: attn_chunk_q<KV_Q3>(w, st, proj, ldp, T, pos, rpos, Q, out_h, out_f32, s, bits, wpr); return;
            case KV_Q2: attn_chunk_q<KV_Q2>(w, st, proj, ldp, T, pos, rpos, Q, out_h, out_f32, s, bits, wpr); return;
            default: fprintf(stderr, "bad kv_fmt %d\n", st.kv_fmt); exit(1);
        }
    }
    static bool attr = false;
    if (!attr) { CK(cudaFuncSetAttribute(k_pf_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) AT_SMEM)); attr = true; }
    PreP pp{w, st, pos, rpos, proj, ldp, T, Q};
    k_pf_att_pre<<<dim3(T, ATT_H + ATT_KV), PT, 0, s>>>(pp);
    AttP ap{Q, st.k, st.v, pos, T, proj, ldp, out_h, out_f32, bits, wpr};
    k_pf_attn<<<dim3((T + BQ - 1) / BQ, ATT_KV), AT, AT_SMEM, s>>>(ap);
    CK(cudaGetLastError());
}

}  // namespace pfatt
}  // namespace qw
