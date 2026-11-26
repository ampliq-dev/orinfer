// dflash2.cuh — DFlash2 drafter kernels (incoai/Inkling-2-Mini-DFlash2, GGUF dflash2-*.gguf, arch "dflash" with
// conv + selector tensors). Host side: spec_dflash2.cuh.
//
// Model (reference: z-lab/dflash dflash/model.py, DFlash2DraftModel, plus the publisher's SGLang patch for Inkling;
// cross-checked in float32 by tools/dflash2_offline.py):
// - context: per committed position p the target features f_0..f_3 (the DSpark taps: inputs of visits 5, 23, 41 and
//   the final norm output); c_p = rms(fc . [f_0 f_1 f_2 f_3]) * hidden_norm; per layer K_p = rope(k_norm(Wk c_p), p),
//   V_p = Wv c_p (the block's own k / v projections) into a context cache.
// - block of 8 rows at positions pos0..pos0+7: row 0 = the anchor's input embedding, rows 1..7 = the mask token's
//   (200056); Inkling's input embedding is rms(tok_embd[t]) * tok_norm (with the raw rows the drafts are garbage).
//   5 layers: h = rms(x) * in_norm; dyn = Wc_attn h (576 = 2 sides x 2 taps x 144 groups of 16 channels);
//   h' = conv(h, base_attn[0], dyn side 0) where conv(y)[r][c] = sum_{t=0,1} (base[t][c] + dyn[r][t][c/16]) * y[r-t][c]
//   (y[-1] = 0, within the block); q = rope(q_norm(Wq h')), k / v of the block rows from h'; non-causal attention over
//   the context keys within the sliding window (|q - k| < 2048) and the 8 block keys; o = conv(Wo attn, base_attn[1],
//   dyn side 1); x += o; the FFN the same way with the mlp conv (SwiGLU 6912).
// - out: hid = rms(x) * norm, rows 1..7; logits = target head(hid) (raw); candidates = top-16 per row; selector:
//   pred = anchor; per row i: s_j = logit_j + sum_r P[pred][r] hp_i[r] N[c_j][r] (hp = W_sel hid_i, P / N = the
//   predecessor / successor codebooks, rank 256), s = 30 tanh(s / 30) (softcap after the correction, Inkling's
//   selector_softcap_mode); greedy: the argmax, confidence = softmax(s) of it; sampled: a draw from softmax(s / T)
//   over the 16 candidates, q = that distribution; pred = the pick.
// Proposals only: none of this can change verified output.
#pragma once
#include "drafter.cuh"

namespace ink {
namespace df2 {

constexpr int B = 8, KMAX = 7, NL = 5, NH = 32, NKV = 8, HD = 128, DQ = NH * HD, DKVD = NKV * HD, DFF = 6912;
constexpr int QKV_ROWS = DQ + 2 * DKVD, CONV_ROWS = 576, NG = 144, GS = 16, NCAND = 16, RANK = 256, WIN = 2048;
constexpr int FC_K = 4 * E, MASK_TOK = 200056;
constexpr int NSPL = 8;
constexpr int ACT_DQ = DQ + DQ / 8, ACT_FF = DFF + DFF / 8, ACT_FC = FC_K + FC_K / 8;
constexpr float SOFTCAP_S = 30.f;
constexpr float LOG2_THETA = 13.287712379549449f;   // log2(10000)

struct Row {
    float* x; float* h; int8_t* act; float* dyn; float* qkv; float* q; int8_t* aact; float* o; float* gu; int8_t* fact;
    float* hid; int8_t* hact; float* hp;
};
template <class T> __device__ __forceinline__ T* rp(T* p, int r, long rs) { return (T*) ((char*) p + (long) r * rs); }

struct Layer {
    const float *in_norm, *post_norm, *q_norm, *k_norm, *conv_a, *conv_m;   // conv bases [2 sides][2 taps][E]
    const int8_t* qkv_c; const half* qkv_s;     // [QKV_ROWS][E] (q8i), q | k | v
    const int8_t* o_c; const half* o_s;         // [E][DQ]
    const int8_t* ca_c; const half* ca_s;       // [576][E] attention conv projection
    const int8_t* cm_c; const half* cm_s;       // [576][E] mlp conv projection
    const int8_t* gu_c; const half* gu_s;       // [2 DFF][E]
    const int8_t* dn_c; const half* dn_s;       // [E][DFF]
    half *K, *V;                                // context cache [cap][DKVD]
};

// q8_1 store of value k of an NT-thread block (index threadIdx.x + NT * k; a warp's 32 values form one block)
template <int NT>
__device__ __forceinline__ void q8n(int8_t* dst, int K, int k, float v) {
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.f;
    const int q = amax == 0.f ? 0 : (int) roundf(v / d);
    const float sum = warp_sum((float) q);
    const int i = threadIdx.x + NT * k;
    dst[i] = (int8_t) q;
    if ((threadIdx.x & 31) == 0) reinterpret_cast<half2*>(dst + K)[i / 32] = __floats2half2_rn(d, d * sum);
}
// NeoX RoPE (base 1e4) of a head held as dims (l, l+32, l+64, l+96) in lane l
__device__ __forceinline__ void rope4t(float (&v)[4], int lane, int pos) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int d = lane + 32 * p;
        const float th = (float) pos * exp2f(-(float) d / 64.f * LOG2_THETA);
        float sn, cs; sincosf(th, &sn, &cs);
        const float a = v[p], b = v[p + 2];
        v[p] = a * cs - b * sn; v[p + 2] = a * sn + b * cs;
    }
}

// ------------------------------------------------------------------------------------------ context
// row i < n at position base + i: q8_1 of the 4 concatenated taps (fc input) into act (row stride rs). grid n, GT
__global__ void __launch_bounds__(GT) k_cin(const float* feat, int base, int8_t* act, long rs) {
    const int i = blockIdx.x;
    const float* f = feat + (size_t) ((base + i) % vr::NRING) * vr::NTAP * E;   // taps contiguous: [4][E] = FC_K
    int8_t* a = rp(act, i, rs);
#pragma unroll
    for (int k = 0; k < FC_K / GT; ++k) q8n<GT>(a, FC_K, k, f[threadIdx.x + GT * k]);
}
// c = rms(y) * hidden_norm -> q8_1 act (E). grid n, GT
__global__ void __launch_bounds__(GT) k_cnorm(const float* y, long yrs, const float* w, int8_t* act, long rs) {
    __shared__ float sh[25];
    const int i = blockIdx.x;
    float c[3];
    load3(c, rp(y, i, yrs));
    rms3(c, sh, w);
    q8_store3(rp(act, i, rs), c);
}
// K (k_norm, RoPE) / V of the context rows -> cache of layer l. grid n, 16 warps: 8 K heads then 8 V heads
__global__ void __launch_bounds__(512) k_cstore(const float* kv, long rs, int base, half* K, half* V, const float* kn) {
    const int i = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = base + i;
    const float* y = rp(kv, i, rs);
    const bool isv = warp >= NKV;
    const int h = isv ? warp - NKV : warp;
    float v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = y[(isv ? DKVD : 0) + h * HD + lane + 32 * p];
    if (!isv) { ds::head_norm(v, lane, kn); rope4t(v, lane, pos); }
    half* dst = (isv ? V : K) + (size_t) pos * DKVD + h * HD;
#pragma unroll
    for (int p = 0; p < 4; ++p) dst[lane + 32 * p] = __float2half(v[p]);
}

// ------------------------------------------------------------------------------------------ block forward
struct BP {
    Row r; long rs;
    const int* anchor; const int* pos0;
    const uint8_t* tok_embd; const float* tok_norm;   // target Q8_0 embedding rows (34-byte blocks) and its norm
};
// x = input embedding (row 0 the anchor, rows 1..7 the mask token); h = rms(x) * w; act = q8(h). grid B, GT
__global__ void __launch_bounds__(GT) k_embed(BP P, const float* w) {
    __shared__ float sh[25];
    const int r = blockIdx.x;
    const int t = r == 0 ? *P.anchor : MASK_TOK;
    const uint8_t* row = P.tok_embd + (size_t) t * (E / 32) * 34;
    float c[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = threadIdx.x + GT * k;
        const uint8_t* b = row + (i / 32) * 34;
        c[k] = __half2float(*reinterpret_cast<const half*>(b)) * (float) (int8_t) b[2 + i % 32];
    }
    rms3(c, sh, P.tok_norm);
    store3(rp(P.r.x, r, P.rs), c);
    rms3(c, sh, w);
    store3(rp(P.r.h, r, P.rs), c);
    q8_store3(rp(P.r.act, r, P.rs), c);
}
// the grouped dynamic 2-tap conv over the block rows of y (row stride rs, floats), side s of the base / dyn
__device__ __forceinline__ void conv3(const BP& P, const float* y0, const float* base, int side, int r, float (&out)[3]) {
    const float* dyn = rp(P.r.dyn, r, P.rs) + side * 2 * NG;
    const float* yr = rp(y0, r, P.rs);
    const float* yp = r > 0 ? rp(y0, r - 1, P.rs) : nullptr;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int c = threadIdx.x + GT * k, g = c / GS;
        const float b0 = base[(side * 2 + 0) * E + c], b1 = base[(side * 2 + 1) * E + c];
        out[k] = (b0 + dyn[g]) * yr[c] + (yp ? (b1 + dyn[NG + g]) * yp[c] : 0.f);
    }
}
// mode 0: act = q8(conv(h, side 0)) (the sublayer input); mode 1: x += conv(y, side 1), then h = rms(x) * w,
// act = q8(h) (out_hid: into hid / hact instead). grid B, GT
__global__ void __launch_bounds__(GT) k_conv(BP P, const float* y0, const float* base, int mode, const float* w, int out_hid) {
    __shared__ float sh[25];
    const int r = blockIdx.x;
    float c[3];
    if (mode == 0) {
        conv3(P, y0, base, 0, r, c);
        q8_store3(rp(P.r.act, r, P.rs), c);
        return;
    }
    conv3(P, y0, base, 1, r, c);
    float* x = rp(P.r.x, r, P.rs);
    float xv[3];
    load3(xv, x);
#pragma unroll
    for (int k = 0; k < 3; ++k) xv[k] += c[k];
    __syncthreads();   // every row's y was read before x (row r) is written: x never aliases y
    store3(x, xv);
    rms3(xv, sh, w);
    if (out_hid) { store3(rp(P.r.hid, r, P.rs), xv); q8_store3(rp(P.r.hact, r, P.rs), xv); }
    else { store3(rp(P.r.h, r, P.rs), xv); q8_store3(rp(P.r.act, r, P.rs), xv); }
}
// q / k head norms + RoPE; block K / V (f16) into bk / bv [B][DKVD]. grid (B, 2): y 0 = 32 q heads, y 1 = 8 k heads (+ v)
__global__ void __launch_bounds__(1024) k_qk(BP P, const float* qn, const float* kn, half* bk, half* bv) {
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = *P.pos0 + r;
    const float* y = rp(P.r.qkv, r, P.rs);
    float v[4];
    if (blockIdx.y == 0) {
#pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = y[warp * HD + lane + 32 * p];
        ds::head_norm(v, lane, qn); rope4t(v, lane, pos);
        float* q = rp(P.r.q, r, P.rs) + warp * HD;
#pragma unroll
        for (int p = 0; p < 4; ++p) q[lane + 32 * p] = v[p];
    } else if (warp < NKV) {
        const int h = warp;
#pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = y[DQ + h * HD + lane + 32 * p];
        ds::head_norm(v, lane, kn); rope4t(v, lane, pos);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            bk[(size_t) r * DKVD + h * HD + lane + 32 * p] = __float2half(v[p]);
            bv[(size_t) r * DKVD + h * HD + lane + 32 * p] = __float2half(y[DQ + DKVD + h * HD + lane + 32 * p]);
        }
    }
}
// attention: grid (NKV, NSPL), 8 warps = 8 rows, each warp its row's 4 heads of the group. Keys: context positions
// [lo_r, pos0), lo_r = max(0, pos0 + r - WIN + 1) (|q - k| < WIN), split NSPL ways over [lo_0, pos0), plus the 8 block
// keys in split 0. Partials -> part[sp][r][h][2 + HD]
constexpr int DPART = 2 + HD;
__global__ void __launch_bounds__(256) k_attn(BP P, const half* K, const half* V, const half* bk, const half* bv, float* part) {
    const int kvh = blockIdx.x, sp = blockIdx.y, r = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = *P.pos0;
    const int lo0 = max(0, pos0 - WIN + 1), lor = max(0, pos0 + r - WIN + 1);
    const int n = pos0 - lo0, chunk = (n + NSPL - 1) / NSPL;
    const int j0 = max(lo0 + sp * chunk, lor), j1 = min(lo0 + sp * chunk + chunk, pos0);
    const float scale = rsqrtf((float) HD);
    float q[4][4];
    const float* qr = rp(P.r.q, r, P.rs);
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int p = 0; p < 4; ++p) q[h][p] = qr[(kvh * 4 + h) * HD + lane + 32 * p] * scale;
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, l[4] = {0.f, 0.f, 0.f, 0.f}, acc[4][4] = {};
    auto visit = [&](const half* kp, const half* vp) {
        float k[4], v[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) { k[p] = __half2float(kp[lane + 32 * p]); v[p] = __half2float(vp[lane + 32 * p]); }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float s = warp_sum(q[h][0] * k[0] + q[h][1] * k[1] + q[h][2] * k[2] + q[h][3] * k[3]);
            const float mn = fmaxf(m[h], s), corr = __expf(m[h] - mn), pr = __expf(s - mn);
            l[h] = l[h] * corr + pr;
#pragma unroll
            for (int p = 0; p < 4; ++p) acc[h][p] = acc[h][p] * corr + pr * v[p];
            m[h] = mn;
        }
    };
    for (int j = j0; j < j1; ++j) visit(K + (size_t) j * DKVD + kvh * HD, V + (size_t) j * DKVD + kvh * HD);
    if (sp == 0)
        for (int j = 0; j < B; ++j) visit(bk + (size_t) j * DKVD + kvh * HD, bv + (size_t) j * DKVD + kvh * HD);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float* o = part + (((size_t) sp * B + r) * NH + kvh * 4 + h) * DPART;
        if (lane == 0) { o[0] = m[h]; o[1] = l[h]; }
#pragma unroll
        for (int p = 0; p < 4; ++p) o[2 + lane + 32 * p] = acc[h][p];
    }
}
// merge the splits -> q8_1 attention output per row. grid B, 1024 threads (4 values each)
__global__ void __launch_bounds__(1024) k_attn_merge(BP P, const float* part) {
    const int r = blockIdx.x;
    int8_t* dst = rp(P.r.aact, r, P.rs);
#pragma unroll
    for (int k = 0; k < DQ / 1024; ++k) {
        const int i = threadIdx.x + 1024 * k, h = i / HD, d = i % HD;
        float M = -INFINITY;
        for (int sp = 0; sp < NSPL; ++sp) M = fmaxf(M, part[(((size_t) sp * B + r) * NH + h) * DPART]);
        float L = 0.f, A = 0.f;
        for (int sp = 0; sp < NSPL; ++sp) {
            const float* pp = part + (((size_t) sp * B + r) * NH + h) * DPART;
            if (pp[0] > -INFINITY) { const float f = __expf(pp[0] - M); L += pp[1] * f; A += pp[2 + d] * f; }
        }
        q8n<1024>(dst, DQ, k, A / L);
    }
}
// SwiGLU: silu(gate) * up -> q8_1 [DFF]. grid B, GT (9 values each)
__global__ void __launch_bounds__(GT) k_silu(BP P) {
    const int r = blockIdx.x;
    const float* gu = rp(P.r.gu, r, P.rs);
    int8_t* dst = rp(P.r.fact, r, P.rs);
#pragma unroll
    for (int k = 0; k < DFF / GT; ++k) {
        const int i = threadIdx.x + GT * k;
        const float g = gu[i], u = gu[DFF + i];
        q8n<GT>(dst, DFF, k, g / (1.f + __expf(-g)) * u);
    }
}

// ------------------------------------------------------------------------------------------ candidates + selector
// the exact top NCAND of each draft row's raw logits among the candidate superset of ds::k_ds_topc (sorted by value,
// lower id first on ties): grid nk, 256 threads
__global__ void __launch_bounds__(256) k_top16(const float* base, const int* cand, const int* ncand, int* c16, float* u16) {
    const int r = blockIdx.x, nc = ncand[r];
    const float* x = base + (size_t) r * VOCAB_ROWS;
    __shared__ float sv[256]; __shared__ int si[256]; __shared__ int taken[NCAND];
    for (int t = 0; t < NCAND; ++t) {
        float bv = -INFINITY; int bi = 1 << 30;
        for (int k = threadIdx.x; k < nc; k += 256) {
            const int id = cand[r * ds::NCMAX + k];
            bool used = false;
            for (int q = 0; q < t; ++q) used |= taken[q] == id;
            if (used) continue;
            const float v = x[id];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        sv[threadIdx.x] = bv; si[threadIdx.x] = bi;
        __syncthreads();
        for (int o = 128; o; o >>= 1) {
            if (threadIdx.x < o) {
                const float ov = sv[threadIdx.x + o]; const int oi = si[threadIdx.x + o];
                if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) { sv[threadIdx.x] = ov; si[threadIdx.x] = oi; }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) { taken[t] = si[0] < (1 << 30) ? si[0] : 0; c16[r * NCAND + t] = taken[t]; u16[r * NCAND + t] = sv[0] > -INFINITY ? sv[0] : -1e30f; }
        __syncthreads();
    }
}
struct SelP {
    const int8_t* prev_c; const half* prev_s;   // predecessor codebook [VOCAB][RANK] Q8_0 planes
    const int8_t* next_c; const half* next_s;   // successor codebook
    const float* hp;  long hrs;                 // hp of draft row i at hp + i * hrs (floats)
    const int* c16; const float* u16;
    const int* anchor; int* draft; float* conf;
    const float* u; const float* itemp; int* qid; float* qp;
};
__device__ __forceinline__ float cbv(const int8_t* c, const half* s, int t, int j) {   // codebook value [t][j]
    return __half2float(s[(size_t) t * (RANK / 32) + j / 32]) * (float) c[(size_t) t * RANK + j];
}
// the selector walk over nk draft rows: one block, NCAND warps (one per candidate)
__global__ void __launch_bounds__(NCAND * 32) k_walk(SelP P, int nk) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float sc[NCAND];
    __shared__ int pred;
    if (threadIdx.x == 0) pred = *P.anchor;
    __syncthreads();
    const float it = *P.itemp;
    for (int i = 0; i < nk; ++i) {
        const int cj = P.c16[i * NCAND + warp];
        const float* hp = P.hp + (size_t) i * P.hrs;
        float s = 0.f;
        for (int j = lane; j < RANK; j += 32) s += cbv(P.prev_c, P.prev_s, pred, j) * hp[j] * cbv(P.next_c, P.next_s, cj, j);
        s = warp_sum(s);
        if (lane == 0) sc[warp] = SOFTCAP_S * tanhf((P.u16[i * NCAND + warp] + s) / SOFTCAP_S);
        __syncthreads();
        if (threadIdx.x == 0) {
            float mx = -INFINITY; int bj = 0;
            for (int j = 0; j < NCAND; ++j) if (sc[j] > mx) { mx = sc[j]; bj = j; }
            int pick = bj; float cf;
            if (it > 0.f) {   // sampled: q = softmax(s / T) over the candidates, a draw with u[i]
                float z = 0.f, pj[NCAND];
                for (int j = 0; j < NCAND; ++j) { pj[j] = __expf((sc[j] - mx) * it); z += pj[j]; }
                float cum = 0.f; pick = NCAND - 1;
                for (int j = 0; j < NCAND; ++j) { cum += pj[j] / z; if (cum > P.u[i]) { pick = j; break; } }
                for (int j = 0; j < 64; ++j) {
                    P.qid[i * 64 + j] = j < NCAND ? P.c16[i * NCAND + j] : -1;
                    P.qp[i * 64 + j] = j < NCAND ? pj[j] / z : 0.f;
                }
                cf = pj[pick] / z;
            } else {
                float z = 0.f;
                for (int j = 0; j < NCAND; ++j) z += __expf(sc[j] - mx);
                cf = 1.f / z;
            }
            pred = P.c16[i * NCAND + pick];
            P.draft[i] = pred; P.conf[i] = cf;
        }
        __syncthreads();
    }
}

}  // namespace df2
}  // namespace ink
