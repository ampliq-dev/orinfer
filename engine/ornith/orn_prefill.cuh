// orn_prefill.cuh — Ornith-1.5 chunk path: T prompt tokens at once. Adapted from engine/gigachat4/g4_prefill.cuh
// (branch g4-decode c6c5821); the attention is this module's own (orn_pf_attn.cuh).
//
//   void pf::layer(const Ctx&, Buf&, int il, int T, const float* next_norm, cudaStream_t)   one layer over B.x / B.ah
//   void pf::run(const Ctx&, const int* d_toks, int T, cudaStream_t)                       embedding + all layers
// (the Engine in orn.cu wraps run() with the head of the last row and the position advance: Engine::prefill)
//
// Per layer, T rows (x [T][E] f32 residual, ah [T][E] f16 = RMSNorm(x) x attn_norm on entry):
//   1 concatenated projection: one f16 tensor-core GEMM per segment (weight tiles dequantized to f16 from any format:
//     Q4_K / Q6_K / Q8_0 / BF16 / FP8 with per-row scale; orn_pf_gemm.cuh), f32 rows [T][proj_rows]
//   2 GDN: orn_pf_gdn.cuh (parallel row records, the decode block's gdn_core scan, parallel output) -> f16 rows
//     attention: orn_pf_attn.cuh (q/k/v rows into Q and the KV cache, tensor-core flash attention) -> f16 rows
//   3 output projection GEMM -> m; k_res_norm: x += m, RMSNorm(x) x ffn_norm -> ah (f16), af (f32, router input)
//   4 router (bf16 weights x f32 rows) + shared-expert gate logit, top-8 softmax weights (forced ids honoured), device
//     grouping by expert, grouped gate|up GEMM with the SwiGLU epilogue, shared gate|up, grouped down, shared down
//   5 k_res_norm<MOE>: x += slot-order combine (routed slots 0..7 by weight, then the shared slot by its sigmoid gate,
//     as k_ffn_dn sums them), RMSNorm(x) x next attn_norm -> ah
// Chunk-size independence by construction: every per-row computation (GEMM rows: one f32 accumulator chain per
// output in fixed k order; norms: one row per block; router: fixed order per (row, expert), explicit fma chain;
// attention: absolutely aligned key tiles; GDN: the sequential scan) depends only on the row's inputs and the state,
// never on the chunk boundaries or the other rows of a tile.
#pragma once
#include <functional>

#include "orn_kernels.cuh"
#include "orn_pf_gemm.cuh"
#include "orn_pf_gdn.cuh"
#include "orn_pf_attn.cuh"

namespace orn {
namespace pf {

constexpr int PF_TMAX = 2048;
constexpr int RT = 256;                    // row kernels: 256 threads x 8 consecutive elements = one 2048-row
constexpr int MAXJOBS = 8 * PF_TMAX / 16 + NEXP;
static_assert(RT * 8 == E, "row kernels assume E = 2048");
static_assert(GDN_NV * gdn::ROWF <= TOPK * E, "GDN records alias dout");

struct Buf {
    float* x;        // [T][E] residual
    half* ah;        // [T][E] f16 normalized GEMM input
    float* af;       // [T][E] f32 normalized (router input)
    float* proj;     // [T][PROJ_MAX]
    float* m;        // [T][E] output projection / shared-expert down
    float* vf;       // [T][4096] f32 mixer output (dumps only)
    half* vh;        // [T][4096] f16 mixer output
    float* graw;     // [T][4096] raw GDN o rows
    half* Q;         // [T][16][256] attention queries
    float* rl;       // [T][NEXP] router logits
    float* shl;      // [T] shared-expert gate logit
    int *ids; float* wts; int *perm, *pidx; int4* jobs; int* njobs; int4* tjobs;
    half* act;       // [8T][FF]
    half* acts;      // [T][FF]
    float* dout;     // [8T][E]; GDN records [T][32][ROWF] alias it
    size_t bytes = 0;
};

// what one chunk acts on: the model and the state it updates
struct Ctx {
    const Model* m;
    GdnState* gst; AttState* ast;
    int* pos; int* rpos;              // device scalars: cache index / rope position of the chunk's first row
    const int* forced;                // [pos][NL][TOPK] or nullptr
};

// test hooks: per-layer dumps of T rows, projection override (unit tests feed reference projections)
struct Dbg {
    std::function<void(const char* name, int il, const float* dev, int T, int n)> dump;
    const float* proj_in = nullptr;   // [T][proj_rows] replaces the projection GEMM output when set
};
inline Dbg& dbg() { static Dbg d; return d; }

__device__ __forceinline__ float bfw(unsigned u, int j) { return __uint_as_float(j & 1 ? (u & 0xFFFF0000u) : (u << 16)); }
__device__ __forceinline__ void load8f(const float* src, float (&y)[8]) {
    const float4 a = reinterpret_cast<const float4*>(src)[0], b = reinterpret_cast<const float4*>(src)[1];
    y[0] = a.x; y[1] = a.y; y[2] = a.z; y[3] = a.w; y[4] = b.x; y[5] = b.y; y[6] = b.z; y[7] = b.w;
}
__device__ __forceinline__ void store8f(float* dst, const float (&y)[8]) {
    reinterpret_cast<float4*>(dst)[0] = make_float4(y[0], y[1], y[2], y[3]);
    reinterpret_cast<float4*>(dst)[1] = make_float4(y[4], y[5], y[6], y[7]);
}
__device__ __forceinline__ void store8h(half* dst, const float (&y)[8]) {
    uint4 o;
    o.x = pfg::pack2(y[0], y[1]); o.y = pfg::pack2(y[2], y[3]); o.z = pfg::pack2(y[4], y[5]); o.w = pfg::pack2(y[6], y[7]);
    *reinterpret_cast<uint4*>(dst) = o;
}

// RMSNorm of one row held 8 values per thread (one row per block, explicit rounding): y = v * rs * w
__device__ __forceinline__ void rms8(const float (&v)[8], const float* __restrict__ w, float (&y)[8], float* red) {
    const int tid = threadIdx.x, i0 = tid * 8;
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) a = __fmaf_rn(v[j], v[j], a);
    a = dec::warp_sum(a);
    if ((tid & 31) == 0) red[tid >> 5] = a;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < RT / 32; ++k) tot = __fadd_rn(tot, red[k]);
    const float rs = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float) E), EPS));
    float wv[8];
    load8f(w + i0, wv);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = __fmul_rn(__fmul_rn(v[j], rs), wv[j]);
}

// embedding rows (Q4_K dequantized as k_embed does, or BF16) -> x; RMSNorm x attn_norm of layer 0 -> ah
template <bool BF>
__global__ void __launch_bounds__(RT) k_embed_norm(const int* toks, WQ emb, const float* w0, float* x, half* ah) {
    __shared__ float red[RT / 32];
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    const long row = toks[t];
    float v[8], y[8];
    if constexpr (BF) {
        const uint16_t* r = (const uint16_t*) emb.p[0] + row * E + i0;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __uint_as_float((unsigned) r[k] << 16);
    } else {
        const int sb = i0 / 256, j = (i0 % 256) / 32, l0 = i0 % 32;
        const uint8_t* meta = (const uint8_t*) emb.p[1] + (row * (E / 256) + sb) * 16;
        const uint8_t* qs = (const uint8_t*) emb.p[0] + (row * (E / 256) + sb) * 128 + (j >> 1) * 32;
        const float d = __half2float(*(const half*) meta), dmin = __half2float(*(const half*) (meta + 2));
        int sc, mm;
        mv::q4k_sm(j, meta + 4, sc, mm);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int l = l0 + k;
            const int c = (j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF);
            v[k] = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) sc), (float) c), __fmul_rn(dmin, (float) mm));
        }
    }
    store8f(x + (size_t) t * E + i0, v);
    rms8(v, w0, y, red);
    store8h(ah + (size_t) t * E + i0, y);
}

// x += m' ; then (if wnext) RMSNorm(x) x wnext -> ah (f16) and af (f32, optional). m' = m, or for the MoE combine the
// slot order of k_ffn_dn: ((0 + w0 o0) + ... + w7 o7) + w8 shared, o_k = dout[pidx[t][k]], shared = m, w8 = sigmoid gate.
template <bool MOE>
__global__ void __launch_bounds__(RT) k_res_norm(const float* m, const float* dout, const int* pidx, const float* wts, const float* wnext,
                                                 float* x, half* ah, float* af) {
    __shared__ float red[RT / 32];
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    float v[8], y[8];
    if constexpr (MOE) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < TOPK; ++q) {
            const float w = wts[t * NSLOT + q];
            float o[8];
            load8f(dout + (size_t) pidx[t * TOPK + q] * E + i0, o);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(w, o[j], acc[j]);
        }
        const float ws = wts[t * NSLOT + TOPK];
        float o[8];
        load8f(m + (size_t) t * E + i0, o);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __fmaf_rn(ws, o[j], acc[j]);
    } else {
        load8f(m + (size_t) t * E + i0, v);
    }
    float xv[8];
    load8f(x + (size_t) t * E + i0, xv);
#pragma unroll
    for (int j = 0; j < 8; ++j) xv[j] = __fadd_rn(xv[j], v[j]);
    store8f(x + (size_t) t * E + i0, xv);
    if (!wnext) return;
    rms8(xv, wnext, y, red);
    store8h(ah + (size_t) t * E + i0, y);
    if (af) store8f(af + (size_t) t * E + i0, y);
}

// RMSNorm x w of rows already in x (unit tests: layer input)
__global__ void __launch_bounds__(RT) k_norm_rows(const float* x, const float* w, half* ah) {
    __shared__ float red[RT / 32];
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    float v[8], y[8];
    load8f(x + (size_t) t * E + i0, v);
    rms8(v, w, y, red);
    store8h(ah + (size_t) t * E + i0, y);
}

// ---- router: logits = W[e] . af[t] (W bf16 [256][2048], f32 rows). Block 8 tokens x 16 experts, warp 4 experts x 8
// tokens; lane l sums the 8-value groups l + 32 i in order with an explicit fma chain (fixed order per (token,
// expert) whatever the tile), then a butterfly.
constexpr int RPT = 8, RPE = 16;
__global__ void __launch_bounds__(128) k_router_t(const float* __restrict__ af, const uint16_t* __restrict__ W, float* rl, int T) {
    const int t0 = blockIdx.x * RPT, e0 = blockIdx.y * RPE + (threadIdx.x >> 5) * 4, lane = threadIdx.x & 31;
    const int nt = min(RPT, T - t0);
    const float4* x[RPT];
#pragma unroll
    for (int k = 0; k < RPT; ++k) x[k] = reinterpret_cast<const float4*>(af + (size_t) (t0 + min(k, nt - 1)) * E);
    const uint4* w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = reinterpret_cast<const uint4*>(W + (size_t) (e0 + j) * E);
    float a[4][RPT] = {};
#pragma unroll 2
    for (int i = 0; i < E / 8 / 32; ++i) {
        const int g = lane + 32 * i;
        uint4 wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = __ldg(w[j] + g);
#pragma unroll
        for (int k = 0; k < RPT; ++k) {
            const float4 x0 = __ldg(x[k] + 2 * g), x1 = __ldg(x[k] + 2 * g + 1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned u[4] = {wv[j].x, wv[j].y, wv[j].z, wv[j].w};
                float t = a[j][k];
                t = __fmaf_rn(bfw(u[0], 0), x0.x, t); t = __fmaf_rn(bfw(u[0], 1), x0.y, t);
                t = __fmaf_rn(bfw(u[1], 0), x0.z, t); t = __fmaf_rn(bfw(u[1], 1), x0.w, t);
                t = __fmaf_rn(bfw(u[2], 0), x1.x, t); t = __fmaf_rn(bfw(u[2], 1), x1.y, t);
                t = __fmaf_rn(bfw(u[3], 0), x1.z, t); t = __fmaf_rn(bfw(u[3], 1), x1.w, t);
                a[j][k] = t;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < RPT; ++k) {
            const float z = dec::warp_sum(a[j][k]);
            if (lane == 0 && k < nt) rl[(size_t) (t0 + k) * NEXP + e0 + j] = z;
        }
}
// shared-expert gate logit (F32 2048-vector), one warp per token
__global__ void __launch_bounds__(256) k_shgate(const float* __restrict__ af, const float* __restrict__ g, float* shl, int T) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const float4* xr = reinterpret_cast<const float4*>(af + (size_t) t * E);
    float a = 0.f;
#pragma unroll 4
    for (int k = 0; k < E / 4 / 32; ++k) {
        const float4 w = __ldg(reinterpret_cast<const float4*>(g) + lane + 32 * k), x = xr[lane + 32 * k];
        a = __fmaf_rn(w.x, x.x, a); a = __fmaf_rn(w.y, x.y, a); a = __fmaf_rn(w.z, x.z, a); a = __fmaf_rn(w.w, x.w, a);
    }
    a = dec::warp_sum(a);
    if (lane == 0) shl[t] = a;
}
// top 8 of 256 by logit (ties: lower id), weights = softmax over the 8 picked logits (decode k_router), slot 8 =
// sigmoid(shared gate logit); forced ids by absolute position; one warp per token
__global__ void __launch_bounds__(256) k_topk8(const float* rl, const float* shl, const int* forced, const int* dpos, int il, int T,
                                               int* ids_out, float* wts_out) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    constexpr int PL = NEXP / 32;
    const float* lr = rl + (size_t) t * NEXP;
    float sel[PL];
#pragma unroll
    for (int j = 0; j < PL; ++j) sel[j] = lr[lane * PL + j];
    int ids[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY; int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < PL; ++j) if (sel[j] > bv) { bv = sel[j]; bi = lane * PL + j; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        ids[k] = bi;
#pragma unroll
        for (int j = 0; j < PL; ++j) if (lane * PL + j == bi) sel[j] = -INFINITY;
    }
    if (forced) {
        const int* f = forced + ((size_t) (*dpos + t) * NL + il) * TOPK;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) ids[k] = f[k];
    }
    if (lane == 0) {
        float l8[TOPK], mx = -INFINITY, sum = 0.f;
        for (int k = 0; k < TOPK; ++k) { l8[k] = lr[ids[k]]; mx = fmaxf(mx, l8[k]); }
        for (int k = 0; k < TOPK; ++k) { l8[k] = expf(__fsub_rn(l8[k], mx)); sum = __fadd_rn(sum, l8[k]); }
        for (int k = 0; k < TOPK; ++k) { ids_out[t * TOPK + k] = ids[k]; wts_out[t * NSLOT + k] = __fdiv_rn(l8[k], sum); }
        wts_out[t * NSLOT + TOPK] = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-shl[t])));
    }
}

// deterministic grouping of (token, slot) pairs by expert (g4_prefill.cuh k_group, NEXP = 256): pair order (token,
// then slot) within an expert; jobs of <= jb pairs, an expert's remainder of <= jt pairs in the tail list.
// perm[pos] = token, pidx[t * 8 + k] = pos.
constexpr int GRP_T = 1024;
__global__ void __launch_bounds__(GRP_T) k_group(const int* ids, int T, int jb, int jt, int* perm, int* pidx, int4* jobs, int* njobs, int4* tjobs) {
    __shared__ int cnt[NEXP], run[NEXP];
    __shared__ int wc[GRP_T / 32][NEXP];
    const int n = T * TOPK, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < NEXP) cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += GRP_T) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    if (tid == 0) {
        int a = 0, j = 0, jj = 0;
        for (int x = 0; x < NEXP; ++x) {
            const int c = cnt[x];
            int full = c / jb, rem = c % jb;
            if (rem > 0 && (jt == 0 || rem > jt)) { ++full; rem = 0; }
            for (int q = 0; q < full; ++q) jobs[j + q] = make_int4(x, a + q * jb, min(jb, c - q * jb), 0);
            if (rem > 0) tjobs[jj++] = make_int4(x, a + full * jb, rem, 0);
            run[x] = a; a += c; j += full;
        }
        njobs[0] = j; njobs[1] = jj;
    }
    for (int b = 0; b < n; b += GRP_T) {
        for (int x = tid; x < GRP_T / 32 * NEXP; x += GRP_T) (&wc[0][0])[x] = 0;
        __syncthreads();
        const int i = b + tid;
        const int e = i < n ? ids[i] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        const int rank = __popc(peers & ((1u << lane) - 1u));
        if (e >= 0 && rank == 0) wc[warp][e] = __popc(peers);
        __syncthreads();
        if (tid < NEXP) {
            int base = run[tid];
            for (int w = 0; w < GRP_T / 32; ++w) { const int c = wc[w][tid]; wc[w][tid] = base; base += c; }
            run[tid] = base;
        }
        __syncthreads();
        if (e >= 0) { const int pos = wc[warp][e] + rank; perm[pos] = i / TOPK; pidx[i] = pos; }
        __syncthreads();
    }
}

__global__ void k_pos_add(int* pos, int* rpos, int n) { *pos += n; *rpos += n; }
// the last residual row -> decode buffers: xdst = x, per-128-element partials of x^2 (as k_embed / k_mv_res emit them)
__global__ void __launch_bounds__(dec::NT_N) k_last_parts(const float* x, float* xdst, float* parts) {
    const int i = blockIdx.x * dec::NT_N + threadIdx.x;
    const float v = x[i];
    xdst[i] = v;
    const float p = dec::block_sum<dec::NT_N / 32>(v * v);
    if (threadIdx.x == 0) parts[blockIdx.x] = p;
}

// ---------------------------------------------------------------------------------------------- buffers
template <class T_> static T_* pf_alloc(size_t n, size_t& acc) { T_* p; CK(cudaMalloc(&p, n * sizeof(T_))); acc += n * sizeof(T_); return p; }
inline Buf& buf() {
    static Buf* b = nullptr;
    if (b) return *b;
    b = new Buf();
    const size_t T = PF_TMAX;
    size_t& a = b->bytes;
    b->x = pf_alloc<float>(T * E, a); b->ah = pf_alloc<half>(T * E, a); b->af = pf_alloc<float>(T * E, a);
    b->proj = pf_alloc<float>(T * PROJ_MAX, a); b->m = pf_alloc<float>(T * E, a);
    b->vf = pf_alloc<float>(T * GDN_VD, a); b->vh = pf_alloc<half>(T * GDN_VD, a); b->graw = pf_alloc<float>(T * GDN_VD, a);
    b->Q = pf_alloc<half>(T * ATT_H * ATT_D, a);
    b->rl = pf_alloc<float>(T * NEXP, a); b->shl = pf_alloc<float>(T, a);
    b->ids = pf_alloc<int>(T * TOPK, a); b->wts = pf_alloc<float>(T * NSLOT, a);
    b->perm = pf_alloc<int>(T * TOPK, a); b->pidx = pf_alloc<int>(T * TOPK, a);
    b->jobs = pf_alloc<int4>(MAXJOBS, a); b->njobs = pf_alloc<int>(2, a); b->tjobs = pf_alloc<int4>(NEXP, a);
    b->act = pf_alloc<half>(T * TOPK * FF, a); b->acts = pf_alloc<half>(T * FF, a);
    b->dout = pf_alloc<float>(T * TOPK * E, a);
    CK(cudaDeviceSynchronize());
    fprintf(stderr, "orn prefill: scratch %.1f MB for chunks of %d tokens\n", a / 1e6, PF_TMAX);
    return *b;
}

// ---------------------------------------------------------------------------------------------- one layer
// B.x / B.ah of T rows in; B.x updated, B.ah = RMSNorm(x) x next_norm (if non-null) out; the layer's state updated.
inline void layer(const Ctx& c, Buf& B, int il, int T, const float* next_norm, cudaStream_t s) {
    const Layer& L = c.m->L[il];
    const int ldp = L.proj_rows;
    Dbg& D = dbg();
    auto dump = [&](const char* n, const float* d, int len) { if (D.dump) { CK(cudaStreamSynchronize(s)); D.dump(n, il, d, T, len); } };
    for (int k = 0; k < L.nproj; ++k) pfg::dense(L.proj[k].w, E, B.ah, E, T, B.proj + L.proj[k].row0, ldp, s);
    if (D.proj_in) CK(cudaMemcpyAsync(B.proj, D.proj_in, (size_t) T * ldp * 4, cudaMemcpyDeviceToDevice, s));
    dump("proj", B.proj, ldp);
    float* vf = D.dump ? B.vf : nullptr;
    if (!L.attn) pfgdn::gdn_chunk(L.gdn, c.gst[il], B.proj, ldp, T, c.pos, B.dout, B.graw, B.vh, vf, s);
    else pfatt::attn_chunk(L.att, c.ast[il], B.proj, ldp, T, c.pos, c.rpos, B.Q, B.vh, vf, s);
    dump(L.attn ? "att_gated" : "lin_gated", B.vf, GDN_VD);
    pfg::dense(L.out, GDN_VD, B.vh, GDN_VD, T, B.m, E, s);
    dump("attn_out", B.m, E);
    k_res_norm<false><<<T, RT, 0, s>>>(B.m, nullptr, nullptr, nullptr, L.ffn_norm, B.x, B.ah, B.af);
    CK(cudaGetLastError());
    dump("attn_residual", B.x, E);
    dump("ffn_norm", B.af, E);
    k_router_t<<<dim3((T + RPT - 1) / RPT, NEXP / RPE), 128, 0, s>>>(B.af, L.router, B.rl, T);
    k_shgate<<<(T + 7) / 8, 256, 0, s>>>(B.af, L.sh_gate_inp, B.shl, T);
    k_topk8<<<(T + 7) / 8, 256, 0, s>>>(B.rl, B.shl, c.forced, c.pos, il, T, B.ids, B.wts);
    CK(cudaGetLastError());
    dump("router_logits", B.rl, NEXP);
    const int jb = pfg::bn_exp(T), jt = pfg::bn_tail(T) < jb ? pfg::bn_tail(T) : 0;
    k_group<<<1, GRP_T, 0, s>>>(B.ids, T, jb, jt, B.perm, B.pidx, B.jobs, B.njobs, B.tjobs);
    CK(cudaGetLastError());
    const int gx = (T * TOPK + jb - 1) / jb + NEXP;
    {   // routed gate | up (SwiGLU) -> act [pair][FF]
        pfg::GemmP g{};
        g.w = pfg::planes(L.gate); g.u = pfg::planes(L.up); g.dual = 1; g.M = 2 * FF; g.X = B.ah; g.ldx = E; g.gather = B.perm;
        g.jobs = B.jobs; g.njobs = B.njobs; g.rows_per_exp = FF; g.act = B.act; g.ldact = FF; g.epi = pfg::EPI_SWIGLU;
        g.shift = std::min(pfg::wshift(L.gate, E), pfg::wshift(L.up, E));
        pfg::gemm_any(E, L.gate.fmt, g, gx, jb, s);
        if (jt) { g.jobs = B.tjobs; g.njobs = B.njobs + 1; pfg::gemm_any(E, L.gate.fmt, g, NEXP, jt, s); }
    }
    pfg::dense_swiglu(L.sh_gate, L.sh_up, FF, B.ah, T, B.acts, s);
    {   // routed down -> dout [pair][E]
        pfg::GemmP g{};
        g.w = pfg::planes(L.down); g.M = E; g.X = B.act; g.ldx = FF;
        g.jobs = B.jobs; g.njobs = B.njobs; g.rows_per_exp = E; g.Y = B.dout; g.ldy = E; g.epi = pfg::EPI_F32;
        g.shift = pfg::wshift(L.down, FF);
        pfg::gemm_any(FF, L.down.fmt, g, gx, jb, s);
        if (jt) { g.jobs = B.tjobs; g.njobs = B.njobs + 1; pfg::gemm_any(FF, L.down.fmt, g, NEXP, jt, s); }
    }
    pfg::dense(L.sh_down, FF, B.acts, FF, T, B.m, E, s);
    k_res_norm<true><<<T, RT, 0, s>>>(B.m, B.dout, B.pidx, B.wts, next_norm, B.x, B.ah, nullptr);
    CK(cudaGetLastError());
    dump("l_out", B.x, E);
}

// embedding + all layers over T rows at positions *c.pos ..; B.x holds the residual rows afterwards. Positions are
// not advanced (the caller does that after the head).
inline void run(const Ctx& c, const int* d_toks, int T, cudaStream_t s) {
    Buf& B = buf();
    const Model& M = *c.m;
    if (M.tok_embd.fmt == ink::F_BF16) k_embed_norm<true><<<T, RT, 0, s>>>(d_toks, M.tok_embd, M.L[0].attn_norm, B.x, B.ah);
    else k_embed_norm<false><<<T, RT, 0, s>>>(d_toks, M.tok_embd, M.L[0].attn_norm, B.x, B.ah);
    CK(cudaGetLastError());
    if (dbg().dump) { CK(cudaStreamSynchronize(s)); dbg().dump("embd", -1, B.x, T, E); }
    for (int il = 0; il < NL; ++il) layer(c, B, il, T, il + 1 < NL ? M.L[il + 1].attn_norm : nullptr, s);
}

}  // namespace pf
}  // namespace orn
