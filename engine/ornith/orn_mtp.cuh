// orn_mtp.cuh — the MTP block (blk.40) of Ornith-1.5 as a drafter: forward pass (one entry per call, graph-capturable),
// `orn mtpcheck` (against llama.cpp's MTP dumps and the FP64 reference, MTP block + globals only), `orn mtpeval`
// (offline acceptance of drafts 1..3 against the model's own continuation, greedy and sampled) and `orn mtpbench`.
//
// One MTP entry (docs/ornith-spec.md §9) for the pair (h_in, y) at MTP cache index c and rope position p:
//   e = token_embd[y];  u = [rms_w(e; enorm) | rms_w(h_in; hnorm)] W_eh^T   (embedding half first)
//   u' = decoder layer on u (gated GQA attention with the MTP block's own KV cache, MoE + gated shared expert)
//   M = rms_w(u'; shared_head_norm);  logits = M head^T (trunk head)
// h_in of a round's first draft = the trunk's output-normed state of the last committed position; chained drafts take
// M of the previous entry (llama.cpp and vLLM agree). Positions: the pair (H_t, x_{t+1}) has rope position t + 1 (the
// position of the embedded token). Cache index: t (no zero row) or t + 1 with llama.cpp's extra first entry (zero
// hidden, x_0) at index 0 (`zr`). The MTP cache is positional like the trunk's: an entry written by a draft that is
// later rejected is overwritten by the real entry of that index before anything reads it.
#pragma once
#include <array>
#include <memory>
#include <functional>

namespace orn {

// ------------------------------------------------------------------------------------------ kernels
// MTP input: e is in x (embedding kernel); cat = [rms_w(e; enorm) | rms_w(h_in; hnorm)] as f32 [2E] and q8_1 (K = 2E);
// x = 0 afterwards (eh_proj adds into it). h_in == nullptr: zero hidden (llama.cpp's first entry). One block of 1024.
__global__ void __launch_bounds__(1024) k_mtp_in(float* x, const float* __restrict__ h_in, const float* __restrict__ enorm,
                                                 const float* __restrict__ hnorm, float* catf, int8_t* actC) {
    const int t = threadIdx.x;
    float e[2], h[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) { e[k] = x[t + 1024 * k]; h[k] = h_in ? h_in[t + 1024 * k] : 0.f; }
    __shared__ float se[32], sh[32], rs[2];
    float a = e[0] * e[0] + e[1] * e[1], b = h[0] * h[0] + h[1] * h[1];
    a = warp_sum(a); b = warp_sum(b);
    if ((t & 31) == 0) { se[t >> 5] = a; sh[t >> 5] = b; }
    __syncthreads();
    if (t == 0) {
        float A = 0.f, B = 0.f;
        for (int i = 0; i < 32; ++i) { A += se[i]; B += sh[i]; }
        rs[0] = rsqrtf(A / (float) E + EPS); rs[1] = rsqrtf(B / (float) E + EPS);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = t + 1024 * k;
        const float en = e[k] * rs[0] * enorm[i], hn = h[k] * rs[1] * hnorm[i];
        catf[i] = en; catf[E + i] = hn;
        x[i] = 0.f;
        q8_group(actC, 2 * E, (t >> 5) + 32 * k, en);
        q8_group(actC, 2 * E, E / 32 + (t >> 5) + 32 * k, hn);
    }
}

// BF16 experts (the MTP block of the native FP8 file is BF16): as k_ffn_gu_f8 / k_ffn_dn_f8 with BF16 tiles
template <int NW>
__global__ void __launch_bounds__(NW * 32) k_ffn_gu_bf(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ xin, const int* ids, float* actDf) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, 2>()];
    __shared__ float out[32];
    const int slot = blockIdx.y;
    const bool sh = slot == TOPK;
    const long r0 = (sh ? 0 : (long) ids[slot] * FF) + blockIdx.x * 16;
    const wf8::BFW wt[2] = {bfw(sh ? gs : g), bfw(sh ? us : u)};
    const long rr[2] = {r0, r0};
    wf8::mv_block_bf16<E, NW, 2, 1, BF_SPLIT>(wt, rr, xin, E, red, out);
    if (threadIdx.x < 16) actDf[slot * FF + blockIdx.x * 16 + threadIdx.x] = silu(out[threadIdx.x]) * out[16 + threadIdx.x];
}
template <int NW>
__global__ void __launch_bounds__(NW * 32) k_ffn_dn_bf(WQ d, WQ ds, const float* __restrict__ actDf, const int* ids, const float* wts,
                                                       float* __restrict__ m, float* __restrict__ x, float* parts) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, 1>()];
    __shared__ float out[16];
    const long row0 = (long) blockIdx.x * 16;
    float acc = 0.f;
    for (int sl = 0; sl < NSLOT; ++sl) {
        const bool sh = sl == TOPK;
        wf8::mv_block_bf16<FF, NW, 1, 1, BF_SPLIT>(bfw(sh ? ds : d), (sh ? 0 : (long) ids[sl] * E) + row0, actDf + sl * FF, FF, red, out);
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

__global__ void k_set2(int* a, int va, int* b, int vb) { *a = va; *b = vb; }

// ------------------------------------------------------------------------------------------ one decoder layer
// The trunk's per-layer body (Engine::enqueue_token) on a given scratch set, layer and KV cache (attention layers and
// the MTP block; GDN layers too, for completeness). Formats as the trunk accepts them, plus BF16 experts.
struct LayerCtx {
    const Layer* L; int il;
    Scr* s; GdnState* g; AttState* a;
    void *gdn_scr, *att_scr;
    bool out_q8;
    cudaStream_t st;
};
inline void enqueue_layer(const LayerCtx& c, const float*& parts, int& nparts, const std::function<void(const char*, const float*, int)>& probe,
                          const std::function<void()>& after_router = nullptr) {
    const Layer& L = *c.L; Scr& s = *c.s; cudaStream_t st = c.st;
    auto P = [&](const char* n, const float* d, int len) { if (probe) probe(n, d, len); };
    const bool pf32 = L.proj[0].w.fmt == F_BF16 || L.proj[0].w.fmt == F_F8;
    k_norm<<<N_B, NT_N, 0, st>>>(s.x, parts, nparts, L.attn_norm, s.actE, s.xnf);
    CK(cudaGetLastError());
    P("attn_norm", s.xnf, E);
    if (pf32) {
        for (int k = 0; k < L.nproj; ++k) mv_e(L.proj[k].w, s.xnf, s.proj + L.proj[k].row0, st);
    } else {
        SegP Pp{}; Pp.nseg = L.nproj; Pp.a = s.actE; Pp.y = s.proj;
        int nb = 0;
        for (int k = 0; k < L.nproj; ++k) { Pp.blk0[k] = nb; Pp.row0[k] = L.proj[k].row0; Pp.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
        Pp.blk0[L.nproj] = nb;
        k_mv_seg<<<nb, SEG_NW * 32, 0, st>>>(Pp);
    }
    CK(cudaGetLastError());
    P("proj", s.proj, L.proj_rows);
    if (!L.attn) {
        GdnIO io; io.pos = s.pos; io.proj = s.proj; io.out_q8 = s.actV; io.out_f32 = s.vf; io.scratch = c.gdn_scr; io.layer = c.il;
        gdn_enqueue(L.gdn, *c.g, io, st);
    } else {
        AttIO io; io.pos = s.pos; io.rpos = s.rpos; io.proj = s.proj; io.out_q8 = s.actV; io.out_f32 = s.vf; io.scratch = c.att_scr; io.layer = c.il;
        attn_enqueue(L.att, *c.a, io, st);
    }
    CK(cudaGetLastError());
    P("att_gated", s.vf, GDN_VD);
    int nout = c.out_q8 ? E / 8 : OF_BLOCKS;
    if (L.out.fmt == F_BF16) { k_out_w<GDN_VD, NW_OUT, false><<<OUTW_BLOCKS, NW_OUT * 32, 0, st>>>(L.out, s.vf, s.m, s.x, s.partB); nout = OUTW_BLOCKS; }
    else if (L.out.fmt == F_F8) { k_out_w<GDN_VD, NW_OUT, true><<<OUTW_BLOCKS, NW_OUT * 32, 0, st>>>(L.out, s.vf, s.m, s.x, s.partB); nout = OUTW_BLOCKS; }
    else if (L.out.fmt == F_Q8_0) {
        auto f = mv::FQ8<GDN_VD>::mk(L.out.p[0], L.out.p[1], 0, 0);
        k_mv_res<mv::FQ8<GDN_VD>, GDN_VD, 8><<<E / 8, 256, 0, st>>>(f, s.actV, s.m, s.x, s.partB); nout = E / 8;
    } else if (c.out_q8) {
        auto f = mv::FQ4K<GDN_VD>::mk(L.out.p[0], L.out.p[1], 0, 0);
        k_mv_res<mv::FQ4K<GDN_VD>, GDN_VD, 8><<<E / 8, 256, 0, st>>>(f, s.actV, s.m, s.x, s.partB);
    } else {
        k_mv_res_f32<GDN_VD, OF_NW, OF_R><<<OF_BLOCKS, OF_NW * 32, 0, st>>>(L.out, s.vf, s.m, s.x, s.partB);
    }
    CK(cudaGetLastError());
    P("attn_out", s.m, E);
    P("attn_residual", s.x, E);
    k_norm<<<N_B, NT_N, 0, st>>>(s.x, s.partB, nout, L.ffn_norm, s.actE, s.xnf);
    P("ffn_norm", s.xnf, E);
    k_router<<<RT_BLOCKS, RT_NW * 32, 0, st>>>(s, L.router, L.sh_gate_inp, c.il);
    CK(cudaGetLastError());
    if (after_router) after_router();
    if (L.gate.fmt == F_F8 || L.gate.fmt == F_BF16) {
        if (L.gate.fmt == F_F8) {
            k_ffn_gu_f8<NW_GU><<<dim3(FF / 16, NSLOT), NW_GU * 32, 0, st>>>(L.gate, L.up, L.sh_gate, L.sh_up, s.xnf, s.ids, s.actDf);
            CK(cudaGetLastError());
            if (ffn_serial()) k_ffn_dn_f8<NW_DN><<<E / 16, NW_DN * 32, 0, st>>>(L.down, L.sh_down, s.actDf, s.ids, s.wts, s.m, s.x, s.partA);
            else {
                k_ffn_dn_f8_slots<NW_DN><<<dim3(E / 16, NSLOT), NW_DN * 32, 0, st>>>(L.down, L.sh_down, s.actDf, s.ids, s.dnS);
                k_ffn_dn_sum<<<E / 16, 32, 0, st>>>(s.dnS, s.wts, s.m, s.x, s.partA);
            }
        } else {
            k_ffn_gu_bf<NW_GU><<<dim3(FF / 16, NSLOT), NW_GU * 32, 0, st>>>(L.gate, L.up, L.sh_gate, L.sh_up, s.xnf, s.ids, s.actDf);
            CK(cudaGetLastError());
            k_ffn_dn_bf<NW_DN><<<E / 16, NW_DN * 32, 0, st>>>(L.down, L.sh_down, s.actDf, s.ids, s.wts, s.m, s.x, s.partA);
        }
        CK(cudaGetLastError());
        nparts = E / 16;
    } else {
        with_fmt<E>(L.gate, [&](auto g) {
            using F = decltype(g);
            const F u = F::mk(L.up.p[0], L.up.p[1], L.up.p[2], L.up.p[3]);
            const F gs = F::mk(L.sh_gate.p[0], L.sh_gate.p[1], L.sh_gate.p[2], L.sh_gate.p[3]);
            const F us = F::mk(L.sh_up.p[0], L.sh_up.p[1], L.sh_up.p[2], L.sh_up.p[3]);
            k_ffn_gu<F, FF><<<dim3(FF / 32, NSLOT), GU_NW * 32, 0, st>>>(g, u, gs, us, s.actE, s.ids, s.actD);
        });
        CK(cudaGetLastError());
        const WQ& ds = L.sh_down;
        with_fmt<FF>(L.down, [&](auto d) {
            using F = decltype(d);
            constexpr int RPW = mv::rpw_for(F::CPR);
            nparts = E / (8 * RPW);
            const F dsh = F::mk(ds.p[0], ds.p[1], ds.p[2], ds.p[3]);
            k_ffn_dn<F, FF, 8><<<nparts, 256, 0, st>>>(d, dsh, s.actD, s.ids, s.wts, s.m, s.x, s.partA);
        });
        CK(cudaGetLastError());
    }
    parts = s.partA;
    P("ffn_out", s.m, E);
    P("l_out", s.x, E);
}


// cudaMemset runs on the legacy stream and the engine streams are non-blocking: synchronize before anything uses it
template <class T> static T* zalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); CK(cudaDeviceSynchronize()); return p; }

// ------------------------------------------------------------------------------------------ draft head
// The trunk head is 87 % of a draft entry's bytes. A draft head only changes which tokens are proposed (verification
// uses the trunk's own head), so any approximation is lossless: rows = a vocabulary subset (ids ranked by token
// frequency, the first N) in a requantized format built on the GPU at load:
//   q6k  rows gathered from the Q6_K head unchanged (4-bit file only)
//   q8   Q8_0 (32 values, d = amax / 127), from the dequantized head rows (Q6_K or BF16)
//   q5   Q5_0 (ggml quantize_row_q5_0_ref), same source
// Logits of the subset -> argmax mapped back to the vocabulary id; for sampled drafts the subset logits are scattered
// into a full-vocabulary row with -inf elsewhere (q = 0 outside the subset; the lossless rule needs nothing else).
enum { DH_FULL = 0, DH_Q6K = 1, DH_Q8 = 2, DH_Q5 = 3, DH_Q4 = 4 };   // DH_Q4: IQ4_NL (4.5 bits)
__constant__ float c_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ __forceinline__ void head_row32(const WQ& h, long row, int kc, float (&w)[32]) {
    if (h.fmt == F_BF16) {
        const uint16_t* p = (const uint16_t*) h.p[0] + row * E + kc * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) w[j] = bf2f(p[j]);
    } else {
        const auto f = mv::FQ6K<E>::mk(h.p[0], h.p[1], h.p[2], h.p[3]);
        typename mv::FQ6K<E>::R r;
        f.template load<false>(row, kc, r);
        mv::FQ6K<E>::deq32(r, kc, w);
    }
}
// grid N, block E / 32 (one chunk per thread)
__global__ void k_dh_build(WQ h, const int* ids, int fmt, void* p0, void* p1, void* p2) {
    const int j = blockIdx.x, kc = threadIdx.x;
    const long row = ids[j];
    if (fmt == DH_Q6K) {   // plane copy: ql 16 B, qh 8 B, sc 2 B per chunk, d per 256
        const uint8_t* ql = (const uint8_t*) h.p[0]; const uint8_t* qh = (const uint8_t*) h.p[1];
        const uint8_t* sc = (const uint8_t*) h.p[2]; const half* d = (const half*) h.p[3];
        for (int b = 0; b < 16; ++b) ((uint8_t*) p0)[(size_t) j * (E / 2) + kc * 16 + b] = ql[row * (E / 2) + kc * 16 + b];
        for (int b = 0; b < 8; ++b) ((uint8_t*) p1)[(size_t) j * (E / 4) + kc * 8 + b] = qh[row * (E / 4) + kc * 8 + b];
        for (int b = 0; b < 2; ++b) ((uint8_t*) p2)[(size_t) j * (E / 16) + kc * 2 + b] = sc[row * (E / 16) + kc * 2 + b];
        (void) d;   // the d plane: k_dh_build_q6d
        return;
    }
    float w[32];
    head_row32(h, row, kc, w);
    float amax = 0.f, vmax = 0.f;
    for (int i = 0; i < 32; ++i) if (fabsf(w[i]) > amax) { amax = fabsf(w[i]); vmax = w[i]; }
    if (fmt == DH_Q8) {
        const float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f;
        int8_t* q = (int8_t*) p0 + (size_t) j * E + kc * 32;
        for (int i = 0; i < 32; ++i) q[i] = (int8_t) roundf(w[i] * id);
        ((half*) p1)[(size_t) j * (E / 32) + kc] = __float2half_rn(dd);
    } else if (fmt == DH_Q4) {   // IQ4_NL: best of 15 scales around amax / 127 by squared error; byte i = value i | value i+16 << 4
        float best = INFINITY, bd = 0.f;
        for (int k = -7; k <= 7; ++k) {
            const float dd = amax ? vmax / (-127.f + 2.f * k) : 0.f;
            if (dd == 0.f) { if (best == INFINITY) { best = 0.f; bd = 0.f; } continue; }
            float err = 0.f;
            for (int i = 0; i < 32; ++i) {
                const float x = w[i] / dd;
                int bi = 0; float be = fabsf(x - c_iq4nl[0]);
                for (int q = 1; q < 16; ++q) { const float e2 = fabsf(x - c_iq4nl[q]); if (e2 < be) { be = e2; bi = q; } }
                const float r = w[i] - dd * c_iq4nl[bi];
                err += r * r;
            }
            if (err < best) { best = err; bd = dd; }
        }
        uint8_t* qs = (uint8_t*) p0 + (size_t) j * (E / 2) + kc * 16;
        for (int i = 0; i < 16; ++i) {
            int b0 = 0, b1 = 0;
            if (bd != 0.f) {
                float e0 = INFINITY, e1 = INFINITY;
                for (int q = 0; q < 16; ++q) {
                    const float a0 = fabsf(w[i] / bd - c_iq4nl[q]), a1 = fabsf(w[i + 16] / bd - c_iq4nl[q]);
                    if (a0 < e0) { e0 = a0; b0 = q; }
                    if (a1 < e1) { e1 = a1; b1 = q; }
                }
            } else { b0 = b1 = 8; }
            qs[i] = (uint8_t) (b0 | (b1 << 4));
        }
        ((half*) p1)[(size_t) j * (E / 32) + kc] = __float2half_rn(bd);
    } else {   // Q5_0
        const float dd = vmax / -16.f, id = dd ? 1.f / dd : 0.f;
        uint32_t qhb = 0;
        uint8_t* qs = (uint8_t*) p0 + ((size_t) j * (E / 32) + kc) * 16;
        for (int i = 0; i < 16; ++i) {
            const int x0 = min(31, (int) (w[i] * id + 16.5f)), x1 = min(31, (int) (w[i + 16] * id + 16.5f));
            qs[i] = (uint8_t) ((x0 & 0xF) | ((x1 & 0xF) << 4));
            qhb |= ((uint32_t) ((x0 & 0x10) >> 4)) << i;
            qhb |= ((uint32_t) ((x1 & 0x10) >> 4)) << (i + 16);
        }
        ((uint32_t*) p1)[(size_t) j * (E / 32) + kc] = qhb;
        ((half*) p2)[(size_t) j * (E / 32) + kc] = __float2half_rn(dd);
    }
}
__global__ void k_dh_build_q6d(WQ h, const int* ids, int N, half* dst) {   // Q6_K d plane (one half per 256 values)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N * (E / 256)) dst[i] = ((const half*) h.p[3])[(long) ids[i / (E / 256)] * (E / 256) + i % (E / 256)];
}
template <class F>
__global__ void __launch_bounds__(HEAD_NW * 32) k_dh_head(F f, const int8_t* a, float* __restrict__ y, int N) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int row0 = (blockIdx.x * HEAD_NW + (threadIdx.x >> 5)) * RPW;
    if (row0 >= N) return;
    float out[RPW];
    mv::warp_rows<F, E, RPW>(f, row0, mv::Act<E>{a}, out);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i) if (lane == i && row0 + i < N) y[row0 + i] = out[i];
}
// argmax over the N subset logits (ties: lower vocabulary id), mapped to the id; pred, tok (feed), pos / rpos += 1
__global__ void __launch_bounds__(1024) k_dh_argmax(const float* __restrict__ y, const int* __restrict__ ids, int N, Scr s, int feed) {
    const int t = threadIdx.x;
    float v = -INFINITY; int id = 1 << 30;
    for (int j = t; j < N; j += 1024) { const float x = y[j]; const int k = ids[j]; if (x > v || (x == v && k < id)) { v = x; id = k; } }
    __shared__ float sv[32]; __shared__ int si[32];
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, id, o);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if ((t & 31) == 0) { sv[t >> 5] = v; si[t >> 5] = id; }
    __syncthreads();
    if (t == 0) {
        for (int w = 1; w < 32; ++w) if (sv[w] > v || (sv[w] == v && si[w] < id)) { v = sv[w]; id = si[w]; }
        *s.pred = id;
        if (feed) *s.tok = id;
        *s.pos += 1; *s.rpos += 1;
    }
}
__global__ void k_dh_scatter(const float* __restrict__ y, const int* __restrict__ ids, int N, float* full) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < VOCAB) full[i] = -INFINITY;
}
__global__ void k_dh_scatter2(const float* __restrict__ y, const int* __restrict__ ids, int N, float* full) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < N) full[ids[j]] = y[j];
}

struct DraftHead {
    int fmt = DH_FULL, N = 0;
    int* ids = nullptr;          // [N] vocabulary ids of the rows
    void* p[4] = {nullptr, nullptr, nullptr, nullptr};
    float* y = nullptr;          // [N] subset logits
    size_t bytes = 0;            // device memory of the weights
    bool scatter = false;        // also write the full-vocabulary row (-inf outside the subset) to s.logits
    // rank: vocabulary ids in rank order (most frequent first); the first N are kept (sorted by id for locality)
    void build(const WQ& head, int f, int n, const std::vector<int>& rank, cudaStream_t st) {
        fmt = f; N = std::min(n, VOCAB);
        if (fmt == DH_FULL) return;
        if (fmt == DH_Q6K && head.fmt != F_Q6_K) { fprintf(stderr, "draft head q6k needs a Q6_K head\n"); exit(1); }
        std::vector<int> v;
        std::vector<char> seen(VOCAB, 0);
        for (int x : rank) if (x >= 0 && x < VOCAB && !seen[x] && (int) v.size() < N) { v.push_back(x); seen[x] = 1; }
        for (int x = 0; x < VOCAB && (int) v.size() < N; ++x) if (!seen[x]) { v.push_back(x); seen[x] = 1; }
        std::sort(v.begin(), v.end());
        ids = zalloc<int>(N); CK(cudaMemcpy(ids, v.data(), (size_t) N * 4, cudaMemcpyHostToDevice));
        size_t b[4];
        ink::plane_bytes(fmt == DH_Q6K ? F_Q6_K : fmt == DH_Q8 ? F_Q8_0 : fmt == DH_Q4 ? F_IQ4_NL : F_Q5_0, N, E, b);
        bytes = 0;
        for (int i = 0; i < 4; ++i) if (b[i]) { p[i] = zalloc<uint8_t>(b[i]); bytes += b[i]; }
        y = zalloc<float>(N);
        k_dh_build<<<N, E / 32, 0, st>>>(head, ids, fmt, p[0], p[1], p[2]);
        if (fmt == DH_Q6K) k_dh_build_q6d<<<(N * (E / 256) + 255) / 256, 256, 0, st>>>(head, ids, N, (half*) p[3]);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));
        fprintf(stderr, "draft head: %s, %d rows, %.1f MB\n", fmt == DH_Q6K ? "Q6_K rows" : fmt == DH_Q8 ? "Q8_0" : fmt == DH_Q4 ? "IQ4_NL" : "Q5_0", N, bytes / 1e6);
    }
    // s.actE = q8_1 of M: subset logits -> pred / tok / pos as k_argmax does
    void enqueue(Scr& s, int feed, cudaStream_t st) {
        const int rpb = HEAD_NW;   // rows per block (RPW 1 for K = 2048 in all three formats)
        const int nb = (N + rpb - 1) / rpb;
        if (fmt == DH_Q6K) k_dh_head<<<nb, HEAD_NW * 32, 0, st>>>(mv::FQ6K<E>::mk(p[0], p[1], p[2], p[3]), s.actE, y, N);
        else if (fmt == DH_Q8) k_dh_head<<<nb, HEAD_NW * 32, 0, st>>>(mv::FQ8<E>::mk(p[0], p[1], 0, 0), s.actE, y, N);
        else if (fmt == DH_Q4) k_dh_head<<<nb, HEAD_NW * 32, 0, st>>>(mv::FIQ4NL<E>::mk(p[0], p[1], 0, 0), s.actE, y, N);
        else k_dh_head<<<nb, HEAD_NW * 32, 0, st>>>(mv::FQ50<E>::mk(p[0], p[1], p[2], 0), s.actE, y, N);
        CK(cudaGetLastError());
        if (scatter) {
            k_dh_scatter<<<(VOCAB + 255) / 256, 256, 0, st>>>(y, ids, N, s.logits);
            k_dh_scatter2<<<(N + 255) / 256, 256, 0, st>>>(y, ids, N, s.logits);
        }
        k_dh_argmax<<<1, 1024, 0, st>>>(y, ids, N, s, feed);
        CK(cudaGetLastError());
    }
};
static std::vector<int> read_i32(const std::string& p) { auto v = read_file(p); std::vector<int> r(v.size() / 4); memcpy(r.data(), v.data(), v.size()); return r; }
// --dh q6k|q8|q5|full --dh-n N --dh-rank FILE (ids in rank order; default: id order)
inline void dh_from_args(DraftHead& dh, const Model& m, const Args& a, cudaStream_t st) {
    const std::string f = a.str("dh", "full");
    const int fmt = f == "q6k" ? DH_Q6K : f == "q8" ? DH_Q8 : f == "q5" ? DH_Q5 : f == "q4" ? DH_Q4 : DH_FULL;
    std::vector<int> rank;
    if (a.has("dh-rank")) rank = read_i32(a.str("dh-rank"));
    dh.build(m.head, fmt, (int) a.num("dh-n", VOCAB), rank, st);
}
// ------------------------------------------------------------------------------------------ the MTP drafter

inline void alloc_scr(Scr& s) {
    s.pos = zalloc<int>(1); s.rpos = zalloc<int>(1); s.tok = zalloc<int>(1); s.pred = zalloc<int>(1);
    s.x = zalloc<float>(E);
    s.partA = zalloc<float>(MAX_PARTS); s.partB = zalloc<float>(MAX_PARTS);
    s.actE = zalloc<int8_t>(ACT_E); s.xnf = zalloc<float>(E);
    s.proj = zalloc<float>(PROJ_MAX);
    s.actV = zalloc<int8_t>(ACT_V); s.vf = zalloc<float>(GDN_VD);
    s.m = zalloc<float>(E);
    s.logit_r = zalloc<float>(NEXP + 1);
    s.ids = zalloc<int>(TOPK); s.wts = zalloc<float>(NSLOT); s.ticket = zalloc<int>(4);
    s.actD = zalloc<int8_t>(NSLOT * ACT_D); s.actDf = zalloc<float>(NSLOT * FF); s.dnS = zalloc<float>(NSLOT * E);
    s.hout = zalloc<float>(E); s.logits = zalloc<float>(VOCAB);
    s.bmax = zalloc<float>(AM_BLOCKS); s.bidx = zalloc<int>(AM_BLOCKS);
    s.forced = nullptr;
}

struct Mtp {
    const Model* m = nullptr;
    cudaStream_t st{};
    Scr s{};                         // own scratch: s.pos = cache index, s.rpos = rope position, s.tok = token, s.hout = M
    AttState ast{};
    void* att_scr = nullptr;
    float* catf = nullptr; int8_t* actC = nullptr;
    int max_ctx = 0;
    bool out_q8 = true;
    std::function<void(const char*, const float*, int)> probe;   // eager checks only
    cudaGraphExec_t g_ext = nullptr, g_chain = nullptr;
    const float* h_ext = nullptr;    // h_in of g_ext (the trunk's output-normed state)
    DraftHead* dh = nullptr;         // cheap draft head (nullptr / DH_FULL: the trunk head)

    void init(const Model& mm, int ctx, cudaStream_t stream) {
        m = &mm; st = stream; max_ctx = ctx;
        const Layer& L = m->L[MTP_LAYER];
        if (!L.attn || !L.router || !m->mtp_enorm || !m->mtp_eh.p[0]) { fprintf(stderr, "mtp: blk.40 not loaded (load mask)\n"); exit(1); }
        alloc_scr(s);
        ast.k = zalloc<half>((size_t) ctx * ATT_KV * ATT_D); ast.v = zalloc<half>((size_t) ctx * ATT_KV * ATT_D); ast.max_ctx = ctx;
        att_scr = zalloc<uint8_t>(attn_scratch_bytes());
        catf = zalloc<float>(2 * E); actC = zalloc<int8_t>(q8_bytes(2 * E));
        const int ef = m->mtp_eh.fmt;
        if (!(ef == F_Q4_K || ef == F_Q8_0 || ef == F_BF16)) { fprintf(stderr, "mtp: eh_proj format %s not supported\n", fmt_name(ef)); exit(1); }
        fprintf(stderr, "mtp: eh %s, attn proj %s, experts %s / %s, KV %.1f MB (ctx %d)\n", fmt_name(ef), fmt_name(L.proj[0].w.fmt),
                fmt_name(L.gate.fmt), fmt_name(L.down.fmt), 2.0 * ctx * ATT_KV * ATT_D * 2 / 1e6, ctx);
    }
    void P(const char* n, const float* d, int len) { if (probe) probe(n, d, len); }

    // one entry: (h_in, s.tok) at cache s.pos, rope s.rpos -> s.hout (M), s.logits, s.pred; feed: s.tok = pred;
    // pos, rpos += 1. head = false: no head (catch-up entries), pos / rpos still advance.
    void enqueue(const float* h_in, bool head = true, bool feed = true) {
        if (m->tok_embd.fmt == F_BF16) k_embed_bf16<<<N_B, NT_N, 0, st>>>(s, (const uint16_t*) m->tok_embd.p[0]);
        else k_embed<<<N_B, NT_N, 0, st>>>(s, m->tok_embd);
        CK(cudaGetLastError());
        P("embd", s.x, E);
        k_mtp_in<<<1, 1024, 0, st>>>(s.x, h_in, m->mtp_enorm, m->mtp_hnorm, catf, actC);
        CK(cudaGetLastError());
        P("enorm", catf, E);
        P("hnorm", catf + E, E);
        const WQ& eh = m->mtp_eh;
        const float* parts = s.partB; int nparts;
        if (eh.fmt == F_BF16) { k_out_w<2 * E, NW_OUT, false><<<OUTW_BLOCKS, NW_OUT * 32, 0, st>>>(eh, catf, s.m, s.x, s.partB); nparts = OUTW_BLOCKS; }
        else if (eh.fmt == F_Q8_0) { auto f = mv::FQ8<2 * E>::mk(eh.p[0], eh.p[1], 0, 0); k_mv_res<mv::FQ8<2 * E>, 2 * E, 8><<<E / 8, 256, 0, st>>>(f, actC, s.m, s.x, s.partB); nparts = E / 8; }
        else { auto f = mv::FQ4K<2 * E>::mk(eh.p[0], eh.p[1], 0, 0); k_mv_res<mv::FQ4K<2 * E>, 2 * E, 8><<<E / 8, 256, 0, st>>>(f, actC, s.m, s.x, s.partB); nparts = E / 8; }
        CK(cudaGetLastError());
        P("eh_proj", s.x, E);
        LayerCtx c{&m->L[MTP_LAYER], MTP_LAYER, &s, nullptr, &ast, nullptr, att_scr, out_q8, st};
        enqueue_layer(c, parts, nparts, probe);
        k_norm<<<N_B, NT_N, 0, st>>>(s.x, parts, nparts, m->mtp_shead_norm, s.actE, s.hout);
        CK(cudaGetLastError());
        P("shared_head_norm", s.hout, E);
        if (!head) { k_advance<<<1, 1, 0, st>>>(s.pos, s.rpos); CK(cudaGetLastError()); return; }
        if (dh && dh->fmt != DH_FULL) { dh->enqueue(s, feed ? 1 : 0, st); return; }
        if (m->head.fmt == F_BF16) {
            wf8::k_mv_bf16<E, NW_HEAD, 1, 1, BF_SPLIT><<<VOCAB / 16, NW_HEAD * 32, 0, st>>>(bfw(m->head), s.hout, E, s.logits, 0);
        } else {
            auto f = mv::FQ6K<E>::mk(m->head.p[0], m->head.p[1], m->head.p[2], m->head.p[3]);
            const int rows_per_block = HEAD_NW * mv::rpw_for(E / 32);
            k_head<mv::FQ6K<E>><<<(VOCAB + rows_per_block - 1) / rows_per_block, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits);
        }
        CK(cudaGetLastError());
        k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, feed ? 1 : 0, 1);
        CK(cudaGetLastError());
    }
    void set_pos(int cache, int rope) { k_set2<<<1, 1, 0, st>>>(s.pos, cache, s.rpos, rope); CK(cudaGetLastError()); }
    void set_tok(int tok) { CK(cudaMemcpyAsync(s.tok, &tok, 4, cudaMemcpyHostToDevice, st)); }
    // graphs: g_ext = first draft of a round (h_in = h_ext, the trunk's state), g_chain = chained draft (h_in = M)
    void capture(const float* hext) {
        h_ext = hext;
        // warm-up (attributes, lazy loading) outside the capture, at the current position
        enqueue(h_ext); CK(cudaStreamSynchronize(st));
        for (int k = 0; k < 2; ++k) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            enqueue(k == 0 ? h_ext : s.hout);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(k == 0 ? &g_ext : &g_chain, g, 0));
            size_t n = 0; CK(cudaGraphGetNodes(g, nullptr, &n));
            if (k == 0) fprintf(stderr, "mtp graph: %zu kernels per draft\n", n);
            CK(cudaGraphDestroy(g));
        }
    }
};

// ------------------------------------------------------------------------------------------ host helpers
static std::vector<double> read_rows_any(const std::string& p) {   // .f64 or .f32
    auto v = read_file(p);
    std::vector<double> r;
    if (p.size() > 4 && p.substr(p.size() - 4) == ".f64") { r.resize(v.size() / 8); memcpy(r.data(), v.data(), v.size()); }
    else { r.resize(v.size() / 4); const float* f = (const float*) v.data(); for (size_t i = 0; i < r.size(); ++i) r[i] = f[i]; }
    return r;
}
// rel RMS of rows: per row ||a - b|| / ||b||, worst and aggregate
struct RelStat { double worst = 0, agg_num = 0, agg_den = 0; int worst_row = -1, n = 0; };
static void rel_add(RelStat& st, const float* a, const double* b, int len, int row) {
    double num = 0, den = 0;
    for (int i = 0; i < len; ++i) { const double d = a[i] - b[i]; num += d * d; den += b[i] * b[i]; }
    const double r = std::sqrt(num / std::max(den, 1e-300));
    if (r > st.worst) { st.worst = r; st.worst_row = row; }
    st.agg_num += num; st.agg_den += den; ++st.n;
}
// KLD(ref || eng) of two logit rows, top-1 agreement
static double kld_row(const float* eng, const double* ref, int n, bool& top_eq) {
    double mr = -1e300, me = -1e300; int ar = 0, ae = 0;
    for (int i = 0; i < n; ++i) { if (ref[i] > mr) { mr = ref[i]; ar = i; } if (eng[i] > me) { me = eng[i]; ae = i; } }
    double zr = 0, ze = 0;
    for (int i = 0; i < n; ++i) { zr += std::exp(ref[i] - mr); ze += std::exp((double) eng[i] - me); }
    const double lzr = std::log(zr), lze = std::log(ze);
    double k = 0;
    for (int i = 0; i < n; ++i) {
        const double lp = ref[i] - mr - lzr, lq = (double) eng[i] - me - lze;
        k += std::exp(lp) * (lp - lq);
    }
    top_eq = ar == ae;
    return k;
}

// ------------------------------------------------------------------------------------------ orn mtpcheck
// The MTP block alone (blk.40 + globals, ~1.3 GB), fed a reference's trunk states:
//   --tokens T.i32 --hin H.(f64|f32) [--zero-row]      entries: zero row (0, x_0) at 0 and (H_t, x_{t+1}) at t + 1, or
//                                                       (H_t, x_{t+1}) at cache t, rope t + 1
//   --ref DIR --ref-kind fp64|llama --ref-off K         reference outputs; reference row r = entry r + K
//   --force F.i32                                       MTP expert ids per entry (rows = entries)
static int cmd_mtpcheck(const Args& a) {
    apply_flags(a);
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, 1ull << MTP_LAYER, true);
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto tv = read_file(a.str("tokens"));
    std::vector<int> toks(tv.size() / 4); memcpy(toks.data(), tv.data(), tv.size());
    const std::vector<double> H = read_rows_any(a.str("hin"));
    const int T = (int) toks.size();
    if ((int) (H.size() / E) < T - 1) { fprintf(stderr, "hin: %zu rows < %d\n", H.size() / E, T - 1); return 1; }
    const bool zr = a.has("zero-row");
    const int N = zr ? T : T - 1;   // entries
    Mtp mt; mt.out_q8 = g_out_q8; mt.init(m, N + 8, st);
    std::vector<int> forced;
    if (a.has("force")) {
        auto fv = read_file(a.str("force")); std::vector<int> f(fv.size() / 4); memcpy(f.data(), fv.data(), fv.size());
        if ((int) f.size() < N * TOPK) { fprintf(stderr, "force: %zu ids < %d entries\n", f.size() / TOPK, N); return 1; }
        // k_router reads forced[(pos * NL + il) * TOPK] with il = 40: the slot of (pos + 1, layer 0)
        forced.assign((size_t) (N + 2) * NL * TOPK, 0);
        for (int e = 0; e < N; ++e) for (int k = 0; k < TOPK; ++k) forced[((size_t) e * NL + MTP_LAYER) * TOPK + k] = f[(size_t) e * TOPK + k];
        int* d = zalloc<int>(forced.size()); CK(cudaMemcpy(d, forced.data(), forced.size() * 4, cudaMemcpyHostToDevice));
        mt.s.forced = d;
        printf("MTP routing forced from %s\n", a.str("force").c_str());
    }
    std::map<std::string, std::vector<float>> got;   // name -> [N][len]
    std::map<std::string, int> glen;
    int cur = 0;
    mt.probe = [&](const char* n, const float* d, int len) {
        auto& v = got[n]; glen[n] = len;
        if (v.empty()) v.assign((size_t) N * len, 0.f);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(v.data() + (size_t) cur * len, d, (size_t) len * 4, cudaMemcpyDeviceToHost));
    };
    float* dh = zalloc<float>(E);
    std::vector<float> hrow(E), lg((size_t) N * VOCAB);
    std::vector<int> ids((size_t) N * TOPK), preds(N);
    for (int e = 0; e < N; ++e) {
        cur = e;
        const int t = zr ? e - 1 : e;   // the trunk state paired with token t + 1 (t = -1: zero row)
        mt.set_tok(toks[t + 1]);
        mt.set_pos(e, t + 1);
        if (t >= 0) { for (int i = 0; i < E; ++i) hrow[i] = (float) H[(size_t) t * E + i]; CK(cudaMemcpyAsync(dh, hrow.data(), E * 4, cudaMemcpyHostToDevice, st)); }
        mt.enqueue(t >= 0 ? dh : nullptr, true, false);
        CK(cudaMemcpyAsync(lg.data() + (size_t) e * VOCAB, mt.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(ids.data() + (size_t) e * TOPK, mt.s.ids, TOPK * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&preds[e], mt.s.pred, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
    printf("entries %d (%s); engine greedy drafts:", N, zr ? "zero row first" : "no zero row");
    for (int e = 0; e < N; ++e) printf(" %d", preds[e]);
    printf("\n");
    if (a.has("dump")) {
        const std::string d = a.str("dump"); mkdir(d.c_str(), 0755);
        for (auto& kv : got) { FILE* o = fopen((d + "/" + kv.first + ".f32").c_str(), "wb"); fwrite(kv.second.data(), 4, kv.second.size(), o); fclose(o); }
        FILE* o = fopen((d + "/logits.f32").c_str(), "wb"); fwrite(lg.data(), 4, lg.size(), o); fclose(o);
        o = fopen((d + "/topk.i32").c_str(), "wb"); fwrite(ids.data(), 4, ids.size(), o); fclose(o);
    }
    if (!a.has("ref")) return 0;
    const std::string R = a.str("ref"), kind = a.str("ref-kind", "fp64");
    const int off = (int) a.num("ref-off", 0);
    // name pairs (engine probe, reference file)
    std::vector<std::pair<std::string, std::string>> pairs;
    if (kind == "llama") {
        pairs = {{"enorm", "mtp.mtp_enorm-40.c0.f32"}, {"hnorm", "mtp.mtp_hnorm-40.c0.f32"}, {"eh_proj", "mtp.mtp_eh_proj-40.c0.f32"},
                 {"attn_norm", "mtp.mtp_attn_norm-40.c0.f32"}, {"attn_out", "mtp.mtp_attn_out-40.c0.f32"},
                 {"attn_residual", "mtp.mtp_attn_residual-40.c0.f32"}, {"ffn_norm", "mtp.mtp_attn_post_norm-40.c0.f32"},
                 {"ffn_out", "mtp.mtp_ffn_out-40.c0.f32"}, {"l_out", "mtp.mtp_post_ffn-40.c0.f32"},
                 {"shared_head_norm", "mtp.mtp_shared_head_norm.c0.f32"}};
    } else {
        pairs = {{"shared_head_norm", "mtp_h_normed.f64"}, {"l_out", "mtp_h_prenorm.f64"}};
    }
    for (auto& pr : pairs) {
        if (!exists(R + "/" + pr.second) || !got.count(pr.first)) { printf("  %-18s (no reference %s)\n", pr.first.c_str(), pr.second.c_str()); continue; }
        const std::vector<double> ref = read_rows_any(R + "/" + pr.second);
        const int len = glen[pr.first];
        const int nr = (int) (ref.size() / len);
        RelStat all, skip0;
        for (int r = 0; r < nr; ++r) {
            const int e = r + off;
            if (e < 0 || e >= N) continue;
            rel_add(all, got[pr.first].data() + (size_t) e * len, ref.data() + (size_t) r * len, len, e);
            if (e > 0) rel_add(skip0, got[pr.first].data() + (size_t) e * len, ref.data() + (size_t) r * len, len, e);
        }
        printf("  %-18s rel RMS aggregate %.3e, worst %.3e (entry %d); without entry 0: %.3e, worst %.3e  [%d rows]\n", pr.first.c_str(),
               std::sqrt(all.agg_num / all.agg_den), all.worst, all.worst_row, std::sqrt(skip0.agg_num / std::max(skip0.agg_den, 1e-300)),
               skip0.worst, all.n);
    }
    const std::string lf = kind == "llama" ? "mtp.result_output.c0.f32" : "mtp_logits.f32";
    if (exists(R + "/" + lf)) {
        const std::vector<double> ref = read_rows_any(R + "/" + lf);
        const int nr = (int) (ref.size() / VOCAB);
        double ksum = 0, kmax = 0; int n = 0, top = 0, kmax_e = -1;
        for (int r = 0; r < nr; ++r) {
            const int e = r + off;
            if (e < 0 || e >= N) continue;
            bool eq;
            const double k = kld_row(lg.data() + (size_t) e * VOCAB, ref.data() + (size_t) r * VOCAB, VOCAB, eq);
            ksum += k; ++n; top += eq;
            if (k > kmax) { kmax = k; kmax_e = e; }
        }
        printf("  logits             KLD mean %.3e, max %.3e (entry %d), top-1 %d / %d\n", ksum / std::max(n, 1), kmax, kmax_e, top, n);
    }
    const std::string tf = kind == "llama" ? "mtp.ffn_moe_topk-40.c0.i32" : "mtp_topk-40.i32";
    if (exists(R + "/" + tf)) {
        auto fv = read_file(R + "/" + tf); std::vector<int> f(fv.size() / 4); memcpy(f.data(), fv.data(), fv.size());
        // FP64 dumps its MTP top-k for every entry including the zero row (rows = entries); llama.cpp likewise
        int same = 0, tot = 0;
        for (int e = 0; e < N && (size_t) (e + 1) * TOPK <= f.size(); ++e) {
            std::vector<int> x(ids.begin() + (size_t) e * TOPK, ids.begin() + (size_t) (e + 1) * TOPK), y(f.begin() + (size_t) e * TOPK, f.begin() + (size_t) (e + 1) * TOPK);
            std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end());
            same += x == y; ++tot;
        }
        printf("  routing sets equal %d / %d\n", same, tot);
    }
    print_mem("mtpcheck");
    return 0;
}

// ------------------------------------------------------------------------------------------ acceptance statistics
// For a target logit row (the trunk's prediction of a token) and a draft row (the MTP's prediction of the same token)
// at temperature T: sum_x min(p, q) (acceptance of a sampled draft under the lossless rule), p(argmax q) (acceptance of
// a point-mass draft), argmax q, argmax p, and argmax q restricted to ids < NSUB[k] (vocabulary-subset draft heads).
constexpr int NSUBS = 4;
__constant__ int c_nsub[NSUBS] = {32768, 65536, 100000, 151646};
struct AccOut { float smin, pq; int aq, ap; int asub[NSUBS]; };
__global__ void __launch_bounds__(1024) k_accstat(const float* __restrict__ tl, const float* __restrict__ dl, float invT, AccOut* out) {
    const int t = threadIdx.x;
    __shared__ float rv[32]; __shared__ int ri[32];
    __shared__ float bc[8];
    auto bmax = [&](float v, int i, float& V, int& I) {   // block argmax (ties: lower id)
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if ((t & 31) == 0) { rv[t >> 5] = v; ri[t >> 5] = i; }
        __syncthreads();
        if (t < 32) {
            v = rv[t]; i = ri[t];
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, i, o);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (t == 0) { rv[0] = v; ri[0] = i; }
        }
        __syncthreads();
        V = rv[0]; I = ri[0];
        __syncthreads();
    };
    auto bsum = [&](float v) {
        v = warp_sum(v);
        if ((t & 31) == 0) rv[t >> 5] = v;
        __syncthreads();
        float r = 0.f;
        if (t == 0) { for (int i = 0; i < 32; ++i) r += rv[i]; bc[0] = r; }
        __syncthreads();
        r = bc[0];
        __syncthreads();
        return r;
    };
    float vp = -INFINITY, vq = -INFINITY; int ip = 1 << 30, iq = 1 << 30;
    float vs[NSUBS]; int is[NSUBS];
    for (int k = 0; k < NSUBS; ++k) { vs[k] = -INFINITY; is[k] = 1 << 30; }
    for (int i = t; i < VOCAB; i += 1024) {
        const float a = tl[i], b = dl[i];
        if (a > vp) { vp = a; ip = i; }
        if (b > vq) { vq = b; iq = i; }
        for (int k = 0; k < NSUBS; ++k) if (i < c_nsub[k] && b > vs[k]) { vs[k] = b; is[k] = i; }
    }
    float MP, MQ; int AP, AQ;
    bmax(vp, ip, MP, AP);
    bmax(vq, iq, MQ, AQ);
    int AS[NSUBS];
    for (int k = 0; k < NSUBS; ++k) { float dummy; bmax(vs[k], is[k], dummy, AS[k]); }
    float zp = 0.f, zq = 0.f;
    for (int i = t; i < VOCAB; i += 1024) { zp += __expf((tl[i] - MP) * invT); zq += __expf((dl[i] - MQ) * invT); }
    const float ZP = bsum(zp), ZQ = bsum(zq);
    float sm = 0.f;
    for (int i = t; i < VOCAB; i += 1024) sm += fminf(__expf((tl[i] - MP) * invT) / ZP, __expf((dl[i] - MQ) * invT) / ZQ);
    const float SM = bsum(sm);
    if (t == 0) {
        out->smin = SM; out->pq = __expf((tl[AQ] - MP) * invT) / ZP; out->aq = AQ; out->ap = AP;
        for (int k = 0; k < NSUBS; ++k) out->asub[k] = AS[k];
    }
}

// ------------------------------------------------------------------------------------------ orn mtpeval
// Offline acceptance. For every prompt (file: blocks "=== name [think]" then the user text) and temperature:
//   A. the trunk runs the chat prompt and generates -n tokens through the decode graph (greedy, or sampled at T with
//      a seeded host sampler, temperature only), keeping the output-normed state H_t and the logits of every
//      generated position;
//   B. the MTP block runs every entry (H_t, x_{t+1}) in order (its KV cache = what speculative decoding builds), and
//      for t in the generated region drafts 1..K: draft k predicts x_{t+1+k}; draft 1 = the entry itself, drafts
//      k >= 2 chain M with the actual token x_{t+k} (teacher forcing: equal to the drafted chain whenever the earlier
//      drafts were accepted, which is the only case in which draft k is ever examined).
// Greedy: draft k accepted if argmax = the model's token; rounds simulated from the first generated token on (a round
// at t accepts a <= D leading drafts and produces a + 1 tokens; the next round starts at t + a + 1).
// Sampled (estimate): per position the lossless acceptance sum min(p, q) of a sampled draft and p(argmax q) of a
// point-mass draft, both at temperature T; expected tokens per round with D drafts = 1 + mean_t sum_j prod_{i<=j} acc_i(t).
struct EvalPrompt { std::string name, text; bool think = false; };
static std::vector<EvalPrompt> read_prompts(const std::string& path) {
    auto v = read_file(path);
    std::string s(v.begin(), v.end());
    std::vector<EvalPrompt> r;
    size_t q = 0;
    while (q < s.size()) {
        size_t e = s.find('\n', q); if (e == std::string::npos) e = s.size();
        const std::string line = s.substr(q, e - q); q = e + 1;
        if (line.rfind("=== ", 0) == 0) {
            EvalPrompt p; std::string h = line.substr(4);
            if (h.size() > 6 && h.substr(h.size() - 6) == " think") { p.think = true; h = h.substr(0, h.size() - 6); }
            p.name = h; r.push_back(p);
        } else if (!r.empty()) {
            if (!r.back().text.empty()) r.back().text += "\n";
            r.back().text += line;
        }
    }
    for (auto& p : r) while (!p.text.empty() && (p.text.back() == '\n' || p.text.back() == ' ')) p.text.pop_back();
    return r;
}

static int cmd_mtpeval(const Args& a) {
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!ornfe::init(model.c_str())) { fprintf(stderr, "tokenizer\n"); return 1; }
    const auto prompts = read_prompts(a.str("prompts"));
    const int NG = (int) a.num("n", 256), K = 3;
    // --zero-row: llama.cpp's first entry; --zr both: run every temperature with both conventions
    std::vector<int> zrs = {a.has("zero-row") ? 1 : 0};
    if (a.str("zr") == "both") zrs = {0, 1};
    std::vector<float> temps;
    { std::string v = a.str("temps", "0"); size_t q = 0; while (q < v.size()) { size_t e = v.find(',', q); if (e == std::string::npos) e = v.size(); temps.push_back((float) atof(v.substr(q, e - q).c_str())); q = e + 1; } }
    const int ctx = (int) a.num("ctx", 4096);
    Engine e;
    e.out_q8 = g_out_q8;
    e.load_mask = ALL_LAYERS;
    e.init(model.c_str(), ctx);
    e.capture(0);
    Mtp mt; mt.out_q8 = g_out_q8; mt.init(e.m, ctx, e.st);
    float* Hbuf = zalloc<float>((size_t) ctx * E);
    float* Lbuf = zalloc<float>((size_t) (NG + 1) * VOCAB);
    AccOut* dacc = zalloc<AccOut>(K);
    float* dq = zalloc<float>((size_t) K * VOCAB);   // draft logits of the current t
    FILE* js = a.has("out") ? fopen(a.str("out").c_str(), "w") : nullptr;
    std::vector<float> hl(VOCAB);
    // draft heads to compare on the same trunk runs: --dh-list "full;q8:65536;q5:all;..." (format:rows), --dh-rank FILE
    std::vector<std::unique_ptr<DraftHead>> dhs;
    std::vector<std::string> dh_names;
    {
        std::vector<int> rank;
        if (a.has("dh-rank")) rank = read_i32(a.str("dh-rank"));
        std::string v = a.str("dh-list", "full"); size_t q = 0;
        while (q < v.size()) {
            size_t z = v.find(';', q); if (z == std::string::npos) z = v.size();
            const std::string it = v.substr(q, z - q); q = z + 1;
            const size_t c = it.find(':');
            const std::string f = it.substr(0, c), n = c == std::string::npos ? "all" : it.substr(c + 1);
            auto d = std::make_unique<DraftHead>();
            d->scatter = true;
            d->build(e.m.head, f == "q6k" ? DH_Q6K : f == "q8" ? DH_Q8 : f == "q5" ? DH_Q5 : f == "q4" ? DH_Q4 : DH_FULL, n == "all" ? VOCAB : atoi(n.c_str()), rank, e.st);
            dhs.push_back(std::move(d)); dh_names.push_back(it);
        }
    }
    // totals per temperature
    for (int zr : zrs)
    for (float T : temps) {
        struct Acc {
            double tot_rounds[K + 1] = {0}, tot_tok[K + 1] = {0}, tot_pos = 0;
            double s_acc[K] = {0}, s_cnt[K] = {0}, s_pm[K] = {0};
            double s_E[K + 1] = {0}, s_Epm[K + 1] = {0};
            double sub_ok[NSUBS] = {0}, full_ok = 0, n1 = 0;
        };
        std::vector<Acc> accs(dhs.size());
        for (const auto& pr : prompts) {
            const std::string text = ornfe::chat_prompt(pr.text, "", pr.think);
            std::vector<int> x = ornfe::tokenize(text, true);
            const int T0 = (int) x.size();
            if (T0 + NG + 8 > ctx) { fprintf(stderr, "%s: too long\n", pr.name.c_str()); continue; }
            // ---- A: trunk
            e.reset();
            ornfe::SamplerCfg sc; sc.temp = T; sc.seed = (uint64_t) a.num("seed", 1);
            ornfe::Sampler smp; smp.reset(sc, VOCAB);
            int processed = 0;
            for (int t = 0; t < (int) x.size(); ++t) {
                CK(cudaMemcpyAsync(e.s.tok, &x[t], 4, cudaMemcpyHostToDevice, e.st));
                e.step(0);
                processed = t + 1;
                CK(cudaMemcpyAsync(Hbuf + (size_t) t * E, e.s.hout, E * 4, cudaMemcpyDeviceToDevice, e.st));
                if (t >= T0 - 1) {
                    CK(cudaMemcpyAsync(Lbuf + (size_t) (t - (T0 - 1)) * VOCAB, e.s.logits, VOCAB * 4, cudaMemcpyDeviceToDevice, e.st));
                    int nxt;
                    if (T == 0.f) { CK(cudaMemcpyAsync(&nxt, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st)); }
                    else { CK(cudaMemcpyAsync(hl.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st)); nxt = smp.sample(hl); smp.accept(nxt); }
                    if ((int) x.size() - T0 >= NG) break;
                    x.push_back(nxt);
                    if (ornfe::is_eog(nxt)) break;
                }
            }
            CK(cudaStreamSynchronize(e.st));
            const int Tend = processed;                          // positions with H (x[0..Tend-1] processed)
            const int Ntok = (int) x.size();                     // x[Tend] (if present) sampled, not processed
            for (size_t ci = 0; ci < dhs.size(); ++ci) {
            Acc& A = accs[ci];
            mt.dh = dhs[ci].get();
            double& tot_pos = A.tot_pos; double* tot_rounds = A.tot_rounds; double* tot_tok = A.tot_tok;
            double* s_acc = A.s_acc; double* s_cnt = A.s_cnt; double* s_pm = A.s_pm; double* s_E = A.s_E; double* s_Epm = A.s_Epm;
            double* sub_ok = A.sub_ok; double& full_ok = A.full_ok; double& n1 = A.n1;
            // ---- B: MTP entries and drafts
            std::vector<std::array<int, K>> dr(Tend);            // greedy drafts per entry t (-1: not computed)
            std::vector<std::array<AccOut, K>> st(Tend);
            if (zr) { mt.set_tok(x[0]); mt.set_pos(0, 0); mt.enqueue(nullptr, false, false); }
            for (int j = 0; j + 1 < Ntok && j < Tend; ++j) {
                const bool gen = j >= T0 - 1;                     // first draft predicts x_{j+2}, generated
                mt.set_tok(x[j + 1]);
                mt.set_pos(j + (zr ? 1 : 0), j + 1);
                mt.enqueue(Hbuf + (size_t) j * E, gen, false);
                for (auto& d : dr[j]) d = -1;
                if (!gen) continue;
                for (int k = 1; k <= K; ++k) {
                    if (k > 1) {
                        if (j + k >= Ntok) break;
                        mt.set_tok(x[j + k]);   // teacher-forced chain token
                        mt.enqueue(mt.s.hout, true, false);
                    }
                    const int tl = j + k;                         // target logits position (predicts x_{j+1+k})
                    if (tl > Tend - 1) break;
                    k_accstat<<<1, 1024, 0, e.st>>>(Lbuf + (size_t) (tl - (T0 - 1)) * VOCAB, mt.s.logits, T == 0.f ? 1.f : 1.f / T, dacc + (k - 1));
                    CK(cudaGetLastError());
                }
                // the chain wrote temporary entries at j+1.. (overwritten by the real entries next); positions are set per entry
                std::array<AccOut, K> h{};
                CK(cudaMemcpyAsync(h.data(), dacc, sizeof(AccOut) * K, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                for (int k = 1; k <= K; ++k) {
                    const int tl = j + k;
                    if (tl > Tend - 1 || j + k >= Ntok) { dr[j][k - 1] = -1; continue; }
                    dr[j][k - 1] = h[k - 1].aq;
                    st[j][k - 1] = h[k - 1];
                }
                CK(cudaMemsetAsync(dacc, 0, sizeof(AccOut) * K, e.st));
            }
            // ---- statistics
            int pos_cnt = 0;
            for (int j = T0 - 1; j < Tend; ++j) {
                if (dr[j][0] < 0) continue;
                ++pos_cnt;
                for (int k = 0; k < K; ++k) {
                    if (dr[j][k] < 0) break;
                    s_cnt[k] += 1; s_acc[k] += st[j][k].smin; s_pm[k] += st[j][k].pq;
                }
                if (j + 2 < Ntok) {   // subset heads vs the model's token at draft 1
                    const int tgt = x[j + 2];
                    n1 += 1; full_ok += dr[j][0] == tgt;
                    for (int q = 0; q < NSUBS; ++q) sub_ok[q] += st[j][0].asub[q] == tgt;
                }
                double pa = 1, pp = 1, Ea = 0, Ep = 0;
                for (int k = 0; k < K; ++k) {
                    if (dr[j][k] < 0) { pa = 0; pp = 0; }
                    else { pa *= st[j][k].smin; pp *= st[j][k].pq; }
                    Ea += pa; Ep += pp;
                    s_E[k + 1] += Ea; s_Epm[k + 1] += Ep;
                }
            }
            tot_pos += pos_cnt;
            // greedy-style rounds (exact for T = 0; for T > 0 it counts draft == sampled token)
            int rounds_p[K + 1] = {0}, toks_p[K + 1] = {0};
            for (int D = 1; D <= K; ++D) {
                int j = T0 - 1;
                while (j < Tend && dr[j][0] >= 0) {
                    int acc = 0;
                    while (acc < D && dr[j][acc] >= 0 && j + 2 + acc < Ntok && dr[j][acc] == x[j + 2 + acc]) ++acc;
                    rounds_p[D] += 1; toks_p[D] += acc + 1;
                    j += acc + 1;
                }
                tot_rounds[D] += rounds_p[D]; tot_tok[D] += toks_p[D];
            }
            printf("[%s] T=%.2f %-12s prompt %4d gen %4d | match rounds D=1 %.3f  D=2 %.3f  D=3 %.3f tok/round", dh_names[ci].c_str(), T, pr.name.c_str(), T0, Ntok - T0,
                   (double) toks_p[1] / std::max(1, rounds_p[1]), (double) toks_p[2] / std::max(1, rounds_p[2]), (double) toks_p[3] / std::max(1, rounds_p[3]));
            if (T > 0) {
                double ea = 0, n = 0; for (int j = T0 - 1; j < Tend; ++j) if (dr[j][0] >= 0) { ea += st[j][0].smin; n += 1; }
                printf(" | acc1 %.3f", ea / std::max(n, 1.0));
            }
            printf("\n");
            if (js && ci == 0) {
                fprintf(js, "{\"T\": %.2f, \"prompt\": \"%s\", \"T0\": %d, \"gen\": %d, \"tokens\": [", T, pr.name.c_str(), T0, Ntok - T0);
                for (int i = 0; i < Ntok; ++i) fprintf(js, "%s%d", i ? "," : "", x[i]);
                fprintf(js, "], \"drafts\": [");
                for (int j = T0 - 1; j < Tend; ++j) fprintf(js, "%s[%d,%d,%d]", j > T0 - 1 ? "," : "", dr[j][0], dr[j][1], dr[j][2]);
                fprintf(js, "]}\n");
            }
            fflush(stdout);
            }   // configs
        }
        for (size_t ci = 0; ci < dhs.size(); ++ci) {
        Acc& A = accs[ci];
        double& tot_pos = A.tot_pos; double* tot_rounds = A.tot_rounds; double* tot_tok = A.tot_tok;
        double* s_acc = A.s_acc; double* s_cnt = A.s_cnt; double* s_pm = A.s_pm; double* s_E = A.s_E; double* s_Epm = A.s_Epm;
        double* sub_ok = A.sub_ok; double& full_ok = A.full_ok; double& n1 = A.n1;
        printf("== [%s] T=%.2f, %s, %d prompts, %.0f draft positions\n", dh_names[ci].c_str(), T, zr ? "zero row first" : "no zero row", (int) prompts.size(), tot_pos);
        for (int D = 1; D <= K; ++D) printf("   D=%d: tokens per round (draft == produced token, simulated rounds) %.3f\n", D, tot_tok[D] / std::max(1.0, tot_rounds[D]));
        printf("   per-position (conditional on reaching it, teacher forced): ");
        for (int k = 0; k < K; ++k) printf(" k=%d sum-min %.3f  p(argmax q) %.3f |", k + 1, s_acc[k] / std::max(1.0, s_cnt[k]), s_pm[k] / std::max(1.0, s_cnt[k]));
        printf("\n   expected tokens per round, lossless rule (estimate): ");
        for (int D = 1; D <= K; ++D) printf(" D=%d sampled-q %.3f / point-mass %.3f |", D, 1.0 + s_E[D] / std::max(1.0, tot_pos), 1.0 + s_Epm[D] / std::max(1.0, tot_pos));
        printf("\n   draft 1 = produced token: full head %.4f; vocabulary subsets ids <", full_ok / std::max(1.0, n1));
        for (int q = 0; q < NSUBS; ++q) { int ns[NSUBS] = {32768, 65536, 100000, 151646}; printf(" %d: %.4f", ns[q], sub_ok[q] / std::max(1.0, n1)); }
        printf("\n");
        fflush(stdout);
        }
    }
    if (js) fclose(js);
    print_mem("mtpeval");
    return 0;
}


// ------------------------------------------------------------------------------------------ orn vocabstat
// soft token counts for the draft-head vocabulary ranking: the trunk generates from each prompt (--prompts, mtpeval
// format; sampled at --temp, default 1) and every step adds softmax(logits) to acc[VOCAB] (and 1 to the sampled token).
__global__ void __launch_bounds__(1024) k_softacc(const float* __restrict__ lg, float* acc) {
    const int t = threadIdx.x;
    __shared__ float r[32]; __shared__ float bc;
    float m = -INFINITY;
    for (int i = t; i < VOCAB; i += 1024) m = fmaxf(m, lg[i]);
    m = warp_max(m); if ((t & 31) == 0) r[t >> 5] = m; __syncthreads();
    if (t == 0) { float x = r[0]; for (int i = 1; i < 32; ++i) x = fmaxf(x, r[i]); bc = x; } __syncthreads();
    const float M = bc; __syncthreads();
    float z = 0.f;
    for (int i = t; i < VOCAB; i += 1024) z += __expf(lg[i] - M);
    z = warp_sum(z); if ((t & 31) == 0) r[t >> 5] = z; __syncthreads();
    if (t == 0) { float x = 0.f; for (int i = 0; i < 32; ++i) x += r[i]; bc = x; } __syncthreads();
    const float iz = 1.f / bc;
    for (int i = t; i < VOCAB; i += 1024) acc[i] += __expf(lg[i] - M) * iz;
}
static int cmd_vocabstat(const Args& a) {
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!ornfe::init(model.c_str())) return 1;
    const auto prompts = read_prompts(a.str("prompts"));
    const int NG = (int) a.num("n", 600);
    Engine e; e.out_q8 = g_out_q8;
    e.init(model.c_str(), 4096);
    e.capture(0);
    float* acc = zalloc<float>(VOCAB);
    std::vector<float> hl(VOCAB), cnt(VOCAB, 0.f);
    long steps = 0;
    for (const auto& pr : prompts) {
        std::vector<int> x = ornfe::tokenize(ornfe::chat_prompt(pr.text, "", pr.think), true);
        const int T0 = (int) x.size();
        e.reset();
        ornfe::SamplerCfg sc; sc.temp = (float) atof(a.str("temp", "1").c_str()); sc.seed = 7 + steps;
        ornfe::Sampler smp; smp.reset(sc, VOCAB);
        for (int t = 0; t < (int) x.size() && t < 4000; ++t) {
            CK(cudaMemcpyAsync(e.s.tok, &x[t], 4, cudaMemcpyHostToDevice, e.st));
            e.step(0);
            if (t < T0 - 1) continue;
            k_softacc<<<1, 1024, 0, e.st>>>(e.s.logits, acc);
            CK(cudaMemcpyAsync(hl.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            const int nx = smp.sample(hl); smp.accept(nx); cnt[nx] += 1.f; ++steps;
            if ((int) x.size() - T0 >= NG || ornfe::is_eog(nx)) break;
            x.push_back(nx);
        }
        printf("%s: %zu tokens generated\n", pr.name.c_str(), x.size() - T0); fflush(stdout);
    }
    std::vector<float> h(VOCAB);
    CK(cudaMemcpy(h.data(), acc, VOCAB * 4, cudaMemcpyDeviceToHost));
    FILE* o = fopen(a.str("out").c_str(), "wb"); fwrite(h.data(), 4, VOCAB, o); fwrite(cnt.data(), 4, VOCAB, o); fclose(o);
    printf("vocabstat: %ld steps -> %s (soft mass [VOCAB] f32, sampled counts [VOCAB] f32)\n", steps, a.str("out").c_str());
    return 0;
}

// ------------------------------------------------------------------------------------------ orn mtpbench
// time of one draft entry (graph), MTP block + globals only: --reps N, --depth D (cache entries before the timed ones)
static int cmd_mtpbench(const Args& a) {
    apply_flags(a);
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, 1ull << MTP_LAYER, true);
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int reps = (int) a.num("reps", 200), depth = (int) a.num("depth", 0);
    std::vector<int> depths;   // --depths D0,D1,...: the same load, one timing per depth
    { std::string v = a.str("depths", std::to_string(depth)); size_t q = 0;
      while (q < v.size()) { size_t z = v.find(',', q); if (z == std::string::npos) z = v.size(); depths.push_back(atoi(v.substr(q, z - q).c_str())); q = z + 1; } }
    int dmax = 0; for (int d : depths) dmax = std::max(dmax, d);
    Mtp mt; mt.out_q8 = g_out_q8; mt.init(m, dmax + 2 * reps + 64, st);
    DraftHead dh; dh_from_args(dh, m, a, st); mt.dh = &dh;
    float* hin = zalloc<float>(E);
    std::vector<float> h(E); for (int i = 0; i < E; ++i) h[i] = 0.05f * std::sin(0.37f * i);
    CK(cudaMemcpy(hin, h.data(), E * 4, cudaMemcpyHostToDevice));
    mt.set_tok(198); mt.set_pos(0, 1);
    mt.capture(hin);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int dp : depths)
    for (int k = 0; k < 2; ++k) {
        mt.set_pos(dp, dp + 1); mt.set_tok(198);
        for (int i = 0; i < 8; ++i) CK(cudaGraphLaunch(k ? mt.g_chain : mt.g_ext, st));
        mt.set_pos(dp, dp + 1);
        CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(k ? mt.g_chain : mt.g_ext, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("mtp draft entry (%s, head %s %d rows) @ depth %d: %.3f ms\n", k ? "chained" : "from trunk state", a.str("dh", "full").c_str(), dh.fmt == DH_FULL ? VOCAB : dh.N, dp, ms / reps);
    }
    print_mem("mtpbench");
    return 0;
}

static int cmd_routes(const Args& a);
static int cmd_xbench(const Args& a);
static int cmd_vtest(const Args& a);
static int cmd_bf16test(const Args& a);
static int cmd_vbench(const Args& a);
static bool spec_cmd(const std::string& c, const Args& a, int* rc) {
    if (c == "mtpcheck") { *rc = cmd_mtpcheck(a); return true; }
    if (c == "mtpeval") { *rc = cmd_mtpeval(a); return true; }
    if (c == "mtpbench") { *rc = cmd_mtpbench(a); return true; }
    if (c == "routes") { *rc = cmd_routes(a); return true; }
    if (c == "vocabstat") { *rc = cmd_vocabstat(a); return true; }
    if (c == "xbench") { *rc = cmd_xbench(a); return true; }
    if (c == "vtest") { *rc = cmd_vtest(a); return true; }
    if (c == "bf16test") { *rc = cmd_bf16test(a); return true; }
    if (c == "vbench") { *rc = cmd_vbench(a); return true; }
    return false;
}

}  // namespace orn
