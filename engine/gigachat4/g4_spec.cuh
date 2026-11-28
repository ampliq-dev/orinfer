// g4_spec.cuh — speculative decoding for GigaChat4 (included by g4.cu after Engine, Session and the checks; both
// attention blocks real). This part: the MTP head (GGUF blk.32 + nextn.*) as a drafter, on both weight files.
//
// One MTP step for the pair (hidden h, token y) at MTP position q (spec §9):
//   e = nextn.embed_tokens[y];  u = [GN_enorm(e) ; GN_hnorm(h)] · eh_projᵀ                      -> residual x
//   x = decoder layer 32 on x (MLA + DSA with the block's own caches mst[32], dense SwiGLU FFN 8192)
//   hn = GN_shared_head_norm(x);  logits = 30 tanh(hn · shared_head_headᵀ / 30)
// Position conventions (both keep every query / key shift equal, so scores do not depend on the choice):
//   zero_row = 1 (llama.cpp): an extra entry (h = 0, x_0) at position 0; the pair (h_{q-1}, x_q) at position q.
//   zero_row = 0 (SGLang):    no extra entry; the pair (h_{q-1}, x_q) at position q - 1.
// Chained hidden of draft step i+1: hn ("normed", llama.cpp) or x before the shared-head norm ("prenorm", SGLang).
// 4-bit file: q8_1 activations as the trunk (eh_proj from the q8_1 of the 5120 concatenation). FP8 file: f32
// activations, FP8 / BF16 weights (eh_proj, dense FFN, embedding and head are BF16 in that file).
//
// Commands: `g4 mtpcheck` (forward pass against llama.cpp's MTP dumps or an FP64 reference, MTP block + globals
// only, about 1 GB on the 4-bit file) and `g4 mtpeval` (offline acceptance of drafts 1..3 against the trunk's own
// continuation, greedy and sampled, both conventions, and the cost of a step).
#pragma once
#include <cmath>
#include <functional>
#include <numeric>
#include <random>
#include <cuda_fp8.h>
#include "g4_verify.cuh"

namespace g4 {
namespace spk {
using namespace dec;

// e = nextn.embed_tokens[*tok] (Q4_K row, dequantized as k_embed does, or a BF16 row); enorm partials of e and
// hnorm partials of h
template <bool BF>
__global__ void __launch_bounds__(GN_T) k_mtp_in(const int* tok, WQ emb, GNW en, GNW hn, const float* h, float* e_out, float* partE,
                                                 float* partH) {
    const int i = blockIdx.x * GN_T + threadIdx.x;
    const long row = *tok;
    float v;
    if constexpr (BF) {
        v = bf2f(((const uint16_t*) emb.p[0])[row * E + i]);
    } else {
        const int sb = i / 256, j = (i % 256) / 32, l = i % 32;
        const uint8_t* meta = (const uint8_t*) emb.p[1] + (row * (E / 256) + sb) * 16;
        const uint8_t* qs = (const uint8_t*) emb.p[0] + (row * (E / 256) + sb) * 128 + (j >> 1) * 32;
        const float d = __half2float(*(const half*) meta), dmin = __half2float(*(const half*) (meta + 2));
        int sc, m;
        mv::q4k_sm(j, meta + 4, sc, m);
        const int c = (j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF);
        v = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) sc), (float) c), __fmul_rn(dmin, (float) m));
    }
    e_out[i] = v;
    float p[NP];
    elem_parts(en, i, v, p);
    block_parts(p, partE + blockIdx.x * NP);
    __syncthreads();
    elem_parts(hn, i, h[i], p);
    block_parts(p, partH + blockIdx.x * NP);
}

// partials of GatedNorm g over an f32 E-vector, GN_B blocks (as a finish kernel emits them for the next norm)
__global__ void __launch_bounds__(GN_T) k_vec_parts(const float* x, GNW g, float* parts) {
    const int i = blockIdx.x * GN_T + threadIdx.x;
    float p[NP];
    elem_parts(g, i, x[i], p);
    block_parts(p, parts + blockIdx.x * NP);
}

// q8_1 of an f32 K-vector (K multiple of 256)
__global__ void __launch_bounds__(256) k_q8_n(const float* src, int K, int8_t* act) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    q8_group(act, K, i / 32, src[i]);
}

// FP8 copy of a BF16 matrix for drafting (the MTP head of the FP8 file): E4M3 codes with one F32 scale per 128 x 128
// block (amax / 448), the layout of the file's own FP8 tensors (F_F8). Proposals only: the verified output never
// depends on it.
__global__ void __launch_bounds__(256) k_f8_scales(const uint16_t* __restrict__ w, int K, float* sc) {
    const int bc = K / 128, br = blockIdx.x / bc, bk = blockIdx.x % bc;
    float m = 0.f;
    for (int i = threadIdx.x; i < 128 * 128; i += 256) m = fmaxf(m, fabsf(bf2f(w[(size_t) (br * 128 + i / 128) * K + bk * 128 + i % 128])));
    m = warp_max(m);
    __shared__ float sh[8];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) { float a = 0.f; for (int j = 0; j < 8; ++j) a = fmaxf(a, sh[j]); sc[blockIdx.x] = a > 0.f ? a / 448.f : 1.f; }
}
__global__ void k_f8_codes(const uint16_t* __restrict__ w, long n, int K, const float* sc, uint8_t* q) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        const long r = i / K; const int c = (int) (i % K);
        const float s = sc[(r / 128) * (K / 128) + c / 128];
        q[i] = (uint8_t) __nv_cvt_float_to_fp8(bf2f(w[i]) / s, __NV_SATFINITE, __NV_E4M3);
    }
}
__global__ void __launch_bounds__(HD_NW_F * 32) k_head_f8(WQ w, const float* __restrict__ x, float* __restrict__ y) {
    __shared__ __align__(16) float red[wf8::red_floats<HD_NW_F, 1>()];
    __shared__ float out[16];
    const long row0 = (long) blockIdx.x * 16;
    wf8::mv_block_f8<E, HD_NW_F, 1, 1, 2, wf8::SC_BLK>(f8w_d(w, E), row0, x, 0, red, out);
    if (threadIdx.x < 16) y[row0 + threadIdx.x] = SOFTCAP * tanhf(out[threadIdx.x] / SOFTCAP);
}
// draft head (vocabulary subset): gather rows ids[0..n) of a row-major matrix (row bytes rb) into dst; scatter the
// subset's logits to their ids (every other logit of the MTP buffer stays -inf)
__global__ void k_gather_rows(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, const int* __restrict__ ids, long rb, int n) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < (long) n * rb; i += (long) gridDim.x * blockDim.x)
        dst[i] = src[(long) ids[i / rb] * rb + i % rb];
}
__global__ void k_scatter(const float* __restrict__ v, const int* __restrict__ ids, int n, float* __restrict__ y) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[ids[i]] = v[i];
}
__global__ void k_fill(float* y, int n, float v) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] = v; }
// probability of the argmax under softmax(logits) (the draft's confidence): 64 blocks, the last one combines
constexpr int CF_B = 64;
__global__ void __launch_bounds__(256) k_conf(const float* __restrict__ lg, float* part, int* ticket, float* out) {
    const int per = (VOCAB + CF_B - 1) / CF_B, b0 = blockIdx.x * per, b1 = min(b0 + per, VOCAB);
    float m = -INFINITY;
    for (int i = b0 + threadIdx.x; i < b1; i += 256) m = fmaxf(m, lg[i]);
    __shared__ float sh[8];
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    m = sh[0]; for (int j = 1; j < 8; ++j) m = fmaxf(m, sh[j]);
    __syncthreads();
    float z = 0.f;
    for (int i = b0 + threadIdx.x; i < b1; i += 256) z += __expf(lg[i] - m);
    z = warp_sum(z);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = z;
    __syncthreads();
    __shared__ int last;
    if (threadIdx.x == 0) {
        float a = 0.f; for (int j = 0; j < 8; ++j) a += sh[j];
        part[2 * blockIdx.x] = m; part[2 * blockIdx.x + 1] = a;
        __threadfence();
        last = atomicAdd(ticket, 1) == CF_B - 1;
    }
    __syncthreads();
    if (!last || threadIdx.x) return;
    __threadfence();
    float M = -INFINITY;
    for (int b = 0; b < CF_B; ++b) M = fmaxf(M, __ldcg(part + 2 * b));
    float Z = 0.f;
    for (int b = 0; b < CF_B; ++b) Z += __ldcg(part + 2 * b + 1) * __expf(__ldcg(part + 2 * b) - M);
    *out = 1.f / Z;
    *ticket = 0;
}

__global__ void k_copyE(const float* __restrict__ src, float* __restrict__ dst) {
    for (int i = threadIdx.x; i < E; i += blockDim.x) dst[i] = src[i];
}
}  // namespace spk

// GatedNorm finishes on a scratch set (Engine::pre / post work on the trunk's s only)
static inline void gn_pre(Scr& S, const GNW& g, float* yf, cudaStream_t st, int nparts = GN_B) {
    GnFin a{}; a.src = S.x; a.parts = S.partA; a.nparts = nparts; a.g = g; a.act = S.actE; a.yf = yf;
    k_gn_fin<false><<<GN_B, GN_T, 0, st>>>(a);
    CK(cudaGetLastError());
}
static inline void gn_post(Scr& S, const float* src, const float* parts, int nparts, const GNW& g, const GNW& next, cudaStream_t st) {
    GnFin a{}; a.src = src; a.parts = parts; a.nparts = nparts; a.g = g; a.x = S.x; a.next = next; a.parts_out = S.partA; a.yout = nullptr;
    k_gn_fin<true><<<GN_B, GN_T, 0, st>>>(a);
    CK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------ MTP drafter
struct Mtp {
    Engine& e;
    Scr ms{};                         // own pos / tok / pred / x / partials / hout / logits; the rest is the trunk's scratch
    float *h = nullptr;               // [E] hidden input of the next step
    float *ebuf = nullptr, *cat = nullptr, *xpre = nullptr;
    float *partE = nullptr, *partH = nullptr;
    int8_t* act5 = nullptr;           // q8_1 of the 5120 concatenation (4-bit file)
    int chain_prenorm = 0;            // chained hidden: 0 = hn (normed, llama.cpp), 1 = x (prenorm, SGLang)
    cudaGraphExec_t g_head = nullptr, g_nohead = nullptr;
    std::map<std::string, std::vector<float>>* taps = nullptr;   // eager runs: per-step copies of intermediates
    bool fx = false;
    WQ head8{};                       // FP8 file: FP8 copy of the BF16 MTP head (drafting), empty = use the BF16 head
    bool use8 = true;                 // use head8 when present (recapture after changing)
    int dh_n = 0;                     // draft head rows (0 = none); dh_ids [dh_n] token ids, dh_lg [dh_n] logits
    int* dh_ids = nullptr; float* dh_lg = nullptr;
    WQ dhw{};                         // the subset rows: FP8 copy (fx) or gathered Q4_K rows (qs, meta)
    bool use_dh = true;               // use the draft head when present (recapture after changing)
    void make_dh(const std::string& path, int n) {
        std::vector<int> r;
        if (FILE* f = fopen(path.c_str(), "rb")) { int v; while (fread(&v, 4, 1, f) == 1) r.push_back(v); fclose(f); }
        n = std::min<int>(n, (int) r.size()) / 128 * 128;
        if (n <= 0) { fprintf(stderr, "mtp: draft head rank file %s unreadable\n", path.c_str()); exit(1); }
        const Model& m = e.m;
        dh_n = n;
        CK(cudaMalloc(&dh_ids, n * 4)); CK(cudaMalloc(&dh_lg, n * 4));
        CK(cudaMemcpy(dh_ids, r.data(), n * 4, cudaMemcpyHostToDevice));
        dhw = WQ{}; dhw.rows = n;
        size_t bytes = 0;
        if (fx) {   // gather BF16 rows, FP8 copy of the subset (scales per 128 x 128 block of the subset)
            uint16_t* tmp; CK(cudaMalloc(&tmp, (size_t) n * E * 2));
            spk::k_gather_rows<<<1024, 256, 0, e.st>>>((const uint8_t*) m.mtp_head.p[0], (uint8_t*) tmp, dh_ids, (long) E * 2, n);
            uint8_t* q; float* sc;
            CK(cudaMalloc(&q, (size_t) n * E)); CK(cudaMalloc(&sc, (size_t) (n / 128) * (E / 128) * 4));
            spk::k_f8_scales<<<(n / 128) * (E / 128), 256, 0, e.st>>>(tmp, E, sc);
            spk::k_f8_codes<<<1024, 256, 0, e.st>>>(tmp, (long) n * E, E, sc, q);
            CK(cudaStreamSynchronize(e.st)); CK(cudaFree(tmp));
            dhw.fmt = F_F8; dhw.p[0] = q; dhw.p[1] = sc;
            bytes = (size_t) n * E + (n / 128) * (E / 128) * 4;
        } else {    // Q4_K rows as repacked (mv::FQ4K: qs E/2 bytes per row, meta E/256 x 16 bytes per row)
            uint8_t *qs, *meta;
            CK(cudaMalloc(&qs, (size_t) n * (E / 2))); CK(cudaMalloc(&meta, (size_t) n * (E / 256) * 16));
            spk::k_gather_rows<<<1024, 256, 0, e.st>>>((const uint8_t*) m.mtp_head.p[0], qs, dh_ids, E / 2, n);
            spk::k_gather_rows<<<1024, 256, 0, e.st>>>((const uint8_t*) m.mtp_head.p[1], meta, dh_ids, (E / 256) * 16, n);
            CK(cudaStreamSynchronize(e.st));
            dhw.fmt = F_Q4_K; dhw.p[0] = qs; dhw.p[1] = meta;
            bytes = (size_t) n * (E / 2 + (E / 256) * 16);
        }
        spk::k_fill<<<256, 256, 0, e.st>>>(ms.logits, VOCAB, -INFINITY);
        CK(cudaStreamSynchronize(e.st));
        printf("mtp: draft head, %d most probable rows (%s, %.1f MB)\n", n, fx ? "FP8" : "Q4_K", bytes / 1e6);
    }
    float* conf_part = nullptr; int* conf_ticket = nullptr;
    void make_head8() {
        const Model& m = e.m;
        const size_t n = (size_t) VOCAB * E;
        uint8_t* q; float* sc;
        CK(cudaMalloc(&q, n)); CK(cudaMalloc(&sc, (size_t) (VOCAB / 128) * (E / 128) * 4));
        spk::k_f8_scales<<<(VOCAB / 128) * (E / 128), 256, 0, e.st>>>((const uint16_t*) m.mtp_head.p[0], E, sc);
        spk::k_f8_codes<<<1024, 256, 0, e.st>>>((const uint16_t*) m.mtp_head.p[0], (long) n, E, sc, q);
        CK(cudaStreamSynchronize(e.st));
        head8 = WQ{}; head8.fmt = F_F8; head8.p[0] = q; head8.p[1] = sc; head8.rows = VOCAB;
        printf("mtp: FP8 copy of the MTP head for drafting (%.1f MB instead of %.1f)\n", (n + (VOCAB / 128) * (E / 128) * 4) / 1e6, n * 2 / 1e6);
    }
    // confidence of the last step's argmax -> out (device float)
    void conf(float* out) { spk::k_conf<<<spk::CF_B, 256, 0, e.st>>>(ms.logits, conf_part, conf_ticket, out); CK(cudaGetLastError()); }

    explicit Mtp(Engine& en) : e(en) {
        const Model& m = e.m;
        const Layer& L = m.L[MTP_LAYER];
        fx = e.fx;
        const bool ok4 = m.mtp_eh.fmt == F_Q4_K && m.mtp_head.fmt == F_Q4_K && m.mtp_embd.fmt == F_Q4_K && L.gate.fmt == F_Q4_K;
        const bool okx = m.mtp_eh.fmt == F_BF16 && m.mtp_head.fmt == F_BF16 && m.mtp_embd.fmt == F_BF16 && L.gate.fmt == F_BF16 &&
                         L.up.fmt == F_BF16 && L.down.fmt == F_BF16;
        if (!e.mtp || !L.mla || !L.dense || !(fx ? okx : ok4)) {
            fprintf(stderr, "mtp: block not loaded or unexpected formats (eh %s head %s embd %s gate %s)\n", fmt_name(m.mtp_eh.fmt),
                    fmt_name(m.mtp_head.fmt), fmt_name(m.mtp_embd.fmt), fmt_name(L.gate.fmt));
            exit(1);
        }
        auto da = [](size_t n) { void* p; CK(cudaMalloc(&p, n)); CK(cudaMemset(p, 0, n)); return p; };
        ms = e.s;
        ms.pos = (int*) da(4); ms.tok = (int*) da(4); ms.pred = (int*) da(4);
        ms.x = (float*) da(E * 4);
        ms.partA = (float*) da(MAX_PARTS * NP * 4);
        ms.hout = (float*) da(E * 4); ms.logits = (float*) da((size_t) VOCAB * 4);
        ms.bmax = (float*) da(AM_BLOCKS * 4); ms.bidx = (int*) da(AM_BLOCKS * 4); ms.ticket = (int*) da(16);
        ms.ring = nullptr; ms.forced = nullptr;
        h = (float*) da(E * 4); ebuf = (float*) da(E * 4); cat = (float*) da(2 * E * 4); xpre = (float*) da(E * 4);
        partE = (float*) da(GN_B * NP * 4); partH = (float*) da(GN_B * NP * 4);
        act5 = (int8_t*) da(q8_bytes(2 * E));
        conf_part = (float*) da(spk::CF_B * 2 * 4); conf_ticket = (int*) da(16);
        if (fx && !getenv("G4_MTP_HEAD_BF16")) make_head8();
        CK(cudaDeviceSynchronize());
        if (!g_dh_rank.empty() && g_dh_n > 0) make_dh(g_dh_rank, g_dh_n);
        // cudaMemset runs on the legacy stream, which a non-blocking stream does not wait for: without this, a
        // zeroing (of these buffers or of the engine's scratch) can land after the first step has written them
        CK(cudaDeviceSynchronize());
    }
    void reset_cache() {
        MlaState& c = e.mst[MTP_LAYER];
        CK(cudaMemsetAsync(c.kv, 0, (size_t) c.max_ctx * MLA_KV * 2, e.st));
        CK(cudaMemsetAsync(c.ik, 0, (size_t) c.max_ctx * IDX_D * 2, e.st));
    }
    void tap(const char* name, const float* d, int n) {
        if (!taps) return;
        CK(cudaStreamSynchronize(e.st));
        auto& v = (*taps)[name];
        const size_t o = v.size();
        v.resize(o + n);
        CK(cudaMemcpy(v.data() + o, d, (size_t) n * 4, cudaMemcpyDeviceToHost));
    }
    // decoder layer 32 on ms (x and partA = attn_norm partials on entry); the trunk's layer body for an MLA layer
    // with the dense FFN, in both weight formats
    void layer() {
        const Model& m = e.m;
        const Layer& L = m.L[MTP_LAYER];
        cudaStream_t st = e.st;
        Scr& s = ms;
        gn_pre(s, L.attn_norm, s.xnf, st);
        if (fx) {
            SegX P{}; P.nseg = L.nproj; P.x = s.xnf; P.y = s.proj;
            int nb = 0;
            for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks_fx(L.proj[k].w); }
            P.blk0[L.nproj] = nb;
            k_proj_fx<<<nb, PJ_NW * 32, 0, st>>>(P);
        } else {
            SegP P{}; P.nseg = L.nproj; P.a = s.actE; P.y = s.proj;
            int nb = 0;
            for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
            P.blk0[L.nproj] = nb;
            k_mv_seg<<<nb, SEG_NW * 32, 0, st>>>(P);
        }
        CK(cudaGetLastError());
        {
            MlaIO io; io.pos = s.pos; io.proj = s.proj; io.out_q8 = s.actV; io.out_f32 = s.vf;
            io.force_sel = nullptr; io.sel_out = nullptr; io.scratch = e.mla_scr; io.layer = MTP_LAYER;
            mla_enqueue(L.mla_w, e.mst[MTP_LAYER], io, st);
        }
        tap("attn_block", s.vf, GDN_VD);
        int out_parts = E / 8;
        if (fx) {
            out_parts = E / 16;
            k_out_f8<<<out_parts, OUT_NW_F * 32, 0, st>>>(L.out, s.vf, s.m, L.post_attn_norm, s.partB);
        } else if (e.out_q8) {
            auto f = mv::FQ4K<GDN_VD>::mk(L.out.p[0], L.out.p[1], 0, 0);
            k_mv_part<mv::FQ4K<GDN_VD>, GDN_VD, 8><<<E / 8, 256, 0, st>>>(f, s.actV, s.m, L.post_attn_norm, s.partB);
        } else if (e.out_rows == 8) {
            k_mv_part_q4kf<GDN_VD, 8><<<E / 8, 256, 0, st>>>(L.out, s.vf, s.m, L.post_attn_norm, s.partB);
        } else {
            out_parts = E / e.out_rows;
            auto go = [&](auto kern) { kern<<<out_parts, 256, 0, st>>>(L.out, s.vf, s.m, L.post_attn_norm, s.partB); };
            if (e.out_x16) {
                if (e.out_rows == 16) go(k_mv_part_q4kf2<GDN_VD, 16, 1>);
                else if (e.out_rows == 64) go(k_mv_part_q4kf2<GDN_VD, 64, 1>);
                else go(k_mv_part_q4kf2<GDN_VD, 32, 1>);
            } else {
                if (e.out_rows == 16) go(k_mv_part_q4kf2<GDN_VD, 16, 0>);
                else if (e.out_rows == 64) go(k_mv_part_q4kf2<GDN_VD, 64, 0>);
                else go(k_mv_part_q4kf2<GDN_VD, 32, 0>);
            }
        }
        CK(cudaGetLastError());
        tap("attn_out", s.m, E);
        gn_post(s, s.m, s.partB, out_parts, L.post_attn_norm, L.ffn_norm, st);
        tap("attn_residual", s.x, E);
        gn_pre(s, L.ffn_norm, s.xnf, st);
        int nparts = 0;
        if (fx) {
            k_ffn_gu_fx<FF0><<<dim3(FF0 / 16, 1), GU_NW_F * 32, 0, st>>>(L.gate, L.up, L.gate, L.up, s.xnf, nullptr, s.actDf);
            CK(cudaGetLastError());
            nparts = E / 16;
            k_ffn_dn_fx<FF0, DD_NW_F, 1><<<nparts, DD_NW_F * 32, 0, st>>>(L.down, L.down, s.actDf, nullptr, nullptr, s.m, L.post_ffw_norm, s.partB);
        } else {
            auto g = mv::FQ4K<E>::mk(L.gate.p[0], L.gate.p[1], 0, 0), u = mv::FQ4K<E>::mk(L.up.p[0], L.up.p[1], 0, 0);
            k_ffn_gu<mv::FQ4K<E>, FF0><<<dim3(FF0 / 32, 1), GU_NW * 32, 0, st>>>(g, u, g, u, s.actE, nullptr, s.actD);
            CK(cudaGetLastError());
            with_fmt<FF0>(L.down, [&](auto d) {
                using F = decltype(d);
                constexpr int RPW = mv::rpw_for(F::CPR);
                nparts = E / (8 * RPW);
                k_ffn_dn<F, FF0, 1, 8><<<nparts, 256, 0, st>>>(d, d, s.actD, nullptr, nullptr, s.m, L.post_ffw_norm, s.partB);
            });
        }
        CK(cudaGetLastError());
        tap("ffn_out", s.m, E);
        gn_post(s, s.m, s.partB, nparts, L.post_ffw_norm, m.mtp_shead_norm, st);
        tap("l_out", s.x, E);
    }
    // one step on (h, *ms.tok) at *ms.pos; head: hn, logits, argmax -> ms.pred; no head: only the cache rows (catch-up)
    void enqueue(bool head) {
        using namespace spk;
        const Model& m = e.m;
        cudaStream_t st = e.st;
        if (fx) k_mtp_in<true><<<GN_B, GN_T, 0, st>>>(ms.tok, m.mtp_embd, m.mtp_enorm, m.mtp_hnorm, h, ebuf, partE, partH);
        else k_mtp_in<false><<<GN_B, GN_T, 0, st>>>(ms.tok, m.mtp_embd, m.mtp_enorm, m.mtp_hnorm, h, ebuf, partE, partH);
        CK(cudaGetLastError());
        {
            GnFin a{}; a.src = ebuf; a.parts = partE; a.nparts = GN_B; a.g = m.mtp_enorm; a.act = ms.actE; a.yf = cat;
            k_gn_fin<false><<<GN_B, GN_T, 0, st>>>(a);
            GnFin b{}; b.src = h; b.parts = partH; b.nparts = GN_B; b.g = m.mtp_hnorm; b.act = ms.actE; b.yf = cat + E;
            k_gn_fin<false><<<GN_B, GN_T, 0, st>>>(b);
            CK(cudaGetLastError());
        }
        tap("enorm", cat, E);
        tap("hnorm", cat + E, E);
        if (fx) {
            wf8::k_mv_bf16<2 * E, 10, 1, 1, 3><<<E / 16, 10 * 32, 0, st>>>(bfw(m.mtp_eh), cat, 0, ms.x, 0);
        } else {
            k_q8_n<<<2 * E / 256, 256, 0, st>>>(cat, 2 * E, act5);
            auto f = mv::FQ4K<2 * E>::mk(m.mtp_eh.p[0], m.mtp_eh.p[1], 0, 0);
            k_mv_part<mv::FQ4K<2 * E>, 2 * E, 8><<<E / 8, 256, 0, st>>>(f, act5, ms.x, m.L[MTP_LAYER].attn_norm, ms.partB);
        }
        k_vec_parts<<<GN_B, GN_T, 0, st>>>(ms.x, m.L[MTP_LAYER].attn_norm, ms.partA);
        CK(cudaGetLastError());
        tap("eh_proj", ms.x, E);
        layer();
        k_copyE<<<1, 256, 0, st>>>(ms.x, xpre);
        if (!head) return;
        head_part();
    }
    // shared-head norm of ms.x (partials in ms.partA), head, argmax -> ms.hout / ms.logits / ms.pred
    void head_part() {
        const Model& m = e.m;
        cudaStream_t st = e.st;
        gn_pre(ms, m.mtp_shead_norm, ms.hout, st);
        tap("hout", ms.hout, E);
        if (dh_n && use_dh) {   // draft head: the subset rows, scattered into the -inf filled logits
            if (fx) spk::k_head_f8<<<dh_n / 16, HD_NW_F * 32, 0, st>>>(dhw, ms.hout, dh_lg);
            else {
                auto f = mv::FQ4K<E>::mk(dhw.p[0], dhw.p[1], 0, 0);
                const int rows_per_block = HEAD_NW * mv::rpw_for(E / 32);
                k_head<mv::FQ4K<E>><<<(dh_n + rows_per_block - 1) / rows_per_block, HEAD_NW * 32, 0, st>>>(f, ms.actE, dh_lg);
            }
            spk::k_scatter<<<(dh_n + 255) / 256, 256, 0, st>>>(dh_lg, dh_ids, dh_n, ms.logits);
        } else if (fx && head8.p[0] && use8) {
            spk::k_head_f8<<<VOCAB / 16, HD_NW_F * 32, 0, st>>>(head8, ms.hout, ms.logits);
        } else if (fx) {
            k_head_bf<<<VOCAB / 16, HD_NW_F * 32, 0, st>>>((const uint16_t*) m.mtp_head.p[0], ms.hout, ms.logits);
        } else {
            auto f = mv::FQ4K<E>::mk(m.mtp_head.p[0], m.mtp_head.p[1], 0, 0);
            const int rows_per_block = HEAD_NW * mv::rpw_for(E / 32);
            k_head<mv::FQ4K<E>><<<(VOCAB + rows_per_block - 1) / rows_per_block, HEAD_NW * 32, 0, st>>>(f, ms.actE, ms.logits);
        }
        CK(cudaGetLastError());
        k_argmax<<<AM_BLOCKS, 256, 0, st>>>(ms, 0, 0);
        CK(cudaGetLastError());
    }
    void capture() {
        auto cap = [&](bool head) {
            cudaGraph_t g; cudaGraphExec_t ex;
            CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal));
            enqueue(head);
            CK(cudaStreamEndCapture(e.st, &g));
            CK(cudaGraphInstantiate(&ex, g, 0));
            CK(cudaGraphDestroy(g));
            return ex;
        };
        auto* t = taps; taps = nullptr;
        enqueue(true);   // eager first (kernel attributes)
        CK(cudaStreamSynchronize(e.st));
        g_head = cap(true); g_nohead = cap(false);
        taps = t;
    }
    void step(bool head) {
        if (g_head && !taps) CK(cudaGraphLaunch(head ? g_head : g_nohead, e.st));
        else enqueue(head);
    }
    // host inputs (h_host = nullptr: zero hidden)
    void set(const float* h_host, int tok, int pos) {
        if (h_host) CK(cudaMemcpyAsync(h, h_host, E * 4, cudaMemcpyHostToDevice, e.st));
        else CK(cudaMemsetAsync(h, 0, E * 4, e.st));
        set_tp(tok, pos);
    }
    void set_tp(int tok, int pos) {
        CK(cudaMemcpyAsync(ms.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(ms.pos, &pos, 4, cudaMemcpyHostToDevice, e.st));
    }
    // the chained hidden of the last step with head -> h
    void chain() { spk::k_copyE<<<1, 256, 0, e.st>>>(chain_prenorm ? xpre : ms.hout, h); CK(cudaGetLastError()); }
};

// bytes one MTP step reads (weights; one embedding row; caches not counted); head = with the shared head
static double mtp_step_bytes(const Model& m, bool head) {
    double b = 0;
    for (const auto& r : m.recs) {
        if (r.name.rfind("blk.32.", 0) != 0) continue;
        if (r.name.find("embed_tokens") != std::string::npos) { b += (double) r.file_bytes / VOCAB; continue; }
        if (r.name.find("shared_head_head") != std::string::npos && !head) continue;
        b += r.store == 2 ? r.file_bytes / 2.0 : (double) r.file_bytes;   // F32 gates stored as BF16
    }
    return b;
}

// ------------------------------------------------------------------------------------------ host helpers
static std::vector<float> read_floats(const std::string& p) {   // .f32 or .f64 -> float
    auto v = read_file(p);
    std::vector<float> r;
    if (p.size() > 4 && p.substr(p.size() - 4) == ".f64") {
        r.resize(v.size() / 8);
        const double* d = (const double*) v.data();
        for (size_t i = 0; i < r.size(); ++i) r[i] = (float) d[i];
    } else {
        r.resize(v.size() / 4);
        memcpy(r.data(), v.data(), r.size() * 4);
    }
    return r;
}
// a dump tensor: <dir>/<name>.f64 | .f32 | concatenated .c<k>.f32 (llama.cpp); empty if absent
static std::vector<float> ref_tensor(const std::string& dir, const std::string& name) {
    for (const char* ext : {".f64", ".f32"}) if (exists(dir + "/" + name + ext)) return read_floats(dir + "/" + name + ext);
    std::vector<float> r;
    for (int c = 0; exists(dir + "/" + name + ".c" + std::to_string(c) + ".f32"); ++c) {
        auto v = read_floats(dir + "/" + name + ".c" + std::to_string(c) + ".f32");
        r.insert(r.end(), v.begin(), v.end());
    }
    return r;
}
static double rel_rms(const float* a, const float* r, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) { const double d = (double) a[i] - r[i]; num += d * d; den += (double) r[i] * r[i]; }
    return std::sqrt(num / std::max(den, 1e-300));
}
static void softmax_t(const float* lg, int n, double temp, std::vector<double>& p) {
    p.resize(n);
    double mx = -1e300;
    for (int i = 0; i < n; ++i) mx = std::max(mx, (double) lg[i]);
    double s = 0;
    for (int i = 0; i < n; ++i) { p[i] = std::exp(((double) lg[i] - mx) / temp); s += p[i]; }
    for (int i = 0; i < n; ++i) p[i] /= s;
}
static double kld(const float* ref, const float* eng, int n) {   // KL(ref || eng), temperature 1
    std::vector<double> p, q;
    softmax_t(ref, n, 1.0, p); softmax_t(eng, n, 1.0, q);
    double k = 0;
    for (int i = 0; i < n; ++i) if (p[i] > 0) k += p[i] * (std::log(p[i]) - std::log(std::max(q[i], 1e-300)));
    return k;
}
static int argmax_h(const float* v, int n) { return (int) (std::max_element(v, v + n) - v); }
// softmax(l / T), then top-p (sorted nucleus)
static void dist_tp(const float* lg, int n, double temp, double top_p, std::vector<double>& p) {
    softmax_t(lg, n, temp, p);
    if (top_p >= 1.0) return;
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return p[a] > p[b] || (p[a] == p[b] && a < b); });
    double cum = 0; int keep = n;
    for (int i = 0; i < n; ++i) { cum += p[idx[i]]; if (cum >= top_p) { keep = i + 1; break; } }
    double s = 0;
    for (int i = keep; i < n; ++i) p[idx[i]] = 0;
    for (int i = 0; i < keep; ++i) s += p[idx[i]];
    for (int i = 0; i < keep; ++i) p[idx[i]] /= s;
}
static double overlap(const std::vector<double>& p, const std::vector<double>& q) {
    double a = 0;
    for (size_t i = 0; i < p.size(); ++i) a += std::min(p[i], q[i]);
    return a;
}
static std::vector<int> read_i32(const std::string& p) {
    auto v = read_file(p);
    std::vector<int> r(v.size() / 4);
    memcpy(r.data(), v.data(), r.size() * 4);
    return r;
}

// ------------------------------------------------------------------------------------------ g4 mtpcheck
// The MTP forward pass on a reference's own trunk hidden states, compared with that reference's MTP outputs.
//   --ref DIR            llama.cpp g4dump MTP set (tokens.i32, h_nextn, mtp.*): zero-row convention, rows 0..T-1
//   --ref DIR --fp64     FP64 reference dir (result_norm.f64, mtp_logits.f32, mtp_*.f64) with --tokens F;
//                        --zero-row if the reference ran with --mtp-zero-row (its outputs then start at row 1)
// Only the MTP block and the globals are loaded: a one-layer job.
static int cmd_mtpcheck(const Args& a) {
    apply_rope_flag(a);
    const std::string dir = a.str("ref");
    const bool fp64 = a.has("fp64");
    const bool zr = fp64 ? a.has("zero-row") : true;
    std::vector<int> toks = read_i32(fp64 ? a.str("tokens") : dir + "/tokens.i32");
    std::vector<float> H = fp64 ? read_floats(dir + "/result_norm.f64") : ref_tensor(dir, "h_nextn");
    std::vector<float> RL = fp64 ? read_floats(dir + "/mtp_logits.f32") : ref_tensor(dir, "mtp.result_output");
    const int nref = (int) (RL.size() / VOCAB);
    const int Th = (int) (H.size() / E);
    if (RL.empty() || Th < 2) { fprintf(stderr, "mtpcheck: missing hidden states or MTP logits in %s\n", dir.c_str()); return 1; }
    // reference row k <-> pair (h_{q-1}, x_q) with q = k (llama.cpp: row 0 = zero hidden) or q = k + 1 (FP64 outputs)
    const int q0 = fp64 ? 1 : 0;
    const int N = std::min<int>(nref, (int) a.num("n", nref));
    printf("mtpcheck: %s (%s), %zu tokens, %d hidden rows, %d MTP rows, convention %s\n", dir.c_str(), fp64 ? "FP64" : "llama.cpp", toks.size(), Th, nref,
           zr ? "zero row (pair q at position q)" : "no zero row (pair q at position q-1)");
    g_mtp = true;
    Engine e;
    e.load_mask = 1ull << MTP_LAYER;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", 4096));
    Mtp M(e);
    std::map<std::string, std::vector<float>> taps;
    if (a.has("warm")) { M.set(nullptr, 1, 0); M.enqueue(true); CK(cudaStreamSynchronize(e.st)); }
    M.reset_cache();
    std::vector<float> lg(VOCAB);
    if (zr && fp64) { M.set(nullptr, toks[0], 0); M.enqueue(false); }   // the zero-hidden entry the reference also has
    M.taps = &taps;
    double ksum = 0, kmax = 0; int top1 = 0, tr = 0, ntr = 0;
    std::vector<int> greedy = fp64 ? std::vector<int>() : read_i32(dir + "/greedy.i32");
    if (fp64) { auto L = read_floats(dir + "/logits.f32"); for (size_t t = 0; t < L.size() / VOCAB; ++t) greedy.push_back(argmax_h(&L[t * VOCAB], VOCAB)); }
    std::vector<double> kl_row;
    for (int k = 0; k < N; ++k) {
        const int q = q0 + k;
        M.set(q == 0 ? nullptr : &H[(size_t) (q - 1) * E], toks[q], zr ? q : q - 1);
        M.enqueue(true);
        CK(cudaMemcpyAsync(lg.data(), M.ms.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        const float* r = &RL[(size_t) k * VOCAB];
        const double kl = kld(r, lg.data(), VOCAB);
        kl_row.push_back(kl);
        ksum += kl; kmax = std::max(kmax, kl);
        const int ae = argmax_h(lg.data(), VOCAB);
        top1 += ae == argmax_h(r, VOCAB);
        if (q < (int) greedy.size()) { tr += ae == greedy[q]; ++ntr; }
    }
    printf("logits: KLD(ref||engine) mean %.3e max %.3e, top-1 %d/%d; engine draft == reference trunk greedy %d/%d\n", ksum / N, kmax, top1, N, tr, ntr);
    printf("KLD per row (first 8):");
    for (int k = 0; k < std::min(N, 8); ++k) printf(" %.2e", kl_row[k]);
    printf("\nKLD rows 8..: mean %.3e\n", N > 8 ? std::accumulate(kl_row.begin() + 8, kl_row.end(), 0.0) / (N - 8) : 0.0);
    if (getenv("G4_MTP_DEBUG")) {
        for (const char* nm : {"enorm", "hnorm", "eh_proj"}) {
            auto& v = taps[nm];
            for (int r = 0; r < std::min(N, 2); ++r) { printf("%s row %d:", nm, r); for (int i = 0; i < 6; ++i) printf(" %.6f", v[(size_t) r * E + i]); printf("\n"); }
        }
    }
    struct Pair { const char* eng; const char* ref_l; const char* ref_f; };
    const Pair pairs[] = {
        {"enorm", "mtp.mtp_enorm-32", nullptr},  {"hnorm", "mtp.mtp_hnorm-32", nullptr},
        {"eh_proj", "mtp.mtp_eh_proj-32", "mtp_eh_proj"},
        {"attn_out", "mtp.mtp_attn_out-32", "mtp_attn_out-32"},       {"attn_residual", "mtp.mtp_attn_residual-32", "mtp_attn_residual-32"},
        {"ffn_out", "mtp.mtp_ffn_out-32", "mtp_ffn_out-32"},          {"l_out", "mtp.mtp_ffn_residual-32", "mtp_l_out-32"},
        {"hout", "mtp.mtp_shared_head_norm", "mtp_h_normed"},
    };
    for (const auto& p : pairs) {
        auto it = taps.find(p.eng);
        const char* rn = fp64 ? p.ref_f : p.ref_l;
        if (it == taps.end() || !rn) continue;
        auto R = ref_tensor(dir, rn);
        // FP64 dumps of the MTP block include the zero row when the reference ran with it
        const size_t off = (fp64 && zr && R.size() >= (size_t) (N + 1) * E) ? (size_t) E : 0;
        if (R.size() < off + (size_t) N * E) { printf("  %-14s (no reference rows)\n", p.eng); continue; }
        const float* ev = it->second.data();
        printf("  %-14s vs %-28s rel RMS all %.3e", p.eng, rn, rel_rms(ev, R.data() + off, (size_t) N * E));
        printf("  row0 %.3e", rel_rms(ev, R.data() + off, E));
        if (N > 1) printf("  rows 1.. %.3e", rel_rms(ev + E, R.data() + off + E, (size_t) (N - 1) * E));
        printf("\n");
    }
    return 0;
}

// ------------------------------------------------------------------------------------------ g4 mtpeval
// Offline draft acceptance. Per prompt the trunk generates n tokens (greedy, or sampled with --temp / --top-p /
// --seed) token by token through the decode graph; every position's output-normed hidden h_p and (sampled) the
// trunk logits are kept. Then for each convention (zero row or not) the MTP block catches up over the prompt and,
// for every anchor p (a generated position), runs step 1 on (h_p, y_{p+1}) -> draft 1 for y_{p+2}; steps 2 and 3
// chain the step's own hidden (normed and prenorm, each from the same step 1) with the trajectory's tokens
// y_{p+2}, y_{p+3} -> drafts 2, 3 for y_{p+3}, y_{p+4}. Greedy: a draft counts as accepted iff it equals the
// trajectory token; the conditional rates d2|d1 and d3|d1,d2 are exactly those of greedy speculation. Sampled: the
// acceptance of a draft drawn from q against the target p under the lossless rule is sum_x min(p, q); drafts 2 and 3
// are evaluated with the trajectory's tokens as the earlier drafts (an approximation).
static int cmd_mtpeval(const Args& a) {
    g_mtp = true;
    apply_rope_flag(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!g4fe::init(model.c_str())) return 1;
    std::vector<std::string> files;
    { std::stringstream ss(a.str("prompts")); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) files.push_back(x); }
    const int ngen = (int) a.num("n", 256);
    const double top_p = atof(a.str("top-p", "1").c_str());
    std::vector<double> temps;
    { std::stringstream ss(a.str("temps", a.str("temp", "0"))); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) temps.push_back(atof(x.c_str())); }
    Engine e;
    e.init(model.c_str(), (int) a.num("ctx", 8192));
    e.capture_all();
    Mtp M(e);
    M.capture();
    printf("weights: %s; mtp step bytes: %.1f MB with head, %.1f MB without\n", e.fx ? "FP8" : "4-bit", mtp_step_bytes(e.m, true) / 1e6,
           mtp_step_bytes(e.m, false) / 1e6);
    {   // cost of one MTP step (graph replay), head and no head; and of a trunk step for scale
        M.set(nullptr, 1, 0);
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int hd = 1; hd >= 0; --hd) {
            for (int i = 0; i < 5; ++i) M.step(hd);
            CK(cudaEventRecord(e0, e.st));
            for (int i = 0; i < 50; ++i) M.step(hd);
            CK(cudaEventRecord(e1, e.st));
            CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            printf("mtp step %s: %.3f ms (%.1f GB/s on its weight bytes)\n", hd ? "with head" : "without head (catch-up)", ms / 50,
                   mtp_step_bytes(e.m, hd) / (ms / 50 * 1e-3) / 1e9);
        }
        e.reset();
        int tok = 1;
        CK(cudaMemcpy(e.s.tok, &tok, 4, cudaMemcpyHostToDevice));
        for (int i = 0; i < 4; ++i) e.launch(true);
        CK(cudaEventRecord(e0, e.st));
        for (int i = 0; i < 32; ++i) e.launch(true);
        CK(cudaEventRecord(e1, e.st));
        CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("trunk step: %.3f ms\n", ms / 32);
    }
    std::vector<float> lg(VOCAB);
    std::vector<int> heads{M.dh_n ? 2 : 1};   // 2 = draft head (subset), 1 = FP8 copy / file head, 0 = BF16 head
    if (a.has("both-heads") && M.head8.p[0]) heads = {1, 0};
    if (a.has("dh-compare") && M.dh_n) heads = {2, 1};
    for (const int hv : heads) {
    const int h8 = hv >= 1;
    if (M.head8.p[0] || M.dh_n) {
        M.use8 = h8; M.use_dh = hv == 2; M.g_head = M.g_nohead = nullptr; M.capture();
        if (hv == 2) spk::k_fill<<<256, 256, 0, e.st>>>(M.ms.logits, VOCAB, -INFINITY);
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        M.set(nullptr, 1, 0);
        for (int i = 0; i < 5; ++i) M.step(true);
        CK(cudaEventRecord(e0, e.st));
        for (int i = 0; i < 50; ++i) M.step(true);
        CK(cudaEventRecord(e1, e.st)); CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("\n######## MTP head %s: draft step %.3f ms\n", hv == 2 ? "draft head (subset)" : h8 ? (M.fx ? "FP8 copy" : "Q4_K") : "BF16", ms / 50);
    }
    for (const double temp : temps) {
    const bool sampled = temp > 0;
    printf("\n######## temperature %.2f top_p %.2f\n", temp, top_p);
    // [zero_row][chain][depth]: acceptance sums and counts, all anchors / conditional on the earlier drafts
    double acc[2][2][3] = {}, cacc[2][2][3] = {}; long ncond[2][2][3] = {}, nall[2][2][3] = {};
    for (const auto& fn : files) {
        auto v = read_file(fn);
        std::string text(v.begin(), v.end());
        const bool raw = fn.find(".raw") != std::string::npos;
        const bool think = fn.find(".think") != std::string::npos;
        const std::vector<int> ids = g4fe::tokenize(raw ? text : g4fe::chat_prompt(text, "", think), true);
        const int n0 = (int) ids.size();
        e.reset();
        g4fe::SamplerCfg sc; sc.temp = (float) temp; sc.top_p = (float) top_p; sc.seed = (uint64_t) a.num("seed", 1);
        g4fe::Sampler smp; smp.reset(sc, VOCAB);
        std::vector<int> seq = ids;
        std::vector<float> Hs;                  // [pos][E] trunk hidden h_p of every fed position
        std::vector<std::vector<float>> TL;     // sampled: trunk logits of generated positions (index p - (n0 - 1))
        for (int p = 0; p < n0 + ngen - 1 && p < e.max_ctx - 8; ++p) {
            const int tok = seq[p];
            CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
            e.launch(true);
            Hs.resize((size_t) (p + 1) * E);
            CK(cudaMemcpyAsync(&Hs[(size_t) p * E], e.s.hout, E * 4, cudaMemcpyDeviceToHost, e.st));
            const bool gen = p >= n0 - 1;
            if (gen) CK(cudaMemcpyAsync(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            if (!gen) continue;
            if (sampled) TL.push_back(lg);
            const int nx = smp.sample(lg);
            smp.accept(nx);
            seq.push_back(nx);
            if (nx == 128001 || g4fe::is_eog(nx)) break;
        }
        const int P = (int) Hs.size() / E;      // positions with a hidden state: 0..P-1
        std::string out;
        for (int p = n0; p < (int) seq.size(); ++p) out += g4fe::piece(seq[p]);
        printf("\n=== %s: prompt %d tokens, generated %d\n%s\n---\n", fn.c_str(), n0, (int) seq.size() - n0, out.substr(0, 400).c_str());
        double facc[2][2][3] = {}, fcacc[2][2][3] = {}; long fncond[2][2][3] = {}, fnall[2][2][3] = {};
        std::vector<double> pd, qd;
        std::vector<float> hn(E), hp(E);
        for (int zr = 0; zr < 2; ++zr) {
            const int off = zr ? 0 : -1;          // MTP position of the pair (h_{q-1}, x_q) = q + off
            M.reset_cache();
            if (zr) { M.set(nullptr, seq[0], 0); M.step(false); }
            for (int q = 1; q < n0; ++q) { M.set(&Hs[(size_t) (q - 1) * E], seq[q], q + off); M.step(false); }   // prompt catch-up
            for (int p = n0 - 1; p + 2 < (int) seq.size() && p < P; ++p) {
                M.set(&Hs[(size_t) p * E], seq[p + 1], p + 1 + off);      // step 1: a true catch-up pair -> draft 1 for seq[p+2]
                M.step(true);
                CK(cudaMemcpyAsync(lg.data(), M.ms.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaMemcpyAsync(hn.data(), M.ms.hout, E * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaMemcpyAsync(hp.data(), M.xpre, E * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                std::vector<float> lg1 = lg;
                for (int ch = 0; ch < 2; ++ch) {
                    M.chain_prenorm = ch;
                    bool prev_ok = true;
                    for (int d = 0; d < 3; ++d) {
                        const int tgt = p + 2 + d;         // trajectory index the draft predicts
                        if (tgt >= (int) seq.size()) break;
                        if (d == 0) lg = lg1;
                        else {
                            M.set(d == 1 ? (ch ? hp.data() : hn.data()) : nullptr, seq[tgt - 1], tgt - 1 + off);
                            if (d > 1) M.chain();
                            M.step(true);
                            CK(cudaMemcpyAsync(lg.data(), M.ms.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                            CK(cudaStreamSynchronize(e.st));
                        }
                        double av;
                        if (!sampled) av = argmax_h(lg.data(), VOCAB) == seq[tgt] ? 1.0 : 0.0;
                        else {
                            const int ti = tgt - 1 - (n0 - 1);   // trunk logits at position tgt - 1 predict seq[tgt]
                            if (ti < 0 || ti >= (int) TL.size()) break;
                            dist_tp(TL[ti].data(), VOCAB, temp, top_p, pd);
                            dist_tp(lg.data(), VOCAB, temp, top_p, qd);
                            av = overlap(pd, qd);
                        }
                        facc[zr][ch][d] += av; ++fnall[zr][ch][d];
                        if (sampled || prev_ok) { fcacc[zr][ch][d] += av; ++fncond[zr][ch][d]; }
                        prev_ok = prev_ok && (sampled || av > 0.5);
                    }
                }
            }
        }
        for (int zr = 0; zr < 2; ++zr)
            for (int ch = 0; ch < 2; ++ch) {
                printf("  zero_row %d chain %-7s:", zr, ch ? "prenorm" : "normed");
                for (int d = 0; d < 3; ++d) {
                    printf("  d%d %.3f (cond %.3f, n %ld)", d + 1, facc[zr][ch][d] / std::max(1L, fnall[zr][ch][d]),
                           fcacc[zr][ch][d] / std::max(1L, fncond[zr][ch][d]), fnall[zr][ch][d]);
                    acc[zr][ch][d] += facc[zr][ch][d]; cacc[zr][ch][d] += fcacc[zr][ch][d];
                    ncond[zr][ch][d] += fncond[zr][ch][d]; nall[zr][ch][d] += fnall[zr][ch][d];
                }
                printf("\n");
            }
        fflush(stdout);
    }
    printf("\n=== total, temperature %.2f (%s)\n", temp, sampled ? "sampled: mean sum min(p, q)" : "greedy: draft == trajectory token");
    for (int zr = 0; zr < 2; ++zr)
        for (int ch = 0; ch < 2; ++ch) {
            double c[3];
            for (int d = 0; d < 3; ++d) c[d] = cacc[zr][ch][d] / std::max(1L, ncond[zr][ch][d]);
            printf("  zero_row %d chain %-7s: d1 %.4f  d2|1 %.4f  d3|12 %.4f   (n %ld / %ld / %ld)   tokens/round k=1 %.3f k=2 %.3f k=3 %.3f\n", zr,
                   ch ? "prenorm" : "normed", c[0], c[1], c[2], ncond[zr][ch][0], ncond[zr][ch][1], ncond[zr][ch][2], 1 + c[0], 1 + c[0] + c[0] * c[1],
                   1 + c[0] + c[0] * c[1] + c[0] * c[1] * c[2]);
        }
    fflush(stdout);
    }
    }
    return 0;
}



// ------------------------------------------------------------------------------------------ MTP rows / speculation
namespace spk {
// GatedNorm of whole rows (one block per row; drafting only, so the reduction order is free): x rows -> y rows
__global__ void __launch_bounds__(256) k_gn_rows(const float* __restrict__ x, long ldx, GNW g, float* __restrict__ y, long ldy) {
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float p[NP];
#pragma unroll
    for (int j = 0; j < NP; ++j) p[j] = 0.f;
    for (int i = threadIdx.x; i < E; i += 256) {
        const float v = xr[i], wv = g.w[i] * v;
#pragma unroll
        for (int r = 0; r < 16; ++r) p[r] += bf2f(g.up[r * E + i]) * wv;
        p[16] += v * v;
    }
    __shared__ float sh[8][NP];
    __shared__ float tot[NP];
    __shared__ float u[16];
#pragma unroll
    for (int j = 0; j < NP; ++j) p[j] = warp_sum(p[j]);
    if ((threadIdx.x & 31) == 0)
        for (int j = 0; j < NP; ++j) sh[threadIdx.x >> 5][j] = p[j];
    __syncthreads();
    if (threadIdx.x < NP) { float a = 0.f; for (int w = 0; w < 8; ++w) a += sh[w][threadIdx.x]; tot[threadIdx.x] = a; }
    __syncthreads();
    const float rs = rsqrtf(tot[16] / (float) E + EPS);
    if (threadIdx.x < 16) u[threadIdx.x] = silu(rs * tot[threadIdx.x]);
    __syncthreads();
    float* yr = y + (size_t) blockIdx.x * ldy;
    for (int i = threadIdx.x; i < E; i += 256) yr[i] = 2.f * (xr[i] * rs * g.w[i]) * gn_gate(g, i, u);
}
// R rows of a 4-bit matvec (q8_1 activations, any K): y row r = W x_r
template <class F, int K, int NW>
__global__ void __launch_bounds__(NW * 32) k_mv_r(F f, const int8_t* a, int lda, int R, float* __restrict__ y, int ldy, int rows) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int row0 = (blockIdx.x * NW + (threadIdx.x >> 5)) * RPW;
    if (row0 >= rows) return;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, K, RPW>(f, row0, t);
    const int lane = threadIdx.x & 31;
    for (int r = 0; r < R; ++r) {
        float out[RPW];
        mv::tile_dot<F, K, RPW>(f, t, mv::Act<K>{a + (size_t) r * lda}, out);
#pragma unroll
        for (int i = 0; i < RPW; ++i) if (lane == i) y[(size_t) r * ldy + row0 + i] = out[i];
    }
}
// R rows of an FP8 / BF16 matvec (f32 activations), 16 rows per block
template <int K, int NW>
__global__ void __launch_bounds__(NW * 32) k_mv_fx_r(WQ w, const float* __restrict__ x, int ldx, int R, float* __restrict__ y, int ldy) {
    __shared__ __align__(16) float red[vk::red_nt<NW, 1, 4>()];
    __shared__ float out[16 * 4];
    const long row = (long) blockIdx.x * 16;
    for (int t0 = 0; t0 < R; t0 += 4) {
        const int n = min(4, R - t0);
        vk::with_nt(n, [&](auto c) {
            constexpr int NT = decltype(c)::value;
            vk::blk_nt<K, NW, 1, NT>(&w, &row, x + (size_t) t0 * ldx, ldx, red, out);
            for (int o = threadIdx.x; o < 16 * NT; o += NW * 32) y[(size_t) (t0 + o % NT) * ldy + row + o / NT] = out[o];
            __syncthreads();
        });
    }
}
__global__ void k_inc(int* p) { *p += 1; }
__global__ void k_copy_n(const float* __restrict__ src, float* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
// greedy draft chain on the device: drafts[i] = pred; tok = pred; pos += 1; h = chained hidden
__global__ void k_mtp_adv(const int* pred, int* drafts, int i, int* tok, int* pos, const float* hsrc, float* h) {
    for (int j = threadIdx.x; j < E; j += blockDim.x) h[j] = hsrc[j];
    if (threadIdx.x == 0) { drafts[i] = *pred; *tok = *pred; *pos += 1; }
}
#ifdef G4_HAVE_PREFILL
// Prompt catch-up through the chunk path: inputs of T MTP pairs, cat[t] = [GN_enorm(e_t) ; GN_hnorm(h_t)] (f16),
// e_t = nextn.embed_tokens[toks[t]] (Q4_K row dequantized as k_mtp_in does, or a BF16 row)
template <bool BF>
__global__ void __launch_bounds__(pf4::GNT) k_mtp_in_rows(const int* toks, WQ emb, GNW en, GNW hn, const float* h, half* cat) {
    __shared__ pf4::GnSh<1> sh;
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    const long row = toks[t];
    float v[1][8], y[1][8];
    if constexpr (BF) {
        const uint16_t* r = (const uint16_t*) emb.p[0] + row * E + i0;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[0][k] = __uint_as_float((unsigned) r[k] << 16);
    } else {
        const int sb = i0 / 256, j = (i0 % 256) / 32, l0 = i0 % 32;
        const uint8_t* meta = (const uint8_t*) emb.p[1] + (row * (E / 256) + sb) * 16;
        const uint8_t* qs = (const uint8_t*) emb.p[0] + (row * (E / 256) + sb) * 128 + (j >> 1) * 32;
        const float d = __half2float(*(const half*) meta), dmin = __half2float(*(const half*) (meta + 2));
        int sc, mm;
        mv::q4k_sm(j, meta + 4, sc, mm);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = (j & 1) ? (qs[l0 + k] >> 4) : (qs[l0 + k] & 0xF);
            v[0][k] = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) sc), (float) c), __fmul_rn(dmin, (float) mm));
        }
    }
    pf4::gn_apply(en, v, y, sh);
    pf4::store8h(cat + (size_t) t * 2 * E + i0, y[0]);
    pf4::load8f(h + (size_t) t * E + i0, v[0]);
    pf4::gn_apply(hn, v, y, sh);
    pf4::store8h(cat + (size_t) t * 2 * E + E + i0, y[0]);
}
// GatedNorm(g) of f32 rows -> f16 rows
__global__ void __launch_bounds__(pf4::GNT) k_gn_rows_h(const float* x, GNW g, half* ah) {
    __shared__ pf4::GnSh<1> sh;
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    float v[1][8], y[1][8];
    pf4::load8f(x + (size_t) t * E + i0, v[0]);
    pf4::gn_apply(g, v, y, sh);
    pf4::store8h(ah + (size_t) t * E + i0, y[0]);
}
#endif
}  // namespace spk

// The MTP block for R <= 8 rows in one pass (the verify pipeline's layer code on its own buffers): catch-up pairs
// (h_{q-1}, x_q) at positions q - 1, and optionally the draft step on the last row (head, argmax into Mtp::ms).
struct MtpRows {
    Engine& e;
    Mtp& M;
    Verify VM;
    float *hin, *ebuf, *cat, *partE, *partH;
    int8_t* act5;
    int *toks, *pos;
    cudaGraphExec_t g[2][VR_MAX + 1] = {};
    MtpRows(Engine& en, Mtp& m) : e(en), M(m), VM(en) {
        auto da = [](size_t n) { void* p; CK(cudaMalloc(&p, n)); CK(cudaMemset(p, 0, n)); return p; };
        hin = (float*) da((size_t) VR_MAX * E * 4); ebuf = (float*) da((size_t) VR_MAX * E * 4); cat = (float*) da((size_t) VR_MAX * 2 * E * 4);
        partE = (float*) da((size_t) VR_MAX * GN_B * NP * 4); partH = (float*) da((size_t) VR_MAX * GN_B * NP * 4);
        act5 = (int8_t*) da((size_t) VR_MAX * q8_bytes(2 * E));
        toks = (int*) da(VR_MAX * 4); pos = (int*) da(4);
        CK(cudaDeviceSynchronize());
    }
    void enqueue(int R, bool head) {
        using namespace spk;
        const Model& m = e.m;
        cudaStream_t st = e.st;
        const Layer& L = m.L[MTP_LAYER];
        for (int r = 0; r < R; ++r) {
            float* eb = ebuf + (size_t) r * E; float* pe = partE + (size_t) r * GN_B * NP; float* ph = partH + (size_t) r * GN_B * NP;
            float* hr = hin + (size_t) r * E; float* cr = cat + (size_t) r * 2 * E;
            if (e.fx) k_mtp_in<true><<<GN_B, GN_T, 0, st>>>(toks + r, m.mtp_embd, m.mtp_enorm, m.mtp_hnorm, hr, eb, pe, ph);
            else k_mtp_in<false><<<GN_B, GN_T, 0, st>>>(toks + r, m.mtp_embd, m.mtp_enorm, m.mtp_hnorm, hr, eb, pe, ph);
            GnFin a{}; a.src = eb; a.parts = pe; a.nparts = GN_B; a.g = m.mtp_enorm; a.act = VM.actE; a.yf = cr;
            k_gn_fin<false><<<GN_B, GN_T, 0, st>>>(a);
            GnFin b{}; b.src = hr; b.parts = ph; b.nparts = GN_B; b.g = m.mtp_hnorm; b.act = VM.actE; b.yf = cr + E;
            k_gn_fin<false><<<GN_B, GN_T, 0, st>>>(b);
            if (!e.fx) k_q8_n<<<2 * E / 256, 256, 0, st>>>(cr, 2 * E, act5 + (size_t) r * q8_bytes(2 * E));
        }
        if (e.fx) {
            k_mv_fx_r<2 * E, 10><<<E / 16, 10 * 32, 0, st>>>(m.mtp_eh, cat, 2 * E, R, VM.X, E);
        } else {
            auto f = mv::FQ4K<2 * E>::mk(m.mtp_eh.p[0], m.mtp_eh.p[1], 0, 0);
            k_mv_r<mv::FQ4K<2 * E>, 2 * E, 8><<<E / 8, 256, 0, st>>>(f, act5, q8_bytes(2 * E), R, VM.X, E, E);
        }
        for (int r = 0; r < R; ++r) k_vec_parts<<<GN_B, GN_T, 0, st>>>(VM.X + (size_t) r * E, L.attn_norm, VM.partA + (size_t) r * Verify::PSTR);
        vk::k_vpos<<<1, 32, 0, st>>>(pos, VM.vpos);
        VM.layer(MTP_LAYER, R, pos);
        CK(cudaGetLastError());
        if (!head) return;
        // the last row -> the single-row drafter's state, then its head
        k_copy_n<<<8, 256, 0, st>>>(VM.X + (size_t) (R - 1) * E, M.ms.x, E);
        k_copy_n<<<8, 256, 0, st>>>(VM.X + (size_t) (R - 1) * E, M.xpre, E);
        k_copy_n<<<4, 256, 0, st>>>(VM.partA + (size_t) (R - 1) * Verify::PSTR, M.ms.partA, GN_B * NP);
        {   // its token and position (for chained steps that follow)
            k_copy_n<<<1, 32, 0, st>>>((const float*) (toks + R - 1), (float*) M.ms.tok, 1);
        }
        M.head_part();
    }
    void capture(int R, bool head) {
        if (g[head][R]) return;
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal));
        enqueue(R, head);
        CK(cudaStreamEndCapture(e.st, &gr));
        CK(cudaGraphInstantiate(&g[head][R], gr, 0));
        CK(cudaGraphDestroy(gr));
    }
    void run(int R, bool head) { capture(R, head); CK(cudaGraphLaunch(g[head][R], e.st)); }
};

struct SpecStats {
    int rounds = 0, plain = 0, drafted = 0, accepted = 0, emitted = 0, mtp_rows = 0;
    int width[VR_MAX + 1] = {};
    double ms_draft = 0, ms_verify = 0, ms_plain = 0, ms_total = 0;
    std::string json() const {
        char b[512];
        snprintf(b, sizeof b,
                 "{\"rounds\":%d,\"plain_steps\":%d,\"drafted\":%d,\"accepted\":%d,\"accept_rate\":%.4f,\"tokens_per_round\":%.3f,\"draft_ms\":%.1f,"
                 "\"verify_ms\":%.1f,\"plain_ms\":%.1f}",
                 rounds, plain, drafted, accepted, drafted ? (double) accepted / drafted : 0.0, rounds ? (double) (accepted + rounds) / rounds : 0.0,
                 ms_draft, ms_verify, ms_plain);
        return b;
    }
};
struct SpecCfg {
    int k = -1;                  // drafts per round: > 0 fixed, 0 = plain steps only, -1 = the gate (up to kmax)
    int kmax = 3;
    g4fe::SamplerCfg sc;         // the request's sampler
    bool verbose = false;
};

// Cost of a plain step, a draft step (MTP with head) and a verify call of R rows, in ms, by depth (measured with
// `g4 vbench` on each file under an exclusive hold; linear interpolation, flat beyond the last column). The gate only
// compares these numbers with each other: no wall clock enters a decision.
constexpr int CM_ND = 5;
constexpr int CM_DEPTH[CM_ND] = {0, 2048, 8192, 32768, 262144};
struct CostModel {
    const char* name;
    double plain[CM_ND], draft[CM_ND];
    double ver[VR_MAX + 1][CM_ND];
    // sampling at T > 0 (GPU candidate step + host draw, gpu_sample.cuh): one row (a plain step or a draft), and the
    // verify rows of a round (one launch for all rows, then the host distributions of the rows consulted)
    double samp1 = 0, sampv = 0;
    // the one-time MTP cache fill over the prompt (first draft of a request), ms per prompt position: it grows
    // linearly with the prompt and is paid once, so the gate has to amortise it over the generation
    double catchup = 0;
    static double at(const double* y, int pos) {
        if (pos <= CM_DEPTH[0]) return y[0];
        for (int i = 1; i < CM_ND; ++i)
            if (pos <= CM_DEPTH[i]) return y[i - 1] + (y[i] - y[i - 1]) * (pos - CM_DEPTH[i - 1]) / (double) (CM_DEPTH[i] - CM_DEPTH[i - 1]);
        return y[CM_ND - 1];
    }
};
#include "g4_spec_costs.h"
// acceptance priors of drafts 1..3 (conditional on the earlier ones), offline measurement (mtpeval, 8 prompts)
static const double kAccPrior[3][3] = {{0.81, 0.70, 0.68},    // greedy
                                       {0.80, 0.66, 0.59},    // T <= 0.75
                                       {0.81, 0.68, 0.61}};   // T > 0.75
struct Gate {
    const CostModel* cm = nullptr;
    double n[VR_MAX] = {}, acc[VR_MAX] = {};
    const double* prior = kAccPrior[0];
    double w = 16;               // prior weight (pseudo-observations). Lower values adapt faster to a bad prompt but
                                 // give up on the noise of the first rounds: at 5 the 1k cell saw 1 draft in 6 and
                                 // stopped (69.4 tok/s against 76.3), while the acceptance recovers a few rounds later
    int backoff = 8, plain_left = 0;
    bool probe_next = false, probed = false;
    bool sampled = false;
    bool off = false;            // the request cannot repay the one-time window fill: no drafts at all
    void reset(const g4fe::SamplerCfg& sc) {
        sampled = sc.temp > 0.f;
        for (int i = 0; i < VR_MAX; ++i) n[i] = acc[i] = 0;
        prior = kAccPrior[sc.temp <= 0.f ? 0 : sc.temp <= 0.75f ? 1 : 2];
        backoff = 8; plain_left = 0; probe_next = false; probed = false;
    }
    // acceptance of draft i given drafts 0..i-1 accepted: prior pseudo-counts + this request's counts. The prior of a
    // deeper draft follows the request's own first-draft rate (deeper drafts are only observed once they are drafted,
    // so a request that runs k = 1 would otherwise never learn that k = 2 pays)
    double a(int i) const {
        const double p0 = prior[0];
        if (i == 0) return (p0 * w + acc[0]) / (w + n[0]);
        const double p = std::min(0.98, (i < 3 ? prior[i] : prior[2]) * a(0) / p0);
        return (p * w + acc[i]) / (w + n[i]);
    }
    // Request-level decision, made before the first draft: the MTP window fill costs catchup*pos once, and a request
    // of maxn tokens can only repay it if the drafting itself is worth more than that over the whole generation.
    // Deterministic: cost tables, the prior and the generation length only (no wall clock).
    void begin(int pos, int maxn) {
        off = false;
        if (!cm || maxn <= 1) { off = true; return; }
        const double s1 = sampled ? cm->samp1 : 0.0, sv = sampled ? cm->sampv : 0.0;
        const double plain = CostModel::at(cm->plain, pos) + s1;
        double best = 1.0 / plain, cost = 0, ek = 0;
        double pr = 1, e = 1;
        for (int k = 1; k <= 3; ++k) {
            pr *= a(k - 1); e += pr;
            const double c = k * (CostModel::at(cm->draft, pos) + s1) + CostModel::at(cm->ver[k + 1], pos) + sv;
            if (e / c > best) { best = e / c; cost = c; ek = e; }
        }
        if (cost == 0) { off = true; return; }                           // no width beats a plain step per round
        const double plain_total = maxn * plain;
        const double spec_total = cm->catchup * pos + (maxn / ek) * cost;
        off = spec_total > 0.98 * plain_total;                            // a tie loses (the 5 % margin of pick)
    }
    // drafts for the next round at position pos (0 = plain step)
    int pick(int pos, int kmax) {
        if (off) return 0;
        if (plain_left > 0) { if (--plain_left == 0) probe_next = true; return 0; }
        if (probe_next) {
            probe_next = false;
            // A probe costs the MTP catch-up (0.35 s at 256k) and only pays if the drafts are accepted often: skip it
            // when even a 95 % first draft would not beat a plain step (at 262k an extra verify row re-reads the cache).
            const double s1p = sampled ? cm->samp1 : 0.0, svp = sampled ? cm->sampv : 0.0;
            const double best1 = (1.0 + 0.95) /
                (CostModel::at(cm->draft, pos) + CostModel::at(cm->ver[2], pos) + s1p + svp) * CostModel::at(cm->plain, pos);
            if (best1 > 1.02 && !probed) { probed = true; return 1; }   // one probe per request: its catch-up costs a
                                                                       // fixed ~55 ms at depth (a chunk pass over
                                                                       // the MTP layer) and the answer rarely changes
        }
        const double s1 = sampled ? cm->samp1 : 0.0, sv = sampled ? cm->sampv : 0.0;
        // 5 % safety margin: the tables are measured to +-5-10 %, and a round that only ties a plain step loses 5-10 %
        // when the acceptance comes in below the prior (the 65k 4-bit cell did: 1.6 % predicted, -6 % measured).
        double best = 1.05 / (CostModel::at(cm->plain, pos) + s1);
        int bk = 0;
        double ek = 1, pr = 1;
        for (int k = 1; k <= kmax; ++k) {
            pr *= a(k - 1); ek += pr;
            const double cost = k * (CostModel::at(cm->draft, pos) + s1) + CostModel::at(cm->ver[k + 1], pos) + sv;
            if (ek / cost > best) { best = ek / cost; bk = k; }
        }
        if (bk == 0) { plain_left = backoff; backoff = std::min(256, backoff * 2); }
        else backoff = 8;
        return bk;
    }
    void update(int k, int accepted) {
        for (int i = 0; i < k && i <= accepted; ++i) { n[i] += 1; if (i < accepted) acc[i] += 1; }
    }
};

// the target distribution of the plain sampler (g4fe::Sampler::sample), as a sparse list: logits after bias and
// penalties, top_k or the 1024 largest, softmax at T, min_p, top_p
#include "../spec_sample.h"
#include "../gpu_sample.cuh"
using specs::SDist; using specs::dist_at;
static void sampler_dist(const g4fe::SamplerCfg& c, const std::vector<int>& counts, const float* lg0, SDist& D) {
    specs::sampler_dist(c, counts, lg0, VOCAB, D);
}

struct Spec {
    Engine& e;
    Session& ses;
    Mtp M;
    MtpRows MR;
    Verify V;
    float* hall = nullptr;     // [ctx][E] trunk hidden (output-normed state) by position, valid for [0, hall_n)
    int hall_n = 0;
    int mtp_n = 1;             // MTP cache holds the pairs q = 1 .. mtp_n - 1 (rows 0 .. mtp_n - 2)
    int* d_drafts = nullptr;
    half* ccat = nullptr;      // [PF_TMAX][2E] chunk-path catch-up inputs
    int *d_ctok = nullptr, *d_cpos = nullptr;
    std::mt19937_64 rng;
    gsamp::GSampler G;         // GPU candidate step of the sampler (gpu_sample.cuh)
    Gate gate;
    const CostModel* cm = nullptr;
    explicit Spec(Session& s) : e(s.e), ses(s), M(s.e), MR(s.e, M), V(s.e) {
        CK(cudaMalloc(&hall, (size_t) e.max_ctx * E * 4));
        CK(cudaMalloc(&d_drafts, VR_MAX * 4));
#ifdef G4_HAVE_PREFILL
        CK(cudaMalloc(&ccat, (size_t) pf4::PF_TMAX * 2 * E * 2));
        CK(cudaMalloc(&d_ctok, pf4::PF_TMAX * 4));
        CK(cudaMalloc(&d_cpos, 4));
#endif
        M.reset_cache();
        CK(cudaDeviceSynchronize());
        ses.on_fed = [this](int a, int T, bool chunk) { fed_hook(a, T, chunk); };
        cm = cost_model_for(e.fx);
    }
    void capture_all(int rmax) {
        M.capture();
        V.capture_all(rmax);
        for (int R = 1; R <= VR_MAX; ++R) { MR.capture(R, false); MR.capture(R, true); }
    }
    // positions [a, a + T) were (re)fed: their trunk hiddens into hall; MTP pairs from q = a on are stale
    void fed_hook(int a, int T, bool chunk) {
        hall_n = std::min(hall_n, a);
        mtp_n = std::min(mtp_n, std::max(1, a));
        if (hall_n < a) return;   // a gap without hiddens: leave it (drafts only get worse, output is unchanged)
        if (chunk) {
#ifdef G4_HAVE_PREFILL
            spk::k_gn_rows<<<T, 256, 0, e.st>>>(pf4::buf_for(e.max_ctx).x, E, e.m.out_norm, hall + (size_t) a * E, E);
#endif
        } else {
            GnFin g{}; g.src = e.s.x; g.parts = e.s.partA; g.nparts = GN_B; g.g = e.m.out_norm; g.act = V.actE; g.yf = hall + (size_t) a * E;
            k_gn_fin<false><<<GN_B, GN_T, 0, e.st>>>(g);
        }
        CK(cudaGetLastError());
        hall_n = a + T;
    }
#ifdef G4_HAVE_PREFILL
    // MTP pairs q = q0 .. q0 + T - 1 (T <= PF_TMAX; pair q at position q - 1, hidden hall[q - 1]) through the chunk
    // path's code: inputs, eh_proj, attn_norm, then only the MTP block's MLA cache rows (pf4::pf_mla_cache_rows; the
    // rest of the layer does not feed anything for a catch-up row)
    void mtp_chunk(int q0, int T) {
        using namespace spk;
        const Model& m = e.m;
        cudaStream_t st = e.st;
        pf4::Buf& B = pf4::buf_for(e.max_ctx);
        const int p0 = q0 - 1;
        CK(cudaMemcpyAsync(d_ctok, ses.fed.data() + q0, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_cpos, &p0, 4, cudaMemcpyHostToDevice, st));
        if (e.fx) k_mtp_in_rows<true><<<T, pf4::GNT, 0, st>>>(d_ctok, m.mtp_embd, m.mtp_enorm, m.mtp_hnorm, hall + (size_t) p0 * E, ccat);
        else k_mtp_in_rows<false><<<T, pf4::GNT, 0, st>>>(d_ctok, m.mtp_embd, m.mtp_enorm, m.mtp_hnorm, hall + (size_t) p0 * E, ccat);
        CK(cudaGetLastError());
        pfg::dense(m.mtp_eh, 2 * E, ccat, 2 * E, T, B.x, E, st);
        k_gn_rows_h<<<T, pf4::GNT, 0, st>>>(B.x, m.L[MTP_LAYER].attn_norm, B.ah);
        pf4::pf_mla_cache_rows(e, B, MTP_LAYER, T, d_cpos, st);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));   // d_ctok / d_cpos reused
    }
#endif
    // MTP catch-up of the pairs q = mtp_n .. P - 1 (P = positions fed); with y >= 0 also the draft pair (h_{P-1}, y)
    // on the last row of the last call (head -> M.ms). More than VR_MAX pending pairs (a prompt): all but the last
    // VR_MAX - 1 go through the chunk path in passes of up to PF_TMAX (G4_MTP_NOCHUNK=1: row passes only), the rest
    // and the draft pair through the row pass as before.
    void sync_mtp(int y) {
        const int P = (int) ses.fed.size();
        const int qend = std::min(P, hall_n + 1);            // pairs need h_{q-1}
        if (mtp_n < 1) mtp_n = 1;
#ifdef G4_HAVE_PREFILL
        static const bool nochunk = getenv("G4_MTP_NOCHUNK") != nullptr;
        if (!nochunk && qend - mtp_n > VR_MAX) {
            const int cend = qend - (VR_MAX - 1);
            while (mtp_n < cend) {
                const int T = std::min(cend - mtp_n, pf4::PF_TMAX);
                mtp_chunk(mtp_n, T);
                mtp_n += T;
            }
        }
#endif
        while (true) {
            const int pend = std::max(0, qend - mtp_n);
            const bool draft = y >= 0 && qend == P && hall_n >= P;
            if (pend == 0 && !draft) break;
            const int R = std::min(VR_MAX, pend + (draft ? 1 : 0));
            const bool last = draft && pend + 1 <= VR_MAX;
            const int nc = last ? R - 1 : R;                 // catch-up rows in this call
            std::vector<int> t(R);
            for (int j = 0; j < nc; ++j) t[j] = ses.fed[mtp_n + j];
            if (last) t[R - 1] = y;
            CK(cudaMemcpyAsync(MR.toks, t.data(), R * 4, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(MR.hin, hall + (size_t) (mtp_n - 1) * E, (size_t) R * E * 4, cudaMemcpyDeviceToDevice, e.st));
            const int p0 = mtp_n - 1;
            CK(cudaMemcpyAsync(MR.pos, &p0, 4, cudaMemcpyHostToDevice, e.st));
            MR.run(R, last);
            if (last) {   // the drafter's chain state: token y at position P - 1
                const int pp = P - 1;
                CK(cudaMemcpyAsync(M.ms.pos, &pp, 4, cudaMemcpyHostToDevice, e.st));
                mtp_n = P + 1;
            } else {
                mtp_n += nc;
            }
            CK(cudaStreamSynchronize(e.st));
            if (last) break;
        }
    }
    // one plain step for token y at position P (logits to host if lg)
    void plain_step(int y, std::vector<float>* lg) {
        const int P = (int) ses.fed.size();
        CK(cudaMemcpyAsync(e.s.tok, &y, 4, cudaMemcpyHostToDevice, e.st));
        e.launch(true);
        CK(cudaMemcpyAsync(hall + (size_t) P * E, e.s.hout, E * 4, cudaMemcpyDeviceToDevice, e.st));
        if (lg) CK(cudaMemcpyAsync(lg->data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        if (hall_n == P) hall_n = P + 1;
        ses.push_fed(y);
    }

    // Generation from token y (already sampled from ses.logits and emitted by the caller; not fed). emit(t) for each
    // further token (emit must call smp.accept(t), as the server's handler does); false ends the turn (t is then not
    // fed). Returns the number of tokens passed to emit.
    int generate(int y, int maxn, const SpecCfg& c, g4fe::Sampler& smp, const std::function<bool(int)>& emit, SpecStats& S) {
        using clk = std::chrono::steady_clock;
        auto ms_since = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
        const auto t_start = clk::now();
        const bool greedy = c.sc.temp <= 0.f;
        rng.seed(c.sc.seed ^ 0x9E3779B97F4A7C15ull);
        gate.reset(c.sc);
        gate.cm = cm;
        gate.begin((int) ses.fed.size(), maxn);
        std::vector<float> lg(VOCAB), ml(VOCAB);
        if (!G.n) G.init(VOCAB, VR_MAX);
        const bool gs = gsamp::usable(c.sc, VOCAB);   // sampling on the GPU (same stream as the host sampler)
        std::vector<SDist> qd(VR_MAX);
        int n_emit = 0;
        bool catchup_printed = false;
        while (n_emit < maxn) {
            const int P = (int) ses.fed.size();
            const int room = ses.ctx() - P;                  // positions left
            if (room <= 0) break;
            const bool host_greedy = greedy && (!c.sc.bias.empty() || c.sc.presence != 0.f || c.sc.frequency != 0.f);
            int k = c.k >= 0 ? c.k : gate.pick(P, c.kmax);
            k = std::min({k, VR_MAX - 1, room - 1, maxn - n_emit - 1});
            if (k <= 0 || hall_n < P || host_greedy) {
                // plain step
                const auto t0 = clk::now();
                plain_step(y, gs ? nullptr : &lg);
                const int nx = gs ? gsamp::draw(smp, G, e.s.logits, e.st) : smp.sample(lg);
                ++S.plain;
                S.ms_plain += ms_since(t0);
                ++n_emit;
                if (!emit(nx)) break;
                y = nx;
                continue;
            }
            // ---- draft
            const auto t0 = clk::now();
            sync_mtp(y);
            if (!catchup_printed) {   // the one-time MTP window fill: the gate has to amortise it over the request
                catchup_printed = true;
                fprintf(stderr, "first-draft catch-up: %.1f ms at pos %d\n", ms_since(t0), P);
            }
            std::vector<int> d(k);
            if (greedy) {
                for (int i = 0; i < k; ++i) {
                    spk::k_mtp_adv<<<1, 256, 0, e.st>>>(M.ms.pred, d_drafts, i, M.ms.tok, M.ms.pos, M.chain_prenorm ? M.xpre : M.ms.hout, M.h);
                    if (i + 1 < k) M.step(true);
                }
                CK(cudaMemcpyAsync(d.data(), d_drafts, k * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
            } else {
                for (int i = 0; i < k; ++i) {
                    if (gs) gsamp::dist(c.sc, smp.counts, G, M.ms.logits, e.st, qd[i]);
                    else {
                        CK(cudaMemcpyAsync(ml.data(), M.ms.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                        CK(cudaStreamSynchronize(e.st));
                        sampler_dist(c.sc, smp.counts, ml.data(), qd[i]);
                    }
                    d[i] = specs::draw(qd[i], rng);
                    if (i + 1 < k) {
                        M.chain();
                        const int tt = d[i];
                        CK(cudaMemcpyAsync(M.ms.tok, &tt, 4, cudaMemcpyHostToDevice, e.st));
                        spk::k_inc<<<1, 1, 0, e.st>>>(M.ms.pos);
                        M.step(true);
                    }
                }
            }
            S.ms_draft += ms_since(t0);
            // ---- verify
            const auto t1 = clk::now();
            const int R = k + 1;
            std::vector<int> vt(R);
            vt[0] = y;
            for (int i = 0; i < k; ++i) vt[i + 1] = d[i];
            V.set_tokens(vt.data(), R);
            V.run(R);
            int a = 0, nx = -1;
            if (greedy) {
                std::vector<int> pr(R);
                CK(cudaMemcpyAsync(pr.data(), V.vpred, R * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                while (a < k && pr[a] == d[a]) ++a;
                nx = pr[a];
            } else {
                const int K = gs ? gsamp::rows(c.sc, smp.counts, d.data(), G, V.row_logits(0), VOCAB, R, e.st) : 0;
                a = specs::accept_round(k, d.data(), qd.data(), [&](int r, SDist& pd) {
                    if (gs) { specs::dist_from_cands(c.sc, G.h_id + (size_t) r * K, G.h_v + (size_t) r * K, K, pd); return; }
                    CK(cudaMemcpyAsync(lg.data(), V.row_logits(r), VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    sampler_dist(c.sc, smp.counts, lg.data(), pd);
                }, smp.counts, rng, nx);
            }
            S.ms_verify += ms_since(t1);
            ++S.rounds; S.drafted += k; S.accepted += a; ++S.width[R];
            // emit d_1..d_a, then nx; a stop at d_i commits rows 0..i-1 only
            int n_commit = a + 1;
            bool stop = false;
            if (c.k < 0) gate.update(k, a);
            for (int i = 0; i <= a; ++i) {
                const int t = i < a ? d[i] : nx;
                ++n_emit;
                const bool cont = emit(t) && n_emit < maxn;
                if (!cont) { n_commit = i + 1; stop = true; break; }
            }
            V.commit(n_commit);
            CK(cudaMemcpyAsync(hall + (size_t) P * E, V.hout, (size_t) n_commit * E * 4, cudaMemcpyDeviceToDevice, e.st));
            if (hall_n == P) hall_n = P + n_commit;
            ses.push_fed(y);
            for (int i = 0; i + 1 < n_commit; ++i) ses.push_fed(d[i]);
            if (mtp_n > P + 1) mtp_n = P + 1;   // rows from the chained drafts are speculative
            CK(cudaStreamSynchronize(e.st));
            if (stop) break;
            y = nx;
        }
        ses.logits_ok = false;
        S.emitted += n_emit;
        S.ms_total += ms_since(t_start);
        return n_emit;
    }
};

// ------------------------------------------------------------------------------------------ g4 vcheck / vbench
// screened head for the command's decode steps (FP8 file): --head-mode 1 [--head-k K]
static void apply_head_mode(Engine& e, const Args& a, int k_default) {
    if (!e.fx || a.num("head-mode", 0) == 0) return;
    const int k = (int) a.num("head-k", k_default);
    if (k <= 0) return;
    e.set_head_mode(1);
    e.set_head_k(k);
    printf("head: screened, K = %d\n", k);
}
// prompt ids: --tokens F.i32 [--n0 N] (raw ids, first N) or --prompt-file F (chat template) or -p TEXT
static std::vector<int> spec_prompt(const Args& a) {
    if (a.has("tokens")) {
        auto t = read_i32(a.str("tokens"));
        const int n0 = (int) std::min<long>(t.size(), a.num("n0", (long) t.size()));
        t.resize(n0);
        return t;
    }
    std::string text = a.str("p", "Write a short story about a lighthouse keeper.");
    if (a.has("prompt-file")) { auto v = read_file(a.str("prompt-file")); text.assign(v.begin(), v.end()); }
    auto ids = g4fe::tokenize(a.has("raw") ? text : g4fe::chat_prompt(text, "", a.has("think")), true);
    if (a.has("n0") && (size_t) a.num("n0", 0) < ids.size()) ids.resize(a.num("n0", 0));
    return ids;
}
struct StateSnap {   // GDN S + conv of every GDN layer, MLA kv / ik rows [0, P) of every MLA layer
    std::vector<std::vector<char>> gdn, kv;
    void take(Engine& e, int P) {
        CK(cudaStreamSynchronize(e.st));
        gdn.clear(); kv.clear();
        for (int il = 0; il < NL; ++il) {
            if (!e.m.L[il].mla) {
                std::vector<char> v(GDN_S_BYTES + GDN_CONV_BYTES);
                CK(cudaMemcpy(v.data(), e.gst[il].S, GDN_S_BYTES, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(v.data() + GDN_S_BYTES, e.gst[il].conv, GDN_CONV_BYTES, cudaMemcpyDeviceToHost));
                gdn.push_back(std::move(v));
            } else {
                std::vector<char> v((size_t) P * (MLA_KV + IDX_D) * 2);
                CK(cudaMemcpy(v.data(), e.mst[il].kv, (size_t) P * MLA_KV * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(v.data() + (size_t) P * MLA_KV * 2, e.mst[il].ik, (size_t) P * IDX_D * 2, cudaMemcpyDeviceToHost));
                kv.push_back(std::move(v));
            }
        }
    }
};
static int first_diff(const float* a, const float* b, int n, double& maxd) {
    int f = -1; maxd = 0;
    for (int i = 0; i < n; ++i)
        if (memcmp(a + i, b + i, 4)) { if (f < 0) f = i; maxd = std::max(maxd, (double) std::fabs(a[i] - b[i])); }
    return f;
}

// Verify rows against plain decode steps: a greedy trajectory of --n tokens after the prompt by plain steps (logits
// kept), then the same trajectory replayed through verify calls of random width R (1..--rmax) keeping a random number
// n <= R of rows (junk tokens in the rejected rows); every kept row's logits memcmp'd against the plain step; after
// the replay the GDN state and the MLA cache rows are compared, then --tail plain steps continue from both.
static int vcheck_one(Engine& e, Session& ses, Verify& V, const std::vector<int>& ids, const Args& a, bool& captured) {
    const int G = (int) a.num("n", 96), TAIL = (int) a.num("tail", 8), RMAX = (int) a.num("rmax", 4);
    const int reps = (int) a.num("reps", 2);
    const int n0 = (int) ids.size();
    printf("vcheck: prompt %d tokens, %d steps (+%d tail), widths 1..%d, %d replays\n", n0, G, TAIL, RMAX, reps);
    ses.prefill(ids, false, false);
    std::vector<int> x(G + TAIL + 1);
    x[0] = argmax_h(ses.logits.data(), VOCAB);
    std::vector<float> ref((size_t) (G + TAIL) * VOCAB);
    StateSnap snap_ref;
    for (int g = 0; g < G + TAIL; ++g) {
        if (g == G) snap_ref.take(e, n0 + G);
        CK(cudaMemcpyAsync(e.s.tok, &x[g], 4, cudaMemcpyHostToDevice, e.st));
        e.launch(true);
        CK(cudaMemcpyAsync(&ref[(size_t) g * VOCAB], e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(&x[g + 1], e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
    }
    std::mt19937_64 rng((uint64_t) a.num("seed", 7) + n0);
    std::vector<float> lg(VOCAB);
    int bad_rows = 0, rows_checked = 0, bad_state = 0, bad_tail = 0;
    for (int rep = 0; rep < reps; ++rep) {
        ses.reset();
        ses.prefill(ids, false, false);
        if (!captured) { V.capture_all(RMAX); captured = true; }
        int g = 0, calls = 0;
        std::vector<int> wh;
        while (g < G) {
            const int R = 1 + (int) (rng() % RMAX);
            const int n = 1 + (int) (rng() % std::min(R, G - g));
            std::vector<int> t(R);
            for (int r = 0; r < R; ++r) t[r] = r < n ? x[g + r] : (int) (rng() % VOCAB);
            V.set_tokens(t.data(), R);
            V.run(R);
            for (int r = 0; r < n; ++r) {
                CK(cudaMemcpyAsync(lg.data(), V.row_logits(r), VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                double md = 0;
                const int f = first_diff(lg.data(), &ref[(size_t) (g + r) * VOCAB], VOCAB, md);
                ++rows_checked;
                if (f >= 0) {
                    if (bad_rows < 12) printf("  MISMATCH step %d (pos %d) row %d of R=%d: first index %d, max |d| %.3e\n", g + r, n0 + g + r, r, R, f, md);
                    ++bad_rows;
                }
            }
            V.commit(n);
            g += n; ++calls;
            wh.push_back(R * 10 + n);
        }
        StateSnap sv; sv.take(e, n0 + G);
        for (size_t i = 0; i < snap_ref.gdn.size(); ++i) if (snap_ref.gdn[i] != sv.gdn[i]) { ++bad_state; if (bad_state < 4) printf("  GDN state of GDN layer #%zu differs\n", i); }
        for (size_t i = 0; i < snap_ref.kv.size(); ++i) if (snap_ref.kv[i] != sv.kv[i]) { ++bad_state; if (bad_state < 4) printf("  MLA cache of MLA layer #%zu differs\n", i); }
        int pos_dev = 0; CK(cudaMemcpy(&pos_dev, e.s.pos, 4, cudaMemcpyDeviceToHost));
        if (pos_dev != n0 + G) { ++bad_state; printf("  position %d, expected %d\n", pos_dev, n0 + G); }
        for (int k = 0; k < TAIL; ++k) {
            const int gg = G + k;
            CK(cudaMemcpyAsync(e.s.tok, &x[gg], 4, cudaMemcpyHostToDevice, e.st));
            e.launch(true);
            CK(cudaMemcpyAsync(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            double md = 0;
            if (first_diff(lg.data(), &ref[(size_t) gg * VOCAB], VOCAB, md) >= 0) ++bad_tail;
        }
        printf("replay %d: %d verify calls (R/n:", rep, calls);
        for (size_t i = 0; i < std::min<size_t>(wh.size(), 24); ++i) printf(" %d/%d", wh[i] / 10, wh[i] % 10);
        printf("%s)\n", wh.size() > 24 ? " ..." : "");
    }
    printf("RESULT (prompt %d): rows %d checked, %d differ; state after replay: %d parts differ; tail steps differ: %d -> %s\n", n0, rows_checked, bad_rows,
           bad_state, bad_tail, bad_rows == 0 && bad_state == 0 && bad_tail == 0 ? "BIT-IDENTICAL" : "MISMATCH");
    fflush(stdout);
    return bad_rows || bad_state || bad_tail;
}
// cases: --tokens F --n0 A,B,... (raw ids) and/or --prompt-file / -p (chat)
static int cmd_vcheck(const Args& a) {
    apply_rope_flag(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!g4fe::init(model.c_str())) return 1;
    std::vector<std::vector<int>> cases;
    if (a.has("tokens")) {
        auto t = read_i32(a.str("tokens"));
        std::stringstream ss(a.str("n0", std::to_string(t.size()))); std::string x;
        while (std::getline(ss, x, ',')) if (!x.empty()) cases.emplace_back(t.begin(), t.begin() + std::min<size_t>(t.size(), atol(x.c_str())));
    }
    if (a.has("prompt-file") || a.has("p")) { Args b = a; b.kv.erase("tokens"); cases.push_back(spec_prompt(b)); }
    Engine e;
    e.init(model.c_str(), (int) a.num("ctx", 4096));
    e.capture_all();
    Session ses(e);
    Verify V(e);
    if (a.has("serial")) V.fork_rows = false;
    bool captured = false;
    int fails = 0;
    for (auto& ids : cases) fails += vcheck_one(e, ses, V, ids, a, captured);
    printf("vcheck: %d of %zu cases failed\n", fails, cases.size());
    return fails;
}

static void ensure_clocks() {
    FILE* f = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq", "r");
    long v = 0;
    if (f) { if (fscanf(f, "%ld", &v) != 1) v = 0; fclose(f); }
    if (v != 2201600) fprintf(stderr, "warning: scaling_min_freq %ld (jetson_clocks not active)\n", v);
}
// cost of a verify call of each width against a plain step, at the depth of the prompt (--tokens F --n0 D)
__global__ void k_fill_rand(half* p, long n, unsigned seed) {
    unsigned s = seed ^ (blockIdx.x * 2654435761u) ^ threadIdx.x;
    for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        s = s * 1103515245u + 12345u;
        p[i] = __float2half_rn(((int) (s >> 16) % 2000 - 1000) / 500.f);
    }
}
static int cmd_vbench(const Args& a) {
    if (a.has("mtp")) g_mtp = true;
    apply_rope_flag(a);
    ensure_clocks();
    const std::string model = a.str("model", DEF_MODEL);
    if (!g4fe::init(model.c_str())) return 1;
    const std::vector<int> ids = spec_prompt(a);
    const int RMAX = (int) a.num("rmax", 8), N = (int) a.num("iters", 20);
    Engine e;
    long need = (long) ids.size() + 64;   // with --check: every replayed case (prompt + n + tail + rmax) must fit
    if (a.has("check")) {
        long mx = (long) ids.size();
        if (a.has("check-tokens")) {
            std::stringstream ss(a.str("check-n0", "2040")); std::string x;
            while (std::getline(ss, x, ',')) if (!x.empty()) mx = std::max(mx, atol(x.c_str()));
        }
        need = std::max(need, mx + a.num("n", 96) + a.num("tail", 8) + RMAX + 64);
    }
    { std::stringstream ss(a.str("depths", "")); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) need = std::max(need, atol(x.c_str()) + RMAX + 64); }
    e.init(model.c_str(), (int) a.num("ctx", need));
    e.capture_all();
    apply_head_mode(e, a, 1);
    Session ses(e);
    ses.prefill(ids, false, false);
    Verify V(e);
    if (a.has("serial")) V.fork_rows = false;
    if (a.has("check")) {   // identity first (same process): the prompt itself and the --check-n0 cases of --check-tokens
        bool cap = false;
        int fails = vcheck_one(e, ses, V, ids, a, cap);
        if (a.has("check-tokens")) {
            auto t = read_i32(a.str("check-tokens"));
            std::stringstream ss(a.str("check-n0", "2040")); std::string x;
            while (std::getline(ss, x, ',')) if (!x.empty()) fails += vcheck_one(e, ses, V, std::vector<int>(t.begin(), t.begin() + std::min<size_t>(t.size(), atol(x.c_str()))), a, cap);
        }
        printf("vcheck: %d cases failed\n", fails);
        ses.reset();
        ses.prefill(ids, false, false);
    }
    V.capture_all(RMAX);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<int> t(VR_MAX);
    for (int r = 0; r < VR_MAX; ++r) t[r] = 1000 + 37 * r;
    V.set_tokens(t.data(), VR_MAX);
    CK(cudaMemcpy(e.s.tok, &t[0], 4, cudaMemcpyHostToDevice));
    auto time_it = [&](auto&& fn) {
        for (int i = 0; i < 3; ++i) fn();
        float best = 1e30f;
        for (int rep = 0; rep < 3; ++rep) {
            CK(cudaEventRecord(e0, e.st));
            for (int i = 0; i < N; ++i) fn();
            CK(cudaEventRecord(e1, e.st));
            CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms / N);
        }
        return best;
    };
    if (a.has("only")) {   // profiling: one width only
        const int R = (int) a.num("only", 2);
        const float v = time_it([&] { V.run(R); });
        printf("verify R=%d: %.3f ms\n", R, v);
        return 0;
    }
    // --depths D1,D2,..: the timings at each depth (prompt cut to D tokens, prefilled anew; one load), else at the prompt
    std::vector<long> depths;
    { std::stringstream ss(a.str("depths", "")); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) depths.push_back(atol(x.c_str())); }
    if (depths.empty()) depths.push_back(-1);
    std::unique_ptr<Mtp> M;
    if (e.mtp) { M.reset(new Mtp(e)); M->capture(); }
    const bool fast = a.has("fast-depths");   // timing only: set pos, leave the cache rows uninitialised (same kernel work)
    for (long dep : depths) {
        if (dep >= 0) {
            ses.reset();
            if (fast) {
                ses.prefill(std::vector<int>(ids.begin(), ids.begin() + 1), false, false);
                const int dp = (int) dep;
                CK(cudaMemcpy(e.s.pos, &dp, 4, cudaMemcpyHostToDevice));
                // random index keys: all-zero ones make the top-2048 selection see max_ctx equal scores and take a
                // pathological path (at 1M a step took minutes), which is not what a real cache looks like
                for (auto& st : e.mst)
                    if (st.ik) k_fill_rand<<<512, 256>>>(st.ik, (long) std::min<long>(dep + 1, st.max_ctx) * IDX_D, 0x9e3779b9u);
                CK(cudaDeviceSynchronize());
            } else
            ses.prefill(std::vector<int>(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), (size_t) std::max(1L, dep))), false, false);
            V.set_tokens(t.data(), VR_MAX);
            CK(cudaMemcpy(e.s.tok, &t[0], 4, cudaMemcpyHostToDevice));
        }
        // plain step at this depth: run the graph without advancing (pos restored each time)
        int pos0 = 0; CK(cudaMemcpy(&pos0, e.s.pos, 4, cudaMemcpyDeviceToHost));
        const float plain = time_it([&] { CK(cudaMemcpyAsync(e.s.pos, &pos0, 4, cudaMemcpyHostToDevice, e.st)); e.launch(true); });
        CK(cudaMemcpy(e.s.pos, &pos0, 4, cudaMemcpyHostToDevice));
        printf("vbench: depth %d, plain step %.3f ms (%s)\n", pos0, plain, e.fx ? "FP8" : "4-bit");
        float dh = 0;
        if (M) {
            M->set(nullptr, 1, pos0 > 0 ? pos0 - 1 : 0);
            dh = time_it([&] { M->step(true); });
            const float dn = time_it([&] { M->step(false); });
            printf("  draft step (MTP with head%s): %.3f ms = %.3f x plain; catch-up step %.3f ms\n", M->head8.p[0] ? ", FP8 copy" : "", dh, dh / plain, dn);
        }
        std::string tab;
        for (int R = 1; R <= RMAX; ++R) {
            const float v = time_it([&] { V.run(R); });
            CK(cudaMemcpy(e.s.pos, &pos0, 4, cudaMemcpyHostToDevice));
            printf("  verify R=%d: %.3f ms = %.3f x plain\n", R, v, v / plain);
            char b[32]; snprintf(b, sizeof b, "%s%.2f", R > 1 ? ", " : "", v); tab += b;
        }
        printf("COSTS depth %d: plain %.2f draft %.2f ver {%s}\n", pos0, plain, dh, tab.c_str());
        fflush(stdout);
    }
    return 0;
}


// ------------------------------------------------------------------------------------------ g4 sgen
// Speculative vs plain generation on prompt files: --prompts a.txt,b.txt (".raw" = no chat template, ".think" =
// reasoning on) --n N --k K[,K2..] [--temp T --top-p P --top-k K --seed S] [--ctx C] [--no-plain]
// Greedy: the token sequences must be identical. Reports tok/s of both and the speculation statistics.
static int cmd_sgen(const Args& a) {
    g_mtp = true;
    apply_rope_flag(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!g4fe::init(model.c_str())) return 1;
    std::vector<std::string> files;
    { std::stringstream ss(a.str("prompts")); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) files.push_back(x); }
    std::vector<int> ks;
    { std::stringstream ss(a.str("k", "1")); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) ks.push_back(atoi(x.c_str())); }
    const int maxn = (int) a.num("n", 256);
    g4fe::SamplerCfg sc;
    sc.temp = (float) atof(a.str("temp", "0").c_str()); sc.top_k = (int) a.num("top-k", 0);
    sc.top_p = (float) atof(a.str("top-p", "1").c_str()); sc.seed = (uint64_t) a.num("seed", 1);
    Engine e;
    e.init(model.c_str(), (int) a.num("ctx", 8192));
    e.capture_all();
    apply_head_mode(e, a, head_k_for(sc));
    Session ses(e);
    Spec sp(ses);
    int kmax = 4; for (int k : ks) kmax = std::max(kmax, k + 1);
    sp.capture_all(kmax);
    if (a.has("prenorm")) sp.M.chain_prenorm = 1;
    using clk = std::chrono::steady_clock;
    int fails = 0;
    double tot_plain_t = 0, tot_plain_n = 0;
    std::vector<double> tot_t(ks.size()), tot_n(ks.size());
    std::vector<SpecStats> tot_s(ks.size());
    for (const auto& fn : files) {
        auto v = read_file(fn);
        std::string text(v.begin(), v.end());
        const bool raw = fn.find(".raw") != std::string::npos, think = fn.find(".think") != std::string::npos;
        const std::vector<int> ids = g4fe::tokenize(raw ? text : g4fe::chat_prompt(text, "", think), true);
        if ((int) ids.size() + 8 >= e.max_ctx) {   // the prompt path writes past the cache otherwise
            fprintf(stderr, "sgen: prompt %zu tokens does not fit ctx %d\n", ids.size(), e.max_ctx);
            return 1;
        }
        auto is_stop = [](int t) { return t == 128001 || g4fe::is_eog(t); };
        // plain
        std::vector<int> A;
        double tp = 0;
        if (!a.has("no-plain")) {
            ses.prefill(ids, false, false);
            g4fe::Sampler smp; smp.reset(sc, VOCAB);
            const int t0 = smp.sample(ses.logits); smp.accept(t0);
            A.push_back(t0);
            const auto c0 = clk::now();
            if (!is_stop(t0)) {
                if (sc.temp <= 0.f) {
                    ses.greedy_device(t0, maxn - 1, [&](int t) { A.push_back(t); return !is_stop(t); });
                } else {
                    int y = t0;
                    while ((int) A.size() < maxn) {
                        ses.feed(y, true);
                        y = smp.sample(ses.logits); smp.accept(y);
                        A.push_back(y);
                        if (is_stop(y)) break;
                    }
                }
            }
            tp = std::chrono::duration<double>(clk::now() - c0).count();
            tot_plain_t += tp; tot_plain_n += A.size() - 1;
        }
        printf("\n=== %s: prompt %zu, plain %zu tokens %.2f tok/s\n", fn.c_str(), ids.size(), A.size(), (A.size() - 1) / std::max(tp, 1e-9));
        for (size_t ki = 0; ki < ks.size(); ++ki) {
            ses.prefill(ids, false, false);
            g4fe::Sampler smp; smp.reset(sc, VOCAB);
            const int t0 = smp.sample(ses.logits); smp.accept(t0);
            std::vector<int> B{t0};
            SpecCfg cfg; cfg.k = ks[ki]; cfg.sc = sc;
            SpecStats S;
            const auto c0 = clk::now();
            if (!is_stop(t0)) sp.generate(t0, maxn - 1, cfg, smp, [&](int t) { smp.accept(t); B.push_back(t); return !is_stop(t); }, S);
            const double ts = std::chrono::duration<double>(clk::now() - c0).count();
            tot_t[ki] += ts; tot_n[ki] += B.size() - 1;
            SpecStats& T = tot_s[ki];
            T.rounds += S.rounds; T.plain += S.plain; T.drafted += S.drafted; T.accepted += S.accepted; T.ms_draft += S.ms_draft; T.ms_verify += S.ms_verify; T.ms_plain += S.ms_plain;
            uint64_t hb = 1469598103934665603ull; for (int t : B) hb = (hb ^ (uint64_t) t) * 1099511628211ull;
            printf("  hash k=%d: %016llx\n", ks[ki], (unsigned long long) hb);
            bool same = A.empty() || A == B;
            size_t fd = 0; while (fd < std::min(A.size(), B.size()) && A[fd] == B[fd]) ++fd;
            printf("  k=%d: %zu tokens %.2f tok/s (x%.3f), accept %.3f, %.2f tokens/round, draft %.1f ms verify %.1f ms; %s\n", ks[ki], B.size(),
                   (B.size() - 1) / std::max(ts, 1e-9), A.empty() ? 0.0 : ((B.size() - 1) / ts) / ((A.size() - 1) / std::max(tp, 1e-9)),
                   S.drafted ? (double) S.accepted / S.drafted : 0.0, S.rounds ? (double) (S.accepted + S.rounds) / S.rounds : 0.0, S.ms_draft, S.ms_verify,
                   A.empty() ? "" : sc.temp > 0 ? "(sampled)" : same ? "IDENTICAL" : ("DIFFERS at " + std::to_string(fd)).c_str());
            if (sc.temp <= 0 && !A.empty() && !same) ++fails;
            if (a.has("show")) { std::string o; for (int t : B) o += g4fe::piece(t); printf("%s\n", o.substr(0, 300).c_str()); }
        }
        fflush(stdout);
    }
    printf("\n=== total: plain %.2f tok/s\n", tot_plain_n / std::max(tot_plain_t, 1e-9));
    for (size_t ki = 0; ki < ks.size(); ++ki) {
        const SpecStats& T = tot_s[ki];
        printf("  k=%d: %.2f tok/s, accept %.3f, %.3f tokens/round, plain steps %d\n", ks[ki], tot_n[ki] / std::max(tot_t[ki], 1e-9),
               T.drafted ? (double) T.accepted / T.drafted : 0.0, T.rounds ? (double) (T.accepted + T.rounds) / T.rounds : 0.0, T.plain);
    }
    if (sc.temp <= 0) printf("greedy identity: %s (%d differ)\n", fails ? "FAILED" : "all identical", fails);
    return fails;
}

// ------------------------------------------------------------------------------------------ server binding
struct SpecServe : SpecIface {
    Spec sp;
    explicit SpecServe(Session& s) : sp(s) { sp.capture_all(4); }
    int generate(int y, int maxn, const g4fe::SamplerCfg& sc, g4fe::Sampler& smp, const std::function<bool(int)>& emit, std::string& stats) override {
        SpecCfg c; c.sc = sc; c.k = sc.spec_k;
        SpecStats S;
        const int n = sp.generate(y, maxn, c, smp, emit, S);
        stats = "{\"mode\":\"auto\",\"drafter\":\"mtp\"," + S.json().substr(1);
        return n;
    }
};
static const bool g_spec_bound = [] { g_make_spec = [](Session& s) -> SpecIface* { return new SpecServe(s); }; return true; }();

// ------------------------------------------------------------------------------------------ g4 vocabstat
// Rank file of the draft head: the trunk generates --n tokens (sampled at --temp, default 1, seeds 7..) from each
// prompt file (--prompts a,b; ".raw" / ".think" as sgen) and every generated position adds softmax(logits) to a
// soft-mass vector; --rank-out FILE gets the token ids sorted by soft mass (descending, ties by id), int32.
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
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if ((t & 31) == 0) r[t >> 5] = z; __syncthreads();
    if (t == 0) { float x = 0.f; for (int i = 0; i < 32; ++i) x += r[i]; bc = x; } __syncthreads();
    const float iz = 1.f / bc;
    for (int i = t; i < VOCAB; i += 1024) acc[i] += __expf(lg[i] - M) * iz;
}
static int cmd_vocabstat(const Args& a) {
    apply_rope_flag(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!g4fe::init(model.c_str())) return 1;
    std::vector<std::string> files;
    { std::stringstream ss(a.str("prompts")); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) files.push_back(x); }
    const int NG = (int) a.num("n", 600), reps = (int) a.num("reps", 1);
    Engine e;
    e.init(model.c_str(), 4096);
    e.capture_all();
    Session ses(e);
    float* acc; CK(cudaMalloc(&acc, VOCAB * 4)); CK(cudaMemset(acc, 0, VOCAB * 4)); CK(cudaDeviceSynchronize());
    long steps = 0;
    for (int rep = 0; rep < reps; ++rep)
    for (const auto& fn : files) {
        auto v = read_file(fn);
        std::string text(v.begin(), v.end());
        const bool raw = fn.find(".raw") != std::string::npos, think = fn.find(".think") != std::string::npos;
        const std::vector<int> ids = g4fe::tokenize(raw ? text : g4fe::chat_prompt(text, "", think), true);
        ses.prefill(ids, false, false);
        g4fe::SamplerCfg sc; sc.temp = (float) atof(a.str("temp", "1").c_str()); sc.seed = 7 + steps;
        g4fe::Sampler smp; smp.reset(sc, VOCAB);
        int n = 0;
        while (n < NG) {
            k_softacc<<<1, 1024, 0, e.st>>>(e.s.logits, acc);
            const int nx = smp.sample(ses.logits); smp.accept(nx); ++steps; ++n;
            if (nx == 128001 || g4fe::is_eog(nx)) break;
            ses.feed(nx, true);
        }
        printf("%s: %d tokens\n", fn.c_str(), n); fflush(stdout);
    }
    std::vector<float> h(VOCAB);
    CK(cudaMemcpy(h.data(), acc, VOCAB * 4, cudaMemcpyDeviceToHost));
    std::vector<int> idx(VOCAB); std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return h[x] > h[y]; });
    double tot = 0, c32 = 0, c64 = 0;
    for (int i = 0; i < VOCAB; ++i) { tot += h[idx[i]]; if (i < 32768) c32 += h[idx[i]]; if (i < 65536) c64 += h[idx[i]]; }
    FILE* o = fopen(a.str("rank-out").c_str(), "wb"); fwrite(idx.data(), 4, VOCAB, o); fclose(o);
    printf("vocabstat: %ld steps -> %s; soft-mass coverage of the first 32,768 / 65,536 ids: %.4f / %.4f\n", steps, a.str("rank-out").c_str(), c32 / tot, c64 / tot);
    return 0;
}

// ------------------------------------------------------------------------------------------ dispatch
static int spec_main(const std::string& c, const Args& a) {
    g_dh_rank = a.str("dh-rank", ""); g_dh_n = (int) a.num("dh-n", 65536);
    if (c == "vocabstat") return cmd_vocabstat(a);
    if (c == "mtpcheck") return cmd_mtpcheck(a);
    if (c == "mtpeval") return cmd_mtpeval(a);
    if (c == "vcheck") return cmd_vcheck(a);
    if (c == "vbench") return cmd_vbench(a);
    if (c == "sgen") return cmd_sgen(a);
    return -1;
}

}  // namespace g4
