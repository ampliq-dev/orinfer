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
#include <numeric>
#include <random>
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
        gn_pre(ms, m.mtp_shead_norm, ms.hout, st);
        tap("hout", ms.hout, E);
        if (fx) {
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
    return 0;
}


// ------------------------------------------------------------------------------------------ g4 vcheck / vbench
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
    return g4fe::tokenize(a.has("raw") ? text : g4fe::chat_prompt(text, "", a.has("think")), true);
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
static int cmd_vcheck(const Args& a) {
    apply_rope_flag(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!g4fe::init(model.c_str())) return 1;
    const std::vector<int> ids = spec_prompt(a);
    const int G = (int) a.num("n", 96), TAIL = (int) a.num("tail", 8), RMAX = (int) a.num("rmax", 4);
    const int reps = (int) a.num("reps", 2);
    Engine e;
    e.init(model.c_str(), (int) a.num("ctx", 4096));
    e.capture_all();
    Session ses(e);
    const int n0 = (int) ids.size();
    printf("vcheck: prompt %d tokens, %d steps (+%d tail), widths 1..%d, %d replays\n", n0, G, TAIL, RMAX, reps);
    // reference: plain steps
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
    Verify V(e);
    if (a.has("serial")) V.fork_rows = false;
    std::mt19937_64 rng((uint64_t) a.num("seed", 7));
    std::vector<float> lg(VOCAB);
    int bad_rows = 0, rows_checked = 0, bad_state = 0, bad_tail = 0;
    for (int rep = 0; rep < reps; ++rep) {
        ses.reset();
        ses.prefill(ids, false, false);
        if (rep == 0) V.capture_all(RMAX);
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
    printf("RESULT: rows %d checked, %d differ; state after replay: %d parts differ; tail steps differ: %d -> %s\n", rows_checked, bad_rows, bad_state,
           bad_tail, bad_rows == 0 && bad_state == 0 && bad_tail == 0 ? "BIT-IDENTICAL" : "MISMATCH");
    return bad_rows || bad_state || bad_tail;
}

static void ensure_clocks() {
    FILE* f = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq", "r");
    long v = 0;
    if (f) { if (fscanf(f, "%ld", &v) != 1) v = 0; fclose(f); }
    if (v != 2201600) fprintf(stderr, "warning: scaling_min_freq %ld (jetson_clocks not active)\n", v);
}
// cost of a verify call of each width against a plain step, at the depth of the prompt (--tokens F --n0 D)
static int cmd_vbench(const Args& a) {
    apply_rope_flag(a);
    ensure_clocks();
    const std::string model = a.str("model", DEF_MODEL);
    if (!g4fe::init(model.c_str())) return 1;
    const std::vector<int> ids = spec_prompt(a);
    const int RMAX = (int) a.num("rmax", 8), N = (int) a.num("iters", 20);
    Engine e;
    e.init(model.c_str(), (int) a.num("ctx", (long) ids.size() + 64));
    e.capture_all();
    Session ses(e);
    ses.prefill(ids, false, false);
    Verify V(e);
    if (a.has("serial")) V.fork_rows = false;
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
    // plain step at this depth: run the graph without advancing (pos restored each time)
    int pos0 = 0; CK(cudaMemcpy(&pos0, e.s.pos, 4, cudaMemcpyDeviceToHost));
    const float plain = time_it([&] { CK(cudaMemcpyAsync(e.s.pos, &pos0, 4, cudaMemcpyHostToDevice, e.st)); e.launch(true); });
    CK(cudaMemcpy(e.s.pos, &pos0, 4, cudaMemcpyHostToDevice));
    printf("vbench: depth %d, plain step %.3f ms (%s)\n", pos0, plain, e.fx ? "FP8" : "4-bit");
    for (int R = 1; R <= RMAX; ++R) {
        const float v = time_it([&] { V.run(R); });
        printf("  verify R=%d: %.3f ms = %.3f x plain\n", R, v, v / plain);
    }
    return 0;
}

// ------------------------------------------------------------------------------------------ dispatch
static int spec_main(const std::string& c, const Args& a) {
    if (c == "mtpcheck") return cmd_mtpcheck(a);
    if (c == "mtpeval") return cmd_mtpeval(a);
    if (c == "vcheck") return cmd_vcheck(a);
    if (c == "vbench") return cmd_vbench(a);
    return -1;
}

}  // namespace g4
