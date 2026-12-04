// q4.cu — Qwen4-35B-A3B decode engine, program `q4`:
//   q4 run   --model M --tokens T.i32 [--n N] [--gen G] [--dump DIR] [--logits F] [--pred F] [--eager] [--force DIR]
//   q4 gen   --model M -p TEXT [-n N] [--raw] [--think]
//   q4 bench --model M [--tg N] [--depth D]
//   q4 deqcheck --model M --out F          (dequantization hashes of every tensor, against tools/q4/deq_hash.py)
//   q4 bytes --model M                     (weight bytes read per decoded token)
// The PLE table is read from the second split next to the model (…-00002-of-00002.gguf) unless --ple F is given.
#include "q4_kernels.cuh"
#include "gdn.cuh"
#include "attn.cuh"
#include "q4_prefill.cuh"
#include "q4_ple.h"
#include "q4_front.h"
#include "base/gguf.h"

namespace qw { using namespace dec; }

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace qw {

static const char* DEF_MODEL = "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";

template <int K, class Fn>
void with_fmt(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q8_0) fn(mv::FQ8<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q5_K) fn(mv::FQ5K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q4_K) fn(mv::FQ4K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q6_K) fn(mv::FQ6K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "with_fmt: format %s not compiled for this matrix\n", fmt_name(w.fmt)); exit(1); }
}
// routed experts: Q4_K / Q5_K gate-up, Q5_K / Q6_K down; the shared expert Q8_0 (trunk) or Q5_K (MTP block)
template <int K, class Fn>
void with_fmt_e(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q4_K) fn(mv::FQ4K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q5_K) fn(mv::FQ5K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q6_K) fn(mv::FQ6K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "with_fmt_e: format %s not compiled for experts\n", fmt_name(w.fmt)); exit(1); }
}
template <int K, class Fn>
void with_fmt_s(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q8_0) fn(mv::FQ8<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q5_K) fn(mv::FQ5K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "with_fmt_s: format %s not compiled for the shared expert / hc\n", fmt_name(w.fmt)); exit(1); }
}

template <class T> static T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }

static std::vector<char> read_file(const std::string& p, bool must = true) {
    std::vector<char> v;
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { if (must) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); } return v; }
    fseek(f, 0, SEEK_END); v.resize(ftell(f)); fseek(f, 0, SEEK_SET);
    if (!v.empty() && fread(v.data(), 1, v.size(), f) != v.size()) { fprintf(stderr, "short read %s\n", p.c_str()); exit(1); }
    fclose(f);
    return v;
}
static bool exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }
static void print_mem(const char* when) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256]; std::string out;
    while (fgets(line, sizeof line, f)) if (!strncmp(line, "VmHWM", 5) || !strncmp(line, "VmRSS", 5)) { line[strcspn(line, "\n")] = 0; out += std::string(" ") + line; }
    fclose(f);
    fprintf(stderr, "mem (%s):%s\n", when, out.c_str());
}
static std::string split2_of(const std::string& p) {
    const std::string a = "-00001-of-00002.gguf";
    if (p.size() > a.size() && p.compare(p.size() - a.size(), a.size(), a) == 0) return p.substr(0, p.size() - a.size()) + "-00002-of-00002.gguf";
    return "";
}

// eager-mode dumps: per name a [T][n] host buffer, written at the end as <name>.f32 / .i32
struct Dumper {
    std::string dir; int T = 0, t = 0;
    std::map<std::string, std::pair<int, std::vector<float>>> f;
    std::map<std::string, std::pair<int, std::vector<int>>> i;
    static std::string key(const char* name, int il) { return il < 0 ? std::string(name) : std::string(name) + "-" + std::to_string(il); }
    void put(const char* name, int il, const float* d, int n, cudaStream_t s) {
        auto& e = f[key(name, il)];
        if (e.second.empty()) { e.first = n; e.second.assign((size_t) T * n, 0.f); }
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(e.second.data() + (size_t) t * n, d, n * 4, cudaMemcpyDeviceToHost));
    }
    void puti(const char* name, int il, const int* d, int n, cudaStream_t s) {
        auto& e = i[key(name, il)];
        if (e.second.empty()) { e.first = n; e.second.assign((size_t) T * n, 0); }
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(e.second.data() + (size_t) t * n, d, n * 4, cudaMemcpyDeviceToHost));
    }
    void write() {
        mkdir(dir.c_str(), 0755);
        for (auto& kv : f) { FILE* o = fopen((dir + "/" + kv.first + ".f32").c_str(), "wb"); fwrite(kv.second.second.data(), 4, kv.second.second.size(), o); fclose(o); }
        for (auto& kv : i) { FILE* o = fopen((dir + "/" + kv.first + ".i32").c_str(), "wb"); fwrite(kv.second.second.data(), 4, kv.second.second.size(), o); fclose(o); }
    }
};

struct Engine {
    Model m;
    Ple ple;
    Scr s{};
    cudaStream_t st{};
    GdnState gst[NL + 1];
    AttState ast[NL + 1];
    void *gdn_scr = nullptr, *att_scr = nullptr;
    float* iq = nullptr;
    uint8_t* ple_host = nullptr;      // pinned rows of the current token ([PLE_NH][72])
    uint8_t* ple_chunk = nullptr;     // pinned rows of a prefill chunk ([PF_TMAX][PLE_NH][72])
    const uint8_t* ple_chunk_dev = nullptr;
    int* d_ptoks = nullptr;           // prefill chunk tokens
    int max_ctx = 4096;
    Dumper* D = nullptr;
    cudaGraphExec_t graph = nullptr;  // full token (logits + argmax)
    uint64_t load_mask = TRUNK_LAYERS;
    std::vector<int> seq;             // tokens of the sequence so far (PLE hashing)

    void init(const char* path, int max_ctx_, const std::string& ple_path = "") {
        max_ctx = (max_ctx_ + KPOOL - 1) / KPOOL * KPOOL;
        if (max_ctx > qsa::MAX_SEL_CTX) { fprintf(stderr, "max_ctx %d > %d (QSA selection keeps the scores of a row in shared memory)\n", max_ctx, qsa::MAX_SEL_CTX); exit(1); }
        load_model(path, m, load_mask, true);
        const std::string p2 = ple_path.empty() ? split2_of(path) : ple_path;
        if (p2.empty() || !exists(p2)) { fprintf(stderr, "PLE table file not found (%s); give --ple\n", p2.c_str()); exit(1); }
        ple.open(path, p2);
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        s.pos = dalloc<int>(1); s.rpos = dalloc<int>(1); s.tok = dalloc<int>(1); s.pred = dalloc<int>(1);
        s.X = dalloc<float>(HCD); s.parts = dalloc<float>(HC * PSTRIDE);
        s.xn = dalloc<float>(HCD); s.actN = dalloc<int8_t>(ACT_N); s.lo = dalloc<float>(HC_DI);
        s.actE = dalloc<int8_t>(ACT_E); s.xnf = dalloc<float>(E);
        s.proj = dalloc<float>(PROJ_MAX); s.iproj = dalloc<float>(IDX_PROJ);
        s.actV = dalloc<int8_t>(ACT_V); s.vf = dalloc<float>(GDN_VD);
        s.m = dalloc<float>(E);
        s.logit_r = dalloc<float>(NEXP + 1);
        s.ids = dalloc<int>(TOPK); s.wts = dalloc<float>(NSLOT); s.ticket = dalloc<int>(4);
        s.actD = dalloc<int8_t>(NSLOT * ACT_D);
        s.logits = dalloc<float>(VOCAB);
        s.bmax = dalloc<float>(AM_BLOCKS); s.bidx = dalloc<int>(AM_BLOCKS);
        s.pemb = dalloc<float>(PLE_IN); s.pkv = dalloc<float>(HCD + E); s.pring = dalloc<float>((size_t) PLE_RING * HCD);
        CK(cudaHostAlloc(&ple_host, Ple::TOKB, cudaHostAllocMapped));
        { void* dp; CK(cudaHostGetDevicePointer(&dp, ple_host, 0)); s.ple_rows = (const uint8_t*) dp; }
        iq = dalloc<float>(IDX_H * IDX_D);
        CK(cudaHostAlloc(&ple_chunk, (size_t) pf::PF_TMAX * Ple::TOKB, cudaHostAllocMapped));
        { void* dp; CK(cudaHostGetDevicePointer(&dp, ple_chunk, 0)); ple_chunk_dev = (const uint8_t*) dp; }
        d_ptoks = dalloc<int>(pf::PF_TMAX);
        size_t state = 0;
        for (int il = 0; il < NL; ++il) {
            if (!m.L[il].attn) {
                gst[il].S = dalloc<float>(GDN_S_BYTES / 4); gst[il].conv = dalloc<float>(GDN_CONV_BYTES / 4);
                state += GDN_S_BYTES + GDN_CONV_BYTES;
            } else {
                ast[il].k = dalloc<half>((size_t) max_ctx * ATT_KV * ATT_D); ast[il].v = dalloc<half>((size_t) max_ctx * ATT_KV * ATT_D);
                ast[il].ikr = dalloc<float>((size_t) max_ctx * IDX_D); ast[il].ikp = dalloc<float>((size_t) max_ctx / KPOOL * IDX_D);
                ast[il].max_ctx = max_ctx;
                state += (size_t) max_ctx * (ATT_KV * ATT_D * 2 * 2 + IDX_D * 4 + IDX_D);
            }
        }
        if (gdn_scratch_bytes()) gdn_scr = dalloc<uint8_t>(gdn_scratch_bytes());
        att_scr = dalloc<uint8_t>(attn_scratch_bytes());
        printf("state: %.1f MB (max_ctx %d)\n", state / 1e6, max_ctx);
        check_formats();
        CK(cudaDeviceSynchronize());
    }
    void check_formats() {
        auto need = [](bool ok, const char* what, int f) { if (!ok) { fprintf(stderr, "unexpected format %s: %s\n", fmt_name(f), what); exit(1); } };
        need(m.head.fmt == F_Q6_K, "head (Q6_K)", m.head.fmt);
        need(m.tok_embd.fmt == F_IQ4_NL, "token_embd (IQ4_NL)", m.tok_embd.fmt);
        need(m.ple.kv.fmt == F_BF16, "PLE key/value (BF16)", m.ple.kv.fmt);
        for (int il = 0; il < NL; ++il) {
            const Layer& L = m.L[il];
            need(L.gate.fmt == L.up.fmt, "experts up (= gate)", L.up.fmt);
            need(L.sh_gate.fmt == L.sh_up.fmt && L.sh_down.fmt == L.sh_gate.fmt, "shared expert (one format)", L.sh_up.fmt);
            if (L.attn) need(L.idx.fmt == F_BF16, "indexer projection (BF16)", L.idx.fmt);
        }
    }
    void reset() {
        for (int il = 0; il < NL; ++il)
            if (gst[il].S) { CK(cudaMemsetAsync(gst[il].S, 0, GDN_S_BYTES, st)); CK(cudaMemsetAsync(gst[il].conv, 0, GDN_CONV_BYTES, st)); }
        CK(cudaMemsetAsync(s.pring, 0, (size_t) PLE_RING * HCD * 4, st));
        CK(cudaMemsetAsync(s.pos, 0, 4, st));
        CK(cudaMemsetAsync(s.rpos, 0, 4, st));
        CK(cudaStreamSynchronize(st));
        seq.clear();
    }

    void dump(const char* n, int il, const float* d, int len) { if (D) D->put(n, il, d, len, st); }

    // hc mix of the current X (partials: np per stream) -> s.actE / s.xnf (mixed), s.lo (down | inject)
    void hc_mix(const HcW& h, int np, bool inject) {
        k_hc_norm<<<HCD / NT_N, NT_N, 0, st>>>(s.X, s.parts, np, h.norm, s.xn, s.actN);
        with_fmt_s<HCD>(h.di, [&](auto f) {
            using F = decltype(f);
            if (inject) k_hc_di<F, HC_DI, 4><<<hc_di_blocks<F, HC_DI>(), 128, 0, st>>>(f, s.actN, s.lo);
            else k_hc_di<F, HC_LR, 4><<<hc_di_blocks<F, HC_LR>(), 128, 0, st>>>(f, s.actN, s.lo);
        });
        if (h.up.fmt == F_Q8_0) k_hc_mix_f<<<E / 32, 128, 0, st>>>((const int8_t*) h.up.p[0], (const half*) h.up.p[1], s.lo, s.xn, s.actE, s.xnf);
        else with_fmt_s<HC_LR>(h.up, [&](auto f) { k_hc_mix<decltype(f)><<<E / 32, 128, 0, st>>>(f, s.lo, s.xn, s.actE, s.xnf); });
        CK(cudaGetLastError());
    }

    // one token: s.tok at s.pos (its PLE rows in ple_host) -> s.logits, s.pred; pos += 1 (feed: tok = pred)
    void enqueue_token(int feed, bool head = true) {
        k_embed<<<N_B, NT_N, 0, st>>>(s, m.tok_embd);
        CK(cudaGetLastError());
        dump("embd", -1, s.X, E);
        int np = N_B;
        for (int il = 0; il < NL; ++il) {
            const Layer& L = m.L[il];
            if (il == PLE_LAYER) {
                k_ple_emb<<<1, 256, 0, st>>>(s.ple_rows, s.pemb);
                k_mv_bf16<PLE_IN, 8><<<(HCD + E) / 8, 256, 0, st>>>((const uint16_t*) m.ple.kv.p[0], HCD + E, s.pemb, s.pkv);
                k_ple_mix<<<1, PLE_NT, 0, st>>>(s, m.ple);
                CK(cudaGetLastError());
                np = 1;
                dump("ple_emb", -1, s.pemb, PLE_IN);
                dump("ple_out", il, s.X, HCD);
            }
            dump("l_in", il, s.X, HCD);
            hc_mix(L.hca, np, true);
            dump("attn_in", il, s.xnf, E);
            {
                SegP P{}; P.nseg = L.nproj; P.a = s.actE; P.y = s.proj;
                int nb = 0;
                for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
                P.blk0[L.nproj] = nb;
                k_mv_seg<<<nb, SEG_NW * 32, 0, st>>>(P);
            }
            CK(cudaGetLastError());
            if (!L.attn) {
                GdnIO io; io.pos = s.pos; io.proj = s.proj; io.out_q8 = s.actV; io.out_f32 = s.vf; io.scratch = gdn_scr; io.layer = il;
                gdn_enqueue(L.gdn, gst[il], io, st);
            } else {
                k_mv_bf16<E, 8><<<IDX_PROJ / 8, 256, 0, st>>>((const uint16_t*) L.idx.p[0], IDX_PROJ, s.xnf, s.iproj);
                AttIO io; io.pos = s.pos; io.rpos = s.rpos; io.proj = s.proj; io.iproj = s.iproj; io.iq = iq;
                io.out_q8 = s.actV; io.out_f32 = s.vf; io.scratch = att_scr; io.layer = il;
                attn_enqueue(L.att, ast[il], io, st);
            }
            CK(cudaGetLastError());
            dump("mix_out", il, s.vf, GDN_VD);
            with_fmt_s<GDN_VD>(L.out, [&](auto f) {
                using F = decltype(f);
                constexpr int RPW = mv::rpw_for(F::CPR);
                np = E / (8 * RPW);
                k_out_comb<F, GDN_VD, 8><<<np, 256, 0, st>>>(f, s.actV, s.lo + HC_LR, s.m, s.X, s.parts);
            });
            CK(cudaGetLastError());
            dump("attn_out", il, s.m, E);
            hc_mix(L.hcf, np, true);
            dump("ffn_in", il, s.xnf, E);
            k_router<<<RT_BLOCKS, RT_NW * 32, 0, st>>>(s, L.router, L.sh_gate_inp, il);
            CK(cudaGetLastError());
            if (D) { dump("router_logits", il, s.logit_r, NEXP); D->puti("topk", il, s.ids, TOPK, st); dump("topk_w", il, s.wts, NSLOT); }
            with_fmt_e<E>(L.gate, [&](auto g) {
                with_fmt_s<E>(L.sh_gate, [&](auto gs) {
                    using F = decltype(g); using FS = decltype(gs);
                    const F u = F::mk(L.up.p[0], L.up.p[1], L.up.p[2], L.up.p[3]);
                    const FS us = FS::mk(L.sh_up.p[0], L.sh_up.p[1], L.sh_up.p[2], L.sh_up.p[3]);
                    k_ffn_gu<F, FS><<<dim3(FF / 32, NSLOT), GU_NW * 32, 0, st>>>(g, u, gs, us, s.actE, s.ids, s.actD);
                });
            });
            CK(cudaGetLastError());
            with_fmt_e<FF>(L.down, [&](auto d) {
                with_fmt_s<FF>(L.sh_down, [&](auto ds) {
                    using F = decltype(d); using FS = decltype(ds);
                    constexpr int RPW = mv::rpw_for(F::CPR);
                    np = E / (8 * RPW);
                    k_ffn_dn<F, FS, 8><<<np, 256, 0, st>>>(d, ds, s.actD, s.ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts);
                });
            });
            CK(cudaGetLastError());
            dump("ffn_out", il, s.m, E);
            dump("l_out", il, s.X, HCD);
        }
        if (!head) { k_advance<<<1, 1, 0, st>>>(s.pos, s.rpos); CK(cudaGetLastError()); return; }
        enqueue_head(np);
        k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, feed, 1);
        CK(cudaGetLastError());
    }
    void enqueue_head(int np) {
        hc_mix(m.out_hc, np, false);
        dump("result_norm", -1, s.xnf, E);
        auto f = mv::FQ6K<E>::mk(m.head.p[0], m.head.p[1], m.head.p[2], m.head.p[3]);
        const int rows_per_block = HEAD_NW * mv::rpw_for(E / 32);
        k_head<mv::FQ6K<E>><<<(VOCAB + rows_per_block - 1) / rows_per_block, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits);
        CK(cudaGetLastError());
    }

    // ---- chunk path (q4_prefill.cuh): T tokens appended to seq at the current position; state as T decode steps;
    // logits + pred of the last row if want_logits; pos += T. Rows beyond position 2050 attend
    // through the QSA selection (q4_qsa.cuh), as the token path does.
    bool prefill_handles(int pos0, int T) const { return T >= 1 && T <= pf::PF_TMAX && pos0 >= 0 && pos0 + T <= max_ctx; }
    void prefill(const int* toks, int T, bool want_logits) {
        const int pos0 = (int) seq.size();
        seq.insert(seq.end(), toks, toks + T);
        ple.gather(seq.data(), pos0, T, ple_chunk);
        CK(cudaMemcpyAsync(d_ptoks, toks, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        pf::Ctx c{pos0, &m, gst, ast, s.pos, s.rpos, s.forced};
        if (D) pf::dbg().dump = [this, pos0](const char* n, int il, const float* d, int T_, int len) {
            std::vector<float> h((size_t) T_ * len);
            CK(cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost));
            auto& e = D->f[Dumper::key(n, il)];
            if (e.second.empty()) { e.first = len; e.second.assign((size_t) D->T * len, 0.f); }
            memcpy(e.second.data() + (size_t) pos0 * len, h.data(), h.size() * 4);
        };
        pf::run(c, d_ptoks, T, pf::PleIO{ple_chunk_dev, s.pring}, st);
        pf::dbg().dump = nullptr;
        if (want_logits) {
            pf::k_last_parts<<<HCD / NT_N, NT_N, 0, st>>>(pf::buf().X + (size_t) (T - 1) * HCD, s.X, s.parts);
            enqueue_head(N_B);
            k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, 0, 0);
        }
        pf::k_pos_add<<<1, 1, 0, st>>>(s.pos, s.rpos, T);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));   // ple_chunk / d_ptoks are reused by the next chunk
    }

    // host: the PLE rows of seq[i] -> pinned buffer (the next launch reads them)
    void stage_ple(int i) { ple.gather(seq.data(), i, 1, ple_host); }

    bool warmed = false;
    cudaGraphExec_t capture_one(int feed, bool head) {
        if (!warmed) {
            seq.assign(1, 0); stage_ple(0);
            const int z = 0; CK(cudaMemcpy(s.tok, &z, 4, cudaMemcpyHostToDevice));
            enqueue_token(feed, head);
            CK(cudaStreamSynchronize(st));
            reset();
            warmed = true;
        }
        cudaGraph_t g;
        cudaGraphExec_t ex;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        enqueue_token(feed, head);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ex, g, 0));
        size_t n = 0; CK(cudaGraphGetNodes(g, nullptr, &n));
        fprintf(stderr, "graph: %zu kernels per token\n", n);
        CK(cudaGraphDestroy(g));
        return ex;
    }
    void capture(int feed) { graph = capture_one(feed, true); }
    // token tok at the next position: stage its PLE rows, run the step
    void step_tok(int tok) {
        seq.push_back(tok);
        stage_ple((int) seq.size() - 1);
        CK(cudaMemcpyAsync(s.tok, &seq.back(), 4, cudaMemcpyHostToDevice, st));
        if (graph && !D) CK(cudaGraphLaunch(graph, st));
        else enqueue_token(0);
    }
};

// ------------------------------------------------------------------------------------------ CLI
struct Args {
    std::map<std::string, std::string> kv;
    Args(int argc, char** argv, int from) {
        for (int i = from; i < argc; ++i) {
            std::string a = argv[i];
            const bool lng = a.rfind("--", 0) == 0, shrt = !lng && a.size() == 2 && a[0] == '-';
            if (lng || shrt) {
                const std::string k = a.substr(lng ? 2 : 1);
                const std::string nx = i + 1 < argc ? argv[i + 1] : std::string();
                const bool nx_opt = nx.rfind("--", 0) == 0 || (nx.size() >= 2 && nx[0] == '-' && isalpha((unsigned char) nx[1]));
                if (i + 1 < argc && !nx_opt) kv[k] = argv[++i];
                else kv[k] = "1";
            }
        }
    }
    bool has(const char* k) const { return kv.count(k) != 0; }
    std::string str(const char* k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
    long num(const char* k, long d) const { auto it = kv.find(k); return it == kv.end() ? d : atol(it->second.c_str()); }
};

static void apply_flags(const Args& a) { attn_version() = (int) a.num("att", attn_version()); }

static std::vector<int> read_i32(const std::string& p) {
    auto v = read_file(p);
    std::vector<int> r(v.size() / 4);
    memcpy(r.data(), v.data(), r.size() * 4);
    return r;
}

static void load_forced(Engine& e, const std::string& dir, int T) {
    std::vector<int> f((size_t) T * NL * TOPK, 0);
    for (int il = 0; il < NL; ++il) {
        auto v = read_i32(dir + "/topk-" + std::to_string(il) + ".i32");
        if ((int) (v.size() / TOPK) < T) { fprintf(stderr, "force: layer %d has too few rows\n", il); exit(1); }
        for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) f[((size_t) t * NL + il) * TOPK + k] = v[(size_t) t * TOPK + k];
    }
    int* d = dalloc<int>(f.size());
    CK(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    e.s.forced = d;
    printf("forced routing: %d layers, %d positions\n", NL, T);
}

static int cmd_run(const Args& a) {
    apply_flags(a);
    auto toks = read_i32(a.str("tokens"));
    const int T = (int) std::min<long>(toks.size(), a.num("n", (long) toks.size()));
    const int G = (int) a.num("gen", 0);
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", std::max(4096, T + G + 16)), a.str("ple"));
    if (a.has("force")) load_forced(e, a.str("force"), T + G);
    Dumper dmp;
    if (a.has("dump")) { dmp.dir = a.str("dump"); dmp.T = T + G; }
    const bool eager = a.has("eager") || a.has("dump");
    if (!eager) e.capture(0);
    if (a.has("dump")) e.D = &dmp;
    e.reset();
    FILE* lf = a.has("logits") ? fopen(a.str("logits").c_str(), "wb") : nullptr;
    std::vector<float> lg(VOCAB);
    std::vector<int> preds;
    auto t0 = std::chrono::steady_clock::now();
    int next = 0;
    int t_begin = 0;
    if (a.has("prefill")) {   // the prompt through the chunk path, chunks of --prefill N tokens
        const int L0 = (int) a.num("prefill", 2048);
        for (int p = 0; p < T;) {
            const int L = std::min(T - p, L0);
            if (!e.prefill_handles(p, L)) { fprintf(stderr, "chunk %d at %d refused\n", L, p); return 1; }
            e.prefill(toks.data() + p, L, true);
            p += L;
        }
        CK(cudaMemcpy(&next, e.s.pred, 4, cudaMemcpyDeviceToHost));
        if (lf) { CK(cudaMemcpy(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost)); fwrite(lg.data(), 4, VOCAB, lf); }
        for (int r = 0; r < T - 1; ++r) preds.push_back(-1);
        preds.push_back(next);
        t_begin = T;
    }
    for (int t = t_begin; t < T + G; ++t) {
        const int tok = t < T ? toks[t] : next;
        dmp.t = t;
        e.step_tok(tok);
        CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        if (lf) CK(cudaMemcpyAsync(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        if (lf) fwrite(lg.data(), 4, VOCAB, lf);
        preds.push_back(next);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (lf) fclose(lf);
    printf("%d tokens in %.2f s (%s); ple gather %.3f ms/token\n", T + G, dt, eager ? "eager" : "graph", 1e3 * e.ple.gather_s / std::max(1L, e.ple.gathered));
    printf("pred tail:");
    for (int t = std::max(0, T + G - 12); t < T + G; ++t) printf(" %d", preds[t]);
    printf("\n");
    if (G) { printf("greedy continuation:"); for (int t = T - 1; t < T + G - 1; ++t) printf(" %d", preds[t]); printf("\n"); }
    if (a.has("pred")) { FILE* o = fopen(a.str("pred").c_str(), "wb"); fwrite(preds.data(), 4, preds.size(), o); fclose(o); }
    if (e.D) { dmp.write(); printf("dumps in %s\n", dmp.dir.c_str()); }
    print_mem("run end");
    return 0;
}

static int cmd_gen(const Args& a) {
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!qwfe::init(model.c_str())) { fprintf(stderr, "tokenizer init failed\n"); return 1; }
    std::string text = a.str("p", "Hello");
    if (!a.has("raw")) text = qwfe::chat_prompt(text, a.str("system"), a.has("think"));
    auto toks = qwfe::tokenize(text, true);
    const int N = (int) a.num("n", 128);
    Engine e;
    e.init(model.c_str(), (int) a.num("max-ctx", (long) toks.size() + N + 64), a.str("ple"));
    e.capture(0);
    e.reset();
    int next = 0;
    auto t0 = std::chrono::steady_clock::now();
    if (a.has("token-prompt")) { for (size_t t = 0; t < toks.size(); ++t) e.step_tok(toks[t]); }
    else {
        for (int p = 0; p < (int) toks.size();) {
            const int L = std::min((int) toks.size() - p, pf::PF_TMAX);
            if (e.prefill_handles(p, L)) { e.prefill(toks.data() + p, L, true); p += L; }
            else { e.step_tok(toks[p]); ++p; }
        }
    }
    CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
    CK(cudaStreamSynchronize(e.st));
    auto t1 = std::chrono::steady_clock::now();
    std::string out;
    std::vector<int> gen;
    for (int i = 0; i < N; ++i) {
        gen.push_back(next);
        if (qwfe::is_eog(next)) break;
        out += qwfe::piece(next);
        e.step_tok(next);
        CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
    }
    auto t2 = std::chrono::steady_clock::now();
    const double pd = std::chrono::duration<double>(t1 - t0).count(), gd = std::chrono::duration<double>(t2 - t1).count();
    printf("%s\n", out.c_str());
    fprintf(stderr, "prompt %zu tokens %.2f s, %zu generated in %.2f s = %.2f tok/s\n", toks.size(), pd, gen.size(), gd, gen.size() / gd);
    if (a.has("pred")) { FILE* o = fopen(a.str("pred").c_str(), "wb"); fwrite(gen.data(), 4, gen.size(), o); fclose(o); }
    return 0;
}

// decode timing: a deterministic token stream (greedy feed from a fixed start) after an optional depth of filler
static int cmd_pp(const Args& a);
static int cmd_bench(const Args& a) {
    if (a.has("pp")) return cmd_pp(a);
    apply_flags(a);
    const int tg = (int) a.num("tg", 128), depth = (int) a.num("depth", 0);
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), depth + tg + 64, a.str("ple"));
    e.capture(0);
    e.reset();
    int next = 760;   // " the"
    {   // depth filler through the chunk path
        std::vector<int> f(depth);
        for (int i = 0; i < depth; ++i) f[i] = 1000 + (i * 7919) % 100000;
        for (int p = 0; p < depth; p += pf::PF_TMAX) e.prefill(f.data() + p, std::min(depth - p, pf::PF_TMAX), false);
    }
    CK(cudaStreamSynchronize(e.st));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    double gather0 = e.ple.gather_s;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < tg; ++i) {
        e.step_tok(next);
        CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // GPU-only time of one graph launch (same token repeatedly, positions advance)
    CK(cudaEventRecord(e0, e.st));
    for (int i = 0; i < 16; ++i) CK(cudaGraphLaunch(e.graph, e.st));
    CK(cudaEventRecord(e1, e.st));
    CK(cudaEventSynchronize(e1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    printf("tg%d @ depth %d: %.2f tok/s (%.3f ms/token, host loop); graph alone %.3f ms; ple gather %.3f ms/token\n", tg, depth, tg / dt,
           1e3 * dt / tg, ms / 16, 1e3 * (e.ple.gather_s - gather0) / tg);
    print_mem("bench end");
    return 0;
}

// prefill timing: --pp N tokens (deterministic ids) through the chunk path, chunks of --chunk (default PF_TMAX);
// --reps R runs (the first one also warms the PLE pages and the GEMM attributes); prints the best.
static int cmd_pp(const Args& a) {
    apply_flags(a);
    const int N = (int) a.num("pp", 1024), C = (int) a.num("chunk", pf::PF_TMAX), R = (int) a.num("reps", 3);
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), N + 64, a.str("ple"));
    e.capture(0);
    std::vector<int> toks(N);
    for (int i = 0; i < N; ++i) toks[i] = 1000 + (int) ((i * 7919L) % 100000);
    double best = 1e9;
    for (int r = 0; r < R; ++r) {
        e.reset();
        CK(cudaDeviceSynchronize());
        const double g0 = e.ple.gather_s;
        auto t0 = std::chrono::steady_clock::now();
        for (int p = 0; p < N;) {
            const int L = std::min(N - p, C);
            if (!e.prefill_handles(p, L)) { fprintf(stderr, "chunk %d at %d beyond the dense range\n", L, p); return 1; }
            e.prefill(toks.data() + p, L, p + L == N);
            p += L;
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("pp%d (chunk %d) run %d: %.3f s = %.1f tok/s (ple gather %.1f ms)\n", N, C, r, dt, N / dt, 1e3 * (e.ple.gather_s - g0));
        best = std::min(best, dt);
    }
    printf("pp%d best: %.1f tok/s\n", N, N / best);
    return 0;
}

static int cmd_deqcheck(const Args& a) {
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, ALL_LAYERS, true);
    FILE* o = fopen(a.str("out", "deq_hashes.txt").c_str(), "w");
    for (auto& r : m.recs) fprintf(o, "%s %016llx\n", r.name.c_str(), (unsigned long long) deq_hash(r));
    fclose(o);
    printf("%zu hashes written\n", m.recs.size());
    return 0;
}

static int cmd_bytes(const Args& a) {
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, ALL_LAYERS, true);
    std::map<std::string, double> cls;
    double tot = 0;
    for (auto& r : m.recs) {
        double b = (double) r.file_bytes;
        if (r.store == 2) b = b / 2;   // f32 stored as bf16
        std::string n = r.name, c;
        const bool mtp = n.rfind("blk.40.", 0) == 0;
        if (n.find("_exps") != std::string::npos) { b *= (double) TOPK / NEXP; c = "experts (8/256)"; }
        else if (n == "token_embd.weight") { b = b / VOCAB; c = "embedding row"; }
        else if (n.find("hc_") != std::string::npos) c = "hyper-connections";
        else if (n.find("shexp") != std::string::npos) c = "shared expert";
        else if (n == "output.weight") c = "head";
        else if (n.find("ple_") != std::string::npos) c = "ple";
        else if (n.find("indexer") != std::string::npos) c = "indexer";
        else if (n.find("gate_inp") != std::string::npos) c = "router";
        else if (n.find("attn_") != std::string::npos || n.find("ssm_") != std::string::npos) c = "mixer projections";
        else c = "other";
        if (mtp) c = "MTP block: " + c;
        cls[c] += b;
        if (!mtp) tot += b;
    }
    for (auto& kv : cls) printf("%-40s %9.1f MB\n", kv.first.c_str(), kv.second / 1e6);
    printf("trunk total per token: %.1f MB\n", tot / 1e6);
    return 0;
}

}  // namespace qw

int main(int argc, char** argv) {
    using namespace qw;
    if (argc < 2) { fprintf(stderr, "usage: q4 run|gen|bench|deqcheck|bytes [options]\n"); return 1; }
    const std::string cmd = argv[1];
    Args a(argc, argv, 2);
    if (cmd == "run") return cmd_run(a);
    if (cmd == "gen") return cmd_gen(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "deqcheck") return cmd_deqcheck(a);
    if (cmd == "bytes") return cmd_bytes(a);
    fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
