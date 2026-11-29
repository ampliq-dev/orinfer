// orn.cu — Ornith-1.5-35B-A3B decode driver (standalone program until the shared core lands). Adapted from
// engine/gigachat4/g4.cu (branch g4-decode 941c8c2).
//
//   orn runs  --script F [--max-ctx C] [--model M]   several runs (one per line of F) on one model load
//   orn run   --tokens f.i32 [--n N] [--gen K] [--dump DIR] [--force DIR] [--logits F] [--pred F] [--eager]
//             [--max-ctx C] [--model M] [--out-f32]
//   orn bench --tg N [--model M] [--depth D]     (--pp T: chunked prefill of T tokens at depth D instead)
//   run: --prefill L  feeds the prompt through the chunk path (orn_prefill.cuh) in chunks of L tokens, or of the
//        lengths in "a,b,c" (the last one repeated); --logits then holds the head of every prompt row (decode head
//        kernels on the chunk path's residual rows), and --gen continues with decode steps
//   orn gen -p "text" [--think] [--system S] [--raw] [-n N] [--temp T --top-k K --top-p P --min-p M --seed S] [--ctx C]
//   orn serve [--model M] [--ctx C]   or   orn MODEL.gguf serve [--ctx C]     JSON-lines protocol (orn_serve.cuh)
//   orn ckcheck --tokens f.i32 [--a NA] [--d ND] [--gen G]   prompt checkpoints: restored runs vs fresh runs (orn_check.cuh)
//   orn tok (--text T | --file F) [--chat [--think] [--system S]] [--out F]   token ids, no weights loaded
//   orn deqcheck --out F [--model M]           hash of every tensor dequantized from the arena
//   orn bytes [--model M]                      bytes read per decoded token, by class
//
// --force DIR: expert ids per layer (topk-<il>.i32 of the FP64 reference or llama.cpp's ffn_moe_topk-<il>.c<k>.i32,
//              [T][8]) replacing the router's choice by position.
#include "orn_kernels.cuh"
#include "orn_f8k.cuh"
#include "orn_hs.cuh"
#include "gdn.cuh"
#include "attn.cuh"
#include "orn_prefill.cuh"
#include "orn_front.h"
#include "base/gguf.h"

namespace orn { using namespace dec; }   // after the mixer headers (see orn_kernels.cuh)

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace orn {

static const char* DEF_MODEL = "/data/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf";

template <int K, class Fn>
void with_fmt(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q4_K) fn(mv::FQ4K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q8_0) fn(mv::FQ8<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q6_K) fn(mv::FQ6K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "with_fmt: format %s not compiled for this matrix\n", fmt_name(w.fmt)); exit(1); }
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
// VmHWM / VmRSS of this process (the memory declaration for a lock wrapper)
static void print_mem(const char* when) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256]; std::string out;
    while (fgets(line, sizeof line, f)) if (!strncmp(line, "VmHWM", 5) || !strncmp(line, "VmRSS", 5)) { line[strcspn(line, "\n")] = 0; out += std::string(" ") + line; }
    fclose(f);
    fprintf(stderr, "mem (%s):%s\n", when, out.c_str());
}

// eager-mode dumps: per name a [T][n] host buffer, written at the end as <name>.f32 / .i32
struct Dumper {
    std::string dir; int T = 0, t = 0;
    std::map<std::string, std::pair<int, std::vector<float>>> f;
    std::map<std::string, std::pair<int, std::vector<int>>> i;
    static std::string key(const char* name, int il) { return il < 0 ? std::string(name) : std::string(name) + "-" + std::to_string(il); }
    // rows [t, t + T) at once (chunk path)
    void put_rows(const char* name, int il, const float* d, int T_, int n, cudaStream_t s) {
        auto& e = f[key(name, il)];
        if (e.second.empty()) { e.first = n; e.second.assign((size_t) T * n, 0.f); }
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(e.second.data() + (size_t) t * n, d, (size_t) T_ * n * 4, cudaMemcpyDeviceToHost));
    }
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
    Scr s{};
    cudaStream_t st{};
    GdnState gst[NL + 1];
    AttState ast[NL + 1];
    void *gdn_scr = nullptr, *att_scr = nullptr;
    int max_ctx = 4096;
    Dumper* D = nullptr;
    bool out_q8 = true;                  // output projections from the q8_1 mixer output (fast default)
    cudaGraphExec_t graph = nullptr;     // full token (logits + argmax), feed = 0
    cudaGraphExec_t graph_pf = nullptr;  // prompt position without the head (pos += 1 only)
    uint64_t load_mask = TRUNK_LAYERS;   // ALL_LAYERS: also the MTP block (orn_mtp.cuh)
    // screened head (orn_hs.cuh, BF16 head only): graph_hs = the token graph with the screened head; head_mode 1 makes
    // launch(true) use it (K largest logits exact, the rest -inf; K = hsc.k on the device)
    hs::HeadScreen hsc;
    bool hs_on = false;
    int head_mode = 0;
    cudaGraphExec_t graph_hs = nullptr;
    void enable_head_screen() {
        if (m.head.fmt != F_BF16 || hs_on) return;
        hs::build(hsc, m.head.p[0], st);
        hs_on = true;
        fprintf(stderr, "head screen: int8 copy %.1f MB\n", hsc.bytes / 1e6);
    }
    void set_head_k(int K) { CK(cudaMemcpyAsync(hsc.k, &K, 4, cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st)); }

    void init(const char* path, int max_ctx_) {
        max_ctx = max_ctx_;
        load_model(path, m, load_mask, true);
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        s.pos = dalloc<int>(1); s.rpos = dalloc<int>(1); s.tok = dalloc<int>(1); s.pred = dalloc<int>(1);
        s.x = dalloc<float>(E);
        s.partA = dalloc<float>(MAX_PARTS); s.partB = dalloc<float>(MAX_PARTS);
        s.actE = dalloc<int8_t>(ACT_E); s.xnf = dalloc<float>(E);
        s.proj = dalloc<float>(PROJ_MAX);
        s.actV = dalloc<int8_t>(ACT_V); s.vf = dalloc<float>(GDN_VD);
        s.m = dalloc<float>(E);
        s.logit_r = dalloc<float>(NEXP + 1);
        s.ids = dalloc<int>(TOPK); s.wts = dalloc<float>(NSLOT); s.ticket = dalloc<int>(4);
        s.actD = dalloc<int8_t>(NSLOT * ACT_D); s.actDf = dalloc<float>(NSLOT * FF); s.dnS = dalloc<float>(NSLOT * E);
        s.hout = dalloc<float>(E); s.logits = dalloc<float>(VOCAB);
        s.bmax = dalloc<float>(AM_BLOCKS); s.bidx = dalloc<int>(AM_BLOCKS);
        size_t state = 0;
        for (int il = 0; il < NL; ++il) {
            if (!m.L[il].attn) {
                gst[il].S = dalloc<float>(GDN_S_BYTES / 4); gst[il].conv = dalloc<float>(GDN_CONV_BYTES / 4);
                state += GDN_S_BYTES + GDN_CONV_BYTES;
            } else {
                ast[il].k = dalloc<half>((size_t) max_ctx * ATT_KV * ATT_D); ast[il].v = dalloc<half>((size_t) max_ctx * ATT_KV * ATT_D);
                ast[il].max_ctx = max_ctx;
                state += (size_t) max_ctx * ATT_KV * ATT_D * 2 * 2;
            }
        }
        if (gdn_scratch_bytes()) gdn_scr = dalloc<uint8_t>(gdn_scratch_bytes());
        att_scr = dalloc<uint8_t>(attn_scratch_bytes());
        printf("state: %.1f MB (max_ctx %d)\n", state / 1e6, max_ctx);
        check_formats();
        CK(cudaDeviceSynchronize());   // the cudaMemset of dalloc run on the legacy stream; st is non-blocking
    }
    // Accepted format sets (one binary, format per tensor class from the file):
    //   4-bit file: embedding Q4_K, head Q6_K, output projections Q4_K, experts gate/up Q4_K, down Q4_K / Q6_K
    //   llama.cpp's FP8-derived file: embedding / head / GDN BF16; attention and experts Q8_0 (q8_1 activations)
    //   native FP8 file: embedding / head / GDN BF16; attention and experts F8_E4M3 + per-row scale (f32 activations)
    void check_formats() {
        auto need = [](bool ok, const char* what, int f) { if (!ok) { fprintf(stderr, "unexpected format %s: %s\n", fmt_name(f), what); exit(1); } };
        need(m.head.fmt == F_Q6_K || m.head.fmt == F_BF16, "head (Q6_K or BF16)", m.head.fmt);
        need(m.tok_embd.fmt == F_Q4_K || m.tok_embd.fmt == F_BF16, "token_embd (Q4_K or BF16)", m.tok_embd.fmt);
        for (int il = 0; il < NL; ++il) {
            const Layer& L = m.L[il];
            const int f = L.gate.fmt;
            need(f == F_Q4_K || f == F_Q8_0 || f == F_F8, "experts gate", f);
            need(L.up.fmt == f && L.sh_gate.fmt == f && L.sh_up.fmt == f, "experts up / shared gate, up (= gate)", L.up.fmt);
            need(L.sh_down.fmt == L.down.fmt, "shared down (= routed down)", L.sh_down.fmt);
            if (f == F_Q4_K) need(L.down.fmt == F_Q4_K || L.down.fmt == F_Q6_K, "experts down", L.down.fmt);
            else need(L.down.fmt == f, "experts down (= gate)", L.down.fmt);
            need(L.out.fmt == F_Q4_K || L.out.fmt == F_Q8_0 || L.out.fmt == F_BF16 || L.out.fmt == F_F8, "output projection", L.out.fmt);
            if (f == F_Q8_0) need(L.out.fmt == F_Q8_0 || L.out.fmt == F_BF16, "output projection with Q8_0 experts", L.out.fmt);
            for (int k = 0; k < L.nproj; ++k) {
                const int pf = L.proj[k].w.fmt;
                const bool f32act = pf == F_BF16 || pf == F_F8;
                need(f32act == (L.proj[0].w.fmt == F_BF16 || L.proj[0].w.fmt == F_F8), "projection segments mix q8_1 and f32 activations", pf);
                if (f32act) need(L.proj[k].w.rows % 16 == 0, "projection rows % 16", pf);
                if (pf == F_F8) need(L.nproj == 1, "FP8 projection in one segment", pf);
            }
        }
    }
    void reset() {
        for (int il = 0; il < NL; ++il) {
            if (gst[il].S) { CK(cudaMemsetAsync(gst[il].S, 0, GDN_S_BYTES, st)); CK(cudaMemsetAsync(gst[il].conv, 0, GDN_CONV_BYTES, st)); }
            // KV rows beyond pos are never read: no clearing needed
        }
        CK(cudaMemsetAsync(s.pos, 0, 4, st));
        CK(cudaMemsetAsync(s.rpos, 0, 4, st));
        CK(cudaStreamSynchronize(st));
    }

    void dump(const char* n, int il, const float* d, int len) { if (D) D->put(n, il, d, len, st); }

    void norm(const float* parts, int nparts, const float* w, float* yf) {
        k_norm<<<N_B, NT_N, 0, st>>>(s.x, parts, nparts, w, s.actE, yf);
        CK(cudaGetLastError());
    }

    // one token: s.tok at s.pos -> s.logits, s.pred; pos += 1 (feed: tok = pred)
    void enqueue_token(int feed, bool head = true, bool screen = false) {
        if (m.tok_embd.fmt == F_BF16) k_embed_bf16<<<N_B, NT_N, 0, st>>>(s, (const uint16_t*) m.tok_embd.p[0]);
        else k_embed<<<N_B, NT_N, 0, st>>>(s, m.tok_embd);
        CK(cudaGetLastError());
        dump("embd", -1, s.x, E);
        const float* parts = s.partA; int nparts = N_B;
        for (int il = 0; il < NL; ++il) {
            const Layer& L = m.L[il];
            const bool pf32 = L.proj[0].w.fmt == F_BF16 || L.proj[0].w.fmt == F_F8;   // f32-activation projection
            norm(parts, nparts, L.attn_norm, D || pf32 ? s.xnf : nullptr);
            dump("attn_norm", il, s.xnf, E);
            // concatenated projection
            if (pf32) {
                for (int k = 0; k < L.nproj; ++k) mv_e(L.proj[k].w, s.xnf, s.proj + L.proj[k].row0, st);
            } else {
                SegP P{}; P.nseg = L.nproj; P.a = s.actE; P.y = s.proj;
                int nb = 0;
                for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
                P.blk0[L.nproj] = nb;
                k_mv_seg<<<nb, SEG_NW * 32, 0, st>>>(P);
            }
            CK(cudaGetLastError());
            dump("proj", il, s.proj, L.proj_rows);
            // mixer
            if (!L.attn) {
                GdnIO io; io.pos = s.pos; io.proj = s.proj; io.out_q8 = s.actV; io.out_f32 = s.vf; io.scratch = gdn_scr; io.layer = il;
                gdn_enqueue(L.gdn, gst[il], io, st);
            } else {
                AttIO io; io.pos = s.pos; io.rpos = s.rpos; io.proj = s.proj; io.out_q8 = s.actV; io.out_f32 = s.vf; io.scratch = att_scr; io.layer = il;
                attn_enqueue(L.att, ast[il], io, st);
            }
            CK(cudaGetLastError());
            dump(L.attn ? "att_gated" : "lin_gated", il, s.vf, GDN_VD);
            // output projection + residual + partials (q8_1 / dp4a by default, --out-f32: f32 activation)
            int nout = out_q8 ? E / 8 : OF_BLOCKS;
            if (L.out.fmt == F_BF16 || L.out.fmt == F_F8) { launch_out_f8(L.out, s.vf, s.m, s.x, s.partB, st); nout = OUTW_BLOCKS; }
            else if (L.out.fmt == F_Q8_0) {
                auto f = mv::FQ8<GDN_VD>::mk(L.out.p[0], L.out.p[1], 0, 0);
                k_mv_res<mv::FQ8<GDN_VD>, GDN_VD, 8><<<E / 8, 256, 0, st>>>(f, s.actV, s.m, s.x, s.partB); nout = E / 8;
            } else if (out_q8) {
                auto f = mv::FQ4K<GDN_VD>::mk(L.out.p[0], L.out.p[1], 0, 0);
                k_mv_res<mv::FQ4K<GDN_VD>, GDN_VD, 8><<<E / 8, 256, 0, st>>>(f, s.actV, s.m, s.x, s.partB);
            } else {
                k_mv_res_f32<GDN_VD, OF_NW, OF_R><<<OF_BLOCKS, OF_NW * 32, 0, st>>>(L.out, s.vf, s.m, s.x, s.partB);
            }
            CK(cudaGetLastError());
            dump("attn_out", il, s.m, E);
            dump("attn_residual", il, s.x, E);
            norm(s.partB, nout, L.ffn_norm, s.xnf);
            dump("ffn_norm", il, s.xnf, E);
            k_router<<<RT_BLOCKS, RT_NW * 32, 0, st>>>(s, L.router, L.sh_gate_inp, il);
            CK(cudaGetLastError());
            if (D) { dump("router_logits", il, s.logit_r, NEXP); D->puti("topk", il, s.ids, TOPK, st); dump("topk_w", il, s.wts, TOPK);
                     dump("moe_shared_gate", il, s.wts + TOPK, 1); }
            if (L.gate.fmt == F_F8) {
                // gate/up and down: warp-streaming kernels (orn_f8k.cuh; bit-identical to the block kernels, --f8-block)
                launch_gu_f8(L.gate, L.up, L.sh_gate, L.sh_up, s.xnf, s.ids, s.actDf, st);
                CK(cudaGetLastError());
                if (ffn_serial()) launch_dn_f8(L.down, L.sh_down, s.actDf, s.ids, s.wts, s.m, s.x, s.partA, st);
                else {
                    k_ffn_dn_f8_slots<NW_DN><<<dim3(E / 16, NSLOT), NW_DN * 32, 0, st>>>(L.down, L.sh_down, s.actDf, s.ids, s.dnS);
                    k_ffn_dn_sum<<<E / 16, 32, 0, st>>>(s.dnS, s.wts, s.m, s.x, s.partA);
                }
                CK(cudaGetLastError());
                nparts = E / 16;
                parts = s.partA;
                dump("ffn_out", il, s.m, E);
                dump("l_out", il, s.x, E);
                continue;
            }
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
            parts = s.partA;
            dump("ffn_out", il, s.m, E);
            dump("l_out", il, s.x, E);
        }
        if (!head) { k_advance<<<1, 1, 0, st>>>(s.pos, s.rpos); CK(cudaGetLastError()); return; }
        enqueue_head(parts, nparts, screen);
        k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, feed, 1);
        CK(cudaGetLastError());
    }

    // output norm (from the partials of x^2 over s.x) + head -> s.logits
    void enqueue_head(const float* parts, int nparts, bool screen = false) {
        norm(parts, nparts, m.out_norm, s.hout);
        dump("result_norm", -1, s.hout, E);
        if (screen && hs_on) hs::enqueue(hsc, m.head.p[0], s.hout, E, 1, s.logits, VOCAB, st);
        else if (m.head.fmt == F_BF16) {
            wf8::k_mv_bf16<E, NW_HEAD, 1, 1, BF_SPLIT><<<VOCAB / 16, NW_HEAD * 32, 0, st>>>(bfw(m.head), s.hout, E, s.logits, 0);
            CK(cudaGetLastError());
        } else {
            auto f = mv::FQ6K<E>::mk(m.head.p[0], m.head.p[1], m.head.p[2], m.head.p[3]);
            const int rows_per_block = HEAD_NW * mv::rpw_for(E / 32);
            k_head<mv::FQ6K<E>><<<(VOCAB + rows_per_block - 1) / rows_per_block, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits);
            CK(cudaGetLastError());
        }
    }

    // ---- chunk path (orn_prefill.cuh). Accepts 1 <= T <= PF_TMAX and pos0 + T <= max_ctx; everything it accepts must
    // go through it (its state differs legitimately from the token path's: f16 against q8_1 activations). Must not be
    // called first inside a stream capture (it allocates its scratch on the first call).
    bool prefill_handles(int pos0, int T) const { return T >= 1 && T <= pf::PF_TMAX && pos0 >= 0 && pos0 + T <= max_ctx; }
    // T tokens (device) at the current position: state as T decode steps; logits (+ pred, no advance) of the last row
    // if want_logits; pos += T. head_all: host buffer for the logits of every row ([T][VOCAB], tests).
    void prefill(const int* d_toks, int T, bool want_logits, float* head_all = nullptr) {
        pf::Ctx c{&m, gst, ast, s.pos, s.rpos, s.forced};
        if (D) pf::dbg().dump = [this](const char* n, int il, const float* d, int T_, int len) { D->put_rows(n, il, d, T_, len, st); };
        pf::run(c, d_toks, T, st);
        pf::dbg().dump = nullptr;
        const float* X = pf::buf().x;
        if (head_all) {
            for (int r = 0; r < T; ++r) {
                pf::k_last_parts<<<N_B, NT_N, 0, st>>>(X + (size_t) r * E, s.x, s.partA);
                enqueue_head(s.partA, N_B);
                CK(cudaMemcpyAsync(head_all + (size_t) r * VOCAB, s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, st));
            }
            CK(cudaStreamSynchronize(st));
        }
        if (want_logits) {
            pf::k_last_parts<<<N_B, NT_N, 0, st>>>(X + (size_t) (T - 1) * E, s.x, s.partA);
            enqueue_head(s.partA, N_B);
            k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, 0, 0);
        }
        pf::k_pos_add<<<1, 1, 0, st>>>(s.pos, s.rpos, T);
        CK(cudaGetLastError());
    }

    bool warmed = false;
    cudaGraphExec_t capture_one(int feed, bool head, bool screen = false) {
        if (!warmed) {  // one eager token first (kernel attributes, lazy module loading)
            enqueue_token(feed, head);
            CK(cudaStreamSynchronize(st));
            reset();
            warmed = true;
        }
        cudaGraph_t g;
        cudaGraphExec_t ex;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        enqueue_token(feed, head, screen);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ex, g, 0));
        size_t n = 0; CK(cudaGraphGetNodes(g, nullptr, &n));
        fprintf(stderr, "graph: %zu kernels per token%s\n", n, head ? "" : " (prompt position, no head)");
        CK(cudaGraphDestroy(g));
        return ex;
    }
    void capture(int feed) { graph = capture_one(feed, true); }
    void capture_all() {
        graph = capture_one(0, true); graph_pf = capture_one(0, false);
        if (hs_on) graph_hs = capture_one(0, true, true);
    }
    void launch(bool head) { CK(cudaGraphLaunch(head ? (head_mode && graph_hs ? graph_hs : graph) : graph_pf, st)); }
    void step(int feed) {
        if (graph && !D) CK(cudaGraphLaunch(graph, st));
        else enqueue_token(feed);
    }
};

// ------------------------------------------------------------------------------------------ CLI helpers
struct Args {
    std::map<std::string, std::string> kv;
    Args(int argc, char** argv, int from) {
        for (int i = from; i < argc; ++i) {
            std::string a = argv[i];
            const bool lng = a.rfind("--", 0) == 0, shrt = !lng && a.size() == 2 && a[0] == '-';
            if (lng || shrt) {
                const std::string k = a.substr(lng ? 2 : 1);
                // the next word is this option's value unless it is itself an option ("--x" or "-x" with a letter;
                // "-0.5" is a value). GigaChat4's parser took "-n" as the value of a preceding flag.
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

static bool g_out_q8 = true;
static int g_pf_chunk_flag = 2048;
static int g_ckpts = 4, g_ckpt_every = 1024;   // serve: --ckpts N (end-of-prompt and interval pools), --ckpt-every N
static void apply_flags(const Args& a) {
    g_out_q8 = !a.has("out-f32");                       // --out-f32: output projections from the f32 mixer output
    attn_version() = (int) a.num("att", attn_version());  // --att 1|2|3: attention kernel (attn.cuh; default 3)
    if (a.has("ffn-slots")) ffn_serial() = false;         // FP8 path: expert down slots in parallel + sum (slower, A/B)
    if (a.has("f8-block")) f8_ws() = false;               // FP8 path: block kernels instead of warp-streaming (A/B)
    g_pf_chunk_flag = a.has("token-prompt") ? 0 : (int) a.num("pf-chunk", 2048);   // gen / serve prompt path
    g_ckpts = (int) a.num("ckpts", 4);
    g_ckpt_every = (int) a.num("ckpt-every", 1024);
}

// an i32 dump: <name>.i32 (FP64 reference) or <name>.c<call>.i32 of every call concatenated (llama.cpp orndump)
static std::vector<int> read_i32_rows(const std::string& dir, const std::string& name) {
    std::vector<int> r;
    if (exists(dir + "/" + name + ".i32")) {
        auto v = read_file(dir + "/" + name + ".i32");
        r.resize(v.size() / 4); memcpy(r.data(), v.data(), v.size());
        return r;
    }
    for (int c = 0; exists(dir + "/" + name + ".c" + std::to_string(c) + ".i32"); ++c) {
        auto v = read_file(dir + "/" + name + ".c" + std::to_string(c) + ".i32");
        const size_t o = r.size(); r.resize(o + v.size() / 4); memcpy(r.data() + o, v.data(), v.size());
    }
    return r;
}

static void load_forced(Engine& e, const std::string& dir, int T) {
    std::vector<int> f((size_t) T * NL * TOPK, 0);
    for (int il = 0; il < NL; ++il) {
        auto v = read_i32_rows(dir, "topk-" + std::to_string(il));
        if (v.empty()) v = read_i32_rows(dir, "ffn_moe_topk-" + std::to_string(il));
        if (v.empty()) { fprintf(stderr, "force: no expert ids for layer %d in %s\n", il, dir.c_str()); exit(1); }
        const int Tr = (int) (v.size() / TOPK);
        if (Tr < T) { fprintf(stderr, "force: layer %d has %d rows < %d\n", il, Tr, T); exit(1); }
        for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) f[((size_t) t * NL + il) * TOPK + k] = v[(size_t) t * TOPK + k];
    }
    int* d = dalloc<int>(f.size());
    CK(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    e.s.forced = d;
    printf("forced routing: %d layers, %d positions\n", NL, T);
}

static int run_one(Engine& e, const Args& a) {
    ffn_serial() = !(a.has("ffn-slots") || getenv("ORN_FFN_SLOTS"));   // per run (the graph is recaptured below)
    f8_ws() = !(a.has("f8-block") || getenv("ORN_F8_BLOCK"));
    auto tv = read_file(a.str("tokens"));
    std::vector<int> toks(tv.size() / 4);
    memcpy(toks.data(), tv.data(), toks.size() * 4);
    int T = (int) std::min<long>(toks.size(), a.num("n", (long) toks.size()));
    const int G = (int) a.num("gen", 0);
    if (T + G > e.max_ctx) { fprintf(stderr, "tokens + gen exceed max_ctx %d\n", e.max_ctx); return 1; }
    if (a.has("force")) load_forced(e, a.str("force"), T + G);
    Dumper dmp;
    if (a.has("dump")) { dmp.dir = a.str("dump"); dmp.T = T + G; }
    const bool eager = a.has("eager") || a.has("dump");
    // the graph holds the Scr arguments (incl. the forced-ids pointer) of its capture: capture for this run
    if (e.graph) { CK(cudaGraphExecDestroy(e.graph)); e.graph = nullptr; }
    e.reset();   // the capture's warm-up token runs at the current position (forced ids exist for [0, T + G) only)
    if (!eager) e.capture(0);
    if (a.has("dump")) e.D = &dmp;
    e.reset();
    FILE* lf = a.has("logits") ? fopen(a.str("logits").c_str(), "wb") : nullptr;
    // --tail-logits F: logits of the last prompt row and of every generated step only (G + 1 rows)
    FILE* tf = a.has("tail-logits") ? fopen(a.str("tail-logits").c_str(), "wb") : nullptr;
    std::vector<float> lg(VOCAB);
    std::vector<int> preds;
    auto t0 = std::chrono::steady_clock::now();
    int next = 0;
    int t_begin = 0;
    if (a.has("prefill")) {   // the prompt through the chunk path
        std::vector<int> lens;
        { std::string v = a.str("prefill"); size_t q = 0; while (q < v.size()) { size_t e2 = v.find(',', q); if (e2 == std::string::npos) e2 = v.size(); lens.push_back(atoi(v.substr(q, e2 - q).c_str())); q = e2 + 1; } }
        int* dt = dalloc<int>(T);
        CK(cudaMemcpy(dt, toks.data(), (size_t) T * 4, cudaMemcpyHostToDevice));
        std::vector<float> all;
        std::vector<int> chunks;
        for (int p = 0, k = 0; p < T; ++k) {
            const int L = std::min(T - p, std::max(1, lens[std::min<size_t>(k, lens.size() - 1)]));
            if (!e.prefill_handles(p, L)) { fprintf(stderr, "chunk %d at %d refused\n", L, p); return 1; }
            if (lf) all.resize((size_t) L * VOCAB);
            dmp.t = p;
            e.prefill(dt + p, L, true, lf ? all.data() : nullptr);
            if (lf) fwrite(all.data(), 4, all.size(), lf);
            CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            // pred of the rows inside the chunk is not computed (only the last row's head)
            for (int r = 0; r < L - 1; ++r) preds.push_back(-1);
            preds.push_back(next);
            chunks.push_back(L);
            p += L;
        }
        printf("prompt of %d tokens in %zu chunks (first %d, last %d)\n", T, chunks.size(), chunks.front(), chunks.back());
        t_begin = T;
        if (tf) { CK(cudaMemcpy(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost)); fwrite(lg.data(), 4, VOCAB, tf); }
    }
    for (int t = t_begin; t < T + G; ++t) {
        const int tok = t < T ? toks[t] : next;
        CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
        dmp.t = t;
        e.step(0);
        CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        if (lf || (tf && t >= T - 1)) CK(cudaMemcpyAsync(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        if (lf) fwrite(lg.data(), 4, VOCAB, lf);
        if (tf && t >= T - 1) fwrite(lg.data(), 4, VOCAB, tf);
        preds.push_back(next);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (lf) fclose(lf);
    if (tf) fclose(tf);
    printf("%d tokens in %.2f s (%s)\n", T + G, dt, eager ? "eager" : "graph");
    printf("pred tail:");
    for (int t = std::max(0, T + G - 12); t < T + G; ++t) printf(" %d", preds[t]);
    printf("\n");
    if (G) { printf("greedy continuation:"); for (int t = T - 1; t < T + G - 1; ++t) printf(" %d", preds[t]); printf("\n"); }
    if (a.has("pred")) { FILE* o = fopen(a.str("pred").c_str(), "wb"); fwrite(preds.data(), 4, preds.size(), o); fclose(o); }
    if (e.D) { dmp.write(); printf("dumps in %s\n", dmp.dir.c_str()); }
    e.D = nullptr;
    if (e.s.forced) { CK(cudaFree((void*) e.s.forced)); e.s.forced = nullptr; }
    print_mem("run end");
    return 0;
}

static int cmd_run(const Args& a) {
    apply_flags(a);
    auto tv = read_file(a.str("tokens"));
    const long n = std::min<long>((long) (tv.size() / 4), a.num("n", (long) (tv.size() / 4)));
    const int ctx = (int) a.num("max-ctx", std::max<long>(4096, n + a.num("gen", 0) + 16));
    Engine e;
    e.out_q8 = g_out_q8;
    e.init(a.str("model", DEF_MODEL).c_str(), ctx);
    return run_one(e, a);
}

static int gen_with(Engine& e, const Args& a, FILE* txt);   // orn_serve.cuh
static int ckcheck_with(Engine& e, const Args& a);         // orn_check.cuh
// dequantization hash of every tensor the engine loaded (trunk + globals), sorted by name
static void deq_hashes(const Model& m, const std::string& out) {
    FILE* o = fopen(out.c_str(), "w");
    std::vector<std::pair<std::string, uint64_t>> v;
    for (auto& r : m.recs) v.push_back({r.name, deq_hash(r)});
    std::sort(v.begin(), v.end());
    for (auto& p : v) fprintf(o, "%s %016llx\n", p.first.c_str(), (unsigned long long) p.second);
    fclose(o);
    printf("deq hashes of %zu tensors -> %s\n", v.size(), out.c_str());
}
// several runs in one process (one model load): --script F, one run's options per line (# comments). A line with
// -p / --prompt-file is a generation (gen options; chat template unless --raw), a line "--deqcheck F" writes the
// dequantization hashes of the loaded tensors.
static int cmd_runs(const Args& a) {
    apply_flags(a);
    Engine e;
    e.out_q8 = g_out_q8;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", 4096));
    auto sv = read_file(a.str("script"));
    std::string text(sv.begin(), sv.end());
    size_t q = 0; int bad = 0;
    while (q < text.size()) {
        size_t e2 = text.find('\n', q); if (e2 == std::string::npos) e2 = text.size();
        const std::string line = text.substr(q, e2 - q); q = e2 + 1;
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> w; size_t i = 0;
        while (i < line.size()) {   // words; "..." is one word
            while (i < line.size() && line[i] == ' ') ++i;
            if (i >= line.size()) break;
            if (line[i] == '"') { size_t j = line.find('"', i + 1); if (j == std::string::npos) j = line.size(); w.push_back(line.substr(i + 1, j - i - 1)); i = j + 1; continue; }
            size_t j = i; while (j < line.size() && line[j] != ' ') ++j;
            w.push_back(line.substr(i, j - i)); i = j;
        }
        std::vector<char*> av; av.push_back((char*) "orn"); av.push_back((char*) "run");
        for (auto& x : w) av.push_back(&x[0]);
        Args la((int) av.size(), av.data(), 2);
        apply_flags(la);   // per-line --att / --out-f32 / --ffn-slots / ... (A/B in one model load)
        printf("== run %s\n", line.c_str()); fflush(stdout);
        if (la.has("deqcheck")) { deq_hashes(e.m, la.str("deqcheck")); continue; }
        if (la.has("ckcheck")) {
            if (e.graph) { CK(cudaGraphExecDestroy(e.graph)); e.graph = nullptr; }
            e.reset();
            if (!e.graph_pf) e.capture_all(); else e.capture(0);
            bad += ckcheck_with(e, la) != 0;
            continue;
        }
        if (la.has("p") || la.has("prompt") || la.has("prompt-file")) {
            static bool tok_ok = false;
            if (!tok_ok && !(tok_ok = ornfe::init(a.str("model", DEF_MODEL).c_str()))) { fprintf(stderr, "tokenizer\n"); return 1; }
            if (e.graph) { CK(cudaGraphExecDestroy(e.graph)); e.graph = nullptr; }
            e.reset();
            if (!e.graph_pf) e.capture_all(); else e.capture(0);
            fflush(stdout);
            bad += gen_with(e, la, stdout) != 0;
            continue;
        }
        bad += run_one(e, la) != 0;
        fflush(stdout);
    }
    return bad ? 1 : 0;
}

// chunked prefill timing: --pp "T[@D][,T@D...]": one chunk of T tokens at position D (default --depth), the position
// set without running the earlier tokens (fast depth: attention reads all D + T keys, values are zeros), or with
// --fill C the D tokens prefilled first in chunks of C (real fill); median of --reps runs. Tokens from --tokens F.i32
// (cycled) or ids 1000 + 37 i mod 200000.
static int bench_pp(Engine& e, const Args& a, int depth0) {
    const int reps = (int) a.num("reps", 3), fill = (int) a.num("fill", 0);
    std::vector<std::pair<int, int>> cases;
    { std::string v = a.str("pp"); size_t q = 0;
      while (q < v.size()) { size_t e2 = v.find(',', q); if (e2 == std::string::npos) e2 = v.size(); std::string it = v.substr(q, e2 - q); q = e2 + 1;
          const size_t at = it.find('@'); cases.push_back({atoi(it.c_str()), at == std::string::npos ? depth0 : atoi(it.c_str() + at + 1)}); } }
    std::vector<int> toks;
    if (a.has("tokens")) { auto v = read_file(a.str("tokens")); toks.resize(v.size() / 4); memcpy(toks.data(), v.data(), v.size()); }
    int N = 0; for (auto& c : cases) N = std::max(N, c.first + c.second);
    if (N > e.max_ctx) { fprintf(stderr, "bench pp: %d positions > max_ctx %d\n", N, e.max_ctx); return 1; }
    std::vector<int> ids(N);
    for (int i = 0; i < N; ++i) ids[i] = toks.empty() ? 1000 + (37 * i) % 200000 : toks[i % toks.size()];
    int* dt = dalloc<int>(N);
    CK(cudaMemcpy(dt, ids.data(), (size_t) N * 4, cudaMemcpyHostToDevice));
    auto setpos = [&](int p) { CK(cudaMemcpy(e.s.pos, &p, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(e.s.rpos, &p, 4, cudaMemcpyHostToDevice)); };
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    bool warm = false;
    for (auto& cs : cases) {
        const int T = cs.first, depth = cs.second;
        if (!warm) { e.reset(); setpos(depth); e.prefill(dt + depth, T, true); CK(cudaStreamSynchronize(e.st)); warm = true; }   // scratch, attributes
        std::vector<float> ms;
        for (int r = 0; r < reps; ++r) {
            e.reset();
            if (fill && depth) { for (int p = 0; p < depth; p += fill) e.prefill(dt + p, std::min(fill, depth - p), false); }
            else setpos(depth);
            CK(cudaStreamSynchronize(e.st));
            CK(cudaEventRecord(e0, e.st));
            e.prefill(dt + depth, T, true);
            CK(cudaEventRecord(e1, e.st));
            CK(cudaEventSynchronize(e1));
            float t; CK(cudaEventElapsedTime(&t, e0, e1)); ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        printf("pp%d @ depth %d%s: median %.1f ms = %.1f tok/s (min %.1f ms, %d runs)\n", T, depth, depth ? (fill ? " (real fill)" : " (fast depth)") : "",
               ms[reps / 2], 1000.0 * T / ms[reps / 2], ms[0], reps);
        fflush(stdout);
    }
    print_mem("bench pp");
    return 0;
}

// ---- scoring (weight-quality measurement): per scored token the log-probability of the actual next token and whether
// it is the argmax. Prompt rows go through the chunk path (chunks of <= 2,048) from a fresh context per document;
// the head is applied to the final rows with the chunk path's own arithmetic (RMSNorm x out_norm -> f16 rows ->
// tensor-core GEMM over the head's weight tiles, f32 logits), 256 rows at a time; k_score reduces each row on the GPU.
// No logits leave the device.
//   list file: one "<category> <tokens.i32>" per line (# comments); a token file longer than doc_max is cut into
//   consecutive documents of at most doc_max tokens. Output: <out>/<category>.lp (float32, log p of token t + 1 given
//   tokens 0..t of its document, in list order), <out>/<category>.hit (uint8 1 = argmax), <out>/summary.txt.
__global__ void __launch_bounds__(256) k_score(const float* __restrict__ lg, const int* __restrict__ tgt, float* lp, uint8_t* hit) {
    const float* l = lg + (size_t) blockIdx.x * VOCAB;
    __shared__ float smx[8], ssum[8]; __shared__ int sid[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float mx = -INFINITY; int id = 1 << 30;
    for (int i = threadIdx.x; i < VOCAB; i += 256) { const float v = l[i]; if (v > mx) { mx = v; id = i; } }   // first max (lowest id)
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mx, o); const int oi = __shfl_xor_sync(0xffffffffu, id, o);
        if (ov > mx || (ov == mx && oi < id)) { mx = ov; id = oi; }
    }
    if (lane == 0) { smx[warp] = mx; sid[warp] = id; }
    __syncthreads();
    mx = smx[0]; id = sid[0];
    for (int w = 1; w < 8; ++w) if (smx[w] > mx || (smx[w] == mx && sid[w] < id)) { mx = smx[w]; id = sid[w]; }
    float s = 0.f;
    for (int i = threadIdx.x; i < VOCAB; i += 256) s += expf(l[i] - mx);
    s = warp_sum(s);
    if (lane == 0) ssum[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0; for (int w = 0; w < 8; ++w) t += ssum[w];
        const int tg = tgt[blockIdx.x];
        lp[blockIdx.x] = (float) ((double) l[tg] - (double) mx - log(t));
        hit[blockIdx.x] = id == tg;
    }
}
static int score_run(Engine& e, const std::string& list, const std::string& out, int doc_max) {
    if (doc_max + 1 > e.max_ctx) { fprintf(stderr, "score: doc_max %d needs max_ctx > %d\n", doc_max, doc_max); return 1; }
    mkdir(out.c_str(), 0775);
    constexpr int R = 256;
    half* ah = dalloc<half>((size_t) R * E);
    float* lg = dalloc<float>((size_t) R * VOCAB);
    float* dlp = dalloc<float>(doc_max);
    uint8_t* dhit = dalloc<uint8_t>(doc_max);
    int* dt = dalloc<int>(doc_max);
    FILE* lf = fopen(list.c_str(), "r");
    if (!lf) { fprintf(stderr, "score: cannot read %s\n", list.c_str()); return 1; }
    struct Acc { long n = 0, hits = 0; double nll = 0; int docs = 0; };
    std::map<std::string, Acc> acc;
    std::vector<std::string> order;
    std::map<std::string, std::pair<FILE*, FILE*>> outs;
    char line[4096];
    const auto t0 = std::chrono::steady_clock::now();
    while (fgets(line, sizeof line, lf)) {
        char cat[256], path[3800];
        if (line[0] == '#' || sscanf(line, "%255s %3799s", cat, path) != 2) continue;
        auto tv = read_file(path);
        const long n = (long) (tv.size() / 4);
        std::vector<int> toks(n); memcpy(toks.data(), tv.data(), n * 4);
        if (!outs.count(cat)) {
            order.push_back(cat);
            outs[cat] = {fopen((out + "/" + cat + ".lp").c_str(), "wb"), fopen((out + "/" + cat + ".hit").c_str(), "wb")};
        }
        Acc& A = acc[cat];
        for (long d0 = 0; d0 < n; d0 += doc_max) {
            const int L = (int) std::min<long>(doc_max, n - d0);
            if (L < 2) continue;
            CK(cudaMemcpy(dt, toks.data() + d0, (size_t) L * 4, cudaMemcpyHostToDevice));
            e.reset();
            for (int p = 0; p < L; p += pf::PF_TMAX) {
                const int T = std::min(pf::PF_TMAX, L - p);
                e.prefill(dt + p, T, false);
                const float* X = pf::buf().x;
                const int ns = std::min(T, L - 1 - p);   // rows with a next token in the document
                for (int r0 = 0; r0 < ns; r0 += R) {
                    const int nr = std::min(R, ns - r0);
                    pf::k_norm_rows<<<nr, pf::RT, 0, e.st>>>(X + (size_t) r0 * E, e.m.out_norm, ah);
                    pfg::dense(e.m.head, E, ah, E, nr, lg, VOCAB, e.st);
                    k_score<<<nr, 256, 0, e.st>>>(lg, dt + p + r0 + 1, dlp + p + r0, dhit + p + r0);
                    CK(cudaGetLastError());
                }
            }
            std::vector<float> hl(L - 1); std::vector<uint8_t> hh(L - 1);
            CK(cudaStreamSynchronize(e.st));
            CK(cudaMemcpy(hl.data(), dlp, (size_t) (L - 1) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hh.data(), dhit, (size_t) (L - 1), cudaMemcpyDeviceToHost));
            fwrite(hl.data(), 4, L - 1, outs[cat].first); fwrite(hh.data(), 1, L - 1, outs[cat].second);
            for (int i = 0; i < L - 1; ++i) { A.nll -= hl[i]; A.hits += hh[i]; }
            A.n += L - 1; A.docs++;
        }
    }
    fclose(lf);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    FILE* sf = fopen((out + "/summary.txt").c_str(), "w");
    Acc all;
    for (auto& c : order) {
        fclose(outs[c].first); fclose(outs[c].second);
        const Acc& A = acc[c];
        all.n += A.n; all.hits += A.hits; all.nll += A.nll; all.docs += A.docs;
        for (FILE* f : {stdout, sf})
            fprintf(f, "score %-10s docs %3d tokens %7ld  NLL %.5f  PPL %.4f  top-1 %.4f\n", c.c_str(), A.docs, A.n, A.nll / A.n, exp(A.nll / A.n),
                    (double) A.hits / A.n);
    }
    for (FILE* f : {stdout, sf})
        fprintf(f, "score %-10s docs %3d tokens %7ld  NLL %.5f  PPL %.4f  top-1 %.4f  (%.1f s)\n", "all", all.docs, all.n, all.nll / all.n,
                exp(all.nll / all.n), (double) all.hits / all.n, secs);
    fclose(sf);
    CK(cudaFree(ah)); CK(cudaFree(lg)); CK(cudaFree(dlp)); CK(cudaFree(dhit)); CK(cudaFree(dt));
    return 0;
}
// orn score --list FILE --out DIR [--doc-max 8192] [--model M]
static int cmd_score(const Args& a) {
    apply_flags(a);
    const int dmax = (int) a.num("doc-max", 8192);
    Engine e;
    e.out_q8 = g_out_q8;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", dmax + 16));
    e.reset();
    const int rc = score_run(e, a.str("list"), a.str("out"), dmax);
    print_mem("score");
    return rc;
}

// decode timing: --depth D fills the state with D tokens first (graph, feed), then times --tg N graph launches
static int cmd_bench(const Args& a) {
    apply_flags(a);
    const int N = (int) a.num("tg", 128);
    const int depth = (int) a.num("depth", 0);
    // --both-att times a second N tokens on the same state: the cache must hold depth + 2N positions (it held only
    // depth + N + 16, and the second measurement wrote K/V rows past the end of the cache: the illegal-address crash)
    const int runs = 1 + a.has("both-att") + a.has("ab-ffn") + 2 * a.has("ab-f8");   // timed runs of N tokens on one state
    const int need = depth + std::max(a.has("pp") ? 2048 : 0, N * runs) + 16;   // --pp: give --max-ctx for deep cases
    const int ctx = (int) a.num("max-ctx", std::max(4096, need));
    if (ctx < need) { fprintf(stderr, "bench: --max-ctx %d < %d positions needed\n", ctx, need); return 1; }
    Engine e;
    e.out_q8 = g_out_q8;
    e.init(a.str("model", DEF_MODEL).c_str(), ctx);
    e.reset();
    e.capture(1);
    if (a.has("pp") && !a.has("tg")) return bench_pp(e, a, depth);   // --tg N --pp L: decode first, then the chunk cases
    int tok = (int) a.num("tok", 198);
    CK(cudaMemcpy(e.s.tok, &tok, 4, cudaMemcpyHostToDevice));
    for (int i = 0; i < 4; ++i) CK(cudaGraphLaunch(e.graph, e.st));  // warm-up (positions 0..3)
    CK(cudaStreamSynchronize(e.st));
    e.reset();
    CK(cudaMemcpy(e.s.tok, &tok, 4, cudaMemcpyHostToDevice));
    if (a.has("fast-depth")) {
        // timing only: the position jumps to depth without running the tokens (KV rows zero / stale). Every kernel
        // does the same work as after a real prompt of that length (attention reads all depth + 1 rows; the GDN state
        // has a fixed size), so the time per token is the same; the numbers it decodes are meaningless.
        CK(cudaMemcpy(e.s.pos, &depth, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.s.rpos, &depth, 4, cudaMemcpyHostToDevice));
    } else {
        for (int i = 0; i < depth; ++i) CK(cudaGraphLaunch(e.graph, e.st));
    }
    CK(cudaStreamSynchronize(e.st));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, e.st));
    for (int i = 0; i < N; ++i) CK(cudaGraphLaunch(e.graph, e.st));
    CK(cudaEventRecord(e1, e.st));
    CK(cudaEventSynchronize(e1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    const char* fd = a.has("fast-depth") ? ", fast depth" : "";
    printf("tg%d @ depth %d (att v%d%s%s%s): %.3f ms/token, %.2f tok/s\n", N, depth, attn_version(), fd, ffn_serial() ? ", ffn serial" : "",
           f8_ws() ? "" : ", FP8 block kernels", ms / N, 1000.f * N / ms);
    if (a.has("both-att")) {   // the other attention kernel on the same state (graph recaptured; depth grows by N)
        attn_version() = attn_version() == 1 ? 2 : 1;
        CK(cudaGraphExecDestroy(e.graph));
        e.capture(1);
        CK(cudaEventRecord(e0, e.st));
        for (int i = 0; i < N; ++i) CK(cudaGraphLaunch(e.graph, e.st));
        CK(cudaEventRecord(e1, e.st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("tg%d @ depth %d (att v%d%s): %.3f ms/token, %.2f tok/s\n", N, depth + N, attn_version(), fd, ms / N, 1000.f * N / ms);
    }
    if (a.has("ab-f8")) {   // the other FP8 kernel set (orn_f8k.cuh f8_ws: warp-streaming / block), graph recaptured
        f8_ws() = !f8_ws();
        CK(cudaGraphExecDestroy(e.graph));
        e.capture(1);
        CK(cudaEventRecord(e0, e.st));
        for (int i = 0; i < N; ++i) CK(cudaGraphLaunch(e.graph, e.st));
        CK(cudaEventRecord(e1, e.st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("tg%d (FP8 kernels %s): %.3f ms/token, %.2f tok/s\n", N, f8_ws() ? "warp-streaming" : "block", ms / N, 1000.f * N / ms);
        f8_ws() = !f8_ws();
        CK(cudaGraphExecDestroy(e.graph));
        e.capture(1);
        CK(cudaEventRecord(e0, e.st));
        for (int i = 0; i < N; ++i) CK(cudaGraphLaunch(e.graph, e.st));
        CK(cudaEventRecord(e1, e.st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("tg%d (FP8 kernels %s, again): %.3f ms/token, %.2f tok/s\n", N, f8_ws() ? "warp-streaming" : "block", ms / N, 1000.f * N / ms);
    }
    if (a.has("ab-ffn")) {   // the other FFN-down variant (orn_f8k.cuh ffn_serial), graph recaptured
        ffn_serial() = !ffn_serial();
        CK(cudaGraphExecDestroy(e.graph));
        e.capture(1);
        CK(cudaEventRecord(e0, e.st));
        for (int i = 0; i < N; ++i) CK(cudaGraphLaunch(e.graph, e.st));
        CK(cudaEventRecord(e1, e.st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("tg%d (ffn %s): %.3f ms/token, %.2f tok/s\n", N, ffn_serial() ? "serial" : "slots", ms / N, 1000.f * N / ms);
        ffn_serial() = !ffn_serial();
    }
    print_mem("bench tg");
    int rc = a.has("pp") ? bench_pp(e, a, 0) : 0;
    // --score LIST --score-out DIR: the scoring run on the same load (after the timings)
    if (!rc && a.has("score")) rc = score_run(e, a.str("score"), a.str("score-out"), (int) a.num("doc-max", 8192));
    return rc;
}

static int cmd_deqcheck(const Args& a) {
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, ALL_LAYERS, true);
    FILE* o = fopen(a.str("out", "/dev/stdout").c_str(), "w");
    std::vector<std::pair<std::string, uint64_t>> v;
    for (auto& r : m.recs) v.push_back({r.name, deq_hash(r)});
    std::sort(v.begin(), v.end());
    for (auto& p : v) fprintf(o, "%s %016llx\n", p.first.c_str(), (unsigned long long) p.second);
    fclose(o);
    printf("arena %.3f GiB for %.3f GiB of file tensors (%zu tensors)\n", m.arena_bytes / 1073741824.0, m.file_tensor_bytes / 1073741824.0, m.recs.size());
    return 0;
}

// bytes the decode kernels read per token, from the GGUF directory and the storage rules of the loader
// (router F32 -> BF16; experts 8 of 256 plus the shared one; one embedding row; MTP block not read)
static int cmd_bytes(const Args& a) {
    gguf::File g(a.str("model", DEF_MODEL).c_str());
    std::map<std::string, double> cls;
    double tot = 0, tot_file_rule = 0;
    for (auto& kv : g.tensors) {
        const auto& t = kv.second;
        const std::string& n = kv.first;
        if (n.rfind("blk.40.", 0) == 0) continue;
        long rows = 1; for (size_t d = 1; d < t.ne.size(); ++d) rows *= (long) t.ne[d];
        double b = (double) t.bytes, bf = b;
        auto has = [&](const char* s) { return n.find(s) != std::string::npos; };
        if (has("ffn_gate_inp.weight") && t.type == gguf::F32) b /= 2;  // router stored as BF16
        std::string c;
        if (has("_exps.")) { b = b * TOPK / NEXP; bf = bf * TOPK / NEXP; c = has("down") ? "experts down" : "experts gate+up"; }
        else if (has("shexp")) c = "shared expert (+ gate vector)";
        else if (n == "token_embd.weight") { b = bf = (double) t.bytes / rows; c = "embedding row"; }
        else if (n == "output.weight") c = "head";
        else if (has("_norm.weight") || n == "output_norm.weight") c = has("ssm_norm") ? "GDN small (alpha/beta/conv/dt/a/norm)" : "norms";
        else if (has("ffn_gate_inp")) c = "router";
        else if (has("attn_q.") || has("attn_k.") || has("attn_v.") || has("attn_output")) c = "attention projections";
        else if (has("attn_qkv") || has("attn_gate") || has("ssm_out")) c = "GDN projections (qkv, z, out)";
        else if (has("ssm_")) c = "GDN small (alpha/beta/conv/dt/a/norm)";
        else c = "other: " + n;
        cls[c] += b; tot += b; tot_file_rule += bf;
    }
    for (auto& kv : cls) printf("%-40s %9.1f MB\n", kv.first.c_str(), kv.second / 1e6);
    printf("%-40s %9.1f MB   (with the router as F32 as in the file: %.1f MB)\n", "total", tot / 1e6, tot_file_rule / 1e6);
    printf("state per token (GDN S read+write, conv ring): %.1f MB; KV per cached position: %d B\n",
           (2.0 * GDN_S_BYTES * 30 + 4.0 * GDN_QKV * 4 * 30) / 1e6, 10 * ATT_KV * ATT_D * 2 * 2);
    return 0;
}

}  // namespace orn

#include "orn_serve.cuh"
#include "orn_check.cuh"
#include "orn_mtp.cuh"
#include "orn_vr.cuh"
#include "orn_vws.cuh"
#include "orn_vr8.cuh"
#include "orn_spec.cuh"

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: orn {run|bench|gen|serve|tok|deqcheck|bytes} [options]  (see orn.cu); orn MODEL.gguf serve [--ctx N]\n");
        return 1;
    }
    std::string c = argv[1];
    if (argc >= 3 && std::string(argv[2]) == "serve" && c.size() > 5 && c.substr(c.size() - 5) == ".gguf") {
        orn::Args a(argc, argv, 3);
        return orn::cmd_serve(c, a);  // engine command line of the HTTP server: orn MODEL serve [args]
    }
    orn::Args a(argc, argv, 2);
    { int rc = 0; if (orn::spec_cmd(c, a, &rc)) return rc; }
    if (c == "hscheck") return orn::cmd_hscheck(a);
    if (c == "gen") return orn::cmd_gen(a);
    if (c == "tok") return orn::cmd_tok(a);
    if (c == "serve") return orn::cmd_serve(a.str("model", orn::DEF_MODEL), a);
    if (c == "run") return orn::cmd_run(a);
    if (c == "runs") return orn::cmd_runs(a);
    if (c == "ckcheck") return orn::cmd_ckcheck(a);
    if (c == "bench") return orn::cmd_bench(a);
    if (c == "score") return orn::cmd_score(a);
    if (c == "deqcheck") return orn::cmd_deqcheck(a);
    if (c == "bytes") return orn::cmd_bytes(a);
    fprintf(stderr, "unknown command %s\n", c.c_str());
    return 1;
}
