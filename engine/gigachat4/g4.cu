// g4.cu — GigaChat4-37B-A4B decode driver (standalone program until the shared core lands).
//
//   g4 run   --tokens f.i32 [--n N] [--gen K] [--dump DIR] [--force DIR] [--ref DIR] [--logits F] [--eager]
//            [--max-ctx C] [--model M]
//   g4 bench --tg N [--ref DIR] [--model M]
//   g4 gen -p "text" [--think] [--system S] [--raw] [-n N] [--temp T --top-k K --top-p P --min-p M --seed S] [--ctx C]
//   g4 serve [--model M] [--ctx C]   or   g4 MODEL.gguf serve [--ctx C]     JSON-lines protocol (g4_serve.cuh)
//   g4 deqcheck --out F [--model M]           hash of every tensor dequantized from the arena
//   g4 pfcheck / ckcheck                      prompt-path and checkpoint checks (g4_check.cuh)
// Prompt options (gen, serve, checks): --pf token|chunk|shallow (default chunk), --ckpts N (4), --ckpt-every N (1024)
//   g4 bytes [--model M]                      bytes read per decoded token, by class
//
// --ref DIR: reference dumps whose lin_gated-<il> / mla_gated-<il> ([T][4096] f64) the attention stubs inject.
// --force DIR: expert ids per layer (topk-<il>.i32 or ffn_moe_topk-<il>.c0.i32, [T][8]) and, for the real MLA
//              block, selections (sel-<il>.i32, [T][K], absolute positions, -1 padded).
#include "g4_kernels.cuh"
#include "g4_fx.cuh"
#include "stub_attn.cuh"
#ifdef G4_GDN_REAL
#include "gdn.cuh"
#endif
#ifdef G4_MLA_REAL
#include "mla.cuh"
#endif
#include "../gguf.h"

namespace g4 { using namespace dec; }   // after the attention headers (see g4_kernels.cuh)

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace g4 {

static const char* DEF_MODEL = "/data/models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf";

template <int K, class Fn>
void with_fmt(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q4_K) fn(mv::FQ4K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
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

// eager-mode dumps: per name a [T][n] host buffer, written at the end as <name>.f32 / .i32
struct Dumper {
    std::string dir; int T = 0, t = 0;
    std::set<std::string> only;   // --dump-names: dump only these names (empty = all)
    bool skip(const char* name) const { return !only.empty() && !only.count(name); }
    std::map<std::string, std::pair<int, std::vector<float>>> f;
    std::map<std::string, std::pair<int, std::vector<int>>> i;
    static std::string key(const char* name, int il) { return il < 0 ? std::string(name) : std::string(name) + "-" + std::to_string(il); }
    void put(const char* name, int il, const float* d, int n, cudaStream_t s) {
        if (skip(name)) return;
        auto& e = f[key(name, il)];
        if (e.second.empty()) { e.first = n; e.second.assign((size_t) T * n, 0.f); }
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(e.second.data() + (size_t) t * n, d, n * 4, cudaMemcpyDeviceToHost));
    }
    void puti(const char* name, int il, const int* d, int n, cudaStream_t s) {
        if (skip(name)) return;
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

#ifdef G4_MLA_REAL
__global__ void k_sel_pick(const int* all, const int* pos, int T, int* out) {
    const int p = *pos;
    const int* r = all + (size_t) (p < T ? p : T - 1) * IDX_TOPK;
    for (int i = threadIdx.x; i < IDX_TOPK; i += blockDim.x) out[i] = r[i];
}
#endif

__global__ void k_advance(int* pos) { *pos += 1; }

struct Engine {
    Model m;
    Scr s{};
    float* ypost = nullptr;   // f32 of a post-norm output (dumps only)
    cudaStream_t st{};
    GdnState gst[NL + 1];
    MlaState mst[NL + 1];
    void *gdn_scr = nullptr, *mla_scr = nullptr;
    int* sel_fixed[NL + 1] = {};   // forced selection of the current token ([2048]) per MLA layer
    int* sel_all[NL + 1] = {};     // forced selections by position [T][2048]
    int* sel_out[NL + 1] = {};
    int sel_T = 0;
    int max_ctx = 4096;
    Dumper* D = nullptr;
    bool out_q8 = false;                 // attention output projections from the q8_1 block output (--out q8)
    int out_rows = 64;                   // f32-input output projection: rows per block (16 / 32 / 64; 8 = the first kernel)
    bool out_x16 = true;                 // f32 block output rounded to int16 per 16 values, dp2a (default; --out f32 / q8)
    cudaGraphExec_t graph = nullptr;     // full token (logits + argmax), feed = 0
    cudaGraphExec_t graph_pf = nullptr;  // prompt position without the head (pos += 1 only)

    void init(const char* path, int max_ctx_);
    void init_impl(const char* path, int max_ctx_) {
        max_ctx = max_ctx_;
        const uint64_t mask = load_mask ? load_mask : mtp ? ALL_LAYERS : TRUNK_LAYERS;   // MTP block: g4_spec.cuh
        load_model(path, m, mask, true);
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        s.pos = dalloc<int>(1); s.tok = dalloc<int>(1); s.pred = dalloc<int>(1);
        s.x = dalloc<float>(E);
        s.partA = dalloc<float>(MAX_PARTS * NP); s.partB = dalloc<float>(MAX_PARTS * NP);
        s.actE = dalloc<int8_t>(ACT_E); s.xnf = dalloc<float>(E);
        s.proj = dalloc<float>(GDN_PROJ);
        s.actV = dalloc<int8_t>(ACT_V); s.vf = dalloc<float>(GDN_VD);
        s.m = dalloc<float>(E);
        s.probs = dalloc<float>(NEXP); s.logit_r = dalloc<float>(NEXP);
        s.ids = dalloc<int>(TOPK); s.wts = dalloc<float>(TOPK); s.ticket = dalloc<int>(4);
        s.actD = dalloc<int8_t>(std::max(NSLOT * ACT_D, ACT_D0));
        s.actDf = dalloc<float>(std::max(NSLOT * FF, FF0));
        s.dnS = dalloc<float>(NSLOT * E);
        s.hout = dalloc<float>(E); s.logits = dalloc<float>(VOCAB);
        s.bmax = dalloc<float>(AM_BLOCKS); s.bidx = dalloc<int>(AM_BLOCKS);
        ypost = dalloc<float>(E);
        size_t state = 0;
        for (int il = 0; il <= NL; ++il) {
            if (!((mask >> il) & 1)) continue;
            if (!m.L[il].mla) {
                gst[il].S = dalloc<float>(GDN_S_BYTES / 4); gst[il].conv = dalloc<float>(GDN_CONV_BYTES / 4);
                state += GDN_S_BYTES + GDN_CONV_BYTES;
            } else {
                mst[il].kv = dalloc<half>((size_t) max_ctx * MLA_KV); mst[il].ik = dalloc<half>((size_t) max_ctx * IDX_D);
                mst[il].max_ctx = max_ctx;
                sel_fixed[il] = dalloc<int>(IDX_TOPK); sel_out[il] = dalloc<int>(IDX_TOPK);
                state += (size_t) max_ctx * (MLA_KV + IDX_D) * 2;
            }
        }
#ifdef G4_GDN_REAL
        if (gdn_scratch_bytes()) gdn_scr = dalloc<uint8_t>(gdn_scratch_bytes());
#endif
#ifdef G4_MLA_REAL
        if (mla_scratch_bytes(max_ctx)) mla_scr = dalloc<uint8_t>(mla_scratch_bytes(max_ctx));
#endif
        printf("state: %.1f MB (max_ctx %d)\n", state / 1e6, max_ctx);
        // dalloc's cudaMemset runs on the legacy stream, which does not order with the engine's non-blocking stream:
        // the zeroed counters / states must be in place before the first kernel on st
        CK(cudaDeviceSynchronize());
        check_formats(mask);
    }
    bool mtp = false;          // --mtp / --spec: also load the MTP block (blk.32; caches in mst[32]); g4_spec.cuh
    uint64_t load_mask = 0;    // != 0: load only these layers (+ globals): one-layer checks of the MTP block
    // native FP8 file: FP8 (128 x 128 blocks) + BF16 weights, F32 activations between kernels (g4_fx.cuh)
    bool fx = false;
    bool fxq8 = false;   // fx with Q8_0 in place of FP8 (llama.cpp's FP8-source Q8_0 file)
    void check_formats(uint64_t mask = TRUNK_LAYERS) {
        auto need = [](bool ok, const char* what) { if (!ok) { fprintf(stderr, "unexpected format: %s\n", what); exit(1); } };
        fx = m.head.fmt == F_BF16;
        if (fx) {
            need(m.tok_embd.fmt == F_BF16, "token_embd BF16");
            const int qf = m.L[mask & 1 ? 0 : MTP_LAYER].out.fmt;   // F_F8 (native file) or F_Q8_0 (llama.cpp's requantized file)
            need(qf == F_F8 || qf == F_Q8_0, "ssm_out F8_E4M3 or Q8_0");
            fxq8 = qf == F_Q8_0;
            for (int il = 0; il < NL; ++il) {
                if (!((mask >> il) & 1)) continue;
                const Layer& L = m.L[il];
                need(L.out.fmt == qf, "ssm_out / attn_output: one quantized format");
                for (int k = 0; k < L.nproj; ++k) need(L.proj[k].w.fmt == qf || L.proj[k].w.fmt == F_BF16, "projection F8 / Q8_0 / BF16");
                if (L.dense) need(L.gate.fmt == F_BF16 && L.up.fmt == F_BF16 && L.down.fmt == F_BF16, "dense FFN BF16");
                else need(L.gate.fmt == qf && L.up.fmt == qf && L.down.fmt == qf && L.sh_gate.fmt == F_BF16 && L.sh_up.fmt == F_BF16 &&
                          L.sh_down.fmt == F_BF16, "experts F8 / Q8_0, shared expert BF16");
                if (L.mla) need(L.mla_w.qb_cat.fmt == qf && L.mla_w.k_b.fmt == qf && L.mla_w.v_b.fmt == qf, "MLA q_b / k_b / v_b");
            }
            if (fxq8) { printf("weights: Q8_0 + BF16, f32 activations\n"); return; }
            printf("weights: FP8 E4M3 (128 x 128 blocks) + BF16, f32 activations\n");
            return;
        }
        need(m.head.fmt == F_Q6_K, "head Q6_K");
        need(m.tok_embd.fmt == F_Q4_K, "token_embd Q4_K");
        for (int il = 0; il < NL; ++il) {
            if (!((mask >> il) & 1)) continue;
            const Layer& L = m.L[il];
            need(L.out.fmt == F_Q4_K, "ssm_out / attn_output Q4_K");
            need(L.gate.fmt == F_Q4_K && L.up.fmt == F_Q4_K, "gate/up Q4_K");
            if (!L.dense) need(L.sh_gate.fmt == F_Q4_K && L.sh_up.fmt == F_Q4_K && L.sh_down.fmt == L.down.fmt, "shared expert formats");
        }
    }
    void reset() {
        for (int il = 0; il < NL; ++il) {
            if (gst[il].S) { CK(cudaMemsetAsync(gst[il].S, 0, GDN_S_BYTES, st)); CK(cudaMemsetAsync(gst[il].conv, 0, GDN_CONV_BYTES, st)); }
            if (mst[il].kv) { CK(cudaMemsetAsync(mst[il].kv, 0, (size_t) max_ctx * MLA_KV * 2, st)); CK(cudaMemsetAsync(mst[il].ik, 0, (size_t) max_ctx * IDX_D * 2, st)); }
        }
        CK(cudaMemsetAsync(s.pos, 0, 4, st));
        CK(cudaStreamSynchronize(st));
    }

    void dump(const char* n, int il, const float* d, int len) { if (D) D->put(n, il, d, len, st); }

    void post(const float* src, const float* parts, int nparts, const GNW& g, const GNW& next) {
        GnFin a{}; a.src = src; a.parts = parts; a.nparts = nparts; a.g = g;
        a.x = s.x; a.next = next; a.parts_out = s.partA; a.yout = D ? ypost : nullptr;
        k_gn_fin<true><<<GN_B, GN_T, 0, st>>>(a);
        CK(cudaGetLastError());
    }
    void pre(const GNW& g, float* yf) {
        GnFin a{}; a.src = s.x; a.parts = s.partA; a.nparts = GN_B; a.g = g; a.act = s.actE; a.yf = yf;
        k_gn_fin<false><<<GN_B, GN_T, 0, st>>>(a);
        CK(cudaGetLastError());
    }

    // one token: s.tok at s.pos -> s.logits, s.pred; pos += 1 (feed: tok = pred)
    void enqueue_token(int feed, bool head = true) {
        if (fx) k_embed_bf<<<GN_B, GN_T, 0, st>>>(s, (const uint16_t*) m.tok_embd.p[0], m.L[0].attn_norm);
        else k_embed<<<GN_B, GN_T, 0, st>>>(s, m.tok_embd, m.L[0].attn_norm);
        CK(cudaGetLastError());
        dump("embd", -1, s.x, E);
        for (int il = 0; il < NL; ++il) {
            const Layer& L = m.L[il];
            pre(L.attn_norm, s.xnf);
            dump("attn_norm", il, s.xnf, E);
            // concatenated projection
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
            dump("proj", il, s.proj, L.proj_rows);
            // attention block
            if (!L.mla) {
#ifdef G4_GDN_REAL
                GdnIO io; io.pos = s.pos; io.proj = s.proj; io.out_q8 = s.actV; io.out_f32 = s.vf; io.scratch = gdn_scr; io.layer = il;
                gdn_enqueue(L.gdn, gst[il], io, st);
#else
                stub_enqueue(il, s.pos, s.actV, s.vf, st);
#endif
            } else {
#ifdef G4_MLA_REAL
                if (sel_all[il]) k_sel_pick<<<1, 256, 0, st>>>(sel_all[il], s.pos, sel_T, sel_fixed[il]);
                MlaIO io; io.pos = s.pos; io.proj = s.proj; io.out_q8 = s.actV; io.out_f32 = s.vf;
                io.force_sel = sel_all[il] ? sel_fixed[il] : nullptr; io.sel_out = D ? sel_out[il] : nullptr; io.scratch = mla_scr; io.layer = il;
                mla_enqueue(L.mla_w, mst[il], io, st);
#else
                stub_enqueue(il, s.pos, s.actV, s.vf, st);
#endif
            }
            dump("attn_block", il, s.vf, GDN_VD);
#ifdef G4_MLA_REAL
            if (D && L.mla) D->puti("sel", il, sel_out[il], IDX_TOPK, st);
#endif
            // output projection + partials of post_attention_norm; q8_1 / dp4a by default, --out-f32: f32 activation
            int out_parts = E / 8;
            if (fx) {
                out_parts = E / 16;
                k_out_f8<<<out_parts, OUT_NW_F * 32, 0, st>>>(L.out, s.vf, s.m, L.post_attn_norm, s.partB);
            } else if (out_q8) {
                auto f = mv::FQ4K<GDN_VD>::mk(L.out.p[0], L.out.p[1], 0, 0);
                k_mv_part<mv::FQ4K<GDN_VD>, GDN_VD, 8><<<E / 8, 256, 0, st>>>(f, s.actV, s.m, L.post_attn_norm, s.partB);
            } else if (out_rows == 8) {   // first f32 kernel (x staged in shared memory per 8 rows)
                k_mv_part_q4kf<GDN_VD, 8><<<E / 8, 256, 0, st>>>(L.out, s.vf, s.m, L.post_attn_norm, s.partB);
            } else {
                out_parts = E / out_rows;
                auto go = [&](auto kern) { kern<<<out_parts, 256, 0, st>>>(L.out, s.vf, s.m, L.post_attn_norm, s.partB); };
                if (out_x16) {
                    if (out_rows == 16) go(k_mv_part_q4kf2<GDN_VD, 16, 1>);
                    else if (out_rows == 64) go(k_mv_part_q4kf2<GDN_VD, 64, 1>);
                    else go(k_mv_part_q4kf2<GDN_VD, 32, 1>);
                } else {
                    if (out_rows == 16) go(k_mv_part_q4kf2<GDN_VD, 16, 0>);
                    else if (out_rows == 64) go(k_mv_part_q4kf2<GDN_VD, 64, 0>);
                    else go(k_mv_part_q4kf2<GDN_VD, 32, 0>);
                }
            }
            CK(cudaGetLastError());
            dump("attn_out", il, s.m, E);
            post(s.m, s.partB, out_parts, L.post_attn_norm, L.ffn_norm);
            dump("attn_post_norm", il, ypost, E);
            dump("attn_residual", il, s.x, E);
            pre(L.ffn_norm, s.xnf);
            dump("ffn_norm", il, s.xnf, E);
            int nparts = 0;
            if (fx && L.dense) {
                k_ffn_gu_fx<FF0><<<dim3(FF0 / 16, 1), GU_NW_F * 32, 0, st>>>(L.gate, L.up, L.gate, L.up, s.xnf, nullptr, s.actDf);
                CK(cudaGetLastError());
                nparts = E / 16;
                k_ffn_dn_fx<FF0, DD_NW_F, 1><<<nparts, DD_NW_F * 32, 0, st>>>(L.down, L.down, s.actDf, nullptr, nullptr, s.m, L.post_ffw_norm, s.partB);
            } else if (fx) {
                k_router<<<RT_BLOCKS, RT_NW * 32, 0, st>>>(s, L.router, L.exp_b, il);
                CK(cudaGetLastError());
                if (D) { dump("router_logits", il, s.logit_r, NEXP); D->puti("topk", il, s.ids, TOPK, st); dump("topk_w", il, s.wts, TOPK); }
                nparts = E / 16;
                if (ffn_moe_split(L)) {   // same values as the kernels below, bit for bit (fxbench); faster
                    if (L.gate.fmt == F_F8) k_ffn_gu_moe<F_F8><<<dim3(FF / 16, NSLOT), GU_NW_F * 32, 0, st>>>(L.gate, L.up, L.sh_gate, L.sh_up, s.xnf, s.ids, s.actDf);
                    else k_ffn_gu_moe<F_Q8_0><<<dim3(FF / 16, NSLOT), GU_NW_F * 32, 0, st>>>(L.gate, L.up, L.sh_gate, L.sh_up, s.xnf, s.ids, s.actDf);
                    CK(cudaGetLastError());
                    if (L.down.fmt == F_F8) k_ffn_dn_slots<F_F8><<<dim3(E / 16, NSLOT), DN_NW_F * 32, 0, st>>>(L.down, L.sh_down, s.actDf, s.ids, s.dnS);
                    else k_ffn_dn_slots<F_Q8_0><<<dim3(E / 16, NSLOT), DN_NW_F * 32, 0, st>>>(L.down, L.sh_down, s.actDf, s.ids, s.dnS);
                    CK(cudaGetLastError());
                    k_ffn_dn_sum<<<nparts, 32, 0, st>>>(s.dnS, s.wts, s.m, L.post_ffw_norm, s.partB);
                } else {
                    k_ffn_gu_fx<FF><<<dim3(FF / 16, NSLOT), GU_NW_F * 32, 0, st>>>(L.gate, L.up, L.sh_gate, L.sh_up, s.xnf, s.ids, s.actDf);
                    CK(cudaGetLastError());
                    k_ffn_dn_fx<FF, DN_NW_F, NSLOT><<<nparts, DN_NW_F * 32, 0, st>>>(L.down, L.sh_down, s.actDf, s.ids, s.wts, s.m, L.post_ffw_norm, s.partB);
                }
            } else if (L.dense) {
                auto g = mv::FQ4K<E>::mk(L.gate.p[0], L.gate.p[1], 0, 0), u = mv::FQ4K<E>::mk(L.up.p[0], L.up.p[1], 0, 0);
                k_ffn_gu<mv::FQ4K<E>, FF0><<<dim3(FF0 / 32, 1), GU_NW * 32, 0, st>>>(g, u, g, u, s.actE, nullptr, s.actD);
                CK(cudaGetLastError());
                with_fmt<FF0>(L.down, [&](auto d) {
                    using F = decltype(d);
                    constexpr int RPW = mv::rpw_for(F::CPR);
                    nparts = E / (8 * RPW);
                    k_ffn_dn<F, FF0, 1, 8><<<nparts, 256, 0, st>>>(d, d, s.actD, nullptr, nullptr, s.m, L.post_ffw_norm, s.partB);
                });
            } else {
                k_router<<<RT_BLOCKS, RT_NW * 32, 0, st>>>(s, L.router, L.exp_b, il);
                CK(cudaGetLastError());
                if (D) { dump("router_logits", il, s.logit_r, NEXP); D->puti("topk", il, s.ids, TOPK, st); dump("topk_w", il, s.wts, TOPK); }
                auto g = mv::FQ4K<E>::mk(L.gate.p[0], L.gate.p[1], 0, 0), u = mv::FQ4K<E>::mk(L.up.p[0], L.up.p[1], 0, 0);
                auto gs = mv::FQ4K<E>::mk(L.sh_gate.p[0], L.sh_gate.p[1], 0, 0), us = mv::FQ4K<E>::mk(L.sh_up.p[0], L.sh_up.p[1], 0, 0);
                k_ffn_gu<mv::FQ4K<E>, FF><<<dim3(FF / 32, NSLOT), GU_NW * 32, 0, st>>>(g, u, gs, us, s.actE, s.ids, s.actD);
                CK(cudaGetLastError());
                const WQ& ds = L.sh_down;
                with_fmt<FF>(L.down, [&](auto d) {
                    using F = decltype(d);
                    constexpr int RPW = mv::rpw_for(F::CPR);
                    nparts = E / (8 * RPW);
                    const F dsh = F::mk(ds.p[0], ds.p[1], ds.p[2], ds.p[3]);
                    k_ffn_dn<F, FF, NSLOT, 8><<<nparts, 256, 0, st>>>(d, dsh, s.actD, s.ids, s.wts, s.m, L.post_ffw_norm, s.partB);
                });
            }
            CK(cudaGetLastError());
            dump("ffn_out", il, s.m, E);
            post(s.m, s.partB, nparts, L.post_ffw_norm, il + 1 < NL ? m.L[il + 1].attn_norm : m.out_norm);
            dump("ffn_post_norm", il, ypost, E);
            dump("l_out", il, s.x, E);
        }
        if (!head) { k_advance<<<1, 1, 0, st>>>(s.pos); CK(cudaGetLastError()); return; }
        pre(m.out_norm, s.hout);
        dump("result_norm", -1, s.hout, E);
        if (fx) {
            k_head_bf<<<VOCAB / 16, HD_NW_F * 32, 0, st>>>((const uint16_t*) m.head.p[0], s.hout, s.logits);
            CK(cudaGetLastError());
        } else {
            auto f = mv::FQ6K<E>::mk(m.head.p[0], m.head.p[1], m.head.p[2], m.head.p[3]);
            const int rows_per_block = HEAD_NW * mv::rpw_for(E / 32);
            k_head<mv::FQ6K<E>><<<(VOCAB + rows_per_block - 1) / rows_per_block, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits);
            CK(cudaGetLastError());
        }
        k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, feed, 1);
        CK(cudaGetLastError());
    }

    bool warmed = false;
    cudaGraphExec_t capture_one(int feed, bool head) {
        if (!warmed) {  // one eager token first: the MLA block sets kernel attributes on its first call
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
        fprintf(stderr, "graph: %zu kernels per token%s\n", n, head ? "" : " (prompt position, no head)");
        CK(cudaGraphDestroy(g));
        return ex;
    }
    void capture(int feed) { graph = capture_one(feed, true); }
    cudaGraphExec_t graph_fd = nullptr;  // full token with feed = 1 (device greedy: tok = argmax)
    int* ring_h = nullptr;               // host view of s.ring
    void capture_all() {
        if (!ring_h) {
            CK(cudaHostAlloc((void**) &ring_h, (size_t) max_ctx * sizeof(int), cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer((void**) &s.ring, ring_h, 0));
        }
        graph = capture_one(0, true); graph_pf = capture_one(0, false); graph_fd = capture_one(1, true);
    }
    void launch(bool head) { CK(cudaGraphLaunch(head ? graph : graph_pf, st)); }
    void launch_fd() { CK(cudaGraphLaunch(graph_fd, st)); }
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
                const std::string nx = i + 1 < argc ? argv[i + 1] : "";
                const bool nx_opt = nx.rfind("--", 0) == 0 || (nx.size() == 2 && nx[0] == '-' && isalpha((unsigned char) nx[1]));
                if (i + 1 < argc && !nx_opt) kv[k] = argv[++i];
                else kv[k] = "1";
            }
        }
    }
    bool has(const char* k) const { return kv.count(k) != 0; }
    std::string str(const char* k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
    long num(const char* k, long d) const { auto it = kv.find(k); return it == kv.end() ? d : atol(it->second.c_str()); }
};

// --rope hf32 (default, the publisher's convention) | f64 (the FP64 reference's default) | ggml32 (llama.cpp CUDA)
static bool g_out_q8 = false;
static int g_out_rows = 64;
static bool g_out_x16 = true;
// prompt path (Session): 0 = token by token through the decode graph, 1 = chunks wherever g4_prefill_handles()
// accepts (any depth; --pf shallow: only spans ending within 2,048 positions, deeper ones token by token)
static int g_pf_mode = 1;
static bool g_pf_shallow = false;
static bool g_host_sampler = false;   // --host-sampler: greedy through the host sampler too (A/B of device greedy)
static int g_ckpts = 4, g_ckpt_every = 1024;
static bool g_mtp = false;            // load the MTP block (drafter, g4_spec.cuh)
static void apply_rope_flag(const Args& a) {
    {   // attention output projections: --out x16 (default: the block's f32 output rounded to int16 per 16 values,
        // dp2a), f32 (f32 products), q8 (q8_1 input, the earlier default), f32old (first f32 kernel); --out-rows N
        const std::string om = a.str("out", a.has("out-f32") ? "f32" : a.has("out-q8") ? "q8" : "x16");
        if (om != "x16" && om != "f32" && om != "q8" && om != "f32old") { fprintf(stderr, "--out: x16 | f32 | q8 | f32old\n"); exit(1); }
        g_out_q8 = om == "q8";
        g_out_x16 = om == "x16";
        g_out_rows = (int) a.num("out-rows", om == "x16" ? 64 : om == "f32old" ? 8 : 16);
    }
    {
        const std::string p = a.str("pf", "chunk");
        if (p != "token" && p != "chunk" && p != "shallow") { fprintf(stderr, "--pf: token | chunk | shallow\n"); exit(1); }
        g_pf_mode = p == "token" ? 0 : 1;
        g_pf_shallow = p == "shallow";
        g_host_sampler = a.has("host-sampler");
#if !defined(G4_GDN_REAL) || !defined(G4_MLA_REAL)
        g_pf_mode = 0;
#endif
        g_ckpts = (int) a.num("ckpts", 4);
        g_ckpt_every = (int) a.num("ckpt-every", 1024);
    }
#ifdef G4_MLA_REAL
    const std::string r = a.str("rope", "hf32");
    mla::mla_rope_mode() = r == "f64" ? 1 : r == "ggml32" ? 2 : 0;
    if (r != "hf32" && r != "f64" && r != "ggml32") { fprintf(stderr, "--rope: hf32 | f64 | ggml32\n"); exit(1); }
    fprintf(stderr, "rope: %s\n", r.c_str());
#else
    (void) a;
#endif
}

static std::vector<double> read_f64(const std::string& p) {
    auto v = read_file(p);
    std::vector<double> r(v.size() / 8);
    memcpy(r.data(), v.data(), r.size() * 8);
    return r;
}

// attention stubs: reference block outputs [T][4096] -> device f32
static void load_stub_refs(const std::string& dir, int T) {
    for (int il = 0; il < NL; ++il) {
        const std::string p = dir + "/" + (is_mla(il) ? "mla_gated-" : "lin_gated-") + std::to_string(il) + ".f64";
        if (!exists(p)) continue;
        auto v = read_f64(p);
        const int Tr = (int) (v.size() / GDN_VD);
        std::vector<float> f(v.begin(), v.end());
        float* d = dalloc<float>(f.size());
        CK(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
        g_stub[il] = {d, Tr};
        if (Tr < T) fprintf(stderr, "warning: %s has %d rows < %d tokens (last row repeats)\n", p.c_str(), Tr, T);
    }
}

// an i32 dump: <name>.i32 (FP64 reference) or <name>.c<call>.i32 of every call concatenated (llama.cpp g4dump)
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
    int nl = 0, Tfile = 0;
    for (int il = 1; il < NL; ++il) {
        auto v = read_i32_rows(dir, "topk-" + std::to_string(il));
        if (v.empty()) v = read_i32_rows(dir, "ffn_moe_topk-" + std::to_string(il));
        if (v.empty()) { fprintf(stderr, "force: no expert ids for layer %d in %s\n", il, dir.c_str()); exit(1); }
        const int Tr = (int) (v.size() / TOPK);
        if (Tr < T) { fprintf(stderr, "force: layer %d has %d rows < %d\n", il, Tr, T); exit(1); }
        Tfile = Tr;
        for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) f[((size_t) t * NL + il) * TOPK + k] = v[(size_t) t * TOPK + k];
        ++nl;
    }
    int* d = dalloc<int>(f.size());
    CK(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    e.s.forced = d;
    int ns = 0;
#ifdef G4_MLA_REAL
    for (int il = 0; il < NL; ++il) {
        if (!is_mla(il)) continue;
        auto v = read_i32_rows(dir, "sel-" + std::to_string(il));
        if (v.empty()) continue;
        const int K = (int) (v.size() / Tfile);
        if (K <= 0 || K > IDX_TOPK || v.size() % Tfile) { fprintf(stderr, "force: sel-%d: bad width\n", il); exit(1); }
        std::vector<int> sel((size_t) T * IDX_TOPK, -1);
        const int* sv = v.data();
        for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) sel[(size_t) t * IDX_TOPK + k] = sv[(size_t) t * K + k];
        e.sel_all[il] = dalloc<int>(sel.size());
        CK(cudaMemcpy(e.sel_all[il], sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
        ++ns;
    }
    e.sel_T = T;
#endif
    printf("forced routing: %d layers%s\n", nl, ns ? (", selection: " + std::to_string(ns) + " layers").c_str() : "");
}

void Engine::init(const char* path, int max_ctx_) { mtp = mtp || g_mtp; out_q8 = g_out_q8; out_rows = g_out_rows; out_x16 = g_out_x16; init_impl(path, max_ctx_); }

static int cmd_run(const Args& a) {
    apply_rope_flag(a);
    auto tv = read_file(a.str("tokens"));
    std::vector<int> toks(tv.size() / 4);
    memcpy(toks.data(), tv.data(), toks.size() * 4);
    int T = (int) std::min<long>(toks.size(), a.num("n", (long) toks.size()));
    const int G = (int) a.num("gen", 0);
    if (T + G > a.num("max-ctx", 4096)) { fprintf(stderr, "tokens + gen exceed --max-ctx\n"); return 1; }
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", 4096));
    if (a.has("ref")) load_stub_refs(a.str("ref"), T);
    if (a.has("force")) load_forced(e, a.str("force"), T);
    Dumper dmp;
    if (a.has("dump")) {
        dmp.dir = a.str("dump"); dmp.T = T + G; e.D = &dmp;
        std::stringstream ss(a.str("dump-names")); std::string x;
        while (std::getline(ss, x, ',')) if (!x.empty()) dmp.only.insert(x);
    }
    const bool eager = a.has("eager") || e.D;
    e.reset();
    if (!eager) e.capture(0);
    FILE* lf = a.has("logits") ? fopen(a.str("logits").c_str(), "wb") : nullptr;
    std::vector<float> lg(VOCAB);
    std::vector<int> preds;
    auto t0 = std::chrono::steady_clock::now();
    int next = 0;
    for (int t = 0; t < T + G; ++t) {
        const int tok = t < T ? toks[t] : next;
        CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
        dmp.t = t;
        e.step(0);
        CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        if (lf) CK(cudaMemcpyAsync(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        if (lf) fwrite(lg.data(), 4, VOCAB, lf);
        preds.push_back(next);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (lf) fclose(lf);
    printf("%d tokens in %.2f s (%s)\n", T + G, dt, eager ? "eager" : "graph");
    printf("pred tail:");
    for (int t = std::max(0, T + G - 12); t < T + G; ++t) printf(" %d", preds[t]);
    printf("\n");
    if (G) { printf("greedy continuation:"); for (int t = T - 1; t < T + G - 1; ++t) printf(" %d", preds[t]); printf("\n"); }
    if (a.has("pred")) { FILE* o = fopen(a.str("pred").c_str(), "wb"); fwrite(preds.data(), 4, preds.size(), o); fclose(o); }
    if (e.D) { dmp.write(); printf("dumps in %s\n", dmp.dir.c_str()); }
    return 0;
}

static int cmd_bench(const Args& a) {
    apply_rope_flag(a);
    const int N = (int) a.num("tg", 128);
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", 4096));
    if (a.has("ref")) load_stub_refs(a.str("ref"), N + 8);
    e.reset();
    e.capture(1);
    int tok = (int) a.num("tok", 1);
    CK(cudaMemcpy(e.s.tok, &tok, 4, cudaMemcpyHostToDevice));
    for (int i = 0; i < 4; ++i) CK(cudaGraphLaunch(e.graph, e.st));  // warm-up (positions 0..3)
    CK(cudaStreamSynchronize(e.st));
    e.reset();
    CK(cudaMemcpy(e.s.tok, &tok, 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, e.st));
    for (int i = 0; i < N; ++i) CK(cudaGraphLaunch(e.graph, e.st));
    CK(cudaEventRecord(e1, e.st));
    CK(cudaEventSynchronize(e1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    printf("tg%d: %.3f ms/token, %.2f tok/s\n", N, ms / N, 1000.f * N / ms);
    return 0;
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
// (F32 matrices -> BF16; experts 8 of 192 plus the shared one; one embedding row; MTP block not read)
static int cmd_bytes(const Args& a) {
    gguf::File g(a.str("model", DEF_MODEL).c_str());
    std::map<std::string, double> cls;
    double tot = 0, tot_file_rule = 0;
    for (auto& kv : g.tensors) {
        const auto& t = kv.second;
        const std::string& n = kv.first;
        if (n.rfind("blk.32.", 0) == 0) continue;
        long rows = 1; for (size_t d = 1; d < t.ne.size(); ++d) rows *= (long) t.ne[d];
        const bool mat = t.ne.size() >= 2;
        double b = (double) t.bytes, bf = b;
        if (t.type == gguf::F32 && mat && n.find("ssm_conv1d") == std::string::npos) b /= 2;  // stored as BF16 (conv taps stay F32)
        std::string c;
        auto has = [&](const char* s) { return n.find(s) != std::string::npos; };
        if (has("_exps.")) { b = b * TOPK / NEXP; bf = bf * TOPK / NEXP; c = has("down") ? "experts down" : "experts gate+up"; }
        else if (has("shexp")) c = "shared expert";
        else if (n == "token_embd.weight") { b = bf = (double) t.bytes / rows; c = "embedding row"; }
        else if (n == "output.weight") c = "head";
        else if (has("_gate_up") || has("_gate_down") || has("_norm.weight") || n == "output_norm.weight") c = "GatedNorm (weights+gates)";
        else if (has("ffn_gate_inp") || has("exp_probs_b")) c = "router";
        else if (has("indexer")) c = "MLA indexer";
        else if (has("attn_q_a") || has("attn_q_b") || has("attn_kv_a") || has("attn_k_b") || has("attn_v_b") ||
                 (has("attn_gate") && is_mla(atoi(n.c_str() + 4))) || has("attn_output")) c = "MLA projections";
        else if (has("ssm_") || has("attn_qkv") || has("attn_gate")) c = "GDN projections";
        else if (has("ffn_gate.") || has("ffn_up.") || has("ffn_down.")) c = "dense FFN (layer 0)";
        else c = "other: " + n;
        cls[c] += b; tot += b; tot_file_rule += bf;
    }
    for (auto& kv : cls) printf("%-28s %9.1f MB\n", kv.first.c_str(), kv.second / 1e6);
    printf("%-28s %9.1f MB   (with F32 matrices as stored in the file: %.1f MB)\n", "total", tot / 1e6, tot_file_rule / 1e6);
    return 0;
}

}  // namespace g4

#if defined(G4_GDN_REAL) && defined(G4_MLA_REAL)
#define G4_HAVE_PREFILL 1
#include "g4_prefill.cuh"
#endif
#include "g4_serve.cuh"
#include "g4_check.cuh"
#if defined(G4_GDN_REAL) && defined(G4_MLA_REAL)
#include "g4_spec.cuh"
#endif

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: g4 {run|bench|gen|serve|deqcheck|bytes} [options]  (see g4.cu); g4 MODEL.gguf serve [--ctx N]\n");
        return 1;
    }
    std::string c = argv[1];
    if (argc >= 3 && std::string(argv[2]) == "serve" && c.size() > 5 && c.substr(c.size() - 5) == ".gguf") {
        g4::Args a(argc, argv, 3);
        return g4::cmd_serve(c, a);  // engine command line of the HTTP server: g4 MODEL serve [args]
    }
    g4::Args a(argc, argv, 2);
    if (c == "gen") return g4::cmd_gen(a);
    if (c == "tok") return g4::cmd_tok(a);
    if (c == "serve") return g4::cmd_serve(a.str("model", g4::DEF_MODEL), a);
    if (c == "run") return g4::cmd_run(a);
    if (c == "bench") return g4::cmd_bench(a);
    if (c == "deqcheck") return g4::cmd_deqcheck(a);
    if (c == "bytes") return g4::cmd_bytes(a);
    if (c == "pfcheck") return g4::cmd_pfcheck(a);
    if (c == "ckcheck") return g4::cmd_ckcheck(a);
#if defined(G4_GDN_REAL) && defined(G4_MLA_REAL)
    if (int r = g4::spec_main(c, a); r != -1) return r;
#endif
    fprintf(stderr, "unknown command %s\n", c.c_str());
    return 1;
}
