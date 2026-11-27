// ornpf.cu — unit tests and timings of the Ornith-1.5 chunk path (orn_prefill.cuh) on single layers. Loads only the
// requested layer (a few hundred MB), so it runs as a "build"-class job.
//
//   ornpf layer --il N --ref DIR [--T n]       one chunk of the reference rows l_in-N (from the FP64 unit dumps), routing
//                                              forced to the reference's; every stage vs FP64; second pass with the
//                                              reference projection fed to the mixer (mixer error alone)
//   ornpf lout --il N --ref DIR [--T n]        only l_in / l_out available (e.g. 400-token reference: l_in = l_out of
//                                              layer N-1): l_out vs FP64, routing forced
//   ornpf split --il N --ref DIR [--T n] [--depth D] [--fill C]
//                                              chunk-split independence: one chunk vs many splits (odd / prime lengths,
//                                              odd starting positions), after an optional fill of D rows (chunks of C);
//                                              l_out rows and the layer state compared byte for byte
//   ornpf bench --il N --ref DIR --T n [--depth D] [--reps r]
//                                              time of one layer over a chunk of T rows at position D (fast depth: the
//                                              position is set without running the rows; attention reads D + T keys)
#include "orn_prefill.cuh"
#include "orn_f8k.cuh"
#include "orn_vws.cuh"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace orn {

static const char* DEF_MODEL = "/data/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf";

static std::vector<double> rd(const std::string& dir, const std::string& name, int il, size_t dim, bool must = true) {
    const std::string p = dir + "/" + name + (il >= 0 ? "-" + std::to_string(il) : "") + ".f64";
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { if (must) { fprintf(stderr, "missing %s\n", p.c_str()); exit(1); } return {}; }
    fseek(f, 0, SEEK_END); const size_t n = ftell(f) / 8; fseek(f, 0, SEEK_SET);
    std::vector<double> v(n);
    if (fread(v.data(), 8, n, f) != n) exit(1);
    fclose(f);
    if (n % dim) { fprintf(stderr, "%s: %zu values not a multiple of %zu\n", p.c_str(), n, dim); exit(1); }
    return v;
}
static std::vector<int> rdi(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "missing %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); const size_t n = ftell(f) / 4; fseek(f, 0, SEEK_SET);
    std::vector<int> v(n);
    if (fread(v.data(), 4, n, f) != n) exit(1);
    fclose(f);
    return v;
}
struct Err {
    std::string name; double se = 0, sr = 0, mx = 0;
    void add(const float* a, const double* r, size_t n) {
        for (size_t i = 0; i < n; ++i) { const double d = a[i] - r[i]; se += d * d; sr += r[i] * r[i]; mx = std::max(mx, std::fabs(d)); }
    }
    double rel() const { return std::sqrt(se / std::max(sr, 1e-300)); }
    void print() const { if (sr > 0) printf("  %-46s rel RMS %.3e   max abs %.3e\n", name.c_str(), rel(), mx); }
};
template <class T_> static T_* dalloc(size_t n) { T_* p; CK(cudaMalloc(&p, n * sizeof(T_))); CK(cudaMemset(p, 0, n * sizeof(T_))); return p; }
static std::vector<float> down(const float* d, size_t n) { std::vector<float> f(n); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(f.data(), d, n * 4, cudaMemcpyDeviceToHost)); return f; }
static void upf(float* d, const std::vector<float>& h) { CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
static std::vector<float> tof(const double* p, size_t n) { return std::vector<float>(p, p + n); }

struct Rig {
    Model m;
    GdnState gst[NL + 1];
    AttState ast[NL + 1];
    int *pos, *rpos, *forced = nullptr;
    int il, max_ctx;
    pf::Ctx ctx() { return pf::Ctx{&m, gst, ast, pos, rpos, forced}; }
    Rig(const std::string& model, int il_, int max_ctx_) : il(il_), max_ctx(max_ctx_) {
        load_model(model.c_str(), m, 1ull << il, false);
        pos = dalloc<int>(1); rpos = dalloc<int>(1);
        if (!m.L[il].attn) { gst[il].S = dalloc<float>(GDN_S_BYTES / 4); gst[il].conv = dalloc<float>(GDN_CONV_BYTES / 4); }
        else {
            ast[il].k = dalloc<half>((size_t) max_ctx * ATT_KV * ATT_D); ast[il].v = dalloc<half>((size_t) max_ctx * ATT_KV * ATT_D);
            ast[il].max_ctx = max_ctx;
        }
    }
    void set_pos(int p) { CK(cudaMemcpy(pos, &p, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(rpos, &p, 4, cudaMemcpyHostToDevice)); }
    void reset() {
        if (gst[il].S) { CK(cudaMemset(gst[il].S, 0, GDN_S_BYTES)); CK(cudaMemset(gst[il].conv, 0, GDN_CONV_BYTES)); }
        if (ast[il].k) { CK(cudaMemset(ast[il].k, 0, (size_t) max_ctx * ATT_KV * ATT_D * 2)); CK(cudaMemset(ast[il].v, 0, (size_t) max_ctx * ATT_KV * ATT_D * 2)); }
        set_pos(0);
    }
    // state bytes (GDN S + ring, or the KV rows [0, n))
    std::vector<uint8_t> state(int n) {
        std::vector<uint8_t> v;
        CK(cudaDeviceSynchronize());
        if (gst[il].S) {
            v.resize(GDN_S_BYTES + GDN_CONV_BYTES);
            CK(cudaMemcpy(v.data(), gst[il].S, GDN_S_BYTES, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(v.data() + GDN_S_BYTES, gst[il].conv, GDN_CONV_BYTES, cudaMemcpyDeviceToHost));
        } else {
            const size_t b = (size_t) n * ATT_KV * ATT_D * 2;
            v.resize(2 * b);
            CK(cudaMemcpy(v.data(), ast[il].k, b, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(v.data() + b, ast[il].v, b, cudaMemcpyDeviceToHost));
        }
        return v;
    }
    void restore(const std::vector<uint8_t>& v, int n) {
        if (gst[il].S) {
            CK(cudaMemcpy(gst[il].S, v.data(), GDN_S_BYTES, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(gst[il].conv, v.data() + GDN_S_BYTES, GDN_CONV_BYTES, cudaMemcpyHostToDevice));
        } else {
            const size_t b = (size_t) n * ATT_KV * ATT_D * 2;
            CK(cudaMemcpy(ast[il].k, v.data(), b, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ast[il].v, v.data() + b, b, cudaMemcpyHostToDevice));
        }
    }
    // forced ids for positions [0, n) of this layer from rows [n][8]
    void force(const std::vector<int>& topk, int n) {
        std::vector<int> f((size_t) n * NL * TOPK, 0);
        for (int t = 0; t < n; ++t) for (int k = 0; k < TOPK; ++k) f[((size_t) t * NL + il) * TOPK + k] = topk[(size_t) t * TOPK + k];
        if (forced) CK(cudaFree(forced));
        forced = dalloc<int>(f.size());
        CK(cudaMemcpy(forced, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    }
    // one chunk of rows x [T][E] at position p: B.x <- x, B.ah <- norm, layer; returns l_out rows
    std::vector<float> chunk(const float* xh, int T, int p, cudaStream_t s = 0) {
        pf::Buf& B = pf::buf();
        set_pos(p);
        CK(cudaMemcpy(B.x, xh, (size_t) T * E * 4, cudaMemcpyHostToDevice));
        pf::k_norm_rows<<<T, pf::RT, 0, s>>>(B.x, m.L[il].attn_norm, B.ah);
        pf::layer(ctx(), B, il, T, m.L[il].ffn_norm, s);
        return down(B.x, (size_t) T * E);
    }
};

struct Args {
    std::map<std::string, std::string> kv;
    Args(int argc, char** argv) {
        for (int i = 2; i < argc; ++i) {
            if (strncmp(argv[i], "--", 2)) continue;
            const std::string k = argv[i] + 2;
            kv[k] = i + 1 < argc && strncmp(argv[i + 1], "--", 2) ? argv[++i] : "1";
        }
    }
    bool has(const char* k) const { return kv.count(k) != 0; }
    std::string str(const char* k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
    long num(const char* k, long d) const { auto it = kv.find(k); return it == kv.end() ? d : atol(it->second.c_str()); }
};

// layer input rows: l_in-N, or l_out-(N-1) (400-token reference), or the embedding for N = 0 of such a reference
static std::vector<double> input_rows(const std::string& ref, int il) {
    auto v = rd(ref, "l_in", il, E, false);
    if (!v.empty()) return v;
    if (il == 0) { fprintf(stderr, "layer 0 needs l_in-0\n"); exit(1); }
    return rd(ref, "l_out", il - 1, E);
}

static int cmd_layer(const Args& a, bool full) {
    const int il = (int) a.num("il", 3);
    const std::string ref = a.str("ref");
    auto l_in = input_rows(ref, il);
    int T = (int) a.num("T", (long) (l_in.size() / E));
    Rig r(a.str("model", DEF_MODEL), il, 4096);
    const Layer& L = r.m.L[il];
    auto topk = rdi(ref + "/topk-" + std::to_string(il) + ".i32");
    r.force(topk, T);
    auto l_out = rd(ref, "l_out", il, E);
    printf("layer %d (%s), T = %d, one chunk, routing forced\n", il, L.attn ? "attention" : "GDN", T);
    std::map<std::string, std::vector<float>> dmp;
    pf::dbg().dump = [&](const char* n, int, const float* d, int T_, int len) { dmp[n] = down(d, (size_t) T_ * len); };
    std::vector<float> xin = tof(l_in.data(), (size_t) T * E);
    for (int pass = 0; pass < (full ? 2 : 1); ++pass) {
        r.reset();
        std::vector<double> rproj;
        float* dproj = nullptr;
        if (pass == 1) {   // reference projection in the engine's layout
            rproj.assign((size_t) T * L.proj_rows, 0.0);
            if (!L.attn) {
                auto qkv = rd(ref, "lin_qkv", il, GDN_QKV), z = rd(ref, "lin_z", il, GDN_VD), be = rd(ref, "lin_beta", il, GDN_NV), al = rd(ref, "lin_alpha", il, GDN_NV);
                for (int t = 0; t < T; ++t) {
                    double* p = &rproj[(size_t) t * L.proj_rows];
                    std::copy_n(&qkv[(size_t) t * GDN_QKV], GDN_QKV, p + GDN_P_QKV);
                    std::copy_n(&z[(size_t) t * GDN_VD], GDN_VD, p + GDN_P_Z);
                    for (int h = 0; h < GDN_NV; ++h) { const double b = be[(size_t) t * GDN_NV + h]; p[GDN_P_BETA + h] = std::log(b / (1 - b)); }
                    std::copy_n(&al[(size_t) t * GDN_NV], GDN_NV, p + GDN_P_ALPHA);
                }
            } else {
                auto q = rd(ref, "att_q_raw", il, ATT_H * ATT_D), g = rd(ref, "att_gate", il, ATT_OD), k = rd(ref, "att_k_raw", il, ATT_KV * ATT_D), v = rd(ref, "att_v", il, ATT_KV * ATT_D);
                for (int t = 0; t < T; ++t) {
                    double* p = &rproj[(size_t) t * L.proj_rows];
                    for (int h = 0; h < ATT_H; ++h) {
                        std::copy_n(&q[(size_t) t * ATT_H * ATT_D + h * ATT_D], ATT_D, p + ATT_P_Q + h * 2 * ATT_D);
                        std::copy_n(&g[(size_t) t * ATT_OD + h * ATT_D], ATT_D, p + ATT_P_Q + h * 2 * ATT_D + ATT_D);
                    }
                    std::copy_n(&k[(size_t) t * ATT_KV * ATT_D], ATT_KV * ATT_D, p + ATT_P_K);
                    std::copy_n(&v[(size_t) t * ATT_KV * ATT_D], ATT_KV * ATT_D, p + ATT_P_V);
                }
            }
            dproj = dalloc<float>(rproj.size());
            upf(dproj, tof(rproj.data(), rproj.size()));
            pf::dbg().proj_in = dproj;
        }
        auto out = r.chunk(xin.data(), T, 0);
        pf::dbg().proj_in = nullptr;
        if (dproj) CK(cudaFree(dproj));
        if (!full) {
            Err e{"l_out (forced)"}; e.add(out.data(), l_out.data(), (size_t) T * E); e.print();
            continue;
        }
        if (pass == 0) {
            auto an = rd(ref, "attn_norm", il, E);
            // the f16 GEMM input (ah) is not dumped; ffn_norm (af) is f32
            const auto& pj = dmp["proj"];
            if (!L.attn) {
                auto qkv = rd(ref, "lin_qkv", il, GDN_QKV), z = rd(ref, "lin_z", il, GDN_VD), be = rd(ref, "lin_beta", il, GDN_NV), al = rd(ref, "lin_alpha", il, GDN_NV);
                Err e0{"proj qkv"}, e1{"proj z"}, e2{"proj beta (sigmoid)"}, e3{"proj alpha"};
                for (int t = 0; t < T; ++t) {
                    const float* p = &pj[(size_t) t * L.proj_rows];
                    e0.add(p + GDN_P_QKV, &qkv[(size_t) t * GDN_QKV], GDN_QKV);
                    e1.add(p + GDN_P_Z, &z[(size_t) t * GDN_VD], GDN_VD);
                    float bs[GDN_NV]; for (int h = 0; h < GDN_NV; ++h) bs[h] = 1.f / (1.f + std::exp(-p[GDN_P_BETA + h]));
                    e2.add(bs, &be[(size_t) t * GDN_NV], GDN_NV);
                    e3.add(p + GDN_P_ALPHA, &al[(size_t) t * GDN_NV], GDN_NV);
                }
                e0.print(); e1.print(); e2.print(); e3.print();
            } else {
                auto q = rd(ref, "att_q_raw", il, ATT_H * ATT_D), g = rd(ref, "att_gate", il, ATT_OD), k = rd(ref, "att_k_raw", il, ATT_KV * ATT_D), v = rd(ref, "att_v", il, ATT_KV * ATT_D);
                Err e0{"proj q"}, e1{"proj gate"}, e2{"proj k"}, e3{"proj v"};
                for (int t = 0; t < T; ++t) {
                    const float* p = &pj[(size_t) t * L.proj_rows];
                    for (int h = 0; h < ATT_H; ++h) {
                        e0.add(p + ATT_P_Q + h * 2 * ATT_D, &q[(size_t) t * ATT_H * ATT_D + h * ATT_D], ATT_D);
                        e1.add(p + ATT_P_Q + h * 2 * ATT_D + ATT_D, &g[(size_t) t * ATT_OD + h * ATT_D], ATT_D);
                    }
                    e2.add(p + ATT_P_K, &k[(size_t) t * ATT_KV * ATT_D], ATT_KV * ATT_D);
                    e3.add(p + ATT_P_V, &v[(size_t) t * ATT_KV * ATT_D], ATT_KV * ATT_D);
                }
                e0.print(); e1.print(); e2.print(); e3.print();
            }
        }
        auto blk = rd(ref, L.attn ? "att_gated" : "lin_gated", il, GDN_VD);
        Err eb{std::string(L.attn ? "attention block" : "GDN block") + (pass ? ", fed the reference projection" : ", own projection")};
        eb.add(dmp[L.attn ? "att_gated" : "lin_gated"].data(), blk.data(), (size_t) T * GDN_VD); eb.print();
        if (pass == 1) continue;
        auto ao = rd(ref, "attn_out", il, E), ar = rd(ref, "attn_residual", il, E), fn = rd(ref, "ffn_norm", il, E), rl = rd(ref, "router_logits", il, NEXP);
        auto fo = rd(ref, "ffn_out", il, E);
        Err e_ao{"attn_out (out proj GEMM)"}, e_ar{"attn_residual"}, e_fn{"ffn_norm (f32 router input)"}, e_rl{"router logits"}, e_fo{"ffn_out (forced)"}, e_lo{"l_out (forced)"};
        e_ao.add(dmp["attn_out"].data(), ao.data(), (size_t) T * E);
        e_ar.add(dmp["attn_residual"].data(), ar.data(), (size_t) T * E);
        e_fn.add(dmp["ffn_norm"].data(), fn.data(), (size_t) T * E);
        e_rl.add(dmp["router_logits"].data(), rl.data(), (size_t) T * NEXP);
        std::vector<float> ffo((size_t) T * E);
        for (size_t i = 0; i < ffo.size(); ++i) ffo[i] = out[i] - dmp["attn_residual"][i];
        e_fo.add(ffo.data(), fo.data(), ffo.size());
        e_lo.add(out.data(), l_out.data(), out.size());
        e_ao.print(); e_ar.print(); e_fn.print(); e_rl.print(); e_fo.print(); e_lo.print();
        // top-k weights: forced ids, weights from the engine's own logits
        auto tw = rd(ref, "topk_w", il, TOPK);
        std::vector<float> w((size_t) T * NSLOT);
        CK(cudaMemcpy(w.data(), pf::buf().wts, w.size() * 4, cudaMemcpyDeviceToHost));
        Err e_tw{"top-8 weights (forced ids)"};
        for (int t = 0; t < T; ++t) e_tw.add(&w[(size_t) t * NSLOT], &tw[(size_t) t * TOPK], TOPK);
        e_tw.print();
    }
    pf::dbg().dump = nullptr;
    return 0;
}

// split patterns over R rows: lengths cycled until R rows are covered
static std::vector<std::vector<int>> patterns(int R) {
    std::vector<std::vector<int>> ps;
    auto cyc = [&](std::vector<int> first, std::vector<int> rest) {
        std::vector<int> p; int n = 0;
        for (int v : first) { if (n >= R) break; p.push_back(std::min(v, R - n)); n += p.back(); }
        size_t i = 0;
        while (n < R) { const int v = std::min(rest[i % rest.size()], R - n); p.push_back(v); n += v; ++i; }
        ps.push_back(p);
    };
    cyc({}, {1});
    cyc({1}, {R});
    cyc({}, {3});
    cyc({}, {4});
    cyc({5, 7, 11}, {13});
    cyc({37}, {35});
    cyc({13}, {97});
    cyc({}, {301});
    cyc({}, {733});
    cyc({R - 1}, {1});
    return ps;
}

static int cmd_split(const Args& a) {
    const int il = (int) a.num("il", 3);
    const std::string ref = a.str("ref");
    auto l_in = input_rows(ref, il);
    const int NR = (int) (l_in.size() / E);
    const int R = (int) a.num("T", NR);
    const int D = (int) a.num("depth", 0), C = (int) a.num("fill", 2048);
    Rig r(a.str("model", DEF_MODEL), il, D + R + 16);
    // rows: the reference rows cycled (row i = l_in[i % NR]); free routing
    auto rows = [&](int i0, int n) { std::vector<float> v((size_t) n * E); for (int i = 0; i < n; ++i) for (int k = 0; k < E; ++k) v[(size_t) i * E + k] = (float) l_in[(size_t) ((i0 + i) % NR) * E + k]; return v; };
    r.reset();
    for (int p = 0; p < D; p += C) { const int n = std::min(C, D - p); auto x = rows(p, n); r.chunk(x.data(), n, p); }
    auto st0 = r.state(D);
    printf("layer %d (%s): %d rows at position %d (fill %d in chunks of %d), free routing\n", il, r.m.L[il].attn ? "attention" : "GDN", R, D, D, C);
    auto x = rows(D, R);
    std::vector<float> base; std::vector<uint8_t> bst;
    int bad = 0;
    auto ps = patterns(R);
    ps.insert(ps.begin(), std::vector<int>{R});
    for (size_t pi = 0; pi < ps.size(); ++pi) {
        const auto& p = ps[pi];
        r.restore(st0, D);
        std::vector<float> out;
        int n = 0;
        for (int len : p) {
            if (len > pf::PF_TMAX) { fprintf(stderr, "chunk %d > %d\n", len, pf::PF_TMAX); exit(1); }
            auto o = r.chunk(x.data() + (size_t) n * E, len, D + n);
            out.insert(out.end(), o.begin(), o.end());
            n += len;
        }
        auto st = r.state(D + R);
        std::string desc;
        for (size_t i = 0; i < std::min<size_t>(p.size(), 6); ++i) desc += (i ? "," : "") + std::to_string(p[i]);
        if (p.size() > 6) desc += ",... (" + std::to_string(p.size()) + " chunks)";
        if (pi == 0) { base = out; bst = st; printf("  reference: one chunk of %d\n", R); continue; }
        size_t dx = 0, ds = 0;
        for (size_t i = 0; i < out.size(); ++i) dx += memcmp(&out[i], &base[i], 4) != 0;
        for (size_t i = 0; i < st.size(); ++i) ds += st[i] != bst[i];
        printf("  chunks %-40s l_out values differing %zu / %zu, state bytes differing %zu / %zu  %s\n", desc.c_str(), dx, out.size(), ds, st.size(),
               dx || ds ? "DIFFERENT" : "identical");
        bad += dx || ds;
    }
    printf("split independence: %s\n", bad ? "FAILED" : "all identical");
    return bad ? 1 : 0;
}

static int cmd_bench(const Args& a) {
    const int il = (int) a.num("il", 3);
    const std::string ref = a.str("ref");
    auto l_in = input_rows(ref, il);
    const int NR = (int) (l_in.size() / E);
    const int T = (int) a.num("T", 512), D = (int) a.num("depth", 0), reps = (int) a.num("reps", 3);
    Rig r(a.str("model", DEF_MODEL), il, D + T + 16);
    std::vector<float> x((size_t) T * E);
    for (int i = 0; i < T; ++i) for (int k = 0; k < E; ++k) x[(size_t) i * E + k] = (float) l_in[(size_t) (i % NR) * E + k];
    pf::Buf& B = pf::buf();
    r.reset();
    r.chunk(x.data(), T, D);   // warm-up (attributes, shifts)
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int k = 0; k < reps; ++k) {
        r.set_pos(D);
        CK(cudaMemcpy(B.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        pf::k_norm_rows<<<T, pf::RT>>>(B.x, r.m.L[il].attn_norm, B.ah);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        pf::layer(r.ctx(), B, il, T, r.m.L[il].ffn_norm, 0);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float t; CK(cudaEventElapsedTime(&t, e0, e1)); ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    printf("layer %d (%s) T %d depth %d: median %.3f ms (min %.3f), %.1f us per row\n", il, r.m.L[il].attn ? "attention" : "GDN", T, D, ms[ms.size() / 2], ms[0],
           1000.0 * ms[ms.size() / 2] / T);
    return 0;
}

// ---- FP8 expert kernel variants on synthetic banks of the real shapes (no model): time per call and bit identity
__global__ void k_fill_f8(uint8_t* q, long n, unsigned seed) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        unsigned h = (unsigned) i * 2654435761u ^ seed; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
        uint8_t c = (uint8_t) h; if ((c & 0x7F) == 0x7F) c ^= 1;   // no NaN codes
        q[i] = c;
    }
}
__global__ void k_fill_f32(float* p, long n, unsigned seed, float a, float b) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        unsigned h = (unsigned) i * 2246822519u ^ seed; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
        p[i] = a + (b - a) * (h & 0xFFFFFF) / 16777216.f;
    }
}
__global__ void k_fill_bf16(uint16_t* p, long n, unsigned seed) {   // finite bf16, |w| in [2^-15, 2^-1)
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        unsigned h = (unsigned) i * 2654435761u ^ seed; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
        p[i] = (uint16_t) ((h & 0x8000u) | ((112u + (h >> 16) % 14u) << 7) | (h & 0x7Fu));
    }
}
__global__ void __launch_bounds__(512) k_rd(const uint8_t* __restrict__ p, long n16, unsigned* sink) {
    unsigned acc = 0;
    const long step = (long) gridDim.x * blockDim.x;
    long i = blockIdx.x * (long) blockDim.x + threadIdx.x;
    for (; i + 3 * step < n16; i += 4 * step) {
        int4 v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = wf8::ld_stream(p + 16 * (i + k * step));
#pragma unroll
        for (int k = 0; k < 4; ++k) acc ^= v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
    }
    for (; i < n16; i += step) { const int4 v = wf8::ld_stream(p + 16 * i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x12345678u) *sink = acc;
}
static int cmd_f8bench(const Args& a) {
    using namespace dec;
    const int reps = (int) a.num("reps", 40);
    auto mkw = [](long rows, int K, unsigned seed) {
        WQ w; w.fmt = ink::F_F8; w.rows = (int) rows;
        uint8_t* q; float* sc;
        CK(cudaMalloc(&q, rows * K)); CK(cudaMalloc(&sc, rows * 4));
        k_fill_f8<<<1024, 256>>>(q, rows * K, seed); k_fill_f32<<<256, 256>>>(sc, rows, seed + 7, 2e-4f, 2e-3f);
        w.p[0] = q; w.p[1] = sc; return w;
    };
    WQ g = mkw((long) NEXP * FF, E, 1), u = mkw((long) NEXP * FF, E, 2), d = mkw((long) NEXP * E, FF, 3);
    WQ gs = mkw(FF, E, 4), us = mkw(FF, E, 5), ds = mkw(E, FF, 6);
    float *x, *act, *act2, *outS, *wts, *m, *xr, *parts;
    int* ids;
    CK(cudaMalloc(&x, E * 4)); k_fill_f32<<<8, 256>>>(x, E, 9, -1.f, 1.f);
    CK(cudaMalloc(&act, NSLOT * FF * 4)); CK(cudaMalloc(&act2, NSLOT * FF * 4)); CK(cudaMalloc(&outS, NSLOT * E * 4));
    CK(cudaMalloc(&wts, reps * NSLOT * 4)); k_fill_f32<<<8, 256>>>(wts, reps * NSLOT, 11, 0.05f, 0.3f);
    CK(cudaMalloc(&m, E * 4)); CK(cudaMalloc(&xr, E * 4)); CK(cudaMalloc(&parts, 512 * 4));
    std::vector<int> hid(reps * TOPK);
    for (int i = 0; i < reps * TOPK; ++i) hid[i] = (i * 97 + (i / TOPK) * 31) % NEXP;
    CK(cudaMalloc(&ids, hid.size() * 4)); CK(cudaMemcpy(ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timeit = [&](const char* name, double mb, auto&& launch) {
        launch(0); CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int r = 0; r < reps; ++r) launch(r);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        const double us = 1000.0 * ms / reps;
        printf("  %-44s %8.1f us  %6.1f GB/s\n", name, us, mb / us * 1e3);
        CK(cudaGetLastError());
    };
    const double mb_gu = 2.0 * NSLOT * FF * E / 1e6, mb_dn = 1.0 * NSLOT * E * FF / 1e6;   // code bytes (MB)
    {   // read ceiling in this run: every byte of 4 x 16.8 MB once, 16-byte streaming loads
        uint8_t* rb; const long rn = 4L * 16777216; CK(cudaMalloc(&rb, rn)); k_fill_f8<<<1024, 256>>>(rb, rn, 77);
        unsigned* sink; CK(cudaMalloc(&sink, 4));
        timeit("read-only 16.8 MB (4 buffers in rotation)", 16.777216, [&](int r) { k_rd<<<16 * 4, 512>>>(rb + (long) (r & 3) * 16777216, 16777216 / 16, sink); });
    }
    printf("gate/up (%.1f MB of codes per call):\n", mb_gu);
    timeit("k_ffn_gu_f8<8> (current)", mb_gu, [&](int r) { k_ffn_gu_f8<8><<<dim3(FF / 16, NSLOT), 256>>>(g, u, gs, us, x, ids + r * TOPK, act); });
    std::vector<float> ref(NSLOT * FF), v(NSLOT * FF);
    k_ffn_gu_f8<8><<<dim3(FF / 16, NSLOT), 256>>>(g, u, gs, us, x, ids, act); CK(cudaMemcpy(ref.data(), act, ref.size() * 4, cudaMemcpyDeviceToHost));
    auto same = [&](float* dptr, std::vector<float>& rv) { CK(cudaMemcpy(v.data(), dptr, rv.size() * 4, cudaMemcpyDeviceToHost)); return memcmp(v.data(), rv.data(), rv.size() * 4) == 0; };
#define GUV(NW, T2, MB) { timeit("k_ffn_gu_f8t<" #NW "," #T2 "," #MB ">", mb_gu, [&](int r) { k_ffn_gu_f8t<NW, T2, MB><<<dim3(FF / (16 * T2), NSLOT), NW * 32>>>(g, u, gs, us, x, ids + r * TOPK, act2); }); \
        k_ffn_gu_f8t<NW, T2, MB><<<dim3(FF / (16 * T2), NSLOT), NW * 32>>>(g, u, gs, us, x, ids, act2); printf("    same bits as current: %s\n", same(act2, ref) ? "yes" : "no"); }
    if (!a.has("ws-only")) { GUV(8, 2, 1) }
    // warp-streaming gate/up <W warps, D units in flight, JPW jobs per warp, min blocks / SM>
#define GUW(W, D, J, MB) { timeit("k_ffn_gu_ws<" #W "," #D "," #J "," #MB ">", mb_gu, [&](int r) { k_ffn_gu_ws<W, D, J, MB><<<GU_JOBS / (W * J), W * 32>>>(g, u, gs, us, x, ids + r * TOPK, act2); }); \
        CK(cudaMemset(act2, 0, NSLOT * FF * 4)); k_ffn_gu_ws<W, D, J, MB><<<GU_JOBS / (W * J), W * 32>>>(g, u, gs, us, x, ids, act2); printf("    same bits as current: %s\n", same(act2, ref) ? "yes" : "no"); }
    GUW(6, 2, 1, 3)   // in use; sweep 2026-11-27 (exclusive): <18,2,1,1> 110.8, <6,4,1,3> 112.6, <6,3,1,3> 188.9, <9,2,2,1> 112.8 us
#define GU2(W, D, MB) { timeit("k_ffn_gu_ws2<" #W "," #D "," #MB ">", mb_gu, [&](int r) { k_ffn_gu_ws2<W, D, MB><<<2 * GU_JOBS / W, W * 32>>>(g, u, gs, us, x, ids + r * TOPK, act2); }); \
        CK(cudaMemset(act2, 0, NSLOT * FF * 4)); k_ffn_gu_ws2<W, D, MB><<<2 * GU_JOBS / W, W * 32>>>(g, u, gs, us, x, ids, act2); printf("    same bits as current: %s\n", same(act2, ref) ? "yes" : "no"); }
    GU2(4, 4, 4)      // sweep: ws2 <12,2,2> .. <2,4,8> 110.5-114.3 us
    printf("down (%.1f MB of codes per call):\n", mb_dn);
    std::vector<float> mref(E), mv(E);
    timeit("k_ffn_dn_f8<4> (slots in sequence)", mb_dn, [&](int r) { k_ffn_dn_f8<4><<<E / 16, 128>>>(d, ds, act, ids + r * TOPK, wts + r * NSLOT, m, xr, parts); });
    CK(cudaMemset(xr, 0, E * 4)); k_ffn_dn_f8<4><<<E / 16, 128>>>(d, ds, act, ids, wts, m, xr, parts); CK(cudaMemcpy(mref.data(), m, E * 4, cudaMemcpyDeviceToHost));
#define DNV(NW, RT) { timeit("slots<" #NW "," #RT "> + sum", mb_dn, [&](int r) { k_ffn_dn_f8_slots<NW, RT><<<dim3(E / (16 * RT), NSLOT), NW * 32>>>(d, ds, act, ids + r * TOPK, outS); \
        k_ffn_dn_sum<<<E / 16, 32>>>(outS, wts + r * NSLOT, m, xr, parts); }); \
        k_ffn_dn_f8_slots<NW, RT><<<dim3(E / (16 * RT), NSLOT), NW * 32>>>(d, ds, act, ids, outS); k_ffn_dn_sum<<<E / 16, 32>>>(outS, wts, m, xr, parts); \
        CK(cudaMemcpy(mv.data(), m, E * 4, cudaMemcpyDeviceToHost)); printf("    same bits as slots in sequence: %s\n", memcmp(mv.data(), mref.data(), E * 4) ? "no" : "yes"); }
    if (!a.has("ws-only")) { DNV(4, 4) }
    std::vector<float> xref(E), pref(E / 16), pv(E / 16);
    CK(cudaMemset(xr, 0, E * 4)); k_ffn_dn_f8<4><<<E / 16, 128>>>(d, ds, act, ids, wts, m, xr, parts);
    CK(cudaMemcpy(mref.data(), m, E * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(xref.data(), xr, E * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(pref.data(), parts, E / 16 * 4, cudaMemcpyDeviceToHost));
    auto same3 = [&]() {
        CK(cudaMemcpy(mv.data(), m, E * 4, cudaMemcpyDeviceToHost)); std::vector<float> xv(E); CK(cudaMemcpy(xv.data(), xr, E * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pv.data(), parts, E / 16 * 4, cudaMemcpyDeviceToHost));
        return !memcmp(mv.data(), mref.data(), E * 4) && !memcmp(xv.data(), xref.data(), E * 4) && !memcmp(pv.data(), pref.data(), E / 16 * 4);
    };
#define DNW(W, D, MB) { timeit("k_ffn_dn_ws<" #W "," #D "," #MB ">", mb_dn, [&](int r) { k_ffn_dn_ws<W, D, MB><<<E / 16 / W, W * 32>>>(d, ds, act, ids + r * TOPK, wts + r * NSLOT, m, xr, parts); }); \
        CK(cudaMemset(xr, 0, E * 4)); k_ffn_dn_ws<W, D, MB><<<E / 16 / W, W * 32>>>(d, ds, act, ids, wts, m, xr, parts); \
        printf("    same bits (m, x, partials) as slots in sequence: %s\n", same3() ? "yes" : "no"); }
    DNW(8, 1, 1) DNW(4, 2, 4)   // in use: <8,1,1>; sweep: 58.8-64.9 us over W 2..16, D 1..4
    // output projections (E rows, K = 4096): 4 copies of the matrix in rotation (each larger than the L2)
    const int K4 = GDN_VD;
    WQ of8[4], obf[4];
    for (int i = 0; i < 4; ++i) {
        of8[i] = mkw(E, K4, 20 + i);
        obf[i].fmt = ink::F_BF16; obf[i].rows = E;
        uint16_t* b; CK(cudaMalloc(&b, (long) E * K4 * 2)); k_fill_bf16<<<1024, 256>>>(b, (long) E * K4, 30 + i);
        obf[i].p[0] = b;
    }
    float *xin4, *x0; CK(cudaMalloc(&xin4, K4 * 4)); k_fill_f32<<<16, 256>>>(xin4, K4, 13, -1.f, 1.f);
    CK(cudaMalloc(&x0, E * 4)); k_fill_f32<<<8, 256>>>(x0, E, 14, -2.f, 2.f);
    const double mb_o8 = (double) E * K4 / 1e6, mb_ob = 2.0 * E * K4 / 1e6;
    auto oref = [&](bool bf) {
        CK(cudaMemcpy(xr, x0, E * 4, cudaMemcpyDeviceToDevice));
        if (bf) k_out_w<GDN_VD, NW_OUT, false><<<OUTW_BLOCKS, NW_OUT * 32>>>(obf[0], xin4, m, xr, parts);
        else k_out_w<GDN_VD, NW_OUT, true><<<OUTW_BLOCKS, NW_OUT * 32>>>(of8[0], xin4, m, xr, parts);
        CK(cudaMemcpy(mref.data(), m, E * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(xref.data(), xr, E * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pref.data(), parts, E / 16 * 4, cudaMemcpyDeviceToHost));
    };
    printf("output projection F8 (%.1f MB):\n", mb_o8);
    timeit("k_out_w<4096,8,F8> (current)", mb_o8, [&](int r) { k_out_w<GDN_VD, NW_OUT, true><<<OUTW_BLOCKS, NW_OUT * 32>>>(of8[r & 3], xin4, m, xr, parts); });
    oref(false);
#define OW(BF, W, D, MB) { WQ* ow = BF ? obf : of8; timeit("k_out_ws<" #BF "," #W "," #D "," #MB ">", BF ? mb_ob : mb_o8, [&](int r) { k_out_ws<BF, W, D, MB><<<E / 16 / W, W * 32>>>(ow[r & 3], xin4, m, xr, parts); }); \
        CK(cudaMemcpy(xr, x0, E * 4, cudaMemcpyDeviceToDevice)); k_out_ws<BF, W, D, MB><<<E / 16 / W, W * 32>>>(ow[0], xin4, m, xr, parts); \
        printf("    same bits (m, x, partials) as current: %s\n", same3() ? "yes" : "no"); }
    OW(false, 4, 4, 2) OW(false, 8, 2, 1)   // in use: <4,4,2>; sweep 51.4-54.0 us
    printf("output projection BF16 (%.1f MB):\n", mb_ob);
    timeit("k_out_w<4096,8,BF16> (current)", mb_ob, [&](int r) { k_out_w<GDN_VD, NW_OUT, false><<<OUTW_BLOCKS, NW_OUT * 32>>>(obf[r & 3], xin4, m, xr, parts); });
    oref(true);
    OW(true, 8, 8, 1) OW(true, 4, 4, 2)     // in use: <8,8,1>; sweep 101.0-112.6 us
    // projections (K = E): GDN 12,352 rows BF16, attention 9,216 rows F8; head BF16 248,320 rows
    {
        float *xe, *y1, *y2; CK(cudaMalloc(&xe, E * 4)); k_fill_f32<<<8, 256>>>(xe, E, 15, -1.f, 1.f);
        CK(cudaMalloc(&y1, (long) VOCAB * 4)); CK(cudaMalloc(&y2, (long) VOCAB * 4));
        auto mkb = [&](long rows, unsigned seed) { WQ b; b.fmt = ink::F_BF16; b.rows = (int) rows; uint16_t* p; CK(cudaMalloc(&p, rows * E * 2));
                                                   k_fill_bf16<<<1024, 256>>>(p, rows * E, seed); b.p[0] = p; return b; };
        auto cmpy = [&](long rows) { std::vector<float> h1(rows), h2(rows); CK(cudaMemcpy(h1.data(), y1, rows * 4, cudaMemcpyDeviceToHost));
                                     CK(cudaMemcpy(h2.data(), y2, rows * 4, cudaMemcpyDeviceToHost)); return !memcmp(h1.data(), h2.data(), rows * 4); };
        WQ pg[2] = {mkb(GDN_PROJ, 41), mkb(GDN_PROJ, 42)}, pa[2] = {mkw(ATT_PROJ, E, 43), mkw(ATT_PROJ, E, 44)};
        const double mb_g = 2.0 * GDN_PROJ * E / 1e6, mb_a = 1.0 * ATT_PROJ * E / 1e6;
        printf("GDN projection BF16 (%.1f MB):\n", mb_g);
        timeit("k_mv_bf16<E,8,1,1,3> (current)", mb_g, [&](int r) { wf8::k_mv_bf16<E, 8, 1, 1, 3><<<GDN_PROJ / 16, 256>>>(bfw(pg[r & 1]), xe, E, y1, 0); });
        wf8::k_mv_bf16<E, 8, 1, 1, 3><<<GDN_PROJ / 16, 256>>>(bfw(pg[0]), xe, E, y1, 0);
#define MVW(BF, W, D, MB, G, ARR, ROWS, MBV) { timeit("k_mv_ws<" #BF "," #W "," #D "," #MB ",IL> grid " #G, MBV, [&](int r) { k_mv_ws<BF, W, D, MB, true><<<G, W * 32>>>(ARR[r & 1], ROWS, xe, y2); }); \
        k_mv_ws<BF, W, D, MB, true><<<G, W * 32>>>(ARR[0], ROWS, xe, y2); printf("    same bits as current: %s\n", cmpy(ROWS) ? "yes" : "no"); }
        MVW(true, 8, 4, 1, 16, pg, GDN_PROJ, mb_g) MVW(true, 8, 8, 1, 16, pg, GDN_PROJ, mb_g) MVW(true, 4, 4, 2, 32, pg, GDN_PROJ, mb_g)
        MVW(true, 8, 4, 1, 48, pg, GDN_PROJ, mb_g) MVW(true, 4, 4, 3, 48, pg, GDN_PROJ, mb_g)
        printf("attention projection F8 (%.1f MB):\n", mb_a);
        timeit("k_mv_f8<E,8,1,1,2> (current)", mb_a, [&](int r) { wf8::k_mv_f8<E, 8, 1, 1, 2, wf8::SC_ROWF><<<ATT_PROJ / 16, 256>>>(f8w(pa[r & 1]), xe, E, y1, 0); });
        wf8::k_mv_f8<E, 8, 1, 1, 2, wf8::SC_ROWF><<<ATT_PROJ / 16, 256>>>(f8w(pa[0]), xe, E, y1, 0);
        MVW(false, 8, 4, 1, 16, pa, ATT_PROJ, mb_a) MVW(false, 6, 2, 3, 48, pa, ATT_PROJ, mb_a) MVW(false, 4, 4, 2, 32, pa, ATT_PROJ, mb_a)
        MVW(false, 4, 2, 4, 64, pa, ATT_PROJ, mb_a) MVW(false, 8, 2, 2, 32, pa, ATT_PROJ, mb_a)
        WQ hd = mkb(VOCAB, 45); WQ hda[1] = {hd};
        const double mb_h = 2.0 * VOCAB * E / 1e6;
        printf("head BF16 (%.1f MB):\n", mb_h);
        timeit("k_mv_bf16<E,8,1,1,3> (current)", mb_h, [&](int) { wf8::k_mv_bf16<E, 8, 1, 1, 3><<<VOCAB / 16, 256>>>(bfw(hd), xe, E, y1, 0); });
        wf8::k_mv_bf16<E, 8, 1, 1, 3><<<VOCAB / 16, 256>>>(bfw(hd), xe, E, y1, 0);
#define MVH(W, D, MB, G) { timeit("k_mv_ws<BF16," #W "," #D "," #MB ",IL> grid " #G, mb_h, [&](int) { k_mv_ws<true, W, D, MB, true><<<G, W * 32>>>(hd, VOCAB, xe, y2); }); \
        k_mv_ws<true, W, D, MB, true><<<G, W * 32>>>(hd, VOCAB, xe, y2); printf("    same bits as current: %s\n", cmpy(VOCAB) ? "yes" : "no"); }
        MVH(8, 4, 1, 16) MVH(8, 8, 1, 16) MVH(4, 4, 2, 32) MVH(8, 4, 1, 64)
    }
    return 0;
}

#include "vf8bench.cuh"
}  // namespace orn

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: ornpf {layer|lout|split|bench} --il N --ref DIR ... (see ornpf.cu)\n"); return 1; }
    orn::Args a(argc, argv);
    const std::string c = argv[1];
    if (c == "layer") return orn::cmd_layer(a, true);
    if (c == "lout") return orn::cmd_layer(a, false);
    if (c == "split") return orn::cmd_split(a);
    if (c == "bench") return orn::cmd_bench(a);
    if (c == "f8bench") return orn::cmd_f8bench(a);
    if (c == "vf8bench") return orn::cmd_vf8bench(a);
    fprintf(stderr, "unknown command %s\n", c.c_str());
    return 1;
}
