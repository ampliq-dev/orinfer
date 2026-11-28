// g4_dflash.cuh — DFlash2 drafter (publisher's 5-layer block-diffusion model) for GigaChat4.
// See engine/gigachat4/DFLASH2.md for the tensor map and the algorithm; the reference implementation is llama.cpp
// PR 27342 (src/models/dflash.cpp).
//
// This file currently holds the loader only: a safetensors reader that maps the 165 BF16 tensors of
// /data/models/gigachat4-fp8/dflash_draft/model.safetensors onto the roles the forward pass needs, checks every
// shape against the config, and reports the arena layout (`g4 dfcheck`). Nothing here allocates device memory.
#pragma once
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace g4 {
namespace df {

// roles of the checkpoint's tensors, per layer
enum Role {
    R_FC, R_HID_NORM, R_SEL_HID, R_SEL_PREV, R_SEL_NEXT,
    R_L_IN_NORM, R_L_POST_ATTN_NORM, R_L_POST_SELF_NORM, R_L_POST_FFN_NORM,
    R_L_Q_A, R_L_Q_A_NORM, R_L_Q_B, R_L_KV_A, R_L_KV_A_NORM, R_L_KV_B, R_L_O, R_L_ATTN_GATE,
    R_L_MLP_GATE, R_L_MLP_UP, R_L_MLP_DOWN,
    R_L_ATTN_CONV_BASE, R_L_ATTN_CONV_PROJ, R_L_MLP_CONV_BASE, R_L_MLP_CONV_PROJ,
    R_FINAL_NORM, R_NONE
};

// GatedNorm = weight[C] + gate_up[16, C] + gate_down[C, 16]
struct GatedNormRef { long w = -1, up = -1, down = -1; };

struct LayerRef {
    // norms
    GatedNormRef in, post_attn, post_self, post_ffn;
    GatedNormRef q_a_norm, kv_a_norm;
    long q_a = -1, q_b = -1, kv_a = -1, kv_b = -1, o = -1, attn_gate = -1;
    long mlp_gate = -1, mlp_up = -1, mlp_down = -1;
    long attn_conv_base = -1, attn_conv_proj = -1, mlp_conv_base = -1, mlp_conv_proj = -1;
};

struct Tensor {
    std::string name;
    std::vector<long> shape;
    long off = 0, bytes = 0;   // data_offsets in the file
};

struct File {
    std::vector<Tensor> t;
    std::map<std::string, int> idx;
    long data_start = 0;   // file offset of the first tensor's data
    int find(const std::string& n) const { auto it = idx.find(n); return it == idx.end() ? -1 : it->second; }
    const Tensor& at(long i) const { return t[(size_t) i]; }
    bool has(long i) const { return i >= 0; }
};

// minimal safetensors header reader (JSON, flat objects only — enough for this checkpoint)
inline bool read_safetensors(const char* path, File& f, std::string& err) {
    FILE* fp = fopen(path, "rb");
    if (!fp) { err = std::string("cannot open ") + path; return false; }
    unsigned char h8[8];
    if (fread(h8, 1, 8, fp) != 8) { err = "short header"; fclose(fp); return false; }
    unsigned long long n = 0;
    for (int i = 7; i >= 0; --i) n = (n << 8) | h8[i];
    std::string js((size_t) n, '\0');
    if (fread(&js[0], 1, (size_t) n, fp) != n) { err = "short json"; fclose(fp); return false; }
    f.data_start = 8 + (long) n;
    // walk the JSON: "name":{"dtype":"BF16","shape":[...],"data_offsets":[...]}
    size_t p = 0;
    auto skip_ws = [&] { while (p < js.size() && isspace((unsigned char) js[p])) ++p; };
    auto expect = [&](char c) { skip_ws(); if (p >= js.size() || js[p] != c) return false; ++p; return true; };
    if (!expect('{')) { err = "json: no object"; fclose(fp); return false; }
    while (true) {
        skip_ws();
        if (p < js.size() && js[p] == '}') break;
        if (!expect('"')) { err = "json: key"; fclose(fp); return false; }
        std::string key;
        while (p < js.size() && js[p] != '"') key += js[p++];
        if (!expect('"') || !expect(':')) { err = "json: value"; fclose(fp); return false; }
        skip_ws();
        if (p < js.size() && js[p] == '{') {   // a tensor object
            ++p;
            Tensor t; t.name = key;
            while (true) {
                skip_ws();
                if (p < js.size() && js[p] == '}') { ++p; break; }
                if (!expect('"')) { err = "json: field"; fclose(fp); return false; }
                std::string fk;
                while (p < js.size() && js[p] != '"') fk += js[p++];
                if (!expect('"') || !expect(':')) { err = "json: field value"; fclose(fp); return false; }
                skip_ws();
                if (p < js.size() && js[p] == '"') {   // string field (dtype)
                    ++p;
                    std::string v;
                    while (p < js.size() && js[p] != '"') v += js[p++];
                    ++p;
                    if (fk == "dtype" && v != "BF16") { err = "tensor " + key + " is " + v + ", expected BF16"; fclose(fp); return false; }
                } else if (p < js.size() && js[p] == '[') {   // numeric array (shape / data_offsets)
                    ++p;
                    std::vector<long> v;
                    const char* endp = nullptr;
                    while (true) {
                        skip_ws();
                        if (p >= js.size() || js[p] == ']') { if (p < js.size()) ++p; break; }
                        const char* beg = js.c_str() + p;
                        long x = strtol(beg, (char**) &endp, 10);
                        if (endp == beg) { ++p; continue; }   // not a number: skip (never loop forever)
                        p += (size_t) (endp - beg);
                        v.push_back(x);
                        skip_ws();
                        if (p < js.size() && js[p] == ',') ++p;
                    }
                    if (fk == "shape") t.shape = v;
                    else if (fk == "data_offsets" && v.size() == 2) { t.off = v[0]; t.bytes = v[1] - v[0]; }
                } else {   // number / true / null: skip to the next ',' or '}'
                    while (p < js.size() && js[p] != ',' && js[p] != '}') ++p;
                    if (p < js.size() && js[p] == ',') ++p;
                }
                skip_ws();
                if (p < js.size() && js[p] == ',') ++p;
            }
            f.idx[key] = (int) f.t.size();
            f.t.push_back(std::move(t));
        } else {   // "__metadata__": {...} or a scalar — skip the whole value
            int depth = 0;
            while (p < js.size()) {
                char c = js[p];
                if (c == '{' || c == '[') ++depth;
                else if (c == '}' || c == ']') { if (depth == 0) break; --depth; }
                else if (c == ',' && depth == 0) break;
                ++p;
            }
        }
        skip_ws();
        if (p < js.size() && js[p] == ',') ++p;
    }
    fclose(fp);
    return true;
}

struct Layout {
    long E = 2560, FF = 8192, NL = 5;
    long Q_A = 1536, Q_B = 6144, KV_A = 576, KV_B = 8192, O_PROJ_IN = 4096, HEADS = 32;
    long VOCAB = 128256, RANK = 256, CONV_K = 2, CONV_G = 16;
    long n_groups() const { return E / CONV_G; }
    long conv_proj() const { return 2 * CONV_K * n_groups(); }
    GatedNormRef fc_norm;
    long fc = -1, sel_hid = -1, sel_prev = -1, sel_next = -1, final_norm = -1, final_norm_up = -1, final_norm_dn = -1;
    std::vector<LayerRef> L;
    long total_bytes = 0;
};

// map every tensor of the file onto the layout; returns false with a message on the first unmapped / bad shape
inline bool map_dflash(const File& f, Layout& L, std::string& err) {
    L.L.assign((size_t) L.NL, LayerRef{});
    auto need = [&](const std::string& n, std::vector<long> shape) -> long {
        int i = f.find(n);
        if (i < 0) { err = "missing tensor " + n; return -1; }
        const Tensor& t = f.at(i);
        if (t.shape != shape) {
            char b[256];
            snprintf(b, sizeof b, "%s: shape [", n.c_str());
            for (long v : t.shape) { strcat(b, std::to_string(v).c_str()); strcat(b, ","); }
            strcat(b, "] != expected [");
            for (long v : shape) { strcat(b, std::to_string(v).c_str()); strcat(b, ","); }
            strcat(b, "]");
            err = b;
            return -1;
        }
        L.total_bytes += t.bytes;
        return i;
    };
    auto gn = [&](const std::string& p, long C, GatedNormRef& g) {
        g.w = need(p + ".weight", {C});
        g.up = need(p + ".gate_up_projection.weight", {16, C});
        g.down = need(p + ".gate_down_projection.weight", {C, 16});
    };
    // input fusion and selector
    L.fc = need("fc.weight", {L.E, 5 * L.E});
    gn("hidden_norm", L.E, L.fc_norm);
    L.sel_hid = need("candidate_selector.hidden_projection.weight", {L.RANK, L.E});
    L.sel_prev = need("candidate_selector.predecessor_codebook", {L.VOCAB, L.RANK});
    L.sel_next = need("candidate_selector.successor_codebook", {L.VOCAB, L.RANK});
    GatedNormRef fn;
    gn("norm", L.E, fn);
    L.final_norm = fn.w; L.final_norm_up = fn.up; L.final_norm_dn = fn.down;
    // per layer
    for (long i = 0; i < L.NL; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        LayerRef& l = L.L[(size_t) i];
        gn(p + "input_layernorm", L.E, l.in);
        gn(p + "post_attention_layernorm", L.E, l.post_attn);
        gn(p + "post_self_attn_layernorm", L.E, l.post_self);
        gn(p + "post_feedforward_layernorm", L.E, l.post_ffn);
        l.q_a = need(p + "self_attn.q_a_proj.weight", {L.Q_A, L.E});
        gn(p + "self_attn.q_a_layernorm", L.Q_A, l.q_a_norm);
        l.q_b = need(p + "self_attn.q_b_proj.weight", {L.Q_B, L.Q_A});
        l.kv_a = need(p + "self_attn.kv_a_proj_with_mqa.weight", {L.KV_A, L.E});
        gn(p + "self_attn.kv_a_layernorm", 512, l.kv_a_norm);
        l.kv_b = need(p + "self_attn.kv_b_proj.weight", {L.KV_B, 512});
        l.o = need(p + "self_attn.o_proj.weight", {L.E, L.O_PROJ_IN});
        l.attn_gate = need(p + "self_attn.gate_proj.weight", {L.O_PROJ_IN, L.E});
        l.mlp_gate = need(p + "mlp.gate_proj.weight", {L.FF, L.E});
        l.mlp_up = need(p + "mlp.up_proj.weight", {L.FF, L.E});
        l.mlp_down = need(p + "mlp.down_proj.weight", {L.E, L.FF});
        l.attn_conv_base = need(p + "attention_conv.base_kernel", {L.CONV_K, 2, L.E});
        l.attn_conv_proj = need(p + "attention_conv.kernel_projection.weight", {L.conv_proj(), L.E});
        l.mlp_conv_base = need(p + "mlp_conv.base_kernel", {L.CONV_K, 2, L.E});
        l.mlp_conv_proj = need(p + "mlp_conv.kernel_projection.weight", {L.conv_proj(), L.E});
        if (!err.empty()) return false;
    }
    return err.empty();
}


// ------------------------------------------------------------------------------------------ selector (reference)
// The selector walk of DFLASH2.md as host code: top-K candidates per position by logit, the pairwise score
//     score(t,c) = unary(t,c) + <successor[c], gate(t) * predecessor[p]>
// and a Viterbi walk; position 1's predecessor is the anchor token. This is the reference the GPU version must match
// (`g4 dfsel --check` compares it with an exhaustive walk over all paths on small random data).
struct SelOut {
    std::vector<int> path;   // T tokens
    double score = 0.0;      // accumulated in double so the walk and the exhaustive check tie the same way
};

// logits: [T][V] f32; gate: [T][R] f32; prev/next: [V][R] BF16 (host, already converted to float here)
static SelOut df_selector_ref(const std::vector<float>& logits, int V, const std::vector<float>& gate, int R,
                              const std::vector<float>& prev, const std::vector<float>& next, int T, int K,
                              int anchor) {
    std::vector<int> cand((size_t) T * K);
    std::vector<float> unary((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<int> idx((size_t) V);
        for (int i = 0; i < V; ++i) idx[(size_t) i] = i;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            const float ya = logits[(size_t) t * V + a], yb = logits[(size_t) t * V + b];
            return ya > yb || (ya == yb && a < b);
        });
        for (int k = 0; k < K; ++k) { cand[(size_t) t * K + k] = idx[(size_t) k]; unary[(size_t) t * K + k] = logits[(size_t) t * V + idx[(size_t) k]]; }
    }
    auto pair = [&](int t, int c, int p) {
        const float* sc = next.data() + (size_t) cand[(size_t) t * K + c] * R;
        const int idp = t == 1 ? anchor : cand[(size_t) (t - 1) * K + p];
        const float* pc = prev.data() + (size_t) idp * R;
        const float* g = gate.data() + (size_t) t * R;
        double acc = 0;
        for (int r = 0; r < R; ++r) acc += (double) sc[r] * g[r] * pc[r];
        return acc;
    };
    SelOut o;
    o.path.assign((size_t) T, 0);
    std::vector<double> best((size_t) K), nb((size_t) K);
    std::vector<int> bp((size_t) T * K, 0);   // bp[t][c]: the predecessor picked at t-1 for candidate c at t
    for (int c = 0; c < K; ++c) best[(size_t) c] = (double) unary[(size_t) K + c] + (double) pair(1, c, 0);
    for (int t = 2; t < T; ++t) {
        for (int c = 0; c < K; ++c) {
            double b = -INFINITY; int bj = 0;
            for (int p = 0; p < K; ++p) {
                const double v = best[(size_t) p] + (double) pair(t, c, p);
                if (v > b) { b = v; bj = p; }
            }
            nb[(size_t) c] = b + (double) unary[(size_t) t * K + c]; bp[(size_t) t * K + c] = bj;
        }
        best = nb;
    }
    int bi = 0;
    for (int c = 1; c < K; ++c) if (best[(size_t) c] > best[(size_t) bi]) bi = c;
    o.score = best[(size_t) bi];
    o.path[0] = anchor;   // position 0 of the block is the anchor, not a draft
    o.path[(size_t) T - 1] = cand[(size_t) (T - 1) * K + bi];
    for (int t = T - 1; t >= 2; --t) { bi = bp[(size_t) t * K + bi]; o.path[(size_t) t - 1] = cand[(size_t) (t - 1) * K + bi]; }
    return o;
}

// exhaustive walk over all paths (small T, K only): the check for the reference above
static SelOut df_selector_brute(const std::vector<float>& logits, int V, const std::vector<float>& gate, int R,
                                const std::vector<float>& prev, const std::vector<float>& next, int T, int K,
                                int anchor) {
    std::vector<int> cand((size_t) T * K);
    std::vector<float> unary((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<int> idx((size_t) V);
        for (int i = 0; i < V; ++i) idx[(size_t) i] = i;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            const float ya = logits[(size_t) t * V + a], yb = logits[(size_t) t * V + b];
            return ya > yb || (ya == yb && a < b);
        });
        for (int k = 0; k < K; ++k) { cand[(size_t) t * K + k] = idx[(size_t) k]; unary[(size_t) t * K + k] = logits[(size_t) t * V + idx[(size_t) k]]; }
    }
    auto pair = [&](int t, int c, int p) {
        const float* sc = next.data() + (size_t) cand[(size_t) t * K + c] * R;
        const int idp = t == 1 ? anchor : cand[(size_t) (t - 1) * K + p];
        const float* pc = prev.data() + (size_t) idp * R;
        const float* g = gate.data() + (size_t) t * R;
        double acc = 0;
        for (int r = 0; r < R; ++r) acc += (double) sc[r] * g[r] * pc[r];
        return acc;
    };
    SelOut o;
    o.path.assign((size_t) T, 0);
    o.score = -INFINITY;
    std::vector<int> cur((size_t) T, 0);
    cur[0] = anchor;
    // position 0 is the anchor (not drafted); the walk starts at 1
    std::function<void(int, double, int)> rec = [&](int t, double acc, int prevc) {
        if (t == T) {
            if (acc > o.score) { o.score = acc; o.path = cur; }
            return;
        }
        for (int c = 0; c < K; ++c) {
            const double v = acc + (double) unary[(size_t) t * K + c] + (double) pair(t, c, prevc);
            cur[(size_t) t] = cand[(size_t) t * K + c];
            rec(t + 1, v, c);
        }
    };
    rec(1, 0.0, 0);
    return o;
}

inline int cmd_dfsel(const Args& a) {
    const int V = (int) a.num("v", 1024), R = (int) a.num("rank", 64), T = (int) a.num("t", 5), K = (int) a.num("k", 3);
    if (T < 2 || T > 8 || K < 2 || K > 5) { fprintf(stderr, "dfsel: test sizes T 2..8, K 2..5\n"); return 1; }
    std::vector<float> lg((size_t) T * V), gate((size_t) T * R), prev((size_t) V * R), next((size_t) V * R);
    unsigned s = 12345;
    auto rnd = [&] { s = s * 1103515245u + 12345u; return ((int) (s >> 8) % 20001 - 10000) / 1000.f; };
    for (auto& x : lg) x = rnd();
    for (auto& x : gate) x = rnd();
    for (auto& x : prev) x = rnd();
    for (auto& x : next) x = rnd();
    const int anchor = 7;
    const SelOut r = df_selector_ref(lg, V, gate, R, prev, next, T, K, anchor);
    const SelOut b = df_selector_brute(lg, V, gate, R, prev, next, T, K, anchor);
    const bool same = r.path == b.path && std::fabs(r.score - b.score) < 1e-9 * (1.0 + std::fabs(b.score));
    printf("dfsel: V %d, rank %d, T %d, K %d -> viterbi %.9f, brute %.9f; %s\n", V, R, T, K, r.score, b.score,
           same ? "SAME" : "DIFFER");
    printf("  viterbi:");
    for (int x : r.path) printf(" %d", x);
    printf("\n  brute  :");
    for (int x : b.path) printf(" %d", x);
    printf("\n");
    return same ? 0 : 1;
}

inline int cmd_dfcheck(const Args& a) {
    const std::string path = a.str("df", "/data/models/gigachat4-fp8/dflash_draft/model.safetensors");
    File f;
    std::string err;
    if (!read_safetensors(path.c_str(), f, err)) { fprintf(stderr, "dfcheck: %s\n", err.c_str()); return 1; }
    Layout L;
    if (!map_dflash(f, L, err)) { fprintf(stderr, "dfcheck: %s\n", err.c_str()); return 1; }
    long sum = 0;
    for (auto& t : f.t) sum += t.bytes;
    printf("dfcheck: %s\n  %zu tensors, %.3f GB, data at offset %ld\n  mapped %ld bytes, layers %ld, E %ld, FF %ld\n",
           path.c_str(), f.t.size(), (double) sum / 1e9, f.data_start, L.total_bytes, L.NL, L.E, L.FF);
    long want = 0;
    auto add = [&](long i) { if (i >= 0) want += f.at(i).bytes; };
    add(L.fc); add(L.fc_norm.w); add(L.fc_norm.up); add(L.fc_norm.down); add(L.sel_hid); add(L.sel_prev); add(L.sel_next);
    add(L.final_norm); add(L.final_norm_up); add(L.final_norm_dn);
    for (auto& l : L.L) {
        for (auto* g : {&l.in, &l.post_attn, &l.post_self, &l.post_ffn, &l.q_a_norm, &l.kv_a_norm}) {
            add(g->w); add(g->up); add(g->down);
        }
        for (long i : {l.q_a, l.q_b, l.kv_a, l.kv_b, l.o, l.attn_gate, l.mlp_gate, l.mlp_up, l.mlp_down,
                       l.attn_conv_base, l.attn_conv_proj, l.mlp_conv_base, l.mlp_conv_proj}) add(i);
    }
    printf("  used by the forward: %.3f GB (%s)\n", (double) want / 1e9, want == sum ? "every tensor accounted for" : "MISMATCH");
    if (want != sum) return 1;
    // a representative dump so a wrong map is visible at a glance
    const LayerRef& l0 = L.L[0];
    printf("  layer 0: q_a %s  q_b %s  kv_a %s  kv_b %s  o %s  gate %s  mlp %s/%s/%s  conv %s+%s\n",
           std::to_string(f.at(l0.q_a).shape[0]).c_str(), std::to_string(f.at(l0.q_b).shape[0]).c_str(),
           std::to_string(f.at(l0.kv_a).shape[0]).c_str(), std::to_string(f.at(l0.kv_b).shape[0]).c_str(),
           std::to_string(f.at(l0.o).shape[0]).c_str(), std::to_string(f.at(l0.attn_gate).shape[0]).c_str(),
           std::to_string(f.at(l0.mlp_gate).shape[0]).c_str(), std::to_string(f.at(l0.mlp_up).shape[0]).c_str(),
           std::to_string(f.at(l0.mlp_down).shape[0]).c_str(),
           std::to_string(f.at(l0.attn_conv_base).bytes).c_str(), std::to_string(f.at(l0.attn_conv_proj).bytes).c_str());
    return 0;
}

}  // namespace df
}  // namespace g4
