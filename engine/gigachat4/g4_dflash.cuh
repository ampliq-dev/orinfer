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



// ------------------------------------------------------------------------------------------ kernels
// DFlash2 needs a handful of shapes the target's kernels are not specialised for (1536/512 norms, a dense 5-layer
// block of 8 rows, the two-tap conv), so the drafter gets its own small set. All weights stay BF16 in one arena.
__device__ __forceinline__ float bf2f_d(uint16_t u) { return __uint_as_float((unsigned) u << 16); }

// y[R][out] = x[R][in] * W[out][in]^T, one block per output row (R <= 8). The x rows (<= 8 x 8192 floats) stay in
// L1/L2 while the weight row is read once.
__global__ void __launch_bounds__(256) k_df_gemm(const uint16_t* __restrict__ W, int out, int in,
                                                 const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int R) {
    const int r = blockIdx.x, t = threadIdx.x;
    const uint16_t* wr = W + (size_t) r * in;
    float acc[8];
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) acc[rr] = 0.f;
    for (int i = t; i < in; i += 256) {
        const float wv = bf2f_d(wr[i]);
        for (int rr = 0; rr < R; ++rr) acc[rr] += wv * x[(size_t) rr * ldx + i];
    }
    __shared__ float sh[8][8];
#pragma unroll
    for (int rr = 0; rr < 8; ++rr)
#pragma unroll
        for (int o = 16; o; o >>= 1) acc[rr] += __shfl_xor_sync(0xffffffffu, acc[rr], o);
    if ((t & 31) == 0)
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) sh[rr][t >> 5] = acc[rr];
    __syncthreads();
    if (t < R) {
        float a = 0.f;
        for (int w = 0; w < 8; ++w) a += sh[t][w];
        y[(size_t) t * ldy + r] = a;
    }
}

// GatedNorm ("pre_post" GigaChat norm with a rank-16 gate): y = 2 * (x*rs*w) * sigmoid(down * silu(up * (x*rs*w))),
// one block per row. C = 2560 / 1536 / 512 in the drafter.
template <int C>
__global__ void __launch_bounds__(256) k_df_gn(const float* __restrict__ x, int ldx, GNW g, float* __restrict__ y, int ldy) {
    const int t = threadIdx.x;
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = y + (size_t) blockIdx.x * ldy;
    float p[17];
#pragma unroll
    for (int j = 0; j < 17; ++j) p[j] = 0.f;
    for (int i = t; i < C; i += 256) {
        const float v = xr[i], wv = g.w[i] * v;
#pragma unroll
        for (int r = 0; r < 16; ++r) p[r] += bf2f_d(g.up[r * C + i]) * wv;
        p[16] += v * v;
    }
    __shared__ float sh[8][17];
    __shared__ float u[16];
#pragma unroll
    for (int j = 0; j < 17; ++j) {
#pragma unroll
        for (int o = 16; o; o >>= 1) p[j] += __shfl_xor_sync(0xffffffffu, p[j], o);
    }
    if ((t & 31) == 0)
        for (int j = 0; j < 17; ++j) sh[t >> 5][j] = p[j];
    __syncthreads();
    __shared__ float tot[17];
    if (t < 17) { float a = 0.f; for (int w = 0; w < 8; ++w) a += sh[w][t]; tot[t] = a; }
    __syncthreads();
    const float rs = rsqrtf(tot[16] / (float) C + EPS);
    if (t < 16) { const float z = rs * tot[t]; u[t] = z / (1.f + expf(-z)); }
    __syncthreads();
    for (int i = t; i < C; i += 256) {
        float gd = 0.f;
        for (int r = 0; r < 16; ++r) gd += bf2f_d(g.down[i * 16 + r]) * u[r];
        yr[i] = 2.f * (xr[i] * rs * g.w[i]) * (1.f / (1.f + expf(-gd)));
    }
}

// DFlash2 two-tap local convolution over the block positions (DFLASH2.md "The local convolution"):
//   dyn[t][g + G*(tap + K*side)], base[side][tap][c] at c + C*(tap + K*side)
//   out[t][c] = sum_tap (base[..] + dyn[t][g(c)..]) * h[t - tap][c], tap 1 of position 0 = zeros
__global__ void __launch_bounds__(256) k_df_conv(const float* __restrict__ h, int ldh, const float* __restrict__ dyn,
                                                 int G, int K, int side, const float* __restrict__ base, int C,
                                                 float* __restrict__ out, int ldo, int R) {
    const int t = blockIdx.x, i = threadIdx.x;
    for (int c = i; c < C; c += 256) {
        float acc = 0.f;
        for (int tap = 0; tap < K; ++tap) {
            const int src = t - tap;
            const float v = src >= 0 ? h[(size_t) src * ldh + c] : 0.f;
            const int grp = c / (C / G);
            const float w = dyn[(size_t) t * (2 * K * G) + grp + G * (tap + K * side)] + base[c + C * (tap + K * side)];
            acc += w * v;
        }
        out[(size_t) t * ldo + c] = acc;
    }
}

// ------------------------------------------------------------------------------------------ unit check
inline int cmd_dfunit(const Args& a) {
    // small random data through the three kernels above, compared with host arithmetic
    const int R = 4, in = 64, out = 48, C = 512;
    std::vector<uint16_t> w((size_t) out * in);
    unsigned s = 7;
    auto rnd = [&] { s = s * 1103515245u + 12345u; return ((int) (s >> 9) % 2001 - 1000) / 1000.f; };
    auto tob = [&](float f) { unsigned u = *(unsigned*) &f; return (uint16_t) (u >> 16); };
    auto bf = [&](uint16_t u) { const unsigned t = (unsigned) u << 16; float f; memcpy(&f, &t, 4); return f; };
    for (auto& x : w) x = tob(rnd());
    std::vector<float> x((size_t) R * in);
    for (auto& v : x) v = rnd();
    uint16_t *dw = nullptr; float *dx = nullptr, *dy = nullptr;
    CK(cudaMalloc(&dw, w.size() * 2)); CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dy, (size_t) R * out * 4));
    CK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    k_df_gemm<<<out, 256>>>(dw, out, in, dx, in, dy, out, R);
    CK(cudaDeviceSynchronize());
    std::vector<float> y((size_t) R * out);
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int rr = 0; rr < R; ++rr)
        for (int r = 0; r < out; ++r) {
            double ref = 0;
            for (int i = 0; i < in; ++i) ref += (double) bf(w[(size_t) r * in + i]) * x[(size_t) rr * in + i];
            const double got = y[(size_t) rr * out + r];
            worst = std::max(worst, std::fabs(got - ref) / (1.0 + std::fabs(ref)));
        }
    printf("dfunit gemm: worst relative %.3e (R %d, %dx%d)\n", worst, R, out, in);
    bool ok = worst < 1e-5;
    // GatedNorm with C = 512
    std::vector<float> nw(C), xu((size_t) R * C), yu((size_t) R * C);
    std::vector<uint16_t> up(16 * C), dn(C * 16);
    for (auto& v : nw) v = 0.5f + rnd();
    for (auto& v : xu) v = rnd();
    for (auto& v : up) v = tob(0.1f * rnd());
    for (auto& v : dn) v = tob(0.1f * rnd());
    GNW g{};
    float *dnw = nullptr, *dnx = nullptr, *dny = nullptr;
    uint16_t *dup = nullptr, *ddn = nullptr;
    CK(cudaMalloc(&dnw, C * 4)); CK(cudaMalloc(&dup, up.size() * 2)); CK(cudaMalloc(&ddn, dn.size() * 2));
    CK(cudaMalloc(&dnx, xu.size() * 4)); CK(cudaMalloc(&dny, yu.size() * 4));
    CK(cudaMemcpy(dnw, nw.data(), C * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dup, up.data(), up.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddn, dn.data(), dn.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dnx, xu.data(), xu.size() * 4, cudaMemcpyHostToDevice));
    g.w = dnw; g.up = dup; g.down = ddn; g.d = C;
    k_df_gn<512><<<R, 256>>>(dnx, C, g, dny, C);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(yu.data(), dny, yu.size() * 4, cudaMemcpyDeviceToHost));
    worst = 0;
    for (int rr = 0; rr < R; ++rr) {
        double ss = 0;
        for (int i = 0; i < C; ++i) ss += (double) xu[(size_t) rr * C + i] * xu[(size_t) rr * C + i];
        const double rs = 1.0 / sqrt(ss / C + 1e-6);
        for (int i = 0; i < C; ++i) {
            double pj[16];
            for (int r = 0; r < 16; ++r) {
                double a = 0;
                for (int k = 0; k < C; ++k) a += (double) bf(up[(size_t) r * C + k]) * (nw[(size_t) k] * xu[(size_t) rr * C + k]);
                pj[r] = a;
            }
            double gd = 0;
            for (int r = 0; r < 16; ++r) {
                const double z = rs * pj[r];
                gd += (double) bf(dn[(size_t) i * 16 + r]) * (z / (1.0 + exp(-z)));
            }
            const double ref = 2.0 * (xu[(size_t) rr * C + i] * rs * nw[(size_t) i]) / (1.0 + exp(-gd));
            worst = std::max(worst, std::fabs((double) yu[(size_t) rr * C + i] - ref) / (1.0 + std::fabs(ref)));
        }
    }
    printf("dfunit gatenorm: worst relative %.3e (C %d)\n", worst, C);
    ok = ok && worst < 2e-4;   // bf16 gate weights: ~1e-3 of the gate, the output stays well inside this
    // conv
    const int K = 2, G = 4, CC = 32, RR = 4, side = 1;
    std::vector<float> hh((size_t) RR * CC), dd((size_t) RR * 2 * K * G), bb((size_t) 2 * K * CC), oo((size_t) RR * CC);
    for (auto& v : hh) v = rnd();
    for (auto& v : dd) v = 0.5f + 0.1f * rnd();
    for (auto& v : bb) v = 0.1f * rnd();
    float *dh = nullptr, *ddy = nullptr, *db = nullptr, *dout = nullptr;
    CK(cudaMalloc(&dh, hh.size() * 4)); CK(cudaMalloc(&ddy, dd.size() * 4)); CK(cudaMalloc(&db, bb.size() * 4));
    CK(cudaMalloc(&dout, oo.size() * 4));
    CK(cudaMemcpy(dh, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddy, dd.data(), dd.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, bb.data(), bb.size() * 4, cudaMemcpyHostToDevice));
    k_df_conv<<<RR, 256>>>(dh, CC, ddy, G, K, side, db, CC, dout, CC, RR);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(oo.data(), dout, oo.size() * 4, cudaMemcpyDeviceToHost));
    worst = 0;
    const int gsz = CC / G;
    for (int t = 0; t < RR; ++t)
        for (int c = 0; c < CC; ++c) {
            double ref = 0;
            for (int tap = 0; tap < K; ++tap) {
                const int src = t - tap;
                if (src < 0) continue;
                const double wv = dd[(size_t) t * (2 * K * G) + (c / gsz) + G * (tap + K * side)] + bb[c + CC * (tap + K * side)];
                ref += wv * hh[(size_t) src * CC + c];
            }
            worst = std::max(worst, std::fabs((double) oo[(size_t) t * CC + c] - ref) / (1.0 + std::fabs(ref)));
        }
    printf("dfunit conv: worst relative %.3e (C %d, G %d, K %d, side %d)\n", worst, CC, G, K, side);
    ok = ok && worst < 1e-6;
    CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dy));
    CK(cudaFree(dnw)); CK(cudaFree(dup)); CK(cudaFree(ddn)); CK(cudaFree(dnx)); CK(cudaFree(dny));
    CK(cudaFree(dh)); CK(cudaFree(ddy)); CK(cudaFree(db)); CK(cudaFree(dout));
    printf("dfunit: %s\n", ok ? "all checks passed" : "FAILED");
    return ok ? 0 : 1;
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
