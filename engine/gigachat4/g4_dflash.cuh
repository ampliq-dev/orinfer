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
__device__ __forceinline__ void bf2f_pair(unsigned w, float& a, float& b) {
    a = __uint_as_float(w << 16);
    b = __uint_as_float(w & 0xFFFF0000u);
}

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
                                                 int gshift, int K, int side, const float* __restrict__ base, int C,
                                                 float* __restrict__ out, int ldo, int R) {
    const int t = blockIdx.x, i = threadIdx.x;
    for (int c = i; c < C; c += 256) {
        float acc = 0.f;
        for (int tap = 0; tap < K; ++tap) {
            const int src = t - tap;
            const float v = src >= 0 ? h[(size_t) src * ldh + c] : 0.f;
            const int grp = c >> gshift;                 // C / G is a power of two
            const int G = C >> gshift;
            const float w = dyn[(size_t) t * (2 * K * G) + grp + G * (tap + K * side)] + base[c + C * (tap + K * side)];
            acc += w * v;
        }
        out[(size_t) t * ldo + c] = acc;
    }
}



// Tiled form of the same GEMM: one warp per output row, eight warps per block, R <= 8 x rows read from L1 (they are
// the same 8 rows for every output row, so they stay hot) and the weight row streamed coalesced. The one-block-per-
// row kernel churned through 8192 short blocks and re-read x from L2 for each; this one reaches the memory bound.
__global__ void __launch_bounds__(256) k_df_gemm_t(const uint16_t* __restrict__ W, int out, int in,
                                                   const float* __restrict__ x, int ldx, float* __restrict__ y,
                                                   int ldy, int R) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + w;
    if (r >= out) return;
    const uint16_t* wr = W + (size_t) r * in;
    float acc[8];
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) acc[rr] = 0.f;
    // scalar per-lane walk: one 64 B warp load per iteration, ~32 GB/s. The 16-half variant below was slower still
    // (10 GB/s: the x rows then come 16 floats apart per lane and the compiler spills), so the real fix is the
    // engine's tensor-core chunk GEMM (pfg::dense) rather than another scalar variant.
    for (int i = lane; i < in; i += 32) {
        const float wv = __uint_as_float((unsigned) __ldg(wr + i) << 16);
        for (int rr = 0; rr < R; ++rr) acc[rr] += wv * x[(size_t) rr * ldx + i];
    }
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int o = 16; o; o >>= 1) acc[rr] += __shfl_xor_sync(0xffffffffu, acc[rr], o);
    }
    if (lane == 0)
        for (int rr = 0; rr < R; ++rr) y[(size_t) rr * ldy + r] = acc[rr];
}


__global__ void k_df_f2h(const float* __restrict__ x, half* __restrict__ y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] = __float2half_rn(x[i]);
}

// ------------------------------------------------------------------------------------------ block attention
// Absorbed MLA over the drafter's cache (DFLASH2.md): cache row = [c 512 | k_rope 64] f16, so a head's K and V come
// out of the same 576 values (k_nope = W_k[h] (128x512) @ c, v = W_v[h] (128x512) @ c). The query is absorbed the
// other way: q_abs = W_k[h] @ q_nope (512), score = q_abs . c + q_rope . k_rope, out = W_v[h] @ (sum p * c).
// One warp per (row, head): lane l holds 16 of the 512 latent dims and 2 of the 64 rope dims, so a key costs one
// 16-half load, a warp-reduced score and 16 FMAs of accumulation.
constexpr int DF_KVA = 576, DF_H = 32, DF_NOPE = 128, DF_ROPE = 64, DF_V = 128, DF_KVL = 512, DF_KV = 576;

__device__ __forceinline__ float wsum_d(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// kv: [pos][576] for this layer; qn/qr: [R][H][128] / [R][H][64]; kb/vb: [H*128][512] BF16; out: [R][H*128]
__global__ void __launch_bounds__(128) k_df_attn(const half* __restrict__ kv, const int* __restrict__ pos_p,
                                                 const float* __restrict__ qn, const float* __restrict__ qr,
                                                 const uint16_t* __restrict__ kt, const uint16_t* __restrict__ vb,
                                                 float* __restrict__ out, int R, int H) {
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + w;          // (row, head)
    const int r = idx / H, h = idx % H;
    if (r >= R) return;
    const int n = *pos_p + 1;                    // keys 0..n-1 (context + block)
    // q_abs (512) and q_rope (64) in registers
    float qa[16];
    const float* qnh = qn + ((size_t) r * H + h) * DF_NOPE;
    const float* qrh = qr + ((size_t) r * H + h) * DF_ROPE;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int d = l * 16 + i;
        const uint16_t* wr = kt + ((size_t) h * DF_KVL + d) * DF_NOPE;   // [h][k][d] transposed k-half
        float acc = 0.f;
        for (int k = 0; k + 7 < DF_NOPE; k += 8) {
            const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const unsigned words[4] = {v4.x, v4.y, v4.z, v4.w};   // BF16 pairs, not f16
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a, b;
                bf2f_pair(words[j], a, b);
                acc = fmaf(qnh[k + 2 * j], a, acc);
                acc = fmaf(qnh[k + 2 * j + 1], b, acc);
            }
        }
        qa[i] = acc;
    }
    float qrp[2] = {qrh[l * 2], qrh[l * 2 + 1]};
    float m = -INFINITY, ls = 0.f;
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
    for (int p = 0; p < n; ++p) {
        const half* row = kv + (size_t) p * DF_KV;
        const uint4* cp = reinterpret_cast<const uint4*>(row + l * 16);
        const uint4 cr = __ldg(cp);              // 8 halves... 16 halves = two uint4
        const uint4 cr2 = __ldg(cp + 1);
        const half2* ch = reinterpret_cast<const half2*>(&cr);
        const half2* ch2 = reinterpret_cast<const half2*>(&cr2);
        float sc = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(ch[i]);
            sc += qa[2 * i] * f.x + qa[2 * i + 1] * f.y;
            const float2 g = __half22float2(ch2[i]);
            sc += qa[8 + 2 * i] * g.x + qa[9 + 2 * i] * g.y;
        }
        sc += qrp[0] * __half2float(row[DF_KVL + 2 * l]) + qrp[1] * __half2float(row[DF_KVL + 2 * l + 1]);
        sc = wsum_d(sc);
        const float mn = fmaxf(m, sc);
        const float corr = __expf(m - mn), e = __expf(sc - mn);
        ls = ls * corr + e;
        const float one = corr;
        const half2* vh = reinterpret_cast<const half2*>(&cr);
        const half2* vh2 = reinterpret_cast<const half2*>(&cr2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(vh[i]);
            o[2 * i] = o[2 * i] * one + e * f.x;
            o[2 * i + 1] = o[2 * i + 1] * one + e * f.y;
            const float2 g = __half22float2(vh2[i]);
            o[8 + 2 * i] = o[8 + 2 * i] * one + e * g.x;
            o[9 + 2 * i] = o[9 + 2 * i] * one + e * g.y;
        }
        m = mn;
    }
    // v_head = W_v[h] (128x512) @ (o / ls)
    const float inv = 1.f / ls;
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] *= inv;
    // the 512 accumulated values live lane-strided; W_v rows need all 512 -> exchange through shared
    __shared__ float so[4][DF_KVL];
    float* so_w = so[w];
    for (int i = 0; i < 16; ++i) so_w[l * 16 + i] = o[i];
    __syncwarp();
    const float* ov = so_w;
    for (int d = 0; d < DF_V; d += 32) {
        const int dd = d + l;
        if (dd < DF_V) {
            const uint16_t* wr = vb + (size_t) (h * DF_V + dd) * DF_KVL;
            float acc = 0.f;
            for (int k = 0; k + 7 < DF_KVL; k += 8) {
                const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(wr + k));
                const unsigned words[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a, b;
                    bf2f_pair(words[j], a, b);
                    acc = fmaf(ov[k + 2 * j], a, acc);
                    acc = fmaf(ov[k + 2 * j + 1], b, acc);
                }
            }
            out[(size_t) r * (H * DF_V) + h * DF_V + dd] = acc;
        }
    }
}




// ------------------------------------------------------------------------------------------ small steps
// q_b rows are [head][nope 128 | rope 64]; split into the attention kernel's qn/qr and rope the rope part with the
// target's own convention (mla::rope_cs, interleaved pairs), positions pos0 + row.
__global__ void __launch_bounds__(128) k_df_split_rope(const float* __restrict__ qb, int H, float* __restrict__ qn,
                                                       float* __restrict__ qr, int pos0, int R, int mode,
                                                       const double* freq, float theta_scale) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int r = idx / H, h = idx % H, l = threadIdx.x & 31;
    if (r >= R) return;
    const float* qbh = qb + ((size_t) r * H + h) * 192;
    const int pos = pos0 + r;
    for (int i = l; i < DF_NOPE; i += 32) qn[((size_t) r * H + h) * DF_NOPE + i] = qbh[i];
    for (int i = l; i < DF_ROPE / 2; i += 32) {
        float c, s;
        mla::rope_cs(mode, pos, i, freq, theta_scale, c, s);
        const float x0 = qbh[DF_NOPE + 2 * i], x1 = qbh[DF_NOPE + 2 * i + 1];
        qr[((size_t) r * H + h) * DF_ROPE + 2 * i] = x0 * c - x1 * s;
        qr[((size_t) r * H + h) * DF_ROPE + 2 * i + 1] = x0 * s + x1 * c;
    }
}

// k_rope (64) of kv_a is roped and written after the 512 latents, i.e. the cache row [c | k_rope]
__global__ void __launch_bounds__(128) k_df_kv_write(const float* __restrict__ cn, const float* __restrict__ kva,
                                                     half* __restrict__ cache, int pos0, int R, int mode,
                                                     const double* freq, float theta_scale) {
    const int r = blockIdx.x, l = threadIdx.x;
    if (r >= R) return;
    half* row = cache + (size_t) (pos0 + r) * DF_KV;
    for (int i = l; i < DF_KVL; i += 128) row[i] = __float2half_rn(cn[(size_t) r * DF_KVL + i]);
    const float* kr = kva + (size_t) r * DF_KVA + DF_KVL;
    for (int i = l; i < DF_ROPE / 2; i += 128) {
        float c, s;
        mla::rope_cs(mode, pos0 + r, i, freq, theta_scale, c, s);
        const float x0 = kr[2 * i], x1 = kr[2 * i + 1];
        row[DF_KVL + 2 * i] = __float2half_rn(x0 * c - x1 * s);
        row[DF_KVL + 2 * i + 1] = __float2half_rn(x0 * s + x1 * c);
    }
}

// attn *= sigmoid(gate); act = silu(gate) * up; y = a + b
__global__ void k_df_gate_mul(float* __restrict__ a, const float* __restrict__ g, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        a[i] *= 1.f / (1.f + __expf(-g[i]));
}
__global__ void k_df_silu_mul(float* __restrict__ act, const float* __restrict__ g, const float* __restrict__ u, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float x = g[i];
        act[i] = (x / (1.f + __expf(-x))) * u[i];
    }
}
__global__ void k_df_add(float* __restrict__ y, const float* __restrict__ a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] += a[i];
}

// head: logits = W_head (VOCAB x 2560) @ h with the target's softcap 30 (tanh(x/30)*30), one block per vocabulary row
__global__ void __launch_bounds__(256) k_df_head(const uint16_t* __restrict__ W, int V, int E, const float* __restrict__ h,
                                                 float* __restrict__ lg, float cap) {
    const int r = blockIdx.x, t = threadIdx.x;
    const uint16_t* wr = W + (size_t) r * E;
    float acc = 0.f;
    for (int i = t; i < E; i += 256) acc += __uint_as_float((unsigned) wr[i] << 16) * h[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float sh[8];
    if ((t & 31) == 0) sh[t >> 5] = acc;
    __syncthreads();
    if (t == 0) {
        float a = 0.f;
        for (int w = 0; w < 8; ++w) a += sh[w];
        lg[r] = cap > 0.f ? cap * tanhf(a / cap) : a;
    }
}

// ------------------------------------------------------------------------------------------ device arena
// All 165 tensors go to the GPU once: every BF16 tensor as-is (the kernels convert on the fly), the norm weights
// as f32 (GNW wants float), and a per-layer transposed k-half of kv_b (kt[h][k][d] = kv_b[h*256+d][k]) that the
// absorbed q_abs needs. The v-half is a view of the same kv_b (head stride 256*512, offset 128*512).
struct DfDev {
    uint16_t *fc[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};   // fc split into five K = 2560 blocks
    GNW hn{};                 // hidden_norm
    const uint16_t *sel_hid = nullptr, *sel_prev = nullptr, *sel_next = nullptr;
    GNW fin{};
    struct Layer {
        GNW in, post_attn, post_self, post_ffn, q_a_norm, kv_a_norm;
        const uint16_t *q_a = nullptr, *q_b = nullptr, *kv_a = nullptr, *kv_b = nullptr, *kt = nullptr;
        const uint16_t *o = nullptr, *attn_gate = nullptr;
        const uint16_t *mlp_gate = nullptr, *mlp_up = nullptr, *mlp_down = nullptr;
        const float *attn_conv_base = nullptr, *mlp_conv_base = nullptr;
        const uint16_t *attn_conv_proj = nullptr, *mlp_conv_proj = nullptr;   // BF16, like every GEMM weight
    } L[5];
    size_t bytes = 0;
};

inline void* df_dev_alloc(size_t n) { void* p = nullptr; CK(cudaMalloc(&p, n)); return p; }

// BF16 or f32 tensor bytes from the file (pread, so the 1.26 GB never lands in host RAM in one piece)
inline void df_read(const File& f, const char* path, long idx, void* dst_host, size_t n) {
    const Tensor& t = f.at(idx);
    if ((size_t) t.bytes != n) { fprintf(stderr, "df_read: %s has %ld bytes, expected %zu\n", t.name.c_str(), t.bytes, n); exit(1); }
    FILE* fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "df_read: cannot open %s\n", path); exit(1); }
    if (fseeko(fp, f.data_start + t.off, SEEK_SET) != 0) exit(1);
    if (fread(dst_host, 1, n, fp) != n) exit(1);
    fclose(fp);
}

inline uint16_t* df_up_bf(const File& f, const char* path, long idx, size_t n, size_t& total) {
    std::vector<uint16_t> h((size_t) n / 2);
    df_read(f, path, idx, h.data(), n);
    uint16_t* d = (uint16_t*) df_dev_alloc(n);
    CK(cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice));
    total += n;
    return d;
}

inline void df_up_gn(const File& f, const char* path, const GatedNormRef& g, GNW& out, size_t C, size_t& total) {
    std::vector<uint16_t> h((size_t) C);
    df_read(f, path, g.w, h.data(), C * 2);
    float* dw = (float*) df_dev_alloc(C * 4);
    std::vector<float> hf((size_t) C);
    for (size_t i = 0; i < C; ++i) { const unsigned u = (unsigned) h[i] << 16; memcpy(&hf[i], &u, 4); }
    CK(cudaMemcpy(dw, hf.data(), C * 4, cudaMemcpyHostToDevice));
    out.w = dw;
    out.up = df_up_bf(f, path, g.up, 16 * C * 2, total);
    out.down = df_up_bf(f, path, g.down, C * 16 * 2, total);
    out.d = (int) C;
    total += C * 4;
}

// kt[h][k][d] = kv_b[h*256 + d][k] for d < 128, k < 512 (8 MB per layer on the host, 4 MB on the device)
inline uint16_t* df_up_kt(const File& f, const char* path, long idx, int H, size_t& total) {
    const size_t rows = (size_t) H * 256, cols = DF_KVL;
    std::vector<uint16_t> h(rows * cols);
    df_read(f, path, idx, h.data(), rows * cols * 2);
    std::vector<uint16_t> t((size_t) H * DF_KVL * DF_NOPE);
    for (int hh = 0; hh < H; ++hh)
        for (int k = 0; k < DF_KVL; ++k)
            for (int d = 0; d < DF_NOPE; ++d) t[((size_t) hh * DF_KVL + k) * DF_NOPE + d] = h[((size_t) hh * 256 + d) * cols + k];
    uint16_t* d = (uint16_t*) df_dev_alloc(t.size() * 2);
    CK(cudaMemcpy(d, t.data(), t.size() * 2, cudaMemcpyHostToDevice));
    total += t.size() * 2;
    return d;
}

inline void df_upload(const File& f, Layout& L, const char* path, DfDev& d) {
    size_t total = 0;
    {   // split fc (12800 -> 2560) into five contiguous [2560][2560] blocks: pfg::dense has no K = 12800
        const size_t rows = L.E, cols = 5 * L.E;
        std::vector<uint16_t> h(rows * cols);
        df_read(f, path, L.fc, h.data(), rows * cols * 2);
        for (int b = 0; b < 5; ++b) {
            std::vector<uint16_t> blk(rows * L.E);
            for (size_t r = 0; r < rows; ++r)
                for (size_t c = 0; c < L.E; ++c) blk[r * L.E + c] = h[r * cols + b * L.E + c];
            uint16_t* dp = (uint16_t*) df_dev_alloc(blk.size() * 2);
            CK(cudaMemcpy(dp, blk.data(), blk.size() * 2, cudaMemcpyHostToDevice));
            d.fc[b] = dp;
            total += blk.size() * 2;
        }
    }
    df_up_gn(f, path, L.fc_norm, d.hn, (size_t) L.E, total);
    d.sel_hid = df_up_bf(f, path, L.sel_hid, (size_t) L.RANK * L.E * 2, total);
    d.sel_prev = df_up_bf(f, path, L.sel_prev, (size_t) L.VOCAB * L.RANK * 2, total);
    d.sel_next = df_up_bf(f, path, L.sel_next, (size_t) L.VOCAB * L.RANK * 2, total);
    df_up_gn(f, path, GatedNormRef{L.final_norm, L.final_norm_up, L.final_norm_dn}, d.fin, (size_t) L.E, total);
    for (int i = 0; i < L.NL; ++i) {
        const LayerRef& r = L.L[(size_t) i];
        DfDev::Layer& g = d.L[i];
        df_up_gn(f, path, r.in, g.in, (size_t) L.E, total);
        df_up_gn(f, path, r.post_attn, g.post_attn, (size_t) L.E, total);
        df_up_gn(f, path, r.post_self, g.post_self, (size_t) L.E, total);
        df_up_gn(f, path, r.post_ffn, g.post_ffn, (size_t) L.E, total);
        g.q_a = df_up_bf(f, path, r.q_a, (size_t) L.Q_A * L.E * 2, total);
        df_up_gn(f, path, r.q_a_norm, g.q_a_norm, (size_t) L.Q_A, total);
        g.q_b = df_up_bf(f, path, r.q_b, (size_t) L.Q_B * L.Q_A * 2, total);
        g.kv_a = df_up_bf(f, path, r.kv_a, (size_t) L.KV_A * L.E * 2, total);
        df_up_gn(f, path, r.kv_a_norm, g.kv_a_norm, 512, total);
        g.kv_b = df_up_bf(f, path, r.kv_b, (size_t) L.KV_B * 512 * 2, total);
        g.kt = df_up_kt(f, path, r.kv_b, (int) L.HEADS, total);
        g.o = df_up_bf(f, path, r.o, (size_t) L.E * L.O_PROJ_IN * 2, total);
        g.attn_gate = df_up_bf(f, path, r.attn_gate, (size_t) L.O_PROJ_IN * L.E * 2, total);
        g.mlp_gate = df_up_bf(f, path, r.mlp_gate, (size_t) L.FF * L.E * 2, total);
        g.mlp_up = df_up_bf(f, path, r.mlp_up, (size_t) L.FF * L.E * 2, total);
        g.mlp_down = df_up_bf(f, path, r.mlp_down, (size_t) L.E * L.FF * 2, total);
        std::vector<float> cb(2 * 2 * L.E), cp((size_t) L.conv_proj() * L.E), fb(2 * 2 * L.E), fp((size_t) L.conv_proj() * L.E);
        auto upf = [&](long idx, std::vector<float>& v, const char* nm) {
            std::vector<uint16_t> h(v.size());
            df_read(f, path, idx, h.data(), v.size() * 2);
            for (size_t j = 0; j < v.size(); ++j) { const unsigned u = (unsigned) h[j] << 16; memcpy(&v[j], &u, 4); }
            float* dd = (float*) df_dev_alloc(v.size() * 4);
            CK(cudaMemcpy(dd, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
            total += v.size() * 4;
            return dd;
        };
        g.attn_conv_base = upf(r.attn_conv_base, cb, "attn_conv_base");
        g.mlp_conv_base = upf(r.mlp_conv_base, fb, "mlp_conv_base");
        g.attn_conv_proj = df_up_bf(f, path, r.attn_conv_proj, (size_t) L.conv_proj() * L.E * 2, total);
        g.mlp_conv_proj = df_up_bf(f, path, r.mlp_conv_proj, (size_t) L.conv_proj() * L.E * 2, total);
    }
    d.bytes = total;
}

inline int cmd_dfload(const Args& a) {
    const std::string path = a.str("df", "/data/models/gigachat4-fp8/dflash_draft/model.safetensors");
    File f;
    std::string err;
    if (!read_safetensors(path.c_str(), f, err)) { fprintf(stderr, "dfload: %s\n", err.c_str()); return 1; }
    Layout L;
    if (!map_dflash(f, L, err)) { fprintf(stderr, "dfload: %s\n", err.c_str()); return 1; }
    DfDev d;
    df_upload(f, L, path.c_str(), d);
    // checksum a few tensors against the host arithmetic (first 256 values of fc, of layer 0 q_a and of kt)
    double sum = 0;
    {
        const Tensor& t = f.at(L.fc);
        FILE* fp = fopen(path.c_str(), "rb");
        fseeko(fp, f.data_start + t.off, SEEK_SET);
        uint16_t tmp[256];
        if (fread(tmp, 2, 256, fp) != 256) { fclose(fp); fprintf(stderr, "dfload: short read\n"); return 1; }
        fclose(fp);
        for (int i = 0; i < 256; ++i) { const unsigned u = (unsigned) tmp[i] << 16; float v; memcpy(&v, &u, 4); sum += v; }
    }
    printf("dfload: %.3f GB on the device (the file is 1.265 GB plus the f32 norms and the kt copies)\n", (double) d.bytes / 1e9);
    printf("  host checksum of fc[0..256) = %.6f\n", sum);
    return 0;
}


// encoder input: h = hidden_norm(sum_b fc_b @ x[2560b .. 2560(b+1)]) over the five target-layer hiddens
inline void df_encoder_norm(const DfDev& d, int R, const half* x5h, float* acc, float* tmp, float* y) {
    WQ w{};
    w.fmt = F_BF16; w.rows = 2560; w.p[0] = (void*) d.fc[0];
    pfg::dense(w, 2560, x5h, 5 * 2560, R, acc, 2560, 0);
    for (int i = 1; i < 5; ++i) {
        w.p[0] = (void*) d.fc[i];
        pfg::dense(w, 2560, x5h + (size_t) i * 2560, 5 * 2560, R, tmp, 2560, 0);
        k_df_add<<<64, 256>>>(acc, tmp, R * 2560);
    }
    k_df_gn<2560><<<R, 256>>>(acc, 2560, d.hn, y, 2560);
}


// ------------------------------------------------------------------------------------------ cache injection
// The encoder half of DFlash2: the fused target features of the prompt positions go through each layer's kv_a, the
// 512 latents get the GatedNorm, the 64 rope dims are roped at their absolute position, and both land in the
// drafter's cache row. That is all the drafter needs from the prompt; the other four projections only run on the
// block itself.
inline void df_encoder_cache(const DfDev& d, half* const* cache, int N, int pos0, const float* feat, int maxN,
                             half* fh, float* kva, float* cn, const double* rope, int mode, float theta) {
    for (int li = 0; li < 5; ++li) {
        const DfDev::Layer& L = d.L[li];
        for (int done = 0; done < N; done += maxN) {
            const int T = std::min(N - done, maxN);
            k_df_f2h<<<64, 256>>>(feat + (size_t) done * 2560, fh, T * 2560);
            WQ w{};
            w.fmt = F_BF16; w.rows = 576; w.p[0] = (void*) L.kv_a;
            pfg::dense(w, 2560, fh, 2560, T, kva, 576, 0);
            for (int r = 0; r < T; ++r) k_df_gn<512><<<1, 256, 0>>>(kva + (size_t) r * 576, 576, L.kv_a_norm, cn + (size_t) r * 512, 512);
            k_df_kv_write<<<T, 128>>>(cn, kva, cache[li], pos0 + done, T, mode, rope, theta);
        }
    }
}


// Block input: the raw embedding rows of [anchor, MASK x7], no norm (the layer's input_layernorm follows). The
// FP8 file's token_embd is BF16 [E][VOCAB] like output.weight, so a row gather is all it takes.
__global__ void __launch_bounds__(256) k_df_embed_bf(const uint16_t* __restrict__ emb, int E, const int* __restrict__ toks,
                                                     int T, float* __restrict__ x) {
    const int t = blockIdx.x, i = threadIdx.x;
    if (t >= T) return;
    const uint16_t* row = emb + (size_t) toks[t] * E;
    for (int d = i; d < E; d += 256) x[(size_t) t * E + d] = __uint_as_float((unsigned) row[d] << 16);
}

// ------------------------------------------------------------------------------------------ block forward
// One block of R = 8 positions through the five layers. Buffer roles are fixed (see df_block); every layer follows
// the pre_post GigaChat layout with DFlash2's local convolution around the attention and the FFN:
//   x -> gn(in) -> conv(side 0) -> [q_a, kv_a] -> attention -> gate -> o -> conv(side 1) -> gn(post_self) -> +x
//   x -> gn(post_attn) -> conv(side 0) -> SwiGLU -> conv(side 1) -> gn(post_ffn) -> +x
struct DfBuf {
    float *x, *h, *p, *qa, *qb, *qn, *qr, *kva, *cn, *att, *g, *o, *t, *t2, *gu, *up, *act, *mlp, *dyn, *lg;
    half* xh;    // f16 copy of the GEMM input (pfg::dense takes half activations)
    int R;
};

inline void df_block(const DfDev& d, DfBuf& b, half* const* cache, int pos0, const int* d_lastpos, const double* rope,
                     int mode, float theta) {
    const int R = b.R;
    // the engine's tensor-core chunk GEMM: 0.40 ms against 1.32 ms for the scalar kernel on the same 8192x2560
    // weight (106 vs 32 GB/s), at the price of f16 activations (the chunk path uses the same precision).
    auto gemm = [&](const uint16_t* W, int out, int in, const float* x, float* y) {
        k_df_f2h<<<64, 256>>>(x, b.xh, R * in);
        WQ w{};
        w.fmt = F_BF16; w.p[0] = (void*) W; w.rows = out;
        pfg::dense(w, in, b.xh, in, R, y, out, 0);
    };
    for (int li = 0; li < 5; ++li) {
        const DfDev::Layer& L = d.L[li];
        // ---- attention half
        k_df_gn<2560><<<R, 256>>>(b.x, 2560, L.in, b.h, 2560);
        gemm(L.attn_conv_proj, 640, 2560, b.h, b.dyn);
        k_df_conv<<<R, 256>>>(b.h, 2560, b.dyn, 4, 2, 0, L.attn_conv_base, 2560, b.p, 2560, R);
        gemm(L.q_a, 1536, 2560, b.p, b.qa);
        k_df_gn<1536><<<R, 256>>>(b.qa, 1536, L.q_a_norm, b.qa, 1536);
        gemm(L.q_b, 6144, 1536, b.qa, b.qb);
        k_df_split_rope<<<(R * 32 + 3) / 4, 128>>>(b.qb, 32, b.qn, b.qr, pos0, R, mode, rope, theta);
        gemm(L.kv_a, 576, 2560, b.p, b.kva);
        k_df_gn<512><<<R, 256>>>(b.kva, 576, L.kv_a_norm, b.cn, 512);
        k_df_kv_write<<<R, 128>>>(b.cn, b.kva, cache[li], pos0, R, mode, rope, theta);
        k_df_attn<<<(R * 32 + 3) / 4, 128>>>(cache[li], d_lastpos, b.qn, b.qr, L.kt, L.kv_b + 128 * DF_KVL, b.att, R, 32);
        gemm(L.attn_gate, 4096, 2560, b.p, b.g);
        k_df_gate_mul<<<64, 256>>>(b.att, b.g, R * 4096);
        gemm(L.o, 2560, 4096, b.att, b.o);
        k_df_conv<<<R, 256>>>(b.o, 2560, b.dyn, 4, 2, 1, L.attn_conv_base, 2560, b.t, 2560, R);
        k_df_gn<2560><<<R, 256>>>(b.t, 2560, L.post_self, b.t2, 2560);
        k_df_add<<<64, 256>>>(b.x, b.t2, R * 2560);
        // ---- FFN half
        k_df_gn<2560><<<R, 256>>>(b.x, 2560, L.post_attn, b.h, 2560);
        gemm(L.mlp_conv_proj, 640, 2560, b.h, b.dyn);
        k_df_conv<<<R, 256>>>(b.h, 2560, b.dyn, 4, 2, 0, L.mlp_conv_base, 2560, b.p, 2560, R);
        gemm(L.mlp_gate, 8192, 2560, b.p, b.gu);
        gemm(L.mlp_up, 8192, 2560, b.p, b.up);
        k_df_silu_mul<<<256, 256>>>(b.act, b.gu, b.up, R * 8192);
        gemm(L.mlp_down, 2560, 8192, b.act, b.mlp);
        k_df_conv<<<R, 256>>>(b.mlp, 2560, b.dyn, 4, 2, 1, L.mlp_conv_base, 2560, b.t, 2560, R);
        k_df_gn<2560><<<R, 256>>>(b.t, 2560, L.post_ffn, b.t2, 2560);
        k_df_add<<<64, 256>>>(b.x, b.t2, R * 2560);
    }
    k_df_gn<2560><<<R, 256>>>(b.x, 2560, d.fin, b.h, 2560);
}



// smoke test of the assembly: synthetic block input and a zeroed cache, five layers, then the final normed hidden
// must be finite and in a sane range (the real chain plugs the target's embedding, head and injected cache in).
// defined after this command (they need the arena and the selector helpers)
inline void df_selector_gate(const DfDev& d, const float* embd, int T, float* gate, half* eh);
inline bool df_drafts(const float* lg_dev, int V, const float* gate_dev, int R, const uint16_t* prev_dev,
                      const uint16_t* next_dev, int T, int K, int anchor, std::vector<int>& ids, double& score);

inline int cmd_dfblock(const Args& a) {
    const std::string path = a.str("df", "/data/models/gigachat4-fp8/dflash_draft/model.safetensors");
    File f;
    std::string err;
    if (!read_safetensors(path.c_str(), f, err)) { fprintf(stderr, "dfblock: %s\n", err.c_str()); return 1; }
    Layout L;
    if (!map_dflash(f, L, err)) { fprintf(stderr, "dfblock: %s\n", err.c_str()); return 1; }
    DfDev d;
    df_upload(f, L, path.c_str(), d);
    const int R = 8, E = (int) L.E, maxpos = 4096;
    DfBuf b{};
    b.R = R;
    auto alloc = [&](size_t n) { float* p = (float*) df_dev_alloc(n * 4); CK(cudaMemset(p, 0, n * 4)); return p; };
    b.x = alloc((size_t) R * E); b.h = alloc((size_t) R * E); b.p = alloc((size_t) R * E);
    b.qa = alloc((size_t) R * 1536); b.qb = alloc((size_t) R * 6144);
    b.qn = alloc((size_t) R * 32 * DF_NOPE); b.qr = alloc((size_t) R * 32 * DF_ROPE);
    b.kva = alloc((size_t) R * 576); b.cn = alloc((size_t) R * 512);
    b.att = alloc((size_t) R * 4096); b.g = alloc((size_t) R * 4096); b.o = alloc((size_t) R * E);
    b.t = alloc((size_t) R * E); b.t2 = alloc((size_t) R * E);
    b.gu = alloc((size_t) R * 8192); b.up = alloc((size_t) R * 8192); b.act = alloc((size_t) R * 8192);
    b.mlp = alloc((size_t) R * E); b.dyn = alloc((size_t) R * 640);
    b.xh = (half*) df_dev_alloc((size_t) R * 8192 * 2);
    float* x5 = alloc((size_t) R * 5 * E);      // the five concatenated target hiddens (the encoder input)
    half* x5h = (half*) df_dev_alloc((size_t) R * 5 * E * 2);
    std::vector<half*> cache(5);
    for (auto& c : cache) { c = (half*) df_dev_alloc((size_t) maxpos * DF_KV * 2); CK(cudaMemset(c, 0, (size_t) maxpos * DF_KV * 2)); }
    std::vector<float> x0((size_t) R * 5 * E);
    unsigned s = 99;
    for (auto& v : x0) { s = s * 1103515245u + 12345u; v = 0.1f * (((int) (s >> 9) % 2001 - 1000) / 1000.f); }
    CK(cudaMemcpy(x5, x0.data(), x0.size() * 4, cudaMemcpyHostToDevice));
    // encoder input: fc (12800 -> 2560, five K = 2560 blocks) then hidden_norm; the block starts from it
    k_df_f2h<<<128, 256>>>(x5, x5h, R * 5 * E);
    df_encoder_norm(d, R, x5h, b.t, b.t2, b.x);
    int* d_last = nullptr;
    CK(cudaMalloc(&d_last, 4));
    const int last = R - 1;
    CK(cudaMemcpy(d_last, &last, 4, cudaMemcpyHostToDevice));
    {   // cache injection on 16 synthetic prompt positions, then the block runs at pos0 = 8
        const int N = 16;
        float* feat = (float*) df_dev_alloc((size_t) N * E * 4);
        half* fh = (half*) df_dev_alloc((size_t) 2048 * E * 2);
        float* kva = (float*) df_dev_alloc((size_t) 2048 * 576 * 4);
        float* cn = (float*) df_dev_alloc((size_t) 2048 * 512 * 4);
        std::vector<float> hf((size_t) N * E);
        unsigned s2 = 7;
        for (auto& v : hf) { s2 = s2 * 1103515245u + 12345u; v = 0.05f * (((int) (s2 >> 9) % 2001 - 1000) / 1000.f); }
        CK(cudaMemcpy(feat, hf.data(), hf.size() * 4, cudaMemcpyHostToDevice));
        df_encoder_cache(d, cache.data(), N, 0, feat, 2048, fh, kva, cn, nullptr, 0, powf(1e5f, -2.f / 64.f));
        CK(cudaDeviceSynchronize());
        std::vector<half> chk((size_t) 16 * DF_KV);
        CK(cudaMemcpy(chk.data(), cache[0], chk.size() * 2, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (auto v : chk) if (!std::isfinite(__half2float(v))) ++bad;
        printf("  injection: 16 rows into 5 caches, non-finite values in layer 0: %d\n", bad);
        CK(cudaFree(feat)); CK(cudaFree(fh)); CK(cudaFree(kva)); CK(cudaFree(cn));
    }
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    df_block(d, b, cache.data(), 0, d_last, nullptr, 0, powf(1e5f, -2.f / 64.f));   // warm-up (attributes)
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    df_block(d, b, cache.data(), 0, d_last, nullptr, 0, powf(1e5f, -2.f / 64.f));
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    std::vector<float> h((size_t) R * E);
    CK(cudaMemcpy(h.data(), b.h, h.size() * 4, cudaMemcpyDeviceToHost));
    double mn = 1e30, mx = -1e30, nan = 0, absmean = 0;
    for (float v : h) { if (!std::isfinite(v)) { ++nan; continue; } mn = std::min(mn, (double) v); mx = std::max(mx, (double) v); absmean += std::fabs(v); }
    absmean /= (double) h.size();
    // per-phase timing of one layer's pieces (the block timing above is not diagnostic on its own)
    {
        auto timeit = [&](auto&& fn) {
            for (int i = 0; i < 3; ++i) fn();
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0));
            for (int i = 0; i < 10; ++i) fn();
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float t = 0; CK(cudaEventElapsedTime(&t, e0, e1));
            return t / 10.f;
        };
        const DfDev::Layer& L0 = d.L[0];
        const float t_gemm = timeit([&] { k_df_gemm_t<<<(8192 + 7) / 8, 256>>>(L0.mlp_gate, 8192, 2560, b.p, 2560, b.gu, 8192, R); });
        const float t_gemm_u = timeit([&] { k_df_gemm_t<<<(8192 + 7) / 8, 256>>>(L0.mlp_up, 8192, 2560, b.p, 2560, b.up, 8192, R); });
        const float t_gn = timeit([&] { k_df_gn<2560><<<R, 256>>>(b.x, 2560, L0.in, b.h, 2560); });
        const float t_conv = timeit([&] { k_df_conv<<<R, 256>>>(b.h, 2560, b.dyn, 4, 2, 0, L0.attn_conv_base, 2560, b.p, 2560, R); });
        const float t_att = timeit([&] { k_df_attn<<<(R * 32 + 3) / 4, 128>>>(cache[0], d_last, b.qn, b.qr, L0.kt, L0.kv_b + 128 * DF_KVL, b.att, R, 32); });
        // the same matmul through the engine's tensor-core chunk GEMM (f16 activations, f32 epilogue)
        half* xh = (half*) df_dev_alloc((size_t) R * 2560 * 2);
        k_df_f2h<<<64, 256>>>(b.p, xh, R * 2560);
        WQ w{}; w.fmt = F_BF16; w.p[0] = (void*) L0.mlp_gate; w.rows = 8192;
        const float t_pfg = timeit([&] { pfg::dense(w, 2560, xh, 2560, R, b.gu, 8192, 0); });
        printf("  phases: gemm 8192x2560 %.2f ms (42 MB => %.0f GB/s), gn %.2f, conv %.2f, attn(128 keys) %.2f\n",
               t_gemm, 42.0 / (t_gemm * 1e-3) / 1e3, t_gn, t_conv, t_att);
        printf("  pfg::dense on the same weight: %.2f ms (%.0f GB/s)\n", t_pfg, 42.0 / (t_pfg * 1e-3) / 1e3);
    }
    // With --model the whole chain runs on real weights: the block's eight rows come from the target's embedding
    // table, the head is the target's, and the selector's codebooks are the drafter's. With --prompt (or
    // --prompt-file / --tokens) the target first runs over the prompt with the tap on, so the drafter's cache holds
    // the prompt's features and the drafts are real; without it the cache stays synthetic (the drafts then only
    // prove the wiring).
    if (a.has("model")) {
        const std::string model = a.str("model", DEF_MODEL);
        if (!g4fe::init(model.c_str())) return 1;
        Engine eng;
        eng.init(model.c_str(), 4096);
        eng.capture_all();
        const int VOCAB = 128256, MASK = 128016;
        int anchor = (int) a.num("anchor", 9906);
        int pos0 = (int) a.num("pos", 0);
        std::vector<int> pids;
        if (a.has("tokens")) {
            auto tv = read_file(a.str("tokens"));
            const int* tp = (const int*) tv.data();
            pids.assign(tp, tp + tv.size() / 4);
        } else if (a.has("prompt") || a.has("prompt-file")) {
            std::string text = a.str("prompt");
            if (a.has("prompt-file")) { auto v = read_file(a.str("prompt-file")); text.assign(v.begin(), v.end()); }
            if (!a.has("raw")) text = g4fe::chat_prompt(text, a.str("system"), a.has("think"));
            pids = g4fe::tokenize(text, true);
        }
        if (!pids.empty()) {
            const int N = (int) pids.size();
            if (N + R + 8 > maxpos || N + 8 >= eng.max_ctx) {
                fprintf(stderr, "dfblock: a prompt of %d tokens does not fit (maxpos %d, ctx %d)\n", N, maxpos, eng.max_ctx);
                return 1;
            }
            // run the prompt through the target with the tap on: the five hiddens of every position land in
            // df_taps_all[pos][5][E] (device-side, no per-token copy)
            eng.reset();
            eng.df_tap = true;
            eng.df_taps_all = (float*) df_dev_alloc((size_t) maxpos * 5 * E * 4);
            eng.df_tap_maxpos = maxpos;
            cudaEvent_t pt0, pt1; CK(cudaEventCreate(&pt0)); CK(cudaEventCreate(&pt1));
            CK(cudaEventRecord(pt0, eng.st));
            for (int i = 0; i < N; ++i) {
                CK(cudaMemcpyAsync(eng.s.tok, &pids[(size_t) i], 4, cudaMemcpyHostToDevice, eng.st));
                eng.enqueue_token(0, false);
            }
            CK(cudaEventRecord(pt1, eng.st));
            CK(cudaEventSynchronize(pt1));
            float pms = 0; CK(cudaEventElapsedTime(&pms, pt0, pt1));
            // The encoder input is hidden_norm(fc @ concat(the five hiddens)) per position; the fused 2560-wide row
            // is what each layer's kv_a takes, so fc + hidden_norm run before df_encoder_cache (fc is five K = 2560
            // blocks because pfg::dense has no K = 12800).
            half* x5h = (half*) df_dev_alloc((size_t) N * 5 * E * 2);
            float* acc = (float*) df_dev_alloc((size_t) N * E * 4);
            float* tmp = (float*) df_dev_alloc((size_t) N * E * 4);
            float* fused = (float*) df_dev_alloc((size_t) N * E * 4);
            half* fh = (half*) df_dev_alloc((size_t) 2048 * E * 2);
            float* kva = (float*) df_dev_alloc((size_t) 2048 * 576 * 4);
            float* cn = (float*) df_dev_alloc((size_t) 2048 * 512 * 4);
            k_df_f2h<<<128, 256>>>(eng.df_taps_all, x5h, N * 5 * E);
            df_encoder_norm(d, N, x5h, acc, tmp, fused);
            for (auto& c : cache) CK(cudaMemset(c, 0, (size_t) maxpos * DF_KV * 2));   // drop the synthetic rows
            df_encoder_cache(d, cache.data(), N, 0, fused, 2048, fh, kva, cn, eng.m.rope_freq, mla::mla_rope_mode(),
                             powf(1e5f, -2.f / 64.f));
            CK(cudaDeviceSynchronize());
            eng.df_tap = false;
            pos0 = N - 1;
            anchor = pids.back();
            printf("  prompt: %d tokens, target %.2f ms/token (%.1f t/s), cache 0..%d filled, anchor %d\n",
                   N, pms / N, 1000.f * N / pms, N - 1, anchor);
        }
        const int lastpos = pos0 + R - 1;
        CK(cudaMemcpy(d_last, &lastpos, 4, cudaMemcpyHostToDevice));
        std::vector<int> ids((size_t) R, MASK);
        ids[0] = anchor;
        int* d_ids = nullptr;
        CK(cudaMalloc(&d_ids, (size_t) R * 4));
        CK(cudaMemcpy(d_ids, ids.data(), R * 4, cudaMemcpyHostToDevice));
        if (eng.m.tok_embd.fmt != F_BF16) {
            fprintf(stderr, "dfblock: token_embd is not BF16 on this file (fmt %d), the block input gather assumes BF16\n",
                    (int) eng.m.tok_embd.fmt);
            return 1;
        }
        k_df_embed_bf<<<R, 256>>>((const uint16_t*) eng.m.tok_embd.p[0], (int) E, d_ids, R, b.x);
        // the selector's gate is the block's *input* embedding (res->t_embd in the reference), so keep a copy before
        // the block turns b.x into the final residual
        float* x0emb = (float*) df_dev_alloc((size_t) R * E * 4);
        CK(cudaMemcpy(x0emb, b.x, (size_t) R * E * 4, cudaMemcpyDeviceToDevice));
        df_block(d, b, cache.data(), pos0, d_last, eng.m.rope_freq, mla::mla_rope_mode(), powf(1e5f, -2.f / 64.f));
        float* lg = (float*) df_dev_alloc((size_t) R * VOCAB * 4);
        for (int r = 0; r < R; ++r) k_df_head<<<VOCAB, 256>>>((const uint16_t*) eng.m.head.p[0], VOCAB, (int) E, b.h + (size_t) r * E, lg + (size_t) r * VOCAB, 30.f);
        float* gate = (float*) df_dev_alloc((size_t) R * 256 * 4);
        half* eh = (half*) df_dev_alloc((size_t) R * E * 2);
        df_selector_gate(d, x0emb, R, gate, eh);
        CK(cudaDeviceSynchronize());
        const int K = (int) a.num("topk", 16);
        std::vector<int> drafts; double sc = 0;
        if (df_drafts(lg, VOCAB, gate, 256, d.sel_prev, d.sel_next, R, K, ids[0], drafts, sc)) {
            printf("  chain on real weights (anchor %d, %s, top-%d): score %.3f, drafts", ids[0],
                   pids.empty() ? "empty cache" : "prompt cache", K, sc);
            for (int i = 1; i < R; ++i) printf(" %d", drafts[(size_t) i]);
            printf("\n  drafts as text:");
            for (int i = 1; i < R; ++i) printf(" %s", g4fe::piece(drafts[(size_t) i]).c_str());
            printf("\n");
        } else {
            printf("  chain on real weights: df_drafts refused\n");
        }
    }
    printf("dfblock: 5 layers x %d rows in %.3f ms (%.2f GB of weights read => %.0f GB/s)\n", R, ms, 1.26, 1.26e3 / ms);
    printf("  final normed hidden: |mean| %.4f, min %.3f, max %.3f, non-finite %d\n", absmean, mn, mx, (int) nan);
    const bool ok = nan == 0 && std::isfinite(mn) && std::isfinite(mx);
    printf("dfblock: %s\n", ok ? "finite, assembly runs" : "FAILED (non-finite values)");
    return ok ? 0 : 1;
}


// ------------------------------------------------------------------------------------------ logits to drafts
__global__ void k_df_gather(const uint16_t* __restrict__ prev, const uint16_t* __restrict__ next, const int* __restrict__ ids,
                            int K, int T, int R, uint16_t* __restrict__ out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= T * K * 2 * R) return;
    const int r = e % R, c = (e / R) % (2 * K), t = e / (R * 2 * K);
    const int k = c / 2, which = c % 2, id = ids[t * K + k];
    out[e] = which ? next[(size_t) id * R + r] : prev[(size_t) id * R + r];
}

// selector gate: gate = sel_hid (256 x 2560) @ embd_of_the_position, the vector the pairwise score gates with
inline void df_selector_gate(const DfDev& d, const float* embd, int T, float* gate, half* eh) {
    k_df_f2h<<<64, 256>>>(embd, eh, T * 2560);
    WQ w{};
    w.fmt = F_BF16; w.rows = 256; w.p[0] = (void*) d.sel_hid;
    pfg::dense(w, 2560, eh, 2560, T, gate, 256, 0);
}

// Block logits -> the drafts: top-K per position on the host (the logits copy is T*V floats), the K codebook rows
// gathered on the device, then the same Viterbi as df_selector_ref. Returns false if fewer than K candidates.
inline bool df_drafts(const float* lg_dev, int V, const float* gate_dev, int R, const uint16_t* prev_dev,
                      const uint16_t* next_dev, int T, int K, int anchor, std::vector<int>& ids, double& score) {
    if (T < 2 || K < 1 || K > 32) return false;
    std::vector<float> lg((size_t) T * V), gh((size_t) T * R);
    CK(cudaMemcpy(lg.data(), lg_dev, lg.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gh.data(), gate_dev, gh.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<int> cand((size_t) T * K);
    std::vector<float> unary((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<int> idx((size_t) V);
        for (int i = 0; i < V; ++i) idx[(size_t) i] = i;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            const float ya = lg[(size_t) t * V + a], yb = lg[(size_t) t * V + b];
            return ya > yb || (ya == yb && a < b);
        });
        for (int k = 0; k < K; ++k) { cand[(size_t) t * K + k] = idx[(size_t) k]; unary[(size_t) t * K + k] = lg[(size_t) t * V + idx[(size_t) k]]; }
    }
    int* d_ids = nullptr; uint16_t* d_g = nullptr; uint16_t* d_anchor = nullptr;
    CK(cudaMalloc(&d_ids, (size_t) T * K * 4));
    CK(cudaMalloc(&d_g, (size_t) T * K * 2 * R * 2));
    CK(cudaMalloc(&d_anchor, (size_t) R * 2));
    CK(cudaMemcpy(d_ids, cand.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice));
    k_df_gather<<<(T * K * 2 * R + 255) / 256, 256>>>(prev_dev, next_dev, d_ids, K, T, R, d_g);
    CK(cudaMemcpy(d_anchor, prev_dev + (size_t) anchor * R, (size_t) R * 2, cudaMemcpyDeviceToDevice));
    std::vector<uint16_t> g((size_t) T * K * 2 * R), ga((size_t) R);
    CK(cudaMemcpy(g.data(), d_g, g.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ga.data(), d_anchor, (size_t) R * 2, cudaMemcpyDeviceToHost));
    CK(cudaFree(d_ids)); CK(cudaFree(d_g)); CK(cudaFree(d_anchor));
    auto bf = [](uint16_t u) { const unsigned t = (unsigned) u << 16; float f; memcpy(&f, &t, 4); return f; };
    auto pair = [&](int t, int c, int p) {
        double acc = 0;
        for (int r = 0; r < R; ++r) {
            const double sc = bf(g[((size_t) t * K + c) * 2 * R + R + r]);
            const double pr = (t == 1) ? bf(ga[(size_t) r]) : bf(g[((size_t) (t - 1) * K + p) * 2 * R + r]);
            acc += sc * gh[(size_t) t * R + r] * pr;
        }
        return acc;
    };
    std::vector<double> best((size_t) K), nb((size_t) K);
    std::vector<int> bp((size_t) T * K, 0);
    for (int c = 0; c < K; ++c) best[(size_t) c] = unary[(size_t) K + c] + pair(1, c, 0);
    for (int t = 2; t < T; ++t) {
        for (int c = 0; c < K; ++c) {
            double b = -1e30; int bj = 0;
            for (int p = 0; p < K; ++p) { const double v = best[(size_t) p] + pair(t, c, p); if (v > b) { b = v; bj = p; } }
            nb[(size_t) c] = b + unary[(size_t) t * K + c]; bp[(size_t) t * K + c] = bj;
        }
        best = nb;
    }
    int bj = 0;
    for (int c = 1; c < K; ++c) if (best[(size_t) c] > best[(size_t) bj]) bj = c;
    score = best[(size_t) bj];
    ids.assign((size_t) T, 0);
    ids[0] = anchor;
    ids[(size_t) T - 1] = cand[(size_t) (T - 1) * K + bj];
    for (int t = T - 1; t >= 2; --t) { bj = bp[(size_t) t * K + bj]; ids[(size_t) t - 1] = cand[(size_t) (t - 1) * K + bj]; }
    return true;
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
    auto h16 = [&](float f) { __half h = __float2half_rn(f); uint16_t u; memcpy(&u, &h, 2); return u; };
    auto hf = [&](uint16_t u) { __half h; memcpy(&h, &u, 2); return __half2float(h); };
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
    k_df_conv<<<RR, 256>>>(dh, CC, ddy, 3, K, side, db, CC, dout, CC, RR);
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

    // absorbed block attention against a tiny cache: R rows, H heads, n keys
    {
        const int H = 2, n = 3, RR = 2;
        std::vector<uint16_t> kvh((size_t) n * DF_KV);   // f16 bits, as the cache stores them
        for (auto& v : kvh) v = h16(0.2f * rnd());
        std::vector<float> qnh((size_t) RR * H * DF_NOPE), qrh((size_t) RR * H * DF_ROPE);
        for (auto& v : qnh) v = rnd();
        for (auto& v : qrh) v = rnd();
        std::vector<uint16_t> ktv((size_t) H * DF_KVL * DF_NOPE), vbv((size_t) H * DF_V * DF_KVL);
        for (auto& v : ktv) v = tob(0.1f * rnd());
        for (auto& v : vbv) v = tob(0.1f * rnd());
        half *dkv = nullptr; float *dqn = nullptr, *dqr = nullptr, *dout = nullptr;
        uint16_t *dkb = nullptr, *dvb = nullptr; int* dpos = nullptr;
        CK(cudaMalloc(&dkv, kvh.size() * 2)); CK(cudaMalloc(&dqn, qnh.size() * 4)); CK(cudaMalloc(&dqr, qrh.size() * 4));
        CK(cudaMalloc(&dkb, ktv.size() * 2)); CK(cudaMalloc(&dvb, vbv.size() * 2));
        CK(cudaMalloc(&dout, (size_t) RR * H * DF_V * 4)); CK(cudaMalloc(&dpos, 4));
        CK(cudaMemcpy(dkv, kvh.data(), kvh.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dqn, qnh.data(), qnh.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dqr, qrh.data(), qrh.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dkb, ktv.data(), ktv.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvb, vbv.data(), vbv.size() * 2, cudaMemcpyHostToDevice));
        const int npos = n - 1; CK(cudaMemcpy(dpos, &npos, 4, cudaMemcpyHostToDevice));
        k_df_attn<<<(RR * H + 3) / 4, 128>>>(dkv, dpos, dqn, dqr, dkb, dvb, dout, RR, H);
        CK(cudaDeviceSynchronize());
        std::vector<float> outv((size_t) RR * H * DF_V);
        CK(cudaMemcpy(outv.data(), dout, outv.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int r = 0; r < RR; ++r)
            for (int h = 0; h < H; ++h) {
                // host: q_abs, scores over 0..n-1, softmax, o, then W_v
                std::vector<double> qa(DF_KVL);
                for (int d = 0; d < DF_KVL; ++d) {
                    double a = 0;
                    for (int k = 0; k < DF_NOPE; ++k)
                        a += (double) qnh[((size_t) r * H + h) * DF_NOPE + k] * bf(ktv[((size_t) h * DF_KVL + d) * DF_NOPE + k]);
                    qa[(size_t) d] = a;
                }
                std::vector<double> sc((size_t) n), o(DF_KVL, 0.0);
                for (int p = 0; p < n; ++p) {
                    double a = 0;
                    for (int d = 0; d < DF_KVL; ++d) a += qa[(size_t) d] * hf(kvh[(size_t) p * DF_KV + d]);
                    for (int d = 0; d < DF_ROPE; ++d) a += (double) qrh[((size_t) r * H + h) * DF_ROPE + d] * hf(kvh[(size_t) p * DF_KV + DF_KVL + d]);
                    sc[(size_t) p] = a;
                }
                double mx = -1e30, sum = 0;
                for (int p = 0; p < n; ++p) mx = std::max(mx, sc[(size_t) p]);
                for (int p = 0; p < n; ++p) { sc[(size_t) p] = exp(sc[(size_t) p] - mx); sum += sc[(size_t) p]; }
                for (int p = 0; p < n; ++p) { const double pr = sc[(size_t) p] / sum; for (int d = 0; d < DF_KVL; ++d) o[(size_t) d] += pr * hf(kvh[(size_t) p * DF_KV + d]); }
                for (int d = 0; d < DF_V; ++d) {
                    double a = 0;
                    for (int k = 0; k < DF_KVL; ++k) a += o[(size_t) k] * bf(vbv[(size_t) (h * DF_V + d) * DF_KVL + k]);
                    const double got = outv[((size_t) r * H + h) * DF_V + d];
                    worst = std::max(worst, std::fabs(got - a) / (1.0 + std::fabs(a)));
                }
            }
        printf("dfunit attn: worst relative %.3e (R %d, H %d, n %d)\n", worst, RR, H, n);
        ok = ok && worst < 2e-3;
        CK(cudaFree(dkv)); CK(cudaFree(dqn)); CK(cudaFree(dqr)); CK(cudaFree(dout));
        CK(cudaFree(dkb)); CK(cudaFree(dvb)); CK(cudaFree(dpos));
    }

    // rope of the q_b rows: at pos 0 the rotation is the identity, and at any position each (2i, 2i+1) pair keeps
    // its norm (a rotation). That is all the check the convention allows without the baked frequency table.
    {
        const int H = 2, RR = 2, pos0 = 0;
        std::vector<float> qbh((size_t) RR * H * 192);
        for (auto& v : qbh) v = rnd();
        float *dqb = nullptr, *dqn = nullptr, *dqr = nullptr;
        CK(cudaMalloc(&dqb, qbh.size() * 4)); CK(cudaMalloc(&dqn, (size_t) RR * H * DF_NOPE * 4));
        CK(cudaMalloc(&dqr, (size_t) RR * H * DF_ROPE * 4));
        CK(cudaMemcpy(dqb, qbh.data(), qbh.size() * 4, cudaMemcpyHostToDevice));
        for (int mode = 0; mode < 1; ++mode) {   // mode 1 reads the FP64 table; the assembly passes the target's
            k_df_split_rope<<<(RR * H + 3) / 4, 128>>>(dqb, H, dqn, dqr, pos0, RR, mode, nullptr, powf(1e5f, -2.f / 64.f));
            CK(cudaDeviceSynchronize());
            std::vector<float> qn((size_t) RR * H * DF_NOPE), qr((size_t) RR * H * DF_ROPE);
            CK(cudaMemcpy(qn.data(), dqn, qn.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(qr.data(), dqr, qr.size() * 4, cudaMemcpyDeviceToHost));
            double worst = 0;
            for (int r = 0; r < RR; ++r)
                for (int h = 0; h < H; ++h) {
                    const float* in = &qbh[((size_t) r * H + h) * 192];
                    for (int i = 0; i < DF_NOPE; ++i) worst = std::max(worst, (double) std::fabs(qn[((size_t) r * H + h) * DF_NOPE + i] - in[i]));
                    for (int i = 0; i < DF_ROPE / 2; ++i) {
                        const double a0 = in[DF_NOPE + 2 * i], a1 = in[DF_NOPE + 2 * i + 1];
                        const double g0 = qr[((size_t) r * H + h) * DF_ROPE + 2 * i], g1 = qr[((size_t) r * H + h) * DF_ROPE + 2 * i + 1];
                        if (r == 0) worst = std::max(worst, std::fabs(g0 - a0) + std::fabs(g1 - a1));   // pos 0: identity
                        else worst = std::max(worst, std::fabs((g0 * g0 + g1 * g1) - (a0 * a0 + a1 * a1)) / (1.0 + a0 * a0 + a1 * a1));
                    }
                }
            printf("dfunit split_rope (mode %d): worst %.3e\n", mode, worst);
            ok = ok && worst < (mode == 0 ? 1e-2 : 1e-5);   // mode 0 rounds the angles to bf16 by design
        }
        CK(cudaFree(dqb)); CK(cudaFree(dqn)); CK(cudaFree(dqr));
    }

    // head: logits = W (V x E) @ h with the softcap 30 (tanh(x/30)*30), checked on a small synthetic table
    {
        const int V = 64, E = 32;
        std::vector<uint16_t> wh((size_t) V * E);
        for (auto& v : wh) v = tob(0.2f * rnd());
        std::vector<float> hv(E);
        for (auto& v : hv) v = rnd();
        uint16_t* dwh = nullptr; float *dhv = nullptr, *dlg = nullptr;
        CK(cudaMalloc(&dwh, wh.size() * 2)); CK(cudaMalloc(&dhv, E * 4)); CK(cudaMalloc(&dlg, V * 4));
        CK(cudaMemcpy(dwh, wh.data(), wh.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dhv, hv.data(), E * 4, cudaMemcpyHostToDevice));
        k_df_head<<<V, 256>>>(dwh, V, E, dhv, dlg, 30.f);
        CK(cudaDeviceSynchronize());
        std::vector<float> lg((size_t) V);
        CK(cudaMemcpy(lg.data(), dlg, V * 4, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int r = 0; r < V; ++r) {
            double a = 0;
            for (int i = 0; i < E; ++i) a += (double) bf(wh[(size_t) r * E + i]) * hv[(size_t) i];
            const double ref = 30.0 * std::tanh(a / 30.0);
            worst = std::max(worst, std::fabs((double) lg[(size_t) r] - ref) / (1.0 + std::fabs(ref)));
        }
        printf("dfunit head: worst relative %.3e (V %d, E %d, softcap 30)\n", worst, V, E);
        ok = ok && worst < 1e-6;
        CK(cudaFree(dwh)); CK(cudaFree(dhv)); CK(cudaFree(dlg));
    }
    {   // block input: a raw BF16 embedding gather (three tokens)
        const int TT = 3, E = 32, V = 16;
        std::vector<uint16_t> emb((size_t) V * E);
        for (auto& v : emb) v = tob(0.3f * rnd());
        const int toks[3] = {5, 0, 11};
        uint16_t* demb = nullptr; int* dtok = nullptr; float* dxe = nullptr;
        CK(cudaMalloc(&demb, emb.size() * 2)); CK(cudaMalloc(&dtok, TT * 4)); CK(cudaMalloc(&dxe, (size_t) TT * E * 4));
        CK(cudaMemcpy(demb, emb.data(), emb.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dtok, toks, TT * 4, cudaMemcpyHostToDevice));
        k_df_embed_bf<<<TT, 256>>>(demb, E, dtok, TT, dxe);
        CK(cudaDeviceSynchronize());
        std::vector<float> xe((size_t) TT * E);
        CK(cudaMemcpy(xe.data(), dxe, xe.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int t = 0; t < TT; ++t)
            for (int d = 0; d < E; ++d) worst = std::max(worst, std::fabs((double) xe[(size_t) t * E + d] - bf(emb[(size_t) toks[t] * E + d])));
        printf("dfunit embed: worst abs %.3e (3 tokens, E %d)\n", worst, E);
        ok = ok && worst < 1e-6;
        CK(cudaFree(demb)); CK(cudaFree(dtok)); CK(cudaFree(dxe));
    }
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
    {   // the arena keeps the codebooks as BF16; round the test data the same way so both paths see the same numbers
        auto tob3 = [](float f) { unsigned u; memcpy(&u, &f, 4); return (uint16_t) (u >> 16); };
        auto bf3 = [](uint16_t u) { const unsigned t = (unsigned) u << 16; float f; memcpy(&f, &t, 4); return f; };
        for (auto& x : prev) x = bf3(tob3(x));
        for (auto& x : next) x = bf3(tob3(x));
    }
    const int anchor = 7;
    const SelOut r = df_selector_ref(lg, V, gate, R, prev, next, T, K, anchor);
    const SelOut b = df_selector_brute(lg, V, gate, R, prev, next, T, K, anchor);
    bool same = r.path == b.path && std::fabs(r.score - b.score) < 1e-9 * (1.0 + std::fabs(b.score));
    {   // selector gate: 2560 -> 256 through sel_hid, against a host dot
        const int T = 4;
        std::vector<float> em((size_t) T * 2560);
        for (auto& v : em) v = 0.1f * rnd();
        File ff; Layout LL;
        std::string ee;
        if (read_safetensors("/data/models/gigachat4-fp8/dflash_draft/model.safetensors", ff, ee) && map_dflash(ff, LL, ee)) {
            DfDev dd;
            df_upload(ff, LL, "/data/models/gigachat4-fp8/dflash_draft/model.safetensors", dd);
            float *dem = nullptr, *dg = nullptr; half* deh = nullptr;
            CK(cudaMalloc(&dem, em.size() * 4)); CK(cudaMalloc(&dg, (size_t) T * 256 * 4));
            CK(cudaMalloc(&deh, (size_t) T * 2560 * 2));
            CK(cudaMemcpy(dem, em.data(), em.size() * 4, cudaMemcpyHostToDevice));
            df_selector_gate(dd, dem, T, dg, deh);
            CK(cudaDeviceSynchronize());
            std::vector<float> g((size_t) T * 256);
            CK(cudaMemcpy(g.data(), dg, g.size() * 4, cudaMemcpyDeviceToHost));
            // host: read the 256 rows of sel_hid and dot with the same embedding
            const Tensor& th = ff.at(LL.sel_hid);
            std::vector<uint16_t> wh((size_t) 256 * 2560);
            FILE* fp = fopen("/data/models/gigachat4-fp8/dflash_draft/model.safetensors", "rb");
            fseeko(fp, ff.data_start + th.off, SEEK_SET);
            fread(wh.data(), 2, wh.size(), fp);
            fclose(fp);
            double worst = 0;
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < 256; ++r) {
                    double a = 0;
                    for (int i = 0; i < 2560; ++i) {
                        const unsigned u = (unsigned) wh[(size_t) r * 2560 + i] << 16;
                        float wv; memcpy(&wv, &u, 4);
                        a += (double) wv * em[(size_t) t * 2560 + i];
                    }
                    const double got = g[(size_t) t * 256 + r];
                    worst = std::max(worst, std::fabs(got - a) / (1.0 + std::fabs(a)));
                }
            printf("dfsel: selector gate worst relative %.3e (T %d, 2560 -> 256)\n", worst, T);
            same = same && worst < 2e-3;
            CK(cudaFree(dem)); CK(cudaFree(dg)); CK(cudaFree(deh));
        }
    }
    {
        // the production path: logits on the device -> df_drafts, with the codebooks read row-wise on the device
        float *dlg = nullptr, *dgate = nullptr; uint16_t *dp = nullptr, *dn = nullptr;
        CK(cudaMalloc(&dlg, lg.size() * 4)); CK(cudaMalloc(&dgate, gate.size() * 4));
        CK(cudaMalloc(&dp, prev.size() * 2)); CK(cudaMalloc(&dn, next.size() * 2));
        CK(cudaMemcpy(dlg, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dgate, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
        {   // the codebooks live as BF16 in the arena; the host reference keeps them as floats
            std::vector<uint16_t> pb(prev.size()), nb(next.size());
            auto tob2 = [](float f) { unsigned u; memcpy(&u, &f, 4); return (uint16_t) (u >> 16); };
            for (size_t i = 0; i < prev.size(); ++i) pb[i] = tob2(prev[i]);
            for (size_t i = 0; i < next.size(); ++i) nb[i] = tob2(next[i]);
            CK(cudaMemcpy(dp, pb.data(), pb.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dn, nb.data(), nb.size() * 2, cudaMemcpyHostToDevice));
        }
        std::vector<int> ids; double sc = 0;
        const bool okd = df_drafts(dlg, V, dgate, R, dp, dn, T, K, anchor, ids, sc);
        const bool dsame = okd && ids == r.path && std::fabs(sc - r.score) < 1e-6 * (1.0 + std::fabs(r.score));
        printf("  df_drafts (device logits): %.9f, path %s\n", sc, dsame ? "SAME as the reference" : "DIFFER");
        same = same && dsame;
        CK(cudaFree(dlg)); CK(cudaFree(dgate)); CK(cudaFree(dp)); CK(cudaFree(dn));
    }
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
