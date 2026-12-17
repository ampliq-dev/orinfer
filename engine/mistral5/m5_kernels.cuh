// m5_kernels.cuh — Mistral 5 Nano hand kernels (sm_87).
// Conventions: fp32 activations, exact weights (BF16 dense / MXFP4 experts); positions and token ids
// are read from device memory so the whole token step is CUDA-graph capturable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "m5_cfg.h"

namespace m5k {
using namespace m5;

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float logsigmoidf(float x) { return x >= 0.0f ? -log1pf(expf(-x)) : x - log1pf(expf(x)); }
__device__ __forceinline__ void sqrelu(float& v) {
    v = SQRELU_CLAMP * tanhf(v / SQRELU_CLAMP);
    v = v > 0.0f ? v * v : 0.0f;
}
__device__ __forceinline__ float bf16_to_f32(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
__device__ __forceinline__ float e8m0_f32(uint32_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127
    return __uint_as_float(e << 23);                   // 2^(e-127)
}
// E2M1 code -> float (0, .5, 1, 1.5, 2, 3, 4, 6 with sign) for LUT initialisation
__device__ __forceinline__ float e2m1_code(uint32_t c) {
    static const float lut[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                  -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return lut[c & 15u];
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    float r = (threadIdx.x < nw) ? red[threadIdx.x] : 0.f;
    if (warp == 0) {
        r = warp_sum(r);
        if (lane == 0) red[0] = r;
    }
    __syncthreads();
    return red[0];
}

// ------------------------------------------------------------------------------- embedding
// token id -> residual streams (R rows, HC copies of the embedding row)
__global__ void k_embed(const uint16_t* __restrict__ emb, const int* __restrict__ tok, int R, float* __restrict__ streams) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const uint16_t* row = emb + (size_t) tok[r] * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = bf16_to_f32(row[e]);
        float* dst = streams + (size_t) r * HC * E;
        dst[e] = v; dst[E + e] = v; dst[2 * E + e] = v;
    }
}

// ------------------------------------------------------------------------------- hyper-connection read + RMSNorm
// xout[r] = RMSNorm(sum_k sigmoid(rlog[k]) * streams[r][k], norm, eps)
__global__ void k_wr_read_rms(const float* __restrict__ streams, const float* __restrict__ rlog,
                              const float* __restrict__ norm, float eps, int R, float* __restrict__ xout) {
    __shared__ float sh[E];
    __shared__ float red[8];
    const int r = blockIdx.x;
    if (r >= R) return;
    const float* sp = streams + (size_t) r * HC * E;
    const float w0 = sigmoidf(rlog[0]), w1 = sigmoidf(rlog[1]), w2 = sigmoidf(rlog[2]);
    float ss = 0.f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = w0 * sp[e] + w1 * sp[E + e] + w2 * sp[2 * E + e];
        sh[e] = v;
        ss += v * v;
    }
    const float tot = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(tot / (float) E + eps);
    float* op = xout + (size_t) r * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) op[e] = sh[e] * inv * norm[e];
}

// ------------------------------------------------------------------------------- hyper-connection write
__global__ void k_wr_write(float* __restrict__ streams, const float* __restrict__ u, const float* __restrict__ wlog,
                           const float* __restrict__ tlog, int R) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const float wk0 = 2.0f * sigmoidf(wlog[0]), wk1 = 2.0f * sigmoidf(wlog[1]), wk2 = 2.0f * sigmoidf(wlog[2]);
    const float g0 = 1.0f - MAX_FORGET * sigmoidf(-tlog[0]);
    const float g1 = 1.0f - MAX_FORGET * sigmoidf(-tlog[1]);
    const float g2 = 1.0f - MAX_FORGET * sigmoidf(-tlog[2]);
    float* sp = streams + (size_t) r * HC * E;
    const float* up = u + (size_t) r * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float uv = up[e];
        sp[e]       = g0 * sp[e]       + wk0 * uv;
        sp[E + e]   = g1 * sp[E + e]   + wk1 * uv;
        sp[2 * E + e] = g2 * sp[2 * E + e] + wk2 * uv;
    }
}

__global__ void k_copy_streams(const float* __restrict__ src, float* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
__global__ void k_add_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = a[i] + b[i];
}

// ------------------------------------------------------------------------------- RMSNorm (generic n <= E)
__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float eps, int n, int R, float* __restrict__ y) {
    __shared__ float sh[E];
    __shared__ float red[8];
    const int r = blockIdx.x;
    if (r >= R) return;
    const float* xp = x + (size_t) r * n;
    float* yp = y + (size_t) r * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = xp[i]; sh[i] = v; ss += v * v; }
    const float tot = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(tot / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yp[i] = sh[i] * inv * w[i];
}

// LayerNorm with weight and bias (indexer q/k norms)
__global__ void k_layernorm_wb(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                               float eps, int n, int R, float* __restrict__ y) {
    __shared__ float sh[E];
    __shared__ float red[8];
    const int r = blockIdx.x;
    if (r >= R) return;
    const float* xp = x + (size_t) r * n;
    float* yp = y + (size_t) r * n;
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = xp[i]; sh[i] = v; sum += v; }
    const float mean = block_sum(sum, red) / (float) n;
    __syncthreads();
    float var = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float d = sh[i] - mean; var += d * d; }
    const float vtot = block_sum(var, red);
    const float inv = 1.0f / sqrtf(vtot / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yp[i] = (sh[i] - mean) * inv * w[i] + b[i];
}

// ------------------------------------------------------------------------------- BF16 GEMV (batched R rows, exact fp32 dot)
enum Epi { EPI_NONE = 0, EPI_SQRELU = 1, EPI_ADD = 2 };

template <int R>
__global__ void k_gemv_bf16(const void* __restrict__ wv, const float* __restrict__ x, int xstride,
                            float* __restrict__ y, int ystride, int K, int rows, int epi) {
    const uint16_t* w = (const uint16_t*) wv;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint16_t* wr = w + (size_t) row * K;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    const int nch = K / 16;
    for (int kc = lane; kc < nch; kc += 32) {
        const uint4* wp = reinterpret_cast<const uint4*>(wr + kc * 16);
        const uint4 a0 = wp[0], a1 = wp[1];
        const uint32_t u[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        float wf[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wf[2 * i] = __uint_as_float(u[i] << 16);
            wf[2 * i + 1] = __uint_as_float(u[i] & 0xFFFF0000u);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) r * xstride + kc * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float xv[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                  x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) s = fmaf(wf[j], xv[j], s);
            acc[r] += s;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        v = warp_sum(v);
        if (lane == 0) {
            if (epi == EPI_SQRELU) sqrelu(v);
            else if (epi == EPI_ADD) v += y[(size_t) r * ystride + row];
            y[(size_t) r * ystride + row] = v;
        }
    }
}

// ------------------------------------------------------------------------------- GDN
// conv1d (kernel 4, causal) + SiLU, updating per-channel history in place. Rows processed in order.
__global__ void k_gdn_conv(const float* __restrict__ raw, const float* __restrict__ wq, const float* __restrict__ wk,
                           const float* __restrict__ wv, float* __restrict__ hist, float* __restrict__ out, int R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GDN_CH) return;
    const float* w;
    if (c < GDN_QD) w = wq + c * 4;
    else if (c < GDN_QD + GDN_KD) w = wk + (c - GDN_QD) * 4;
    else w = wv + (c - GDN_QD - GDN_KD) * 4;
    float* h = hist + c * 3;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (int r = 0; r < R; ++r) {
        const float x = raw[(size_t) r * GDN_CH + c];
        const float s = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        out[(size_t) r * GDN_CH + c] = siluf(s);
        h0 = h1; h1 = h2; h2 = x;
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
}

// L2-normalise q (24x128, scaled by 1/sqrt(128)) and k (72x128) heads of every row
__global__ void k_gdn_l2norm(float* __restrict__ convout, int R) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = blockIdx.x * (blockDim.x >> 5) + warp;   // 0 .. 96*R-1
    if (gid >= 96 * R) return;
    const int row = gid / 96, hh = gid % 96;
    float* p;
    float scale = 1.0f;
    if (hh < 24) { p = convout + (size_t) row * GDN_CH + hh * 128; scale = 1.0f / sqrtf(128.0f); }
    else { p = convout + (size_t) row * GDN_CH + GDN_QD + (hh - 24) * 128; }
    float4 v = *reinterpret_cast<const float4*>(p + lane * 4);
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    ss = warp_sum(ss);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    const float inv = (1.0f / sqrtf(ss + 1e-6f)) * scale;
    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
    *reinterpret_cast<float4*>(p + lane * 4) = v;
}

// Gated DeltaProduct state update + output gate + grouped RMSNorm. One block per v-head; rows sequential.
__global__ void k_gdn_delta(const float* __restrict__ convout, const float* __restrict__ gate,
                            const float* __restrict__ decay, const float* __restrict__ beta,
                            const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                            const float* __restrict__ o_norm, float* __restrict__ state,
                            float* __restrict__ out, int R) {
    const int h = blockIdx.x;
    if (h >= GDN_H) return;
    const int tid = threadIdx.x;
    const int j = tid & 63, g = tid >> 6;   // 4 groups of 64 j
    float* S = state + (size_t) h * GDN_QK_D * GDN_V_D;
    __shared__ float sq[GDN_QK_D];
    __shared__ float sk[GDN_NH * GDN_QK_D];
    __shared__ float sv[GDN_NH * GDN_V_D];
    __shared__ float red[4 * GDN_V_D];
    __shared__ float diff[GDN_V_D];
    __shared__ float osh[GDN_V_D];
    __shared__ float invsh;
    const float a_eff = -expf(a_log[h]);
    for (int r = 0; r < R; ++r) {
        const float* co = convout + (size_t) r * GDN_CH;
        for (int i = tid; i < GDN_QK_D; i += blockDim.x) sq[i] = co[h * GDN_QK_D + i];
        for (int i = tid; i < GDN_NH * GDN_QK_D; i += blockDim.x) sk[i] = co[GDN_QD + (h * GDN_NH) * GDN_QK_D + i];
        for (int i = tid; i < GDN_NH * GDN_V_D; i += blockDim.x) sv[i] = co[GDN_QD + GDN_KD + (h * GDN_NH) * GDN_V_D + i];
        __syncthreads();
        const float sp = softplusf(decay[(size_t) r * GDN_H + h] + dt_bias[h]);
        const float gd = expf(a_eff * sp);
        for (int ii = 0; ii < 32; ++ii) {
            const int i = g + 4 * ii;
            S[(size_t) i * GDN_V_D + j] *= gd;
        }
        for (int u = 0; u < GDN_NH; ++u) {
            const float bu = sigmoidf(beta[(size_t) r * GDN_BETA + h * GDN_NH + u]);
            const float* ku = sk + u * GDN_QK_D;
            const float* vu = sv + u * GDN_V_D;
            float psum = 0.f;
            for (int ii = 0; ii < 32; ++ii) {
                const int i = g + 4 * ii;
                psum = fmaf(S[(size_t) i * GDN_V_D + j], ku[i], psum);
            }
            red[g * GDN_V_D + j] = psum;
            __syncthreads();
            if (g == 0) {
                const float vp = red[j] + red[GDN_V_D + j] + red[2 * GDN_V_D + j] + red[3 * GDN_V_D + j];
                diff[j] = bu * (vu[j] - vp);
            }
            __syncthreads();
            const float dj = diff[j];
            for (int ii = 0; ii < 32; ++ii) {
                const int i = g + 4 * ii;
                S[(size_t) i * GDN_V_D + j] = fmaf(ku[i], dj, S[(size_t) i * GDN_V_D + j]);
            }
        }
        // readout q
        float psum = 0.f;
        for (int ii = 0; ii < 32; ++ii) {
            const int i = g + 4 * ii;
            psum = fmaf(S[(size_t) i * GDN_V_D + j], sq[i], psum);
        }
        red[g * GDN_V_D + j] = psum;
        __syncthreads();
        if (g == 0) {
            const float ov = red[j] + red[GDN_V_D + j] + red[2 * GDN_V_D + j] + red[3 * GDN_V_D + j];
            const float gv = gate[(size_t) r * GDN_OUT + h * GDN_V_D + j];
            osh[j] = ov * siluf(gv);
        }
        __syncthreads();
        if (tid == 0) {
            float ss = 0.f;
            for (int x = 0; x < GDN_V_D; ++x) ss += osh[x] * osh[x];
            invsh = 1.0f / sqrtf(ss / (float) GDN_V_D + EPS);
        }
        __syncthreads();
        if (g == 0) {
            out[(size_t) r * GDN_OUT + h * GDN_V_D + j] = osh[j] * invsh * o_norm[h * GDN_V_D + j];
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------- attention
__global__ void k_kv_store(const float* __restrict__ att_buf, const float* __restrict__ idx_k, const int* __restrict__ pos_ptr,
                           float* __restrict__ kv_k, float* __restrict__ kv_v, float* __restrict__ idx_cache) {
    const int p = *pos_ptr;
    const int tid = threadIdx.x;
    const float* ab = att_buf;
    if (tid < ATT_KVD) {
        kv_k[(size_t) p * ATT_KVD + tid] = ab[ATT_QD + tid];
        kv_v[(size_t) p * ATT_KVD + tid] = ab[ATT_QD + ATT_KVD + tid];
    }
    if (tid < IDX_D) idx_cache[(size_t) p * IDX_D + tid] = idx_k[tid];
}

// dense (non-sparse) single-token attention over positions 0..*pos_ptr for one head? grid = 16 heads, one warp each
__global__ void k_attn_dense(const float* __restrict__ q_row, const float* __restrict__ kv_k, const float* __restrict__ kv_v,
                             const int* __restrict__ pos_ptr, float* __restrict__ o_row) {
    const int head = blockIdx.x;
    if (head >= ATT_H) return;
    const int lane = threadIdx.x & 31;
    const int p = *pos_ptr;
    const int n = p + 1;
    const float* qh = q_row + head * ATT_D + lane * 8;
    float q[8];
    {
        const float4 a = *reinterpret_cast<const float4*>(qh);
        const float4 b = *reinterpret_cast<const float4*>(qh + 4);
        q[0] = a.x; q[1] = a.y; q[2] = a.z; q[3] = a.w; q[4] = b.x; q[5] = b.y; q[6] = b.z; q[7] = b.w;
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, lsum = 0.f;
    const float scale = 1.0f / 16.0f;
    for (int j = 0; j < n; ++j) {
        const float* kj = kv_k + (size_t) j * ATT_KVD + lane * 8;
        const float4 k0 = *reinterpret_cast<const float4*>(kj);
        const float4 k1 = *reinterpret_cast<const float4*>(kj + 4);
        float dot = q[0] * k0.x + q[1] * k0.y + q[2] * k0.z + q[3] * k0.w +
                    q[4] * k1.x + q[5] * k1.y + q[6] * k1.z + q[7] * k1.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= scale;
        const float nm = fmaxf(m, dot);
        const float alpha = expf(m - nm);   // first iteration: exp(-inf) = 0
        const float pv = expf(dot - nm);
        lsum = lsum * alpha + pv;
        const float* vj = kv_v + (size_t) j * ATT_KVD + lane * 8;
        const float4 v0 = *reinterpret_cast<const float4*>(vj);
        const float4 v1 = *reinterpret_cast<const float4*>(vj + 4);
        acc[0] = acc[0] * alpha + pv * v0.x;
        acc[1] = acc[1] * alpha + pv * v0.y;
        acc[2] = acc[2] * alpha + pv * v0.z;
        acc[3] = acc[3] * alpha + pv * v0.w;
        acc[4] = acc[4] * alpha + pv * v1.x;
        acc[5] = acc[5] * alpha + pv * v1.y;
        acc[6] = acc[6] * alpha + pv * v1.z;
        acc[7] = acc[7] * alpha + pv * v1.w;
        m = nm;
    }
    const float inv = 1.0f / lsum;
    float* op = o_row + head * ATT_D + lane * 8;
    float4 o0, o1;
    o0.x = acc[0] * inv; o0.y = acc[1] * inv; o0.z = acc[2] * inv; o0.w = acc[3] * inv;
    o1.x = acc[4] * inv; o1.y = acc[5] * inv; o1.z = acc[6] * inv; o1.w = acc[7] * inv;
    *reinterpret_cast<float4*>(op) = o0;
    *reinterpret_cast<float4*>(op + 4) = o1;
}

// ------------------------------------------------------------------------------- MoE router
__global__ void k_router_topk(const float* __restrict__ logits, const float* __restrict__ bias, int R,
                              int* __restrict__ ids, float* __restrict__ wts) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    __shared__ float sc[NEXP];
    __shared__ float wb[8];
    __shared__ int ib[8];
    const float* lg = logits + (size_t) r * NEXP;
    for (int e = tid; e < NEXP; e += blockDim.x) sc[e] = sigmoidf(lg[e]) + bias[e];
    __syncthreads();
    for (int k = 0; k < TOPK; ++k) {
        float best = -INFINITY;
        int bi = NEXP;
        for (int e = tid; e < NEXP; e += blockDim.x) {
            if (sc[e] > best) { best = sc[e]; bi = e; }
        }
        // warp reduce with tie-break lower index
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) { wb[warp] = best; ib[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float bv = wb[0]; int bix = ib[0];
            for (int w = 1; w < (int) (blockDim.x >> 5); ++w) {
                if (wb[w] > bv || (wb[w] == bv && ib[w] < bix)) { bv = wb[w]; bix = ib[w]; }
            }
            ids[(size_t) r * TOPK + k] = bix;
            sc[bix] = -INFINITY;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float ls[TOPK], mx = -INFINITY;
        for (int k = 0; k < TOPK; ++k) {
            const int e = ids[(size_t) r * TOPK + k];
            ls[k] = logsigmoidf(lg[e]);
            if (ls[k] > mx) mx = ls[k];
        }
        double denom = 0.0;
        float ev[TOPK];
        for (int k = 0; k < TOPK; ++k) { ev[k] = expf(ls[k] - mx); denom += (double) ev[k]; }
        for (int k = 0; k < TOPK; ++k) wts[(size_t) r * TOPK + k] = (float) ((double) ROUTED_SCALE * (double) ev[k] / denom);
    }
}

// MoE up: for each row r and top-k expert, h_all[k][row] = sqrelu(up_exps[e] @ latent[r])
__global__ void k_moe_up(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                         const float* __restrict__ latent, const int* __restrict__ ids, int R, float* __restrict__ h_out) {
    const int r = blockIdx.y;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= FF_EXP) return;
    __shared__ float s_lat[LD];
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = e2m1_code(threadIdx.x);
    for (int i = threadIdx.x; i < LD; i += blockDim.x) s_lat[i] = latent[(size_t) r * LD + i];
    __syncthreads();
    const int* ids_r = ids + (size_t) r * TOPK;
    for (int k = 0; k < TOPK; ++k) {
        const int e = ids_r[k];
        const uint8_t* cp = codes + ((size_t) e * FF_EXP + row) * (LD / 2);
        const uint8_t* sp = scales + ((size_t) e * FF_EXP + row) * (LD / 32);
        float acc = 0.f;
        for (int kc = lane; kc < LD / 32; kc += 32) {
            const int4 c4 = *reinterpret_cast<const int4*>(cp + kc * 16);
            const uint32_t cw[4] = {(uint32_t) c4.x, (uint32_t) c4.y, (uint32_t) c4.z, (uint32_t) c4.w};
            const float sc = e8m0_f32(sp[kc]);
            float s = 0.f;
            const float* xp = s_lat + kc * 32;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t byte = (cw[i] >> (8 * b)) & 0xFFu;
                    const int idx = 2 * (4 * i + b);
                    s = fmaf(s_lut[byte & 15u], xp[idx], s);
                    s = fmaf(s_lut[byte >> 4], xp[idx + 1], s);
                }
            }
            acc = fmaf(sc, s, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            sqrelu(acc);
            h_out[((size_t) r * TOPK + k) * FF_EXP + row] = acc;
        }
    }
}

// MoE down: acc[row] = sum_k wts[k] * (down_exps[e_k] @ h_all[k])
__global__ void k_moe_down(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                           const float* __restrict__ h_all, const int* __restrict__ ids, const float* __restrict__ wts,
                           int R, float* __restrict__ acc_out) {
    const int r = blockIdx.y;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= LD) return;
    __shared__ float s_h[FF_EXP];
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = e2m1_code(threadIdx.x);
    const int* ids_r = ids + (size_t) r * TOPK;
    const float* wts_r = wts + (size_t) r * TOPK;
    float acc = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        const int e = ids_r[k];
        const float* hp = h_all + ((size_t) r * TOPK + k) * FF_EXP;
        for (int i = threadIdx.x; i < FF_EXP; i += blockDim.x) s_h[i] = hp[i];
        __syncthreads();
        const uint8_t* cp = codes + ((size_t) e * LD + row) * (FF_EXP / 2);
        const uint8_t* sp = scales + ((size_t) e * LD + row) * (FF_EXP / 32);
        float dot = 0.f;
        for (int kc = lane; kc < FF_EXP / 32; kc += 32) {
            const int4 c4 = *reinterpret_cast<const int4*>(cp + kc * 16);
            const uint32_t cw[4] = {(uint32_t) c4.x, (uint32_t) c4.y, (uint32_t) c4.z, (uint32_t) c4.w};
            const float sc = e8m0_f32(sp[kc]);
            float s = 0.f;
            const float* xp = s_h + kc * 32;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t byte = (cw[i] >> (8 * b)) & 0xFFu;
                    const int idx = 2 * (4 * i + b);
                    s = fmaf(s_lut[byte & 15u], xp[idx], s);
                    s = fmaf(s_lut[byte >> 4], xp[idx + 1], s);
                }
            }
            dot = fmaf(sc, s, dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) acc = fmaf(wts_r[k], dot, acc);
        __syncthreads();
    }
    if (lane == 0) acc_out[(size_t) r * LD + row] = acc;
}

// ------------------------------------------------------------------------------- MTP helpers
__global__ void k_mtp_inc_pos(int* p) { (*p)++; }
__global__ void k_embed_row(const uint16_t* __restrict__ emb, const int* __restrict__ tok_ptr, float* __restrict__ out) {
    const uint16_t* row = emb + (size_t) *tok_ptr * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) out[e] = bf16_to_f32(row[e]);
}
__global__ void k_concat2(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out) {
    for (int e = threadIdx.x; e < E; e += blockDim.x) { out[e] = a[e]; out[E + e] = b[e]; }
}
__global__ void k_add_inplace(float* __restrict__ a, const float* __restrict__ b, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) a[i] += b[i];
}
__global__ void k_argmax(const float* __restrict__ logits, int n, int* __restrict__ out) {
    // one block, 256 threads; each thread scans strided values, tie-break lower index
    const int tid = threadIdx.x;
    float best = -INFINITY; int bi = n;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best) { best = v; bi = i; }
    }
    __shared__ float wv[8];
    __shared__ int wi[8];
    const int lane = tid & 31, warp = tid >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) { wv[warp] = best; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float bv = wv[0]; int bix = wi[0];
        for (int w = 1; w < 8; ++w) if (wv[w] > bv || (wv[w] == bv && wi[w] < bix)) { bv = wv[w]; bix = wi[w]; }
        *out = bix;
    }
}

}  // namespace m5k
