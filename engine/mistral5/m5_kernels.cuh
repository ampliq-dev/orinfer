// m5_kernels.cuh — Mistral 5 Nano hand kernels (sm_87).
// Conventions: fp32 activations, exact weights (BF16 dense / MXFP4 experts); positions and token ids
// are read from device memory so the whole token step is CUDA-graph capturable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "m5_cfg.h"

namespace m5k {
using namespace m5;
using namespace nvcuda;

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
__device__ __forceinline__ float f16_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0u) { const float v = (float) m * (1.f / 16777216.f); return s ? -v : v; }
    return __uint_as_float((s << 31) | ((e + 112u) << 23) | (m << 13));
}

__device__ __forceinline__ float e4m3_f32(unsigned b) {
    const unsigned s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
    const float vn = __uint_as_float((s << 31) | ((e + 120u) << 23) | (m << 20));
    const float vs = (float) m * (1.f / 512.f);
    const float v = (e == 0u) ? vs : vn;
    return s ? -v : v;
}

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
__global__ void k_embed_fp8(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                            const int* __restrict__ tok, int R, float* __restrict__ streams) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int t = tok[r];
    const uint8_t* cr = codes + (size_t) t * E;
    const uint16_t* sr = scales + (size_t) t * (E / 32);
    float* sp = streams + (size_t) r * HC * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = e4m3_f32(cr[e]) * f16_f32(sr[e >> 5]);
        sp[e] = v; sp[E + e] = v; sp[2 * E + e] = v;
    }
}

__global__ void k_embed_q8(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                            const int* __restrict__ tok, int R, float* __restrict__ streams) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int t = tok[r];
    const int8_t* cr = codes + (size_t) t * E;
    const uint16_t* sr = scales + (size_t) t * (E / 32);
    float* sp = streams + (size_t) r * HC * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = (float) cr[e] * f16_f32(sr[e >> 5]);
        sp[e] = v; sp[E + e] = v; sp[2 * E + e] = v;
    }
}
__global__ void k_embed_row_q8(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                               const int* __restrict__ tok_ptr, float* __restrict__ out) {
    const int t = *tok_ptr;
    const int8_t* cr = codes + (size_t) t * E;
    const uint16_t* sr = scales + (size_t) t * (E / 32);
    for (int e = threadIdx.x; e < E; e += blockDim.x) out[e] = (float) cr[e] * f16_f32(sr[e >> 5]);
}
__global__ void k_embed_rows_q8(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                const int* __restrict__ tok, int base, int start, int N, float* __restrict__ out) {
    const int j = blockIdx.x;
    if (j >= N) return;
    const int i = start + j;
    const int t = tok[i - base];
    const int8_t* cr = codes + (size_t) t * E;
    const uint16_t* sr = scales + (size_t) t * (E / 32);
    float* op = out + (size_t) j * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) op[e] = (float) cr[e] * f16_f32(sr[e >> 5]);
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

__global__ void __launch_bounds__(1024) k_wr_read_rms1(const float* __restrict__ streams, const float* __restrict__ rlog,
                                                        const float* __restrict__ norm, float eps, float* __restrict__ xout) {
    __shared__ float sh[E];
    __shared__ float red[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float w0 = sigmoidf(rlog[0]), w1 = sigmoidf(rlog[1]), w2 = sigmoidf(rlog[2]);
    float ss = 0.f;
    for (int e = tid; e < E; e += 1024) {
        const float v = w0 * streams[e] + w1 * streams[E + e] + w2 * streams[2 * E + e];
        sh[e] = v;
        ss += v * v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 32) ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) red[0] = 1.0f / sqrtf(t / (float) E + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int e = tid; e < E; e += 1024) xout[e] = sh[e] * inv * norm[e];
}
__global__ void __launch_bounds__(1024) k_wr_write1(float* __restrict__ streams, const float* __restrict__ u,
                                                    const float* __restrict__ wlog, const float* __restrict__ tlog) {
    const int tid = threadIdx.x;
    const float wk0 = 2.0f * sigmoidf(wlog[0]), wk1 = 2.0f * sigmoidf(wlog[1]), wk2 = 2.0f * sigmoidf(wlog[2]);
    const float g0 = 1.0f - MAX_FORGET * sigmoidf(-tlog[0]);
    const float g1 = 1.0f - MAX_FORGET * sigmoidf(-tlog[1]);
    const float g2 = 1.0f - MAX_FORGET * sigmoidf(-tlog[2]);
    for (int e = tid; e < E; e += 1024) {
        const float uv = u[e];
        streams[e] = g0 * streams[e] + wk0 * uv;
        streams[E + e] = g1 * streams[E + e] + wk1 * uv;
        streams[2 * E + e] = g2 * streams[2 * E + e] + wk2 * uv;
    }
}

__global__ void __launch_bounds__(1024) k_wr_read_rms_fast(const float* __restrict__ streams, const float* __restrict__ rlog,
                                                           const float* __restrict__ norm, float eps, int R, float* __restrict__ xout) {
    const int r = blockIdx.x;
    if (r >= R) return;
    __shared__ float sh[E];
    __shared__ float red[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* sp = streams + (size_t) r * HC * E;
    float* op = xout + (size_t) r * E;
    const float w0 = sigmoidf(rlog[0]), w1 = sigmoidf(rlog[1]), w2 = sigmoidf(rlog[2]);
    float ss = 0.f;
    for (int e = tid; e < E; e += 1024) {
        const float v = w0 * sp[e] + w1 * sp[E + e] + w2 * sp[2 * E + e];
        sh[e] = v; ss += v * v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 32) ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) red[0] = 1.0f / sqrtf(t / (float) E + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int e = tid; e < E; e += 1024) op[e] = sh[e] * inv * norm[e];
}
__global__ void __launch_bounds__(1024) k_wr_write_fast(float* __restrict__ streams, const float* __restrict__ u,
                                                        const float* __restrict__ wlog, const float* __restrict__ tlog, int R) {
    const int r = blockIdx.x;
    if (r >= R) return;
    float* sp = streams + (size_t) r * HC * E;
    const float* up = u + (size_t) r * E;
    const float wk0 = 2.0f * sigmoidf(wlog[0]), wk1 = 2.0f * sigmoidf(wlog[1]), wk2 = 2.0f * sigmoidf(wlog[2]);
    const float g0 = 1.0f - MAX_FORGET * sigmoidf(-tlog[0]);
    const float g1 = 1.0f - MAX_FORGET * sigmoidf(-tlog[1]);
    const float g2 = 1.0f - MAX_FORGET * sigmoidf(-tlog[2]);
    for (int e = threadIdx.x; e < E; e += 1024) {
        const float uv = up[e];
        sp[e] = g0 * sp[e] + wk0 * uv;
        sp[E + e] = g1 * sp[E + e] + wk1 * uv;
        sp[2 * E + e] = g2 * sp[2 * E + e] + wk2 * uv;
    }
}

// Fused HC stream update + next HC read/RMSNorm.  Decode only (block=1024 per row).
__global__ void __launch_bounds__(1024) k_wr_fused_a(float* __restrict__ streams, const float* __restrict__ u,
        const float* __restrict__ wlog, const float* __restrict__ tlog,
        const float* __restrict__ nrlog, const float* __restrict__ nnorm, float eps, int R, float* __restrict__ xout) {
    const int r = blockIdx.x;
    if (r >= R) return;
    __shared__ float sh[E];
    __shared__ float red[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* sp = streams + (size_t) r * HC * E;
    const float* up = u + (size_t) r * E;
    float* op = xout + (size_t) r * E;
    const float wk0 = 2.0f * sigmoidf(wlog[0]), wk1 = 2.0f * sigmoidf(wlog[1]), wk2 = 2.0f * sigmoidf(wlog[2]);
    const float g0 = 1.0f - MAX_FORGET * sigmoidf(-tlog[0]);
    const float g1 = 1.0f - MAX_FORGET * sigmoidf(-tlog[1]);
    const float g2 = 1.0f - MAX_FORGET * sigmoidf(-tlog[2]);
    const float nw0 = sigmoidf(nrlog[0]), nw1 = sigmoidf(nrlog[1]), nw2 = sigmoidf(nrlog[2]);
    float ss = 0.f;
    for (int e = tid; e < E; e += 1024) {
        const float uv = up[e];
        sp[e] = g0 * sp[e] + wk0 * uv;
        sp[E + e] = g1 * sp[E + e] + wk1 * uv;
        sp[2 * E + e] = g2 * sp[2 * E + e] + wk2 * uv;
        const float v = nw0 * sp[e] + nw1 * sp[E + e] + nw2 * sp[2 * E + e];
        sh[e] = v; ss += v * v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 32) ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) red[0] = 1.0f / sqrtf(t / (float) E + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int e = tid; e < E; e += 1024) op[e] = sh[e] * inv * nnorm[e];
}

// B: update streams from u, then compute next layer arm read norm (or final out norm) and, if the
// next layer is MoE, its pre-experts read norm (streams snapshot is the updated stream itself).
__global__ void __launch_bounds__(1024) k_wr_fused_b(float* __restrict__ streams, const float* __restrict__ u,
        const float* __restrict__ wlog, const float* __restrict__ tlog,
        const float* __restrict__ nrlog, const float* __restrict__ nnorm,
        int next_moe, const float* __restrict__ mrlog, const float* __restrict__ mnorm,
        float eps, int R, float* __restrict__ xout, float* __restrict__ rxout) {
    const int r = blockIdx.x;
    if (r >= R) return;
    __shared__ float sh1[E];
    __shared__ float sh2[E];
    __shared__ float red[64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* sp = streams + (size_t) r * HC * E;
    const float* up = u + (size_t) r * E;
    float* op = xout + (size_t) r * E;
    float* rp = rxout ? (rxout + (size_t) r * E) : nullptr;
    const float wk0 = 2.0f * sigmoidf(wlog[0]), wk1 = 2.0f * sigmoidf(wlog[1]), wk2 = 2.0f * sigmoidf(wlog[2]);
    const float g0 = 1.0f - MAX_FORGET * sigmoidf(-tlog[0]);
    const float g1 = 1.0f - MAX_FORGET * sigmoidf(-tlog[1]);
    const float g2 = 1.0f - MAX_FORGET * sigmoidf(-tlog[2]);
    const float nw0 = sigmoidf(nrlog[0]), nw1 = sigmoidf(nrlog[1]), nw2 = sigmoidf(nrlog[2]);
    float mw0 = 0.f, mw1 = 0.f, mw2 = 0.f;
    if (next_moe) { mw0 = sigmoidf(mrlog[0]); mw1 = sigmoidf(mrlog[1]); mw2 = sigmoidf(mrlog[2]); }
    float ss1 = 0.f, ss2 = 0.f;
    for (int e = tid; e < E; e += 1024) {
        const float uv = up[e];
        sp[e] = g0 * sp[e] + wk0 * uv;
        sp[E + e] = g1 * sp[E + e] + wk1 * uv;
        sp[2 * E + e] = g2 * sp[2 * E + e] + wk2 * uv;
        const float v1 = nw0 * sp[e] + nw1 * sp[E + e] + nw2 * sp[2 * E + e];
        sh1[e] = v1; ss1 += v1 * v1;
        if (next_moe) {
            const float v2 = mw0 * sp[e] + mw1 * sp[E + e] + mw2 * sp[2 * E + e];
            sh2[e] = v2; ss2 += v2 * v2;
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
        if (next_moe) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
    }
    if (lane == 0) { red[warp] = ss1; red[32 + warp] = ss2; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (lane < 32) ? red[lane] : 0.f;
        float t2 = (next_moe && lane < 32) ? red[32 + lane] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            t1 += __shfl_xor_sync(0xffffffffu, t1, o);
            if (next_moe) t2 += __shfl_xor_sync(0xffffffffu, t2, o);
        }
        if (lane == 0) {
            red[0] = 1.0f / sqrtf(t1 / (float) E + eps);
            if (next_moe) red[32] = 1.0f / sqrtf(t2 / (float) E + eps);
        }
    }
    __syncthreads();
    const float inv1 = red[0];
    const float inv2 = next_moe ? red[32] : 0.f;
    for (int e = tid; e < E; e += 1024) {
        op[e] = sh1[e] * inv1 * nnorm[e];
        if (next_moe) rp[e] = sh2[e] * inv2 * mnorm[e];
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

enum Epi { EPI_NONE = 0, EPI_SQRELU = 1, EPI_ADD = 2 };

// FP8 E4M3 dense GEMV (32-value blocks with E8M0 scale byte), fp32 accum; same contract as k_gemv_bf16.
template <int R>
__global__ void k_gemv_fp8(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                           const float* __restrict__ x, int xstride, float* __restrict__ y, int ystride,
                           int K, int rows, int epi) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const uint8_t* cr = codes + (size_t) row * K;
    const uint16_t* sr = scales + (size_t) row * (K / 32);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    const int nb = K / 32;
    for (int kc = lane; kc < nb; kc += 32) {
        const uint4 c0 = *reinterpret_cast<const uint4*>(cr + (size_t) kc * 32);
        const uint4 c1 = *reinterpret_cast<const uint4*>(cr + (size_t) kc * 32 + 16);
        const uint32_t u[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float sc = f16_f32(sr[kc]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) r * xstride + (size_t) kc * 32);
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t w = u[i];
                const float4 xv = xp[i];
                s = fmaf(e4m3_f32(w & 0xFFu), xv.x, s);
                s = fmaf(e4m3_f32((w >> 8) & 0xFFu), xv.y, s);
                s = fmaf(e4m3_f32((w >> 16) & 0xFFu), xv.z, s);
                s = fmaf(e4m3_f32(w >> 24), xv.w, s);
            }
            acc[r] = fmaf(sc, s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = warp_sum(acc[r]);
        if (lane == 0) {
            if (epi == EPI_SQRELU) sqrelu(v);
            else if (epi == EPI_ADD) v += y[(size_t) r * ystride + row];
            y[(size_t) r * ystride + row] = v;
        }
    }
}

// Q8_0 dense GEMV: int8 codes [rows][K] + F16 scale per 32 values; fp32 accum.
template <int R>
__global__ void k_gemv_q8(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                          const float* __restrict__ x, int xstride, float* __restrict__ y, int ystride,
                          int K, int rows, int epi) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const int8_t* cr = codes + (size_t) row * K;
    const uint16_t* sr = scales + (size_t) row * (K / 32);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    const int nb = K / 32;
    for (int kc = lane; kc < nb; kc += 32) {
        const uint4 c0 = *reinterpret_cast<const uint4*>(cr + (size_t) kc * 32);
        const uint4 c1 = *reinterpret_cast<const uint4*>(cr + (size_t) kc * 32 + 16);
        const uint32_t u[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float sc = f16_f32(sr[kc]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) r * xstride + (size_t) kc * 32);
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t w = u[i];
                const float4 xv = xp[i];
                s = fmaf((float) (int8_t) (w & 0xFFu), xv.x, s);
                s = fmaf((float) (int8_t) ((w >> 8) & 0xFFu), xv.y, s);
                s = fmaf((float) (int8_t) ((w >> 16) & 0xFFu), xv.z, s);
                s = fmaf((float) (int8_t) (w >> 24), xv.w, s);
            }
            acc[r] = fmaf(sc, s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = warp_sum(acc[r]);
        if (lane == 0) {
            if (epi == EPI_SQRELU) sqrelu(v);
            else if (epi == EPI_ADD) v += y[(size_t) r * ystride + row];
            y[(size_t) r * ystride + row] = v;
        }
    }
}

// Per-32-group symmetric int8 activation quantization for the DP4A Q8_0 GEMV path.
// x[r][k] -> xq[r][K] int8, xs[r][K/32] float; one warp per 32-value group, coalesced.
__global__ void k_quant_q8_x(const float* __restrict__ x, int xstride, int K, int R,
                             int8_t* __restrict__ xq, float* __restrict__ xs) {
    const int r = blockIdx.y;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * (blockDim.x >> 5) + warp;
    const int nb = K / 32;
    if (g >= nb) return;
    const float v = x[(size_t) r * xstride + g * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.f;
    int q = 0;
    if (am > 0.f) {
        const float t = v / sc;
        q = (int) lrintf(t);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
    }
    xq[(size_t) r * K + g * 32 + lane] = (int8_t) q;
    if (lane == 0) xs[(size_t) r * nb + g] = sc;
}

// Q8_0 GEMV with DP4A: int8 weights (Q8_0, F16 scale per 32) times int8-quantized activations
// (float per-32 scale). 8 dp4a per block, then scale by wscale * xscale.
template <int R>
__global__ void k_gemv_q8_dp4a(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                               const int8_t* __restrict__ xq, int qstride, const float* __restrict__ xs, int sstride,
                               float* __restrict__ y, int ystride, int K, int rows, int epi) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const int8_t* cr = codes + (size_t) row * K;
    const uint16_t* sr = scales + (size_t) row * (K / 32);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    const int nb = K / 32;
    for (int kc = lane; kc < nb; kc += 32) {
        const int4 c0 = __ldg(reinterpret_cast<const int4*>(cr + (size_t) kc * 32));
        const int4 c1 = __ldg(reinterpret_cast<const int4*>(cr + (size_t) kc * 32 + 16));
        const int wv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float ws = f16_f32(sr[kc]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int8_t* xr = xq + (size_t) r * qstride + (size_t) kc * 32;
            const int4 q0 = __ldg(reinterpret_cast<const int4*>(xr));
            const int4 q1 = __ldg(reinterpret_cast<const int4*>(xr + 16));
            const int qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            int s = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) s = __dp4a((int) wv[i], qv[i], s);
            acc[r] = fmaf((float) s, ws * xs[(size_t) r * sstride + kc], acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = warp_sum(acc[r]);
        if (lane == 0) {
            if (epi == EPI_SQRELU) sqrelu(v);
            else if (epi == EPI_ADD) v += y[(size_t) r * ystride + row];
            y[(size_t) r * ystride + row] = v;
        }
    }
}

// ------------------------------------------------------------------------------- Q8 int8 tensor-core dense prefill
__device__ __forceinline__ void i8_cp_async16(void* dst, const void* src, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void tc_mma_i8(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Quantize a f32 activation matrix [T][ldx] per 32-value group to int8 + f32 scales.
__global__ void k_quant_i8_f32(const float* __restrict__ x, int xstride, int K, int T,
                               int8_t* __restrict__ xq, float* __restrict__ xs) {
    const int r = blockIdx.y;
    if (r >= T) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * (blockDim.x >> 5) + warp;
    const int nb = K / 32;
    if (g >= nb) return;
    const float v = x[(size_t) r * xstride + g * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.f;
    int q = 0;
    if (am > 0.f) {
        q = (int) lrintf(v / sc);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
    }
    xq[(size_t) r * K + g * 32 + lane] = (int8_t) q;
    if (lane == 0) xs[(size_t) r * nb + g] = sc;
}

struct Q8I8P {
    const int8_t* wc; const uint16_t* ws;
    const int8_t* xc; const float* xs;
    int M, T, ldy, epi;
    float* Y;
};

// Dense int8 GEMM (weights Q8_0 int8+half scales per32, activations int8+float scales per32).
// Block 128 weight rows x 64 tokens; 8 warps as 4x2; k-stage 128 values (4 k32 groups);
// cp.async double buffering of codes and activation scales; per-group weight*activation scale epilogue.
template <int K>
__global__ void __launch_bounds__(256) k_gemm_i8_q8(Q8I8P p) {
    constexpr int BM_ = 128, BN_ = 64, BK = 128, LDS = 144, NST = K / BK;
    static_assert(K % BK == 0, "int8 GEMM K % 128");
    constexpr int NW = 8, GT = 256, WARPS_M = 4, WARPS_N = 2, MT = 2, NT = 4;
    constexpr int RPASS = GT / 8, WPT = BM_ / RPASS, BPT = BN_ / RPASS;
    constexpr int ASZ = BM_ * LDS, BSZ = BN_ * LDS, ASCSZ = BN_ * 4 * (int) sizeof(float);
    constexpr int STAGE_BYTES = ASZ + BSZ + ASCSZ;
    extern __shared__ __align__(16) unsigned char ism[];
    unsigned char* As = ism;
    unsigned char* Bs = ism + 2 * ASZ;
    float* ASC = reinterpret_cast<float*>(ism + 2 * ASZ + 2 * BSZ);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M, gid = lane >> 2, tig = lane & 3;
    const int n0 = blockIdx.x * BN_, m0 = blockIdx.y * BM_;
    const int cnt = min(BN_, p.T - n0);
    const int G = K / 32;
    auto issue = [&](int st, int buf) {
        unsigned char* Asb = As + (size_t) buf * ASZ;
        unsigned char* Bsb = Bs + (size_t) buf * BSZ;
        float* ascb = ASC + (size_t) buf * BN_ * 4;
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int id = tid + GT * j, r = id >> 3, ch = id & 7;
            const long m = min(m0 + r, p.M - 1);
            i8_cp_async16(Asb + r * LDS + ch * 16, p.wc + m * K + st * BK + ch * 16, true);
        }
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            const int id = tid + GT * j, r = id >> 3, ch = id & 7;
            const bool ok = r < cnt;
            const long t = ok ? n0 + r : n0;
            i8_cp_async16(Bsb + r * LDS + ch * 16, p.xc + t * K + st * BK + ch * 16, ok);
        }
        if (tid < BN_) {
            const bool ok = tid < cnt;
            const long t = ok ? n0 + tid : n0;
            i8_cp_async16(ascb + tid * 4, p.xs + t * G + st * 4, ok);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    issue(0, 0);
    if (NST > 1) issue(1, 1);
#pragma unroll 1
    for (int st = 0; st < NST; ++st) {
        if (st + 1 < NST) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int buf = st & 1;
        const unsigned char* Asb = As + (size_t) buf * ASZ;
        const unsigned char* Bsb = Bs + (size_t) buf * BSZ;
        const float* ascb = ASC + (size_t) buf * BN_ * 4;
#pragma unroll 1
        for (int gl = 0; gl < 4; ++gl) {
            const int gg = st * 4 + gl;
            unsigned a[MT][4];
            float dw[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int rbase = wm * MT * 16 + mt * 16 + gid;
                const unsigned char* r0 = Asb + rbase * LDS + gl * 32;
                const unsigned char* r1 = r0 + 8 * LDS;
                a[mt][0] = *reinterpret_cast<const unsigned*>(r0 + 4 * tig);
                a[mt][1] = *reinterpret_cast<const unsigned*>(r1 + 4 * tig);
                a[mt][2] = *reinterpret_cast<const unsigned*>(r0 + 16 + 4 * tig);
                a[mt][3] = *reinterpret_cast<const unsigned*>(r1 + 16 + 4 * tig);
                const int mrow0 = m0 + wm * MT * 16 + mt * 16 + gid;
                const int mrow1 = mrow0 + 8;
                dw[mt][0] = f16_f32(__ldg(p.ws + (long) min(mrow0, p.M - 1) * G + gg));
                dw[mt][1] = f16_f32(__ldg(p.ws + (long) min(mrow1, p.M - 1) * G + gg));
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int brow = wn * NT * 8 + nt * 8 + gid;
                const unsigned char* rb = Bsb + brow * LDS + gl * 32;
                const unsigned b0 = *reinterpret_cast<const unsigned*>(rb + 4 * tig);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(rb + 16 + 4 * tig);
                const int tloc = wn * NT * 8 + nt * 8 + 2 * tig;
                const float da0 = ascb[tloc * 4 + gl], da1 = ascb[(tloc + 1) * 4 + gl];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int iv[4] = {0, 0, 0, 0};
                    tc_mma_i8(iv, a[mt], b0, b1);
                    acc[mt][nt][0] = __fmaf_rn((float) iv[0], dw[mt][0] * da0, acc[mt][nt][0]);
                    acc[mt][nt][1] = __fmaf_rn((float) iv[1], dw[mt][0] * da1, acc[mt][nt][1]);
                    acc[mt][nt][2] = __fmaf_rn((float) iv[2], dw[mt][1] * da0, acc[mt][nt][2]);
                    acc[mt][nt][3] = __fmaf_rn((float) iv[3], dw[mt][1] * da1, acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
        if (st + 2 < NST) issue(st + 2, buf);
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int m0r = m0 + wm * MT * 16 + mt * 16 + gid;
            const int n0r = n0 + wn * NT * 8 + nt * 8 + 2 * tig;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int m = m0r + hf * 8;
                if (m >= p.M) continue;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0r + c;
                    if (n >= p.T) continue;
                    float v = acc[mt][nt][2 * hf + c];
                    if (p.epi == EPI_SQRELU) sqrelu(v);
                    else if (p.epi == EPI_ADD) v += p.Y[(size_t) n * p.ldy + m];
                    p.Y[(size_t) n * p.ldy + m] = v;
                }
            }
        }
}

template <int K>
inline void gemm_i8_q8_launch(const Q8I8P& p, cudaStream_t s) {
    static bool attr = false;
    if (!attr) {
        constexpr int smem = 2 * (128 * 144 + 64 * 144 + 64 * 4 * 4);
        M5_CK(cudaFuncSetAttribute(k_gemm_i8_q8<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr = true;
    }
    const dim3 grid((p.T + 63) / 64, (p.M + 127) / 128);
    constexpr int smem = 2 * (128 * 144 + 64 * 144 + 64 * 4 * 4);
    k_gemm_i8_q8<K><<<grid, 256, smem, s>>>(p);
    M5_CK(cudaGetLastError());
}

inline bool gemm_i8_q8_dispatch(const WQ& w, const int8_t* xc, const float* xs, float* Y, int ldy, int K, int T, int epi, cudaStream_t s) {
    Q8I8P p{};
    p.wc = (const int8_t*) w.p[0]; p.ws = (const uint16_t*) w.p[1];
    p.xc = xc; p.xs = xs; p.M = w.rows; p.T = T; p.ldy = ldy; p.epi = epi; p.Y = Y;
    switch (K) {
        case E: gemm_i8_q8_launch<E>(p, s); return true;
        case LD: gemm_i8_q8_launch<LD>(p, s); return true;
        case GDN_OUT: gemm_i8_q8_launch<GDN_OUT>(p, s); return true;
        case ATT_QD: gemm_i8_q8_launch<ATT_QD>(p, s); return true;
        case FF_DENSE: gemm_i8_q8_launch<FF_DENSE>(p, s); return true;
        default: return false;
    }
}

// ------------------------------------------------------------------------------- Q6_0 GEMV (packed 6-bit, DP4A)
__device__ __forceinline__ uint32_t pack4_s6(uint32_t ch) {
    const int s0 = ((int) (ch << 26)) >> 26;
    const int s1 = ((int) ((ch >> 6) << 26)) >> 26;
    const int s2 = ((int) ((ch >> 12) << 26)) >> 26;
    const int s3 = ((int) ((ch >> 18) << 26)) >> 26;
    return ((uint32_t) (uint8_t) s0) | ((uint32_t) (uint8_t) s1 << 8) |
           ((uint32_t) (uint8_t) s2 << 16) | ((uint32_t) (uint8_t) s3 << 24);
}
__device__ __forceinline__ void q6_unpack6(const uint2 (&q)[3], uint32_t (&wv)[8]) {
    const uint32_t w0 = q[0].x, w1 = q[0].y, w2 = q[1].x, w3 = q[1].y, w4 = q[2].x, w5 = q[2].y;
    const uint32_t c0 = w0 & 0xFFFFFFu;
    const uint32_t c1 = ((w0 >> 24) | (w1 << 8)) & 0xFFFFFFu;
    const uint32_t c2 = ((w1 >> 16) | (w2 << 16)) & 0xFFFFFFu;
    const uint32_t c3 = w2 >> 8;
    const uint32_t c4 = w3 & 0xFFFFFFu;
    const uint32_t c5 = ((w3 >> 24) | (w4 << 8)) & 0xFFFFFFu;
    const uint32_t c6 = ((w4 >> 16) | (w5 << 16)) & 0xFFFFFFu;
    const uint32_t c7 = w5 >> 8;
    wv[0] = pack4_s6(c0); wv[1] = pack4_s6(c1); wv[2] = pack4_s6(c2); wv[3] = pack4_s6(c3);
    wv[4] = pack4_s6(c4); wv[5] = pack4_s6(c5); wv[6] = pack4_s6(c6); wv[7] = pack4_s6(c7);
}
__device__ __forceinline__ void q6_unpack_group(const uint8_t* p, uint32_t (&wv)[8]) {
    uint2 q[3];
    q[0] = *reinterpret_cast<const uint2*>(p);
    q[1] = *reinterpret_cast<const uint2*>(p + 8);
    q[2] = *reinterpret_cast<const uint2*>(p + 16);
    q6_unpack6(q, wv);
}

template <int R>
__global__ void k_gemv_q6_dp4a(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                               const int8_t* __restrict__ xq, int qstride, const float* __restrict__ xs, int sstride,
                               float* __restrict__ y, int ystride, int K, int rows, int rows0, int rows1, int epi) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = rows0 + blockIdx.x * (blockDim.x >> 5) + warp;
    const int nr = rows1 - rows0;
    if (blockIdx.x * (blockDim.x >> 5) + warp >= nr) return;
    const int nb = K / 32;
    const uint8_t* cr = codes + (size_t) row * nb * 24;
    const uint16_t* sr = scales + (size_t) row * nb;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int kc = lane; kc < nb; kc += 32) {
        uint32_t wv[8];
        q6_unpack_group(cr + (size_t) kc * 24, wv);
        const float ws = f16_f32(sr[kc]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int8_t* xr = xq + (size_t) r * qstride + (size_t) kc * 32;
            const int4 q0 = __ldg(reinterpret_cast<const int4*>(xr));
            const int4 q1 = __ldg(reinterpret_cast<const int4*>(xr + 16));
            const int qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            int s = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) s = __dp4a((int) wv[i], qv[i], s);
            acc[r] = fmaf((float) s, ws * xs[(size_t) r * sstride + kc], acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = warp_sum(acc[r]);
        if (lane == 0) {
            if (epi == EPI_SQRELU) sqrelu(v);
            else if (epi == EPI_ADD) v += y[(size_t) r * ystride + row];
            y[(size_t) r * ystride + row] = v;
        }
    }
}
__global__ void k_embed_q6(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                           const int* __restrict__ tok, int R, float* __restrict__ streams) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int t = tok[r];
    const int nb = E / 32;
    const uint8_t* cr = codes + (size_t) t * nb * 24;
    const uint16_t* sr = scales + (size_t) t * nb;
    float* sp = streams + (size_t) r * HC * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const int g = e >> 5, j = e & 31, gg = j >> 2, jj = j & 3;
        const uint8_t* p = cr + (size_t) g * 24 + 3 * gg;
        const uint32_t pk = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
        int v = (int) ((pk >> (6 * jj)) & 63u);
        if (v >= 32) v -= 64;
        const float f = (float) v * f16_f32(sr[g]);
        sp[e] = f; sp[E + e] = f; sp[2 * E + e] = f;
    }
}
__global__ void k_embed_row_q6(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                               const int* __restrict__ tok_ptr, float* __restrict__ out) {
    const int t = *tok_ptr;
    const int nb = E / 32;
    const uint8_t* cr = codes + (size_t) t * nb * 24;
    const uint16_t* sr = scales + (size_t) t * nb;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const int g = e >> 5, j = e & 31, gg = j >> 2, jj = j & 3;
        const uint8_t* p = cr + (size_t) g * 24 + 3 * gg;
        const uint32_t pk = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
        int v = (int) ((pk >> (6 * jj)) & 63u);
        if (v >= 32) v -= 64;
        out[e] = (float) v * f16_f32(sr[g]);
    }
}
__global__ void k_embed_rows_q6(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                const int* __restrict__ tok, int base, int start, int N, float* __restrict__ out) {
    const int j = blockIdx.x;
    if (j >= N) return;
    const int t = tok[start + j - base];
    const int nb = E / 32;
    const uint8_t* cr = codes + (size_t) t * nb * 24;
    const uint16_t* sr = scales + (size_t) t * nb;
    float* op = out + (size_t) j * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const int g = e >> 5, j2 = e & 31, gg = j2 >> 2, jj = j2 & 3;
        const uint8_t* p = cr + (size_t) g * 24 + 3 * gg;
        const uint32_t pk = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
        int v = (int) ((pk >> (6 * jj)) & 63u);
        if (v >= 32) v -= 64;
        op[e] = (float) v * f16_f32(sr[g]);
    }
}

// ------------------------------------------------------------------------------- BF16 GEMV (batched R rows, exact fp32 dot)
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


// ------------------------------------------------------------------------------- BF16 GEMM for prefill
// Y[t][row] = sum_k X[t][k] * W[row][k]; tiles BM=256 tokens, BN=32 rows, BK=32; fp32 accum.
// epi: EPI_NONE, EPI_SQRELU, EPI_ADD (Y += result).
__global__ void k_gemm_bf16(const void* __restrict__ wv, const float* __restrict__ x, int ldx,
                            float* __restrict__ y, int ldy, int K, int rows, int T, int epi) {
    const uint16_t* W = (const uint16_t*) wv;
    const int row0 = blockIdx.x * 32;
    const int tok0 = blockIdx.y * 256;
    const int tid = threadIdx.x;
    const int tx = tid & 7, ty = tid >> 3;   // tx: 4 rows, ty: 8 tokens (ty 0..31)
    __shared__ float sX[32 * 260];
    __shared__ float sW[32 * 36];
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    const int trows = (rows - row0 < 32) ? (rows - row0) : 32;
    for (int k0 = 0; k0 < K; k0 += 32) {
        // load X tile [tok][k] -> sX[k][tok] (stride 260)
        for (int c = 0; c < 8; ++c) {
            const int id = tid + c * 256;   // 0..2047 = 256 tokens * 8 float4 chunks
            const int tok = id >> 3, kc = id & 7;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok0 + tok < T) v = *reinterpret_cast<const float4*>(x + (size_t) (tok0 + tok) * ldx + k0 + kc * 4);
            sX[(kc * 4 + 0) * 260 + tok] = v.x;
            sX[(kc * 4 + 1) * 260 + tok] = v.y;
            sX[(kc * 4 + 2) * 260 + tok] = v.z;
            sX[(kc * 4 + 3) * 260 + tok] = v.w;
        }
        // load W tile [row][k] (bf16) -> sW[k][row] (stride 36)
        {
            const int wr = tid >> 3, wc = tid & 7;   // wr 0..31, wc 0..7 (4 values each)
            if (wr < trows) {
                const uint16_t* src = W + (size_t) (row0 + wr) * K + k0 + wc * 4;
                const uint2 raw = *reinterpret_cast<const uint2*>(src);
                const uint32_t u0 = raw.x, u1 = raw.y;
                sW[(wc * 4 + 0) * 36 + wr] = __uint_as_float((u0 & 0xFFFFu) << 16);
                sW[(wc * 4 + 1) * 36 + wr] = __uint_as_float(u0 & 0xFFFF0000u);
                sW[(wc * 4 + 2) * 36 + wr] = __uint_as_float((u1 & 0xFFFFu) << 16);
                sW[(wc * 4 + 3) * 36 + wr] = __uint_as_float(u1 & 0xFFFF0000u);
            } else {
                sW[(wc * 4 + 0) * 36 + wr] = 0.f; sW[(wc * 4 + 1) * 36 + wr] = 0.f;
                sW[(wc * 4 + 2) * 36 + wr] = 0.f; sW[(wc * 4 + 3) * 36 + wr] = 0.f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float4 xa = *reinterpret_cast<const float4*>(&sX[kk * 260 + ty * 8]);
            const float4 xb = *reinterpret_cast<const float4*>(&sX[kk * 260 + ty * 8 + 4]);
            const float4 w4 = *reinterpret_cast<const float4*>(&sW[kk * 36 + tx * 4]);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const float wv4[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(xv[i], wv4[j], acc[i][j]);
        }
        __syncthreads();
    }
    // epilogue
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = tok0 + ty * 8 + i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row0 + tx * 4 + j;
            if (row >= rows) continue;
            float v = acc[i][j];
            if (epi == EPI_SQRELU) sqrelu(v);
            else if (epi == EPI_ADD) v += y[(size_t) t * ldy + row];
            y[(size_t) t * ldy + row] = v;
        }
    }
}


// Q8_0 dense GEMM for prefill (same tiling/epilogue as k_gemm_fp8).
__global__ void k_gemm_q8(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                          const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                          int K, int rows, int T, int epi) {
    const int row0 = blockIdx.x * 32, tok0 = blockIdx.y * 256;
    const int tid = threadIdx.x;
    const int tx = tid & 7, ty = tid >> 3;
    __shared__ float sX[32 * 260];
    __shared__ float sW[32 * 36];
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    const int trows = (rows - row0 < 32) ? (rows - row0) : 32;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int c = 0; c < 8; ++c) {
            const int id = tid + c * 256;
            const int tok = id >> 3, kc = id & 7;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok0 + tok < T) v = *reinterpret_cast<const float4*>(x + (size_t) (tok0 + tok) * ldx + k0 + kc * 4);
            sX[(kc * 4 + 0) * 260 + tok] = v.x; sX[(kc * 4 + 1) * 260 + tok] = v.y;
            sX[(kc * 4 + 2) * 260 + tok] = v.z; sX[(kc * 4 + 3) * 260 + tok] = v.w;
        }
        {
            const int wr = tid >> 3, wc = tid & 7;
            if (wr < trows) {
                const int grow = row0 + wr;
                const uint32_t c4 = *reinterpret_cast<const uint32_t*>(codes + (size_t) grow * K + k0 + wc * 4);
                const float sc = f16_f32(scales[(size_t) grow * (K / 32) + k0 / 32]);
                sW[(wc * 4 + 0) * 36 + wr] = (float) (int8_t) (c4 & 0xFFu) * sc;
                sW[(wc * 4 + 1) * 36 + wr] = (float) (int8_t) ((c4 >> 8) & 0xFFu) * sc;
                sW[(wc * 4 + 2) * 36 + wr] = (float) (int8_t) ((c4 >> 16) & 0xFFu) * sc;
                sW[(wc * 4 + 3) * 36 + wr] = (float) (int8_t) (c4 >> 24) * sc;
            } else {
                sW[(wc * 4 + 0) * 36 + wr] = 0.f; sW[(wc * 4 + 1) * 36 + wr] = 0.f;
                sW[(wc * 4 + 2) * 36 + wr] = 0.f; sW[(wc * 4 + 3) * 36 + wr] = 0.f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float4 xa = *reinterpret_cast<const float4*>(&sX[kk * 260 + ty * 8]);
            const float4 xb = *reinterpret_cast<const float4*>(&sX[kk * 260 + ty * 8 + 4]);
            const float4 w4 = *reinterpret_cast<const float4*>(&sW[kk * 36 + tx * 4]);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const float wv4[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(xv[i], wv4[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = tok0 + ty * 8 + i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row0 + tx * 4 + j;
            if (row >= rows) continue;
            float v = acc[i][j];
            if (epi == EPI_SQRELU) sqrelu(v);
            else if (epi == EPI_ADD) v += y[(size_t) t * ldy + row];
            y[(size_t) t * ldy + row] = v;
        }
    }
}

// FP8 dense GEMM for prefill (same tiling/epilogue as k_gemm_bf16).
__global__ void k_gemm_fp8(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                           const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                           int K, int rows, int T, int epi) {
    const int row0 = blockIdx.x * 32, tok0 = blockIdx.y * 256;
    const int tid = threadIdx.x;
    const int tx = tid & 7, ty = tid >> 3;
    __shared__ float sX[32 * 260];
    __shared__ float sW[32 * 36];
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    const int trows = (rows - row0 < 32) ? (rows - row0) : 32;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int c = 0; c < 8; ++c) {
            const int id = tid + c * 256;
            const int tok = id >> 3, kc = id & 7;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok0 + tok < T) v = *reinterpret_cast<const float4*>(x + (size_t) (tok0 + tok) * ldx + k0 + kc * 4);
            sX[(kc * 4 + 0) * 260 + tok] = v.x; sX[(kc * 4 + 1) * 260 + tok] = v.y;
            sX[(kc * 4 + 2) * 260 + tok] = v.z; sX[(kc * 4 + 3) * 260 + tok] = v.w;
        }
        {
            const int wr = tid >> 3, wc = tid & 7;
            if (wr < trows) {
                const int grow = row0 + wr;
                const uint32_t c4 = *reinterpret_cast<const uint32_t*>(codes + (size_t) grow * K + k0 + wc * 4);
                const float sc = f16_f32(scales[(size_t) grow * (K / 32) + k0 / 32]);
                sW[(wc * 4 + 0) * 36 + wr] = e4m3_f32(c4 & 0xFFu) * sc;
                sW[(wc * 4 + 1) * 36 + wr] = e4m3_f32((c4 >> 8) & 0xFFu) * sc;
                sW[(wc * 4 + 2) * 36 + wr] = e4m3_f32((c4 >> 16) & 0xFFu) * sc;
                sW[(wc * 4 + 3) * 36 + wr] = e4m3_f32(c4 >> 24) * sc;
            } else {
                sW[(wc * 4 + 0) * 36 + wr] = 0.f; sW[(wc * 4 + 1) * 36 + wr] = 0.f;
                sW[(wc * 4 + 2) * 36 + wr] = 0.f; sW[(wc * 4 + 3) * 36 + wr] = 0.f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float4 xa = *reinterpret_cast<const float4*>(&sX[kk * 260 + ty * 8]);
            const float4 xb = *reinterpret_cast<const float4*>(&sX[kk * 260 + ty * 8 + 4]);
            const float4 w4 = *reinterpret_cast<const float4*>(&sW[kk * 36 + tx * 4]);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const float wv4[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(xv[i], wv4[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = tok0 + ty * 8 + i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row0 + tx * 4 + j;
            if (row >= rows) continue;
            float v = acc[i][j];
            if (epi == EPI_SQRELU) sqrelu(v);
            else if (epi == EPI_ADD) v += y[(size_t) t * ldy + row];
            y[(size_t) t * ldy + row] = v;
        }
    }
}

// ------------------------------------------------------------------------------- BF16 tensor-core GEMM (prefill)
// Same contract as k_gemm_bf16; tiles BM=256 tokens x BN=32 rows x BK=32, 8 warps, WMMA m16n16k16 BF16.
__global__ void __launch_bounds__(256) k_gemm_bf16_tc(const void* __restrict__ wv, const uint16_t* __restrict__ wsc,
                                                       const float* __restrict__ x, int ldx,
                                                       float* __restrict__ y, int ldy, int K, int rows, int T, int epi) {
    const uint16_t* W = (const uint16_t*) wv;
    const uint8_t* W8 = (const uint8_t*) wv;
    const int row0 = blockIdx.x * 32, tok0 = blockIdx.y * 256;
    const int tid = threadIdx.x;
    __shared__ __align__(32) __nv_bfloat16 sA[256][32];
    __shared__ __align__(32) __nv_bfloat16 sB[32][32];
    __shared__ __align__(128) float sC[8][256];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wmma::fill_fragment(acc[i], 0.f);
    const int warp = tid >> 5, lane = tid & 31;
    const int nt = warp >> 2;      // output-row tile (0..1), 16 rows each
    const int ml = warp & 3;       // token m-lane (0..3), 4 tiles of 16 tokens
    const int trows = (rows - row0 < 32) ? (rows - row0) : 32;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int c = 0; c < 8; ++c) {
            const int id = tid + c * 256;
            const int tok = id >> 3, kc = id & 7;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok0 + tok < T) v = *reinterpret_cast<const float4*>(x + (size_t) (tok0 + tok) * ldx + k0 + kc * 4);
            sA[tok][kc * 4 + 0] = __float2bfloat16(v.x);
            sA[tok][kc * 4 + 1] = __float2bfloat16(v.y);
            sA[tok][kc * 4 + 2] = __float2bfloat16(v.z);
            sA[tok][kc * 4 + 3] = __float2bfloat16(v.w);
        }
        {
            const int br = tid >> 3, bc = tid & 7;
            const int grow = row0 + br;
            if (br < trows) {
                if (wsc) {
                    const uint32_t c4 = *reinterpret_cast<const uint32_t*>(W8 + (size_t) grow * K + k0 + bc * 4);
                    const float sc = f16_f32(wsc[(size_t) grow * (K / 32) + k0 / 32]);
                    sB[br][bc * 4 + 0] = __float2bfloat16(e4m3_f32(c4 & 0xFFu) * sc);
                    sB[br][bc * 4 + 1] = __float2bfloat16(e4m3_f32((c4 >> 8) & 0xFFu) * sc);
                    sB[br][bc * 4 + 2] = __float2bfloat16(e4m3_f32((c4 >> 16) & 0xFFu) * sc);
                    sB[br][bc * 4 + 3] = __float2bfloat16(e4m3_f32(c4 >> 24) * sc);
                } else {
                    const uint16_t* src = W + (size_t) grow * K + k0 + bc * 4;
                    sB[br][bc * 4 + 0] = __ushort_as_bfloat16(src[0]);
                    sB[br][bc * 4 + 1] = __ushort_as_bfloat16(src[1]);
                    sB[br][bc * 4 + 2] = __ushort_as_bfloat16(src[2]);
                    sB[br][bc * 4 + 3] = __ushort_as_bfloat16(src[3]);
                }
            } else {
                sB[br][bc * 4 + 0] = __float2bfloat16(0.f); sB[br][bc * 4 + 1] = __float2bfloat16(0.f);
                sB[br][bc * 4 + 2] = __float2bfloat16(0.f); sB[br][bc * 4 + 3] = __float2bfloat16(0.f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &sB[nt * 16][kk], 32);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int mt = ml + 4 * m;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &sA[mt * 16][kk], 32);
                wmma::mma_sync(acc[m], fa, fb, acc[m]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int mt = ml + 4 * m;
        wmma::store_matrix_sync(&sC[warp][0], acc[m], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int tt = idx >> 4, rr = idx & 15;
            const int t = tok0 + mt * 16 + tt, row = row0 + nt * 16 + rr;
            if (t < T && row < rows) {
                float v = sC[warp][idx];
                if (epi == EPI_SQRELU) sqrelu(v);
                else if (epi == EPI_ADD) v += y[(size_t) t * ldy + row];
                y[(size_t) t * ldy + row] = v;
            }
        }
        __syncwarp();
    }
}


// Wider tensor-core tile BM=256 tokens x BN=64 rows (8 accum fragments per warp).
__global__ void __launch_bounds__(256) k_gemm_bf16_tc2(const void* __restrict__ wv, const float* __restrict__ x, int ldx,
                                                        float* __restrict__ y, int ldy, int K, int rows, int T, int epi) {
    const uint16_t* W = (const uint16_t*) wv;
    const int row0 = blockIdx.x * 64, tok0 = blockIdx.y * 256;
    const int tid = threadIdx.x;
    __shared__ __align__(32) __nv_bfloat16 sA[256][32];
    __shared__ __align__(32) __nv_bfloat16 sB[64][32];
    __shared__ __align__(128) float sC[8][256];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wmma::fill_fragment(acc[i], 0.f);
    const int warp = tid >> 5, lane = tid & 31;
    const int nt = warp & 3;       // 4 N-tiles of 16 rows
    const int ml = warp >> 2;      // 2 M-lanes, 8 M-tiles each
    const int nrows = (rows - row0 < 64) ? (rows - row0) : 64;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int c = 0; c < 8; ++c) {
            const int id = tid + c * 256;
            const int tok = id >> 3, kc = id & 7;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok0 + tok < T) v = *reinterpret_cast<const float4*>(x + (size_t) (tok0 + tok) * ldx + k0 + kc * 4);
            sA[tok][kc * 4 + 0] = __float2bfloat16(v.x);
            sA[tok][kc * 4 + 1] = __float2bfloat16(v.y);
            sA[tok][kc * 4 + 2] = __float2bfloat16(v.z);
            sA[tok][kc * 4 + 3] = __float2bfloat16(v.w);
        }
        for (int c = 0; c < 2; ++c) {
            const int id = tid + c * 256;      // 512 chunks of 4 bf16 = 64 rows * 8 chunks
            const int br = id >> 3, bc = id & 7;
            if (br < nrows) {
                const uint16_t* src = W + (size_t) (row0 + br) * K + k0 + bc * 4;
                sB[br][bc * 4 + 0] = __ushort_as_bfloat16(src[0]);
                sB[br][bc * 4 + 1] = __ushort_as_bfloat16(src[1]);
                sB[br][bc * 4 + 2] = __ushort_as_bfloat16(src[2]);
                sB[br][bc * 4 + 3] = __ushort_as_bfloat16(src[3]);
            } else {
                sB[br][bc * 4 + 0] = __float2bfloat16(0.f); sB[br][bc * 4 + 1] = __float2bfloat16(0.f);
                sB[br][bc * 4 + 2] = __float2bfloat16(0.f); sB[br][bc * 4 + 3] = __float2bfloat16(0.f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &sB[nt * 16][kk], 32);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int mt = ml + 2 * m;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &sA[mt * 16][kk], 32);
                wmma::mma_sync(acc[m], fa, fb, acc[m]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int mt = ml + 2 * m;
        wmma::store_matrix_sync(&sC[warp][0], acc[m], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int tt = idx >> 4, rr = idx & 15;
            const int t = tok0 + mt * 16 + tt, row = row0 + nt * 16 + rr;
            if (t < T && row < rows) {
                float v = sC[warp][idx];
                if (epi == EPI_SQRELU) sqrelu(v);
                else if (epi == EPI_ADD) v += y[(size_t) t * ldy + row];
                y[(size_t) t * ldy + row] = v;
            }
        }
        __syncwarp();
    }
}

// ------------------------------------------------------------------------------- GDN
// conv1d (kernel 4, causal) + SiLU, updating per-channel history in place. Rows processed in order;
// if snap_hist != nullptr, saves the history after row 0 (for verify rollback).
__global__ void k_gdn_conv(const float* __restrict__ raw, const float* __restrict__ wq, const float* __restrict__ wk,
                           const float* __restrict__ wv, float* __restrict__ hist, float* __restrict__ out, int R,
                           float* __restrict__ snap_hist, int snap_count) {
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
        if (snap_hist && r < snap_count) {
            float* sp = snap_hist + (size_t) r * GDN_HIST_ELEMS + c * 3;
            sp[0] = h0; sp[1] = h1; sp[2] = h2;
        }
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
                            float* __restrict__ out, int R, float* __restrict__ snap_state, int snap_count) {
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
        if (snap_state && r < snap_count) {
            float* dst = snap_state + (size_t) r * GDN_S_ELEMS + (size_t) h * GDN_QK_D * GDN_V_D;
            for (int ii = 0; ii < 32; ++ii) {
                const int i = g + 4 * ii;
                dst[(size_t) i * GDN_V_D + j] = S[(size_t) i * GDN_V_D + j];
            }
        }
    }
}

// GDN delta-product over R rows with the state kept in registers (prefill chunks and decode),
// block = one head, G groups of 64 columns (G=4 -> 256 threads, G=8 -> 512, G=16 -> 1024).
template <int G>
__global__ void __launch_bounds__(G * 64) k_gdn_delta_reg(const float* __restrict__ convout, const float* __restrict__ gate,
                                                          const float* __restrict__ decay, const float* __restrict__ beta,
                                                          const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                          const float* __restrict__ o_norm, float* __restrict__ state,
                                                          float* __restrict__ out, int R, float* __restrict__ snap_state, int snap_count) {
    const int h = blockIdx.x;
    if (h >= GDN_H) return;
    const int tid = threadIdx.x;
    const int j = tid & 63, g = tid >> 6;
    constexpr int NI = GDN_QK_D / G;
    float* S = state + (size_t) h * GDN_QK_D * GDN_V_D;
    float Sreg[NI];
#pragma unroll
    for (int ii = 0; ii < NI; ++ii) {
        const int i = g + G * ii;
        Sreg[ii] = S[(size_t) i * GDN_V_D + j];
    }
    __shared__ float sq[GDN_QK_D];
    __shared__ float sk[GDN_NH * GDN_QK_D];
    __shared__ float sv[GDN_NH * GDN_V_D];
    __shared__ float red[G * GDN_V_D];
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
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) Sreg[ii] *= gd;
        for (int u = 0; u < GDN_NH; ++u) {
            const float bu = sigmoidf(beta[(size_t) r * GDN_BETA + h * GDN_NH + u]);
            const float* ku = sk + u * GDN_QK_D;
            const float* vu = sv + u * GDN_V_D;
            float psum = 0.f;
#pragma unroll
            for (int ii = 0; ii < NI; ++ii) {
                const int i = g + G * ii;
                psum = fmaf(Sreg[ii], ku[i], psum);
            }
            red[g * GDN_V_D + j] = psum;
            __syncthreads();
            if (g == 0) {
                float vp = 0.f;
#pragma unroll
                for (int gg = 0; gg < G; ++gg) vp += red[gg * GDN_V_D + j];
                diff[j] = bu * (vu[j] - vp);
            }
            __syncthreads();
            const float dj = diff[j];
#pragma unroll
            for (int ii = 0; ii < NI; ++ii) {
                const int i = g + G * ii;
                Sreg[ii] = fmaf(ku[i], dj, Sreg[ii]);
            }
        }
        float psum = 0.f;
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int i = g + G * ii;
            psum = fmaf(Sreg[ii], sq[i], psum);
        }
        red[g * GDN_V_D + j] = psum;
        __syncthreads();
        if (g == 0) {
            float ov = 0.f;
#pragma unroll
            for (int gg = 0; gg < G; ++gg) ov += red[gg * GDN_V_D + j];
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
        if (g == 0) out[(size_t) r * GDN_OUT + h * GDN_V_D + j] = osh[j] * invsh * o_norm[h * GDN_V_D + j];
        __syncthreads();
        if (snap_state && r < snap_count) {
            float* dst = snap_state + (size_t) r * GDN_S_ELEMS + (size_t) h * GDN_QK_D * GDN_V_D;
#pragma unroll
            for (int ii = 0; ii < NI; ++ii) {
                const int i = g + G * ii;
                dst[(size_t) i * GDN_V_D + j] = Sreg[ii];
            }
        }
    }
#pragma unroll
    for (int ii = 0; ii < NI; ++ii) {
        const int i = g + G * ii;
        S[(size_t) i * GDN_V_D + j] = Sreg[ii];
    }
}

// Column-parallel GDN delta-product: block = one head x 8 j-columns (8 warps, one column per warp).
// State S[i][j] is independent per column j; each warp keeps its column (4 values per lane) in registers
// and the per-head projection row is staged once in shared memory. Output is raw o = o * silu(gate);
// k_gdn_out_norm applies the per-head RMS norm afterwards. One __syncthreads per token row.
__global__ void __launch_bounds__(256) k_gdn_delta_col(const float* __restrict__ convout, const float* __restrict__ gate,
                                                        const float* __restrict__ decay, const float* __restrict__ beta,
                                                        const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                        float* __restrict__ state, float* __restrict__ raw_o, int R,
                                                        float* __restrict__ snap_state, int snap_count) {
    const int blocks_per_head = GDN_V_D / 8;
    const int h = blockIdx.x / blocks_per_head;
    const int j0 = (blockIdx.x - h * blocks_per_head) * 8;
    if (h >= GDN_H) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j = j0 + warp;
    const int i0 = lane, i1 = lane + 32, i2 = lane + 64, i3 = lane + 96;
    float* S = state + (size_t) h * GDN_QK_D * GDN_V_D;
    float s0 = S[(size_t) i0 * GDN_V_D + j], s1 = S[(size_t) i1 * GDN_V_D + j];
    float s2 = S[(size_t) i2 * GDN_V_D + j], s3 = S[(size_t) i3 * GDN_V_D + j];
    __shared__ float sq[GDN_QK_D];
    __shared__ float sk[GDN_NH * GDN_QK_D];
    __shared__ float sv[GDN_NH * GDN_V_D];
    const float a_eff = -expf(a_log[h]);
    for (int r = 0; r < R; ++r) {
        const float* co = convout + (size_t) r * GDN_CH;
        for (int x = tid; x < GDN_QK_D; x += blockDim.x) sq[x] = co[h * GDN_QK_D + x];
        for (int x = tid; x < GDN_NH * GDN_QK_D; x += blockDim.x) sk[x] = co[GDN_QD + (h * GDN_NH) * GDN_QK_D + x];
        for (int x = tid; x < GDN_NH * GDN_V_D; x += blockDim.x) sv[x] = co[GDN_QD + GDN_KD + (h * GDN_NH) * GDN_V_D + x];
        __syncthreads();
        const float sp = softplusf(decay[(size_t) r * GDN_H + h] + dt_bias[h]);
        const float gd = expf(a_eff * sp);
        s0 *= gd; s1 *= gd; s2 *= gd; s3 *= gd;
        for (int u = 0; u < GDN_NH; ++u) {
            const float* ku = sk + u * GDN_QK_D;
            const float* vu = sv + u * GDN_V_D;
            const float p = fmaf(s0, ku[i0], fmaf(s1, ku[i1], fmaf(s2, ku[i2], s3 * ku[i3])));
            float vp = p;
#pragma unroll
            for (int o = 16; o; o >>= 1) vp += __shfl_xor_sync(0xffffffffu, vp, o);
            const float bu = sigmoidf(beta[(size_t) r * GDN_BETA + h * GDN_NH + u]);
            const float dj = bu * (vu[j] - vp);
            s0 = fmaf(ku[i0], dj, s0); s1 = fmaf(ku[i1], dj, s1);
            s2 = fmaf(ku[i2], dj, s2); s3 = fmaf(ku[i3], dj, s3);
        }
        const float p = fmaf(s0, sq[i0], fmaf(s1, sq[i1], fmaf(s2, sq[i2], s3 * sq[i3])));
        float ov = p;
#pragma unroll
        for (int o = 16; o; o >>= 1) ov += __shfl_xor_sync(0xffffffffu, ov, o);
        if (lane == 0) {
            const float gv = gate[(size_t) r * GDN_OUT + h * GDN_V_D + j];
            raw_o[(size_t) r * GDN_H * GDN_V_D + h * GDN_V_D + j] = ov * siluf(gv);
        }
        if (snap_state && r < snap_count) {
            float* dst = snap_state + (size_t) r * GDN_S_ELEMS + (size_t) h * GDN_QK_D * GDN_V_D;
            if (lane == 0) {
                dst[(size_t) i0 * GDN_V_D + j] = s0; dst[(size_t) i1 * GDN_V_D + j] = s1;
                dst[(size_t) i2 * GDN_V_D + j] = s2; dst[(size_t) i3 * GDN_V_D + j] = s3;
            }
        }
        __syncthreads();
    }
    S[(size_t) i0 * GDN_V_D + j] = s0; S[(size_t) i1 * GDN_V_D + j] = s1;
    S[(size_t) i2 * GDN_V_D + j] = s2; S[(size_t) i3 * GDN_V_D + j] = s3;
}

__global__ void k_gdn_out_norm(const float* __restrict__ raw_o, const float* __restrict__ o_norm, int R, float* __restrict__ out) {
    const int r = blockIdx.x / GDN_H, h = blockIdx.x % GDN_H;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const float* src = raw_o + ((size_t) r * GDN_H + h) * GDN_V_D;
    float ss = 0.f;
    for (int j = tid; j < GDN_V_D; j += blockDim.x) ss += src[j] * src[j];
    __shared__ float red[8];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        for (int w = 0; w < 2; ++w) t += red[w];
        red[0] = 1.0f / sqrtf(t / (float) GDN_V_D + EPS);
    }
    __syncthreads();
    const float inv = red[0];
    float* dst = out + ((size_t) r * GDN_H + h) * GDN_V_D;
    const float* nrm = o_norm + h * GDN_V_D;
    for (int j = tid; j < GDN_V_D; j += blockDim.x) dst[j] = src[j] * inv * nrm[j];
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

// single-token attention for one head per block (grid 16 heads, one warp each); uses top-k selection list when
// visible length > IDX_TOPK (sel_ptr != nullptr)
template <int NW>
__global__ void __launch_bounds__(NW * 32) k_attn_dense(const float* __restrict__ q_row, const float* __restrict__ kv_k, const float* __restrict__ kv_v,
                                                         const int* __restrict__ pos_ptr, const int* __restrict__ sel_ptr, float* __restrict__ o_row) {
    const int head = blockIdx.x;
    if (head >= ATT_H) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p = *pos_ptr;
    const int nvis = p + 1;
    const bool sparse = (sel_ptr != nullptr) && (nvis > IDX_TOPK);
    const int n = sparse ? IDX_TOPK : nvis;
    __shared__ int sSel[IDX_TOPK];
    __shared__ float s_m[NW], s_l[NW], s_acc[NW][ATT_D];
    if (sparse) {
        for (int i = tid; i < IDX_TOPK; i += blockDim.x) sSel[i] = sel_ptr[i];
        __syncthreads();
    }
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
    for (int s = warp; s < n; s += NW) {
        const int j = sparse ? sSel[s] : s;
        const float* kj = kv_k + (size_t) j * ATT_KVD + lane * 8;
        const float4 k0 = *reinterpret_cast<const float4*>(kj);
        const float4 k1 = *reinterpret_cast<const float4*>(kj + 4);
        float dot = q[0] * k0.x + q[1] * k0.y + q[2] * k0.z + q[3] * k0.w +
                    q[4] * k1.x + q[5] * k1.y + q[6] * k1.z + q[7] * k1.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= scale;
        const float nm = fmaxf(m, dot);
        const float alpha = expf(m - nm);
        const float pv = expf(dot - nm);
        lsum = lsum * alpha + pv;
        const float* vj = kv_v + (size_t) j * ATT_KVD + lane * 8;
        const float4 v0 = *reinterpret_cast<const float4*>(vj);
        const float4 v1 = *reinterpret_cast<const float4*>(vj + 4);
        acc[0] = acc[0] * alpha + pv * v0.x; acc[1] = acc[1] * alpha + pv * v0.y;
        acc[2] = acc[2] * alpha + pv * v0.z; acc[3] = acc[3] * alpha + pv * v0.w;
        acc[4] = acc[4] * alpha + pv * v1.x; acc[5] = acc[5] * alpha + pv * v1.y;
        acc[6] = acc[6] * alpha + pv * v1.z; acc[7] = acc[7] * alpha + pv * v1.w;
        m = nm;
    }
    if (lane == 0) { s_m[warp] = m; s_l[warp] = lsum; }
#pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    if (warp == 0) {
        float M = -INFINITY;
        for (int w = 0; w < NW; ++w) if (s_l[w] > 0.f) M = fmaxf(M, s_m[w]);
        float wgt[NW];
        float tot = 0.f;
        for (int w = 0; w < NW; ++w) {
            const float ww = (s_l[w] > 0.f) ? expf(s_m[w] - M) : 0.f;
            wgt[w] = ww;
            tot += s_l[w] * ww;
        }
        const float inv = 1.0f / tot;
        float* op = o_row + head * ATT_D + lane * 8;
        float4 o0, o1;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (int w = 0; w < NW; ++w) {
            const float ww = wgt[w];
            const float* sa = s_acc[w] + lane * 8;
            a0 += sa[0] * ww; a1 += sa[1] * ww; a2 += sa[2] * ww; a3 += sa[3] * ww;
            a4 += sa[4] * ww; a5 += sa[5] * ww; a6 += sa[6] * ww; a7 += sa[7] * ww;
        }
        o0.x = a0 * inv; o0.y = a1 * inv; o0.z = a2 * inv; o0.w = a3 * inv;
        o1.x = a4 * inv; o1.y = a5 * inv; o1.z = a6 * inv; o1.w = a7 * inv;
        *reinterpret_cast<float4*>(op) = o0;
        *reinterpret_cast<float4*>(op + 4) = o1;
    }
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

// Single-warp router top-k for decode (R=1): 16 experts per lane in registers, 10 warp selects.
__global__ void __launch_bounds__(32) k_router_topk1(const float* __restrict__ logits, const float* __restrict__ bias,
                                                     int* __restrict__ ids, float* __restrict__ wts) {
    const int lane = threadIdx.x;
    __shared__ int s_ids[TOPK];
    __shared__ float s_lg[TOPK];
    float sc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) sc[j] = sigmoidf(logits[lane + j * 32]) + bias[lane + j * 32];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float best = -INFINITY; int bi = NEXP;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + j * 32;
            if (sc[j] > best || (sc[j] == best && e < bi)) { best = sc[j]; bi = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        bi = __shfl_sync(0xffffffffu, bi, 0);
        if (lane == 0) { s_ids[k] = bi; s_lg[k] = logits[bi]; }
#pragma unroll
        for (int j = 0; j < 16; ++j) if (lane + j * 32 == bi) sc[j] = -INFINITY;
    }
    __syncwarp();
    if (lane == 0) {
        float mx = s_lg[0];
#pragma unroll
        for (int k = 1; k < TOPK; ++k) mx = fmaxf(mx, logsigmoidf(s_lg[k]));
        double denom = 0.0;
        float ev[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            ids[k] = s_ids[k];
            ev[k] = expf(logsigmoidf(s_lg[k]) - mx);
            denom += (double) ev[k];
        }
#pragma unroll
        for (int k = 0; k < TOPK; ++k) wts[k] = (float) ((double) ROUTED_SCALE * (double) ev[k] / denom);
    }
}

__global__ void __launch_bounds__(256) k_router_topk2(const float* __restrict__ logits, const float* __restrict__ bias,
                                                      int* __restrict__ ids, float* __restrict__ wts) {
    __shared__ float sc[NEXP];
    __shared__ int s_ids[TOPK];
    __shared__ float s_lg[TOPK];
    const int tid = threadIdx.x;
    for (int e = tid; e < NEXP; e += 256) sc[e] = sigmoidf(logits[e]) + bias[e];
    __syncthreads();
    if (tid < 32) {
        const int lane = tid;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            float best = -INFINITY; int bi = NEXP;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = lane + j * 32;
                const float v = sc[e];
                if (v > best || (v == best && e < bi)) { best = v; bi = e; }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, best, o);
                const int oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
            }
            bi = __shfl_sync(0xffffffffu, bi, 0);
            if (lane == 0) { s_ids[k] = bi; s_lg[k] = logits[bi]; sc[bi] = -INFINITY; }
            __syncwarp();
        }
        if (lane == 0) {
            float lg[TOPK];
#pragma unroll
            for (int k = 0; k < TOPK; ++k) lg[k] = logsigmoidf(s_lg[k]);
            float mx = lg[0];
#pragma unroll
            for (int k = 1; k < TOPK; ++k) mx = fmaxf(mx, lg[k]);
            double denom = 0.0;
            float ev[TOPK];
#pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                ids[k] = s_ids[k];
                ev[k] = expf(lg[k] - mx);
                denom += (double) ev[k];
            }
#pragma unroll
            for (int k = 0; k < TOPK; ++k) wts[k] = (float) ((double) ROUTED_SCALE * (double) ev[k] / denom);
        }
    }
}
__global__ void __launch_bounds__(256) k_router_topk2r(const float* __restrict__ logits, const float* __restrict__ bias, int R,
                                                       int* __restrict__ ids_all, float* __restrict__ wts_all) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const float* logits_r = logits + (size_t) r * NEXP;
    int* ids = ids_all + (size_t) r * TOPK;
    float* wts = wts_all + (size_t) r * TOPK;
    __shared__ float sc[NEXP];
    __shared__ int s_ids[TOPK];
    __shared__ float s_lg[TOPK];
    const int tid = threadIdx.x;
    for (int e = tid; e < NEXP; e += 256) sc[e] = sigmoidf(logits_r[e]) + bias[e];
    __syncthreads();
    if (tid < 32) {
        const int lane = tid;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            float best = -INFINITY; int bi = NEXP;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = lane + j * 32;
                const float v = sc[e];
                if (v > best || (v == best && e < bi)) { best = v; bi = e; }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, best, o);
                const int oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
            }
            bi = __shfl_sync(0xffffffffu, bi, 0);
            if (lane == 0) { s_ids[k] = bi; s_lg[k] = logits_r[bi]; sc[bi] = -INFINITY; }
            __syncwarp();
        }
        if (lane == 0) {
            float mx = logsigmoidf(s_lg[0]);
#pragma unroll
            for (int k = 1; k < TOPK; ++k) mx = fmaxf(mx, logsigmoidf(s_lg[k]));
            double denom = 0.0;
            float ev[TOPK];
#pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                ids[k] = s_ids[k];
                ev[k] = expf(logsigmoidf(s_lg[k]) - mx);
                denom += (double) ev[k];
            }
#pragma unroll
            for (int k = 0; k < TOPK; ++k) wts[k] = (float) ((double) ROUTED_SCALE * (double) ev[k] / denom);
        }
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
    __shared__ float s_lat[LD + LD / 32];
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = e2m1_code(threadIdx.x);
    for (int i = threadIdx.x; i < LD; i += blockDim.x) {
        const int kc = i >> 5, j = i & 31;
        s_lat[kc * 33 + j] = latent[(size_t) r * LD + i];
    }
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
            const float* xp = s_lat + kc * 33;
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

// MoE up decode like down: block = (expert slot, 32 rows), 8 warps x 4 rows, latent staged once.
__global__ void k_moe_up_parts(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                               const float* __restrict__ latent, const int* __restrict__ ids, int R, float* __restrict__ h_out) {
    const int r = blockIdx.y / TOPK, k = blockIdx.y % TOPK;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 32 + warp * 4;
    __shared__ float s_lat[LD + LD / 32];
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = e2m1_code(threadIdx.x);
    for (int i = threadIdx.x; i < LD; i += blockDim.x) {
        const int kc = i >> 5, j = i & 31;
        s_lat[kc * 33 + j] = latent[(size_t) r * LD + i];
    }
    __syncthreads();
    const int e = ids[(size_t) r * TOPK + k];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int row = row0 + rr;
        if (row >= FF_EXP) continue;
        const uint8_t* cp = codes + ((size_t) e * FF_EXP + row) * (LD / 2);
        const uint8_t* sp = scales + ((size_t) e * FF_EXP + row) * (LD / 32);
        float acc = 0.f;
        for (int kc = lane; kc < LD / 32; kc += 32) {
            const int4 c4 = *reinterpret_cast<const int4*>(cp + kc * 16);
            const uint32_t cw[4] = {(uint32_t) c4.x, (uint32_t) c4.y, (uint32_t) c4.z, (uint32_t) c4.w};
            const float sc = e8m0_f32(sp[kc]);
            float s = 0.f;
            const float* xp = s_lat + kc * 33;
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

// Grouped MoE up decode: each warp handles NG expert slots for its row (grid.y = R*ceil(TOPK/NG)).
template <int NG>
__global__ void k_moe_up_grp(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                             const float* __restrict__ latent, const int* __restrict__ ids, int R, float* __restrict__ h_out) {
    constexpr int NGRP = (TOPK + NG - 1) / NG;
    const int r = blockIdx.y / NGRP, grp = blockIdx.y % NGRP;
    const int k0 = grp * NG;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= FF_EXP) return;
    __shared__ float s_lat[LD + LD / 32];
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = e2m1_code(threadIdx.x);
    for (int i = threadIdx.x; i < LD; i += blockDim.x) {
        const int kc = i >> 5, j = i & 31;
        s_lat[kc * 33 + j] = latent[(size_t) r * LD + i];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NG; ++u) {
        const int k = k0 + u;
        if (k >= TOPK) break;
        const int e = ids[(size_t) r * TOPK + k];
        const uint8_t* cp = codes + ((size_t) e * FF_EXP + row) * (LD / 2);
        const uint8_t* sp = scales + ((size_t) e * FF_EXP + row) * (LD / 32);
        float acc = 0.f;
        for (int kc = lane; kc < LD / 32; kc += 32) {
            const int4 c4 = *reinterpret_cast<const int4*>(cp + kc * 16);
            const uint32_t cw[4] = {(uint32_t) c4.x, (uint32_t) c4.y, (uint32_t) c4.z, (uint32_t) c4.w};
            const float sc = e8m0_f32(sp[kc]);
            float s = 0.f;
            const float* xp = s_lat + kc * 33;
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

// Split-expert MoE up for decode: block = (expert slot, 4 output rows), no 10-expert serial loop.
__global__ void k_moe_up_split(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                               const float* __restrict__ latent, const int* __restrict__ ids, int R, float* __restrict__ h_out) {
    const int r = blockIdx.y / TOPK, k = blockIdx.y % TOPK;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= FF_EXP) return;
    __shared__ float s_lat[LD + LD / 32];
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = e2m1_code(threadIdx.x);
    for (int i = threadIdx.x; i < LD; i += blockDim.x) {
        const int kc = i >> 5, j = i & 31;
        s_lat[kc * 33 + j] = latent[(size_t) r * LD + i];
    }
    __syncthreads();
    const int e = ids[(size_t) r * TOPK + k];
    const uint8_t* cp = codes + ((size_t) e * FF_EXP + row) * (LD / 2);
    const uint8_t* sp = scales + ((size_t) e * FF_EXP + row) * (LD / 32);
    float acc = 0.f;
    for (int kc = lane; kc < LD / 32; kc += 32) {
        const int4 c4 = *reinterpret_cast<const int4*>(cp + kc * 16);
        const uint32_t cw[4] = {(uint32_t) c4.x, (uint32_t) c4.y, (uint32_t) c4.z, (uint32_t) c4.w};
        const float sc = e8m0_f32(sp[kc]);
        float s = 0.f;
        const float* xp = s_lat + kc * 33;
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

// MoE down: acc[row] = sum_k wts[k] * (down_exps[e_k] @ h_all[k]); 32 rows per block share h_all[k]
__global__ void k_moe_down(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                           const float* __restrict__ h_all, const int* __restrict__ ids, const float* __restrict__ wts,
                           int R, float* __restrict__ acc_out) {
    const int r = blockIdx.y;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 32 + warp * 4;
    __shared__ float s_h[FF_EXP + FF_EXP / 32];
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = e2m1_code(threadIdx.x);
    __syncthreads();
    const int* ids_r = ids + (size_t) r * TOPK;
    const float* wts_r = wts + (size_t) r * TOPK;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < TOPK; ++k) {
        const int e = ids_r[k];
        const float* hp = h_all + ((size_t) r * TOPK + k) * FF_EXP;
        for (int i = threadIdx.x; i < FF_EXP; i += blockDim.x) {
            const int kc = i >> 5, j = i & 31;
            s_h[kc * 33 + j] = hp[i];
        }
        __syncthreads();
        const float wt = wts_r[k];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int row = row0 + rr;
            if (row >= LD) continue;
            const uint8_t* cp = codes + ((size_t) e * LD + row) * (FF_EXP / 2);
            const uint8_t* sp = scales + ((size_t) e * LD + row) * (FF_EXP / 32);
            float dot = 0.f;
            for (int kc = lane; kc < FF_EXP / 32; kc += 32) {
                const int4 c4 = *reinterpret_cast<const int4*>(cp + kc * 16);
                const uint32_t cw[4] = {(uint32_t) c4.x, (uint32_t) c4.y, (uint32_t) c4.z, (uint32_t) c4.w};
                const float sc = e8m0_f32(sp[kc]);
                float s = 0.f;
                const float* xp = s_h + kc * 33;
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
            if (lane == 0) acc[rr] = fmaf(wt, dot, acc[rr]);
        }
        __syncthreads();
    }
    if (lane == 0) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int row = row0 + rr;
            if (row < LD) acc_out[(size_t) r * LD + row] = acc[rr];
        }
    }
}

// Split-expert MoE down for decode: one block = one (expert slot, 32 output rows); partials reduced after.
__global__ void k_moe_down_parts(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                 const float* __restrict__ h_all, const int* __restrict__ ids, const float* __restrict__ wts,
                                 int R, float* __restrict__ part) {
    const int r = blockIdx.y / TOPK, k = blockIdx.y % TOPK;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 32;
    __shared__ float s_h[FF_EXP + FF_EXP / 32];
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = e2m1_code(threadIdx.x);
    const float* hp = h_all + ((size_t) r * TOPK + k) * FF_EXP;
    for (int i = threadIdx.x; i < FF_EXP; i += blockDim.x) {
        const int kc = i >> 5, j = i & 31;
        s_h[kc * 33 + j] = hp[i];
    }
    __syncthreads();
    const int e = ids[(size_t) r * TOPK + k];
    const float wt = wts[(size_t) r * TOPK + k];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int row = row0 + warp * 4 + rr;
        if (row >= LD) continue;
        const uint8_t* cp = codes + ((size_t) e * LD + row) * (FF_EXP / 2);
        const uint8_t* sp = scales + ((size_t) e * LD + row) * (FF_EXP / 32);
        float dot = 0.f;
        for (int kc = lane; kc < FF_EXP / 32; kc += 32) {
            const int4 c4 = *reinterpret_cast<const int4*>(cp + kc * 16);
            const uint32_t cw[4] = {(uint32_t) c4.x, (uint32_t) c4.y, (uint32_t) c4.z, (uint32_t) c4.w};
            const float sc = e8m0_f32(sp[kc]);
            float s = 0.f;
            const float* xp = s_h + kc * 33;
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
        if (lane == 0) part[((size_t) r * TOPK + k) * LD + row] = wt * dot;
    }
}

// Decode MoE up with 4 output rows per warp: weights are 4 independent rows, activation x is
// loaded once per pair of E2M1 values and shared across the four row dots (fewer shared LDS).
__global__ void k_moe_up4(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                          const float* __restrict__ latent, const int* __restrict__ ids, int R, float* __restrict__ h_out) {
    const int r = blockIdx.y;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 16 + warp * 4;
    __shared__ float s_lat[LD + LD / 32];
    const float mylut = e2m1_code(lane & 15);
    const unsigned amask = __ballot_sync(0xffffffffu, lane < LD / 32);
    for (int i = threadIdx.x; i < LD; i += blockDim.x) {
        const int kc = i >> 5, j = i & 31;
        s_lat[kc * 33 + j] = latent[(size_t) r * LD + i];
    }
    __syncthreads();
    const int* ids_r = ids + (size_t) r * TOPK;
    for (int k = 0; k < TOPK; ++k) {
        const int e = ids_r[k];
        const uint8_t* cp[4];
        const uint8_t* sp[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int row = row0 + rr;
            cp[rr] = codes + ((size_t) e * FF_EXP + row) * (LD / 2);
            sp[rr] = scales + ((size_t) e * FF_EXP + row) * (LD / 32);
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int kc = lane; kc < LD / 32; kc += 32) {
            uint32_t cw[4][4];
            float sc[4];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int4 c4 = __ldcs(reinterpret_cast<const int4*>(cp[rr] + kc * 16));
                cw[rr][0] = (uint32_t) c4.x; cw[rr][1] = (uint32_t) c4.y;
                cw[rr][2] = (uint32_t) c4.z; cw[rr][3] = (uint32_t) c4.w;
                sc[rr] = e8m0_f32(sp[rr][kc]);
            }
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            const float* xp = s_lat + kc * 33;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int idx = 2 * (4 * i + b);
                    const float x0 = xp[idx], x1 = xp[idx + 1];
                    const uint32_t b0 = (cw[0][i] >> (8 * b)) & 0xFFu;
                    const uint32_t b1 = (cw[1][i] >> (8 * b)) & 0xFFu;
                    const uint32_t b2 = (cw[2][i] >> (8 * b)) & 0xFFu;
                    const uint32_t b3 = (cw[3][i] >> (8 * b)) & 0xFFu;
                    s0 = fmaf(__shfl_sync(amask, mylut, b0 & 15u), x0, s0); s0 = fmaf(__shfl_sync(amask, mylut, b0 >> 4), x1, s0);
                    s1 = fmaf(__shfl_sync(amask, mylut, b1 & 15u), x0, s1); s1 = fmaf(__shfl_sync(amask, mylut, b1 >> 4), x1, s1);
                    s2 = fmaf(__shfl_sync(amask, mylut, b2 & 15u), x0, s2); s2 = fmaf(__shfl_sync(amask, mylut, b2 >> 4), x1, s2);
                    s3 = fmaf(__shfl_sync(amask, mylut, b3 & 15u), x0, s3); s3 = fmaf(__shfl_sync(amask, mylut, b3 >> 4), x1, s3);
                }
            }
            acc[0] = fmaf(sc[0], s0, acc[0]); acc[1] = fmaf(sc[1], s1, acc[1]);
            acc[2] = fmaf(sc[2], s2, acc[2]); acc[3] = fmaf(sc[3], s3, acc[3]);
        }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            float v = warp_sum(acc[rr]);
            if (lane == 0) {
                sqrelu(v);
                h_out[((size_t) r * TOPK + k) * FF_EXP + row0 + rr] = v;
            }
        }
    }
}

__global__ void k_moe_down4(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                            const float* __restrict__ h_all, const int* __restrict__ ids, const float* __restrict__ wts,
                            int R, float* __restrict__ part) {
    const int r = blockIdx.y / TOPK, k = blockIdx.y % TOPK;
    if (r >= R) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 32 + warp * 4;
    __shared__ float s_h[FF_EXP + FF_EXP / 32];
    const float mylut = e2m1_code(lane & 15);
    const float* hp = h_all + ((size_t) r * TOPK + k) * FF_EXP;
    for (int i = threadIdx.x; i < FF_EXP; i += blockDim.x) {
        const int kc = i >> 5, j = i & 31;
        s_h[kc * 33 + j] = hp[i];
    }
    __syncthreads();
    const int e = ids[(size_t) r * TOPK + k];
    const float wt = wts[(size_t) r * TOPK + k];
    const uint8_t* cp[4];
    const uint8_t* sp[4];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int row = row0 + rr;
        cp[rr] = codes + ((size_t) e * LD + row) * (FF_EXP / 2);
        sp[rr] = scales + ((size_t) e * LD + row) * (FF_EXP / 32);
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kc = lane; kc < FF_EXP / 32; kc += 32) {
        uint32_t cw[4][4];
        float sc[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int4 c4 = __ldcs(reinterpret_cast<const int4*>(cp[rr] + kc * 16));
            cw[rr][0] = (uint32_t) c4.x; cw[rr][1] = (uint32_t) c4.y;
            cw[rr][2] = (uint32_t) c4.z; cw[rr][3] = (uint32_t) c4.w;
            sc[rr] = e8m0_f32(sp[rr][kc]);
        }
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        const float* xp = s_h + kc * 33;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int idx = 2 * (4 * i + b);
                const float x0 = xp[idx], x1 = xp[idx + 1];
                const uint32_t b0 = (cw[0][i] >> (8 * b)) & 0xFFu;
                const uint32_t b1 = (cw[1][i] >> (8 * b)) & 0xFFu;
                const uint32_t b2 = (cw[2][i] >> (8 * b)) & 0xFFu;
                const uint32_t b3 = (cw[3][i] >> (8 * b)) & 0xFFu;
                s0 = fmaf(__shfl_sync(0xffffffffu, mylut, b0 & 15u), x0, s0); s0 = fmaf(__shfl_sync(0xffffffffu, mylut, b0 >> 4), x1, s0);
                s1 = fmaf(__shfl_sync(0xffffffffu, mylut, b1 & 15u), x0, s1); s1 = fmaf(__shfl_sync(0xffffffffu, mylut, b1 >> 4), x1, s1);
                s2 = fmaf(__shfl_sync(0xffffffffu, mylut, b2 & 15u), x0, s2); s2 = fmaf(__shfl_sync(0xffffffffu, mylut, b2 >> 4), x1, s2);
                s3 = fmaf(__shfl_sync(0xffffffffu, mylut, b3 & 15u), x0, s3); s3 = fmaf(__shfl_sync(0xffffffffu, mylut, b3 >> 4), x1, s3);
            }
        }
        acc[0] = fmaf(sc[0], s0, acc[0]); acc[1] = fmaf(sc[1], s1, acc[1]);
        acc[2] = fmaf(sc[2], s2, acc[2]); acc[3] = fmaf(sc[3], s3, acc[3]);
    }
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        float v = warp_sum(acc[rr]);
        if (lane == 0) part[((size_t) r * TOPK + k) * LD + row0 + rr] = wt * v;
    }
}

__global__ void k_moe_reduce_parts(const float* __restrict__ part, int R, float* __restrict__ out) {
    const int r = blockIdx.x;
    if (r >= R) return;
    for (int row = threadIdx.x; row < LD; row += blockDim.x) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) a += part[((size_t) r * TOPK + k) * LD + row];
        out[(size_t) r * LD + row] = a;
    }
}

__global__ void k_moe_reduce_rmsnorm(const float* __restrict__ part, int R,
                                        const float* __restrict__ w, float eps, float* __restrict__ out) {
    const int r = blockIdx.x;
    if (r >= R) return;
    __shared__ float sh[LD];
    __shared__ float red[8];
    float ss = 0.f;
    for (int row = threadIdx.x; row < LD; row += blockDim.x) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) a += part[((size_t) r * TOPK + k) * LD + row];
        sh[row] = a;
        ss += a * a;
    }
    const float tot = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(tot / (float) LD + eps);
    for (int row = threadIdx.x; row < LD; row += blockDim.x) out[(size_t) r * LD + row] = sh[row] * inv * w[row];
}

// Prefill expert GEMM v2: block = expert x 32 output rows x up to 16 assignment entries (two per warp).
// Tiles K by 128, dequantises the MXFP4 weight tile once into padded shared (stride 33) per block.
template <int MODE>  // 0 up (K=LD, ROWS=FF_EXP), 1 down (K=FF_EXP, ROWS=LD)
__global__ void __launch_bounds__(256) k_moe_gemm_pf2(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                                      const int* __restrict__ counts, const int* __restrict__ start,
                                                      const int* __restrict__ flat_tok, const int* __restrict__ flat_slot,
                                                      const float* __restrict__ flat_w, const float* __restrict__ in,
                                                      float* __restrict__ out, int T) {
    (void) T;
    const int e = blockIdx.y;
    const int cnt = counts[e];
    if (cnt == 0) return;
    const int row0 = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    constexpr int K = (MODE == 0) ? LD : FF_EXP;
    constexpr int ROWS = (MODE == 0) ? FF_EXP : LD;
    constexpr int BK = 128;
    const int NBK = K / BK;
    __shared__ float sWf[BK * 33];
    __shared__ float sH[16 * BK];
    __shared__ float sLut[16];
    if (tid < 16) sLut[tid] = e2m1_code(tid);
    __syncthreads();
    const int s0 = start[e];
    const uint8_t* ecodes = codes + ((MODE == 0) ? (size_t) e * ROWS : (size_t) e * ROWS) * (K / 2);
    const uint8_t* escales = scales + (size_t) e * ROWS * (K / 32);
    for (int p0 = 0; p0 < cnt; p0 += 16) {
        const int num = (cnt - p0 < 16) ? (cnt - p0) : 16;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int kb = 0; kb < NBK; ++kb) {
            const int k0 = kb * BK;
            // dequant weight tile [32 rows][BK] -> sWf[k*33 + row]
            const int wr = tid >> 3, wc = tid & 7;       // wr 0..31 row, wc 0..7 chunk of 16 values
            const int grow = row0 + wr;
            if (grow < ROWS) {
                const uint8_t* cp = ecodes + (size_t) grow * (K / 2) + k0 / 2 + wc * 8;
                const uint32_t c0 = *reinterpret_cast<const uint32_t*>(cp);
                const uint32_t c1 = *reinterpret_cast<const uint32_t*>(cp + 4);
                const float sc = e8m0_f32(escales[(size_t) grow * (K / 32) + (k0 / 32) + (wc >> 1)]);
                const uint32_t u[8] = {c0, c1, 0, 0, 0, 0, 0, 0};
                // c0 holds 4 bytes (8 values), c1 holds next 4 bytes; unpack 16 nibbles from 8 bytes
                const uint32_t bytes[8] = {c0 & 0xFFu, (c0 >> 8) & 0xFFu, (c0 >> 16) & 0xFFu, c0 >> 24,
                                           c1 & 0xFFu, (c1 >> 8) & 0xFFu, (c1 >> 16) & 0xFFu, c1 >> 24};
                (void) u;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t by = bytes[j];
                    sWf[(wc * 16 + 2 * j) * 33 + wr] = sLut[by & 15u] * sc;
                    sWf[(wc * 16 + 2 * j + 1) * 33 + wr] = sLut[by >> 4] * sc;
                }
            } else {
#pragma unroll
                for (int p = 0; p < 16; ++p) sWf[(wc * 16 + p) * 33 + wr] = 0.f;
            }
            // load input tile for entries
            for (int idx = tid; idx < num * BK; idx += 256) {
                const int ee = idx / BK, kk = idx - ee * BK;
                const int p = s0 + p0 + ee;
                const int tok = flat_tok[p], slot = flat_slot[p];
                float hv;
                if (MODE == 0) hv = in[(size_t) tok * LD + k0 + kk];
                else hv = in[((size_t) tok * TOPK + slot) * FF_EXP + k0 + kk];
                sH[ee * BK + kk] = hv;
            }
            __syncthreads();
            const int e0 = warp * 4;
            if (e0 < num) {
                const int c = (num - e0 < 4) ? (num - e0) : 4;
                const float4* h0 = reinterpret_cast<const float4*>(sH + (e0 + 0) * BK);
                const float4* h1 = reinterpret_cast<const float4*>(sH + (e0 + 1) * BK);
                const float4* h2 = reinterpret_cast<const float4*>(sH + (e0 + 2) * BK);
                const float4* h3 = reinterpret_cast<const float4*>(sH + (e0 + 3) * BK);
                const int nb4 = BK / 4;
                if (c == 4) {
                    for (int kb = 0; kb < nb4; ++kb) {
                        const float4 a0 = h0[kb], a1 = h1[kb], a2 = h2[kb], a3 = h3[kb];
                        const int kk = kb * 4;
                        const float w0 = sWf[(kk + 0) * 33 + lane], w1 = sWf[(kk + 1) * 33 + lane];
                        const float w2 = sWf[(kk + 2) * 33 + lane], w3 = sWf[(kk + 3) * 33 + lane];
                        acc[0] = fmaf(w0, a0.x, acc[0]); acc[0] = fmaf(w1, a0.y, acc[0]); acc[0] = fmaf(w2, a0.z, acc[0]); acc[0] = fmaf(w3, a0.w, acc[0]);
                        acc[1] = fmaf(w0, a1.x, acc[1]); acc[1] = fmaf(w1, a1.y, acc[1]); acc[1] = fmaf(w2, a1.z, acc[1]); acc[1] = fmaf(w3, a1.w, acc[1]);
                        acc[2] = fmaf(w0, a2.x, acc[2]); acc[2] = fmaf(w1, a2.y, acc[2]); acc[2] = fmaf(w2, a2.z, acc[2]); acc[2] = fmaf(w3, a2.w, acc[2]);
                        acc[3] = fmaf(w0, a3.x, acc[3]); acc[3] = fmaf(w1, a3.y, acc[3]); acc[3] = fmaf(w2, a3.z, acc[3]); acc[3] = fmaf(w3, a3.w, acc[3]);
                    }
                } else if (c == 3) {
                    for (int kb = 0; kb < nb4; ++kb) {
                        const float4 a0 = h0[kb], a1 = h1[kb], a2 = h2[kb];
                        const int kk = kb * 4;
                        const float w0 = sWf[(kk + 0) * 33 + lane], w1 = sWf[(kk + 1) * 33 + lane];
                        const float w2 = sWf[(kk + 2) * 33 + lane], w3 = sWf[(kk + 3) * 33 + lane];
                        acc[0] = fmaf(w0, a0.x, acc[0]); acc[0] = fmaf(w1, a0.y, acc[0]); acc[0] = fmaf(w2, a0.z, acc[0]); acc[0] = fmaf(w3, a0.w, acc[0]);
                        acc[1] = fmaf(w0, a1.x, acc[1]); acc[1] = fmaf(w1, a1.y, acc[1]); acc[1] = fmaf(w2, a1.z, acc[1]); acc[1] = fmaf(w3, a1.w, acc[1]);
                        acc[2] = fmaf(w0, a2.x, acc[2]); acc[2] = fmaf(w1, a2.y, acc[2]); acc[2] = fmaf(w2, a2.z, acc[2]); acc[2] = fmaf(w3, a2.w, acc[2]);
                    }
                } else if (c == 2) {
                    for (int kb = 0; kb < nb4; ++kb) {
                        const float4 a0 = h0[kb], a1 = h1[kb];
                        const int kk = kb * 4;
                        const float w0 = sWf[(kk + 0) * 33 + lane], w1 = sWf[(kk + 1) * 33 + lane];
                        const float w2 = sWf[(kk + 2) * 33 + lane], w3 = sWf[(kk + 3) * 33 + lane];
                        acc[0] = fmaf(w0, a0.x, acc[0]); acc[0] = fmaf(w1, a0.y, acc[0]); acc[0] = fmaf(w2, a0.z, acc[0]); acc[0] = fmaf(w3, a0.w, acc[0]);
                        acc[1] = fmaf(w0, a1.x, acc[1]); acc[1] = fmaf(w1, a1.y, acc[1]); acc[1] = fmaf(w2, a1.z, acc[1]); acc[1] = fmaf(w3, a1.w, acc[1]);
                    }
                } else {
                    for (int kb = 0; kb < nb4; ++kb) {
                        const float4 a0 = h0[kb];
                        const int kk = kb * 4;
                        const float w0 = sWf[(kk + 0) * 33 + lane], w1 = sWf[(kk + 1) * 33 + lane];
                        const float w2 = sWf[(kk + 2) * 33 + lane], w3 = sWf[(kk + 3) * 33 + lane];
                        acc[0] = fmaf(w0, a0.x, acc[0]); acc[0] = fmaf(w1, a0.y, acc[0]); acc[0] = fmaf(w2, a0.z, acc[0]); acc[0] = fmaf(w3, a0.w, acc[0]);
                    }
                }
            }
            __syncthreads();
        }
        const int row = row0 + lane;
        const int e0 = warp * 4;
        if (e0 < num) {
            const int c = (num - e0 < 4) ? (num - e0) : 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j >= c) break;
                const int p = s0 + p0 + e0 + j;
                const int tok = flat_tok[p], slot = flat_slot[p];
                float v = acc[j];
                if (MODE == 0) { sqrelu(v); out[((size_t) tok * TOPK + slot) * FF_EXP + row] = v; }
                else out[(size_t) p * LD + row] = flat_w[p] * v;
            }
        }
    }
}

// Dense prefill BF16 GEMM on WMMA tensor cores, tile M=128 tokens x N=128 rows, 512 threads (16 warps).
// Epilogue: EPI_NONE, EPI_SQRELU, EPI_ADD (Y += result).
__global__ void __launch_bounds__(512) k_gemm_bf16_tc128(const void* __restrict__ W, const float* __restrict__ x,
                                                         int ldx, float* __restrict__ y, int ldy, int K, int rows, int T, int epi) {
    const uint16_t* __restrict__ w = reinterpret_cast<const uint16_t*>(W);
    const int tok0 = blockIdx.y * 128, row0 = blockIdx.x * 128, tid = threadIdx.x;
    __shared__ __align__(32) __nv_bfloat16 sA[128][32];
    __shared__ __align__(32) __nv_bfloat16 sB[128][32];
    __shared__ __align__(128) float sC[16][256];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
    for (int i = 0; i < 4; ++i) wmma::fill_fragment(acc[i], 0.f);
    const int warp = tid >> 5, lane = tid & 31, nt = warp & 7, ml = warp >> 3;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int c = 0; c < 4; ++c) {
            const int id = tid + c * 512, tok = id >> 3, kc = id & 7;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok0 + tok < T) v = *reinterpret_cast<const float4*>(x + (size_t) (tok0 + tok) * ldx + k0 + kc * 4);
            sA[tok][kc * 4 + 0] = __float2bfloat16(v.x);
            sA[tok][kc * 4 + 1] = __float2bfloat16(v.y);
            sA[tok][kc * 4 + 2] = __float2bfloat16(v.z);
            sA[tok][kc * 4 + 3] = __float2bfloat16(v.w);
        }
        for (int c = 0; c < 2; ++c) {
            const int id = tid + c * 512, br = id >> 3, bc = id & 7;
            if (row0 + br < rows) {
                const uint16_t* src = w + (size_t) (row0 + br) * K + k0 + bc * 4;
                const uint2 raw = *reinterpret_cast<const uint2*>(src);
                sB[br][bc * 4 + 0] = __ushort_as_bfloat16((uint16_t) (raw.x & 0xFFFFu));
                sB[br][bc * 4 + 1] = __ushort_as_bfloat16((uint16_t) (raw.x >> 16));
                sB[br][bc * 4 + 2] = __ushort_as_bfloat16((uint16_t) (raw.y & 0xFFFFu));
                sB[br][bc * 4 + 3] = __ushort_as_bfloat16((uint16_t) (raw.y >> 16));
            } else {
                sB[br][bc * 4 + 0] = __float2bfloat16(0.f); sB[br][bc * 4 + 1] = __float2bfloat16(0.f);
                sB[br][bc * 4 + 2] = __float2bfloat16(0.f); sB[br][bc * 4 + 3] = __float2bfloat16(0.f);
            }
        }
        __syncthreads();
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &sB[nt * 16][kk], 32);
            for (int m = 0; m < 4; ++m) {
                const int mt = ml + 2 * m;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &sA[mt * 16][kk], 32);
                wmma::mma_sync(acc[m], fa, fb, acc[m]);
            }
        }
        __syncthreads();
    }
    for (int m = 0; m < 4; ++m) {
        const int mt = ml + 2 * m;
        wmma::store_matrix_sync(&sC[warp][0], acc[m], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int tt = idx >> 4, rr = idx & 15;
            const int t = tok0 + mt * 16 + tt, row = row0 + nt * 16 + rr;
            if (t < T && row < rows) {
                float v = sC[warp][idx];
                if (epi == EPI_SQRELU) sqrelu(v);
                else if (epi == EPI_ADD) v += y[(size_t) t * ldy + row];
                y[(size_t) t * ldy + row] = v;
            }
        }
        __syncwarp();
    }
}

// ------------------------------------------------------------------------------- prefill: KV store / indexer selection / attention
__global__ void k_kv_store_pf(const float* __restrict__ att_buf, const float* __restrict__ idxk, const int* __restrict__ pos,
                              int T, float* __restrict__ kvk, float* __restrict__ kvv, float* __restrict__ idx_cache) {
    const int r = blockIdx.x;
    if (r >= T) return;
    const int p = pos[r];
    const int tid = threadIdx.x;
    const float* ab = att_buf + (size_t) r * (ATT_QD + 2 * ATT_KVD);
    if (tid < ATT_KVD) {
        kvk[(size_t) p * ATT_KVD + tid] = ab[ATT_QD + tid];
        kvv[(size_t) p * ATT_KVD + tid] = ab[ATT_QD + ATT_KVD + tid];
    }
    if (tid < IDX_D) idx_cache[(size_t) p * IDX_D + tid] = idxk[(size_t) r * IDX_D + tid];
}

__global__ void k_idx_scores(const float* __restrict__ idx_q, const float* __restrict__ idx_w,
                             const float* __restrict__ idx_cache, const int* __restrict__ pos,
                             int T, int score_stride, float* __restrict__ scores) {
    const int r = blockIdx.x;
    if (r >= T) return;
    const int n = pos[r] + 1;
    __shared__ float sq[IDX_H * IDX_D];
    __shared__ float sw[IDX_H];
    for (int i = threadIdx.x; i < IDX_H * IDX_D; i += blockDim.x) sq[i] = idx_q[(size_t) r * IDX_H * IDX_D + i];
    if (threadIdx.x < IDX_H) sw[threadIdx.x] = idx_w[(size_t) r * IDX_H + threadIdx.x] * (1.0f / sqrtf((float) (IDX_H * IDX_D)));
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = blockDim.x >> 5;
    float* so = scores + (size_t) r * score_stride;
    for (int j = warp; j < n; j += nwarp) {
        const float4 kk = *reinterpret_cast<const float4*>(idx_cache + (size_t) j * IDX_D + lane * 4);
        float tot = 0.f;
#pragma unroll
        for (int h = 0; h < IDX_H; ++h) {
            const float4 qq = *reinterpret_cast<const float4*>(sq + h * IDX_D + lane * 4);
            float d = qq.x * kk.x + qq.y * kk.y + qq.z * kk.z + qq.w * kk.w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.f) tot += sw[h] * d;
        }
        if (lane == 0) so[j] = tot;
    }
}

// Decode/verify indexer score kernel split across several blocks (one row): each block hashes a
// disjoint strided subset of visible keys, writing directly into scores[j]. 16 blocks x 8 warps
// replace the single-block scan that left 15 SMs idle.
__global__ void k_idx_scores_tok(const float* __restrict__ idx_q, const float* __restrict__ idx_w,
                                 const float* __restrict__ idx_cache, const int* __restrict__ pos,
                                 int score_stride, float* __restrict__ scores) {
    const int n = *pos + 1;
    __shared__ float sq[IDX_H * IDX_D];
    __shared__ float sw[IDX_H];
    for (int i = threadIdx.x; i < IDX_H * IDX_D; i += blockDim.x) sq[i] = idx_q[i];
    if (threadIdx.x < IDX_H) sw[threadIdx.x] = idx_w[threadIdx.x] * (1.0f / sqrtf((float) (IDX_H * IDX_D)));
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = blockDim.x >> 5;
    const int gw = blockIdx.x * nwarp + warp;
    const int stride = nwarp * gridDim.x;
    float* so = scores;
    for (int j = gw; j < n; j += stride) {
        const float4 kk = *reinterpret_cast<const float4*>(idx_cache + (size_t) j * IDX_D + lane * 4);
        float tot = 0.f;
#pragma unroll
        for (int h = 0; h < IDX_H; ++h) {
            const float4 qq = *reinterpret_cast<const float4*>(sq + h * IDX_D + lane * 4);
            float d = qq.x * kk.x + qq.y * kk.y + qq.z * kk.z + qq.w * kk.w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.f) tot += sw[h] * d;
        }
        if (lane == 0) so[j] = tot;
    }
}

// Partial log-sum-exp using per-block maxima already computed by k_argmax_part (pv[bid]).
__global__ void k_lse_part(const float* __restrict__ logits, int n, const float* __restrict__ pv, float* __restrict__ ps) {
    const int tid = threadIdx.x, bid = blockIdx.x;
    const float bm = pv[bid];
    float s = 0.f;
    for (int i = bid * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        const float v = logits[i] - bm;
        if (v > -80.f) s += expf(v);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __shared__ float ws[8];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        for (int w = 0; w < 8; ++w) t += ws[w];
        ps[bid] = t;
    }
}
__global__ void k_lse_final(const float* __restrict__ pv, const float* __restrict__ ps, int nb, float* __restrict__ out_lp) {
    const int tid = threadIdx.x;
    float M = -INFINITY;
    for (int b = tid; b < nb; b += blockDim.x) M = fmaxf(M, pv[b]);
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    __shared__ float wm[8];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) wm[warp] = M;
    __syncthreads();
    if (tid < 32) {
        float m = (lane < 8) ? wm[lane] : -INFINITY;
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        wm[0] = m;
    }
    __syncthreads();
    const float Mg = wm[0];
    float sum = 0.f;
    for (int b = tid; b < nb; b += blockDim.x) sum += ps[b] * expf(pv[b] - Mg);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) wm[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        for (int w = 0; w < 8; ++w) t += wm[w];
        *out_lp = -logf(t);
    }
}

__global__ void k_argmax_part(const float* __restrict__ logits, int n, float* __restrict__ pv, int* __restrict__ pi) {
    const int tid = threadIdx.x, bid = blockIdx.x;
    float best = -INFINITY; int bi = n;
    for (int i = bid * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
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
        pv[bid] = bv; pi[bid] = bix;
    }
}
__global__ void k_argmax_final(const float* __restrict__ pv, const int* __restrict__ pi, int nb, int* __restrict__ out) {
    const int tid = threadIdx.x;
    float best = (tid < nb) ? pv[tid] : -INFINITY;
    int bi = (tid < nb) ? pi[tid] : 0x7fffffff;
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

__device__ __forceinline__ uint32_t sortable_f32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// top-K selection by score (ties: lower index), writes selected indices sorted ascending.
__global__ void k_idx_select(const float* __restrict__ scores, int score_stride, const int* __restrict__ pos,
                             int T, int* __restrict__ sel) {
    const int r = blockIdx.x;
    if (r >= T) return;
    const int n = pos[r] + 1;
    if (n <= IDX_TOPK) return;
    const float* sc = scores + (size_t) r * score_stride;
    const int tid = threadIdx.x;
    __shared__ int hist[16];
    __shared__ uint32_t s_base;
    __shared__ int s_rem, s_gt, s_chosen;
    __shared__ int gt_scan[256], eq_scan[256];
    if (tid == 0) { s_base = 0; s_rem = IDX_TOPK; s_gt = 0; }
    __syncthreads();
    for (int pass = 7; pass >= 0; --pass) {
        const int shift = pass * 4;
        if (tid < 16) hist[tid] = 0;
        __syncthreads();
        const uint32_t high_mask = (shift + 4 >= 32) ? 0u : (~0u << (shift + 4));
        const uint32_t base = s_base;
        for (int j = tid; j < n; j += blockDim.x) {
            const uint32_t key = sortable_f32(sc[j]);
            if ((key & high_mask) == (base & high_mask)) atomicAdd(&hist[(key >> shift) & 15u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, chosen = 0, rem = s_rem;
            for (int d = 15; d >= 0; --d) {
                if (acc + hist[d] >= rem) { chosen = d; s_gt += acc; s_rem = rem - acc; break; }
                acc += hist[d];
            }
            s_chosen = chosen;
            s_base |= ((uint32_t) chosen) << shift;
        }
        __syncthreads();
    }
    const uint32_t thr = s_base;
    const int eq_budget = IDX_TOPK - s_gt;
    int out_count = 0, eq_seen = 0;
    for (int base_j = 0; base_j < n; base_j += 256) {
        const int j = base_j + tid;
        int is_gt = 0, is_eq = 0;
        if (j < n) {
            const uint32_t key = sortable_f32(sc[j]);
            is_gt = key > thr;
            is_eq = key == thr;
        }
        gt_scan[tid] = is_gt;
        eq_scan[tid] = is_eq;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const int g = gt_scan[tid] + (tid >= off ? gt_scan[tid - off] : 0);
            const int e = eq_scan[tid] + (tid >= off ? eq_scan[tid - off] : 0);
            __syncthreads();
            gt_scan[tid] = g;
            eq_scan[tid] = e;
            __syncthreads();
        }
        const int gt_before = is_gt ? gt_scan[tid] - 1 : gt_scan[tid];
        const int eq_before = is_eq ? eq_scan[tid] - 1 : eq_scan[tid];
        const int eq_avail = eq_budget > eq_seen ? eq_budget - eq_seen : 0;
        const bool selected = is_gt || (is_eq && eq_before < eq_avail);
        if (selected) {
            const int sel_eq_before = eq_before < eq_avail ? eq_before : eq_avail;
            sel[(size_t) r * IDX_TOPK + out_count + gt_before + sel_eq_before] = j;
        }
        __syncthreads();
        const int cgt = gt_scan[255], ceq = eq_scan[255];
        const int eq_selected = eq_seen + ceq > eq_budget ? (eq_budget > eq_seen ? eq_budget - eq_seen : 0) : ceq;
        out_count += cgt + eq_selected;
        eq_seen += ceq;
        __syncthreads();
    }

}

// prefill attention: one block per query row, all 16 heads (8 warps x 2 heads), KV tile shared.
__global__ void k_attn_pf(const float* __restrict__ qbuf, const float* __restrict__ kvk, const float* __restrict__ kvv,
                          const int* __restrict__ pos, const int* __restrict__ sel, int T, float* __restrict__ obuf) {
    const int r = blockIdx.x;
    if (r >= T) return;
    const int nvis = pos[r] + 1;
    const bool sparse = nvis > IDX_TOPK;
    const int nsel = sparse ? IDX_TOPK : nvis;
    const int* srow = sparse ? sel + (size_t) r * IDX_TOPK : nullptr;
    __shared__ float sK[16 * ATT_D];
    __shared__ float sV[16 * ATT_D];
    __shared__ int sSel[IDX_TOPK];
    const int tid = threadIdx.x;
    if (srow) for (int i = tid; i < nsel; i += blockDim.x) sSel[i] = srow[i];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int h0 = warp * 2, h1 = warp * 2 + 1;
    const float* qrow = qbuf + (size_t) r * (ATT_QD + 2 * ATT_KVD);
    float q0[8], q1[8];
    {
        const float* p = qrow + h0 * ATT_D + lane * 8;
        const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
        q0[0] = a.x; q0[1] = a.y; q0[2] = a.z; q0[3] = a.w; q0[4] = b.x; q0[5] = b.y; q0[6] = b.z; q0[7] = b.w;
        const float* p1 = qrow + h1 * ATT_D + lane * 8;
        const float4 c = *reinterpret_cast<const float4*>(p1), d = *reinterpret_cast<const float4*>(p1 + 4);
        q1[0] = c.x; q1[1] = c.y; q1[2] = c.z; q1[3] = c.w; q1[4] = d.x; q1[5] = d.y; q1[6] = d.z; q1[7] = d.w;
    }
    float m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f;
    float a0[8] = {0, 0, 0, 0, 0, 0, 0, 0}, a1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int tile = 0; tile < nsel; tile += 16) {
        const int nv = (nsel - tile < 16) ? (nsel - tile) : 16;
        for (int t = 0; t < 16; ++t) {
            if (t < nv) {
                const int idx = sparse ? sSel[tile + t] : (tile + t);
                sK[t * ATT_D + tid] = kvk[(size_t) idx * ATT_KVD + tid];
                sV[t * ATT_D + tid] = kvv[(size_t) idx * ATT_KVD + tid];
            }
        }
        __syncthreads();
        for (int t = 0; t < nv; ++t) {
            const float* kp = &sK[t * ATT_D + lane * 8];
            const float4 ka = *reinterpret_cast<const float4*>(kp), kb = *reinterpret_cast<const float4*>(kp + 4);
            const float kv[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) { d0 = fmaf(q0[i], kv[i], d0); d1 = fmaf(q1[i], kv[i], d1); }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            }
            const float s0 = d0 * (1.f / 16.f), s1 = d1 * (1.f / 16.f);
            const float nm0 = fmaxf(m0, s0), nm1 = fmaxf(m1, s1);
            const float al0 = expf(m0 - nm0), al1 = expf(m1 - nm1);
            const float p0 = expf(s0 - nm0), p1 = expf(s1 - nm1);
            l0 = l0 * al0 + p0; l1 = l1 * al1 + p1;
            const float* vp = &sV[t * ATT_D + lane * 8];
            const float4 va = *reinterpret_cast<const float4*>(vp), vb = *reinterpret_cast<const float4*>(vp + 4);
            const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                a0[i] = a0[i] * al0 + p0 * vv[i];
                a1[i] = a1[i] * al1 + p1 * vv[i];
            }
            m0 = nm0; m1 = nm1;
        }
        __syncthreads();
    }
    const float inv0 = 1.f / l0, inv1 = 1.f / l1;
    float* op = obuf + (size_t) r * ATT_QD;
    float4 o0, o1, o2, o3;
    o0.x = a0[0] * inv0; o0.y = a0[1] * inv0; o0.z = a0[2] * inv0; o0.w = a0[3] * inv0;
    o1.x = a0[4] * inv0; o1.y = a0[5] * inv0; o1.z = a0[6] * inv0; o1.w = a0[7] * inv0;
    o2.x = a1[0] * inv1; o2.y = a1[1] * inv1; o2.z = a1[2] * inv1; o2.w = a1[3] * inv1;
    o3.x = a1[4] * inv1; o3.y = a1[5] * inv1; o3.z = a1[6] * inv1; o3.w = a1[7] * inv1;
    *reinterpret_cast<float4*>(op + h0 * ATT_D + lane * 8) = o0;
    *reinterpret_cast<float4*>(op + h0 * ATT_D + lane * 8 + 4) = o1;
    *reinterpret_cast<float4*>(op + h1 * ATT_D + lane * 8) = o2;
    *reinterpret_cast<float4*>(op + h1 * ATT_D + lane * 8 + 4) = o3;
}

// ------------------------------------------------------------------------------- prefill MoE union
__global__ void k_moe_hist(const int* __restrict__ ids, int T, int* __restrict__ counts) {
    const int n = T * TOPK;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&counts[ids[i]], 1);
}
__global__ void k_moe_prefix(int* __restrict__ counts, int* __restrict__ start, int* __restrict__ cursor) {
    __shared__ int sh[512];
    const int tid = threadIdx.x;   // blockDim 512
    int v = counts[tid];
    sh[tid] = v;
    __syncthreads();
    for (int off = 1; off < 512; off <<= 1) {
        const int s = (tid >= off) ? sh[tid - off] : 0;
        __syncthreads();
        v += s;
        sh[tid] = v;
        __syncthreads();
    }
    const int excl = sh[tid] - counts[tid];
    start[tid] = excl;
    cursor[tid] = excl;
    if (tid == 511) start[512] = sh[511];
}
__global__ void k_moe_scatter(const int* __restrict__ ids, const float* __restrict__ wts, int T,
                              int* __restrict__ cursor, int* __restrict__ flat_tok, int* __restrict__ flat_slot,
                              float* __restrict__ flat_w, int* __restrict__ slot_pos) {
    const int n = T * TOPK;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int e = ids[i];
        const int pos = atomicAdd(&cursor[e], 1);
        flat_tok[pos] = i / TOPK;
        flat_slot[pos] = i % TOPK;
        flat_w[pos] = wts[i];
        slot_pos[i] = pos;
    }
}

__device__ __forceinline__ float mxfp4_dot_row_reg(const int4 c4, float sc, const float* __restrict__ x, int kc_blocks, const float* __restrict__ lut) {
    const uint32_t cw[4] = {(uint32_t) c4.x, (uint32_t) c4.y, (uint32_t) c4.z, (uint32_t) c4.w};
    float s = 0.f;
    const float* xp = x + kc_blocks * 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte = (cw[i] >> (8 * b)) & 0xFFu;
            const int idx = 2 * (4 * i + b);
            s = fmaf(lut[byte & 15u], xp[idx], s);
            s = fmaf(lut[byte >> 4], xp[idx + 1], s);
        }
    }
    return s;
}

// Expert GEMM: one block = one expert x 32 output rows, entries chunked CR=16.
// up:   h_all[(tok*TOPK+slot)*FF_EXP + row] = sqrelu(dot(latent[tok], W_e[row]))
// down: y_flat[p*LD + row] = flat_w[p] * dot(h_all[(tok*TOPK+slot)], W_e[row])
template <int MODE>  // 0 = up (K=LD, rows=FF_EXP), 1 = down (K=FF_EXP, rows=LD)
__global__ void k_moe_gemm_pf(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                              const int* __restrict__ counts, const int* __restrict__ start,
                              const int* __restrict__ flat_tok, const int* __restrict__ flat_slot,
                              const float* __restrict__ flat_w, const float* __restrict__ in,
                              float* __restrict__ out, int T) {
    const int e = blockIdx.y;
    const int cnt = counts[e];
    if (cnt == 0) return;
    const int row0 = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int te = tid >> 4;          // 0..15 entry in chunk
    const int rp = (tid & 15) * 2;    // 2 rows per thread
    __shared__ uint8_t sWc[32][16];
    __shared__ uint8_t sWs[32];
    __shared__ float sH[16][32];
    __shared__ float sLut[16];
    if (tid < 16) sLut[tid] = e2m1_code(tid);
    __syncthreads();
    constexpr int K = (MODE == 0) ? LD : FF_EXP;
    constexpr int ROWS = (MODE == 0) ? FF_EXP : LD;
    constexpr int NB = K / 32;
    const int s0 = start[e];
    for (int p0 = 0; p0 < cnt; p0 += 16) {
        const int num = (cnt - p0 < 16) ? (cnt - p0) : 16;
        float acc0 = 0.f, acc1 = 0.f;
        for (int kb = 0; kb < NB; ++kb) {
            // weight tile: 32 rows x 16 code bytes + 32 scale bytes
            if (tid < 32) {
                const int row = row0 + tid;
                if (row < ROWS) {
                    const size_t idx = (MODE == 0) ? ((size_t) e * FF_EXP + row) : ((size_t) e * LD + row);
                    const uint8_t* cp = codes + idx * (K / 2) + (size_t) kb * 16;
                    sWc[tid][0] = cp[0]; sWc[tid][1] = cp[1]; sWc[tid][2] = cp[2]; sWc[tid][3] = cp[3];
                    sWc[tid][4] = cp[4]; sWc[tid][5] = cp[5]; sWc[tid][6] = cp[6]; sWc[tid][7] = cp[7];
                    sWc[tid][8] = cp[8]; sWc[tid][9] = cp[9]; sWc[tid][10] = cp[10]; sWc[tid][11] = cp[11];
                    sWc[tid][12] = cp[12]; sWc[tid][13] = cp[13]; sWc[tid][14] = cp[14]; sWc[tid][15] = cp[15];
                    sWs[tid] = scales[idx * (K / 32) + kb];
                } else {
                    for (int j = 0; j < 16; ++j) sWc[tid][j] = 0;
                    sWs[tid] = 0;
                }
            }
            // H tile: num entries x 32 floats
            for (int idx = tid; idx < num * 32; idx += blockDim.x) {
                const int ee = idx >> 5, kk = idx & 31;
                const int p = s0 + p0 + ee;
                const int tok = flat_tok[p], slot = flat_slot[p];
                float hv;
                if (MODE == 0) hv = in[(size_t) tok * LD + kb * 32 + kk];
                else hv = in[((size_t) tok * TOPK + slot) * FF_EXP + kb * 32 + kk];
                sH[ee][kk] = hv;
            }
            __syncthreads();
            if (te < num) {
                const int row_a = row0 + rp, row_b = row_a + 1;
                if (row_a < ROWS) {
                    const float sa = e8m0_f32(sWs[rp]);
                    const float sb = (row_b < ROWS) ? e8m0_f32(sWs[rp + 1]) : 0.f;
                    const uint8_t* ca = sWc[rp];
                    const uint8_t* cb = sWc[rp + 1];
                    float da = 0.f, db = 0.f;
#pragma unroll
                    for (int kk = 0; kk < 32; ++kk) {
                        const float hv = sH[te][kk];
                        const int by = kk >> 1;
                        const int shift = (kk & 1) ? 4 : 0;
                        const float wa = sa * sLut[(ca[by] >> shift) & 15];
                        const float wb = (row_b < ROWS) ? sb * sLut[(cb[by] >> shift) & 15] : 0.f;
                        da = fmaf(hv, wa, da);
                        db = fmaf(hv, wb, db);
                    }
                    acc0 += da; acc1 += db;
                }
            }
            __syncthreads();
        }
        if (te < num) {
            const int p = s0 + p0 + te;
            const int tok = flat_tok[p], slot = flat_slot[p];
            const float wgt = flat_w[p];
            const int row_a = row0 + rp, row_b = row_a + 1;
            if (MODE == 0) {
                sqrelu(acc0);
                out[((size_t) tok * TOPK + slot) * FF_EXP + row_a] = acc0;
                if (row_b < ROWS) { sqrelu(acc1); out[((size_t) tok * TOPK + slot) * FF_EXP + row_b] = acc1; }
            } else {
                out[(size_t) p * LD + row_a] = wgt * acc0;
                if (row_b < ROWS) out[(size_t) p * LD + row_b] = wgt * acc1;
            }
        }
        // keep sLut valid across chunks (it is only written once before loop)
    }
}

__global__ void k_moe_reduce_pf(const float* __restrict__ y_flat, const int* __restrict__ slot_pos, int T, float* __restrict__ acc) {
    const int r = blockIdx.x;
    if (r >= T) return;
    for (int d = threadIdx.x; d < LD; d += blockDim.x) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) s += y_flat[(size_t) slot_pos[r * TOPK + k] * LD + d];
        acc[(size_t) r * LD + d] = s;
    }
}

__global__ void k_embed_rows_fp8(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                 const int* __restrict__ tok, int base, int start, int N, float* __restrict__ out) {
    const int j = blockIdx.x;
    if (j >= N) return;
    const int t = tok[start + j - base];
    const uint8_t* cr = codes + (size_t) t * E;
    const uint16_t* sr = scales + (size_t) t * (E / 32);
    float* op = out + (size_t) j * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) op[e] = e4m3_f32(cr[e]) * f16_f32(sr[e >> 5]);
}
__global__ void k_embed_row_fp8(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                const int* __restrict__ tok_ptr, float* __restrict__ out) {
    const int t = *tok_ptr;
    const uint8_t* cr = codes + (size_t) t * E;
    const uint16_t* sr = scales + (size_t) t * (E / 32);
    for (int e = threadIdx.x; e < E; e += blockDim.x) out[e] = e4m3_f32(cr[e]) * f16_f32(sr[e >> 5]);
}

// ------------------------------------------------------------------------------- MTP prompt-cache fill helpers
__global__ void k_embed_rows(const uint16_t* __restrict__ emb, const int* __restrict__ tok, int base, int start, int N, float* __restrict__ out) {
    const int j = blockIdx.x;
    if (j >= N) return;
    const int i = start + j;
    const int t = tok[i - base];
    const uint16_t* row = emb + (size_t) t * E;
    float* op = out + (size_t) j * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) op[e] = bf16_to_f32(row[e]);
}
__global__ void k_gather_h_rows(const float* __restrict__ hrows, const float* __restrict__ prev_h, int base, int start, int N, float* __restrict__ out) {
    const int j = blockIdx.x;
    if (j >= N) return;
    const int i = start + j;
    const float* src = (i - 1 < base) ? prev_h : (hrows + (size_t) (i - 1 - base) * E);
    float* op = out + (size_t) j * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) op[e] = src[e];
}
__global__ void k_concat2_rows(const float* __restrict__ a, const float* __restrict__ b, int N, float* __restrict__ out) {
    const int j = blockIdx.x;
    if (j >= N) return;
    const float* ap = a + (size_t) j * E;
    const float* bp = b + (size_t) j * E;
    float* op = out + (size_t) j * 2 * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) { op[e] = ap[e]; op[E + e] = bp[e]; }
}
__global__ void k_mtp_store_pf(const float* __restrict__ kbuf, const float* __restrict__ vbuf, const float* __restrict__ idxk,
                               int start, int N, float* __restrict__ kvk, float* __restrict__ kvv, float* __restrict__ idxc) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int idx = start + r - 1;
    const int tid = threadIdx.x;
    if (tid < ATT_KVD) {
        kvk[(size_t) idx * ATT_KVD + tid] = kbuf[(size_t) r * ATT_KVD + tid];
        kvv[(size_t) idx * ATT_KVD + tid] = vbuf[(size_t) r * ATT_KVD + tid];
    }
    if (tid < IDX_D) idxc[(size_t) idx * IDX_D + tid] = idxk[(size_t) r * IDX_D + tid];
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


// ============================================================================
// Fast BF16 tensor-core prefill GEMMs (sm_87): cp.async double-buffered tiles,
// ldmatrix + mma.sync.m16n8k16 bf16 -> f32. Own implementation following the
// proven tile layout of engine/qwen4/q4_pf_gemm.cuh.
// ============================================================================
__device__ __forceinline__ void tc_ldsm_x4(unsigned (&r)[4], const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void tc_mma_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tc_cp_async16(void* dst, const void* src, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ unsigned tc_pack_bf162(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned*>(&h);
}

// Dense BF16 GEMM: block = BM=128 weight rows x BN tokens (BN 64 or 128), K multiple 64.
// Weights W are raw BF16 in the source pack; activations X are BF16 [T][ldx].
// epi: EPI_NONE, EPI_SQRELU, EPI_ADD (Y += result).
template <int BN>
__global__ void __launch_bounds__(256) k_gemm_bf16_fast(const void* __restrict__ Wv, const uint16_t* __restrict__ X,
                                                        int ldx, float* __restrict__ Y, int ldy, int K, int rows,
                                                        int T, int epi) {
    constexpr int BM = 128, BK = 64, LDS = 72;
    constexpr int GT = 256, WARPS_M = 4, WARPS_N = 2, MT = 2, NT = BN / (WARPS_N * 8);
    constexpr int RPASS = GT / 8, WPT = (BM + RPASS - 1) / RPASS, BPT = (BN + RPASS - 1) / RPASS;
    const uint16_t* __restrict__ W = reinterpret_cast<const uint16_t*>(Wv);
    extern __shared__ __align__(16) uint16_t sm[];
    uint16_t* As = sm;
    uint16_t* Bs = sm + 2 * BM * LDS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    const int cnt = min(BN, T - n0);
    const int wchunk = tid & 7;
    const uint16_t* wsrc[WPT];
    const uint16_t* bsrc[BPT];
    bool wok[WPT], bok[BPT];
#pragma unroll
    for (int j = 0; j < WPT; ++j) {
        const int r = (tid >> 3) + j * RPASS;
        if (r < BM) {
            const int rr = m0 + r;
            wok[j] = rr < rows;
            wsrc[j] = W + (size_t) min(rr, rows - 1) * K + wchunk * 8;
        } else { wok[j] = false; wsrc[j] = W; }
    }
#pragma unroll
    for (int j = 0; j < BPT; ++j) {
        const int r = (tid >> 3) + j * RPASS;
        if (r < BN) {
            const bool ok = r < cnt;
            bok[j] = ok;
            bsrc[j] = X + (size_t) (ok ? n0 + r : n0) * ldx + wchunk * 8;
        } else { bok[j] = false; bsrc[j] = X; }
    }
    const int KT = K / BK;
    auto issue = [&](int kt, int buf) {
        uint16_t* Ad = As + (size_t) buf * BM * LDS;
        uint16_t* Bd = Bs + (size_t) buf * BN * LDS;
#pragma unroll
        for (int j = 0; j < WPT; ++j)
            if (wsrc[j]) tc_cp_async16(Ad + ((tid >> 3) + j * RPASS) * LDS + wchunk * 8, wsrc[j] + kt * BK, wok[j]);
#pragma unroll
        for (int j = 0; j < BPT; ++j)
            if (bsrc[j]) tc_cp_async16(Bd + ((tid >> 3) + j * RPASS) * LDS + wchunk * 8, bsrc[j] + kt * BK, bok[j]);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    auto compute = [&](int buf) {
        const uint16_t* A = As + (size_t) buf * BM * LDS;
        const uint16_t* B = Bs + (size_t) buf * BN * LDS;
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; ++k16) {
            unsigned a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                tc_ldsm_x4(a[mt], A + (wm * MT * 16 + mt * 16 + (lane & 15)) * LDS + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                unsigned r[4];
                tc_ldsm_x4(r, B + (wn * NT * 8 + np * 16 + (lane & 7) + (lane >> 4) * 8) * LDS +
                              k16 * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    tc_mma_bf16(acc[mt][2 * np], a[mt], r[0], r[1]);
                    tc_mma_bf16(acc[mt][2 * np + 1], a[mt], r[2], r[3]);
                }
            }
        }
    };
    issue(0, 0);
    if (KT > 1) issue(1, 1);
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        if (kt + 1 < KT) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        compute(kt & 1);
        __syncthreads();
        if (kt + 2 < KT) issue(kt + 2, kt & 1);
    }
    const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int rloc = wm * MT * 16 + mt * 16 + gid;
            const int nloc = wn * NT * 8 + nt * 8 + tig * 2;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int m = m0 + rloc + hf * 8;
                if (m >= rows) continue;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0 + nloc + c;
                    if (n >= T) continue;
                    float v = acc[mt][nt][2 * hf + c];
                    if (epi == EPI_SQRELU) sqrelu(v);
                    else if (epi == EPI_ADD) v += Y[(size_t) n * ldy + m];
                    Y[(size_t) n * ldy + m] = v;
                }
            }
        }
}

// Fast Q8_0 dense prefill GEMM on BF16 tensor cores: weights dequantised int8*F16 scale
// into padded shared BF16, BF16 activations staged in registers; double-buffered (BM=128, BN=64).
template <int BN>
__global__ void __launch_bounds__(256) k_gemm_q8_fast(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                                      const uint16_t* __restrict__ X, int ldx,
                                                      float* __restrict__ Y, int ldy, int K, int rows, int T, int epi) {
    constexpr int BM = 128, BK = 64, LDS = 72, GT = 256;
    constexpr int WARPS_M = 4, WARPS_N = 2, MT = BM / (WARPS_M * 16), NT = BN / (WARPS_N * 8);
    constexpr int APT = BN * 8 / GT, ATH = 8 / APT;
    extern __shared__ __align__(16) uint16_t sm[];
    uint16_t* As = sm;
    uint16_t* Bs = sm + 2 * BM * LDS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    const int cnt = min(BN, T - n0);
    const int wr = tid >> 1, wpart = tid & 1;
    const int mrow = m0 + wr;
    const bool wok = mrow < rows;
    const int8_t* cbase = codes + (size_t) (wok ? mrow : 0) * K;
    const uint16_t* sbase = scales + (size_t) (wok ? mrow : 0) * (K / 32);
    const int ar = tid / ATH, aq = tid % ATH;
    const bool astage = ar < BN;
    const bool aok = astage && ar < cnt;
    const uint16_t* arow = X + (size_t) (aok ? n0 + ar : 0) * ldx + aq * APT * 8;
    const int KT = K / BK;
    uint4 wq0[2], wq1[2];
    uint16_t wsc[2];
    int4 xb[2][APT];
    auto load = [&](int kt, int si) {
        wq0[si] = __ldg(reinterpret_cast<const uint4*>(cbase + kt * BK + wpart * 32));
        wq1[si] = __ldg(reinterpret_cast<const uint4*>(cbase + kt * BK + wpart * 32 + 16));
        wsc[si] = __ldg(sbase + kt * 2 + wpart);
        if (astage) {
#pragma unroll
            for (int a = 0; a < APT; ++a) {
                xb[si][a] = aok ? __ldg(reinterpret_cast<const int4*>(arow + kt * BK + a * 8)) : make_int4(0, 0, 0, 0);
            }
        }
    };
    auto store = [&](int kt, int buf, int si) {
        (void) kt;
        const float sc = wok ? f16_f32(wsc[si]) : 0.f;
        const uint32_t w[8] = {(uint32_t) wq0[si].x, (uint32_t) wq0[si].y, (uint32_t) wq0[si].z, (uint32_t) wq0[si].w,
                               (uint32_t) wq1[si].x, (uint32_t) wq1[si].y, (uint32_t) wq1[si].z, (uint32_t) wq1[si].w};
        uint32_t o[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t x = w[i];
            const float v0 = (float) (int8_t) (x & 0xFFu) * sc;
            const float v1 = (float) (int8_t) ((x >> 8) & 0xFFu) * sc;
            const float v2 = (float) (int8_t) ((x >> 16) & 0xFFu) * sc;
            const float v3 = (float) (int8_t) (x >> 24) * sc;
            o[2 * i] = tc_pack_bf162(v0, v1);
            o[2 * i + 1] = tc_pack_bf162(v2, v3);
        }
        int4* dst4 = reinterpret_cast<int4*>(&As[(buf * BM + wr) * LDS + wpart * 32]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dst4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
        if (astage) {
            uint16_t* bd = &Bs[(buf * BN + ar) * LDS + aq * APT * 8];
#pragma unroll
            for (int a = 0; a < APT; ++a) reinterpret_cast<int4*>(bd)[a] = xb[si][a];
        }
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    auto compute = [&](int buf) {
        const uint16_t* A = As + (size_t) buf * BM * LDS;
        const uint16_t* B = Bs + (size_t) buf * BN * LDS;
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; ++k16) {
            unsigned a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                tc_ldsm_x4(a[mt], A + (wm * MT * 16 + mt * 16 + (lane & 15)) * LDS + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                unsigned r[4];
                tc_ldsm_x4(r, B + (wn * NT * 8 + np * 16 + (lane & 7) + (lane >> 4) * 8) * LDS +
                              k16 * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    tc_mma_bf16(acc[mt][2 * np], a[mt], r[0], r[1]);
                    tc_mma_bf16(acc[mt][2 * np + 1], a[mt], r[2], r[3]);
                }
            }
        }
    };
    load(0, 0);
    if (KT > 1) load(1, 1);
    store(0, 0, 0);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < KT; kt += 2) {
        if (kt + 2 < KT) load(kt + 2, 0);
        compute(0);
        if (kt + 1 < KT) store(kt + 1, 1, 1);
        __syncthreads();
        if (kt + 1 >= KT) break;
        if (kt + 3 < KT) load(kt + 3, 1);
        compute(1);
        if (kt + 2 < KT) store(kt + 2, 0, 0);
        __syncthreads();
    }
    const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int rloc = wm * MT * 16 + mt * 16 + gid;
            const int nloc = wn * NT * 8 + nt * 8 + tig * 2;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int m = m0 + rloc + hf * 8;
                if (m >= rows) continue;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0 + nloc + c;
                    if (n >= T) continue;
                    float v = acc[mt][nt][2 * hf + c];
                    if (epi == EPI_SQRELU) sqrelu(v);
                    else if (epi == EPI_ADD) v += Y[(size_t) n * ldy + m];
                    Y[(size_t) n * ldy + m] = v;
                }
            }
        }
}

__global__ void k_f32_to_bf16_rows(const float* __restrict__ src, int ldx, int K, int T, uint16_t* __restrict__ dst) {
    const size_t n4 = (size_t) T * (K / 4);
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const int t = (int) (i / (K / 4)), k4 = (int) (i - (size_t) t * (K / 4));
        const float4 v = *reinterpret_cast<const float4*>(src + (size_t) t * ldx + k4 * 4);
        uint2 o;
        o.x = tc_pack_bf162(v.x, v.y);
        o.y = tc_pack_bf162(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + (size_t) t * K + k4 * 4) = o;
    }
}

// Build grouped-expert job list: one block, thread 0 prefixes 512 experts and emits chunks of <=16 tokens.
struct MoeJob { int expert, p0, cnt, pad; };
constexpr int MOE_TC_BN = 32;
__global__ void k_moe_jobs(const int* __restrict__ counts, MoeJob* __restrict__ jobs, int* __restrict__ njobs) {
    if (threadIdx.x != 0) return;
    int o = 0;
    for (int e = 0; e < NEXP; ++e) {
        const int c = counts[e];
        for (int p0 = 0; p0 < c; p0 += MOE_TC_BN) {
            jobs[o].expert = e; jobs[o].p0 = p0; jobs[o].cnt = min(MOE_TC_BN, c - p0); jobs[o].pad = 0;
            ++o;
        }
    }
    *njobs = o;
}

// Grouped MXFP4 expert GEMM on BF16 tensor cores: block = one job (expert chunk <= BN entries) x BM=128 rows.
// MODE 0 up:   h_bf16[(tok*TOPK+slot)*FF_EXP + row] = bf16(sqrelu(dot(latent_bf16[tok], W_up[row])))
// MODE 1 down: y_flat[p*LD + row] = flat_w[p] * dot(h_bf16[(tok*TOPK+slot)], W_down[row])
template <int MODE, int BN, int TEST = 0, int BM = 128>
__global__ void __launch_bounds__(BM * 2) k_moe_gemm_tc(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                                     const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                     const int* __restrict__ start, const int* __restrict__ flat_tok,
                                                     const int* __restrict__ flat_slot, const float* __restrict__ flat_w,
                                                     const uint16_t* __restrict__ Xbf, int ldx,
                                                     uint16_t* __restrict__ h_bf16, float* __restrict__ y_flat) {
    constexpr int BK = 64, LDS = 72;
    constexpr int GT = BM * 2;
    constexpr int NWARP = GT / 32;
    constexpr int WARPS_M = (BN == 16) ? NWARP : (BM == 256 ? 8 : 4), WARPS_N = NWARP / WARPS_M;
    constexpr int MT = BM / (WARPS_M * 16), NT = BN / (WARPS_N * 8);
    static_assert(NT >= 2 && NT % 2 == 0, "MoE TC BN layout");
    constexpr int K = (MODE == 0) ? LD : FF_EXP;
    constexpr int ROWS = (MODE == 0) ? FF_EXP : LD;
    constexpr int KT = K / BK;
    constexpr int NR = 1;
    extern __shared__ __align__(16) unsigned char smem[];
    uint16_t* As = reinterpret_cast<uint16_t*>(smem);
    uint16_t* Bs = As + 2 * BM * LDS;
    float* sLut = reinterpret_cast<float*>(Bs + 2 * BN * LDS);
    const int jid = blockIdx.y;
    if (jid >= *njobs) return;
    const MoeJob job = jobs[jid];
    const int e = job.expert, p0 = job.p0, cnt = job.cnt;
    const int m0 = blockIdx.x * BM;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    if (tid < 16) sLut[tid] = e2m1_code(tid);
    __syncthreads();
    const int wr = tid >> 1, wpart = tid & 1;
    const long grow0 = (long) e * ROWS + m0 + wr;
    const uint8_t* cbase[NR];
    const uint8_t* sbase[NR];
#pragma unroll
    for (int rr = 0; rr < NR; ++rr) {
        cbase[rr] = codes + (grow0 + rr * 128) * (K / 2);
        sbase[rr] = scales + (grow0 + rr * 128) * (K / 32);
    }
    const int brow = tid >> 3, bchunk = tid & 7;
    const bool bstage = tid < BN * 8;
    const int s0 = start[e];
    const int bcnt = min(BN, cnt);
    int bsrcrow = 0;
    if (bstage && brow < bcnt) {
        const int p = s0 + p0 + brow;
        bsrcrow = (MODE == 0) ? flat_tok[p] : (flat_tok[p] * TOPK + flat_slot[p]);
    }
    uint4 wraw[2][NR];
    uint8_t wsc[2][NR];
    int4 braw[2];
    auto load = [&](int kt, int si) {
        const int part = wpart;
#pragma unroll
        for (int rr = 0; rr < NR; ++rr) {
            wraw[si][rr] = __ldg(reinterpret_cast<const uint4*>(cbase[rr] + kt * 32 + part * 16));
            wsc[si][rr] = __ldg(sbase[rr] + kt * 2 + part);
        }
        if (bstage) {
            if constexpr (TEST == 3) { braw[si] = make_int4(0, 0, 0, 0); }
            else {
                const bool ok = brow < bcnt;
                braw[si] = __ldg(reinterpret_cast<const int4*>(Xbf + (size_t) (ok ? bsrcrow : 0) * ldx + kt * BK + bchunk * 8));
                if (!ok) braw[si] = make_int4(0, 0, 0, 0);
            }
        }
    };
    auto store = [&](int kt, int buf, int si) {
        (void) kt;
#pragma unroll
        for (int rr = 0; rr < NR; ++rr) {
            const int row = wr + rr * 128;
            if constexpr (TEST == 1 || TEST == 3) {
                uint4 raw = wraw[si][rr];
                int4* dst4 = reinterpret_cast<int4*>(As + ((size_t) buf * BM + row) * LDS + wpart * 32);
                int4 z = make_int4((int) raw.x, (int) raw.y, (int) raw.z, (int) raw.w);
                dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
            } else {
                const float sc = e8m0_f32((uint32_t) wsc[si][rr]);
                const uint32_t w[4] = {(uint32_t) wraw[si][rr].x, (uint32_t) wraw[si][rr].y,
                                       (uint32_t) wraw[si][rr].z, (uint32_t) wraw[si][rr].w};
                uint32_t o[16];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t x = w[i];
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t by = (x >> (8 * b)) & 0xFFu;
                        o[4 * i + b] = tc_pack_bf162(sLut[by & 15u] * sc, sLut[by >> 4] * sc);
                    }
                }
                int4* dst4 = reinterpret_cast<int4*>(As + ((size_t) buf * BM + row) * LDS + wpart * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    dst4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
            }
        }
        if (bstage) {
            int4* bd = reinterpret_cast<int4*>(Bs + ((size_t) buf * BN + brow) * LDS + bchunk * 8);
            *bd = braw[si];
        }
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    auto compute = [&](int buf) {
        if constexpr (TEST == 2) return;
        const uint16_t* A = As + (size_t) buf * BM * LDS;
        const uint16_t* B = Bs + (size_t) buf * BN * LDS;
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; ++k16) {
            unsigned a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                tc_ldsm_x4(a[mt], A + (wm * MT * 16 + mt * 16 + (lane & 15)) * LDS + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                unsigned r[4];
                tc_ldsm_x4(r, B + (wn * NT * 8 + np * 16 + (lane & 7) + (lane >> 4) * 8) * LDS +
                              k16 * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    tc_mma_bf16(acc[mt][2 * np], a[mt], r[0], r[1]);
                    tc_mma_bf16(acc[mt][2 * np + 1], a[mt], r[2], r[3]);
                }
            }
        }
    };
    load(0, 0);
    if (KT > 1) load(1, 1);
    store(0, 0, 0);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < KT; kt += 2) {
        if (kt + 2 < KT) load(kt + 2, 0);
        compute(0);
        if (kt + 1 < KT) store(kt + 1, 1, 1);
        __syncthreads();
        if (kt + 1 >= KT) break;
        if (kt + 3 < KT) load(kt + 3, 1);
        compute(1);
        if (kt + 2 < KT) store(kt + 2, 0, 0);
        __syncthreads();
    }
    const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int nloc = wn * NT * 8 + nt * 8 + tig * 2;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int m = m0 + wm * MT * 16 + mt * 16 + gid + hf * 8;
                if (m >= ROWS) continue;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = nloc + c;
                    if (n >= bcnt) continue;
                    const int p = s0 + p0 + n;
                    const float v = acc[mt][nt][2 * hf + c];
                    if (MODE == 0) {
                        float val = v; sqrelu(val);
                        const int dstrow = flat_tok[p] * TOPK + flat_slot[p];
                        h_bf16[(size_t) dstrow * FF_EXP + m] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                    } else {
                        y_flat[(size_t) p * LD + m] = flat_w[p] * v;
                    }
                }
            }
        }
}


// Q6_0 fast prefill: dequantize packed 6-bit weights to BF16 in shared and use BF16 mma.
template <int BN>
__global__ void __launch_bounds__(256) k_gemm_q6_fast(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                                     const uint16_t* __restrict__ X, int ldx,
                                                     float* __restrict__ Y, int ldy, int K, int rows, int T, int epi) {
    constexpr int BM = 128, BK = 64, LDS = 72, GT = 256;
    constexpr int WARPS_M = 4, WARPS_N = 2, MT = BM / (WARPS_M * 16), NT = BN / (WARPS_N * 8);
    constexpr int APT = BN * 8 / GT, ATH = 8 / APT;
    extern __shared__ __align__(16) uint16_t sm[];
    uint16_t* As = sm;
    uint16_t* Bs = sm + 2 * BM * LDS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    const int cnt = min(BN, T - n0);
    const int wr = tid >> 1, wpart = tid & 1;
    const int mrow = m0 + wr;
    const bool wok = mrow < rows;
    const int nb = K / 32;
    const uint8_t* cbase = codes + (size_t) (wok ? mrow : 0) * nb * 24;
    const uint16_t* sbase = scales + (size_t) (wok ? mrow : 0) * nb;
    const int ar = tid / ATH, aq = tid % ATH;
    const bool astage = ar < BN;
    const bool aok = astage && ar < cnt;
    const uint16_t* arow = X + (size_t) (aok ? n0 + ar : 0) * ldx + aq * APT * 8;
    const int KT = K / BK;
    uint2 wq[2][3];
    uint16_t wsc[2];
    int4 xb[2][APT];
    auto load = [&](int kt, int si) {
        const int g = kt * 2 + wpart;
        const uint8_t* p = cbase + (size_t) g * 24;
        wq[si][0] = __ldg(reinterpret_cast<const uint2*>(p));
        wq[si][1] = __ldg(reinterpret_cast<const uint2*>(p + 8));
        wq[si][2] = __ldg(reinterpret_cast<const uint2*>(p + 16));
        wsc[si] = __ldg(sbase + g);
        if (astage) {
#pragma unroll
            for (int a = 0; a < APT; ++a) {
                xb[si][a] = aok ? __ldg(reinterpret_cast<const int4*>(arow + kt * BK + a * 8)) : make_int4(0, 0, 0, 0);
            }
        }
    };
    auto store = [&](int kt, int buf, int si) {
        (void) kt;
        const float sc = wok ? f16_f32(wsc[si]) : 0.f;
        uint32_t wv[8];
        q6_unpack6(wq[si], wv);
        uint32_t o[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t x = wv[i];
            const float v0 = (float) (int8_t) (x & 0xFFu) * sc;
            const float v1 = (float) (int8_t) ((x >> 8) & 0xFFu) * sc;
            const float v2 = (float) (int8_t) ((x >> 16) & 0xFFu) * sc;
            const float v3 = (float) (int8_t) (x >> 24) * sc;
            o[2 * i] = tc_pack_bf162(v0, v1);
            o[2 * i + 1] = tc_pack_bf162(v2, v3);
        }
        int4* dst4 = reinterpret_cast<int4*>(&As[(buf * BM + wr) * LDS + wpart * 32]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dst4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
        if (astage) {
            uint16_t* bd = &Bs[(buf * BN + ar) * LDS + aq * APT * 8];
#pragma unroll
            for (int a = 0; a < APT; ++a) reinterpret_cast<int4*>(bd)[a] = xb[si][a];
        }
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    auto compute = [&](int buf) {
        const uint16_t* A = As + (size_t) buf * BM * LDS;
        const uint16_t* B = Bs + (size_t) buf * BN * LDS;
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; ++k16) {
            unsigned a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                tc_ldsm_x4(a[mt], A + (wm * MT * 16 + mt * 16 + (lane & 15)) * LDS + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                unsigned r[4];
                tc_ldsm_x4(r, B + (wn * NT * 8 + np * 16 + (lane & 7) + (lane >> 4) * 8) * LDS +
                              k16 * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    tc_mma_bf16(acc[mt][2 * np], a[mt], r[0], r[1]);
                    tc_mma_bf16(acc[mt][2 * np + 1], a[mt], r[2], r[3]);
                }
            }
        }
    };
    load(0, 0);
    if (KT > 1) load(1, 1);
    store(0, 0, 0);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < KT; kt += 2) {
        if (kt + 2 < KT) load(kt + 2, 0);
        compute(0);
        if (kt + 1 < KT) store(kt + 1, 1, 1);
        __syncthreads();
        if (kt + 1 >= KT) break;
        if (kt + 3 < KT) load(kt + 3, 1);
        compute(1);
        if (kt + 2 < KT) store(kt + 2, 0, 0);
        __syncthreads();
    }
    const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int rloc = wm * MT * 16 + mt * 16 + gid;
            const int nloc = wn * NT * 8 + nt * 8 + tig * 2;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int m = m0 + rloc + hf * 8;
                if (m >= rows) continue;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0 + nloc + c;
                    if (n >= T) continue;
                    float v = acc[mt][nt][2 * hf + c];
                    if (epi == EPI_SQRELU) sqrelu(v);
                    else if (epi == EPI_ADD) v += Y[(size_t) n * ldy + m];
                    Y[(size_t) n * ldy + m] = v;
                }
            }
        }
}

// Prefill MoE up, one block per expert job: the job's token activations (latent rows) stay in
// shared memory for all row tiles, eliminating the repeated B loads of the tiled kernel.
// Block = 8 warps, BM=128 rows per tile, BN=32 tokens max; dynamic shared = Bfull + As + LUT.
template <int BN = 32>
__global__ void __launch_bounds__(256) k_moe_up_job(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                                    const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                    const int* __restrict__ start, const int* __restrict__ flat_tok,
                                                    const int* __restrict__ flat_slot, const uint16_t* __restrict__ Xbf, int ldx,
                                                    uint16_t* __restrict__ h_bf16) {
    constexpr int BM = 128, BK = 64, LDS = 72, BLD = LD + 8;
    constexpr int WARPS_M = 4, WARPS_N = 2, MT = 2, NT = 2;
    const int K = LD, ROWS = FF_EXP, KT = K / BK;
    const int jid = blockIdx.x;
    if (jid >= *njobs) return;
    const MoeJob job = jobs[jid];
    const int e = job.expert, p0 = job.p0, cnt = job.cnt;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    extern __shared__ __align__(16) unsigned char smem[];
    uint16_t* Afull = reinterpret_cast<uint16_t*>(smem);              // [BM][LDS]
    uint16_t* Bfull = Afull + BM * LDS;                                // [BN][BLD]
    float* sLut = reinterpret_cast<float*>(Bfull + BN * BLD);
    if (tid < 16) sLut[tid] = e2m1_code(tid);
    const int s0 = start[e];
    const int bcnt = min(BN, cnt);
    for (int idx = tid; idx < BN * K; idx += 256) {
        const int q = idx / K, k = idx - q * K;
        uint16_t v = 0;
        if (q < bcnt) {
            const int p = s0 + p0 + q;
            v = Xbf[(size_t) flat_tok[p] * ldx + k];
        }
        Bfull[q * BLD + k] = v;
    }
    __syncthreads();
    const int wr = tid >> 1, wpart = tid & 1;
    const int brow = tid >> 3, bchunk = tid & 7;
    const bool bstage = tid < BN * 8;
    const int bsrcrow_c = 0; (void) bsrcrow_c;
    const int sbits_first = 3;
    // weight stage (per row tile): e*FF_EXP + rowtile*BM + wr
    uint4 wraw[2];
    uint8_t wsc[2];
    auto load_w = [&](const uint8_t* cb, const uint8_t* sb, int kt, int si) {
        wraw[si] = __ldg(reinterpret_cast<const uint4*>(cb + kt * 32 + wpart * 16));
        wsc[si] = __ldg(sb + kt * 2 + wpart);
    };
    auto store_w = [&](int si) {
        const float sc = e8m0_f32((uint32_t) wsc[si]);
        const uint32_t w[4] = {(uint32_t) wraw[si].x, (uint32_t) wraw[si].y, (uint32_t) wraw[si].z, (uint32_t) wraw[si].w};
        uint32_t o[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x = w[i];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t by = (x >> (8 * b)) & 0xFFu;
                o[4 * i + b] = tc_pack_bf162(sLut[by & 15u] * sc, sLut[by >> 4] * sc);
            }
        }
        int4* dst4 = reinterpret_cast<int4*>(Afull + wr * LDS + wpart * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    };
    const int gid = lane >> 2, tig = lane & 3;
    for (int m0 = 0; m0 < ROWS; m0 += BM) {
        const long grow = (long) e * ROWS + m0 + wr;
        const uint8_t* cb = codes + grow * (K / 2);
        const uint8_t* sb = scales + grow * (K / 32);
        float acc[MT][NT][4];
#pragma unroll
        for (int a = 0; a < MT; ++a)
#pragma unroll
            for (int b = 0; b < NT; ++b)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
        load_w(cb, sb, 0, 0);
        store_w(0);
        __syncthreads();
#pragma unroll 1
        for (int kt = 0; kt < KT; ++kt) {
            const int si = kt & 1;
            if (kt + 1 < KT) load_w(cb, sb, kt + 1, si ^ 1);
#pragma unroll
            for (int k16 = 0; k16 < BK / 16; ++k16) {
                unsigned a[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    tc_ldsm_x4(a[mt], Afull + (wm * MT * 16 + mt * 16 + (lane & 15)) * LDS + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int np = 0; np < NT / 2; ++np) {
                    unsigned r[4];
                    tc_ldsm_x4(r, Bfull + (wn * NT * 8 + np * 16 + (lane & 7) + (lane >> 4) * 8) * BLD +
                                  kt * BK + k16 * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        tc_mma_bf16(acc[mt][2 * np], a[mt], r[0], r[1]);
                        tc_mma_bf16(acc[mt][2 * np + 1], a[mt], r[2], r[3]);
                    }
                }
            }
            __syncthreads();
            if (kt + 1 < KT) {
                store_w(si ^ 1);
                __syncthreads();
            }
        }
        // write this row tile's outputs (sqrelu) for tokens < bcnt
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int nloc = wn * NT * 8 + nt * 8 + tig * 2;
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int m = m0 + wm * MT * 16 + mt * 16 + gid + hf * 8;
                    if (m >= ROWS) continue;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int n = nloc + c;
                        if (n >= bcnt) continue;
                        const int p = s0 + p0 + n;
                        float val = acc[mt][nt][2 * hf + c];
                        sqrelu(val);
                        const int dstrow = flat_tok[p] * TOPK + flat_slot[p];
                        h_bf16[(size_t) dstrow * FF_EXP + m] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                    }
                }
            }
        __syncthreads();
    }
    (void) bstage; (void) brow; (void) bchunk; (void) sbits_first;
}

// Prefill MoE down, block handles a group of RGRP row tiles of one job and streams B k-tiles
// once per kt, keeping all row-tile accumulators in registers.
template <int RGRP>
__global__ void __launch_bounds__(256) k_moe_down_job(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                                      const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                      const int* __restrict__ start, const int* __restrict__ flat_tok,
                                                      const int* __restrict__ flat_slot, const float* __restrict__ flat_w,
                                                      const uint16_t* __restrict__ Xbf, int ldx,
                                                      float* __restrict__ y_flat) {
    constexpr int BM = 128, BN = 32, BK = 64, LDS = 72;
    constexpr int WARPS_M = 4, WARPS_N = 2, MT = 2, NT = 2;
    constexpr int K = FF_EXP, ROWS = LD, KT = K / BK;
    const int jid = blockIdx.y, grp = blockIdx.x;
    if (jid >= *njobs) return;
    const MoeJob job = jobs[jid];
    const int e = job.expert, p0 = job.p0, cnt = job.cnt;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    extern __shared__ __align__(16) unsigned char smem[];
    uint16_t* Afull = reinterpret_cast<uint16_t*>(smem);              // [BM][LDS]
    uint16_t* Bs = Afull + BM * LDS;                                   // [BN][LDS]
    float* sLut = reinterpret_cast<float*>(Bs + BN * LDS);
    if (tid < 16) sLut[tid] = e2m1_code(tid);
    const int s0 = start[e];
    const int bcnt = min(BN, cnt);
    const int wr = tid >> 1, wpart = tid & 1;
    const int brow = tid >> 3, bchunk = tid & 7;
    const bool bstage = tid < BN * 8;
    const int m0_base = grp * RGRP * BM;
    uint4 wraw[2];
    uint8_t wsc[2];
    auto load_w = [&](int rt, int kt, int si) {
        const long grow = (long) e * ROWS + m0_base + rt * BM + wr;
        const uint8_t* cb = codes + grow * (K / 2);
        const uint8_t* sb = scales + grow * (K / 32);
        wraw[si] = __ldg(reinterpret_cast<const uint4*>(cb + kt * 32 + wpart * 16));
        wsc[si] = __ldg(sb + kt * 2 + wpart);
    };
    auto store_w = [&](int si) {
        const float sc = e8m0_f32((uint32_t) wsc[si]);
        const uint32_t w[4] = {(uint32_t) wraw[si].x, (uint32_t) wraw[si].y, (uint32_t) wraw[si].z, (uint32_t) wraw[si].w};
        uint32_t o[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x = w[i];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t by = (x >> (8 * b)) & 0xFFu;
                o[4 * i + b] = tc_pack_bf162(sLut[by & 15u] * sc, sLut[by >> 4] * sc);
            }
        }
        int4* dst4 = reinterpret_cast<int4*>(Afull + wr * LDS + wpart * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    };
    float acc[RGRP][MT][NT][4];
#pragma unroll
    for (int g = 0; g < RGRP; ++g)
#pragma unroll
        for (int a = 0; a < MT; ++a)
#pragma unroll
            for (int b = 0; b < NT; ++b)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[g][a][b][c] = 0.f;
    int bsrcrow = 0;
    if (bstage && brow < bcnt) {
        const int p = s0 + p0 + brow;
        bsrcrow = flat_tok[p] * TOPK + flat_slot[p];
    }
    uint4 wfirst;
    (void) wfirst;
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        if (bstage) {
            const bool ok = brow < bcnt;
            int4 braw = __ldg(reinterpret_cast<const int4*>(Xbf + (size_t) (ok ? bsrcrow : 0) * ldx + kt * BK + bchunk * 8));
            if (!ok) braw = make_int4(0, 0, 0, 0);
            int4* bd = reinterpret_cast<int4*>(Bs + brow * LDS + bchunk * 8);
            *bd = braw;
        }
        const int g_rt = RGRP < (ROWS / BM) ? RGRP : (ROWS / BM);
        (void) g_rt;
        load_w(0, kt, 0);
        __syncthreads();
#pragma unroll
        for (int rt = 0; rt < RGRP; ++rt) {
            const int si = rt & 1;
            store_w(si);
            __syncthreads();
            if (rt + 1 < RGRP) load_w(rt + 1, kt, si ^ 1);
#pragma unroll
            for (int k16 = 0; k16 < BK / 16; ++k16) {
                unsigned a[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    tc_ldsm_x4(a[mt], Afull + (wm * MT * 16 + mt * 16 + (lane & 15)) * LDS + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int np = 0; np < NT / 2; ++np) {
                    unsigned r[4];
                    tc_ldsm_x4(r, Bs + (wn * NT * 8 + np * 16 + (lane & 7) + (lane >> 4) * 8) * LDS +
                                  k16 * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        tc_mma_bf16(acc[rt][mt][2 * np], a[mt], r[0], r[1]);
                        tc_mma_bf16(acc[rt][mt][2 * np + 1], a[mt], r[2], r[3]);
                    }
                }
            }
            __syncthreads();
        }
    }
    (void) load_w;
    const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int g = 0; g < RGRP; ++g) {
        const int m0 = m0_base + g * BM;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int nloc = wn * NT * 8 + nt * 8 + tig * 2;
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int m = m0 + wm * MT * 16 + mt * 16 + gid + hf * 8;
                    if (m >= ROWS) continue;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int n = nloc + c;
                        if (n >= bcnt) continue;
                        const int p = s0 + p0 + n;
                        y_flat[(size_t) p * LD + m] = flat_w[p] * acc[g][mt][nt][2 * hf + c];
                    }
                }
            }
    }
}

template <int BN = 32>
inline constexpr size_t moe_up_job_smem_bytes() { return (size_t) 128 * 72 * 2 + (size_t) BN * (LD + 8) * 2 + 64; }
template <int RGRP>
inline constexpr size_t moe_down_job_smem_bytes() { return (size_t) 128 * 72 * 2 + (size_t) 32 * 72 * 2 + 64; }

template <int MODE, int BN, int BM>
inline constexpr size_t moe_tc_smem_bytes() {
    return (2 * (size_t) BM * 72 + 2 * (size_t) BN * 72) * sizeof(uint16_t) + 64;
}
template <int MODE, int BN, int BM>
inline void moe_tc_set_attr() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(k_moe_gemm_tc<MODE, BN, 0, BM>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) moe_tc_smem_bytes<MODE, BN, BM>());
        done = true;
    }
}
}  // namespace m5k
