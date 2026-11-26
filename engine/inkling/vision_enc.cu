// vision_enc.cu — see vision_enc.h. Own translation unit (nvcc), no dependency on llama.cpp.
#include "vision_enc.h"
#include "../core/gguf.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#define VK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace venc {
namespace {

constexpr int HID = 1024, NH = 16, HDV = 64, FFV = 4096, NL = 23, PATCH = 20, ALIGNP = 40, GRID = 32;
constexpr int PF = 3 * PATCH * PATCH, PFP = 1216;  // patch features, padded to the GEMM k-tile (64)
constexpr int MRG = 4 * HID, PROJ = 4096, TXT = 2304;
constexpr float LN_EPS = 1e-5f, THETA = 10000.f;

// ------------------------------------------------------------------------------------------- GEMM
// Y[n][m] = sum_k W[m][k] X[n][k]: weights Q8_0 planes (codes [M][K] int8, scales [M][K/32] f16) or f16
// [M][K], decoded into shared memory as f16, activations f16, mma.m16n8k16 with f32 accumulate.
// Tiles 128 (weight rows) x 64 (activation rows) x 64 (k), two register stages (as the engine's prefill GEMM).
enum { W_Q8 = 0, W_F16 = 1 };
enum { E_BIAS = 0, E_GELU = 1, E_RES = 2 };
constexpr int BM = 128, BN = 64, BK = 64, LDS = BK + 8, GT = 256;
constexpr size_t GSMEM = 2 * (BM + BN) * LDS * sizeof(half);

struct GP {
    const void *w0, *w1;          // Q8: codes, scales | F16: rows
    int M;
    const half* X; int ldx; int T;
    float* Y; int ldy;            // E_BIAS: Y = acc + b | E_RES: Y += ls * (acc + b)
    half* Hh; int ldh;            // E_GELU: Hh = gelu(acc + b)
    const float *bias, *ls;
    int epi;
};

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], const half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }

struct WR { int4 a[4]; half d; };

template <int FMT, int K>
__global__ void __launch_bounds__(GT) k_gemm(GP p) {
    extern __shared__ __align__(16) half sm[];
    half* As = sm;
    half* Bs = sm + 2 * BM * LDS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 3, wn = warp >> 2;
    const int n0 = blockIdx.x * BN, cnt = min(BN, p.T - n0), m0 = blockIdx.y * BM;
    const int wr = tid >> 1, wpart = tid & 1;
    const long wrow = min(m0 + wr, p.M - 1);
    const int ar = tid >> 2, aq = tid & 3;
    const half* arow = ar < cnt ? p.X + (long) (n0 + ar) * p.ldx + aq * 16 : nullptr;
    constexpr int KT = K / BK;
    WR w[2]; int4 x0[2], x1[2];
    x0[0] = x0[1] = x1[0] = x1[1] = make_int4(0, 0, 0, 0);
    auto load = [&](int kt, int s) {
        if (FMT == W_Q8) {
            const int4* c = reinterpret_cast<const int4*>((const int8_t*) p.w0 + wrow * K + kt * 64 + wpart * 32);
            w[s].a[0] = __ldg(c); w[s].a[1] = __ldg(c + 1);
            w[s].d = __ldg((const half*) p.w1 + wrow * (K / 32) + kt * 2 + wpart);
        } else {
            const int4* c = reinterpret_cast<const int4*>((const half*) p.w0 + wrow * K + kt * 64 + wpart * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) w[s].a[i] = __ldg(c + i);
        }
        if (arow) { const int4* s4 = reinterpret_cast<const int4*>(arow + kt * BK); x0[s] = __ldg(s4); x1[s] = __ldg(s4 + 1); }
    };
    auto store = [&](int buf, int s) {
        int4* d4 = reinterpret_cast<int4*>(As + (buf * BM + wr) * LDS + wpart * 32);
        if (FMT == W_Q8) {
            const float d = __half2float(w[s].d);
            const int v8[8] = {w[s].a[0].x, w[s].a[0].y, w[s].a[0].z, w[s].a[0].w, w[s].a[1].x, w[s].a[1].y, w[s].a[1].z, w[s].a[1].w};
            unsigned o[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int v = v8[i];
                o[2 * i] = pack2(d * (float) (int8_t) (v & 0xFF), d * (float) (int8_t) ((v >> 8) & 0xFF));
                o[2 * i + 1] = pack2(d * (float) (int8_t) ((v >> 16) & 0xFF), d * (float) (int8_t) (v >> 24));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) d4[i] = make_int4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) d4[i] = w[s].a[i];
        }
        int4* d = reinterpret_cast<int4*>(Bs + (buf * BN + ar) * LDS + aq * 16);
        d[0] = x0[s]; d[1] = x1[s];
    };
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    auto compute = [&](int buf) {
        const half* A = As + buf * BM * LDS;
        const half* B = Bs + buf * BN * LDS;
#pragma unroll
        for (int k16 = 0; k16 < BK / 16; ++k16) {
            unsigned a[2][4], b[4][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) ldsm_x4(a[mt], A + (wm * 32 + mt * 16 + (lane & 15)) * LDS + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned r[4];
                ldsm_x4(r, B + (wn * 32 + np * 16 + (lane & 7) + (lane >> 4) * 8) * LDS + k16 * 16 + ((lane >> 3) & 1) * 8);
                b[2 * np][0] = r[0]; b[2 * np][1] = r[1]; b[2 * np + 1][0] = r[2]; b[2 * np + 1][1] = r[3];
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) mma16816(acc[mt][nt], a[mt], b[nt][0], b[nt][1]);
        }
    };
    load(0, 0);
    if (KT > 1) load(1, 1);
    store(0, 0);
    __syncthreads();
    for (int kt = 0; kt < KT; kt += 2) {
        if (kt + 2 < KT) load(kt + 2, 0);
        compute(0);
        if (kt + 1 < KT) store(1, 1);
        __syncthreads();
        if (kt + 1 >= KT) break;
        if (kt + 3 < KT) load(kt + 3, 1);
        compute(1);
        if (kt + 2 < KT) store(0, 0);
        __syncthreads();
    }
    const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int m = m0 + wm * 32 + mt * 16 + gid + hf * 8;
            if (m >= p.M) continue;
            const float b = p.bias ? p.bias[m] : 0.f;
            const float ls = p.epi == E_RES ? p.ls[m] : 0.f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = wn * 32 + nt * 8 + tig * 2 + c;
                    if (n >= cnt) continue;
                    const float v = acc[mt][nt][2 * hf + c] + b;
                    const long r = n0 + n;
                    if (p.epi == E_BIAS) p.Y[r * p.ldy + m] = v;
                    else if (p.epi == E_RES) p.Y[r * p.ldy + m] += ls * v;
                    else p.Hh[r * p.ldh + m] = __float2half(gelu_erf(v));
                }
        }
}

// ------------------------------------------------------------------------------------------- glue kernels
// patch matrix [np][PFP] f16: values (c, y, x), x fastest; raw -1 outside the image, then (x - 127.5) / 127.5
__global__ void k_patches(const uint8_t* rgb, int w, int h, int gw, int np, half* P) {
    const long total = (long) np * PFP;
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < total; i += (long) gridDim.x * blockDim.x) {
        const int p = (int) (i / PFP), f = (int) (i % PFP);
        float v = 0.f;
        if (f < PF) {
            const int c = f / (PATCH * PATCH), y = (f / PATCH) % PATCH, x = f % PATCH;
            const int X = (p % gw) * PATCH + x, Y = (p / gw) * PATCH + y;
            const float raw = (X < w && Y < h) ? (float) rgb[((long) Y * w + X) * 3 + c] : -1.f;
            v = (raw - 127.5f) / 127.5f;
        }
        P[i] = __float2half(v);
    }
}

// residual rows: 0 = class + class position; 1 + p = patch projection + position rows resized (ggml bilinear:
// half-pixel centres, lower neighbour clamped before its weight is taken, weight clamped to [0, 1])
__global__ void k_embed(const float* proj, const float* pos, const float* cls, const float* cls_pos, int gw, int gh, float* res) {
    const int r = blockIdx.x;
    if (r == 0) {
        for (int c = threadIdx.x; c < HID; c += blockDim.x) res[c] = cls[c] + cls_pos[c];
        return;
    }
    const int p = r - 1, px = p % gw, py = p / gw;
    const float sfx = (float) gw / (float) GRID, sfy = (float) gh / (float) GRID;
    const float fx = ((float) px + 0.5f) / sfx - 0.5f, fy = ((float) py + 0.5f) / sfy - 0.5f;
    int x0 = (int) floorf(fx), y0 = (int) floorf(fy);
    const int x1 = min(max(x0 + 1, 0), GRID - 1), y1 = min(max(y0 + 1, 0), GRID - 1);
    x0 = min(max(x0, 0), GRID - 1); y0 = min(max(y0, 0), GRID - 1);
    const float dx = fminf(fmaxf(fx - (float) x0, 0.f), 1.f), dy = fminf(fmaxf(fy - (float) y0, 0.f), 1.f);
    const float* a = pos + (long) (y0 * GRID + x0) * HID; const float* b = pos + (long) (y0 * GRID + x1) * HID;
    const float* c_ = pos + (long) (y1 * GRID + x0) * HID; const float* d = pos + (long) (y1 * GRID + x1) * HID;
    for (int c = threadIdx.x; c < HID; c += blockDim.x) {
        const float e = a[c] * (1 - dx) * (1 - dy) + b[c] * dx * (1 - dy) + c_[c] * (1 - dx) * dy + d[c] * dx * dy;
        res[(long) r * HID + c] = proj[(long) p * HID + c] + e;
    }
}

// LayerNorm over 1024 (biased variance), one 256-thread block per row; out f16 (oh) or f32 in place (of)
__global__ void __launch_bounds__(256) k_ln(const float* x, const float* w, const float* b, half* oh, float* of) {
    __shared__ float red[8];
    const long r = blockIdx.x;
    const float4 v = reinterpret_cast<const float4*>(x + r * HID)[threadIdx.x];
    auto bsum = [&](float s) {
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
        __syncthreads();
        float t = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i];
        __syncthreads();
        return t;
    };
    const float mean = bsum(v.x + v.y + v.z + v.w) * (1.f / HID);
    const float a0 = v.x - mean, a1 = v.y - mean, a2 = v.z - mean, a3 = v.w - mean;
    const float rs = rsqrtf(bsum(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3) * (1.f / HID) + LN_EPS);
    const int c = threadIdx.x * 4;
    const float o[4] = {a0 * rs * w[c] + b[c], a1 * rs * w[c + 1] + b[c + 1], a2 * rs * w[c + 2] + b[c + 2], a3 * rs * w[c + 3] + b[c + 3]};
    if (oh) {
        reinterpret_cast<half2*>(oh + r * HID + c)[0] = __floats2half2_rn(o[0], o[1]);
        reinterpret_cast<half2*>(oh + r * HID + c)[1] = __floats2half2_rn(o[2], o[3]);
    } else {
        reinterpret_cast<float4*>(of + r * HID)[threadIdx.x] = make_float4(o[0], o[1], o[2], o[3]);
    }
}

// 2D RoPE on q and k (adjacent pairs; pairs 0..15 of a head by the column position, 16..31 by the row
// position, pair i at theta^(-2i/32); CLS at (0,0), patch (x,y) at (x+1,y+1)); f32 [n][3072] -> f16
__global__ void k_rope(const float* Y, int gw, half* QKV) {
    const long r = blockIdx.x;
    const float px = r == 0 ? 0.f : (float) ((r - 1) % gw + 1), py = r == 0 ? 0.f : (float) ((r - 1) / gw + 1);
    for (int j = threadIdx.x; j < 3 * HID / 2; j += blockDim.x) {  // pair j
        const int c = 2 * j;
        const float a = Y[r * 3 * HID + c], b = Y[r * 3 * HID + c + 1];
        float o0 = a, o1 = b;
        if (c < 2 * HID) {
            const int i = (c % HDV) / 2;  // pair within the head, 0..31
            const float pos = i < 16 ? px : py;
            const float ang = pos * powf(THETA, -(float) (2 * (i & 15)) / 32.f);
            float sn, cs;
            sincosf(ang, &sn, &cs);
            o0 = a * cs - b * sn; o1 = a * sn + b * cs;
        }
        reinterpret_cast<half2*>(QKV + r * 3 * HID + c)[0] = __floats2half2_rn(o0, o1);
    }
}

// 2 x 2 merge: cell (cy, cx) <- value dy*2048 + dx*1024 + c of patch (2cy+dy, 2cx+dx); the CLS row dropped
__global__ void k_merge(const float* res, int gw, int gh, half* out) {
    const long cell = blockIdx.x;
    const int cw = gw / 2, cy = (int) (cell / cw), cx = (int) (cell % cw);
    for (int v = threadIdx.x; v < MRG; v += blockDim.x) {
        const int dy = v / (2 * HID), dx = (v / HID) & 1, c = v % HID;
        const long src = 1 + (long) (2 * cy + dy) * gw + (2 * cx + dx);
        out[cell * MRG + v] = __float2half(res[src * HID + c]);
    }
}

// ------------------------------------------------------------------------------------------- attention
// Unmasked softmax attention, head size 64, f16 tensor cores (FA2): block = (64 queries, head), 4 warps x 16
// queries, 64-key tiles double-buffered with cp.async, online softmax in f32. qkv rows [n][3072] (q|k|v).
constexpr int AQ = 64, AK = 64, ALD = HDV + 8;
__device__ __forceinline__ void cp16(half* s, const half* g, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(g), "r"(ok ? 16 : 0));
}
__global__ void __launch_bounds__(128) k_attn(const half* qkv, int n, half* out) {
    __shared__ __align__(16) half Qs[AQ * ALD];
    __shared__ __align__(16) half Ks[2][AK * ALD];
    __shared__ __align__(16) half Vs[2][AK * ALD];
    const int t0 = blockIdx.x * AQ, h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    constexpr int LD = 3 * HID;
    auto load_kv = [&](int j0, int s) {
        for (int i = tid; i < AK * 8; i += 128) {
            const int key = i >> 3, seg = (i & 7) * 8, kp = j0 + key;
            const bool ok = kp < n;
            const long row = ok ? kp : 0;
            cp16(&Ks[s][key * ALD + seg], qkv + row * LD + HID + h * HDV + seg, ok);
            cp16(&Vs[s][key * ALD + seg], qkv + row * LD + 2 * HID + h * HDV + seg, ok);
        }
        asm volatile("cp.async.commit_group;");
    };
    for (int i = tid; i < AQ * 8; i += 128) {
        const int r = i >> 3, seg = (i & 7) * 8, t = t0 + r;
        int4 v = make_int4(0, 0, 0, 0);
        if (t < n) v = *reinterpret_cast<const int4*>(qkv + (long) t * LD + h * HDV + seg);
        *reinterpret_cast<int4*>(&Qs[r * ALD + seg]) = v;
    }
    load_kv(0, 0);
    __syncthreads();
    unsigned qf[4][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) ldsm_x4(qf[k], Qs + (warp * 16 + (lane & 15)) * ALD + k * 16 + (lane >> 4) * 8);
    const float sl2 = 0.125f * 1.4426950408889634f;  // 1/sqrt(64) * log2(e)
    float o[8][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    const int ntile = (n + AK - 1) / AK;
    for (int jt = 0; jt < ntile; ++jt) {
        const int s = jt & 1, j0 = jt * AK;
        if (jt + 1 < ntile) { load_kv(j0 + AK, s ^ 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        float sc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                unsigned r[4];
                ldsm_x4(r, &Ks[s][(np * 16 + (lane & 7) + (lane >> 4) * 8) * ALD + k * 16 + ((lane >> 3) & 1) * 8]);
                mma16816(sc[2 * np], qf[k], r[0], r[1]);
                mma16816(sc[2 * np + 1], qf[k], r[2], r[3]);
            }
        float mx[2] = {-INFINITY, -INFINITY};
        const bool tail = j0 + AK > n;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = sc[nt][e] * sl2;
                if (tail && j0 + nt * 8 + tig * 2 + (e & 1) >= n) v = -INFINITY;
                sc[nt][e] = v;
                mx[e >> 1] = fmaxf(mx[e >> 1], v);
            }
        float corr[2];
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 1));
            mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], 2));
            const float mn = fmaxf(m[hr], mx[hr]);
            corr[hr] = exp2f(m[hr] - mn);  // m = -inf only before the first tile, where o and l are 0
            m[hr] = mn;
        }
        float rs[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float pv = exp2f(sc[nt][e] - m[e >> 1]);
                sc[nt][e] = pv; rs[e >> 1] += pv;
            }
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 1);
            rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 2);
            l[hr] = l[hr] * corr[hr] + rs[hr];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { o[i][0] *= corr[0]; o[i][1] *= corr[0]; o[i][2] *= corr[1]; o[i][3] *= corr[1]; }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const unsigned a[4] = {pack2(sc[2 * kk][0], sc[2 * kk][1]), pack2(sc[2 * kk][2], sc[2 * kk][3]),
                                   pack2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                unsigned r[4];
                ldsm_x4_t(r, &Vs[s][(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * ALD + dp * 16 + (lane >> 4) * 8]);
                mma16816(o[2 * dp], a, r[0], r[1]);
                mma16816(o[2 * dp + 1], a, r[2], r[3]);
            }
        }
        __syncthreads();  // stage s is overwritten by the load issued in the next iteration
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int t = t0 + warp * 16 + gid + hr * 8;
        if (t >= n) continue;
        const float inv = 1.f / l[hr];
#pragma unroll
        for (int dt = 0; dt < 8; ++dt)
            reinterpret_cast<half2*>(out + (long) t * HID + h * HDV + dt * 8 + tig * 2)[0] =
                __floats2half2_rn(o[dt][2 * hr] * inv, o[dt][2 * hr + 1] * inv);
    }
}

// ------------------------------------------------------------------------------------------- host side
struct Mat { void* w0 = nullptr; void* w1 = nullptr; int M = 0, K = 0; bool f16 = false; };
struct Lyr { Mat qkv, o, up, down; float *ln1w, *ln1b, *ln2w, *ln2b, *bqkv, *bo, *bup, *bdown, *ls1, *ls2; };

}  // namespace

struct Encoder {
    Lyr L[NL];
    Mat patch, mm1, mm2;
    float *pos, *cls, *cls_pos, *pre_w, *pre_b;
    cudaStream_t st;
    cudaEvent_t e0, e1;
    // scratch, grown on demand
    int cap_np = 0;
    uint8_t* rgb = nullptr; size_t rgb_cap = 0;
    half *P = nullptr, *xh = nullptr, *qkvh = nullptr, *oh = nullptr, *hh = nullptr;
    float *Y = nullptr, *res = nullptr, *out = nullptr;
};

namespace {
template <class T> T* dmal(size_t n) { T* p; VK(cudaMalloc(&p, n * sizeof(T))); return p; }

void gemm(Encoder* e, const Mat& w, const half* X, int ldx, int T, int epi, float* Y, int ldy, half* Hh, int ldh, const float* bias,
          const float* ls) {
    GP p{};
    p.w0 = w.w0; p.w1 = w.w1; p.M = w.M; p.X = X; p.ldx = ldx; p.T = T; p.Y = Y; p.ldy = ldy; p.Hh = Hh; p.ldh = ldh;
    p.bias = bias; p.ls = ls; p.epi = epi;
    const dim3 g((T + BN - 1) / BN, w.M / BM);
    if (w.f16) k_gemm<W_F16, PFP><<<g, GT, GSMEM, e->st>>>(p);
    else if (w.K == HID) k_gemm<W_Q8, HID><<<g, GT, GSMEM, e->st>>>(p);
    else k_gemm<W_Q8, FFV><<<g, GT, GSMEM, e->st>>>(p);
}

void grow(Encoder* e, int np) {
    if (np <= e->cap_np) return;
    for (void* q : {(void*) e->P, (void*) e->xh, (void*) e->qkvh, (void*) e->oh, (void*) e->hh, (void*) e->Y, (void*) e->res, (void*) e->out})
        if (q) VK(cudaFree(q));
    const size_t n = np + 1;
    e->P = dmal<half>((size_t) np * PFP);
    e->xh = dmal<half>(n * HID); e->oh = dmal<half>(n * HID);
    e->qkvh = dmal<half>(n * 3 * HID);
    e->hh = dmal<half>(n * FFV);
    e->Y = dmal<float>(n * 3 * HID);  // also the patch projection [np][1024] and the projector output [np/4][2304]
    e->res = dmal<float>(n * HID);
    e->out = dmal<float>((size_t) (np / 4) * TXT);
    e->cap_np = np;
}
}  // namespace

Encoder* create(const char* path) {
    gguf::File g(path);
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    auto bytes = [&](const gguf::Tensor& t) {
        std::vector<uint8_t> b(t.bytes);
        if (fseek(f, (long) t.offset, SEEK_SET) || fread(b.data(), 1, b.size(), f) != b.size()) throw std::runtime_error("short read " + t.name);
        return b;
    };
    auto f32 = [&](const std::string& n, size_t count) {
        const auto& t = g.get(n);
        if (t.type != gguf::F32 || t.bytes != count * 4) throw std::runtime_error("bad f32 tensor " + n);
        auto b = bytes(t);
        float* d = dmal<float>(count);
        VK(cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice));
        return d;
    };
    // Q8_0 matrices -> planes; several GGUF tensors may be stacked into one matrix (q|k|v)
    auto q8 = [&](const std::vector<std::string>& names, int K) {
        Mat m; m.K = K;
        std::vector<int8_t> codes; std::vector<half> scales;
        for (auto& n : names) {
            const auto& t = g.get(n);
            if (t.type != gguf::Q8_0 || (int) t.ne[0] != K) throw std::runtime_error("bad q8 tensor " + n);
            auto b = bytes(t);
            const long nb = (long) t.ne[1] * (K / 32);
            for (long i = 0; i < nb; ++i) {
                scales.push_back(*reinterpret_cast<const half*>(&b[i * 34]));
                codes.insert(codes.end(), (const int8_t*) &b[i * 34 + 2], (const int8_t*) &b[i * 34 + 34]);
            }
            m.M += (int) t.ne[1];
        }
        m.w0 = dmal<int8_t>(codes.size()); m.w1 = dmal<half>(scales.size());
        VK(cudaMemcpy(m.w0, codes.data(), codes.size(), cudaMemcpyHostToDevice));
        VK(cudaMemcpy(m.w1, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice));
        return m;
    };
    Encoder* e = new Encoder();
    try {
        if (g.str["clip.vision.projector_type"] != "inkling2v") throw std::runtime_error("not an inkling2v mmproj");
        {  // patch projection F32 [1024][3][20][20] -> f16 [1024][1216] (zero padded)
            auto b = bytes(g.get("v.patch_embd.weight"));
            const float* w = reinterpret_cast<const float*>(b.data());
            std::vector<half> h((size_t) HID * PFP, __float2half(0.f));
            for (int r = 0; r < HID; ++r) for (int k = 0; k < PF; ++k) h[(size_t) r * PFP + k] = __float2half(w[(size_t) r * PF + k]);
            e->patch.M = HID; e->patch.K = PFP; e->patch.f16 = true;
            e->patch.w0 = dmal<half>(h.size());
            VK(cudaMemcpy(e->patch.w0, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        }
        e->pos = f32("v.position_embd.weight", (size_t) GRID * GRID * HID);
        e->cls = f32("v.class_embd", HID); e->cls_pos = f32("v.class_position_embd.weight", HID);
        e->pre_w = f32("v.pre_ln.weight", HID); e->pre_b = f32("v.pre_ln.bias", HID);
        for (int i = 0; i < NL; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Lyr& L = e->L[i];
            L.qkv = q8({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, HID);
            L.o = q8({p + "attn_out.weight"}, HID);
            L.up = q8({p + "ffn_up.weight"}, HID);
            L.down = q8({p + "ffn_down.weight"}, FFV);
            L.ln1w = f32(p + "ln1.weight", HID); L.ln1b = f32(p + "ln1.bias", HID);
            L.ln2w = f32(p + "ln2.weight", HID); L.ln2b = f32(p + "ln2.bias", HID);
            L.bqkv = dmal<float>(3 * HID);
            for (int j = 0; j < 3; ++j) {
                float* t = f32(p + "attn_" + std::string("qkv").substr(j, 1) + ".bias", HID);
                VK(cudaMemcpy(L.bqkv + j * HID, t, HID * 4, cudaMemcpyDeviceToDevice));
                VK(cudaFree(t));
            }
            L.bo = f32(p + "attn_out.bias", HID); L.bup = f32(p + "ffn_up.bias", FFV); L.bdown = f32(p + "ffn_down.bias", HID);
            L.ls1 = f32(p + "ls1.weight", HID); L.ls2 = f32(p + "ls2.weight", HID);
        }
        e->mm1 = q8({"mm.1.weight"}, MRG);
        e->mm2 = q8({"mm.2.weight"}, PROJ);
        if (e->mm1.M != PROJ || e->mm2.M != TXT || g.has("mm.1.bias") || g.has("mm.2.bias")) throw std::runtime_error("unexpected projector");
    } catch (const std::exception& ex) {
        fprintf(stderr, "vision encoder: %s\n", ex.what());
        fclose(f); delete e; return nullptr;
    }
    fclose(f);
    for (auto fn : {(const void*) k_gemm<W_F16, PFP>, (const void*) k_gemm<W_Q8, HID>, (const void*) k_gemm<W_Q8, FFV>})
        VK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) GSMEM));
    VK(cudaStreamCreateWithFlags(&e->st, cudaStreamNonBlocking));
    VK(cudaEventCreate(&e->e0)); VK(cudaEventCreate(&e->e1));
    return e;
}

void destroy(Encoder* e) {
    if (!e) return;
    cudaStreamDestroy(e->st);
    delete e;  // device memory is released with the process (the encoder lives as long as it)
}

int encode(Encoder* e, const uint8_t* rgb, int w, int h, float* out, double* ms) {
    if (w <= 0 || h <= 0) return -1;
    const int pw = (w + ALIGNP - 1) / ALIGNP * ALIGNP, ph = (h + ALIGNP - 1) / ALIGNP * ALIGNP;
    const int gw = pw / PATCH, gh = ph / PATCH, np = gw * gh, n = np + 1, cells = np / 4;
    grow(e, np);
    const size_t nb = (size_t) w * h * 3;
    if (nb > e->rgb_cap) { if (e->rgb) VK(cudaFree(e->rgb)); e->rgb = dmal<uint8_t>(nb); e->rgb_cap = nb; }
    VK(cudaEventRecord(e->e0, e->st));
    VK(cudaMemcpyAsync(e->rgb, rgb, nb, cudaMemcpyHostToDevice, e->st));
    k_patches<<<512, 256, 0, e->st>>>(e->rgb, w, h, gw, np, e->P);
    gemm(e, e->patch, e->P, PFP, np, E_BIAS, e->Y, HID, nullptr, 0, nullptr, nullptr);
    k_embed<<<n, 256, 0, e->st>>>(e->Y, e->pos, e->cls, e->cls_pos, gw, gh, e->res);
    k_ln<<<n, 256, 0, e->st>>>(e->res, e->pre_w, e->pre_b, nullptr, e->res);
    for (int i = 0; i < NL; ++i) {
        const Lyr& L = e->L[i];
        k_ln<<<n, 256, 0, e->st>>>(e->res, L.ln1w, L.ln1b, e->xh, nullptr);
        gemm(e, L.qkv, e->xh, HID, n, E_BIAS, e->Y, 3 * HID, nullptr, 0, L.bqkv, nullptr);
        k_rope<<<n, 256, 0, e->st>>>(e->Y, gw, e->qkvh);
        k_attn<<<dim3((n + AQ - 1) / AQ, NH), 128, 0, e->st>>>(e->qkvh, n, e->oh);
        gemm(e, L.o, e->oh, HID, n, E_RES, e->res, HID, nullptr, 0, L.bo, L.ls1);
        k_ln<<<n, 256, 0, e->st>>>(e->res, L.ln2w, L.ln2b, e->xh, nullptr);
        gemm(e, L.up, e->xh, HID, n, E_GELU, nullptr, 0, e->hh, FFV, L.bup, nullptr);
        gemm(e, L.down, e->hh, FFV, n, E_RES, e->res, HID, nullptr, 0, L.bdown, L.ls2);
    }
    k_merge<<<cells, 256, 0, e->st>>>(e->res, gw, gh, e->qkvh);  // merged rows reuse qkvh
    gemm(e, e->mm1, e->qkvh, MRG, cells, E_GELU, nullptr, 0, e->hh, PROJ, nullptr, nullptr);
    gemm(e, e->mm2, e->hh, PROJ, cells, E_BIAS, e->out, TXT, nullptr, 0, nullptr, nullptr);
    VK(cudaMemcpyAsync(out, e->out, (size_t) cells * TXT * 4, cudaMemcpyDeviceToHost, e->st));
    VK(cudaEventRecord(e->e1, e->st));
    VK(cudaStreamSynchronize(e->st));
    VK(cudaGetLastError());
    float t; VK(cudaEventElapsedTime(&t, e->e0, e->e1));
    if (ms) *ms = t;
    return cells;
}

}  // namespace venc
