// q4_vision_enc.cu — see q4_vision_enc.h. Own translation unit (nvcc), no dependency on llama.cpp. Structure of the
// Inkling tower (engine/inkling/vision_enc.cu): GEMM, LayerNorm, RoPE and flash-attention kernels adapted to this
// projector's sizes (hidden 1152, head 72 padded to 80, MLP 4304 padded to 4352).
#include "q4_vision_enc.h"
#include "base/gguf.h"   // the module's reader (one gguf::File definition per program)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define VK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace q4v {
namespace {

constexpr int HID = 1152, NH = 16, HD = 72, HDP = 80, FFV = 4304, FFP = 4352, NL = 27, PATCH = 16, GRID = 48;
constexpr int PF = 3 * PATCH * PATCH;   // 768 patch features
constexpr int MRG = 4 * HID, PROJ = 4608;
constexpr int QKVP = 3 * NH * HDP;      // padded q | k | v row (f16)
constexpr float LN_EPS = 1e-6f;

// ------------------------------------------------------------------------------------------- GEMM
// Y[n][m] = sum_k W[m][k] X[n][k]: weights f16 [M][K], activations f16, mma.m16n8k16 with f32 accumulate.
// Tiles 128 (weight rows) x 64 (activation rows) x 64 (k), two register stages (as the Inkling tower).
enum { E_BIAS = 0, E_GELU = 1, E_RES = 2 };
constexpr int BM = 128, BN = 64, BK = 64, LDS = BK + 8, GT = 256;
constexpr size_t GSMEM = 2 * (BM + BN) * LDS * sizeof(half);

struct GP {
    const half* w; int M;
    const half* X; int ldx; int T;
    float* Y; int ldy;            // E_BIAS: Y = acc + b | E_RES: Y += acc + b
    half* Hh; int ldh;            // E_GELU: Hh = gelu(acc + b)
    const float* bias;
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
// ggml's GELU (tanh approximation), as ggml-cuda unary.cu
__device__ __forceinline__ float gelu_tanh(float x) {
    const float GELU_COEF_A = 0.044715f, SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
}

template <int K>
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
    int4 w[2][4], x0[2], x1[2];
    x0[0] = x0[1] = x1[0] = x1[1] = make_int4(0, 0, 0, 0);
    auto load = [&](int kt, int s) {
        const int4* c = reinterpret_cast<const int4*>(p.w + wrow * K + kt * 64 + wpart * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) w[s][i] = __ldg(c + i);
        if (arow) { const int4* s4 = reinterpret_cast<const int4*>(arow + kt * BK); x0[s] = __ldg(s4); x1[s] = __ldg(s4 + 1); }
    };
    auto store = [&](int buf, int s) {
        int4* d4 = reinterpret_cast<int4*>(As + (buf * BM + wr) * LDS + wpart * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) d4[i] = w[s][i];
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
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = wn * 32 + nt * 8 + tig * 2 + c;
                    if (n >= cnt) continue;
                    const float v = acc[mt][nt][2 * hf + c] + b;
                    const long r = n0 + n;
                    if (p.epi == E_BIAS) p.Y[r * p.ldy + m] = v;
                    else if (p.epi == E_RES) p.Y[r * p.ldy + m] += v;
                    else p.Hh[r * p.ldh + m] = __float2half(gelu_tanh(v));
                }
        }
}

// ------------------------------------------------------------------------------------------- glue kernels
// Patch rows in the merger's order: row p = ((yy * cw + xx) * 4 + dy * 2 + dx) is the patch at (x = 2 xx + dx,
// y = 2 yy + dy). Features (c, ky, kx), kx fastest (the conv kernel layout); value (v / 255 - 0.5) / 0.5.
__device__ __forceinline__ void patch_xy(int p, int cw, int& x, int& y) {
    const int cell = p >> 2, q = p & 3;
    x = 2 * (cell % cw) + (q & 1);
    y = 2 * (cell / cw) + (q >> 1);
}
__global__ void k_patches(const uint8_t* rgb, int w, int cw, int np, half* P) {
    const long total = (long) np * PF;
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < total; i += (long) gridDim.x * blockDim.x) {
        const int p = (int) (i / PF), f = (int) (i % PF);
        const int c = f / (PATCH * PATCH), ky = (f / PATCH) % PATCH, kx = f % PATCH;
        int px, py;
        patch_xy(p, cw, px, py);
        const float raw = (float) rgb[((long) (py * PATCH + ky) * w + px * PATCH + kx) * 3 + c] / 255.0f;
        P[i] = __float2half((raw - 0.5f) / 0.5f);
    }
}

// res[p] += learned position of the patch, the 48 x 48 table resized to gw x gh (ggml bilinear, align corners:
// source coordinate = dst * (src - 1) / (dst - 1), neighbours clamped, weight clamped to [0, 1])
__global__ void k_posadd(const float* pos, int gw, int gh, float* res) {
    const int p = blockIdx.x, cw = gw / 2;
    int px, py;
    patch_xy(p, cw, px, py);
    const float sfx = gw > 1 ? (float) (gw - 1) / (float) (GRID - 1) : (float) gw / (float) GRID;
    const float sfy = gh > 1 ? (float) (gh - 1) / (float) (GRID - 1) : (float) gh / (float) GRID;
    const float fx = (float) px / sfx, fy = (float) py / sfy;
    int x0 = (int) floorf(fx), y0 = (int) floorf(fy);
    const int x1 = min(max(x0 + 1, 0), GRID - 1), y1 = min(max(y0 + 1, 0), GRID - 1);
    x0 = min(max(x0, 0), GRID - 1); y0 = min(max(y0, 0), GRID - 1);
    const float dx = fminf(fmaxf(fx - (float) x0, 0.f), 1.f), dy = fminf(fmaxf(fy - (float) y0, 0.f), 1.f);
    const float* a = pos + (long) (y0 * GRID + x0) * HID; const float* b = pos + (long) (y0 * GRID + x1) * HID;
    const float* c_ = pos + (long) (y1 * GRID + x0) * HID; const float* d = pos + (long) (y1 * GRID + x1) * HID;
    for (int c = threadIdx.x; c < HID; c += blockDim.x) {
        const float e = a[c] * (1.0f - dx) * (1.0f - dy) + b[c] * dx * (1.0f - dy) + c_[c] * (1.0f - dx) * dy + d[c] * dx * dy;
        res[(long) p * HID + c] += e;
    }
}

// LayerNorm over 1152 (biased variance), one 288-thread block per row; out f16 (oh) or f32 (of, may alias x)
constexpr int LNT = HID / 4;
__global__ void __launch_bounds__(LNT) k_ln(const float* x, const float* w, const float* b, half* oh, float* of) {
    __shared__ float red[LNT / 32];
    const long r = blockIdx.x;
    const float4 v = reinterpret_cast<const float4*>(x + r * HID)[threadIdx.x];
    auto bsum = [&](float s) {
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
        __syncthreads();
        float t = 0.f;
#pragma unroll
        for (int i = 0; i < LNT / 32; ++i) t += red[i];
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

// 2D RoPE on q and k (ggml rope_multi, GGML_ROPE_TYPE_VISION, n_dims 36, sections 18 / 18): pair (j, j + 36) of a
// head, j < 18 rotated by the patch row y at theta_scale^j, 18 <= j < 36 by the column x at theta_scale^(j - 18),
// theta_scale = 10000^(-2/36) (float, as ggml). f32 [n][3456] -> f16 [n][3][16][80] (dims 72..79 stay zero).
__global__ void k_rope(const float* Y, int cw, half* QKV) {
    const long r = blockIdx.x;
    int px, py;
    patch_xy((int) r, cw, px, py);
    const float theta_scale = powf(10000.0f, -2.0f / 36.0f);
    for (int i = threadIdx.x; i < 3 * NH * (HD / 2); i += blockDim.x) {
        const int part = i / (NH * (HD / 2)), h = (i / (HD / 2)) % NH, j = i % (HD / 2);   // pair (j, j + 36)
        half* dst = QKV + r * QKVP + (part * NH + h) * HDP;
        const float* src = Y + r * 3 * HID + part * HID + h * HD;
        const float x0 = src[j], x1 = src[j + HD / 2];
        float o0 = x0, o1 = x1;
        if (part < 2) {
            const float theta = j < 18 ? (float) py * powf(theta_scale, (float) j) : (float) px * powf(theta_scale, (float) (j - 18));
            const float c = cosf(theta), s = sinf(theta);
            o0 = x0 * c - x1 * s; o1 = x0 * s + x1 * c;
        }
        dst[j] = __float2half(o0);
        dst[j + HD / 2] = __float2half(o1);
    }
}
// zero the padding dims 72..79 of every q / k / v head (once per buffer: k_rope never writes them)
__global__ void k_zero_pad(half* QKV, long n) {
    const long total = n * 3 * NH * (HDP - HD);
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < total; i += (long) gridDim.x * blockDim.x) {
        const long hrow = i / (HDP - HD);
        QKV[hrow * HDP + HD + i % (HDP - HD)] = __float2half(0.f);
    }
}

__global__ void k_tohalf(const float* x, long n, half* y) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) y[i] = __float2half(x[i]);
}

// ------------------------------------------------------------------------------------------- attention
// Unmasked softmax attention, head size 72 (padded to 80 with zeros), f16 tensor cores (FA2): block = (64 queries,
// head), 4 warps x 16 queries, 64-key tiles double-buffered with cp.async, online softmax in f32.
constexpr int AQ = 64, AK = 64, ALD = HDP + 8, KD = HDP / 16, DT = HDP / 8;
constexpr size_t ASMEM = (size_t) (AQ + 4 * AK) * ALD * sizeof(half);
__device__ __forceinline__ void cp16(half* s, const half* g, bool ok) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(g), "r"(ok ? 16 : 0));
}
__global__ void __launch_bounds__(128) k_attn(const half* qkv, int n, half* out) {
    extern __shared__ __align__(16) half asmem[];
    half* Qs = asmem;
    half* Ks[2] = {asmem + AQ * ALD, asmem + (AQ + AK) * ALD};
    half* Vs[2] = {asmem + (AQ + 2 * AK) * ALD, asmem + (AQ + 3 * AK) * ALD};
    const int t0 = blockIdx.x * AQ, h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    constexpr int SEG = HDP / 8;   // 16-byte segments per head row
    auto load_kv = [&](int j0, int s) {
        for (int i = tid; i < AK * SEG; i += 128) {
            const int key = i / SEG, seg = (i % SEG) * 8, kp = j0 + key;
            const bool ok = kp < n;
            const long row = ok ? kp : 0;
            cp16(&Ks[s][key * ALD + seg], qkv + row * QKVP + (NH + h) * HDP + seg, ok);
            cp16(&Vs[s][key * ALD + seg], qkv + row * QKVP + (2 * NH + h) * HDP + seg, ok);
        }
        asm volatile("cp.async.commit_group;");
    };
    for (int i = tid; i < AQ * SEG; i += 128) {
        const int r = i / SEG, seg = (i % SEG) * 8, t = t0 + r;
        int4 v = make_int4(0, 0, 0, 0);
        if (t < n) v = *reinterpret_cast<const int4*>(qkv + (long) t * QKVP + h * HDP + seg);
        *reinterpret_cast<int4*>(&Qs[r * ALD + seg]) = v;
    }
    load_kv(0, 0);
    __syncthreads();
    unsigned qf[KD][4];
#pragma unroll
    for (int k = 0; k < KD; ++k) ldsm_x4(qf[k], Qs + (warp * 16 + (lane & 15)) * ALD + k * 16 + (lane >> 4) * 8);
    const float sl2 = 1.4426950408889634f / sqrtf((float) HD);
    float o[DT][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < DT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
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
        for (int k = 0; k < KD; ++k)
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
            corr[hr] = exp2f(m[hr] - mn);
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
        for (int i = 0; i < DT; ++i) { o[i][0] *= corr[0]; o[i][1] *= corr[0]; o[i][2] *= corr[1]; o[i][3] *= corr[1]; }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const unsigned a[4] = {pack2(sc[2 * kk][0], sc[2 * kk][1]), pack2(sc[2 * kk][2], sc[2 * kk][3]),
                                   pack2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
            for (int dp = 0; dp < KD; ++dp) {
                unsigned r[4];
                ldsm_x4_t(r, &Vs[s][(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * ALD + dp * 16 + (lane >> 4) * 8]);
                mma16816(o[2 * dp], a, r[0], r[1]);
                mma16816(o[2 * dp + 1], a, r[2], r[3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int t = t0 + warp * 16 + gid + hr * 8;
        if (t >= n) continue;
        const float inv = 1.f / l[hr];
#pragma unroll
        for (int dt = 0; dt < HD / 8; ++dt)
            reinterpret_cast<half2*>(out + (long) t * HID + h * HD + dt * 8 + tig * 2)[0] =
                __floats2half2_rn(o[dt][2 * hr] * inv, o[dt][2 * hr + 1] * inv);
    }
}

// ------------------------------------------------------------------------------------------- host side
struct Mat { half* w = nullptr; int M = 0, K = 0; };
struct Lyr { Mat qkv, o, up, down; float *ln1w, *ln1b, *ln2w, *ln2b, *bqkv, *bo, *bup, *bdown; };

}  // namespace

struct Encoder {
    Lyr L[NL];
    Mat patch, mm0, mm2;
    float *pbias, *pos, *post_w, *post_b, *bmm0, *bmm2;
    cudaStream_t st;
    cudaEvent_t e0, e1;
    int cap_np = 0;
    uint8_t* rgb = nullptr; size_t rgb_cap = 0;
    half *P = nullptr, *xh = nullptr, *qkvh = nullptr, *oh = nullptr, *hh = nullptr;
    float *Y = nullptr, *res = nullptr, *out = nullptr;
};

namespace {
template <class T> T* dmal(size_t n) { T* p; VK(cudaMalloc(&p, n * sizeof(T))); return p; }

void gemm(Encoder* e, const Mat& w, const half* X, int ldx, int T, int epi, float* Y, int ldy, half* Hh, int ldh, const float* bias) {
    GP p{};
    p.w = w.w; p.M = w.M; p.X = X; p.ldx = ldx; p.T = T; p.Y = Y; p.ldy = ldy; p.Hh = Hh; p.ldh = ldh; p.bias = bias; p.epi = epi;
    const dim3 g((T + BN - 1) / BN, w.M / BM);
    switch (w.K) {
        case PF: k_gemm<PF><<<g, GT, GSMEM, e->st>>>(p); break;
        case HID: k_gemm<HID><<<g, GT, GSMEM, e->st>>>(p); break;
        case FFP: k_gemm<FFP><<<g, GT, GSMEM, e->st>>>(p); break;
        case MRG: k_gemm<MRG><<<g, GT, GSMEM, e->st>>>(p); break;
        default: fprintf(stderr, "vision gemm: K %d not compiled\n", w.K); exit(1);
    }
}

void grow(Encoder* e, int np) {
    if (np <= e->cap_np) return;
    for (void* q : {(void*) e->P, (void*) e->xh, (void*) e->qkvh, (void*) e->oh, (void*) e->hh, (void*) e->Y, (void*) e->res, (void*) e->out})
        if (q) VK(cudaFree(q));
    const size_t n = np;
    e->P = dmal<half>(n * PF);
    e->xh = dmal<half>(n * HID); e->oh = dmal<half>(n * HID);
    e->qkvh = dmal<half>(n * QKVP);
    e->hh = dmal<half>(n * FFP);            // also the projector hidden [np/4][4608]
    e->Y = dmal<float>(n * 3 * HID);
    e->res = dmal<float>(n * HID);
    e->out = dmal<float>(n / 4 * TXT);
    k_zero_pad<<<256, 256, 0, e->st>>>(e->qkvh, (long) n);
    VK(cudaGetLastError());
    e->cap_np = np;
}

float bf16f(uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; memcpy(&f, &v, 4); return f; }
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
    auto f32h = [&](const std::string& n, size_t count) {
        const auto& t = g.get(n);
        if (t.type != gguf::F32 || t.bytes != count * 4) throw std::runtime_error("bad f32 tensor " + n);
        auto b = bytes(t);
        std::vector<float> v(count);
        memcpy(v.data(), b.data(), count * 4);
        return v;
    };
    auto up = [&](const std::vector<float>& v, size_t padded) {
        float* d = dmal<float>(padded);
        VK(cudaMemset(d, 0, padded * 4));
        VK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        return d;
    };
    auto f32 = [&](const std::string& n, size_t count, size_t padded = 0) { return up(f32h(n, count), padded ? padded : count); };
    double wmax = 0; long nsub = 0;
    // BF16 [M][K] -> f16 [Mp][Kp], zero padded
    auto bf = [&](const std::string& n, int K, int M, int Kp, int Mp) {
        const auto& t = g.get(n);
        if (t.type != gguf::BF16 || (int) t.ne[0] != K || (int) t.ne[1] != M) throw std::runtime_error("bad bf16 tensor " + n);
        auto b = bytes(t);
        const uint16_t* s = reinterpret_cast<const uint16_t*>(b.data());
        std::vector<half> h((size_t) Mp * Kp, __float2half(0.f));
        for (int r = 0; r < M; ++r)
            for (int k = 0; k < K; ++k) {
                const float v = bf16f(s[(size_t) r * K + k]);
                wmax = std::max(wmax, (double) fabsf(v));
                if (v != 0.f && fabsf(v) < 6.1e-5f) ++nsub;
                h[(size_t) r * Kp + k] = __float2half(v);
            }
        Mat m; m.M = Mp; m.K = Kp;
        m.w = dmal<half>(h.size());
        VK(cudaMemcpy(m.w, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        return m;
    };
    Encoder* e = new Encoder();
    try {
        if (g.str["clip.projector_type"] != "qwen3vl_merger") throw std::runtime_error("not a qwen3vl_merger mmproj");
        if ((int) g.num["clip.vision.embedding_length"] != HID || (int) g.num["clip.vision.block_count"] != NL ||
            (int) g.num["clip.vision.patch_size"] != PATCH || (int) g.num["clip.vision.feed_forward_length"] != FFV ||
            (int) g.num["clip.vision.attention.head_count"] != NH)
            throw std::runtime_error("unexpected vision hyper-parameters");
        if (g.has("v.blk.0.deepstack_norm.weight") || g.has("v.pre_ln.weight")) throw std::runtime_error("deepstack / pre-norm layers not supported");
        {   // patch projection: the two temporal kernels summed (a still image is both frames), [1152][768] f16
            auto w0 = f32h("v.patch_embd.weight", (size_t) HID * PF), w1 = f32h("v.patch_embd.weight.1", (size_t) HID * PF);
            std::vector<half> h((size_t) HID * PF);
            for (size_t i = 0; i < h.size(); ++i) h[i] = __float2half(w0[i] + w1[i]);
            e->patch.M = HID; e->patch.K = PF;
            e->patch.w = dmal<half>(h.size());
            VK(cudaMemcpy(e->patch.w, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        }
        e->pbias = f32("v.patch_embd.bias", HID);
        e->pos = f32("v.position_embd.weight", (size_t) GRID * GRID * HID);
        e->post_w = f32("v.post_ln.weight", HID); e->post_b = f32("v.post_ln.bias", HID);
        for (int i = 0; i < NL; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Lyr& L = e->L[i];
            L.qkv = bf(p + "attn_qkv.weight", HID, 3 * HID, HID, 3 * HID);
            L.o = bf(p + "attn_out.weight", HID, HID, HID, HID);
            L.up = bf(p + "ffn_up.weight", HID, FFV, HID, FFP);
            L.down = bf(p + "ffn_down.weight", FFV, HID, FFP, HID);
            L.ln1w = f32(p + "ln1.weight", HID); L.ln1b = f32(p + "ln1.bias", HID);
            L.ln2w = f32(p + "ln2.weight", HID); L.ln2b = f32(p + "ln2.bias", HID);
            L.bqkv = f32(p + "attn_qkv.bias", 3 * HID); L.bo = f32(p + "attn_out.bias", HID);
            L.bup = f32(p + "ffn_up.bias", FFV, FFP); L.bdown = f32(p + "ffn_down.bias", HID);
        }
        e->mm0 = bf("mm.0.weight", MRG, PROJ, MRG, PROJ);
        e->mm2 = bf("mm.2.weight", PROJ, TXT, PROJ, TXT);
        e->bmm0 = f32("mm.0.bias", PROJ); e->bmm2 = f32("mm.2.bias", TXT);
    } catch (const std::exception& ex) {
        fprintf(stderr, "vision encoder: %s\n", ex.what());
        fclose(f); delete e; return nullptr;
    }
    fclose(f);
    if (wmax > 65504.0) { fprintf(stderr, "vision encoder: a weight (%g) does not fit f16\n", wmax); delete e; return nullptr; }
    fprintf(stderr, "vision encoder: qwen3vl_merger, %d layers, weights BF16 -> f16 (max |w| %.3g, %ld below the f16 normal range)\n", NL, wmax, nsub);
    for (auto fn : {(const void*) k_gemm<PF>, (const void*) k_gemm<HID>, (const void*) k_gemm<FFP>, (const void*) k_gemm<MRG>})
        VK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) GSMEM));
    VK(cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ASMEM));
    VK(cudaStreamCreateWithFlags(&e->st, cudaStreamNonBlocking));
    VK(cudaEventCreate(&e->e0)); VK(cudaEventCreate(&e->e1));
    return e;
}

void destroy(Encoder* e) {
    if (!e) return;
    cudaStreamDestroy(e->st);
    delete e;  // device memory is released with the process
}

int encode(Encoder* e, const uint8_t* rgb, int w, int h, float* out, double* ms) {
    if (w <= 0 || h <= 0 || w % ALIGN || h % ALIGN) return -1;
    const int gw = w / PATCH, gh = h / PATCH, np = gw * gh, cw = gw / 2, cells = np / 4;
    grow(e, np);
    const size_t nb = (size_t) w * h * 3;
    if (nb > e->rgb_cap) { if (e->rgb) VK(cudaFree(e->rgb)); e->rgb = dmal<uint8_t>(nb); e->rgb_cap = nb; }
    VK(cudaEventRecord(e->e0, e->st));
    VK(cudaMemcpyAsync(e->rgb, rgb, nb, cudaMemcpyHostToDevice, e->st));
    k_patches<<<512, 256, 0, e->st>>>(e->rgb, w, cw, np, e->P);
    gemm(e, e->patch, e->P, PF, np, E_BIAS, e->res, HID, nullptr, 0, e->pbias);
    k_posadd<<<np, 256, 0, e->st>>>(e->pos, gw, gh, e->res);
    for (int i = 0; i < NL; ++i) {
        const Lyr& L = e->L[i];
        k_ln<<<np, LNT, 0, e->st>>>(e->res, L.ln1w, L.ln1b, e->xh, nullptr);
        gemm(e, L.qkv, e->xh, HID, np, E_BIAS, e->Y, 3 * HID, nullptr, 0, L.bqkv);
        k_rope<<<np, 256, 0, e->st>>>(e->Y, cw, e->qkvh);
        k_attn<<<dim3((np + AQ - 1) / AQ, NH), 128, ASMEM, e->st>>>(e->qkvh, np, e->oh);
        gemm(e, L.o, e->oh, HID, np, E_RES, e->res, HID, nullptr, 0, L.bo);
        k_ln<<<np, LNT, 0, e->st>>>(e->res, L.ln2w, L.ln2b, e->xh, nullptr);
        gemm(e, L.up, e->xh, HID, np, E_GELU, nullptr, 0, e->hh, FFP, L.bup);
        gemm(e, L.down, e->hh, FFP, np, E_RES, e->res, HID, nullptr, 0, L.bdown);
    }
    k_ln<<<np, LNT, 0, e->st>>>(e->res, e->post_w, e->post_b, nullptr, e->res);
    // merge: the 4 patches of a cell are consecutive rows, so res viewed as [cells][4608] is the merged input
    k_tohalf<<<512, 256, 0, e->st>>>(e->res, (long) np * HID, e->xh);
    gemm(e, e->mm0, e->xh, MRG, cells, E_GELU, nullptr, 0, e->hh, PROJ, e->bmm0);
    gemm(e, e->mm2, e->hh, PROJ, cells, E_BIAS, e->out, TXT, nullptr, 0, e->bmm2);
    VK(cudaMemcpyAsync(out, e->out, (size_t) cells * TXT * 4, cudaMemcpyDeviceToHost, e->st));
    VK(cudaEventRecord(e->e1, e->st));
    VK(cudaStreamSynchronize(e->st));
    VK(cudaGetLastError());
    float t; VK(cudaEventElapsedTime(&t, e->e0, e->e1));
    if (ms) *ms = t;
    return cells;
}

}  // namespace q4v
