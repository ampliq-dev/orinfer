// spec_sample.cuh — GPU sampling for the speculative engine (plain steps and verify rounds use the same code, so
// speculative sampling is exact with respect to this sampler).
//
// Target distribution of a logits row (temperature T > 0, top_k, top_p), the semantics of fe::Sampler:
//   full     (top_k == 0 and top_p >= 1): p(x) = exp((l_x - max) / T) / Z over the whole vocabulary;
//   truncated: the top_k (or, with top_k == 0, the top KC = 1024) logits, sorted by (logit desc, id asc);
//            p_j = exp((l_j - l_0) / T) normalized over them; then the shortest prefix with cumulative >= top_p;
//            renormalized. (fe::Sampler with top_k == 0 sorts the whole vocabulary; here tokens beyond rank 1024
//            are dropped when top_p < 1, which they almost always are anyway.)
// Lossless speculative sampling (Leviathan et al. / Chen et al.): draft d_i was drawn from q_i (the drafter's
// top-64 softmax at the target temperature); accept with probability min(1, p_i(d_i) / q_i(d_i)); on the first
// rejection draw from the residual max(0, p_i - q_i) / (1 - sum min(p_i, q_i)); after k acceptances draw the bonus
// token from p_k. The committed tokens are then distributed exactly as sampling p step by step.
#pragma once
#include "kernels.cuh"

namespace ink {
namespace smp {

constexpr int KC = 1024, QN = 64, HT = 256;  // truncated list, draft distribution size, hash slots

struct SP { float inv_temp; int top_k; float top_p; int full; };
struct Dist { float m, z; int n; int pad; int ids[KC]; float p[KC]; };

__device__ __forceinline__ unsigned fkey(float f) { const unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

template <int NT>
__device__ __forceinline__ float block_max(float v, float* sh) {
    v = warp_max(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) { float w = threadIdx.x < NT / 32 ? sh[threadIdx.x] : -INFINITY; w = warp_max(w); if (threadIdx.x == 0) sh[32] = w; }
    __syncthreads();
    const float r = sh[32];
    __syncthreads();
    return r;
}
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) { float w = threadIdx.x < NT / 32 ? sh[threadIdx.x] : 0.f; w = warp_sum(w); if (threadIdx.x == 0) sh[32] = w; }
    __syncthreads();
    const float r = sh[32];
    __syncthreads();
    return r;
}

// distribution of each logits row: grid R, 1024 threads. logits of row r at lg0 + r * ld (floats)
__global__ void __launch_bounds__(1024) k_dist(const float* lg0, long ld, SP sp, Dist* out) {
    const int r = blockIdx.x;
    const float* l = lg0 + (long) r * ld;
    Dist& D = out[r];
    __shared__ float sh[33];
    if (sp.full) {
        float m = -INFINITY;
        for (int i = threadIdx.x; i < VOCAB; i += 1024) m = fmaxf(m, l[i]);
        m = block_max<1024>(m, sh);
        float z = 0.f;
        for (int i = threadIdx.x; i < VOCAB; i += 1024) z += __expf((l[i] - m) * sp.inv_temp);
        z = block_sum<1024>(z, sh);
        if (threadIdx.x == 0) { D.m = m; D.z = z; D.n = 0; }
        return;
    }
    const int K = sp.top_k > 0 ? min(sp.top_k, KC) : KC;
    __shared__ int hist[4096];
    __shared__ unsigned long long keys[2 * KC];
    __shared__ unsigned thr; __shared__ int cnt;
    for (int i = threadIdx.x; i < 4096; i += 1024) hist[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < VOCAB; i += 1024) atomicAdd(&hist[fkey(l[i]) >> 20], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int c = 0, b = 4095;
        for (; b > 0; --b) { if (c + hist[b] >= K) break; c += hist[b]; }
        thr = (unsigned) b << 20; cnt = c;  // c = count strictly above the boundary bin
    }
    __syncthreads();
    const unsigned bh = thr >> 20;
    if (cnt + hist[bh] > 2 * KC) {  // refine within the boundary bin
        const int above = cnt;
        __syncthreads();
        for (int i = threadIdx.x; i < 4096; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < VOCAB; i += 1024) { const unsigned k = fkey(l[i]); if ((k >> 20) == bh) atomicAdd(&hist[(k >> 8) & 4095], 1); }
        __syncthreads();
        if (threadIdx.x == 0) {
            int c = above, b = 4095;
            for (; b > 0; --b) { if (c + hist[b] >= K) break; c += hist[b]; }
            thr = (bh << 20) | ((unsigned) b << 8);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) cnt = 0;
    for (int i = threadIdx.x; i < 2 * KC; i += 1024) keys[i] = 0ull;
    __syncthreads();
    const unsigned t = thr;
    for (int i = threadIdx.x; i < VOCAB; i += 1024) {
        const unsigned k = fkey(l[i]);
        if (k >= t) { const int p = atomicAdd(&cnt, 1); if (p < 2 * KC) keys[p] = ((unsigned long long) k << 32) | (0xFFFFFFFFu - (unsigned) i); }
    }
    __syncthreads();
    // bitonic sort, descending (logit desc, id asc); empty slots (0) sink to the end
    for (int size = 2; size <= 2 * KC; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < KC; i += 1024) {
                const int a = 2 * i - (i & (stride - 1)), b = a + stride;
                const bool desc = (a & size) == 0;
                const unsigned long long x = keys[a], y = keys[b];
                if ((x < y) == desc) { keys[a] = y; keys[b] = x; }
            }
            __syncthreads();
        }
    const int n = min(K, min(cnt, 2 * KC));
    // softmax over the first n, then the top-p prefix
    const int id0 = (int) (0xFFFFFFFFu - (unsigned) (keys[0] & 0xFFFFFFFFu));
    const float l0 = l[id0];
    float pj = 0.f; int idj = 0;
    if (threadIdx.x < n) { idj = (int) (0xFFFFFFFFu - (unsigned) (keys[threadIdx.x] & 0xFFFFFFFFu)); pj = __expf((l[idj] - l0) * sp.inv_temp); }
    const float z = block_sum<1024>(pj, sh);
    __shared__ float ps[KC];
    ps[threadIdx.x] = pj / z;
    __syncthreads();
    if (threadIdx.x == 0) {  // sequential cumulative sum, as fe::Sampler (order of the sorted list)
        double cum = 0; int keep = n;
        for (int j = 0; j < n; ++j) { cum += ps[j]; if (cum >= sp.top_p) { keep = j + 1; break; } }
        double s = 0; for (int j = 0; j < keep; ++j) s += ps[j];
        D.n = keep; D.z = (float) s; D.m = l0;
    }
    __syncthreads();
    if (threadIdx.x < D.n) { D.ids[threadIdx.x] = idj; D.p[threadIdx.x] = ps[threadIdx.x] / D.z; }
}

// accept / residual / bonus sampling for one round (one block, 1024 threads). Rows 0..k-1 verify drafts d[i]
// drawn from q_i = (qid[i][*], qp[i][*]); row k gives the bonus. u: [k + 1] acceptance uniforms then 1 draw uniform.
struct AccP {
    const float* lg0; long ld; SP sp; const Dist* D;
    int k; const int* d; const int* qid; const float* qp;
    const float* u;
    int* out;   // [0] = accepted drafts, [1] = next token
};
// p of token x in row r
__device__ __forceinline__ float p_of(const AccP& A, int r, int x) {
    const Dist& D = A.D[r];
    if (A.sp.full) return __expf((A.lg0[(long) r * A.ld + x] - D.m) * A.sp.inv_temp) / D.z;
    for (int j = 0; j < D.n; ++j) if (D.ids[j] == x) return D.p[j];
    return 0.f;
}
__global__ void __launch_bounds__(1024) k_accept(AccP A) {
    __shared__ float sh[33];
    __shared__ int hid[HT]; __shared__ float hq[HT];
    __shared__ float csum[1024];
    __shared__ int s_row, s_tok;
    if (threadIdx.x == 0) {
        int i = 0;
        for (; i < A.k; ++i) {
            const int x = A.d[i];
            float q = 0.f;
            for (int j = 0; j < QN; ++j) if (A.qid[i * QN + j] == x) { q += A.qp[i * QN + j]; break; }
            const float p = p_of(A, i, x);
            if (!(A.u[i] * q < p)) break;  // reject
        }
        s_row = i;
    }
    __syncthreads();
    const int row = s_row;
    const bool resid = row < A.k;   // residual of row `row` (else plain p of row k)
    // q of the rejected row into a hash table
    for (int j = threadIdx.x; j < HT; j += 1024) { hid[j] = -1; hq[j] = 0.f; }
    __syncthreads();
    if (resid && threadIdx.x < QN) {
        const int x = A.qid[row * QN + threadIdx.x];
        const float q = A.qp[row * QN + threadIdx.x];
        if (x >= 0 && q > 0.f) {
            unsigned h = ((unsigned) x * 2654435761u) >> 24;
            while (true) { const int o = atomicCAS(&hid[h], -1, x); if (o == -1 || o == x) { atomicAdd(&hq[h], q); break; } h = (h + 1) & (HT - 1); }
        }
    }
    __syncthreads();
    auto qlook = [&](int x) -> float {
        if (!resid) return 0.f;
        unsigned h = ((unsigned) x * 2654435761u) >> 24;
        while (hid[h] != -1) { if (hid[h] == x) return hq[h]; h = (h + 1) & (HT - 1); }
        return 0.f;
    };
    const Dist& D = A.D[row];
    const float* l = A.lg0 + (long) row * A.ld;
    const float uu = A.u[A.k];
    // weights w(x) = max(0, p(x) - q(x)); prefix over a contiguous chunk per thread, then the crossing
    if (A.sp.full) {
        constexpr int CH = (VOCAB + 1023) / 1024;
        const int x0 = threadIdx.x * CH, x1 = min(x0 + CH, VOCAB);
        float s = 0.f;
        for (int x = x0; x < x1; ++x) s += fmaxf(0.f, __expf((l[x] - D.m) * A.sp.inv_temp) / D.z - qlook(x));
        csum[threadIdx.x] = s;
        __syncthreads();
        if (threadIdx.x == 0) {
            double tot = 0; for (int i = 0; i < 1024; ++i) tot += csum[i];
            const double tgt = uu * tot;
            double c = 0; int t = 1023;
            for (int i = 0; i < 1024; ++i) { if (c + csum[i] > tgt) { t = i; break; } c += csum[i]; }
            // scan chunk t
            const int a0 = t * CH, a1 = min(a0 + CH, VOCAB);
            int tok = a1 - 1;
            for (int x = a0; x < a1; ++x) { const double w = fmaxf(0.f, __expf((l[x] - D.m) * A.sp.inv_temp) / D.z - qlook(x)); if (c + w > tgt && w > 0) { tok = x; break; } c += w; }
            s_tok = tok;
        }
    } else {
        float w = 0.f;
        if (threadIdx.x < D.n) w = fmaxf(0.f, D.p[threadIdx.x] - qlook(D.ids[threadIdx.x]));
        csum[threadIdx.x] = w;
        __syncthreads();
        if (threadIdx.x == 0) {
            double tot = 0; for (int i = 0; i < D.n; ++i) tot += csum[i];
            const double tgt = uu * tot;
            double c = 0; int t = max(0, D.n - 1);
            for (int i = 0; i < D.n; ++i) { if (c + csum[i] > tgt && csum[i] > 0) { t = i; break; } c += csum[i]; }
            s_tok = D.ids[t];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { A.out[0] = row; A.out[1] = s_tok; }
}

}  // namespace smp
}  // namespace ink
