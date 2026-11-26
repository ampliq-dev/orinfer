// spec_sample.cuh — GPU sampling for the speculative engine (plain steps and verify rounds use the same code, so
// speculative sampling is exact with respect to this sampler).
//
// Target distribution of a logits row (temperature T > 0, top_k, top_p), the semantics of fe::Sampler:
//   full     (top_k == 0 and top_p >= 1): p(x) = exp((l_x - max) / T) / Z over the whole vocabulary;
//   truncated: the top_k (or, with top_k == 0, the top KC = 1024) logits, sorted by (logit desc, id asc);
//            p_j = exp((l_j - l_0) / T) normalized over them; then the shortest prefix with cumulative >= top_p;
//            renormalized; then (min_p > 0) the prefix of tokens with p_j >= min_p * p_0 (the server's order: top-k,
//            top-p, min-p). (fe::Sampler with top_k == 0 sorts the whole vocabulary; here tokens beyond rank 1024
//            are dropped when top_p < 1 or min_p > 0, which they almost always are anyway. When that cap actually
//            cut the kept set, Dist::capped is set and k_accept reports it, so the server can count such steps.)
// Lossless speculative sampling (Leviathan et al. / Chen et al.): draft d_i was drawn from q_i (the drafter's
// top-64 softmax at the target temperature); accept with probability min(1, p_i(d_i) / q_i(d_i)); on the first
// rejection draw from the residual max(0, p_i - q_i) / (1 - sum min(p_i, q_i)); after k acceptances draw the bonus
// token from p_k. The committed tokens are then distributed exactly as sampling p step by step.
#pragma once
#include "ink_kernels.cuh"

namespace ink {
namespace smp {

constexpr int KC = 1024, QN = 64, HT = 256;  // truncated list, draft distribution size, hash slots

struct SP { float inv_temp; int top_k; float top_p; int full; float min_p; };
struct Dist { float m, z; int n; int capped; int ids[KC]; float p[KC]; };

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
        if (threadIdx.x == 0) { D.m = m; D.z = z; D.n = 0; D.capped = 0; }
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
        // the 1,024-token list cut a top-p nucleus that would have been larger (only possible with top_k == 0)
        int capped = sp.top_k == 0 && sp.top_p < 1.f && keep == n && n == KC && cum < sp.top_p;
        if (sp.min_p > 0.f) {  // as the server's host sampler did: on the top-p prefix, keep p_j >= min_p * p_0
            int k2 = 1;
            while (k2 < keep && ps[k2] >= sp.min_p * ps[0]) ++k2;
            capped = capped || (sp.top_k == 0 && k2 == KC);
            keep = k2;
        }
        double s = 0; for (int j = 0; j < keep; ++j) s += ps[j];
        D.n = keep; D.z = (float) s; D.m = l0; D.capped = capped;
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
    int* out;   // [0] = accepted drafts, [1] = next token, [2] = 1 if a row used was cut by the 1,024-token cap
};
// p of token x in row r
__device__ __forceinline__ float p_of(const AccP& A, int r, int x) {
    const Dist& D = A.D[r];
    if (A.sp.full) return __expf((A.lg0[(long) r * A.ld + x] - D.m) * A.sp.inv_temp) / D.z;
    for (int j = 0; j < D.n; ++j) if (D.ids[j] == x) return D.p[j];
    return 0.f;
}
__global__ void __launch_bounds__(1024) k_accept(AccP A) {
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
    if (threadIdx.x == 0) {
        int capped = 0;
        for (int r = 0; r <= row; ++r) capped |= A.D[r].capped;
        A.out[0] = row; A.out[1] = s_tok; A.out[2] = capped;
    }
}

// ------------------------------------------------------------------------------------------ logit adjustments
// OpenAI logit_bias and presence / frequency penalties, on a copy of R logits rows (the source rows stay as they are:
// s.logits is the engine state's, the verify rows feed the end-of-generation copy into s.logits):
//   dst[r][t] = src[r][t] + bias[t] - (c > 0 ? presence + frequency * c : 0),
//   c = the count of t among the tokens emitted so far (cnt) plus among extra[0..r) (the drafts in front of row r).
// k_adj_copy copies the rows, k_adj_fix rewrites the affected entries from src (idempotent, so a token that is
// listed twice is written twice with the same value).
struct AdjP {
    const float* src; long lds; float* dst; long ldd;
    const float* bias; const int* bias_ids; int nbias;
    const int* cnt; const int* list; const int* nlist;
    float presence, frequency;
    int nextra; int extra[8];
};
__global__ void __launch_bounds__(256) k_adj_copy(AdjP A) {  // grid (x, R)
    const int r = blockIdx.y;
    const float2* s = (const float2*) (A.src + (long) r * A.lds);
    float2* d = (float2*) (A.dst + (long) r * A.ldd);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < VOCAB / 2; i += gridDim.x * 256) d[i] = s[i];
}
__device__ __forceinline__ float adj_val(const AdjP& A, int r, int t) {
    float v = A.src[(long) r * A.lds + t] + A.bias[t];
    int c = A.cnt[t];
    for (int i = 0; i < r && i < A.nextra; ++i) c += A.extra[i] == t;
    if (c > 0) v -= A.presence + A.frequency * (float) c;
    return v;
}
__global__ void __launch_bounds__(256) k_adj_fix(AdjP A) {  // grid R
    const int r = blockIdx.x, nl = *A.nlist, n = A.nbias + nl + min(r, A.nextra);
    for (int i = threadIdx.x; i < n; i += 256) {
        const int t = i < A.nbias ? A.bias_ids[i] : i < A.nbias + nl ? A.list[i - A.nbias] : A.extra[i - A.nbias - nl];
        A.dst[(long) r * A.ldd + t] = adj_val(A, r, t);
    }
}
// argmax per row (lowest index on ties, as k_argmax): grid R, 1024 threads
__global__ void __launch_bounds__(1024) k_rowargmax(const float* lg0, long ld, int* out) {
    const float* l = lg0 + (long) blockIdx.x * ld;
    float bv = -INFINITY; int bi = 1 << 30;
    for (int i = threadIdx.x; i < VOCAB; i += 1024) { const float v = l[i]; if (v > bv) { bv = v; bi = i; } }
    __shared__ float sv[1024]; __shared__ int si[1024];
    sv[threadIdx.x] = bv; si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = 512; o; o >>= 1) {
        if (threadIdx.x < o) {
            const float ov = sv[threadIdx.x + o]; const int oi = si[threadIdx.x + o];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) { sv[threadIdx.x] = ov; si[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = si[0];
}
// emitted-token counts for the penalties: dense cnt[VOCAB] plus the list of distinct tokens
struct TokN { int n; int t[8]; };
__global__ void k_cnt_add(TokN T, int* cnt, int* list, int* nlist) {
    if (threadIdx.x || blockIdx.x) return;
    for (int i = 0; i < T.n; ++i) { const int t = T.t[i]; if (cnt[t]++ == 0) list[(*nlist)++] = t; }
}
__global__ void __launch_bounds__(1024) k_cnt_reset(int* cnt, const int* list, int* nlist) {
    const int n = *nlist;
    for (int i = threadIdx.x; i < n; i += 1024) cnt[list[i]] = 0;
    __syncthreads();
    if (threadIdx.x == 0) *nlist = 0;
}
// dense bias: bias[ids[i]] = vals[i] (vals == nullptr: back to 0)
__global__ void k_bias_set(const int* ids, const float* vals, int n, float* bias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) bias[ids[i]] = vals ? vals[i] : 0.f;
}

}  // namespace smp
}  // namespace ink
