// gpu_sample.cuh — the plain sampler's candidate step on the GPU: per logits row, bias and penalty edits, then the
// K largest (K = top_k or 1024, at most KMAX) sorted descending with ties by lower index — exactly the candidates
// of specs::host_cands. Only the K (id, value) pairs go to the host, where specs::finish_probs and the same
// std::discrete_distribution draw finish the sample; so a seed gives the same token stream as the host sampler
// (checked by `gsample` test commands: candidate lists byte-identical to host_cands on model logits).
//
// Per row: a histogram of the top 12 bits of the order key (16 blocks per row), then one block finds the boundary bin,
// collects the elements above it and the boundary-bin candidates in one pass, sorts the candidates on 64-bit keys
// (value key << 32 | ~index: value descending, index ascending) to take the best, and sorts the K keys. A boundary bin
// of more than CAP elements (e.g. a screened head with K above its finite count) takes an exact 4-pass radix select.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "spec_sample.h"

namespace gsamp {

constexpr int KMAX = 4096, NT = 1024;
constexpr int HB = 4096;          // histogram bins: the top 12 bits of the order key
constexpr int CAP = 4096;         // candidates of the boundary bin held in shared memory (else the radix fallback)
constexpr int HS = 16;            // blocks per row of the histogram kernel
constexpr size_t SMEM = (size_t) (KMAX + CAP) * 8;   // dynamic shared memory of k_select

__device__ __forceinline__ uint32_t fkey(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) == 0) u = 0;               // -0 == +0, as the host comparison treats them
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ unsigned long long ckey(uint32_t k, int i) { return ((unsigned long long) k << 32) | (uint32_t) ~(uint32_t) i; }

// edits (only when some row has them): rows copied to work, then per row (one thread) the edits in order
__global__ void k_copy_rows(const float* __restrict__ lg, size_t ld, int n, int nr, float* __restrict__ work) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < (long) nr * n; i += (long) gridDim.x * blockDim.x)
        work[i] = lg[(i / n) * ld + i % n];
}
__global__ void k_edits(float* work, int n, const int* __restrict__ eoff, const int* __restrict__ eid, const float* __restrict__ evl,
                        const uint8_t* __restrict__ eop) {
    float* w = work + (size_t) blockIdx.x * n;
    for (int e = eoff[blockIdx.x]; e < eoff[blockIdx.x + 1]; ++e) {
        const int id = eid[e];
        if (id >= 0 && id < n) w[id] = eop[e] ? w[id] - evl[e] : w[id] + evl[e];
    }
}

// histogram of the top 12 key bits: grid (HS, rows), warp-aggregated shared atomics, then global
__global__ void __launch_bounds__(NT) k_hist(const float* __restrict__ lg, size_t ld, int n, int* __restrict__ hist) {
    __shared__ int h[HB];
    const float* src = lg + (size_t) blockIdx.y * ld;
    for (int i = threadIdx.x; i < HB; i += NT) h[i] = 0;
    __syncthreads();
    const int per = (n + HS - 1) / HS, a = blockIdx.x * per, b = min(n, a + per);
    for (int i0 = a; i0 < b; i0 += NT) {
        const int i = i0 + threadIdx.x;
        const int bin = i < b ? (int) (fkey(src[i]) >> 20) : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, bin);
        if (bin >= 0 && (threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(&h[bin], __popc(peers));
    }
    __syncthreads();
    int* gh = hist + (size_t) blockIdx.y * HB;
    for (int i = threadIdx.x; i < HB; i += NT) if (h[i]) atomicAdd(&gh[i], h[i]);
}

// bitonic sort, descending, of s[0..P) (P a power of two)
__device__ void bitonic_desc(unsigned long long* s, int P) {
    for (int size = 2; size <= P; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < P; i += NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long x = s[i], y = s[j];
                    if (desc ? x < y : x > y) { s[i] = y; s[j] = x; }
                }
            }
            __syncthreads();
        }
}

// fallback (boundary bin above CAP, e.g. most logits -inf with K above the finite count): exact K-th key by a 4-pass
// radix select over the row, ties at the threshold gathered in index order; leaves the K keys in sk[0..K)
__device__ void radix_select(const float* __restrict__ src, int n, int K, unsigned long long* sk, int* hist) {
    __shared__ int s_prefix, s_rem, s_cnt, s_base, wsum[NT / 32];
    const int tid = threadIdx.x;
    uint32_t prefix = 0, mask = 0;
    int rem = K;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += NT) hist[i] = 0;
        __syncthreads();
        for (int i0 = 0; i0 < n; i0 += NT) {
            const int i = i0 + tid;
            int bin = -1;
            if (i < n) { const uint32_t k = fkey(src[i]); if ((k & mask) == prefix) bin = (int) ((k >> shift) & 255); }
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
        }
        __syncthreads();
        if (tid == 0) {
            int cum = 0, b = 255;
            for (; b > 0; --b) { if (cum + hist[b] >= rem) break; cum += hist[b]; }
            s_prefix = (int) (prefix | ((uint32_t) b << shift));
            s_rem = rem - cum;
        }
        __syncthreads();
        prefix = (uint32_t) s_prefix; rem = s_rem; mask |= 255u << shift;
        __syncthreads();
    }
    const uint32_t T = prefix;
    if (tid == 0) { s_cnt = 0; s_base = 0; }
    __syncthreads();
    const int ngt = K - rem;
    for (int c0 = 0; c0 < n; c0 += NT) {
        const int i = c0 + tid;
        uint32_t k = 0;
        bool gt = false, eq = false;
        if (i < n) { k = fkey(src[i]); gt = k > T; eq = k == T; }
        if (gt) sk[atomicAdd(&s_cnt, 1)] = ckey(k, i);
        const unsigned bal = __ballot_sync(0xffffffffu, eq);
        if ((tid & 31) == 0) wsum[tid >> 5] = __popc(bal);
        __syncthreads();
        if (tid < 32) {   // exclusive scan of the warp counts
            const int v = wsum[tid];
            int x = v;
            for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (tid >= o) x += y; }
            wsum[tid] = x - v;
            if (tid == 31) hist[256] = x;
        }
        __syncthreads();
        const int base = s_base;
        if (eq) {
            const int rank = base + wsum[tid >> 5] + __popc(bal & ((1u << (tid & 31)) - 1));
            if (rank < rem) sk[ngt + rank] = ckey(k, i);
        }
        __syncthreads();
        if (tid == 0) s_base = base + hist[256];
        __syncthreads();
        if (s_base >= rem && s_cnt >= ngt) break;
    }
}

// selection per row (block of NT threads): boundary bin b of the histogram (bins above hold < K elements, with b
// at least K), one pass collecting the elements above b and the bin-b candidates, the candidates sorted (value desc,
// index asc) to take the K - above best, then the K keys sorted; output ids and values
__global__ void __launch_bounds__(NT) k_select(const float* __restrict__ lg, size_t ld, int n, int K, const int* __restrict__ hist,
                                               int* __restrict__ out_id, float* __restrict__ out_v) {
    extern __shared__ unsigned long long smem[];
    unsigned long long* sk = smem;            // [KMAX]
    unsigned long long* cand = smem + KMAX;   // [CAP]
    __shared__ int suf[NT + 1], hloc[257];
    __shared__ int s_b, s_gt, s_cgt, s_cc;
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* src = lg + (size_t) r * ld;
    const int* gh = hist + (size_t) r * HB;
    // suffix sums over groups of 4 bins (thread t: bins 4t..4t+3)
    const int v = gh[4 * tid] + gh[4 * tid + 1] + gh[4 * tid + 2] + gh[4 * tid + 3];
    suf[tid] = v;
    if (tid == 0) suf[NT] = 0;
    __syncthreads();
    for (int o = 1; o < NT; o <<= 1) {
        const int add = tid + o < NT ? suf[tid + o] : 0;
        __syncthreads();
        suf[tid] += add;
        __syncthreads();
    }
    // group g: suf[g] >= K > suf[g + 1]
    if (suf[tid] >= K && suf[tid + 1] < K) {
        int above = suf[tid + 1], b = 4 * tid + 3;
        for (; b > 4 * tid; --b) { if (above + gh[b] >= K) break; above += gh[b]; }
        s_b = b; s_gt = above;
    }
    if (tid == 0) { s_cgt = 0; s_cc = 0; }
    __syncthreads();
    const int b = s_b, ngt = s_gt, m = gh[b];
    if (m > CAP) {
        radix_select(src, n, K, sk, hloc);
    } else {
        for (int i0 = 0; i0 < n; i0 += NT) {
            const int i = i0 + tid;
            if (i < n) {
                const uint32_t k = fkey(src[i]);
                const int bin = (int) (k >> 20);
                if (bin > b) sk[atomicAdd(&s_cgt, 1)] = ckey(k, i);
                else if (bin == b) cand[atomicAdd(&s_cc, 1)] = ckey(k, i);
            }
        }
        __syncthreads();
        int P = 1;
        while (P < m) P <<= 1;
        for (int i = m + tid; i < P; i += NT) cand[i] = 0ull;
        __syncthreads();
        bitonic_desc(cand, P);
        for (int i = tid; i < K - ngt; i += NT) sk[ngt + i] = cand[i];
        __syncthreads();
    }
    int P = 1;
    while (P < K) P <<= 1;
    for (int i = K + tid; i < P; i += NT) sk[i] = 0ull;
    __syncthreads();
    bitonic_desc(sk, P);
    for (int i = tid; i < K; i += NT) {
        const int id = (int) ~(uint32_t) (sk[i] & 0xffffffffull);
        out_id[(size_t) r * K + i] = id;
        out_v[(size_t) r * K + i] = src[id];
    }
}

// Host side: device buffers for up to `rows` rows of n logits, the edit lists, and pinned outputs.
inline bool g_gpu_sampler = true;   // --sampler host: the host sampler throughout (comparison)

struct GSampler {
    int n = 0, rows = 0, ecap = 0;
    // ORINFER_GSAMPLE_CHECK=1: every GPU candidate list is compared with host_cands on the same logits (slow)
    bool check = getenv("ORINFER_GSAMPLE_CHECK") && atoi(getenv("ORINFER_GSAMPLE_CHECK")) > 0;
    long long n_checked = 0, n_bad = 0;
    float* work = nullptr;
    int* d_eoff = nullptr; int* d_eid = nullptr; float* d_evl = nullptr; uint8_t* d_eop = nullptr;
    int* d_id = nullptr; float* d_v = nullptr; int* d_hist = nullptr;
    int* h_id = nullptr; float* h_v = nullptr;         // pinned, [rows][KMAX]
    std::vector<int> eoff, eid; std::vector<float> evl; std::vector<uint8_t> eop;
    void init(int n_, int rows_) {
        n = n_; rows = rows_;
        cudaMalloc(&work, (size_t) rows * n * 4);
        cudaMalloc(&d_eoff, (rows + 1) * 4);
        cudaMalloc(&d_id, (size_t) rows * KMAX * 4); cudaMalloc(&d_v, (size_t) rows * KMAX * 4);
        cudaMalloc(&d_hist, (size_t) rows * HB * 4);
        cudaFuncSetAttribute(k_select, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) SMEM);
        cudaMallocHost(&h_id, (size_t) rows * KMAX * 4); cudaMallocHost(&h_v, (size_t) rows * KMAX * 4);
    }
    // edit lists: begin(), then per row add_row(bias, penalties) in row order
    std::vector<std::pair<int, int>> base; bool base_ok = false;
    void begin() { eoff.assign(1, 0); eid.clear(); evl.clear(); eop.clear(); base_ok = false; }
    template <class Cfg>
    void add_row(const Cfg& c, const std::vector<int>& counts, const int* extra = nullptr, int n_extra = 0) {
        for (auto& b : c.bias) { eid.push_back(b.first); evl.push_back(b.second); eop.push_back(0); }
        if (c.presence != 0.f || c.frequency != 0.f) {
            // counts plus the extra tokens (drafts accepted before this row), penalties in increasing id order
            // the nonzero counts are listed once per begin() (rows of one call share them)
            if (!base_ok) { base.clear(); for (int i = 0; i < (int) counts.size(); ++i) if (counts[i]) base.push_back({i, counts[i]}); base_ok = true; }
            static thread_local std::vector<std::pair<int, int>> v;
            v = base;
            for (int j = 0; j < n_extra; ++j) {
                auto it = std::lower_bound(v.begin(), v.end(), std::make_pair(extra[j], 0));
                if (it != v.end() && it->first == extra[j]) ++it->second; else v.insert(it, {extra[j], 1});
            }
            for (auto& p : v) { eid.push_back(p.first); evl.push_back(specs::pen_of(c, p.second)); eop.push_back(1); }
        }
        eoff.push_back((int) eid.size());
    }
    // launch for nr rows of logits (row r at lg + r * ld) with the edit lists built since begin(); copies the K
    // pairs of every row into h_id / h_v (row r at r * K); no synchronisation
    void run(const float* lg, size_t ld, int nr, int K, cudaStream_t st) {
        const int ne = (int) eid.size();
        if (ne > ecap) {
            cudaFree(d_eid); cudaFree(d_evl); cudaFree(d_eop);
            ecap = std::max(ne, 4096);
            cudaMalloc(&d_eid, ecap * 4); cudaMalloc(&d_evl, ecap * 4); cudaMalloc(&d_eop, ecap);
        }
        if (ne) {
            cudaMemcpyAsync(d_eoff, eoff.data(), (nr + 1) * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_eid, eid.data(), ne * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_evl, evl.data(), ne * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_eop, eop.data(), ne, cudaMemcpyHostToDevice, st);
        }
        if (ne) {
            k_copy_rows<<<256, 256, 0, st>>>(lg, ld, n, nr, work);
            k_edits<<<nr, 1, 0, st>>>(work, n, d_eoff, d_eid, d_evl, d_eop);
            lg = work; ld = n;
        }
        cudaMemsetAsync(d_hist, 0, (size_t) nr * HB * 4, st);
        k_hist<<<dim3(HS, nr), NT, 0, st>>>(lg, ld, n, d_hist);
        k_select<<<nr, NT, SMEM, st>>>(lg, ld, n, K, d_hist, d_id, d_v);
        cudaMemcpyAsync(h_id, d_id, (size_t) nr * K * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_v, d_v, (size_t) nr * K * 4, cudaMemcpyDeviceToHost, st);
    }
};

// ---- the sampler steps on device logits (temp > 0, or greedy with bias / penalties: K = 1, the lowest id among
// equal maxima as max_element). usable(): the GPU path is on and K fits.
template <class Cfg> inline bool usable(const Cfg& c, int n) { return g_gpu_sampler && (c.temp <= 0.f || specs::cand_k(c, n) <= KMAX); }
template <class Cfg> inline int k_of(const Cfg& c, int n) { return c.temp <= 0.f ? 1 : specs::cand_k(c, n); }

// check mode: host_cands on the same logits (row r: counts + extra[0..r)) must give the same ids and value bits
template <class Cfg>
inline void check_rows(GSampler& G, const Cfg& c, const std::vector<int>& counts, const int* extra, const float* lg, size_t ld, int nr, int K, cudaStream_t st) {
    std::vector<float> h(G.n);
    std::vector<int> cnt, ids;
    std::vector<float> vals;
    Cfg c2 = c;
    if (c2.temp <= 0.f) { c2.temp = 1.f; c2.top_k = 1; }
    for (int r = 0; r < nr; ++r) {
        cudaMemcpyAsync(h.data(), lg + (size_t) r * ld, (size_t) G.n * 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        cnt = counts;
        for (int j = 0; j < r && extra; ++j) ++cnt[extra[j]];
        specs::host_cands(c2, cnt, h.data(), G.n, ids, vals);
        if (++G.n_checked % 500 == 0) fprintf(stderr, "gsample check: %lld lists, %lld differ\n", G.n_checked, G.n_bad);
        if (memcmp(ids.data(), G.h_id + (size_t) r * K, K * 4) || memcmp(vals.data(), G.h_v + (size_t) r * K, K * 4)) {
            if (G.n_bad++ < 5) fprintf(stderr, "gsample check: row %d of %d, K %d: GPU candidates differ (first id host %d gpu %d)\n", r, nr, K, ids[0], G.h_id[(size_t) r * K]);
        }
    }
}

// one draw of the plain sampler from device logits (same rng use as Sampler::sample)
template <class Smp>
inline int draw(Smp& smp, GSampler& G, const float* d_lg, cudaStream_t st) {
    const int K = k_of(smp.c, G.n);
    G.begin(); G.add_row(smp.c, smp.counts); G.run(d_lg, G.n, 1, K, st);
    cudaStreamSynchronize(st);
    if (G.check) check_rows(G, smp.c, smp.counts, nullptr, d_lg, G.n, 1, K, st);
    return smp.c.temp <= 0.f ? G.h_id[0] : specs::sample_cands(smp.c, G.h_id, G.h_v, K, smp.rng);
}
// the target distribution (specs::sampler_dist) of device logits
template <class Cfg>
inline void dist(const Cfg& c, const std::vector<int>& counts, GSampler& G, const float* d_lg, cudaStream_t st, specs::SDist& D) {
    const int K = specs::cand_k(c, G.n);
    G.begin(); G.add_row(c, counts); G.run(d_lg, G.n, 1, K, st);
    cudaStreamSynchronize(st);
    if (G.check) check_rows(G, c, counts, nullptr, d_lg, G.n, 1, K, st);
    specs::dist_from_cands(c, G.h_id, G.h_v, K, D);
}
// candidates of verify rows 0..R-1 (row r at lg + r * ld, counts + d[0..r)) in one launch; row r's distribution is
// then specs::dist_from_cands(c, G.h_id + r * K, G.h_v + r * K, K, P). Returns K.
template <class Cfg>
inline int rows(const Cfg& c, const std::vector<int>& counts, const int* d, GSampler& G, const float* lg, size_t ld, int R, cudaStream_t st) {
    const int K = specs::cand_k(c, G.n);
    G.begin();
    for (int r = 0; r < R; ++r) G.add_row(c, counts, d, r);
    G.run(lg, ld, R, K, st);
    cudaStreamSynchronize(st);
    if (G.check) check_rows(G, c, counts, d, lg, ld, R, K, st);
    return K;
}

}  // namespace gsamp
