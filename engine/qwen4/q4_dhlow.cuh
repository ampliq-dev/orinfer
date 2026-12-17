// q4_dhlow.cuh — low-bit draft head for the MTP step: a 4-bit side copy of the Q6_K output table, built at load
// (the model file is never touched) and read for drafting instead of the Q6_K rows.
//
// The draft head is either the output table (VOCAB rows) or its `--dh-rank` subset (dh_n rows). One draft step
// reads all of it for one argmax, so the step is memory bound on the table: NVFP4 is 0.5625 B/weight against
// Q6_K 0.82 (31 % fewer bytes). The target still verifies every drafted token, so the served output stays
// exact; only the drafted tokens change.
//   nv4   : the table as NVFP4 (4-bit E2M1 codes, one UE4M3 scale per 16 values), argmax as the Q6_K path does.
//   screen: the low-bit pass keeps the top-k rows of the low-bit logits (the low-bit argmax row is always kept),
//           then those rows are rescored EXACTLY on the Q6_K rows — the drafted token is then today's argmax.
//   screen2/screen3: the same screen + exact rescore with a 2-bit / 3-bit side table instead of NVFP4 (smaller
//           table, slower kernel in practice on Orin: see STATUS-drafter-fp8.md section J).
#pragma once

namespace dec {

// ---------------------------------------------------------------------------------------------- NVFP4 encode
// FNV4 reconstructs value = mv::ue4m3(byte) * doubled_code with the doubled codes {0,1,2,3,4,6,8,12}; writing
// E = 2 * mv::ue4m3(byte) (the standard UE4M3 value) the value is E * {0,.5,1,1.5,2,3,4,6}.
__device__ __forceinline__ float ue4m3_std(unsigned b) { return 2.f * mv::ue4m3(b); }
// smallest byte whose standard scale is >= x (x > 0); 126 is the largest finite one (0x7F decodes to 0)
__device__ __forceinline__ unsigned ue4m3_enc(float x) {
    for (unsigned i = 0; i < 126; ++i) if (ue4m3_std(i) >= x) return i;
    return 126;
}
// nibble of x at scale E (magnitudes .5/1/1.5/2/3/4/6; bit 3 = sign); q = the reconstructed magnitude
__device__ __forceinline__ unsigned nv4_code(float x, float E, float& q) {
    const float m = fabsf(x) / E;
    unsigned k; float t;
    if (m < 0.25f) { k = 0; t = 0.f; }
    else if (m < 0.75f) { k = 1; t = 0.5f; }
    else if (m < 1.25f) { k = 2; t = 1.f; }
    else if (m < 1.75f) { k = 3; t = 1.5f; }
    else if (m < 2.5f) { k = 4; t = 2.f; }
    else if (m < 3.5f) { k = 5; t = 3.f; }
    else if (m < 5.0f) { k = 6; t = 4.f; }
    else { k = 7; t = 6.f; }
    q = E * t;
    return k | (x < 0.f ? 8u : 0u);
}
// 16 values -> scale byte + four 16-bit half-words (nibble k of half-word w = value 4w + k); error sums updated
__device__ __forceinline__ void nv4_half(const float* v, unsigned& sb, unsigned short* hw, float& e2, float& n2) {
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) { am = fmaxf(am, fabsf(v[j])); n2 += v[j] * v[j]; }
    sb = ue4m3_enc(am / 6.f);
    const float E = ue4m3_std(sb);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        float q[4];
        const unsigned c0 = nv4_code(v[4 * w + 0], E, q[0]), c1 = nv4_code(v[4 * w + 1], E, q[1]);
        const unsigned c2 = nv4_code(v[4 * w + 2], E, q[2]), c3 = nv4_code(v[4 * w + 3], E, q[3]);
        hw[w] = (unsigned short) (c0 | (c1 << 4) | (c2 << 8) | (c3 << 12));
        for (int j = 0; j < 4; ++j) { const float d = fabsf(v[4 * w + j]) - q[j]; e2 += d * d; }
    }
}
// 32 dequantized values of the 32-value chunk kc of row: Q6_K (output table of the Swift/UD files) or Q8_0
// (output table of the Q6_K_XL file). The layout planes of WQ are those of the loader (Q8_0: codes [rows][E],
// half scales [rows][E/32]).
__device__ __forceinline__ float dhl_q8_val(int4 c, int j) {
    const int wi = j >> 2;
    const unsigned w = wi == 0 ? (unsigned) c.x : wi == 1 ? (unsigned) c.y : wi == 2 ? (unsigned) c.z : (unsigned) c.w;
    return (float) (int8_t) ((w >> (8 * (j & 3))) & 0xFFu);
}
__device__ __forceinline__ void dhl_deq32(const WQ& w, long row, int kc, float (&v)[32]) {
    if (w.fmt == F_Q8_0) {
        const auto f = mv::FQ8<E>::mk(w.p[0], w.p[1], nullptr, nullptr);
        typename mv::FQ8<E>::R a, b;
        f.load(row, 2 * kc, a); f.load(row, 2 * kc + 1, b);
        const float d = __half2float(a.s);
#pragma unroll
        for (int j = 0; j < 16; ++j) { v[j] = d * dhl_q8_val(a.c, j); v[16 + j] = d * dhl_q8_val(b.c, j); }
    } else {
        const auto f = mv::FQ6K<E>::mk(w.p[0], w.p[1], w.p[2], w.p[3]);
        typename mv::FQ6K<E>::R r;
        f.load(row, kc, r);
        mv::FQ6K<E>::deq32(r, kc, v);
    }
}
// rows [0, n) of src (the output table, or the gathered dh table) -> NVFP4 qs [n][E/2], sc [n][E/16];
// err[row] = relative L2 error of the row
__global__ void __launch_bounds__(256) k_lo_quant(WQ src, uint8_t* qs, uint8_t* sc, float* err, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = (long) blockIdx.x * 8 + warp;
    if (row >= n) return;
    uint8_t* qrow = qs + (size_t) row * (E / 2);
    unsigned short* srow = reinterpret_cast<unsigned short*>(sc + (size_t) row * (E / 16));
    float e2 = 0.f, n2 = 0.f;
#pragma unroll
    for (int it = 0; it < E / 32 / 32; ++it) {
        const int kc = lane + 32 * it;
        float w[32];
        dhl_deq32(src, row, kc, w);
        unsigned s0, s1; unsigned short a[4], b[4];
        nv4_half(w, s0, a, e2, n2);
        nv4_half(w + 16, s1, b, e2, n2);
        int4 c;
        c.x = a[0] | ((unsigned) b[0] << 16); c.y = a[1] | ((unsigned) b[1] << 16);
        c.z = a[2] | ((unsigned) b[2] << 16); c.w = a[3] | ((unsigned) b[3] << 16);
        *reinterpret_cast<int4*>(qrow + kc * 16) = c;
        srow[kc] = (unsigned short) (s0 | (s1 << 8));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        e2 += __shfl_xor_sync(0xffffffffu, e2, o);
        n2 += __shfl_xor_sync(0xffffffffu, n2, o);
    }
    if (lane == 0) err[row] = sqrtf(e2 / fmaxf(n2, 1e-30f));
}
// exact logit of candidate rows (one warp per candidate; the same tile_load/tile_dot as k_head_r), Q6_K or Q8_0
__global__ void __launch_bounds__(256) k_head_cand(WQ q6, const int* cand, const int* cnt, int cap, float* out, const int8_t* act) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= min(cnt[0], cap)) return;
    float o[1];
    if (q6.fmt == F_Q8_0) {
        const auto f = mv::FQ8<E>::mk(q6.p[0], q6.p[1], nullptr, nullptr);
        mv::Tile<mv::FQ8<E>, 1> t;
        mv::tile_load<mv::FQ8<E>, E, 1>(f, cand[i], t);
        mv::tile_dot<mv::FQ8<E>, E, 1>(f, t, mv::Act<E>{act}, o);
    } else {
        const auto f = mv::FQ6K<E>::mk(q6.p[0], q6.p[1], q6.p[2], q6.p[3]);
        mv::Tile<mv::FQ6K<E>, 1> t;
        mv::tile_load<mv::FQ6K<E>, E, 1>(f, cand[i], t);
        mv::tile_dot<mv::FQ6K<E>, E, 1>(f, t, mv::Act<E>{act}, o);
    }
    if (lane == 0) out[i] = o[0];
}
// candidate pool of the nv4 pass: every row whose low-bit logit is in the top-k of the table (a 2048-bin
// histogram over the 24 logits below the max sets the threshold), the nv4 argmax row always first
constexpr int DHS_BINS = 2048;
__global__ void __launch_bounds__(1024) k_dh_select(const float* __restrict__ l, int n, int k, int* cand, int* cnt, int cap) {
    __shared__ float sv[32]; __shared__ int si[32], hist[DHS_BINS], sh_thr, sh_arg; __shared__ float sh_max;
    float bv = -INFINITY; int bi = 1 << 30;
    for (int i = threadIdx.x; i < n; i += 1024) if (l[i] > bv) { bv = l[i]; bi = i; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    for (int b = threadIdx.x; b < DHS_BINS; b += 1024) hist[b] = 0;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 32; ++w) if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        sh_max = bv; sh_arg = bi;
    }
    __syncthreads();
    const float mx = sh_max, inv = (float) DHS_BINS / 24.f;   // 24 logits below the max span the histogram
    const int arg = sh_arg;
    for (int i = threadIdx.x; i < n; i += 1024) {
        const int b = (int) ((mx - l[i]) * inv);
        if (b >= 0 && b < DHS_BINS) atomicAdd(&hist[b], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int c = 0, b = 0;
        for (; b < DHS_BINS - 1; ++b) { c += hist[b]; if (c >= k) break; }
        sh_thr = b;
        cand[0] = arg; cnt[0] = 1;
    }
    __syncthreads();
    const int bt = sh_thr;
    for (int i = threadIdx.x; i < n; i += 1024) {
        if (i == arg) continue;
        const int b = (int) ((mx - l[i]) * inv);
        if (b < 0 || b > bt) continue;
        const int p = atomicAdd(cnt, 1);
        if (p < cap) cand[p] = i;
    }
}
// ---- multi-block screen selection (same candidate set as k_dh_select, parallel across SMs) ----
constexpr int DH_SEL_B = 64;
// block maxima/argmax and zero of the global histogram
__global__ void __launch_bounds__(256) k_dh_max_grid(const float* __restrict__ l, int n, float* bmax, int* barg, int* hist) {
    const int t = threadIdx.x, stride = gridDim.x * blockDim.x;
    float bv = -INFINITY; int bi = 1 << 30;
    for (int i = blockIdx.x * blockDim.x + t; i < n; i += stride) {
        const float v = l[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int si[8];
    if ((t & 31) == 0) { sv[t >> 5] = bv; si[t >> 5] = bi; }
    __syncthreads();
    if (t == 0) {
        for (int w = 1; w < 8; ++w) if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        bmax[blockIdx.x] = bv; barg[blockIdx.x] = bi;
    }
    for (int i = blockIdx.x * blockDim.x + t; i < DHS_BINS; i += stride) hist[i] = 0;
}
// global histogram: each block accumulates shared, then adds to the global 2048 bins; block 0 also stages cand[0]/cnt=1
__global__ void __launch_bounds__(256) k_dh_hist_grid(const float* __restrict__ l, int n, int nblk, const float* bmax,
                                                      const int* barg, int* hist, int* cand, int* cnt, int cap, float* mx_out) {
    const int t = threadIdx.x;
    float bv = -INFINITY; int bi = 1 << 30;
    for (int i = t; i < nblk; i += blockDim.x) {
        const float v = bmax[i]; const int id = barg[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int si[8]; __shared__ float smx; __shared__ int sarg;
    if ((t & 31) == 0) { sv[t >> 5] = bv; si[t >> 5] = bi; }
    __syncthreads();
    if (t == 0) {
        for (int w = 1; w < 8; ++w) if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        smx = bv; sarg = bi;
    }
    __syncthreads();
    const float mx = smx;
    if (blockIdx.x == 0 && t == 0) { *mx_out = mx; cand[0] = sarg; cnt[0] = 1; }
    __shared__ int h[DHS_BINS];
    for (int b = t; b < DHS_BINS; b += blockDim.x) h[b] = 0;
    __syncthreads();
    const float inv = (float) DHS_BINS / 24.f;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + t; i < n; i += stride) {
        const int b = (int) ((mx - l[i]) * inv);
        if ((unsigned) b < (unsigned) DHS_BINS) atomicAdd(&h[b], 1);
    }
    __syncthreads();
    for (int b = t; b < DHS_BINS; b += blockDim.x) if (h[b]) atomicAdd(&hist[b], h[b]);
}
// threshold bin: the smallest bin whose cumulative count from 0 reaches k (2047 if none)
__global__ void __launch_bounds__(256) k_dh_thr_hist(const int* __restrict__ hist, int k, int* out) {
    __shared__ int sums[256];
    const int t = threadIdx.x;
    int s = 0;
    for (int j = 0; j < 8; ++j) s += hist[t * 8 + j];
    sums[t] = s;
    __syncthreads();
    if (t == 0) {
        int c = 0, bin = DHS_BINS - 1, done = 0;
        for (int q = 0; q < 256 && !done; ++q) {
            if (c + sums[q] >= k) {
                const int base = q * 8;
                for (int j = 0; j < 8; ++j) { c += hist[base + j]; if (c >= k) { bin = base + j; done = 1; break; } }
            } else c += sums[q];
        }
        *out = bin;
    }
}
// collect candidates (all rows with bin <= threshold, except the argmax already at cand[0])
__global__ void __launch_bounds__(256) k_dh_filt_grid(const float* __restrict__ l, int n, const float* mx_in, const int* thr_in,
                                                      int* cand, int* cnt, int cap) {
    const float mx = *mx_in; const int bt = *thr_in;
    const int arg = cand[0];
    const float inv = (float) DHS_BINS / 24.f;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (i == arg) continue;
        const int b = (int) ((mx - l[i]) * inv);
        if (b < 0 || b > bt) continue;
        const int p = atomicAdd(cnt, 1);
        if (p < cap) cand[p] = i;
    }
}
// argmax over the exact candidate logits (ties: lower token id) -> pred, tok, pos += 1; one block (cap <= 512)
__global__ void __launch_bounds__(1024) k_pick_cand(Scr s, const int* cand, const float* clog, const int* cnt, int cap, const int* map,
                                                   long* stat) {
    const int n = min(cnt[0], cap);
    float bv = -INFINITY; int bid = 1 << 30;
    for (int i = threadIdx.x; i < n; i += 1024) {
        const float v = clog[i]; const int id = map[cand[i]];
        if (v > bv || (v == bv && id < bid)) { bv = v; bid = id; }
    }
    __shared__ float sv[32]; __shared__ int si[32];
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bid, o);
        if (ov > bv || (ov == bv && oi < bid)) { bv = ov; bid = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bid; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 32; ++w) if (sv[w] > bv || (sv[w] == bv && si[w] < bid)) { bv = sv[w]; bid = si[w]; }
        *s.pred = bid; *s.tok = bid; *s.pos += 1; *s.rpos += 1;
        if (stat) { atomicAdd((unsigned long long*) &stat[0], (unsigned long long) n);
                    atomicAdd((unsigned long long*) &stat[1], (unsigned long long) (bid != map[cand[0]])); }
    }
}

// greedy adaptive draft confidence from the exact rescored candidate logits (top-384 of the screen):
// log probability of the selected argmax token under the candidate distribution (tail beyond the candidates is
// negligible for the chosen token probability).
__global__ void __launch_bounds__(256) k_draft_lp_cand(const float* __restrict__ clog, const int* __restrict__ cnt,
                                                      int cap, float* out) {
    const int n = min(cnt[0], cap);
    const int t = threadIdx.x, lane = t & 31, wid = t >> 5;
    float mx = -INFINITY;
    for (int i = t; i < n; i += 256) mx = fmaxf(mx, clog[i]);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    __shared__ float sh[8];
    if (lane == 0) sh[wid] = mx;
    __syncthreads();
    if (t == 0) { float m = -INFINITY; for (int w = 0; w < 8; ++w) m = fmaxf(m, sh[w]); sh[0] = m; }
    __syncthreads();
    const float bm = sh[0];
    float s = 0.f;
    for (int i = t; i < n; i += 256) s += expf(clog[i] - bm);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if (lane == 0) sh[wid] = s;
    __syncthreads();
    if (t == 0) { float ss = 0.f; for (int w = 0; w < 8; ++w) ss += sh[w]; *out = -logf(ss > 0.f ? ss : 1.f); }
}
// ---------------------------------------------------------------------------------------------- 2/3-bit screens
// Same table rows (Q6_K or Q8_0), same per-16 UE4M3 block scale, but codes at 2 or 3 bits per weight:
//   bits=2: 16 values -> 4 code bytes + 1 scale byte; codes map to int8 levels {+1,+3,-1,-3}
//   bits=3: 32 values -> 12 code bytes (8 x 12-bit groups of 4 codes) + 2 scale bytes; codes map to
//           {+1,+3,+5,+7,-1,-3,-5,-7}
// The low-bit logits only feed the top-384 screen; the candidates are rescored exactly on the source rows.
__device__ __forceinline__ unsigned lo2_code(float v, float E) {
    if (!(E > 0.f)) return 0u;
    const float t = fabsf(v) / E;
    int idx = (int) (t * 0.5f);
    if (idx > 1) idx = 1;
    return (v < 0.f ? 2u : 0u) | (unsigned) idx;
}
__device__ __forceinline__ unsigned lo3_code(float v, float E) {
    if (!(E > 0.f)) return 0u;
    const float t = fabsf(v) / E;
    int idx = (int) (t * 0.5f);
    if (idx > 3) idx = 3;
    return (v < 0.f ? 4u : 0u) | (unsigned) idx;
}
// qs: [rows][E/4] bytes (2-bit), sc: [rows][E/16] bytes (one UE4M3 per 16 values)
__global__ void __launch_bounds__(256) k_lo_quant2(WQ src, uint8_t* qs, uint8_t* sc, float* err, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = (long) blockIdx.x * 8 + warp;
    if (row >= n) return;
    uint8_t* qrow = qs + (size_t) row * (E / 4);
    unsigned short* srow = reinterpret_cast<unsigned short*>(sc + (size_t) row * (E / 16));
    float e2 = 0.f, n2 = 0.f;
#pragma unroll
    for (int it = 0; it < E / 32 / 32; ++it) {
        const int kc = lane + 32 * it;
        float w[32];
        dhl_deq32(src, row, kc, w);
        unsigned sb0, sb1;
        uint32_t h[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float am = 0.f;
            for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(w[16 * hh + j]));
            const unsigned sb = ue4m3_enc(am / 3.f);
            const float E = ue4m3_std(sb);
            (hh ? sb1 : sb0) = sb;
            uint32_t pack = 0;
            for (int j = 0; j < 16; ++j) {
                const unsigned c = lo2_code(w[16 * hh + j], E) & 3u;
                pack |= c << (2 * j);
                const float q = (c & 2u ? -1.f : 1.f) * ue4m3_std(sb) * (float) (2 * (int) (c & 1u) + 1);
                const float d = w[16 * hh + j] - q;
                e2 += d * d; n2 += w[16 * hh + j] * w[16 * hh + j];
            }
            h[hh] = pack;
        }
        // bytes 0..3 = values 0..15 (2-bit codes, 4 per byte); bytes 4..7 = values 16..31
        reinterpret_cast<uint32_t*>(qrow + kc * 8)[0] = h[0];
        reinterpret_cast<uint32_t*>(qrow + kc * 8)[1] = h[1];
        srow[kc] = (unsigned short) (sb0 | (sb1 << 8));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        e2 += __shfl_xor_sync(0xffffffffu, e2, o);
        n2 += __shfl_xor_sync(0xffffffffu, n2, o);
    }
    if (lane == 0) err[row] = sqrtf(e2 / fmaxf(n2, 1e-30f));
}
// qs: [rows][E*3/8] bytes (3-bit codes: 8 x 12-bit groups of 4 codes per 32 values), sc: [rows][E/16]
__global__ void __launch_bounds__(256) k_lo_quant3(WQ src, uint8_t* qs, uint8_t* sc, float* err, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = (long) blockIdx.x * 8 + warp;
    if (row >= n) return;
    uint8_t* qrow = qs + (size_t) row * (E * 3 / 8);
    unsigned short* srow = reinterpret_cast<unsigned short*>(sc + (size_t) row * (E / 16));
    float e2 = 0.f, n2 = 0.f;
#pragma unroll
    for (int it = 0; it < E / 32 / 32; ++it) {
        const int kc = lane + 32 * it;
        float w[32];
        dhl_deq32(src, row, kc, w);
        uint8_t cw[32];
        unsigned sb0 = 0, sb1 = 0;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float am = 0.f;
            for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(w[16 * hh + j]));
            const unsigned sb = ue4m3_enc(am / 7.f);
            const float E = ue4m3_std(sb);
            if (hh) sb1 = sb; else sb0 = sb;
            for (int j = 0; j < 16; ++j) {
                const unsigned c = lo3_code(w[16 * hh + j], E) & 7u;
                cw[16 * hh + j] = (uint8_t) c;
                const int mag = 2 * (int) (c & 3u) + 1;
                const float q = (c & 4u ? -1.f : 1.f) * E * (float) mag;
                const float d = w[16 * hh + j] - q;
                e2 += d * d; n2 += w[16 * hh + j] * w[16 * hh + j];
            }
        }
        uint32_t words[3] = {0, 0, 0};
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const unsigned grp = (unsigned) cw[4 * g] | ((unsigned) cw[4 * g + 1] << 3) |
                                 ((unsigned) cw[4 * g + 2] << 6) | ((unsigned) cw[4 * g + 3] << 9);
            const int bit = 12 * g, wi = bit >> 5, off = bit & 31;
            words[wi] |= grp << off;
            if (off + 12 > 32) words[wi + 1] |= grp >> (32 - off);
        }
        uint32_t* out = reinterpret_cast<uint32_t*>(qrow + kc * 12);
        out[0] = words[0]; out[1] = words[1]; out[2] = words[2];
        srow[kc] = (unsigned short) (sb0 | (sb1 << 8));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        e2 += __shfl_xor_sync(0xffffffffu, e2, o);
        n2 += __shfl_xor_sync(0xffffffffu, n2, o);
    }
    if (lane == 0) err[row] = sqrtf(e2 / fmaxf(n2, 1e-30f));
}
// decode helpers: byte of 4 2-bit codes -> 4 int8 levels; 12-bit group of 4 3-bit codes -> 4 int8 levels
__device__ __forceinline__ unsigned lo2_dec(unsigned b) {
    // spread 4 x 2-bit codes into 4 nibbles (2 pair-shuffles instead of 4 mask/shift pairs)
    const unsigned t = (b & 0x0Fu) | ((b & 0xF0u) << 4);
    const unsigned sel = (t & 0x0303u) | ((t & 0x0C0Cu) << 2);
    return __byte_perm(0xFDFF0301u, 0u, sel);   // bytes: +1, +3, -1, -3
}
__device__ __forceinline__ unsigned lo3_dec(unsigned grp) {
    const unsigned sel = (grp & 7u) | ((grp & 0x38u) << 1) | ((grp & 0x1C0u) << 2) | ((grp & 0xE00u) << 3);
    return __byte_perm(0x07050301u, 0xF9FBFDFFu, sel);   // bytes: +1,+3,+5,+7,-1,-3,-5,-7
}
// 2-bit draft head logits: one warp per row, each lane owns 64 contiguous weights (16 code bytes + 4 scale bytes),
// so the per-row weight stream is two coalesced warp loads: codes 512 B (uint4/lane) and scales 128 B (uint/lane).
// The activation chunks (64 B per lane, 2 q8_1 groups) are loaded once and reused across ROWS rows.
template <int ROWS>
__global__ void __launch_bounds__(HEAD_NW * 32) k_head_low2_rows(const uint8_t* __restrict__ qs, const uint8_t* __restrict__ sc,
                                                                  const int8_t* __restrict__ a, float* __restrict__ y, int nrows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int4* ap = reinterpret_cast<const int4*>(a);
    const int4 x0 = ap[4 * lane + 0], x1 = ap[4 * lane + 1], x2 = ap[4 * lane + 2], x3 = ap[4 * lane + 3];
    const half2* ads = reinterpret_cast<const half2*>(a + E);
    const float as0 = __low2float(ads[2 * lane]), as1 = __low2float(ads[2 * lane + 1]);
    const long row0 = (long) (blockIdx.x * HEAD_NW + warp) * ROWS;
#pragma unroll
    for (int rr = 0; rr < ROWS; ++rr) {
        const long row = row0 + rr;
        if (row >= nrows) break;
        const uint8_t* qrow = qs + (size_t) row * (E / 4);
        const uint8_t* srow = sc + (size_t) row * (E / 16);
        const uint4 q = mv::ldg_side(reinterpret_cast<const uint4*>(qrow) + lane);
        const unsigned ss = mv::ldg_side(reinterpret_cast<const unsigned*>(srow) + lane);
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        d0 = mv::dp4a((int) lo2_dec((unsigned) (q.x & 0xFFu)), x0.x, d0);
        d0 = mv::dp4a((int) lo2_dec((unsigned) ((q.x >> 8) & 0xFFu)), x0.y, d0);
        d0 = mv::dp4a((int) lo2_dec((unsigned) ((q.x >> 16) & 0xFFu)), x0.z, d0);
        d0 = mv::dp4a((int) lo2_dec((unsigned) (q.x >> 24)), x0.w, d0);
        d1 = mv::dp4a((int) lo2_dec((unsigned) (q.y & 0xFFu)), x1.x, d1);
        d1 = mv::dp4a((int) lo2_dec((unsigned) ((q.y >> 8) & 0xFFu)), x1.y, d1);
        d1 = mv::dp4a((int) lo2_dec((unsigned) ((q.y >> 16) & 0xFFu)), x1.z, d1);
        d1 = mv::dp4a((int) lo2_dec((unsigned) (q.y >> 24)), x1.w, d1);
        d2 = mv::dp4a((int) lo2_dec((unsigned) (q.z & 0xFFu)), x2.x, d2);
        d2 = mv::dp4a((int) lo2_dec((unsigned) ((q.z >> 8) & 0xFFu)), x2.y, d2);
        d2 = mv::dp4a((int) lo2_dec((unsigned) ((q.z >> 16) & 0xFFu)), x2.z, d2);
        d2 = mv::dp4a((int) lo2_dec((unsigned) (q.z >> 24)), x2.w, d2);
        d3 = mv::dp4a((int) lo2_dec((unsigned) (q.w & 0xFFu)), x3.x, d3);
        d3 = mv::dp4a((int) lo2_dec((unsigned) ((q.w >> 8) & 0xFFu)), x3.y, d3);
        d3 = mv::dp4a((int) lo2_dec((unsigned) ((q.w >> 16) & 0xFFu)), x3.z, d3);
        d3 = mv::dp4a((int) lo2_dec((unsigned) (q.w >> 24)), x3.w, d3);
        float acc = as0 * (ue4m3_std(ss & 0xFFu) * (float) d0 + ue4m3_std((ss >> 8) & 0xFFu) * (float) d1)
                  + as1 * (ue4m3_std((ss >> 16) & 0xFFu) * (float) d2 + ue4m3_std(ss >> 24) * (float) d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) y[row] = acc;
    }
}

// low-bit draft head logits: one warp per row, lanes take 2 chunks of 32 weights (like k_head_r<FNV4>)
template <int BITS>
__global__ void __launch_bounds__(HEAD_NW * 32) k_head_low_r(const uint8_t* __restrict__ qs, const uint8_t* __restrict__ sc,
                                                             const int8_t* __restrict__ a, float* __restrict__ y, int nrows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = (long) blockIdx.x * HEAD_NW + warp;
    if (row >= nrows) return;
    constexpr int CPR = E / 32;
    const uint8_t* qrow = qs + (size_t) row * (BITS == 2 ? E / 4 : E * 3 / 8);
    const uint8_t* srow = sc + (size_t) row * (E / 16);
    const int* ap = reinterpret_cast<const int*>(a);
    const half2* ads = reinterpret_cast<const half2*>(a + E);
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < CPR / 32; ++it) {
        const int kc = lane + 32 * it;
        const int4* xp = reinterpret_cast<const int4*>(ap + kc * 8);
        const int4 xa = xp[0], xb = xp[1];
        const int x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        int d0 = 0, d1 = 0;
        if constexpr (BITS == 2) {
            const uint2 q = mv::ldg_side(reinterpret_cast<const uint2*>(qrow + kc * 8));
            d0 = mv::dp4a((int) lo2_dec((unsigned) (q.x & 0xFFu)), x[0], d0);
            d0 = mv::dp4a((int) lo2_dec((unsigned) ((q.x >> 8) & 0xFFu)), x[1], d0);
            d0 = mv::dp4a((int) lo2_dec((unsigned) ((q.x >> 16) & 0xFFu)), x[2], d0);
            d0 = mv::dp4a((int) lo2_dec((unsigned) (q.x >> 24)), x[3], d0);
            d1 = mv::dp4a((int) lo2_dec((unsigned) (q.y & 0xFFu)), x[4], d1);
            d1 = mv::dp4a((int) lo2_dec((unsigned) ((q.y >> 8) & 0xFFu)), x[5], d1);
            d1 = mv::dp4a((int) lo2_dec((unsigned) ((q.y >> 16) & 0xFFu)), x[6], d1);
            d1 = mv::dp4a((int) lo2_dec((unsigned) (q.y >> 24)), x[7], d1);
        } else {
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(qrow + kc * 12);
            const uint32_t w0 = mv::ldg_side(wp), w1 = mv::ldg_side(wp + 1), w2 = mv::ldg_side(wp + 2);
            const uint32_t g0 = w0 & 0xFFFu, g1 = (w0 >> 12) & 0xFFFu;
            const uint32_t g2 = ((w0 >> 24) | (w1 << 8)) & 0xFFFu, g3 = (w1 >> 4) & 0xFFFu;
            const uint32_t g4 = (w1 >> 16) & 0xFFFu, g5 = ((w1 >> 28) | (w2 << 4)) & 0xFFFu;
            const uint32_t g6 = (w2 >> 8) & 0xFFFu, g7 = (w2 >> 20) & 0xFFFu;
            d0 = mv::dp4a((int) lo3_dec(g0), x[0], d0); d0 = mv::dp4a((int) lo3_dec(g1), x[1], d0);
            d0 = mv::dp4a((int) lo3_dec(g2), x[2], d0); d0 = mv::dp4a((int) lo3_dec(g3), x[3], d0);
            d1 = mv::dp4a((int) lo3_dec(g4), x[4], d1); d1 = mv::dp4a((int) lo3_dec(g5), x[5], d1);
            d1 = mv::dp4a((int) lo3_dec(g6), x[6], d1); d1 = mv::dp4a((int) lo3_dec(g7), x[7], d1);
        }
        const unsigned short s = mv::ldg_side(reinterpret_cast<const unsigned short*>(srow) + kc);
        const float as = __low2float(ads[kc]);
        acc += as * (ue4m3_std(s & 0xFFu) * (float) d0 + ue4m3_std(s >> 8) * (float) d1);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

}  // namespace dec
