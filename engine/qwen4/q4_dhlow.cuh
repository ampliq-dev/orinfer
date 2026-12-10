// q4_dhlow.cuh — low-bit draft head for the MTP step: a 4-bit side copy of the Q6_K output table, built at load
// (the model file is never touched) and read for drafting instead of the Q6_K rows.
//
// The draft head is either the output table (VOCAB rows) or its `--dh-rank` subset (dh_n rows). One draft step
// reads all of it for one argmax, so the step is memory bound on the table: NVFP4 is 0.5625 B/weight against
// Q6_K 0.82 (31 % fewer bytes). The target still verifies every drafted token, so the served output stays
// exact; only the drafted tokens change.
//   nv4   : the table as NVFP4 (4-bit E2M1 codes, one UE4M3 scale per 16 values), argmax as the Q6_K path does.
//   screen: the nv4 pass keeps every row whose low-bit logit is within `tol` of the low-bit max (the nv4 argmax
//           row is always kept), then those rows are rescored EXACTLY on the Q6_K rows — the drafted token is
//           then today's argmax at 4-bit read cost.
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
// Q6_K rows [0, n) of src (the output table, or the gathered dh table) -> NVFP4 qs [n][E/2], sc [n][E/16];
// err[row] = relative L2 error of the row
__global__ void __launch_bounds__(256) k_lo_quant(WQ src, uint8_t* qs, uint8_t* sc, float* err, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row = (long) blockIdx.x * 8 + warp;
    if (row >= n) return;
    const auto f = mv::FQ6K<E>::mk(src.p[0], src.p[1], src.p[2], src.p[3]);
    uint8_t* qrow = qs + (size_t) row * (E / 2);
    unsigned short* srow = reinterpret_cast<unsigned short*>(sc + (size_t) row * (E / 16));
    float e2 = 0.f, n2 = 0.f;
#pragma unroll
    for (int it = 0; it < E / 32 / 32; ++it) {
        const int kc = lane + 32 * it;
        typename mv::FQ6K<E>::R r;
        f.load(row, kc, r);
        float w[32];
        mv::FQ6K<E>::deq32(r, kc, w);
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
// exact Q6_K logit of candidate rows (one warp per candidate; the same tile_load/tile_dot as k_head_r)
__global__ void __launch_bounds__(256) k_head_cand(WQ q6, const int* cand, const int* cnt, int cap, float* out, const int8_t* act) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= min(cnt[0], cap)) return;
    const auto f = mv::FQ6K<E>::mk(q6.p[0], q6.p[1], q6.p[2], q6.p[3]);
    mv::Tile<mv::FQ6K<E>, 1> t;
    mv::tile_load<mv::FQ6K<E>, E, 1>(f, cand[i], t);
    float o[1];
    mv::tile_dot<mv::FQ6K<E>, E, 1>(f, t, mv::Act<E>{act}, o);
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

}  // namespace dec
