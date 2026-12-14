// q4_tc_verify.cuh — tensor-core batched expert stages for R-row verify windows (R > 1).
//
// Prototype path behind --tc-verify (env Q4_TC_VERIFY=1). Each layer:
//   k_group (pf, T = R) groups the R * TOPK (row, slot) pairs by union expert; perm/pidx are the
//   deterministic pair <-> compact position maps. The packed q8_1 activations are widened to f16, then:
//   - routed gate/up + shared gate/up: pfg grouped/dense dual GEMMs (one weight read per expert,
//     all rows routed to it as columns, m18n8k16 f16 tensor cores), SwiGLU f32 epilogue -> f32 rows;
//   - q8_1 quantize of the f32 SwiGLU rows (same q8_group), widen to f16;
//   - routed/shared down: pfg grouped/dense GEMMs -> f32 rows per (row, slot);
//   - combine: weighted slot sum in slot order + the decode combine_rows, same grid as k_ffn_dn.
// Arithmetic differs from the int8 dp4a decode path (f16 weight/activation rounding + MMA accumulation
// order), so the default decode path stays the bit-identical row-wise kernels.
#pragma once

namespace tc {

template <int R>
__global__ void k_map_rows_slots(const int* __restrict__ pidx, int* __restrict__ rowf, int* __restrict__ slotf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = R * TOPK;
    if (i < n) {
        const int pos = pidx[i];
        rowf[pos] = i / TOPK;
        slotf[pos] = i % TOPK;
    }
    if (i < R) {
        const int pos = R * TOPK + i;
        rowf[pos] = i;
        slotf[pos] = TOPK;
    }
}

// q8_1 rows [nrows][K] with byte stride stride -> f16 rows [nrows][K]
template <int K>
__global__ void k_deq_rows(const int8_t* __restrict__ src, int stride, int nrows, half* __restrict__ dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrows * K) return;
    const int r = idx / K, k = idx % K, g = k >> 5;
    const int8_t* s = src + (size_t) r * stride;
    const float d = __low2float(reinterpret_cast<const half2*>(s + K)[g]);
    dst[idx] = __float2half_rn((float) s[k] * d);
}

// q8_1 [R][NSLOT][K] (row stride S_ACTD, slot stride ACT_D) -> f16 flat [nflat][K]
template <int K>
__global__ void k_deq_flat(const int8_t* __restrict__ actD, const int* __restrict__ rowf, const int* __restrict__ slotf,
                           int nflat, half* __restrict__ dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nflat * K) return;
    const int flat = idx / K, k = idx % K, g = k >> 5;
    const int8_t* s = actD + (size_t) rowf[flat] * S_ACTD + slotf[flat] * ACT_D;
    const float d = __low2float(reinterpret_cast<const half2*>(s + K)[g]);
    dst[idx] = __float2half_rn((float) s[k] * d);
}

// f32 rows [nflat][K] -> q8_1 rows (row/slot from maps), one warp per 32-value group (same q8_group)
template <int K>
__global__ void k_quant_flat(const float* __restrict__ Y, const int* __restrict__ rowf, const int* __restrict__ slotf,
                             int nflat, int8_t* __restrict__ actD) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * (blockDim.x >> 5) + warp;
    constexpr int NG = K / 32;
    if (g >= nflat * NG) return;
    const int flat = g / NG, grp = g % NG;
    const float v = Y[(size_t) flat * K + grp * 32 + lane];
    int8_t* dst = actD + (size_t) rowf[flat] * S_ACTD + slotf[flat] * ACT_D;
    q8_group(dst, K, grp, v);
}

// weighted sum of the R rows' NSLOT down outputs (slot order as k_ffn_dn) + combine_rows
template <int R>
__global__ void __launch_bounds__(256) k_combine(const float* __restrict__ Y, const int* __restrict__ pidx,
                                                 const float* __restrict__ wts, const float* __restrict__ inj,
                                                 float* __restrict__ m, float* __restrict__ X, float* parts) {
    constexpr int NW = 8, RPW = 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float v = 0.f;
        if (lane < RPW) {
            const int row = row0 + lane;
            const float* wr = wts + (size_t) r * S_WTS;
            float acc = 0.f;
#pragma unroll
            for (int sl = 0; sl < TOPK; ++sl) {
                const int pos = pidx[r * TOPK + sl];
                acc += wr[sl] * Y[(size_t) pos * E + row];
            }
            acc += wr[TOPK] * Y[(size_t) (R * TOPK + r) * E + row];
            v = acc;
        }
        combine_rows<NW, RPW>(v, row0, m + (size_t) r * E, X + (size_t) r * S_X, inj + (size_t) r * S_LO,
                              parts + (size_t) r * S_PARTS);
    }
}

}  // namespace tc
