// ink_verify_wide.cuh — expert kernels of the verify rows for wide calls (5..8 rows). Included after ink_verify.cuh.
//
// k_vr_gu2 / k_vr_dn keep NR accumulators per union entry (NR = the call's row template: 2, 4 or 8), so an 8-row call
// pays 8-wide register tiles and predicated dots for every expert, although most experts of the union are used by
// one or two rows (8 rows x 8 slots = 64 pairs over ~31 distinct experts per visit). These variants load the weight
// tile once and dot it with the entry's rows PR at a time, so registers and work follow the rows the expert really
// has. Row r's accumulation is the same as in k_vr_gu2 / k_vr_dn (tile_dot_rows: same chunk order, same masked adds,
// same butterfly), so the results are bit-identical (checked by `orinfer M vtest`).
#pragma once

namespace ink {
namespace vr {

template <class F, int NW, int PR>
__global__ void __launch_bounds__(NW * 32) k_vr_gu_loop(F f, const int8_t* __restrict__ actX0, float* gub0, long rs, const int* __restrict__ uexp,
                                                        const int* __restrict__ ucnt, const int* __restrict__ upair, const int* __restrict__ nu,
                                                        const float* es) {
    constexpr int RPW = 4;
    static_assert(mv::rpw_for(F::CPR) == 4, "gate_up rows are [g g u u] per warp");
    const int u = blockIdx.y;
    if (u >= *nu) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * NW + warp;
    const int ex = uexp[u], np = ucnt[u];
    const long row0 = (long) ex * 2 * FF + wg * RPW;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, E, RPW>(f, row0, t);
    const float sc = es ? es[ex] : 1.f;
    for (int p0 = 0; p0 < np; p0 += PR) {
        const int8_t* ar[PR];
#pragma unroll
        for (int p = 0; p < PR; ++p) ar[p] = actX0 + (long) (upair[u * RMAX + min(p0 + p, np - 1)] / TOPK) * rs;
        float out[RPW][PR];
        tile_dot_rows<F, E, RPW, PR>(f, t, ar, min(PR, np - p0), out);
#pragma unroll
        for (int p = 0; p < PR; ++p) {
            if (p0 + p >= np) break;
            if (lane < 2) {
                const int pr = upair[u * RMAX + p0 + p];
                const float g = sc * (lane ? out[1][p] : out[0][p]), uu = sc * (lane ? out[3][p] : out[2][p]);
                gub0[(long) (pr / TOPK) * (rs / 4) + (pr % TOPK) * FF + 2 * wg + lane] =
                    SITU_B * tanhf(g / SITU_B) / (1.f + __expf(-g)) * SITU_LB * tanhf(uu / SITU_LB);
            }
        }
    }
}

template <class F, int NW, int PR>
__global__ void __launch_bounds__(NW * 32) k_vr_dn_loop(F f, const int8_t* __restrict__ actD0, float* dn0, long rs, const int* __restrict__ uexp,
                                                        const int* __restrict__ ucnt, const int* __restrict__ upair, const int* __restrict__ nu,
                                                        const float* es) {
    constexpr int RPW = 8;
    static_assert(mv::rpw_for(F::CPR) == 8, "down: 8 rows per warp");
    const int u = blockIdx.y;
    if (u >= *nu) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * NW + warp;
    if (wg * RPW >= E) return;
    const int ex = uexp[u], np = ucnt[u];
    const long row0 = (long) ex * E + wg * RPW;
    mv::Tile<F, RPW> t;
    mv::tile_load<F, FF, RPW>(f, row0, t);
    const float sc = es ? es[ex] : 1.f;
    for (int p0 = 0; p0 < np; p0 += PR) {
        const int8_t* ar[PR];
#pragma unroll
        for (int p = 0; p < PR; ++p) {
            const int pr = upair[u * RMAX + min(p0 + p, np - 1)];
            ar[p] = actD0 + (long) (pr / TOPK) * rs + (pr % TOPK) * ACT_D;
        }
        float out[RPW][PR];
        tile_dot_rows<F, FF, RPW, PR>(f, t, ar, min(PR, np - p0), out);
#pragma unroll
        for (int p = 0; p < PR; ++p) {
            if (p0 + p >= np) break;
            const int pr = upair[u * RMAX + p0 + p];
            float* d = dn0 + (long) (pr / TOPK) * (rs / 4) + (pr % TOPK) * E + wg * RPW;
#pragma unroll
            for (int i = 0; i < RPW; ++i) if (lane == i) d[i] = sc * out[i][p];
        }
    }
}

}  // namespace vr
}  // namespace ink
