// orn_spec_costs.h — cost tables of the speculation gate (orn_spec.cuh), ms by depth 0 / 2,048 / 8,192 / 30,000.
// plain = decode step; draft = one MTP entry with the draft head (mtpbench) + the loop's catch-up share per draft;
// ver[R] = verify pass of R rows + commit (orn vbench). Measured: STATUS-spec.md "Gate cost tables".
#pragma once
static const CostModel kCostQ4 = {   // vbench / mtpbench 2026-11-27 (costs/q4.*.log); draft = entry + 0.7 ms loop share
    "4-bit (Q4_K_M)",
    {13.97, 14.58, 15.96, 20.65},
    {1.48, 1.54, 1.68, 2.14},
    {{0, 0, 0, 0},
     {14.92, 15.53, 16.91, 21.61},
     {20.75, 20.78, 23.64, 32.93},
     {26.18, 26.57, 31.00, 44.93},
     {32.82, 32.98, 38.81, 57.31}},
    0.18, 0.28,   // sampling at T > 0: one row / the verify rows of a round (gstest, GPU candidate step + host draw)
};
static const CostModel kCostF8 = {   // screened head (K = 1), vbench / mtpbench 2026-11-27 (costs/f8.*.log); draft + 0.7 ms
    "native FP8",
    {25.77, 26.36, 27.73, 32.41},
    {2.06, 2.12, 2.25, 2.73},
    {{0, 0, 0, 0},
     {26.46, 27.08, 28.42, 33.10},
     {33.07, 31.98, 34.86, 44.42},
     {37.66, 37.24, 41.48, 55.66},
     {42.71, 41.25, 46.90, 65.66}},
    0.18, 0.28,   // sampling at T > 0: one row / the verify rows of a round (gstest, GPU candidate step + host draw)
};
inline const CostModel* cost_model_for(bool fp8) { return fp8 ? &kCostF8 : &kCostQ4; }
