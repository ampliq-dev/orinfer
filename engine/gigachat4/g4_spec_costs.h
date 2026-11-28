// g4_spec_costs.h — cost tables of the speculation gate (ms at depths 0 / 2,048 / 8,192 / 32,768 / 262,144), one per
// weights file. 0-32k: `g4 vbench --depths 60,2048,8192,30000 --rmax 5` (2026-11-27, logs vd_q4.log / vd_f8.log);
// 262,144: `g4 vbench --tokens <256k speed prompt> --depths 262144 --rmax 4 --mtp` with a REAL 262k prefill
// (costs/{q4,f8}.real256.log) — fast depth is not usable for this file: with uninitialised index keys the sparse-MLA
// selection prunes and the plain step reads 31.5 ms instead of the server's 55.9 (FP8) / 20.1 (4-bit, where it does
// match). Rows 5-8 at 262k are the 32,768 values scaled like R=4 (the gate stops at kmax = 3 -> R <= 4).
// Draft: the per-draft cost inside the loop (MTP with the head), verify widths >= 2 include the host time per round.
// FP8: screened head (K = 1), the serving default. The gate only compares these numbers with each other.
#pragma once
static const CostModel kCost4 = {
    "GigaChat4-37B-A4B-Q4_K_M",
    {16.08, 16.35, 16.49, 16.83, 20.05},   // plain step
    {1.92, 1.94, 1.97, 2.02, 2.22},        // draft (MTP with head + catch-up rows), in the loop
    {{0}, {17.68, 17.93, 18.09, 18.41, 21.09}, {24.73, 25.57, 25.52, 26.41, 33.18}, {32.32, 33.05, 33.40, 34.09, 43.51},
     {38.64, 39.64, 40.39, 41.31, 54.13}, {47.43, 48.64, 49.95, 50.88, 62.13}, {54.98, 56.20, 57.50, 58.40, 72.03},
     {63.61, 64.80, 66.10, 67.10, 83.32}, {70.50, 71.70, 73.00, 74.00, 92.36}},
    0.13, 0.20,   // sampling at T > 0: one row / the verify rows of a round (gstest, GPU candidate step + host draw)
    0.0071,       // one-time MTP window fill: ms per prompt position (measured 14.7 / 55.9 / 235.1 ms at 1.5k / 7.4k / 33k)
};
static const CostModel kCost8 = {
    "GigaChat4-37B-A4B-FP8-native",
    {25.84, 26.14, 26.29, 26.61, 31.47},
    {3.75, 3.77, 3.80, 3.85, 3.90},
    {{0}, {26.47, 26.75, 26.90, 27.22, 31.41}, {32.28, 33.20, 33.06, 34.05, 42.21}, {40.87, 41.13, 42.19, 42.32, 54.01},
     {46.22, 47.00, 48.74, 48.78, 63.59}, {68.91, 69.97, 71.83, 72.12, 89.90}, {76.28, 77.30, 79.20, 79.50, 99.51},
     {85.17, 86.20, 88.10, 88.40, 111.08}, {89.55, 90.60, 92.50, 92.80, 116.79}},
    0.13, 0.20,   // sampling at T > 0: one row / the verify rows of a round (gstest, GPU candidate step + host draw)
    0.0045,       // one-time MTP window fill: ms per prompt position (30k: 0.13 s, the bundle's catch-up figure)
};
inline const CostModel* cost_model_for(bool fx) { return fx ? &kCost8 : &kCost4; }
