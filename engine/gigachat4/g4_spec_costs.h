// g4_spec_costs.h — cost tables of the speculation gate (ms at depths 0 / 2,048 / 8,192 / 32,768), one per weights
// file. Measured with `g4 vbench --depths 60,2048,8192,30000 --rmax 5` (one load per file, exclusive, MAXN + clocks;
// logs /data/orinfer-g4s-out/s1/vd_q4.log, vd_f8.log; the 30,000 column stands for 32,768). FP8: screened head
// (K = 1), the serving default. Widths 6-8: the depth-60 measurement (vb_q4.log, vbh1.log) plus the depth growth of
// width 5. Draft: the per-draft cost inside the loop (sgen: MTP catch-up rows included), verify widths >= 2 include
// the host time per round (0.6 ms 4-bit, 0.7 ms FP8: wall time of a request minus its device time). The gate only compares these numbers with each other: they never come from the wall clock of a request.
#pragma once
static const CostModel kCost4 = {
    "GigaChat4-37B-A4B-Q4_K_M",
    {16.08, 16.35, 16.49, 16.83},  // plain step
    {1.92, 1.94, 1.97, 2.02},      // draft (MTP with head + catch-up rows), in the loop
    {{0}, {17.68, 17.93, 18.09, 18.41}, {24.73, 25.57, 25.52, 26.41}, {32.32, 33.05, 33.40, 34.09}, {38.64, 39.64, 40.39, 41.31},
     {47.43, 48.64, 49.95, 50.88}, {54.98, 56.20, 57.50, 58.40}, {63.61, 64.80, 66.10, 67.10}, {70.50, 71.70, 73.00, 74.00}},
    0.13, 0.20,   // sampling at T > 0: one row / the verify rows of a round (gstest, GPU candidate step + host draw)
};
static const CostModel kCost8 = {
    "GigaChat4-37B-A4B-FP8-native",
    {25.84, 26.14, 26.29, 26.61},
    {3.75, 3.77, 3.80, 3.85},
    {{0}, {26.47, 26.75, 26.90, 27.22}, {32.28, 33.20, 33.06, 34.05}, {40.87, 41.13, 42.19, 42.32}, {46.22, 47.00, 48.74, 48.78},
     {68.91, 69.97, 71.83, 72.12}, {76.28, 77.30, 79.20, 79.50}, {85.17, 86.20, 88.10, 88.40}, {89.55, 90.60, 92.50, 92.80}},
    0.13, 0.20,   // sampling at T > 0: one row / the verify rows of a round (gstest, GPU candidate step + host draw)
};
inline const CostModel* cost_model_for(bool fx) { return fx ? &kCost8 : &kCost4; }
