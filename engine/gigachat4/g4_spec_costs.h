// g4_spec_costs.h — cost tables of the speculation gate (ms at depths 0 / 2,048 / 8,192 / 32,768), one per weights
// file. Measured with `g4 vbench --depths 60,2048,8192,30000 --rmax 5` (one load per file, exclusive, MAXN + clocks;
// logs /data/orinfer-g4s-out/s1/vd_q4.log, vd_f8.log; the 30,000 column stands for 32,768). FP8: screened head
// (K = 1), the serving default. Widths 6-8: the depth-60 measurement (vb_q4.log, vbh1.log) plus the depth growth of
// width 5. The gate only compares these numbers with each other: they never come from the wall clock of a request.
#pragma once
static const CostModel kCost4 = {
    "GigaChat4-37B-A4B-Q4_K_M",
    {16.08, 16.35, 16.49, 16.83},  // plain step
    {1.65, 1.67, 1.70, 1.75},      // draft step (MTP with head)
    {{0}, {17.08, 17.33, 17.49, 17.81}, {24.13, 24.97, 24.92, 25.81}, {31.72, 32.45, 32.80, 33.49}, {38.04, 39.04, 39.79, 40.71},
     {46.83, 48.04, 49.35, 50.28}, {54.38, 55.6, 56.9, 57.8}, {63.01, 64.2, 65.5, 66.5}, {69.90, 71.1, 72.4, 73.4}},
};
static const CostModel kCost8 = {
    "GigaChat4-37B-A4B-FP8-native",
    {25.84, 26.14, 26.29, 26.61},
    {3.33, 3.35, 3.38, 3.43},
    {{0}, {25.77, 26.05, 26.20, 26.52}, {31.58, 32.50, 32.36, 33.35}, {40.17, 40.43, 41.49, 41.62}, {45.52, 46.30, 48.04, 48.08},
     {68.21, 69.27, 71.13, 71.42}, {75.58, 76.6, 78.5, 78.8}, {84.47, 85.5, 87.4, 87.7}, {88.85, 89.9, 91.8, 92.1}},
};
inline const CostModel* cost_model_for(bool fx) { return fx ? &kCost8 : &kCost4; }
