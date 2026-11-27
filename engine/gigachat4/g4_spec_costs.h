// g4_spec_costs.h — cost tables of the speculation gate (ms at depths 0 / 2,048 / 8,192 / 32,768), one per weights
// file. Provisional values (estimates from bytes and single measurements) until the vbench tables replace them.
#pragma once
static const CostModel kCost4 = {
    "GigaChat4-37B-A4B-Q4_K_M (provisional)",
    {16.05, 16.6, 17.5, 19.5},     // plain step
    {1.64, 1.75, 2.0, 2.6},        // draft step (MTP with head)
    {{0}, {16.4, 17.0, 17.9, 20.0}, {20.4, 21.1, 22.2, 24.8}, {24.4, 25.2, 26.6, 29.6}, {27.8, 28.7, 30.3, 33.7},
     {31.0, 32.0, 33.8, 37.6}, {34.0, 35.1, 37.0, 41.2}, {37.0, 38.2, 40.3, 44.8}, {40.0, 41.3, 43.5, 48.4}},
};
static const CostModel kCost8 = {
    "GigaChat4-37B-A4B-FP8-native (provisional)",
    {27.5, 28.2, 29.3, 32.0},
    {3.3, 3.4, 3.7, 4.3},
    {{0}, {28.0, 28.7, 29.8, 32.5}, {34.4, 35.3, 36.6, 40.0}, {41.3, 42.3, 44.0, 48.0}, {46.8, 47.9, 49.8, 54.4},
     {52.0, 53.3, 55.4, 60.4}, {57.0, 58.4, 60.7, 66.2}, {62.0, 63.5, 66.0, 72.0}, {67.0, 68.6, 71.3, 77.8}},
};
inline const CostModel* cost_model_for(bool fx) { return fx ? &kCost8 : &kCost4; }
