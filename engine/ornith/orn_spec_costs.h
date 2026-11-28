// orn_spec_costs.h — cost tables of the speculation gate (orn_spec.cuh), ms by depth 0 / 2,048 / 8,192 / 30,000 /
// 65,536 / 262,144. plain = decode step; draft = one MTP entry with the draft head (mtpbench) + the loop's catch-up
// share; ver[R] = verify pass of R rows + commit (orn vbench, attention v3). Measured 2026-11-28 on the new attention
// kernel: costs/*-ext.log (STATUS-spec.md "Gate cost tables"). The verify cost per depth is what decides whether
// speculation pays: beyond ~30k an extra verify row re-reads the whole KV cache, so it loses there and the gate picks
// plain steps; the MTP window keeps the catch-up out of the generation path at any depth.
#pragma once
static const CostModel kCostQ4 = {   // vbench / mtpbench 2026-11-28 (costs/q4.*-ext.log); draft = entry + 0.7 ms loop
    "4-bit (Q4_K_M)",
    {13.952, 14.321, 15.245, 18.571, 23.964, 52.557},
    {1.476, 1.513, 1.605, 1.919, 2.445, 5.312},
    {{0, 0, 0, 0, 0, 0},
     {14.894, 15.285, 16.216, 19.528, 24.943, 53.543},
     {20.714, 20.241, 22.135, 28.776, 39.470, 96.670},
     {26.056, 25.718, 28.744, 38.659, 54.613, 140.379},
     {32.650, 31.906, 35.837, 48.955, 70.297, 184.480}},
    0.18, 0.28,   // sampling at T > 0: one row / the verify rows of a round (gstest, GPU candidate step + host draw)
};
static const CostModel kCostF8 = {   // screened head (K = 1), vbench / mtpbench 2026-11-28 (costs/f8.*-ext.log); draft + 0.7
    "native FP8",
    {25.726, 26.041, 26.925, 30.367, 36.157, 66.865},
    {2.055, 2.087, 2.187, 2.506, 3.036, 5.916},
    {{0, 0, 0, 0, 0, 0},
     {26.508, 26.792, 27.663, 31.139, 36.919, 67.587},
     {33.026, 31.410, 33.329, 40.486, 52.024, 113.245},
     {37.604, 36.408, 39.202, 49.759, 67.080, 158.784},
     {42.645, 40.126, 43.781, 57.786, 80.929, 203.347}},
    0.18, 0.28,   // sampling at T > 0: one row / the verify rows of a round (gstest, GPU candidate step + host draw)
};
inline const CostModel* cost_model_for(bool fp8) { return fp8 ? &kCostF8 : &kCostQ4; }
