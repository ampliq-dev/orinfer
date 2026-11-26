// Prior of the gate's confidence calibration with the DFlash2 drafter (spec.cuh, Spec::cal_prior; the DSpark prior
// is spec_calib.h): {observations, accepted} per confidence bin [i/10, (i+1)/10), greedy then sampled (T = 1)
// drafts. Measured with
//   ORINFER_GATE_CALKEEP=1 ORINFER_GATE_CALW=0 orinfer UD seval --prompts <held-out> --modes greedy|t1 --configs 3
//     --n 384 --dump-cal --drafter2 dflash2-Inkling-2-Mini-Q8_0.gguf
// on tools/spec_tasks/heldout_*.txt (edit, quote, json, summary and four generation prompts; disjoint from the eval
// prompts), 2026-11-26 (/data/orinfer-develop-ref/calib_df2.sh). DFlash2's selector confidence is better calibrated
// than DSpark's: 0.9-1.0 -> 96 % accepted (DSpark 85 %).
#pragma once
static const double kCalPriorDf2[2][10][2] = {
    {{0, 0}, {2, 0}, {32, 6}, {60, 18}, {105, 39}, {108, 50}, {122, 68}, {107, 65}, {132, 97}, {1714, 1651}},
    {{92, 37}, {67, 29}, {50, 29}, {67, 38}, {61, 30}, {69, 46}, {62, 29}, {81, 47}, {119, 77}, {1639, 1571}},
};
