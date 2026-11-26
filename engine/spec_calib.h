// Prior of the gate's drafter-confidence calibration (spec.cuh, Spec::cal_prior): {observations, accepted} per
// confidence bin [i/10, (i+1)/10), greedy drafts then sampled (T = 1) drafts. Measured with
//   ORINFER_GATE_CALKEEP=1 orinfer UD seval --prompts <8 held-out prompts> --modes greedy,t1 --configs 3 --dump-cal
// on prompts disjoint from the eval set (C list reversal, hash tables, JS debounce, water cycle, SQL top-5, tea,
// bash line count, French Revolution; 2026-11-26). The drafter is overconfident: confidence 0.5-0.6 -> 31 % accepted.
#pragma once
static const double kCalPrior[2][10][2] = {
    {{1, 0}, {8, 1}, {44, 2}, {77, 13}, {84, 13}, {133, 42}, {108, 32}, {90, 38}, {151, 75}, {938, 798}},
    {{129, 22}, {64, 11}, {52, 14}, {68, 26}, {51, 16}, {54, 23}, {49, 19}, {94, 51}, {147, 80}, {881, 774}},
};
