// Prior of the gate's confidence calibration with the DFlash2 drafter (spec.cuh, Spec::cal_prior; the DSpark prior
// is spec_calib.h): {observations, accepted} per confidence bin [i/10, (i+1)/10), greedy then sampled drafts.
// PROVISIONAL (being measured).
#pragma once
static const double kCalPriorDf2[2][10][2] = {
    {{1, 0}, {8, 1}, {44, 2}, {77, 13}, {84, 13}, {133, 42}, {108, 32}, {90, 38}, {151, 75}, {938, 798}},
    {{129, 22}, {64, 11}, {52, 14}, {68, 26}, {51, 16}, {54, 23}, {49, 19}, {94, 51}, {147, 80}, {881, 774}},
};
