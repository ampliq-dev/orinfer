// Prior of the lookup drafting calibration (spec.cuh, Spec::lcal_prior): {observations, accepted} per match-length bin
// (lookup.h LK_BIN: [0,3) [3,4) [4,5) [5,7) [7,10) [10,15) [15,25) [25,50) [50,100) [100,..)), per table:
//   M: every lookup draft; A / D: rounds with a drafter draft that agrees with the lookup draft up to that position / not.
// [greedy, sampled (T = 1)][M, A, D]. Measured with
//   ORINFER_GATE_CALKEEP=1 ORINFER_LOOKUP_CALW=0 orinfer UD seval --prompts <held-out> --modes greedy|t1 --configs auto
//     --n 384 (or 512) --dump-cal
// on tools/spec_tasks/heldout_*.txt (disjoint from the eval prompts), 2026-11-26: A / D with the DFlash2 drafter (the
// default; /data/orinfer-develop-ref/calib_lk.sh), M = that run plus a run with the DSpark drafter
// (lookup_cal_dump.txt; M does not depend on the drafter).
#pragma once
static const double kLookupPrior0[3] = {0.5, 0.9, 0.2};   // acceptance of a bin without data (4 pseudo-observations)
static const double kLookupPrior[2][3][10][2] = {
    {{{0, 0}, {159, 84}, {157, 101}, {341, 234}, {327, 268}, {337, 301}, {308, 280}, {246, 237}, {446, 440}, {0, 0}},
     {{0, 0}, {32, 31}, {36, 35}, {73, 71}, {80, 78}, {88, 88}, {66, 66}, {33, 32}, {46, 46}, {0, 0}},
     {{0, 0}, {24, 1}, {25, 0}, {31, 2}, {12, 1}, {5, 0}, {8, 1}, {0, 0}, {1, 0}, {0, 0}}},
    {{{0, 0}, {149, 71}, {153, 99}, {308, 213}, {315, 274}, {359, 335}, {340, 298}, {213, 205}, {524, 518}, {0, 0}},
     {{0, 0}, {20, 20}, {34, 34}, {71, 70}, {72, 72}, {76, 75}, {64, 64}, {28, 28}, {27, 27}, {0, 0}},
     {{0, 0}, {25, 0}, {15, 0}, {22, 3}, {14, 1}, {6, 1}, {11, 1}, {0, 0}, {0, 0}, {0, 0}}},
};
