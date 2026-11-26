// Prior of the lookup drafting calibration (spec.cuh, Spec::lcal_prior): {observations, accepted} per match-length bin
// (lookup.h LK_BIN: [0,3) [3,4) [4,5) [5,7) [7,10) [10,15) [15,25) [25,50) [50,100) [100,..)), per table:
//   M: every lookup draft; A / D: rounds with a DSpark draft that agrees with the lookup draft up to that position / not.
// [greedy, sampled][M, A, D]. Greedy: `python3 tools/spec_sim.py LOGDIR --glob '*heldout*.slog' --lstats` on
// `orinfer UD slog` logs of the held-out task prompts (tools/spec_tasks/heldout_*.txt; disjoint from the eval prompts),
// 2026-11-26. Sampled (T = 1): see STATUS.md, "Lookup drafting".
#pragma once
static const double kLookupPrior0[3] = {0.5, 0.9, 0.2};   // acceptance of a bin without data (4 pseudo-observations)
static const double kLookupPrior[2][3][10][2] = {
    {{{0, 0}, {175, 85}, {199, 121}, {397, 277}, {528, 423}, {719, 642}, {728, 671}, {560, 539}, {1309, 1295}, {0, 0}},
     {{0, 0}, {90, 85}, {113, 113}, {252, 249}, {356, 355}, {617, 607}, {617, 617}, {425, 425}, {1096, 1094}, {0, 0}},
     {{0, 0}, {85, 0}, {86, 8}, {145, 28}, {172, 68}, {102, 35}, {111, 54}, {135, 114}, {213, 201}, {0, 0}}},
    {{{0, 0}, {175, 85}, {199, 121}, {397, 277}, {528, 423}, {719, 642}, {728, 671}, {560, 539}, {1309, 1295}, {0, 0}},
     {{0, 0}, {90, 85}, {113, 113}, {252, 249}, {356, 355}, {617, 607}, {617, 617}, {425, 425}, {1096, 1094}, {0, 0}},
     {{0, 0}, {85, 0}, {86, 8}, {145, 28}, {172, 68}, {102, 35}, {111, 54}, {135, 114}, {213, 201}, {0, 0}}},
};
