// Gate cost tables (spec.cuh, CostModel), ms at the depths CM_DEPTH = 0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
// 65536, 131072 (linear in between and, from the last two columns, beyond):
// {file, plain step, draft graph + 1-position injection, {{0}, verify R = 1, ..., verify R = 8}}.
// Made by `orinfer M scal --text tokens.i32 --fill 32768` under gpu-run bench (MAXN + jetson_clocks); no include guard on
// purpose (included inside the kCostTables initializer). The first entry is the fallback shape for files without a table.
// 2026-11-26 (branch deep: shared-read verify attention k_vr_attn_x, tensor-core drafter attention k_ds_fa), real-text
// tokens (orinfer-ref/s3), verify = mean over 6 token windows of the best of 5, monotone in depth. Columns up to 32768
// after a real prefill; 65536 and 131072 by Spec::fill_depth (a 32768-position prefill replicated: same bytes read; the
// 131072 column from a separate run, `tools/scal_deep.sh` with DEPTHS=131072).
// Branch core (merge of develop and deep, 2026-11-27): verify R = 5..8 re-measured, because the merged binary runs
// develop's row-loop expert kernels for calls of >= 5 rows (ink_verify_wide.cuh) with deep's attention; columns 0 ... 65536
// by `tools/scal_deep.sh` (DFlash2 attached; logs /data/orinfer-core-ref/scal_*), 131072 = deep's 131072 value plus
// the mean change at 16384 / 32768 / 65536 (the expert kernels do not depend on depth; inferred, not measured). The other
// rows (plain, draft, verify 1..4: kernels the merge did not change) are deep's; the merged binary reproduces them
// within 0.8 % (plain) and 0.7 % (verify 1..4) at every column up to 65536. The row-loop kernels are faster than the
// register-tile ones on UD (-5 ms per 5-row call) but slower on AD (+3 to +7 ms for 5..8 rows).
    {"Inkling-2-Mini-UD-IQ4_XS.gguf",
     {26.41, 26.79, 27.13, 27.80, 27.99, 28.40, 29.20, 30.80, 33.96, 40.23, 52.78},
     {4.35, 4.41, 4.47, 4.57, 4.64, 4.77, 5.08, 5.63, 6.15, 7.08, 8.86},
     {{0},
      {27.34, 27.94, 28.42, 29.43, 29.71, 30.31, 31.52, 33.90, 38.56, 47.96, 66.90},
      {35.98, 35.98, 35.98, 37.16, 37.16, 37.87, 39.50, 40.47, 45.94, 52.54, 67.55},
      {44.55, 44.55, 44.56, 47.34, 47.34, 48.04, 49.08, 51.96, 58.60, 67.19, 88.38},
      {51.42, 52.10, 52.10, 55.95, 56.30, 57.05, 58.13, 62.10, 70.25, 82.66, 111.01},
      {70.65, 71.39, 71.95, 76.75, 78.00, 78.58, 80.22, 85.71, 96.38, 113.92, 151.67},
      {80.06, 81.16, 82.78, 87.88, 89.00, 89.96, 91.89, 97.97, 110.18, 130.42, 173.76},
      {90.30, 92.24, 93.97, 100.27, 100.87, 101.88, 104.74, 110.92, 124.51, 147.86, 197.10},
      {99.35, 102.24, 103.94, 111.29, 111.55, 112.76, 115.93, 123.20, 137.97, 164.54, 219.61}}},
    {"Inkling-2-Mini-AD-Q4_K.gguf",
     {27.34, 27.72, 28.04, 28.76, 28.94, 29.32, 30.13, 31.68, 34.89, 41.15, 53.63},
     {4.37, 4.44, 4.50, 4.59, 4.66, 4.81, 5.09, 5.67, 6.18, 7.06, 8.62},
     {{0},
      {27.86, 28.46, 28.92, 29.92, 30.22, 30.80, 32.03, 34.38, 39.06, 48.43, 67.38},
      {37.54, 37.54, 37.54, 38.77, 38.77, 39.53, 41.17, 42.19, 47.57, 54.33, 69.87},
      {45.64, 45.64, 45.64, 48.41, 48.41, 49.15, 50.26, 53.30, 60.02, 68.73, 90.59},
      {52.71, 53.35, 53.35, 57.18, 57.49, 58.19, 59.32, 63.54, 71.69, 84.11, 112.64},
      {76.59, 77.13, 77.37, 82.76, 83.95, 83.95, 85.32, 91.19, 102.27, 118.96, 157.56},
      {86.26, 87.46, 88.81, 94.36, 95.27, 95.58, 97.64, 103.80, 116.54, 135.74, 180.09},
      {96.25, 98.35, 99.91, 106.61, 107.21, 107.26, 110.65, 116.49, 130.79, 152.83, 203.21},
      {105.79, 109.03, 110.42, 118.67, 118.67, 118.67, 122.35, 129.15, 144.72, 170.04, 226.14}}},
