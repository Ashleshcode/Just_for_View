# Stage 1 — Seed-null and two-control reference sensitivity

## Scope
- Observed: patient-equal metrics from frozen Protocol A validation tables (n=24).
- Calculated: paired deltas and 10,000 centre-stratified patient-level bootstrap CIs (seed 42).
- Seed-null caveat: M0-202−M0-101 is the **observed difference between two realised control runs**, not a reliable multi-seed variance estimate.
- Two-control mean: descriptive sensitivity only; **does not replace frozen G5 reference M0-101**.
- `common_cond_mae` is prediction-conditioned / selection-sensitive.

## Key paired mean deltas (patient-equal; candidate − control)

| Endpoint | Seed-null M0-202−M0-101 | A−M0-101 | B−M0-101 |
|----------|-------------------------|----------|----------|
| mae_hu | 2.116 [0.4186, 3.761] | 5.895 [4.096, 7.487] | 0.6311 [0.08852, 1.175] |
| soft_mae_hu | -2.451 [-3.939, -0.9719] | 4.102 [2.208, 5.871] | 3.584 [3.276, 3.892] |
| air_mae_hu | 8.546 [5.697, 11.85] | 12.34 [7.134, 17.23] | 1.038 [-0.5891, 2.81] |
| bone_mae_hu | 15.06 [10.72, 19.36] | -0.3835 [-5.141, 4.498] | -17.7 [-19.79, -15.7] |
| dense_bone_mae_hu | 31.19 [24.04, 38.15] | 9.958 [2.708, 16.79] | -27.81 [-31.51, -24.42] |
| bone_precision | 0.02283 [0.01879, 0.02681] | -0.02425 [-0.02949, -0.01882] | -0.033 [-0.03649, -0.02944] |
| bone_recall | -0.0352 [-0.03994, -0.03031] | 0.03852 [0.02761, 0.04922] | 0.05085 [0.04549, 0.05638] |
| bone_dice | -0.01191 [-0.01533, -0.008368] | 0.01059 [0.00583, 0.01548] | 0.01129 [0.008011, 0.01466] |
| auprc | -0.00235 [-0.005943, 0.001146] | 0.008226 [0.002429, 0.01394] | 0.004524 [0.001007, 0.007315] |
| fp_bone_frac | -0.003867 [-0.004629, -0.003105] | 0.004962 [0.003812, 0.006184] | 0.007706 [0.006752, 0.00884] |
| common_cond_mae | NA | NA | NA |

CI = 95% percentile bootstrap (10k, seed 42, centre-stratified).

## Cross-check note vs independent review
The independent review used approximate arithmetic. Exact values here are recomputed from local CSVs.
Any discrepancy vs the review table is expected when the review rounded intermediate patient means.

