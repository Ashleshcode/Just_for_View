# Option B Seed-Null, Bias-Shift Null, and Precision–Recall Exploratory Audit

**Report root:** `<W5>\outputs\reports\option_b_seed_null_bias_shift_pr_audit_20261126`  
**Branch/HEAD:** `experiment/native-fov-patch-unet-2026-11-21` / `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b`

## Executive summary

| Stage | Status |
|-------|--------|
| Stage 0 inventory | **PASS** |
| Stage 1 seed-null + two-control sensitivity | **COMPLETE** |
| Stage 2 bias-shift null | **BLOCKED_NO_SAVED_PREDICTIONS** |
| Stage 3 precision–recall / matched-FP | **BLOCKED_NO_SAVED_PREDICTIONS** |

**Observed:** The completed Protocol A pipeline recorded `prediction_sha256` per patient and **did not retain** native-volume prediction arrays. No prediction `.npy`/`.nii`/`.mha` files exist under the validation report. Stages 2–3 require those arrays and **must not** regenerate them via new inference (task prohibition).

**Calculated (Stage 1):** Patient-equal paired effects for seed-null (M0-202−M0-101), A−M0-101, and B−M0-101 with 10,000 centre-stratified bootstrap CIs (seed 42).

### Headline seed-null vs A/B (patient-equal paired mean Δ)

| Endpoint | Seed-null | A−M0-101 | B−M0-101 |
|----------|-----------|----------|----------|
| mae_hu | 2.116 (95% CI 0.4186 to 3.761) | 5.895 (95% CI 4.096 to 7.487) | 0.6311 (95% CI 0.08852 to 1.175) |
| soft_mae_hu | -2.451 (95% CI -3.939 to -0.9719) | 4.102 (95% CI 2.208 to 5.871) | 3.584 (95% CI 3.276 to 3.892) |
| bone_mae_hu | 15.06 (95% CI 10.72 to 19.36) | -0.3835 (95% CI -5.141 to 4.498) | -17.7 (95% CI -19.79 to -15.7) |
| bone_recall | -0.0352 (95% CI -0.03994 to -0.03031) | 0.03852 (95% CI 0.02761 to 0.04922) | 0.05085 (95% CI 0.04549 to 0.05638) |
| fp_bone_frac | -0.003867 (95% CI -0.004629 to -0.003105) | 0.004962 (95% CI 0.003812 to 0.006184) | 0.007706 (95% CI 0.006752 to 0.00884) |
| auprc | -0.00235 (95% CI -0.005943 to 0.001146) | 0.008226 (95% CI 0.002429 to 0.01394) | 0.004524 (95% CI 0.001007 to 0.007315) |

## Data sources and availability

- Validation report: `<W5>\outputs\reports\option_b_protocol_a_validation_real_20261125_223515`
- Pilot runs: `<W5>\outputs\runs\option_b_initial_pilot_overnight_20261124_233114`
- See `input_inventory.csv` and `stage0_data_availability.json`.
- Prediction volumes found: **0**
- Blocker: Protocol A pipeline hashed each prediction (prediction_sha256) and did not retain full native-volume prediction arrays. No .npy/.nii/.mha prediction volumes exist under the validation report root. Task forbids regenerating predictions via new inference.

## Methods (Stage 1)

- Aggregation: **patient-equal** means (primary). No voxel-pooled primary results.
- Contrasts: M0-202−M0-101; A-101−M0-101; B-101−M0-101.
- Bootstrap: 10000 replicates, seed 42, centre-stratified patient-level resampling of paired deltas; 95% percentile CI.
- Seed-null interpretation: observed two-run control difference only (not multi-seed σ̂).
- Two-control sensitivity: per-patient mean of M0-101 and M0-202 as descriptive reference for A/B; **not** a G5 replacement.
- `common_cond_mae`: labelled prediction-conditioned / selection-sensitive.

## Results artefacts

- `seed_null_patient_differences.csv`
- `seed_null_effects_and_bootstrap.csv`
- `two_control_reference_sensitivity.csv`
- `direction_counts_by_endpoint.csv`
- `seed_null_results.md`

## Stages 2–3 (blocked)

**Hypothesis that could not be tested here without new inference:** whether B-101's operating point is largely reproducible by a global HU shift of M0-101, and whether B retains recall advantage at matched FP.

**Observed blocker:** saved predictions absent by design of the completed evaluation pipeline.

## Interpretation (Stage 1 only)

1. **Observed/Calculated:** Compare seed-null magnitudes to A/B effects using the tables above and CSVs — where |A or B effect| is similar to |seed-null|, treat candidate claims as fragile relative to this two-run control difference.
2. **Two-control sensitivity:** See `two_control_reference_sensitivity.csv`. Descriptive only; frozen G5 still uses M0-101 alone.
3–6. **Bias-shift / matched-FP / PR:** **Not evaluated** (blocked). No claim for or against operating-point-shift hypotheses.
7. **Uncertainty:** Only two control seeds and one seed per candidate remain fundamental limits.

## Labels

- **Observed:** values from existing evaluation CSVs/JSON.
- **Calculated:** paired deltas and bootstrap CIs derived from those tables.
- **Hypothesis:** any mechanistic reading (e.g. “B is mostly a global offset”) — **not established**; Stages 2–3 blocked.

## Explicit statements

- This is **post-hoc descriptive analysis** of the same frozen validation cohort, **not** independent confirmation and **not** model selection.
- **No test-set data** were accessed.
- **No training**, checkpoint modification, or **new inference** was performed.
- G4/G5 rules and the frozen G5 decision were **not** rerun or altered.
- C-101 was **not** launched.

## Comparison to independent review

Recomputed from exact local patient tables. Do not expect digit-for-digit match to the review’s approximate arithmetic.

## Git / safety

- No staging, commit, push, reset, clean, or stash.
- Auth env vars not set.
- Frozen protocol copy: `protocol_decisions_frozen_copy.md` (unedited copy).
