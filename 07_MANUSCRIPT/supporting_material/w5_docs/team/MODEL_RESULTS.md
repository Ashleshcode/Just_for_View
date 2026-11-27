# Model results (verified native-volume validation)

All numbers below are copied from existing reports and metric tables. They are **not** new experiments.

**Protocol A — native-volume, patient-equal.** Infer full volumes, compute metrics inside the patient mask, average patients with equal weight, then average the cohort. This is the comparison protocol.

**Protocol B — slice-equal train/val MAE.** Mean over retained training slices during `scripts/train.py` (used only to pick `best_mae.pt`). Example: V1 **117.93 HU** @ epoch 72. **Not interchangeable** with Protocol A (~130 HU). Do not rank models by mixing A and B.

Primary decision cohort: seed-42 **validation n=24** (Centers A 14 / C 10).  
Secondary: **n=21**, excluding `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, `REDACTED_CASE_ID`. Supplementary only.

Δ = candidate − reference. For MAE/RMSE, negative Δ favours the candidate. Signed bone error = **pred HU − reference CT HU** (negative = under-dense bone). Bone mask ≈ **200 HU** inside the patient mask; dense-bone = reference CT **≥ 500 HU** ∩ mask. Tissue regions are HU thresholds on **reference CT**, not clinical segmentations.

Bootstrap: center-stratified patient resampling, **10 000** replicates, seed **42**, 95% percentile CI. CIs describe this validation cohort only.

**None of these results establishes clinical validity, dose accuracy, or external generalization.** Registration is not certified (see below).

## Frozen V1 reference (Protocol A, n=24)

Source: `outputs/reports/final_model_selection_dossier_2026-10-18.md` and `outputs/reports/a1_vs_v1_native_validation_2026-10-20.md` (V1 column reused).

| Metric | Frozen V1 |
|--------|----------:|
| MAE (HU) | 129.77 |
| RMSE (HU) | 239.46 |
| SSIM | 0.8899 |
| MS-SSIM | 0.9246 |
| Soft-tissue MAE (HU) | 89.35 |
| Air MAE (HU) | 175.13 |
| Bone MAE ≥200 HU | 289.35 |
| Dense-bone MAE ≥500 HU | 377.94 |
| Signed bone mean (HU) | −199.13 |
| Bone-mask Dice | 0.649 |

Slice-equal (Protocol B): 117.93 HU @ epoch 72 — listed only to identify the checkpoint.

## Completed comparators vs Pix2Pix (n=24, Protocol A)

Source: `outputs/reports/final_model_selection_dossier_2026-10-18.md` and `outputs/reports/final_model_selection_analysis_2026-10-18/master_comparison_means_n24.csv`. Rounded as in the dossier.

| Model | MAE | RMSE | SSIM | MS-SSIM | Soft | Air | Bone | Dense≥500 | Signed bone |
|-------|----:|-----:|-----:|--------:|-----:|----:|-----:|----------:|------------:|
| Pix2Pix baseline | 130.37 | 244.80 | 0.8888 | 0.9224 | 90.93 | 165.49 | 305.72 | 393.55 | −210.17 |
| Bone-weighted L1 | 135.00 | 249.82 | 0.8840 | 0.9198 | 96.28 | 175.60 | 294.15 | — | −186.59 |
| Adaptive tissue | 132.30 | 247.33 | 0.8867 | 0.9207 | 93.21 | 167.51 | 308.11 | — | −215.62 |
| Dense-aux λ=0.015 | 130.97 | 243.64 | 0.8887 | 0.9239 | 95.61 | 164.82 | **284.46** | **350.86** | −167.94 |
| **U-Net L1+SSIM V1** | **129.77** | **239.46** | **0.8899** | **0.9246** | **89.35** | 175.13 | 289.35 | 377.94 | −199.13 |

Em dash = not present in that native table (dossier). Bone-weighted / adaptive Dice in the dossier mix a bone-gap CSV path; treat those Dice values as secondary.

### V1 vs Pix2Pix uncertainty (n=24)

| Metric | Δ (V1 − Pix2Pix) | 95% CI | CI excludes 0? |
|--------|----------------:|--------|:--------------:|
| MAE | −0.60 | [−1.83, +0.61] | No |
| RMSE | −5.34 | [−7.37, −3.24] | Yes |
| Soft MAE | −1.59 | [−2.55, −0.68] | Yes |
| Air MAE | +9.64 | [+6.52, +13.04] | Yes (V1 worse) |
| Bone MAE | −16.37 | [−20.65, −12.86] | Yes |
| Dense≥500 | −15.61 | [−22.99, −9.51] | Yes |
| SSIM | +0.0011 | [+0.0002, +0.0020] | Yes |

Overall MAE gain is modest and **not** distinguishable from sampling noise on this cohort. Bone/soft gains and air regression are.

Dense-aux vs Pix2Pix (dossier): overall MAE +0.60 CI includes 0; soft +4.67 (worse); dense-bone −42.69 (better). Bone specialist, not overall winner.

## 2.5D vs frozen V1 (n=24, Protocol A)

Source: `outputs/reports/2p5d_native_validation_comparison_2026-10-19.md`. Candidate run `20261019_084803_…`, `best_mae.pt` epoch **51**. Incomplete run `20261019_082139_…` was **not** used.

| Metric | V1 | 2.5D | Δ (2.5D − V1) |
|--------|---:|-----:|--------------:|
| MAE | 129.77 | 128.19 | −1.58 |
| RMSE | 239.46 | 236.86 | −2.60 |
| SSIM | 0.8899 | 0.8903 | +0.0004 |
| MS-SSIM | 0.9246 | 0.9260 | +0.0014 |
| Soft MAE | 89.35 | 89.21 | −0.14 |
| Air MAE | 175.13 | 167.88 | −7.25 |
| Bone MAE | 289.35 | 292.13 | +2.79 |
| Dense≥500 | 377.94 | 383.96 | +6.02 |
| Signed bone | −199.13 | −211.84 | −12.71 |
| Bone-mask Dice | 0.6490 | 0.6499 | +0.0008 |

Paired 95% CI (n=24): MAE [−3.56, +0.15] includes 0; air [−13.11, −1.66] excludes 0 (2.5D better); signed bone [−20.62, −4.70] excludes 0 (more under-dense). Bone/dense CIs include 0.

Protocol B for 2.5D: slice-val **116.49 HU @ 51** — not used for promotion.

**Stance:** keep V1 as default. 2.5D is a completed mixed comparator (air/overall lean positive; bone lean negative).

### 2.5D sensitivity n=21

| Metric | V1 | 2.5D | Δ | 95% CI (Δ) |
|--------|---:|-----:|--:|------------|
| MAE | 122.69 | 120.54 | −2.14 | [−3.86, −0.64] (excludes 0) |
| Soft | 83.48 | 83.35 | −0.13 | includes 0 |
| Air | 166.34 | 156.51 | −9.83 | excludes 0 |
| Bone | 280.96 | 283.89 | +2.92 | includes 0 |
| Dense≥500 | 359.92 | 366.40 | +6.48 | includes 0 |

Primary n=24 remains the decision cohort.

## A1 vs frozen V1 (n=24, Protocol A)

Source: `outputs/reports/a1_vs_v1_native_validation_2026-10-20.md`. A1 `best_mae.pt` epoch **15**.

| Metric | V1 | A1 | Δ (A1 − V1) |
|--------|---:|---:|------------:|
| MAE | 129.77 | 129.85 | +0.07 |
| RMSE | 239.46 | 240.04 | +0.58 |
| SSIM | 0.8899 | 0.8901 | +0.0001 |
| MS-SSIM | 0.9246 | 0.9248 | +0.0002 |
| Soft MAE | 89.35 | 90.50 | +1.16 |
| Air MAE | 175.13 | 172.53 | −2.60 |
| Bone MAE | 289.35 | 288.00 | −1.35 |
| Dense≥500 | 377.94 | 370.27 | −7.68 |
| Signed bone | −199.13 | −189.50 | +9.63 |
| Bone-mask Dice | 0.6490 | 0.6515 | +0.0025 |
| Bone-mask precision | 0.6418 | 0.6430 | +0.0012 |
| Bone-mask recall | 0.6596 | 0.6633 | +0.0036 |

Paired 95% CI (n=24): MAE [−0.59, +0.74] includes 0; soft [+0.56, +1.83] excludes 0 (A1 worse); air [−4.07, −1.14] excludes 0 (A1 better); bone MAE [−2.89, +0.12] includes 0; dense [−10.00, −5.37] excludes 0 (A1 better); signed bone [+7.49, +11.74] excludes 0 (less under-dense).

Protocol B: A1 slice-val **118.34 HU @ 15** — not used for promotion.

**Stance:** retain V1. A1 is a mixed dense-bone candidate with a soft-tissue cost.

### A1 sensitivity n=21

Source: `outputs/reports/a1_vs_v1_sensitivity_n21_2026-10-20.md` (reused n=24 rows; no new inference).

| Metric | V1 | A1 | Δ | 95% CI (Δ) |
|--------|---:|---:|--:|------------|
| MAE | 122.69 | 122.50 | −0.19 | [−0.75, +0.47] includes 0 |
| Soft | 83.48 | 84.46 | +0.99 | [+0.46, +1.68] excludes 0 |
| Air | 166.34 | 163.06 | −3.28 | [−4.53, −2.06] excludes 0 |
| Bone | 280.96 | 279.63 | −1.33 | [−2.95, +0.27] includes 0 |
| Dense≥500 | 359.92 | 352.56 | −7.36 | [−9.94, −4.76] excludes 0 |
| Signed bone | −188.40 | −178.94 | +9.45 | [+7.19, +11.70] excludes 0 |

Directions match n=24. Absolute MAE drops because the excluded cases were high-error — **not** proof of better registration.

## Registration caveats (apply to every table)

From `outputs/reports/registration_qc_resolution_2026-10-15/registration_qc_resolution_report.md`:

- **CONDITIONAL GO**, not registration-certified.
- Flagged validation IDs remain in n=24: `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, `REDACTED_CASE_ID`.
- Visual edge mismatch can contaminate native HU metrics, especially bone/air interfaces and CT-derived dense-bone masks used by A1.

## How to cite these numbers

Prefer the markdown reports and CSVs in [ARTIFACTS_INDEX.md](ARTIFACTS_INDEX.md). If a later printout disagrees with those files, the files win. Do not average Protocol A with Protocol B. Do not promote 2.5D or A1 from slice-val MAE.
