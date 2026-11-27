# Paired Protocol A — Native-FOV Patch U-Net vs Frozen V1

**Date:** 2026-11-22  
**Workspace:** `<W5>`  
**Branch / HEAD:** `experiment/native-fov-patch-unet-2026-11-21` @ `d5949474175efd084ef87a50a03f8474a4cbd31d`  
**Protocol:** Native-volume Protocol A, patient-equal means, HN Centers A+C, seed-42 validation  
**Primary cohort:** n = 24 (14 Center A, 10 Center C)  
**Δ definition:** `native_patch_candidate − frozen_V1`  
**Artifacts:** `outputs/reports/native_patch_vs_v1_protocol_a_20261122/`

For MAE / RMSE / tissue MAEs, negative Δ favours the candidate. For SSIM / MS-SSIM / PSNR and bone-overlap metrics, positive Δ favours the candidate. Signed bone error is `pred HU − reference CT HU`; negative values mean underestimation.

**Not performed:** Protocol B; n=21 sensitivity; test-set load/eval; other checkpoints; training/fine-tuning; push/commit.

---

## 1. Preflight gates

| Gate | Result |
|------|--------|
| Worktree / branch / HEAD | Pass (`d594947…`; dirty only from prior authorized training report edit — not cleaned) |
| Candidate `best_monitor.pt` SHA / epoch / score | Pass — epoch **7**, SHA `65dd34a4…d302e2`, monitor MAE 52.832465 |
| V1 `best_mae.pt` SHA / epoch | Pass — epoch **72**, SHA `7857967d…0164` |
| Cohort 24 val; A14/C10; flagged retained; no train/test leak | Pass |
| Tiled contract (256 / halo 128 / stride 128 / Hann ε=1e-3 / pad −1) | Pass |
| `tests/test_tiled_inference.py` (identity, constant, ramp/sine, small/non-divisible, halo) | Pass (6/6) |
| Synthetic evaluator geometry / tissue helpers | Pass |
| Storage (≥15 GB free; preflight OK) | Pass (~48.6 GB free at start) |
| Explicit backends | V1=`legacy_resize`; candidate=`tiled_native_patch` |

All gates passed before real validation inference.

---

## 2. Models

| | Frozen V1 | Native-patch candidate |
|--|--|--|
| Run | `…/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42` | `…/20261122_104031_unet_l1_ssim_native_patch_256_hn_seed42` |
| Checkpoint | `best_mae.pt` | `best_monitor.pt` |
| Epoch | 72 | 7 |
| SHA-256 | `7857967d…0164` | `65dd34a4…d302e2` |
| Architecture | 2D U-Net, 1 MRI → 1 sCT | same |
| Inference | **legacy whole-slice resize↔256** | **native tiled 256, halo 128, stride 128, separable Hann ε=1e-3** |
| Init / mutation | Unmodified | Unmodified (weights-only V1 warm-start during training only) |

Predictions were inferred **afresh** into this report’s isolated caches (no reuse of prior experiment predictions).

**Do not compare** the candidate’s training monitor MAE (52.832 HU on 768 catalogue patches) with V1’s Protocol A MAE (129.77 HU). Different domains.

---

## 3. V1 baseline consistency

| Quantity | Value |
|--|--|
| Established Protocol A overall MAE | **129.77 HU** |
| Recomputed here (patient-equal n=24) | **129.774498 HU** → **129.77** at two decimals |
| Gate | **PASSED** |

Interpretation of candidate−V1 differences proceeds only because this gate passed.

---

## 4. Master cohort means (n=24)

| Metric | Frozen V1 | Native-patch | Δ (cand − V1) | Paired 95% CI | CI vs 0 |
|--|--:|--:|--:|--|--|
| MAE (HU) | 129.77 | 126.08 | **−3.70** | [−7.91, +0.28] | includes 0 |
| RMSE (HU) | 239.46 | 232.98 | **−6.47** | [−12.38, −0.75] | favours cand |
| PSNR | 24.95 | 25.19 | **+0.24** | [+0.03, +0.45] | favours cand |
| SSIM | 0.8899 | 0.8908 | +0.0009 | [−0.0016, +0.0034] | includes 0 |
| MS-SSIM | 0.9246 | 0.9268 | +0.0022 | [−0.0007, +0.0053] | includes 0 |
| Soft-tissue MAE | 89.35 | 84.88 | **−4.47** | [−7.12, −2.35] | favours cand |
| Air MAE | 175.13 | 162.06 | **−13.07** | [−23.48, −1.93] | favours cand |
| Bone MAE (≥200) | 289.35 | 309.44 | **+20.10** | [+11.07, +28.59] | favours V1 |
| Dense-bone MAE (≥500) | 377.94 | 408.88 | **+30.94** | [+16.58, +44.89] | favours V1 |
| Bone signed mean | −199.13 | −245.22 | **−46.09** | [−58.52, −33.89] | more underestimation |
| Bone precision | 0.6418 | 0.7257 | +0.0839 | [+0.0723, +0.0965] | favours cand |
| Bone recall | 0.6596 | 0.5811 | −0.0786 | [−0.0963, −0.0602] | favours V1 |
| Bone Dice | 0.6490 | 0.6408 | −0.0083 | [−0.0185, +0.0018] | includes 0 |
| Bone specificity | 0.9573 | 0.9733 | +0.0160 | [+0.0139, +0.0181] | favours cand |
| Bone/non-bone voxel accuracy | 0.9270 | 0.9339 | +0.0069 | [+0.0053, +0.0085] | favours cand |

`mask_accuracy` is threshold bone/non-bone voxel accuracy inside the patient mask — **not** general CT reconstruction accuracy.

Bootstrap: patient-level, center-stratified (14 A + 10 C), **10 000** replicates, seed **42**, percentile 95% CI. Improvement fractions are **not** posterior probabilities.

---

## 5. Tissue trade-offs

- **Soft tissue and air:** clear point-estimate and CI-excluding-zero improvements for the candidate.
- **Overall MAE:** improved point estimate (−3.70 HU) but **95% CI includes zero** — not a decisive Protocol A win on the primary overall MAE alone.
- **RMSE / PSNR:** CI excludes zero in the candidate’s favour.
- **Bone and dense bone:** clear **worsening** (MAE ↑; signed error more negative → stronger under-dense bone). Bone-mask **precision↑ / recall↓** pattern is consistent with fewer predicted bone voxels and missed reference bone.
- Structural similarity shifts are negligible relative to cohort noise (CIs include 0).

---

## 6. Center-wise descriptive means

| Center | n | V1 MAE | Cand MAE | Δ MAE | V1 bone MAE | Cand bone MAE | Δ bone |
|--|--:|--:|--:|--:|--:|--:|--:|
| A | 14 | 104.08 | 100.15 | −3.92 | 244.90 | 272.80 | +27.91 |
| C | 10 | 165.75 | 162.36 | −3.39 | 351.57 | 360.74 | +9.17 |

Both centers show descriptive overall-MAE improvement of similar magnitude; bone MAE worsens in both, more strongly in Center A on this table. These are descriptive only (not separate hypothesis tests).

---

## 7. Registration-flagged patients (descriptive; still in primary n=24)

| Patient | V1 MAE | Cand MAE | Δ MAE | Δ bone MAE |
|--|--:|--:|--:|--:|
| REDACTED_CASE_ID | 153.00 | 164.01 | +11.02 | +20.98 |
| REDACTED_CASE_ID | 192.89 | 208.15 | +15.26 | +20.99 |
| REDACTED_CASE_ID | 192.29 | 183.46 | −8.83 | +36.93 |

Two of three flagged cases have **worse** overall MAE under the candidate; all three have worse bone MAE. Matching geometry does **not** prove anatomical alignment — dense-bone and bone-region errors can reflect residual MRI–CT misregistration as well as reconstruction error. No n=21 exclusion analysis was run.

---

## 8. Scientific interpretation and recommendation

**Point estimate:** native-patch epoch-7 improves overall MAE by ~3.7 HU and improves soft-tissue/air errors, with RMSE/PSNR CIs excluding zero in the candidate’s favour.

**Uncertainty:** the primary overall-MAE paired 95% CI **includes zero**. Bone and dense-bone errors **worsen** with CIs excluding zero, and signed bone bias becomes more negative (greater underestimation).

**Conclusion:** evidence is **mixed and tissue-dependent**. Soft-tissue/air gains do **not** outweigh a clear bone-fidelity regression for a default HN sCT model.  

**Retain frozen V1 as the default research baseline.** The native-patch candidate is **not** promoted as a replacement on this single Protocol A comparison. It remains a legitimate further-research branch (e.g. bone-aware losses, longer training under the frozen schedule, or bone-specific monitoring) but should not replace V1 for bone-sensitive work without addressing the underestimation trade-off.

No claim of clinical benefit, dose accuracy, treatment readiness, or external generalization is made.

---

## 9. Scope confirmations

| Item | Status |
|--|--|
| Training / fine-tune / resume | **No** |
| Test-set inference or ID load | **No** |
| n=21 sensitivity | **No** |
| Extra checkpoints (`latest.pt`, etc.) | **No** |
| Protocol B | **No** |
| Frozen science / V1 files modified | **No** |
| Push / commit | **No** |
| Auto-restart after failure | **No** (run completed exit 0) |

---

## 10. Artifact paths

Root: `<W5>\outputs\reports\native_patch_vs_v1_protocol_a_20261122\`

| Artifact | Path |
|--|--|
| This report | `REPORT.md` |
| Driver | `run_eval.py` |
| Per-patient metrics | `patient_metrics_n24.csv` |
| Paired deltas | `paired_patient_deltas_n24.csv` |
| Cohort means | `master_cohort_means_n24.csv` |
| Center means | `center_stratified_means_n24.csv` |
| Bootstrap | `bootstrap_primary_n24.json` |
| Summary JSON | `summary_metrics.json` |
| Provenance | `artifacts/provenance.json` |
| Storage | `artifacts/storage_report.json`, `artifacts/storage_preflight.json` |
| Log | `logs/evaluation.log` |
| V1 predictions | `prediction_cache/v1_legacy_resize/` |
| Candidate predictions | `prediction_cache/native_patch_tiled/` |

Wall-clock: ~13 min (V1 ~4.5 min; tiled candidate ~8.3 min). Free disk at end ≈ 46.4 GB.
