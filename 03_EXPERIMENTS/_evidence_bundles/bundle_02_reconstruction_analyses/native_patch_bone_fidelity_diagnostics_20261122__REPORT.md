# Bone-Fidelity Diagnostic Audit — Native-Patch U-Net vs Frozen V1

**Date:** 2026-11-22  
**Workspace:** `<W5>`  
**HEAD:** `d5949474175efd084ef87a50a03f8474a4cbd31d` (`experiment/native-fov-patch-unet-2026-11-21`)  
**Source evaluation:** `outputs/reports/native_patch_vs_v1_protocol_a_20261122/`  
**This directory:** `outputs/reports/native_patch_bone_fidelity_diagnostics_20261122/`  
**Mode:** Read-only diagnostics on existing Protocol A prediction caches — **no new inference**

Δ = native_patch − V1. Protocol A authoritative deltas are **not** revised here.

| Protocol A (authoritative) | Δ |
|--|--:|
| Overall MAE | −3.70 HU (CI includes 0) |
| RMSE | −6.47 HU |
| Soft / air MAE | −4.47 / −13.07 HU |
| Bone / dense-bone MAE | **+20.10 / +30.94 HU** |
| Signed bone error | **−46.09 HU** (more under-dense) |
| Bone precision / recall | ↑ / ↓ |

---

## 1. Input integrity

| Check | Result |
|--|--|
| 24 val IDs; A14 / C10; flagged `REDACTED_CASE_ID/066/039` retained | Pass |
| V1 SHA `7857967d…0164`; candidate SHA `65dd34a4…d302e2` | Pass (provenance) |
| Caches 24/24; backends `legacy_resize` vs `tiled_native_patch` | Pass |
| Matched pred/GT/mask shapes; identical GT & mask across caches | Pass |
| Finite HU; no extra / test IDs | Pass |
| `artifacts/input_integrity.json` | **ok: true** |

No predictions were regenerated. Git dirty state (prior training report + Protocol A report tree) preserved.

---

## 2. Established measurements (patient-equal n=24)

Diagnostic recomputation of bone MAE / signed error / dense MAE **matches** Protocol A cohort means (289.35 → 309.44; signed −199.13 → −245.22; dense 377.94 → 408.88).

### A. High-HU dynamic-range compression — **yes, measurable**

Patient-equal calibration by fixed reference-HU bins (`bone_hu_bins_patient_equal.csv`):

| Ref bin (HU) | V1 mean pred | Cand mean pred | Cand−V1 pred | Cand−V1 MAE |
|--|--:|--:|--:|--:|
| [200, 300) | 218.8 | 171.5 | **−47.3** | +0.2 |
| [300, 500) | 290.5 | 238.1 | **−52.4** | +15.8 |
| [500, 750) | 421.1 | 363.2 | **−57.9** | +32.6 |
| [750, 1000) | 561.9 | 514.8 | **−47.1** | +41.2 |
| [1000, 1500) | 740.4 | 724.4 | −16.0 | +18.1 |
| [1500, 2000) | 796.9 | 727.7 | **−69.2** | +58.2 |
| [2000, 3072] | 634.9 | 390.1 | **−244.8** | +240.0 |

Candidate means lie systematically **below** V1 (and further below reference) once GT ≥200 HU, with the gap largest at the highest densities. Soft/air bins show candidate closer to reference on MAE (consistent with Protocol A soft/air gains).

Figures: `figures/calibration_ref_vs_pred.png`, `signed_residual_vs_ref_hu.png`, `cand_minus_v1_conditional_pred.png`.

### B. Ordinary bone and dense bone — **both affected; dense worse**

| Region | V1 MAE | Cand MAE | Δ |
|--|--:|--:|--:|
| Ref bone ≥200 | 289.35 | 309.44 | +20.10 |
| Ref dense ≥500 | 377.94 | 408.88 | +30.94 |

Mean predicted HU inside reference bone: V1 **409.1** vs candidate **363.1** (−46 HU). Inside dense bone: V1 **566.0** vs candidate **523.1**.

Fraction of **dense** voxels with prediction below diagnostic thresholds (patient-equal):

| Threshold | V1 | Candidate |
|--|--:|--:|
| <150 HU | 0.159 | 0.200 |
| <200 HU | 0.197 | 0.247 |
| <300 HU | 0.274 | 0.336 |
| <500 HU | 0.444 | 0.512 |
| <750 HU | 0.671 | 0.706 |

### C. Occupancy vs within-bone intensity — **both**

**Occupancy (200 HU threshold)**  
- Predicted bone fraction of patient mask: V1 **0.107** → candidate **0.085**  
- Recall 0.660 → 0.581; precision 0.642 → 0.726  
- Fraction of reference-bone voxels with pred &lt;200: V1 **0.340** → candidate **0.419**

**Cross-model on reference bone (mean voxel counts / patient)**  
- Both detect: ~147k  
- V1 only (candidate FN): ~39k  
- Candidate only (V1 FN): ~9.6k  
- Both miss: ~83k  

Candidate loses far more reference-bone voxels than it uniquely recovers → precision↑/recall↓ is a **systematic occupancy reduction**, not a swap of different bone sites alone.

**Within detected / reference bone:** lower mean/percentile predicted HU and more negative signed error show **intensity underestimation even where bone tissue is present**.

### D. Boundary vs interior — **not primarily a boundary-only effect**

Physical anisotropic EDT (spacing XYZ typically 1×1×3 mm; array ZYX):

| Region (ref bone) | Δ MAE (cand−V1) | Δ signed | Δ pred mean HU |
|--|--:|--:|--:|
| Boundary band (&lt;3 mm to non-bone) | +13.6 | −39.7 | −39.7 |
| Intermediate (3–5 mm) | +33.3 | −57.9 | −57.9 |
| Interior (&gt;5 mm) | **+35.9** | **−82.7** | **−82.7** |
| Bone–air adjacent (6-conn.) | +25.9 | −68.9 | −68.9 |
| FOV XY edge ≤128 px (halo scale) | +23.9 | −52.4 | −52.4 |
| FOV XY inner | +18.0 | −36.1 | −36.1 |

**Finding:** deterioration is **stronger in intermediate/interior bone** than in the thin boundary band. This argues against “edge smoothing only” as the sole mechanism and supports **high-density / deep-bone under-prediction**. Limitation: 3 mm Z spacing makes sub-3 mm shells coarse along Z.

Tile-overlap origins were **not** inferred from blended images; FOV-edge band uses the documented 128 px halo scale as an exploratory proxy only.

### E. Patient / center distribution — **broad, not single-patient**

- Bone MAE worse in **20/24** patients; better in **4** (all Center C: `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, and one additional near-zero).  
- Center A mean Δ bone MAE **+27.9 HU**; Center C **+9.2 HU** (descriptive only).  
- Worst Δ: `REDACTED_CASE_ID` (+60.3); median case: `REDACTED_CASE_ID` (+21.0); best: `REDACTED_CASE_ID` (−52.6).  
- Slice-wise: mean share of positive bone-MAE deterioration in the top 20% of slices ≈ **0.57** → somewhat concentrated per patient but present across many slices (not a single-slice artifact).

Flagged registration cases (still in n=24; no exclusion analysis):

| ID | Δ bone MAE | Δ dense MAE | Δ signed |
|--|--:|--:|--:|
| REDACTED_CASE_ID | +36.9 | +71.0 | −76.0 |
| REDACTED_CASE_ID | +21.0 | +45.1 | −69.8 |
| REDACTED_CASE_ID | +21.0 | +46.7 | −49.1 |

All three show the same directional bone underestimation. **Association with registration uncertainty is possible but not causal proof.**

---

## 3. Mechanism assessment

| Hypothesis | Status |
|--|--|
| 1. HU dynamic-range compression at high GT HU | **Supported** by bin-wise calibration |
| 2. Bone occupancy suppression (≥200 HU) | **Supported** by fraction, recall, cross-FN counts |
| 3. Boundary-only smoothing | **Not supported as primary** — interior Δ MAE larger |
| 4. Patch / FOV-boundary exclusive effect | **Weak / inconclusive** — edge and inner both worsen; no recoverable per-tile blend audit from caches alone |
| 5. Single patient or single center | **Rejected** — 20/24; both centers |
| 6. Registration-driven tissue error | **Unresolved / descriptive** — flagged cases show same pattern; cannot separate misregistration from reconstruction |

**Directly measured:** compression + occupancy loss + interior underestimation, cohort-wide.  
**Plausible:** early-stopped patch L1+SSIM under-emphasises rare dense-bone voxels relative to soft tissue (soft/air improved while bone did not).  
**Unresolved:** whether longer training under the frozen schedule, a bone-specific monitor, or dense-bone aux would close the gap without new Protocol A.

---

## 4. Answers to audit questions

1. **High-HU compression?** Yes — candidate mean predictions fall increasingly below V1/reference for GT ≥200 HU, extreme above ~1500 HU.  
2. **Dense only?** No — ordinary bone (≥200) and dense (≥500) both regress; dense Δ MAE larger.  
3. **FN occupancy vs intensity?** **Both** — fewer voxels ≥200 HU and lower HU inside reference bone.  
4. **Boundary vs interior?** Primarily **not** boundary-only; interior/intermediate worse.  
5. **Distributed?** Yes — 20/24 patients; both centers (A descriptively larger).  
6. **Patch context / registration?** FOV-edge proxy shows a mild extra penalty but not exclusive; registration remains a caveat without causal proof.  
7. **Best next experiment (not launched):** a **controlled dense-bone–aware training signal** (e.g. nested dense-bone auxiliary L1 at GT ≥500 ∩ patient mask, as previously studied for A1) **or** dual monitoring (overall + bone/dense MAE) under the otherwise frozen native-patch pipeline, followed by a fresh paired Protocol A — motivated by measured high-HU compression and interior underestimation, not by boundary speculation alone. Do **not** change the frozen V1 default based on this audit.

---

## 5. Visual cases (metric-selected)

| Criterion | Patient | Figure |
|--|--|--|
| Largest bone-MAE deterioration | `REDACTED_CASE_ID` | `figures/case_worst_bone_delta_REDACTED_CASE_ID_z055.png` |
| Median deterioration | `REDACTED_CASE_ID` | `figures/case_median_bone_delta_REDACTED_CASE_ID_z023.png` |
| Smallest / best (improvement) | `REDACTED_CASE_ID` | `figures/case_best_bone_delta_REDACTED_CASE_ID_z017.png` |

Shared bone CT window and shared signed-error colour scale per panel; native z + physical z in titles.

---

## 6. Deliverables

| File | Role |
|--|--|
| `REPORT.md` | This document |
| `run_diagnostics.py` | Regenerable driver (caches only) |
| `patient_bone_metrics.csv` | Per-patient bone/dense/occupancy |
| `bone_hu_bins_patient_equal.csv` | Calibration bins (patient-equal) |
| `bone_occupancy_confusion.csv` | TP/FP/FN/TN + cross counts |
| `slice_level_bone_errors.csv` | Retained-slice bone errors |
| `boundary_interior_metrics.csv` | Region patient-equal summary |
| `flagged_patient_summary.csv` | Three registration-flagged cases |
| `center_summary.csv` | A / C / ALL descriptive |
| `artifacts/input_integrity.json`, `input_hashes.csv` | Provenance / hashes |
| `figures/` | Calibration, occupancy, cases |
| `logs/diagnostics.log` | Run log |

---

## 7. Scope confirmations

- No model inference rerun  
- No training / fine-tuning  
- No test data accessed  
- No n=21 sensitivity  
- No overwrite of Protocol A or training artifacts  
- No commit / push  
- V1 remains the default research baseline  

**Stop.** Await review before any follow-up experiment.
