# Slice-Level Sharpness and Anatomical Edge Fidelity — V1 vs Native-Patch vs Dense-Aux

**Date:** 2026-11-22  
**Worktree:** `<W5>`  
**Branch / HEAD:** `experiment/native-fov-patch-unet-2026-11-21` @ `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b`  
**Cohort:** SynthRAD2025 Task 1 HN validation n=24 (14A / 10C); flagged `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, `REDACTED_CASE_ID` retained  
**Predictions:** Existing Protocol A native-volume caches only (no new inference)  
**Reference:** CT in HU; patient mask; identical geometry verified across models

**Concepts kept separate throughout:**
1. **Sharpness** — gradient magnitude / high-frequency energy  
2. **Anatomical edge fidelity** — transition width, localisation, strength vs reference CT  
3. **HU reconstruction accuracy** — slice HU MAE (supporting context only)

No clinical benefit, dose, or treatment-readiness claims. Sharpness alone does not justify model promotion.

---

## 1. Artifact audit

| Check | Result |
|--|--|
| Checkpoint SHA (from three-model provenance) | V1 `7857967d…0164`; native-patch `65dd34a4…02e2`; dense-aux `9fcc88d5…9c07` |
| Prediction caches | Prior V1 + native-patch; dense-aux from three-model Protocol A |
| Patient IDs / centres | Exact frozen val split; 14A/10C; no test IDs loaded |
| Shape / spacing / origin / direction | Identical across three models per patient |
| Reference CT & mask | Byte-identical across the three caches |
| HU / alignment | CT in HU; no interpolation or re-registration |
| Geometry failures | **0** |

Caches used read-only. Existing reports and prediction files were not modified.

---

## 2. Methods (summary)

Full detail: `artifacts/methodology.json`.

| Component | Definition |
|--|--|
| Slices | Axial slices with patient-mask support; retained indices respected |
| **A. Gradient** | 2D Sobel magnitude; MAE & correlation vs CT inside mask; mean gradient ratio pred/ref |
| **B. Transition width** | Reference-defined edges (Sobel ≥92nd pctile in mask, thinned); 10–90% HU width along edge-normal (±12 px); report px and mm |
| **C. Localisation** | \|predicted − reference\| gradient-peak position along the same normal |
| **D. Edge strength** | Ratio of peak \|dI/dt\| to reference (closer to **1** preferred, not merely higher) |
| **E. HF energy** | FFT power fraction at r > 0.35·r_max (supporting only; noise-sensitive) |
| Strata | `bone_boundary`, `dense_bone_boundary`, `air_soft_interface`, `air_bone_interface` from reference tissue labels |
| Aggregation | Slice → patient mean → **patient-equal** cohort mean |
| Bootstrap | 10 000 replicates, seed 42, centre-stratified 14A+10C on patient-level paired Δ |
| Display windows | Soft (−160, 240) HU; bone (−500, 1500) HU; \|error\| (0, 400) HU — identical for all models |
| Figure selection | Reference-CT tissue fractions (bone/dense/soft/air), **not** candidate error |

**Limitations:** Automatic edge sampling may miss thin cortices; HF energy confounds detail with noise; sharper-but-displaced edges are not “better” (localisation reported separately); flagged patients retain registration uncertainty; adjacent-slice consistency is secondary.

---

## 3. Cohort patient-equal means (n=24)

| Metric | V1 | Native-patch | Dense-aux | Prefer |
|--|--:|--:|--:|--|
| Gradient MAE vs CT | 380.8 | **363.7** | 364.1 | lower |
| Gradient correlation | 0.508 | 0.533 | **0.535** | higher |
| Mean grad ratio (pred/ref) | 0.699 | 0.688 | 0.696 | closer to 1 |
| Edge width ratio (pred/ref) | 1.940 | 1.933 | **1.909** | closer to 1 |
| Edge displacement (mm) | 4.171 | 3.946 | **3.933** | lower |
| Edge strength ratio | 0.483 | 0.526 | **0.533** | closer to 1 |
| HF energy ratio (supporting) | 0.905 | **0.962** | 0.952 | interpret with care |
| Slice HU MAE (accuracy) | 133.0 | **129.3** | 129.7 | lower (≠ sharpness) |

All three models remain **substantially blurrier than CT** (width ratio ≈ 1.9; strength ratio ≈ 0.5).

### Width ratio by boundary stratum

| Stratum | V1 | Native-patch | Dense-aux |
|--|--:|--:|--:|
| Bone boundary | 1.954 | 1.952 | **1.927** |
| Dense-bone boundary | 1.926 | 1.934 | **1.893** |
| Air/soft interface | 1.896 | 1.905 | 1.902 |
| Air/bone interface | 2.465 | 2.180 | **2.034** |

---

## 4. Paired bootstrap (patient-level, 95% CI)

Δ = Model B − Model A.

### Native-patch − V1

| Metric | Δ | 95% CI |
|--|--:|--|
| Gradient MAE | **−17.07** | [−22.59, −11.49] |
| Gradient correlation | **+0.025** | [+0.012, +0.038] |
| Width ratio (overall) | −0.006 | [−0.044, +0.037] |
| Edge displacement (mm) | **−0.224** | [−0.312, −0.135] |
| Edge strength ratio | **+0.043** | [+0.021, +0.064] |
| HF energy ratio | +0.058 | [+0.039, +0.078] |
| Dense-bone width ratio | +0.008 | [−0.023, +0.042] |
| Air/bone width ratio | **−0.285** | [−0.477, −0.081] |
| Slice HU MAE | −3.61 | [−7.83, +0.43] |

### Dense-aux − V1

Similar pattern to native−V1 for gradient MAE/correlation and localisation; overall width-ratio CI still includes 0; air/bone width ratio improves further (−0.43).

### Dense-aux − native-patch (auxiliary effect on edges)

| Metric | Δ | 95% CI |
|--|--:|--|
| Gradient MAE | +0.39 | [+0.02, +0.76] (slightly worse) |
| Width ratio (overall) | **−0.024** | [−0.032, −0.018] (closer to 1) |
| Bone width ratio | **−0.024** | [−0.036, −0.013] |
| Dense-bone width ratio | **−0.040** | [−0.057, −0.027] |
| Edge strength ratio | **+0.007** | [+0.005, +0.008] |
| Edge displacement | −0.013 | [−0.031, +0.007] |
| HF energy ratio | −0.010 | [−0.012, −0.008] |
| Slice HU MAE | +0.32 | [−0.01, +0.63] |

---

## 5. Centre consistency and flagged patients

| Centre | Finding |
|--|--|
| **A** | Native/dense improve gradient MAE, correlation, width ratio, displacement, and strength vs V1 |
| **C** | Gradient MAE still improves vs V1, but **width ratio and strength ratio worsen** for native-patch vs V1 (e.g. width 2.25 vs 2.08; strength 0.43 vs 0.46) |

**Findings are not fully consistent across centres.** Edge-fidelity gains are clearer in Center A; Center C shows mixed or adverse width/strength behaviour for native-patch.

Flagged patients are included in all primary analyses; see `flagged_patient_metrics.csv`. Geometry match does not prove anatomical alignment.

---

## 6. Visual evidence

Under `figures/`:

- `full_slices/` — reference CT | V1 | native-patch | dense-aux + absolute-error maps (identical HU windows)
- `crops/` — magnified bone/dense/soft/air-selected crops (reference-CT selection)
- `profiles/` — intensity line profiles along reference edge normals
- `summary/` — patient-level boxplots and stratum width-ratio panels

Adjacent-slice gradient consistency was computed (`adjacent_grad_mae` in per-slice CSV) as a **secondary** check; no model showed a dominant abrupt-jump pattern that overturns the matched-slice conclusions.

---

## 7. Answers to the declared questions

### Is native-patch genuinely sharper than V1?
**Partly, in a limited sense.** Gradient MAE is lower and gradient–CT correlation higher (CIs exclude 0). Mean edge strength rises toward the reference (still only ~0.53× CT). **Overall 10–90% width ratio does not significantly improve** (CI includes 0). So native-patch is not uniformly “sharper” in the transition-width sense; it matches reference gradients somewhat better and localises edges slightly better.

### Does its sharpness better match reference CT?
**Modestly for gradient structure and localisation; not for transition width overall.** Strength ratio moves toward 1 but remains far below CT. HF energy rises (supporting only — could be detail or noise). **HU accuracy** remains a separate question (slice MAE point estimate favours native; CI includes 0).

### Does dense-aux improve edge fidelity over native-patch?
**Yes, modestly and mainly on bone/dense boundaries:** width ratios move closer to 1 (overall, bone, dense-bone; CIs exclude 0); strength ratio rises slightly. Gradient MAE vs CT is slightly worse than native-patch. Localisation change is negligible. Soft/air interface width is essentially unchanged.

### Are any gains confined to bone or dense-bone?
**Dense-aux vs native:** the clearest width-ratio gains are on **bone and dense-bone** strata; air/soft unchanged; air/bone suggestive but CI includes 0.  
**Native vs V1:** air/bone width improves; bone/dense width ratios do not.

### Are apparent improvements accompanied by noise, displacement, or HU error?
- Localisation **improves** slightly (native/dense vs V1); dense vs native neutral.  
- HF energy **increases** for native vs V1 (noise vs detail unresolved). Dense lowers HF slightly vs native.  
- Slice HU MAE: native ≤ V1 (CI includes 0); dense slightly worse than native (CI nearly includes 0).  
- Absolute-error maps still show large bone HU errors — sharpness gains do **not** erase intensity bias.

### Consistent across both centres?
**No.** Center A supports edge-fidelity improvement; Center C shows adverse width/strength behaviour for native-patch vs V1. Interpret cohort means with that heterogeneity in mind.

---

## 8. Recommendation

Do **not** promote any model on sharpness alone. Relative to V1, native-patch shows better gradient agreement and slightly better edge localisation, without a clear overall transition-width win, and with centre heterogeneity. Dense-aux adds a small further edge-width/strength benefit on bone/dense boundaries relative to native-patch, aligned with its training objective, while soft/air edge metrics are largely unchanged and overall HU MAE is not improved vs native-patch.

Keep sharpness, edge fidelity, and HU accuracy as separate decision factors. Prior Protocol A tissue MAE conclusions remain the primary reconstruction evidence.

---

## 9. Deliverables

`outputs/reports/native_patch_slice_edge_fidelity_20261122/`

| File | Role |
|--|--|
| `REPORT.md` | This document |
| `run_edge_fidelity.py` | Analysis script |
| `per_slice_metrics.csv` | Slice-level sharpness / HU / adjacent metrics |
| `per_patient_metrics.csv` | Patient aggregates |
| `edge_level_measurements.csv` | Edge-level width / displacement / strength |
| `cohort_means_patient_equal.csv` | Cohort means |
| `paired_bootstrap_patient_level.csv` | Paired CIs |
| `center_descriptive_means.csv` | Centre descriptive |
| `flagged_patient_metrics.csv` | Flagged patients |
| `figures/**` | Panels, crops, profiles, summary plots |
| `artifacts/methodology.json` | Method + limitations |

**Confirmations:** no training; no new inference; no test data; no cache/report overwrites of prior Protocol A; no commit/push.
