# Protocol A report — edge-aware candidate vs frozen V1

**Status:** Evaluation complete. Read-only comparison. **No promotion. No model-selection change.**

**Report directory:** `<W1>\outputs\reports\edge_aware_protocol_a_20261121`  
**Generated:** 2026-11-21 (evaluation runtime ≈ 9.3 min on CUDA)

---

## 1. Checkpoints verified

| Model | Path | Epoch | SHA-256 |
|-------|------|------:|---------|
| Frozen V1 | `...\20261017_133339_...\checkpoints\best_mae.pt` | 72 | `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` |
| Edge-aware candidate | `...\20261121_191540_...\checkpoints\best_mae.pt` | 13 | `4cb28f4c275f6b715ce2344ccb77c97e7c4f602aeec383e3975c5d2788f22957` |

- V1 SHA matches the frozen expected hash.
- Candidate training commit in checkpoint: `6d385fb5b9b7ae286ac6ffe1cc28e52cee8b2ddf`.
- Both generators: identical state-dict keys/shapes; **1-channel** first conv `(64, 1, 4, 4)`; config `image_size=[256,256]`; ~54.4M parameters.
- Post-eval SHA re-check: both checkpoints **unchanged**.

Evidence: `artifacts/checkpoint_verification.json`.

---

## 2. Authoritative evaluation pipeline

| Item | Value |
|------|-------|
| Metric function | `evaluate_patients` |
| Source script | `<W4>\scripts\evaluate_2p5d_vs_v1_native_val.py` |
| Orchestration pattern | Same as `a1_vs_v1_native_validation_2026-10-20/run_eval.py` (fresh dual inference) |
| This run driver | `run_eval.py` (report-local only; does not modify source trees) |
| Eval package commit | published-main `e46887f146ec864f19f407493dfc736ae090886d` |
| Data host CWD | `<W1>` |
| Python | `<W1>\.venv\Scripts\python.exe` |

**Protocol confirmed**

- Native-volume inference via `infer_patient_volume`
- Patient outline mask
- Patient-equal cohort aggregation
- Tissue bins (GT CT inside mask): air `< -500`; soft `[-500, 200)`; bone `≥ 200`; dense bone `≥ 500`
- Inverse CT normalization to HU inside the established inference path
- Geometry metadata written per patient in `prediction_cache/*/meta.json`

**Cohort**

- Split: `data/splits/split_seed42.json`
- Primary: validation **n=24** (Centers A=14 / C=10)
- Sensitivity: **n=21**, excluding `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, `REDACTED_CASE_ID`
- Test set (**n=22**) not evaluated; val∩test and result∩test asserts enforced

**Why this path**

- `run_phase_d_protocol_a.py` reuses historical V1 CSV → rejected (not identical re-eval).
- `evaluate_unet_l1_ssim_native_val.py` lacks dense-bone (`≥500`) columns used in published V1 Protocol A tables.
- A1/2.5D `evaluate_patients` is the established V1-paired native-volume comparator with dense bone + bootstrap.

**Limitation:** air/soft/bone **voxel counts** are not emitted by `evaluate_patients` rows; **dense** voxel counts (`dense_hu500_n_voxels`) are. Per-tissue MAE still uses Protocol A HU bins.

Evidence: `artifacts/pipeline_identification.json`, `artifacts/provenance.json`.

---

## 3. Command line

```text
cd /d <W1>
set PYTHONPATH=<W4>\src;<W4>\scripts
set SYNTHRAD_GIT_ROOT=<W4>
<W1>\.venv\Scripts\python.exe -u outputs\reports\edge_aware_protocol_a_20261121\run_eval.py
```

Both models inferred on the same val ID order, preprocessing, HU inversion, mask, thresholds, and aggregation.

---

## 4. Primary results — validation n=24 (patient-equal means)

| Metric | V1 | Edge-aware | Δ (edge − V1) |
|--------|---:|-----------:|--------------:|
| Overall MAE (HU) | 129.77 | 129.47 | **−0.30** |
| Overall RMSE (HU) | 239.46 | 239.79 | +0.33 |
| Air MAE (HU) | 175.13 | 172.78 | −2.34 |
| Soft-tissue MAE (HU) | 89.35 | 89.48 | +0.13 |
| Bone MAE ≥200 (HU) | 289.35 | 290.85 | +1.51 |
| Dense-bone MAE ≥500 (HU) | 377.94 | 375.86 | −2.09 |
| Signed bone mean (HU) | −199.13 | −194.27 | +4.86 |
| SSIM | 0.8899 | 0.8897 | −0.0002 |
| MS-SSIM | 0.9246 | 0.9247 | +0.0001 |
| PSNR | 24.95 | 24.93 | −0.018 |

V1 overall MAE **129.77 HU** matches the published frozen-V1 Protocol A reference in `docs/team/MODEL_RESULTS.md`.

**Paired patient MAE (edge − V1), n=24**

| | |
|--|--:|
| Mean Δ | −0.303 HU |
| Median Δ | +0.013 HU |
| Improved (Δ&lt;0) | 12 |
| Worsened (Δ&gt;0) | 12 |
| Unchanged | 0 |

**Bootstrap (center-stratified, 10 000, seed 42) — overall MAE**

- Δ mean −0.303 HU; 95% CI **[−1.009, +0.323]** (includes 0)
- Bootstrap improvement proportion 0.813

Dense voxels: mean `dense_hu500_n_voxels` = 135 614.3 per patient (identical for both models; GT-defined). All 24 patients have finite dense MAE; no empty dense regions.

---

## 5. Sensitivity — n=21 (exclude registration outliers)

| Metric | V1 | Edge-aware | Δ (edge − V1) |
|--------|---:|-----------:|--------------:|
| Overall MAE (HU) | 122.69 | 122.18 | **−0.51** |
| Overall RMSE (HU) | 227.58 | 227.64 | +0.06 |
| Air MAE (HU) | 166.34 | 163.53 | −2.81 |
| Soft-tissue MAE (HU) | 83.48 | 83.49 | +0.01 |
| Bone MAE ≥200 (HU) | 280.96 | 282.30 | +1.34 |
| Dense-bone MAE ≥500 (HU) | 359.92 | 357.71 | −2.21 |
| Signed bone mean (HU) | −188.40 | −182.87 | +5.53 |

**Paired patient MAE, n=21**

| | |
|--|--:|
| Mean Δ | −0.510 HU |
| Median Δ | −0.237 HU |
| Improved | 12 |
| Worsened | 9 |
| Unchanged | 0 |

**Bootstrap overall MAE n=21:** Δ −0.510 HU; 95% CI **[−1.186, +0.118]** (includes 0); improvement proportion 0.940.

---

## 6. Quality and geometry audit

| Check | Result |
|-------|--------|
| Patients requested / evaluated | 24 / 24 per model (48 inferences) |
| Skipped / missing patients | **None** |
| Test IDs in results | **None** |
| Nonfinite primary metrics | **None** |
| Missing masks (eval path) | **None** (mask required by `infer_patient_volume`) |
| Empty dense-bone regions | **None** |
| Prediction-cache meta/NPZ | 24×2 complete |
| Generator in_channels in meta | **1** for all |
| Geometry key mismatches V1 vs edge | **None** |
| Checkpoints modified by eval | **No** |

Evidence: `artifacts/quality_geometry_audit.json`.

Registration outliers `REDACTED_CASE_ID` / `REDACTED_CASE_ID` / `REDACTED_CASE_ID` remain in n=24 and are excluded only in the n=21 sensitivity cohort (not silently dropped from primary).

---

## 7. Interpretation (no promotion)

- Edge-aware shows a **small** overall MAE improvement (−0.30 HU n=24; −0.51 HU n=21). Primary MAE bootstrap CI **includes zero**.
- Soft tissue is essentially unchanged; **bone MAE ≥200 worsens** slightly; **dense ≥500** and **air** improve modestly.
- Signed bone error moves toward zero (less under-dense bias); that is **not** a Protocol A accuracy win by itself.
- Split win/loss on overall MAE is **12 / 12** (n=24) — no consistent patient-level dominance.
- Appearance / sharpness is **out of scope** for this Protocol A accuracy comparison and must not drive promotion.

**Frozen default remains V1.** This report does not change model selection.

---

## 8. Artifacts

| File | Role |
|------|------|
| `PROTOCOL_A_REPORT.md` | This report |
| `protocol_a_patient_results.csv` | Per-patient V1 / edge / Δ (n=24) |
| `protocol_a_cohort_summary.csv` | Cohort means + paired win/loss |
| `patient_metrics_n24.csv` | Raw evaluator rows (both models) |
| `patient_metrics_sensitivity_n21.csv` | n=21 subset |
| `paired_patient_deltas_n24.csv` / `..._n21.csv` | Paired deltas |
| `master_cohort_means_n24.csv` / `..._n21.csv` | Mean tables |
| `bootstrap_primary_n24.json` / `bootstrap_sensitivity_n21.json` | Established bootstrap |
| `summary_metrics.json` | Machine-readable summary |
| `artifacts/provenance.json` | Hashes, IDs, command, thresholds |
| `artifacts/checkpoint_verification.json` | Pre-eval checkpoint gate |
| `artifacts/quality_geometry_audit.json` | Post-eval QA |
| `prediction_cache/` | Isolated HU arrays + geometry meta (report-local only) |

---

## 9. Protections observed

- No source/config/checkpoint/training-artifact modifications in research, edge, or published-main worktrees.
- No training / fine-tuning / test-set evaluation.
- No overwrite of prior Protocol A reports; outputs only under this new directory.
- No promotion / default-model change.
