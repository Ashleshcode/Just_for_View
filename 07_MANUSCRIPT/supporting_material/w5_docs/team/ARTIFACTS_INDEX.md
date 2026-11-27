# Artifact index (verified paths)

Paths are repository-relative. Existence was checked on the project-lead machine on **2026-10-21**.  
**Weights (`*.pt`) are local-only** — gitignored, not in clones. Do not copy them into Git.

Legend:

- **Tracked** — compact reports, configs, docs, and implementation files intended for Git on `main`.
- **Local-only** — present on the lead disk; ignored or too large (checkpoints, caches, PNGs, dataset, splits).

If a clone is missing a “tracked” report, the integration may not have been merged yet. If a “local-only” path is missing, that is expected.

## Frozen V1 (default reference)

| Field | Value |
|-------|--------|
| Experiment | `unet_l1_ssim_256_hn_seed42` |
| Status | Completed; **frozen default** |
| Config | `configs/unet_l1_ssim_256_hn_seed42.yaml` |
| Run directory | `outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42` (**local-only**) |
| Best checkpoint | `…/checkpoints/best_mae.pt`, epoch **72** (**local-only**) |
| SHA-256 | `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` |
| Slice-val MAE | 117.93 HU (`best_scores.json`, local-only) |
| Training report | `outputs/reports/unet_l1_ssim_training_report_2026-10-17.md` |
| Native comparison vs Pix2Pix | dossier + `outputs/reports/final_model_selection_analysis_2026-10-18/` |
| Native reuse vs 2.5D / A1 | reports dated 2026-10-19 and 2026-10-20 |

## 2.5D U-Net (comparator)

| Field | Value |
|-------|--------|
| Experiment | `unet_l1_ssim_2p5d3_256_hn_seed42` |
| Status | **Completed** restart; mixed vs V1; **not** default |
| Config | `configs/unet_l1_ssim_2p5d3_256_hn_seed42.yaml` |
| Config SHA-256 (report) | `820dea6b71a18b0d7fa255b84c3e668ac4be17be9e3bd59a33c31db8cd260d6c` |
| Completed run | `outputs/runs/20261019_084803_unet_l1_ssim_2p5d3_256_hn_seed42_seed42` (**local-only**) |
| Best checkpoint | `…/checkpoints/best_mae.pt`, epoch **51** (**local-only**) |
| Slice-val MAE | 116.49 HU (not used for promotion) |
| Incomplete run (do not use) | `outputs/runs/20261019_082139_unet_l1_ssim_2p5d3_256_hn_seed42_seed42` (**local-only**, 3 val rows) |
| Primary report | `outputs/reports/2p5d_native_validation_comparison_2026-10-19.md` |
| Tables | `outputs/reports/2p5d_native_validation_comparison_2026-10-19/` (`master_cohort_means_n24.csv`, `patient_metrics_n24.csv`, `bootstrap_primary_n24.json`, …) |
| Prediction caches / figures | same folder `prediction_cache/`, `figures/` (**local-only**) |
| Checkpoint SHA-256 | **not recorded** in the comparison report (do not invent) |

## A1 dense-bone guidance (comparator)

| Field | Value |
|-------|--------|
| Experiment | `unet_l1_ssim_dense_guide_finetune_hn_seed42` |
| Status | Fine-tune **completed**; mixed vs V1; **not** default |
| Config | `configs/unet_l1_ssim_dense_guide_finetune_hn_seed42.yaml` |
| Unused draft config | `configs/unet_l1_ssim_dense_guide_hn_seed42.yaml` (left untouched; not the trained run) |
| Run | `outputs/runs/20261020_094624_unet_l1_ssim_dense_guide_finetune_hn_seed42_seed42` (**local-only**) |
| Best checkpoint | `…/checkpoints/best_mae.pt`, epoch **15** (**local-only**) |
| SHA-256 | `604da139e1067dbce5794e4c89af28f443b4e33428f33fd548612786d13f3693` |
| Slice-val MAE | 118.34 HU (not used for promotion) |
| Training report | `outputs/reports/bone_guidance_a1_training_report_2026-10-20.md` |
| Native n=24 | `outputs/reports/a1_vs_v1_native_validation_2026-10-20.md` + `outputs/reports/a1_vs_v1_native_validation_2026-10-20/` |
| Sensitivity n=21 | `outputs/reports/a1_vs_v1_sensitivity_n21_2026-10-20.md` + `outputs/reports/a1_vs_v1_sensitivity_n21_2026-10-20/` |
| Implementation / audit (code-only) | `outputs/reports/bone_guidance_code_only_implementation_2026-10-20.md`, `bone_guidance_evidence_audit_2026-10-20.md`, `bone_guidance_code_only_preflight_2026-10-20.md` |

## Earlier Pix2Pix-family runs

Checkpoint selection: min slice-val MAE. Native numbers: dossier 2026-10-18. Weights **local-only**.

| Experiment | Status | Config | Run directory | Best epoch | Native / comparison |
|------------|--------|--------|---------------|------------|---------------------|
| Pix2Pix baseline | Completed | `configs/pix2pix_256.yaml` | `outputs/runs/20261009_084905_pix2pix_256_hn_seed42` | 70 | dossier; phase-4 CSV under V1 run reports (**local-only**) |
| Bone-weighted L1 | Early-stopped | `configs/pix2pix_256_hn_bonew2.yaml` | `outputs/runs/20261010_082006_pix2pix_256_hn_bonew2_seed42` | 71 | `outputs/reports/bone_weighted_validation_comparison/` |
| Adaptive tissue (review75) | Early-stopped | `configs/pix2pix_256_hn_adaptive_tissue_review75.yaml` | `outputs/runs/20261011_074500_pix2pix_256_hn_adaptive_tissue_review75_seed42` | 61 | `outputs/reports/adaptive_tissue_weighting/native_val_adaptive/` |
| Adaptive (earlier folder) | Not the reported run | same family | `outputs/runs/20261011_064548_pix2pix_256_hn_adaptive_tissue_review75_seed42` | — | Do not treat as the native-val candidate |
| Dense-aux λ=0.015 | Completed | `configs/pix2pix_256_hn_dense_bone_aux_l015.yaml` | `outputs/runs/20261012_075845_pix2pix_256_hn_dense_aux_l015_seed42` | 68 | `outputs/reports/adaptive_tissue_weighting/native_val_dense_aux_l015/` |
| Debug pipeline | Smoke only | `configs/debug.yaml` | `outputs/runs/20261008_222054_debug_pipeline_seed42` | — | Not a research result |
| L1-only U-Net draft | Config only | `configs/unet_l1_256_hn_seed42.yaml` | **no completed research run indexed here** | — | Do not invent a run |

Related write-ups: `docs/EXPERIMENT_BONE_WEIGHTED_L1.md`; adaptive gates draft `outputs/reports/adaptive_tissue_weighting/next_experiment_acceptance_gates_DRAFT.md`.

## Registration QC

| Item | Path | Notes |
|------|------|--------|
| Resolution report (CONDITIONAL GO) | `outputs/reports/registration_qc_resolution_2026-10-15/registration_qc_resolution_report.md` | Verified |
| Geometry re-verification JSON | `outputs/reports/registration_qc_resolution_2026-10-15/geometry_reverification.json` | Verified |
| Val-24 QC pack | `outputs/reports/registration_qc_validation24/` | Present on disk; figures often PNG **local-only** |
| Targeted alignment (066/085/039) | `outputs/reports/registration_qc_validation24_corrected/targeted_alignment_investigation/` | Present on disk |

## Storage policy and guards

| Item | Path |
|------|------|
| Policy | `docs/project_storage_policy.md` |
| Implementation note | `outputs/reports/storage_guard_implementation_2026-10-18.md` |
| Storage audit | `outputs/reports/project_storage_audit_2026-10-18.md` |
| Tests | `tests/test_storage_guard.py` |
| CLI | `scripts/storage_report.py`, `scripts/storage_preflight.py` |

Guard **never auto-deletes**. Dry-run cleanup JSON dumps (multi-MB) are **not** research results and should stay untracked.

## Model-selection dossier (five-way, pre-2.5D/A1)

| Item | Path |
|------|------|
| Dossier | `outputs/reports/final_model_selection_dossier_2026-10-18.md` |
| Master means CSV | `outputs/reports/final_model_selection_analysis_2026-10-18/master_comparison_means_n24.csv` |
| Bootstrap JSON | `outputs/reports/final_model_selection_analysis_2026-10-18/bootstrap_results.json` |
| Analysis summary | `outputs/reports/final_model_selection_analysis_2026-10-18/analysis_summary.json` |
| Convergence PNGs | `…/figures/` (**local-only**) |

## Tests (CPU)

CPU tests covering V1 / 2.5D / A1 / SSIM / generator-only / storage / windowing / neighbour MRI / registration-QC labels live under `tests/`. Run them from a clone with the project `src` on `PYTHONPATH`; they do not require GPU, dataset, or checkpoints.

CI: `.github/workflows/tests.yml` — CPU PyTorch, `verify_environment.py --allow-cpu`, `ruff`, `pytest -q`.

Representative tests: `tests/test_environment.py`, `tests/test_synthetic_pipeline.py`, `tests/test_metrics.py`, `tests/test_2p5d_dataset_inference.py`, `tests/test_unet_l1_ssim_dense_guide.py`, `tests/test_storage_guard.py`, `tests/test_registration_qc_slice_labels.py`.

## Checkpoint metadata convention

Run-local (all **local-only**):

- `outputs/runs/<run>/checkpoints/best_mae.pt` (and sometimes `best_psnr.pt`, `best_ssim.pt`, `latest.pt`)
- `outputs/runs/<run>/best_scores.json`
- `outputs/runs/<run>/val_metrics.csv`, `train_metrics.csv`
- `outputs/runs/<run>/config.yaml` (resolved copy)

Do not commit these. Quote epoch + SHA from reports when the report recorded them.

## Dataset / splits (never Git)

| Item | Path | Git |
|------|------|-----|
| Official extract | `SynthRAD2025/synthRAD2025_Task1_Train/Task1/HN/` | ignored |
| Split | `data/splits/split_seed42.json` | ignored (placeholder `.gitkeep` only) |
| Local dataset pointer | `configs/local.yaml` | ignored; example is `configs/local.yaml.example` |

## Project documentation

| File |
|------|
| `README.md` |
| `docs/team/PROJECT_STATUS.md` |
| `docs/team/MODEL_RESULTS.md` |
| `docs/team/ARTIFACTS_INDEX.md` |
| `docs/MODEL_CARD.md` |
| `docs/PROJECT_PROGRESS.md` |
| `docs/project_storage_policy.md` |
