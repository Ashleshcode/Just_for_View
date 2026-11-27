# Project Progress - Interpretable MRI-to-sCT (SynthRAD2025 Task 1 HN)

Authoritative running record of work that has **actually** been completed in this repository.  
Statuses: **DONE** · **IN PROGRESS** · **NOT STARTED** · **BLOCKED** · **FUTURE WORK**

---

# Current Project Status

**Overall status:** Frozen default remains **U-Net L1+SSIM V1**. Completed **2.5D** and **A1** dense-bone-guidance runs are documented comparators (mixed vs V1; **not** new defaults). Five-method dossier (2026-10-18) still describes the Pix2Pix-family vs V1 comparison. **Storage guard** is in place (never auto-deletes). Registration: **CONDITIONAL GO**. Test set not used for selection.  
**GitHub:** https://github.com/Ashleshcode/3rd_sem_EL.git  
**Branch:** `main`

| Area | Status |
|------|--------|
| Research pipeline (code + docs + tests) | DONE |
| Real SynthRAD2025 HN integration (Centers A+C) | DONE (local data; **not in git**) |
| Patient-level split (seed 42) | DONE locally |
| Preprocessing | DONE locally |
| Full Pix2Pix 100-epoch baseline | DONE locally (`20261009_084905_pix2pix_256_hn_seed42`) |
| Bone-weighted L1 (w=2) experiment | DONE locally |
| Adaptive tissue weighting (review75) | DONE locally |
| Dense-bone aux L1 implementation + tests | DONE |
| Dense-aux scale audit (lambda rationale) | DONE locally (`outputs/…`, gitignored) |
| Dense-aux lambda=0.015 config + GO gate | DONE (prep) |
| Dense-aux lambda=0.015 full training | **DONE** (`20261012_075845_…`, best_mae epoch 68) |
| Dense-aux native-volume + bone-gap validation audit | **DONE** |
| Dense-aux experiment freeze (hashes / read-only record) | **DONE** (`dense_aux_l015_freeze/`) |
| Registration QC — all 24 validation patients | **DONE** (`registration_qc_validation24/`; geometry pass; not registration-certified) |
| Registration QC — corrected anatomical labels | **DONE** (`registration_qc_validation24_corrected/`; original preserved) |
| Targeted alignment investigation (REDACTED_CASE_ID/085/039) | **DONE** (shared-grid verified; visual residuals → `INVESTIGATION_REQUIRED`) |
| Registration QC resolution (re-verify + GO/NO-GO) | **DONE** (`registration_qc_resolution_2026-10-15/`; **CONDITIONAL GO** + sensitivity) |
| Generator-only L1 training mode | **DONE** (`training.adversarial_training`) |
| Differentiable training SSIM loss (`1−SSIM`) | **DONE** (`ssim_reconstruction_loss`; `ssim_weight`) |
| CT display windowing QA (soft/bone) | **DONE** (`visualization_qa_2026-10-17/`; display-only fix) |
| U-Net L1-only candidate (ablation option) | **DRAFT** (`configs/unet_l1_256_hn_seed42.yaml`) — not trained |
| U-Net L1+SSIM V1 training + native-val comparison | **DONE** (`20261017_133339_unet_l1_ssim_256_hn_seed42_seed42`); **frozen default** |
| 2.5D 3-channel U-Net (same L1+SSIM) | **DONE** (restart `20261019_084803_…`, epoch 51); mixed vs V1; **not** default |
| A1 dense-bone-guidance fine-tune of V1 | **DONE** (`20261020_094624_…`, epoch 15); mixed vs V1; **not** default |
| Intermediate epoch checkpoint cleanup | **DONE** (`checkpoint_cleanup_2026-10-18.md`; ~102 GB) |
| Final model-selection dossier + bootstrap | **DONE** (`final_model_selection_dossier_2026-10-18.md`) — V1 remains default after 2.5D/A1 |
| Persistent storage guard | **DONE** (`docs/project_storage_policy.md`; preflight on `train.py` / `evaluate.py`) |
| Held-out (internal test) evaluation | NOT STARTED (by design until after model selection) |
| sCT → DICOM CT series export | FUTURE WORK |
| Dosimetry / gamma | FUTURE WORK (interface only) |

---

# Dataset status

| Item | Value |
|------|--------|
| Dataset | SynthRAD2025 Task 1 HN |
| Usable centers | **A, C** |
| Center D | Excluded (restricted licensing) |
| Split | **110 train / 24 validation / 22 internal test** (seed 42) |
| Patient overlap | **0** |
| Internal test set | **Not** used for checkpoint selection |

---

# Dense-bone auxiliary L1 (lambda=0.015) — preparation (historical)

**Config:** `configs/pix2pix_256_hn_dense_bone_aux_l015.yaml`  
**Objective:** baseline global L1 + separately normalized dense L1 on reference CT HU ≥ 500 inside anatomy mask.  
**Schedule:** matches baseline (100 epochs, validate every epoch, early stopping off).  
**Coefficient:** 0.015 (~1× local-grad at audited train dense fraction).  
**GO gate report (local):** `outputs/reports/adaptive_tissue_weighting/bone_gap_diagnostic/final_pretraining_go_gate.md`  
**Runbook (local):** `outputs/reports/adaptive_tissue_weighting/bone_gap_diagnostic/tomorrow_dense_aux_l015_runbook.md`

---

# Dense-aux λ=0.015 — training, evaluation, freeze (2026-10-13)

**Run:** `outputs/runs/20261012_075845_pix2pix_256_hn_dense_aux_l015_seed42`  
**Checkpoint:** `best_mae.pt` epoch **68**  
**Final evaluation:** `outputs/reports/adaptive_tissue_weighting/dense_aux_l015_final_evaluation_report.md`  
**Freeze (read-only research evidence):**  
- `outputs/reports/adaptive_tissue_weighting/dense_aux_l015_freeze/experiment_freeze_manifest.md`  
- `outputs/reports/adaptive_tissue_weighting/dense_aux_l015_freeze/artifact_hashes.json`

**Summary:** dense-bone / general bone MAE improved; soft-tissue MAE regressed (+4.67 HU); overall MAE not a win. **Not production-approved.** Checkpoint `git_commit` is null (limitation recorded in freeze).

---

# Registration QC — validation 24 (2026-10-13)

**Report:** `outputs/reports/registration_qc_validation24/registration_qc_validation24_report.md`  
**Artifacts:** `patient_geometry_and_qc.csv`, `registration_qc_summary.json`, `montages/` (72 PNGs), `patient_index.md`  
**Result:** 24/24 `PASS_GEOMETRY`; 0 unexplained mismatches; 0 pipeline resamples; all patients `VISUAL_REVIEW_REQUIRED`. **Does not certify** deformable MRI–CT registration.

---

# Registration QC — corrected anatomical labels (2026-10-13)

**Corrected audit:** `outputs/reports/registration_qc_validation24_corrected/`  
**Bundle:** `outputs/reports/registration_qc_validation24_corrected_review_bundle.zip`  
**Original preserved:** `registration_qc_validation24/` + `registration_qc_validation24_review_bundle.zip`  
Superior/inferior labels fixed via LPS physical Z (`registration_qc_slices.py`). Central selection unchanged.

---

# Targeted alignment investigation — REDACTED_CASE_ID / REDACTED_CASE_ID / REDACTED_CASE_ID (2026-10-13)

**Report:** `outputs/reports/registration_qc_validation24_corrected/targeted_alignment_investigation/targeted_alignment_investigation_report.md`  
**Findings:** all three Center C **validation** patients share identical MR/CT/mask physical grids (no loader resample). Same array-z = same physical plane. Visual edge residuals remain → status **`INVESTIGATION_REQUIRED`** each. **No new coordinate bug found.** Human review checklist: `review_checklist.md`. No training / no test-set use.

---

# Registration QC resolution — GO/NO-GO (2026-10-15)

**Report:** `outputs/reports/registration_qc_resolution_2026-10-15/registration_qc_resolution_report.md`  
**Re-verification:** `geometry_reverification.json` (CPU `load_aligned_case`; origin delta 0; no resample; same-index = same plane).  
**Visual (existing figures):** **REDACTED_CASE_ID** and **REDACTED_CASE_ID** → strong multi-plane edge mismatch on shared grid; **REDACTED_CASE_ID** → milder / possible mismatch.  
**Code defect:** none found (no auto-warp / no split change).  
**Next-training decision:** **CONDITIONAL GO** — primary n=24 + mandatory sensitivity n=21 (exclude 085/066/039); disclosure required; **not** registration-certified; **not** approved to train until user checklist sign-off.  
**Val-24 geometry cohort:** still 24/24 `PASS_GEOMETRY`, 0 pipeline resamples (issues are not a systematic loader failure).

---

# U-Net L1 + SSIM — authorized training + validation (2026-10-17)

**Standalone experiment report (detailed):** [`outputs/reports/unet_l1_ssim_training_report_2026-10-17.md`](../outputs/reports/unet_l1_ssim_training_report_2026-10-17.md)  
**Key verified conclusion:** training completed; `best_mae.pt` **epoch 72** (slice-val MAE **117.93 HU**); native n=24 MAE **129.77** vs Pix2Pix **130.37** (−0.60 HU) with bone/dense-bone gains and **air MAE regression** — small overall edge, not a decisive or clinical win.  
**Config:** `configs/unet_l1_ssim_256_hn_seed42.yaml`  
**Run:** `outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42`  
**Loss:** \(\mathcal{L}=100\cdot\mathrm{L1}+50\cdot(1-\mathrm{SSIM})\); `adversarial_training: false`; `ssim_data_range: 2.0`.  
**Checkpoint:** `best_mae.pt` epoch **72**; slice-val MAE **117.93 HU** (primary val MAE selection only).  
**Viz QA (pre-train):** `outputs/reports/visualization_qa_2026-10-17/` — display defect fixed; stop condition not triggered.  
**Preflight:** `…/unet_l1_ssim_pretraining_review/final_launch_preflight.json` (`preflight_pass: true`).  
**Run-local completion note:** `…/20261017_133339_…/reports/completion_report.md`

**Native-volume primary n=24 (vs Pix2Pix baseline `20261009_084905_…`):**  
overall MAE 129.77 vs 130.37 (−0.60 HU); bone MAE −16.4 HU; dense ≥500 HU −15.6 HU; soft −1.6 HU; **air +9.6 HU**; SSIM +0.001.  
**Sensitivity n=21:** same directions (MAE −0.38 HU; bone −17.9 HU; air +10.4 HU).  
**Qualitative:** `reports/phase4_bone_and_visuals/figures/` (model-independent picks + labeled flagged cases).  
**Test set:** not evaluated for this workflow. **Not** clinical/dose-ready.

---

# Final model-selection dossier + storage guard (2026-10-18)

**Dossier:** `outputs/reports/final_model_selection_dossier_2026-10-18.md`  
**Analysis:** `outputs/reports/final_model_selection_analysis_2026-10-18/` (bootstrap CIs, convergence plots, master CSV)  
**Recommendation (for user approval, not auto-frozen at dossier time):** U-Net L1+SSIM as overall candidate; dense-aux as bone specialist; overall MAE gain vs baseline modest (bootstrap CI includes 0); bone/soft gains and air regression significant. Subsequent 2.5D and A1 comparators **did not replace V1**.  
**Storage policy:** `docs/project_storage_policy.md`  
**Guard report:** `outputs/reports/storage_guard_implementation_2026-10-18.md`  
**Tests:** `tests/test_storage_guard.py`. No automatic deletion.

---

# 2.5D 3-channel U-Net comparator (2026-10-19)

**Config:** `configs/unet_l1_ssim_2p5d3_256_hn_seed42.yaml` (`mri_neighbour_radius: 1`; same L1+SSIM as V1; `adversarial_training: false`).  
**Completed run:** `outputs/runs/20261019_084803_unet_l1_ssim_2p5d3_256_hn_seed42_seed42` (`best_mae.pt` epoch **51**; slice-val MAE 116.49 HU). Incomplete first run `20261019_082139_…` must not be used.  
**Report:** `outputs/reports/2p5d_native_validation_comparison_2026-10-19.md`  
**Native n=24 vs V1:** overall MAE −1.58 HU (bootstrap 95% CI includes 0); air better; bone/dense point estimates worse; signed bone more under-dense (CI excludes 0). **Do not replace V1.**  
**Sensitivity n=21:** supplementary only; does not certify registration of the remaining 21.

---

# A1 dense-bone-guidance fine-tune comparator (2026-10-20)

**Config:** `configs/unet_l1_ssim_dense_guide_finetune_hn_seed42.yaml` (inherits unused draft `configs/unet_l1_ssim_dense_guide_hn_seed42.yaml`; that draft was **not** the trained run).  
**Run:** `outputs/runs/20261020_094624_unet_l1_ssim_dense_guide_finetune_hn_seed42_seed42` (`best_mae.pt` epoch **15**).  
**Loss:** nested dense-bone L1 λ=0.015 on reference CT HU ≥ 500 ∩ mask; MRI-only inference (`ct_path=None`).  
**Reports:** `outputs/reports/bone_guidance_a1_training_report_2026-10-20.md`, `a1_vs_v1_native_validation_2026-10-20.md`, `a1_vs_v1_sensitivity_n21_2026-10-20.md`.  
**Native n=24 vs V1:** overall MAE +0.07 HU (CI includes 0); dense-bone −7.68 HU (CI excludes 0); soft-tissue **+1.16 HU** (CI excludes 0); air better. Mixed; **do not replace V1.**  
**Sensitivity n=21:** supplementary. Primary decisions remain n=24.

---

# Next-experiment acceptance gates (2026-10-13)

**DRAFT (historical):** `outputs/reports/adaptive_tissue_weighting/next_experiment_acceptance_gates_DRAFT.md`  
Proposed soft-tissue / overall MAE guardrails would **reject** the frozen dense-aux λ=0.015 candidate by design. U-Net L1+SSIM was separately user-authorized (2026-10-17) under registration CONDITIONAL GO.

---

# GitHub hygiene

**Committed / intended for Git:** source (`src/`), scripts, configs (templates; not `local.yaml`), tests, docs, README, `pyproject.toml`, lockfile, CI workflow, and compact `outputs/reports/**/*.md,csv,json` allowed by `.gitignore`.

**Never committed:** `SynthRAD2025/`, `data/processed/`, manifests with local paths, splits, checkpoints, run directories, prediction caches, PNG montages, `.venv/`, `configs/local.yaml`, `*.mha` / `*.npz` / `*.pt`, storage-cleanup dry-run dumps.

---

# Known limitations

- Pretraining registration QC was 4/24 patients (visually inconclusive). Superseded in coverage by `registration_qc_validation24/` (24/24 geometry pass; visual review still required; still **not** full registration certification).
- Targeted review of REDACTED_CASE_ID / REDACTED_CASE_ID / REDACTED_CASE_ID: shared-grid confirmed; visual residuals unexplained by metadata → strong visual misalignment (085/066) / milder possible (039); resolved as **CONDITIONAL GO** with sensitivity analysis (`registration_qc_resolution_2026-10-15/`).
- Dense-aux λ=0.015: soft-tissue regression; not an overall MAE win; freeze marks research-only.
- U-Net L1+SSIM: small overall MAE gain; bone improved; **air MAE worsened**; residual bone MAE still large (~290 HU); not clinical/dose-ready.
- Checkpoint `git_commit` null on dense-aux `best_mae.pt`.
- Review75 YAML resolves `validation.mode: full` / `skip_ms_ssim: false` while the parent fast config remains `fast`. `tests/test_review_point.py::test_review75_config_inherits_adaptive_fast_controls` asserts that intended override (do not flip the YAML to `fast`).

---

# Future Work

## sCT → DICOM CT series
**Status:** FUTURE WORK — see `docs/FUTURE_DICOM_EXPORT.md`

## Dosimetry / gamma
Interface stubs only. No fabricated dose results.

---

# GitHub push record

| Field | Value |
|-------|--------|
| Repository | https://github.com/Ashleshcode/3rd_sem_EL.git |
| Branch | `main` |
| Prior tip | `e573d24` — Harden HN cohort validation and training checks |
| Dense-aux prep commit | `1696196` — Prepare dense-bone L1 lambda 0.015 experiment |
| Full dense-aux training | **not started** at prep time |
