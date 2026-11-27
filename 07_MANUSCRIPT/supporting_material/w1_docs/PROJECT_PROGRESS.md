# Project Progress - Interpretable MRI-to-sCT (SynthRAD2025 Task 1 HN)

Authoritative running record of work that has **actually** been completed in this repository.  
Statuses: **DONE** · **IN PROGRESS** · **NOT STARTED** · **BLOCKED** · **FUTURE WORK**

---

# Current Project Status

**Overall status:** Five-method comparison packaged in **final model-selection dossier** (2026-10-18); recommended research candidate for review = **U-Net L1+SSIM** (not auto-frozen). Intermediate epoch checkpoints cleaned (~102 GB). **Storage guard** added for future launches. Registration: **CONDITIONAL GO**. Test set not used for selection.  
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
| U-Net L1+SSIM training + val comparison | **DONE** (`20261017_133339_unet_l1_ssim_256_hn_seed42_seed42`) |
| Intermediate epoch checkpoint cleanup | **DONE** (`checkpoint_cleanup_2026-10-18.md`; ~102 GB) |
| Final model-selection dossier + bootstrap | **DONE** (`final_model_selection_dossier_2026-10-18.md`) — **awaiting user freeze** |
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
**Recommendation (for user approval, not auto-frozen):** U-Net L1+SSIM as overall candidate; dense-aux as bone specialist; overall MAE gain vs baseline modest (bootstrap CI includes 0); bone/soft gains and air regression significant.  
**Storage policy:** `docs/project_storage_policy.md`  
**Guard report:** `outputs/reports/storage_guard_implementation_2026-10-18.md`  
**Tests:** `tests/test_storage_guard.py` (11 passed). No training/inference launched for this packaging.

---

# Next-experiment acceptance gates (2026-10-13)

**DRAFT (historical):** `outputs/reports/adaptive_tissue_weighting/next_experiment_acceptance_gates_DRAFT.md`  
Proposed soft-tissue / overall MAE guardrails would **reject** the frozen dense-aux λ=0.015 candidate by design. U-Net L1+SSIM was separately user-authorized (2026-10-17) under registration CONDITIONAL GO.

---

# GitHub hygiene

**Committed:** source (`src/`), scripts, configs (templates), tests, docs, README, `pyproject.toml`, lockfile, CI workflow.

**Never committed:** `SynthRAD2025/`, `data/processed/`, manifests with local paths, splits, checkpoints, `outputs/`, `.venv/`, `configs/local.yaml`, `*.mha` / `*.npz` / `*.pt`.

---

# Known limitations

- Pretraining registration QC was 4/24 patients (visually inconclusive). Superseded in coverage by `registration_qc_validation24/` (24/24 geometry pass; visual review still required; still **not** full registration certification).
- Targeted review of REDACTED_CASE_ID / REDACTED_CASE_ID / REDACTED_CASE_ID: shared-grid confirmed; visual residuals unexplained by metadata → strong visual misalignment (085/066) / milder possible (039); resolved as **CONDITIONAL GO** with sensitivity analysis (`registration_qc_resolution_2026-10-15/`).
- Dense-aux λ=0.015: soft-tissue regression; not an overall MAE win; freeze marks research-only.
- U-Net L1+SSIM: small overall MAE gain; bone improved; **air MAE worsened**; residual bone MAE still large (~290 HU); not clinical/dose-ready.
- Checkpoint `git_commit` null on dense-aux `best_mae.pt`.
- Pre-existing failing test: `tests/test_review_point.py::test_review75_config_inherits_adaptive_fast_controls` (expects validation mode `fast`, config resolves `full`).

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
