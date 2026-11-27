# Project status

**Snapshot date:** 2026-10-21  
**Git (verified at documentation time):** branch `main`, commit `a456fa76e8baa32758314e3dd9b9a99209603fb5` (“Record dense-aux prep commit hash in PROJECT_PROGRESS”), remote `https://github.com/Ashleshcode/3rd_sem_EL.git`.  
**Working tree:** additional local research files (V1 / 2.5D / A1 configs, reports, some library/tests) may be present on the project-lead machine and **not** all on `origin/main`.

This page distinguishes **established findings** (measured, reported) from **hypotheses** and **proposed future work**. It does not authorize training.

## What is implemented and evaluated

- End-to-end 2D MRI→sCT pipeline: manifest, seed-42 split, preprocessing, training, native-volume evaluation, MRI-only inference (`scripts/infer.py` passes `ct_path=None`).
- Storage guard: never auto-deletes; preflight before expensive jobs (`docs/project_storage_policy.md`).
- Registration QC on the 24 validation patients: geometry pass; visual residuals remain on three Center C cases; decision **CONDITIONAL GO** (`outputs/reports/registration_qc_resolution_2026-10-15/`).
- Completed model family (all HN A+C, seed 42, checkpoint = min **slice-val MAE**):

| Experiment | Status | Role |
|------------|--------|------|
| Pix2Pix baseline | Completed (epoch 70 `best_mae.pt`) | Historical baseline |
| Bone-weighted L1 (w=2) | Completed, early-stopped (epoch 71) | Not competitive overall |
| Adaptive tissue | Completed, early-stopped (epoch 61) | Not competitive overall |
| Dense-aux λ=0.015 | Completed (epoch 68) | Bone specialist; hurts soft tissue |
| **U-Net L1+SSIM V1** | Completed (epoch 72) | **Frozen default reference** |
| 2.5D 3-channel U-Net | Completed restart (epoch 51); incomplete first run left on disk | Research comparator |
| A1 dense-bone fine-tune of V1 | Completed (epoch 15) | Research comparator |

Sources: `docs/PROJECT_PROGRESS.md`, `outputs/reports/final_model_selection_dossier_2026-10-18.md`, V1 / 2.5D / A1 native-volume reports listed in [ARTIFACTS_INDEX.md](ARTIFACTS_INDEX.md).

## Frozen reference model

**Default remains the frozen single-slice L1+SSIM U-Net V1.**

- Config: `configs/unet_l1_ssim_256_hn_seed42.yaml` (file header still says “DRAFT”; that header is leftover — the run completed).
- Run: `outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42` (**local-only**)
- Checkpoint: `checkpoints/best_mae.pt`, epoch **72**, SHA-256 `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164`
- Loss: \(100\cdot\mathrm{L1}+50\cdot(1-\mathrm{SSIM})\); `adversarial_training: false`
- Slice-val MAE **117.93 HU** (training protocol; **not** interchangeable with native-volume MAE)

**2.5D and A1 are not the new default winner.** Keep them as documented comparators.

## Established findings (validation)

Native-volume, patient-equal, seed-42 **validation** (primary **n=24**). Details and CIs: [MODEL_RESULTS.md](MODEL_RESULTS.md).

- V1 overall MAE **129.77 HU** vs Pix2Pix **130.37 HU** (Δ −0.60; bootstrap 95% CI includes 0). Bone/soft improved vs Pix2Pix; **air worsened** (CI excludes 0). Residual bone MAE ≈ **289 HU**.
- Dense-aux is the strongest dense-bone specialist vs Pix2Pix and **worsens soft-tissue MAE**.
- Bone-weighted and adaptive are worse overall than Pix2Pix.
- **2.5D vs V1:** overall MAE −1.58 HU (CI includes 0); air better; bone/dense point estimates worse; signed bone more under-dense (CI excludes 0). Do not replace V1.
- **A1 vs V1:** overall MAE +0.07 HU (CI includes 0); dense-bone −7.68 HU (CI excludes 0); soft-tissue **+1.16 HU** (CI excludes 0); air better. Mixed; do not replace V1.
- Sensitivity **n=21** (drop `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, `REDACTED_CASE_ID`) is supplementary. It does not certify the remaining 21 as well registered.

**None of this is clinical validation.**

## Hypotheses (not proven)

- L1+SSIM would yield large structural (SSIM) gains vs Pix2Pix — **only weakly supported** (SSIM deltas ~0.001).
- 2.5D context would help bone — **not supported** on native-volume bone/dense MAE.
- A1 dense-bone guidance would improve bone without a soft-tissue cost — **partially contradicted** (dense-bone better, soft-tissue worse).

## Registration-quality concerns

Report: `outputs/reports/registration_qc_resolution_2026-10-15/registration_qc_resolution_report.md`.

- Val-24 geometry: 24/24 `PASS_GEOMETRY`; no systematic loader resample.
- Visual mismatch on a **shared grid**: **REDACTED_CASE_ID** and **REDACTED_CASE_ID** strong; **REDACTED_CASE_ID** milder.
- Matching origin/spacing **does not** certify anatomical correspondence.
- Primary tables **keep** the three IDs; n=21 is mandatory disclosure, not a new split.
- CT-derived dense-bone labels (A1 train loss and dense MAE) can mix reconstruction error with residual misalignment.

Interpret patient-level bone/air numbers, especially at Center C, with that caveat.

## Test-set policy

- Checkpoint selection and model comparison use **validation only**.
- Internal test split exists (22 patients) in `data/splits/split_seed42.json` (gitignored locally; not in Git).
- Historical diagnostic inspection of the internal test set occurred earlier (`final_model_selection_dossier_2026-10-18.md`). That exploration **must not** be used to pick a model.
- Do not run new test-set evaluation unless the project lead authorizes a frozen, predeclared protocol.

## Open development tasks (collaboration)

- Imaging viewer (mock volumes, slice nav, W/L).
- Application session / file management.
- Mock inference adapter per [INTERFACE_CONTRACT.md](INTERFACE_CONTRACT.md).
- Keep data, weights, and secrets out of Git.

## Open paper / reporting tasks

- Write from existing native-volume tables; do not invent metrics.
- State V1 as default; 2.5D and A1 as mixed comparators.
- Disclose registration CONDITIONAL GO and n=21 sensitivity.
- Keep `docs/MODEL_CARD.md` aligned with frozen V1 as the default reference (2.5D / A1 remain comparators).

## Limitations (carry-forward)

See `docs/LIMITATIONS.md`. Research prototype only. No dose/gamma results. MRI-only inference has no GT error map. Internal metrics are not claimed identical to the official SynthRAD evaluator. Some checkpoints record `git_commit` as null.

## Next milestones (proposed, not authorized)

| Milestone | Type |
|-----------|------|
| Merge onboarding docs; contributors start UI/adapter work on CPU | Development |
| Optional later code PR for uncommitted V1/2.5D/A1 library files | Development (lead) |
| Paper draft from existing val tables | Reporting |
| Any new training / λ change / architecture | **Requires explicit lead authorization** and validation-only selection |
| Test-set lock and report | **Not opened** by this status page |

Storage: do not auto-delete; inspect `python scripts/storage_report.py` on the lead machine before large jobs.
