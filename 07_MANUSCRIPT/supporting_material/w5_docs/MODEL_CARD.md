# Model card — MRI→sCT (SynthRAD2025 Task 1 HN)

## Intended use

Academic research on paired MRI-to-synthetic-CT translation for **head-and-neck** radiotherapy **image-domain** evaluation.

**Current default reference:** frozen single-slice L1+SSIM U-Net **V1**  
(`configs/unet_l1_ssim_256_hn_seed42.yaml`; `best_mae.pt` epoch **72**).

Completed **2.5D** (3-channel MRI) and **A1** dense-bone-guidance models are **research comparators**. They are not established replacements for V1. Earlier Pix2Pix / tissue-weighted runs are historical baselines. See [team/PROJECT_STATUS.md](team/PROJECT_STATUS.md) and [team/MODEL_RESULTS.md](team/MODEL_RESULTS.md).

## Not intended use

- Clinical radiotherapy planning
- Replacement of planning CT
- Dose calculation, DVH, or gamma analysis (interfaces exist; no fabricated dose results)
- Deploy-time “error maps” or uncertainty maps treated as true error
- Using **reference CT** as an inference input (CT is training/evaluation only)
- Center D, thorax, abdomen, or any anatomy other than Task 1 Head & Neck

## Dataset

SynthRAD2025 **Task 1**, **Head & Neck** only, Centers **A** and **C** only. Center D is licensing-restricted and excluded from default configs. Patient volumes are user-provided and **not redistributed** in Git.

Internal split (seed 42): train 110 / validation 24 / test 22. Checkpoint selection and model comparison use **validation only**. Provenance: [DATASET_PROVENANCE.md](DATASET_PROVENANCE.md).

## Preprocessing

- MRI: volume-level robust percentile normalization inside the patient mask → approximately [-1, 1]
- CT (train/eval only): clip [-1024, 3071] HU → [-1, 1]; metrics after inverse transform to HU
- Axial slices filtered by configurable `min_mask_fraction`
- Arrays: `[z, y, x]` after SimpleITK
- Geometry matching does **not** certify anatomical MRI–CT correspondence (see limitations)

## Architecture (V1)

- 2D U-Net generator, 1 MRI channel → 1 sCT channel (`mri_neighbour_radius=0`)
- Non-adversarial: `adversarial_training: false` (no PatchGAN at train or inference)
- Loss: \(100\cdot\mathrm{L1}+50\cdot(1-\mathrm{SSIM})\) on normalized CT
- Inference (`scripts/infer.py`): **MRI + mask only**; `ct_path=None`

Pix2Pix (U-Net + conditional PatchGAN, λ_L1 = 100) is the historical baseline, not the current default.

## Evaluation

Two protocols that **must not** be mixed:

| Protocol | What it is | V1 example |
|----------|------------|------------|
| **A — native-volume, patient-equal** | Full volumes, HU metrics inside the patient mask, patients equally weighted. Comparison / reporting protocol. | Overall MAE **129.77 HU** on val n=24 |
| **B — slice-equal train/val MAE** | Mean over retained slices during training. Used only to pick `best_mae.pt`. | **117.93 HU** at epoch 72 |

Primary comparison cohort: seed-42 **validation n=24**. Supplementary n=21 excludes `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, `REDACTED_CASE_ID` (registration concerns). Numbers, CIs, and comparator tables: [team/MODEL_RESULTS.md](team/MODEL_RESULTS.md), `outputs/reports/unet_l1_ssim_training_report_2026-10-17.md`, `outputs/reports/final_model_selection_dossier_2026-10-18.md`.

Ground-truth spatial error maps require reference CT and are **research/eval only**. MRI-only inference has no true error map.

**None of the existing results establishes clinical validity, dose accuracy, or external generalization.**

## Known limitations

See [LIMITATIONS.md](LIMITATIONS.md).

- Research prototype; not a clinically validated system.
- Residual bone error remains large (V1 native-volume bone MAE ≈ 289 HU). Air vs bone trade-offs appear across methods.
- Registration is **not certified**. Val-24 geometry can match while visual MRI–CT mismatch remains, especially `REDACTED_CASE_ID` / `REDACTED_CASE_ID` (stronger) and `REDACTED_CASE_ID` (milder). Report: `outputs/reports/registration_qc_resolution_2026-10-15/registration_qc_resolution_report.md`.
- Domain shift across centers/scanners can degrade performance; only A and C are in scope.
- Internal metrics are not claimed identical to the official SynthRAD2025 evaluator.
- No deploy-time ground-truth error map. Dosimetric validation is absent.
