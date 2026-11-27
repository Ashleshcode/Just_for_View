# Dataset provenance — SynthRAD2025 Task 1 HN

## Release

| Field | Value |
|-------|--------|
| Name | SynthRAD2025 |
| Task | Task 1 (MRI → CT) |
| Anatomy (this project) | Head & Neck (HN) |
| Source | Official SynthRAD2025 training release |
| Local layout (project-relative) | `SynthRAD2025/synthRAD2025_Task1_Train/Task1/HN/<patient_id>/{mr,ct,mask}.mha` |
| Configuration | `SYNTHRAD_DATASET_ROOT` or `configs/local.yaml` or `dataset.root` in YAML |

The extract also contains `Task1/AB` and `Task1/TH`; **this project uses HN only**.

A non-patient helper directory `overviews/` may exist under HN and is skipped by the manifest builder.

## Centers

| Center | Role in this project |
|--------|----------------------|
| A | Included in primary unrestricted cohort |
| C | Included in primary unrestricted cohort |
| D | Detected if present; **excluded** from primary experiments (restricted licensing) |

Primary experimental cohort: **Center A + Center C**.

Exact on-disk counts are recorded in `outputs/reports/dataset_inspection.json` after running `scripts/inspect_dataset.py` (do not invent counts in docs).

## Split

| Field | Value |
|-------|--------|
| Type | Patient-level internal split |
| Ratios | 70% train / 15% validation / 15% internal test |
| Seed | 42 |
| Stratification | By center when possible |
| Output | `data/splits/split_seed42.json` (+ `train.txt` / `val.txt` / `test.txt`) |

This is **not** the official SynthRAD challenge test set. It is an internal held-out test set for research development.

## Safety

- Raw MHA volumes are read-only source material.
- Never commit `SynthRAD2025/`, `data/processed/`, manifests with PHI concerns, checkpoints, or NPZ slices.
- Prefer project-relative paths in manifests.

## Version note

If a release identifier is available in official challenge materials, record it here when known. On-disk evidence for this extract includes `Task1/HN/overviews/1_HN_train_parameters.xlsx`.
