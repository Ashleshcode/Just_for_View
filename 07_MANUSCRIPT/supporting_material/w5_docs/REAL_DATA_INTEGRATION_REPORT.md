# Real SynthRAD2025 Integration Report

**Date:** 2026-10-08  
**Project root:** `<W1>`  
**Dataset (project-relative):** `SynthRAD2025/synthRAD2025_Task1_Train/Task1/HN`  
**Config:** `SYNTHRAD_DATASET_ROOT` / `configs/local.yaml` / `dataset.root` in YAML  

---

## A. Actual dataset discovered

| Item | Count (on disk) |
|------|-----------------|
| Top-level dirs under HN | 157 |
| Patient dirs (`1HN[A-Z]###`) | **156** |
| Skipped non-patient | `overviews` (1) |
| Center A | **91** |
| Center C | **65** |
| Center D | **0** (not present in this extract) |
| Complete mr/ct/mask triplets | **156** |
| Missing MRI / CT / mask | **0 / 0 / 0** |
| Primary unrestricted cohort (A+C) | **156** |

**Why not ~221?** The full HN train set is often described as 91+65+65 (A/C/D). This extract contains **Task1/HN with Centers A and C only**. No `1HND*` folders exist under the local train tree. Sibling anatomies `Task1/AB` and `Task1/TH` are present but unused.

Inspection: `outputs/reports/dataset_inspection.json`

---

## B. Manifest

| Artifact | Location |
|----------|----------|
| CSV | `data/manifests/full_manifest.csv` |
| JSON | `data/manifests/full_manifest.json` |
| Entries | **156** |
| Paths | Project-relative (portable within repo) |
| Valid + allowed | **156** |

---

## C. Validation

| Metric | Value |
|--------|-------|
| TOTAL DISCOVERED | 156 |
| TOTAL USABLE (valid + allowed A/C) | **156** |
| TOTAL EXCLUDED | **0** |
| Exclusion reasons | none |

Report: `outputs/reports/dataset_validation.json`

---

## D. Split (internal held-out; seed 42)

| Split | Patients | Center A | Center C |
|-------|----------|----------|----------|
| Train | **110** | 64 | 46 |
| Validation | **24** | 14 | 10 |
| Internal test | **22** | 13 | 9 |
| **Patient overlap** | **0** | | |

Files: `data/splits/split_seed42.json`, `train.txt`, `val.txt`, `test.txt`  

This is **not** the official SynthRAD challenge test set.

---

## E. Preprocessing

| Metric | Value |
|--------|-------|
| Patients processed | **156** |
| Slices retained | **12,539** |
| Slices discarded (mask fraction) | **1,557** |
| Train slices | **8,750** |
| Val slices | **1,969** |
| Test slices | **1,820** |
| Patient overlap after slicing | **0** |
| Index | `data/processed/index.json` |
| Summary | `data/processed/preprocess_summary.json` |

Each index record stores `patient_id`, `center`, `split`, `slice_index`, path, geometry, and normalization metadata.

---

## F. Visual QA

| Item | Value |
|------|-------|
| Output dir | `outputs/data_qc/` |
| Panels | **12** PNGs |
| Layout | MRI \| GT CT (W/L 400/40) \| Mask |
| Coverage | Center A + C × train / val / test |

Sample panels (`REDACTED_CASE_ID`, `REDACTED_CASE_ID`, etc.) show aligned MRI/CT, correct axial orientation, and matching patient-outline masks. No obvious flip/shift.

---

## G. Debug training (real data smoke test)

| Item | Result |
|------|--------|
| Command | `python scripts/train.py --config configs/debug.yaml --debug` |
| Status | **PASSED** |
| Run dir | `outputs/runs/20261008_222054_debug_pipeline_seed42` |
| Device | CUDA RTX 4060 8 GB |
| Train/val slices used | 8750 / 1969 (2 batches/epoch only) |
| Checkpoints | `latest.pt`, `best_mae/psnr/ssim.pt`, epoch checkpoints |
| Sample panels | `samples/epoch_0000_sample.png`, `epoch_0001_sample.png` |
| CSV / TensorBoard | present |
| Non-finite weights | **0** |
| Scientific meaning | **None** — smoke test only |

Also verified: `pytest` **21 passed**; `scripts/synthetic_e2e.py` **PASS**; ruff clean.

---

## H. Pipeline changes for real data

| File | Why |
|------|-----|
| `configs/base.yaml` | Default root → extracted HN tree |
| `configs/local.yaml` (+ `.example`) | Machine overlay (gitignored) |
| `configs/debug.yaml` | Keep 256² to match real NPZ |
| `src/synthrad_sct/config.py` | Merge `local.yaml`; debug no longer rewrites image size |
| `src/synthrad_sct/data/manifest.py` | Skip `overviews`; portable paths; finite checks; inclusion fields |
| `src/synthrad_sct/data/preprocessing.py` | Resolve relative paths; store center/split provenance |
| `scripts/inspect_dataset.py` | Real center/missing report |
| `scripts/preprocess.py` | Split provenance + slice leakage summary |
| `scripts/data_qc.py` | **New** visual QA |
| `scripts/evaluate.py` | Resolve relative paths |
| `.gitignore` | Ignore `SynthRAD2025/`, `configs/local.yaml` |
| `docs/DATASET_PROVENANCE.md` | Provenance |
| `docs/REAL_DATA_INTEGRATION_REPORT.md` | This report |

Raw dataset was **not** copied or modified.

---

## I. Next command — first real research training

```powershell
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe scripts\train.py --config configs\pix2pix_256.yaml
```

That starts the full Pix2Pix baseline (100 epochs, batch size 2, AMP). Do **not** treat prior debug metrics as research results.
