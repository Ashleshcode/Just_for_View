# Project overview

**Public review archive generated:** 2026-11-27T05:33:36Z  
**Topic:** Interpretable MRI-to-synthetic-CT (sCT) translation for head & neck radiotherapy planning research  
**Challenge scope:** SynthRAD2025 Task 1, Head & Neck, centres **A and C** (centre **D excluded** for licensing)

## Motivation

MRI provides excellent soft-tissue contrast for head-and-neck radiotherapy delineation, but conventional photon dose calculation workflows historically rely on CT Hounsfield units for electron/mass density. MRI-to-sCT methods aim to support MRI-dominated workflows by synthesising CT-like HU volumes from MRI. This project studies **image-domain** reconstruction quality, tissue-specific error structure, and interpretability (GT-based error maps), with dosimetric validation treated as a **separate, later** workstream.

## Selected image-domain reference (frozen V1)

- Architecture: full-FOV 256×256 U-Net (1→1, L1+SSIM)
- Run ID: `20261017_133339_unet_l1_ssim_256_hn_seed42_seed42`
- Best checkpoint: epoch 72 (`best_mae.pt`)
- SHA-256 (from freeze/eval provenance; weights **not** published): `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164`
- Status: **selected reference / fallback**. **Not** clinically or dosimetrically validated in this archive.

## What this archive is / is not

| Is | Is not |
|----|--------|
| Curated methodology, code, configs, aggregate metrics, audits | Raw MRI/CT/sCT volumes or masks |
| Experiment chronology including **negative** results | A claim of clinical readiness |
| Dosimetry **readiness** documentation (class C — not ready) | Completed dose/DVH/gamma results |
| Sanitised public mirror for external review | Redistribution of challenge raw data |
| Cohort-aggregate dosimetry inventories | Case-level anon_id / linkage tables |

## Navigation

1. `00_PROJECT_OVERVIEW/` — objectives, questions, timeline  
2. `01_DATASET_AND_PREPROCESSING/` — split, masks, governance  
3. `02_MODEL_IMPLEMENTATION/` — architecture notes + configs  
4. `03_EXPERIMENTS/` — register + evidence bundles  
5. `04_EVALUATION_AND_RESULTS/` — protocols and aggregate tables  
6. `05_AUDITS_AND_REPRODUCIBILITY/` — provenance and limitations  
7. `06_DOSIMETRY/` — readiness audit (NOT READY)  
8. `07_MANUSCRIPT/` — supporting docs / evidence guide  
9. `08_SOURCE_CODE/` — selected implementation  
10. `09_ARCHIVE_INDEX/` — manifest and exclusions  
