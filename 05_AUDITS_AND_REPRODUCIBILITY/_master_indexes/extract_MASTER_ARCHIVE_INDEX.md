# MASTER_ARCHIVE_INDEX

Readable extract generated from the existing staging archive
`master_mri_to_sct_research_archive_20261126` (ZIP preserved, not rebuilt).

## Parent ZIP
- Path: `<W5>\\outputs\\reports\\master_mri_to_sct_research_archive_20261126.zip`
- SHA-256: `﻿7fcfcda1ac1be8ba60dc46335f1b840d76893508c43d93da649e5af9783e7b50`
- Approx size: ~326–342 MB

## Source worktrees
### root_01_original_3rd_sem_EL
- Path: `<W1>`
- Exists: `True`
- Branch: `docs/collaboration-onboarding`
- HEAD: `81d6c2c4cffa195a5252ff9a26d9bf531d32a6b4`
- Occurrences in SOURCE_OCCURRENCES: 1045 (included/dedup pointers: 1045)

### root_02_integration_research_to_main
- Path: `<W2>`
- Exists: `True`
- Branch: `﻿integration/research-to-main`
- HEAD: `﻿40aec9def4a6fadc11a4891c135674770be195ce`
- Occurrences in SOURCE_OCCURRENCES: 256 (included/dedup pointers: 256)

### root_03_edge_aware_trial
- Path: `<W3>`
- Exists: `True`
- Branch: `﻿experiment/v1-edge-aware-2026-10-28`
- HEAD: `﻿6d385fb5b9b7ae286ac6ffe1cc28e52cee8b2ddf`
- Occurrences in SOURCE_OCCURRENCES: 258 (included/dedup pointers: 258)

### root_04_feature_analysis_to_main
- Path: `<W4>`
- Exists: `True`
- Branch: `﻿integration/feature-analysis-to-main`
- HEAD: `﻿e46887f146ec864f19f407493dfc736ae090886d`
- Occurrences in SOURCE_OCCURRENCES: 256 (included/dedup pointers: 256)

### root_05_native_fov_patch_trial
- Path: `<W5>`
- Exists: `True`
- Branch: `﻿experiment/native-fov-patch-unet-2026-11-21`
- HEAD: `﻿03ce1c8f57d082a3e83ba4c8bf3930c192e8503b`
- Occurrences in SOURCE_OCCURRENCES: 3407 (included/dedup pointers: 3407)

## Staging archive directory tree (top level)
```
_build_masters.py
_collector.py
ARCHIVE_ROOT_NAME.txt
CHECKPOINT_HASH_REGISTRY.csv
CLAIM_TO_EVIDENCE.csv
DISCREPANCY_REGISTER.csv
evidence/  (2823 files)
EVIDENCE_QUALITY_REGISTER.csv
LITERATURE_GAPS.md
MANIFEST_SHA256.csv
MANUSCRIPT_EVIDENCE_GUIDE.md
MASTER_COHORT_PROTOCOL.csv
MASTER_EXPERIMENT_TIMELINE.csv
MASTER_METRICS.csv
MASTER_MODEL_REGISTRY.csv
MASTER_PAIRED_EFFECTS.csv
README_FIRST.md
REFERENCES_MASTER.bib
REFERENCES_SOURCE_MAP.csv
reports/  (8 files)
reports_tmp_root_presence.csv
restricted_patient_level_metrics/  (82 files)
SOURCE_OCCURRENCES.csv
source_roots/  (5 files)
source_roots_snapshots/  (29 files)
```

### Notable subtrees
- `evidence/files_by_sha256/` — canonical deduplicated file bytes
- `evidence/figures/` — plot/diagram convenience copies
- `evidence/code_and_configs/` — selected code/config mirrors by root
- `restricted_patient_level_metrics/` — validation/dev patient-level CSVs (not test)
- `source_roots/` / `source_roots_snapshots/` — root path markers + git snapshots
- Master CSVs/MD at staging root — registries, discrepancy, manuscript guide

## Experiment timeline
- **2026-10** — `inception_and_pix2pix`: Project docs + Pix2Pix HN baseline  
  - status: `completed`; root: `<W1>`
  - evidence: `docs/PROJECT_SPEC.md; outputs/runs/20261009_084905_pix2pix_256_hn_seed42`
- **2026-10-10** — `bone_weighted_pix2pix`: Bone-weighted L1 Pix2Pix  
  - status: `completed`; root: `<W1>`
  - evidence: `docs/EXPERIMENT_BONE_WEIGHTED_L1.md; outputs/runs/20261010_082006_pix2pix_256_hn_bonew2_seed42`
- **2026-10-11/12** — `adaptive_dense_aux_pix2pix`: Adaptive tissue + dense-aux Pix2Pix  
  - status: `completed`; root: `<W1>`
  - evidence: `outputs/reports/adaptive_tissue_weighting; outputs/runs/20261012_075845_pix2pix_256_hn_dense_aux_l015_seed42`
- **2026-10-14/15** — `training_readiness`: U-Net L1 / L1+SSIM readiness reviews  
  - status: `completed`; root: `<W1>`
  - evidence: `outputs/reports/training_readiness_2026-10-14; training_readiness_2026-10-15`
- **2026-10-17** — `v1_unet`: V1 full-FOV U-Net L1+SSIM (best_mae epoch 72)  
  - status: `completed`; root: `<W1>`
  - evidence: `outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42; outputs/reports/unet_l1_ssim_training_report_2026-10-17.md`
- **2026-10-18** — `model_selection`: Final model selection dossier; V1 selected  
  - status: `completed`; root: `<W1>`
  - evidence: `outputs/reports/final_model_selection_dossier_2026-10-18.md`
- **2026-10-19/20** — `2p5d_and_a1`: 2.5D and A1 vs V1 native val  
  - status: `completed`; root: `<W1>`
  - evidence: `outputs/reports/2p5d_native_validation_comparison_2026-10-19; a1_vs_v1_native_validation_2026-10-20`
- **2026-10-28** — `edge_aware`: Edge-aware / sharpness trials  
  - status: `completed`; root: `<W1>`
  - evidence: `outputs/reports/v1_edge_aware_trial_2026-10-28; sct_sharpness_*`
- **2026-11-12** — `feature_analysis`: Feature-analysis branch review on primary  
  - status: `completed`; root: `<W1>`
  - evidence: `outputs/reports/feature_analysis_branch_review_2026-11-12`
- **2026-11-21** — `edge_protocol_a_patch_feasibility`: Edge Protocol A + native patch feasibility  
  - status: `completed`; root: `<W1>`
  - evidence: `outputs/reports/edge_aware_protocol_a_20261121; native_resolution_patch_feasibility_20261121`
- **2026-11-22** — `native_patch`: Native-patch U-Net / dense-aux + Protocol A  
  - status: `completed`; root: `<W5>`
  - evidence: `docs/NATIVE_PATCH_*; outputs/reports/native_patch_*_20261122`
- **2026-11-24** — `option_b_design_pilot`: Option B design, audits, overnight pilot  
  - status: `completed`; root: `<W5>`
  - evidence: `docs/OPTION_B_*; outputs/reports/option_b_*`
- **2026-11-25** — `option_b_protocol_a_validation`: Option B Protocol A real validation + G4/G5  
  - status: `completed`; root: `<W5>`
  - evidence: `outputs/reports/option_b_protocol_a_validation_real_20261125_223515`
- **2026-11-26** — `option_b_seed_null`: Seed-null/bias-shift/PR audit (stages 2-3 blocked)  
  - status: `completed_partial`; root: `<W5>`
  - evidence: `outputs/reports/option_b_seed_null_bias_shift_pr_audit_20261126`
- **2026-11-26** — `v1_preserving_refiner`: RBF-301/302/303 NOT_ACCEPTED (soft-tissue leakage)  
  - status: `completed_rejected`; root: `<W5>`
  - evidence: `outputs/reports/final_v1_preserving_bone_refinement_audit_20261126`
- **2026-11-26** — `bone_core_refiner`: BCR-401..405 NOT_ACCEPTED (soft CI + centre C soft)  
  - status: `completed_rejected`; root: `<W5>`
  - evidence: `outputs/reports/bone_core_refinement_final_audit_20261126`
- **pending** — `dosimetry_clinical_paper`: Dosimetry + medical-physics/doctor review + IEEE paper  
  - status: `pending`; root: ``

## Key document descriptions
- `README_FIRST.md` — Entry point for the master archive; warnings; current V1 decision
- `MANUSCRIPT_EVIDENCE_GUIDE.md` — IEEE-oriented claim map, timeline narrative, pending dosimetry
- `MASTER_EXPERIMENT_TIMELINE.csv` — Dated phase spine from Pix2Pix to BCR
- `MASTER_MODEL_REGISTRY.csv` — Model/run registry with architecture and status
- `MASTER_METRICS.csv` — Selected metric rows with evidence paths
- `MASTER_PAIRED_EFFECTS.csv` — RBF/BCR paired deltas vs V1 with CIs
- `MASTER_COHORT_PROTOCOL.csv` — Verified split counts and tissue-bin protocol
- `CHECKPOINT_HASH_REGISTRY.csv` — Hash strings only (no weights)
- `DISCREPANCY_REGISTER.csv` — Historical conflicts and manuscript treatment
- `SOURCE_OCCURRENCES.csv` — Every inventoried path × root × SHA
- `reports/COLLECTION_REPORT.md` — Collection method and counts
- `reports/ROOT_INVENTORY.md` — Per-root git/role summary
- `reports/QA_RESULT.md` — ZIP QA pass record

## This readable extract
- `MASTER_ARCHIVE_INDEX.md` (this file)
- `MASTER_EXPERIMENT_REGISTRY.csv`
- `DISCREPANCY_REGISTER.csv`
- `bundle_01_baseline_pix2pix_v1/` … `bundle_04_final_refinement_rbf_bcr/`
- `BUNDLE_FILE_MANIFEST.csv`

## Current scientific bottom line
**V1** (U-Net L1+SSIM, SHA `7857967d…0164`) remains the selected image-domain reference. 
RBF and BCR refiners are documented **NOT_ACCEPTED** negative results. Dosimetry/clinical review pending.
