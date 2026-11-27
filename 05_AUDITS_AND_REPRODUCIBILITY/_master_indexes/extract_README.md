# Readable extract from master MRI-to-sCT archive

This folder is a **small, inspectable companion** to  
`master_mri_to_sct_research_archive_20261126.zip` (~342 MB).  
The large ZIP was **not rebuilt or modified**.

## What to open first

1. `MASTER_ARCHIVE_INDEX.md` — worktrees, timeline, staging tree, document map  
2. `MASTER_EXPERIMENT_REGISTRY.csv` — models, configs, seeds, metrics, checkpoint hashes  
3. `DISCREPANCY_REGISTER.csv` — conflicting historical values  
4. Bundles below (text/CSV/JSON only; ~2 MB total)

## Bundles

| Folder | Contents |
|---|---|
| `bundle_01_baseline_pix2pix_v1/` | Protocol docs, V1 config/report, selection dossier, V1 val metrics |
| `bundle_02_reconstruction_analyses/` | 2.5D/A1/selection tables, native-patch docs/reports, edge Protocol A |
| `bundle_03_option_b/` | Option B protocol + validation/G4/G5 + seed-null extracts |
| `bundle_04_final_refinement_rbf_bcr/` | RBF + BCR reports, screen decisions, paired effects, run manifests |

`indexes/` copies the master CSVs/MD from the staging archive for convenience.  
`BUNDLE_FILE_MANIFEST.csv` lists every copied file with source path and SHA-256.

## Bottom line for the paper

**V1 remains the selected image-domain reference.** RBF and BCR are NOT_ACCEPTED. Dosimetry/clinical review still pending.
