# Manuscript evidence guide — MRI-to-sCT (HN)

**Scope:** Interpretable MRI-to-sCT translation for Head & Neck radiotherapy (SynthRAD2025 Task 1 HN).  
**Archive role:** source-traceable evidence only. This file does **not** draft the IEEE paper.

## Current model decision (explicit)

The **current selected image-reconstruction reference is V1** (full-FOV U-Net L1+SSIM, checkpoint SHA `7857967d…0164`).  
Both later V1-preserving refiners were **NOT_ACCEPTED** under their predeclared 8-criteria screens:

- RBF (2026-11-26): soft-tissue leakage / centre / severe-patient failures.
- BCR bone-core (2026-11-26): soft MAE CI and Centre C soft failures (despite denser bone gains and near-zero FP-bone delta).

**Dosimetric calculations, medical-physics/doctor validation, and final paper conclusions remain pending** unless/until separate completed evidence appears (none found in this collection).

---

## 1. Project timeline (earliest → latest)

See `MASTER_EXPERIMENT_TIMELINE.csv`. Spine:

1. Inception + Pix2Pix HN baseline (`<W1>`, Oct 2026).
2. Bone-weighted / adaptive / dense-aux Pix2Pix.
3. Training readiness → **V1 U-Net L1+SSIM** (17 Oct) → model selection dossier (18 Oct).
4. 2.5D and A1 dense-guide comparisons (19–20 Oct).
5. Edge-aware / sharpness (28 Oct); feature-analysis review (12 Nov).
6. Edge Protocol A + native-patch feasibility (21 Nov) on primary.
7. Native-patch trial worktree: native-patch / dense-aux training + Protocol A (22 Nov).
8. Option B design/pilot (24 Nov) → Protocol A real validation + G4/G5 (25 Nov).
9. Seed-null exploratory audit (26 Nov, partial).
10. RBF V1-preserving refiner rejected (26 Nov).
11. BCR bone-core refiner rejected (26 Nov).
12. **Pending:** dosimetry + specialist review + paper.

Worktree map: early runs/reports live primarily on `<W1>`; late Option B/refiner evidence on `<W5>`. Integration / edge_aware / feature_analysis roots are thinner bridges.

## 2. Proposed IEEE narrative outline (evidence-backed)

1. Introduction — HN sCT need; SynthRAD2025 HN scope; interpretability motivation (`PROJECT_SPEC`, `MODEL_CARD`).
2. Data — licensing A/C, D excluded; frozen split; geometry/normalisation (`DATASET_PROVENANCE`, `DATA_PROTOCOL`, `MASTER_COHORT_PROTOCOL`).
3. Methods — V1 architecture & training; evaluation Protocol A tissue bins; optional subsections for failed refiners as negative results.
4. Results — V1 validation metrics; comparator experiments (A1/2.5D/native-patch/Option B) with explicit protocol versions; rejected refiners.
5. Discussion — bone underestimation persistence; boundary leakage; why V1 retained.
6. Limitations — internal validation reuse; no dosimetry yet; literature citations pending.
7. Conclusion — V1 as image-domain reference pending dosimetric/clinical evaluation.

## 3. Methods details evidenced now

- Dataset/task/centres/split sizes/seed (`MASTER_COHORT_PROTOCOL.csv`).
- Tissue bins air/soft/bone/dense (`tissue_regions.py` / Protocol A docs).
- V1 architecture, loss, checkpoint identity (`MODEL_CARD`, training report, SHA registry).
- Protocol A patient-equal + bootstrap conventions (Option B / refiner analysis modules).
- RBF/BCR architectures, frozen coefficients, gates, OOF threshold rule (their `REPORT.md` / freeze JSONs).

## 4. Result claims that can be stated (with sources)

| Claim | Source |
|---|---|
| V1 selected in Oct 2026 dossier | `final_model_selection_dossier_2026-10-18.md` |
| V1 native val patient metrics exist for n=24 | `.../native_val_comparison/patient_metrics_n24.csv` (model=`unet_l1_ssim`) |
| RBF bone −7.8 HU / soft +2.58 HU / NOT_ACCEPTED | RBF `key_results_table` + `internal_screen_decision.json` |
| BCR dense-bone −18.7 HU / soft +1.98 HU / NOT_ACCEPTED | BCR same artefacts |
| BCR outside-MRI-body corrections = 0 | BCR patient_metrics columns |
| Option B G5 artefacts exist | `option_b_protocol_a_validation_real_20261125_223515/.../g5_decision.json` |

Map also in `CLAIM_TO_EVIDENCE.csv` and `MASTER_PAIRED_EFFECTS.csv`.

## 5. Negative / rejected approaches to report

- Bone-weighted / adaptive Pix2Pix lineages (historical; did not become final reference).
- A1 / 2.5D as alternatives to V1 (comparison reports).
- Native-patch and Option B pilots (development line; not promoted over V1 in final decision).
- **RBF** and **BCR** refiners — both formally NOT_ACCEPTED; report failures and leakage analyses.

## 6. Exploratory / post-hoc labels required

- Validation n=24 has prior use (G5 / multiple model decisions) — label exploratory internal validation for refiners.
- Option B seed-null stages 2–3 incomplete.
- Any post-hoc V1 CSV row correction (baseline vs unet_l1_ssim) — discrepancy D001.

## 7. Pending items

- Dosimetric evaluation.
- Medical-physics / doctor review.
- Formal bibliography / IEEE paper drafting (out of scope for this archive).
- External validity / official SynthRAD evaluator parity (explicitly not claimed in `METRICS.md` / `LIMITATIONS.md`).

## 8. Suggested tables/figures (data dependencies)

| Item | Dependency |
|---|---|
| Table: cohort/split | `MASTER_COHORT_PROTOCOL.csv` |
| Table: model registry | `MASTER_MODEL_REGISTRY.csv` |
| Table: V1 metrics | native_val_comparison CSVs |
| Table: RBF/BCR paired effects | `MASTER_PAIRED_EFFECTS.csv` + original paired_effects CSVs |
| Table: acceptance criteria | RBF/BCR `internal_screen_table.md` |
| Fig: training curves / paired deltas | `evidence/figures/` copies from refiner report folders |
| Fig: timeline | `MASTER_EXPERIMENT_TIMELINE.csv` |

Do not use patient scan panels from clinical volumes (excluded from archive).

## 9. Open questions for researcher confirmation

1. Which A1/2.5D/native-patch numeric rows are manuscript-primary vs supplementary?
2. Exact G5 decision text to quote (arm A vs B) — confirm preferred versioned JSON.
3. Whether any earlier alternative split existed before seed42 (not found as competing frozen split; confirm).
4. Registration-flagged three-patient sensitivity cohort IDs — confirm from QC reports before naming.
5. Literature list approval (currently empty bib).
6. Whether primary-root `test_best_mae_epoch70*` may ever be cited (archive inventories only; test content excluded).
