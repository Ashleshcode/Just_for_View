# README — Master MRI-to-sCT Research Evidence Archive

**Created:** 2026-11-26 (collection)  
**Purpose:** Traceable evidence package from project origin (`<W1>`) through later worktrees to the final bone-core experiment.  
**Not included:** patient MRI/CT volumes, prediction arrays, model weight files, caches, secrets, venv/binaries.

## Start here

1. `MANUSCRIPT_EVIDENCE_GUIDE.md` — timeline, claim map, pending dosimetry/clinical work.
2. `MASTER_EXPERIMENT_TIMELINE.csv` / `MASTER_MODEL_REGISTRY.csv` / `MASTER_METRICS.csv` / `MASTER_PAIRED_EFFECTS.csv`
3. `DISCREPANCY_REGISTER.csv` — conflicts you must not silently resolve.
4. `SOURCE_OCCURRENCES.csv` — every inventoried file occurrence + SHA-256.
5. `evidence/files_by_sha256/` — canonical byte-identical copies.
6. `restricted_patient_level_metrics/` — **development/validation** patient-level CSVs only.

### Warning — restricted patient-level section

Files under `restricted_patient_level_metrics/` contain project pseudonymous patient IDs and per-patient metrics from **training/validation development cohorts**. They are research evidence, not public data. Do not redistribute outside the research team without governance review. **Sealed test-set patient-level content was excluded** (inventory-only in `reports/EXCLUDED_ITEMS.csv`).

## Source roots inspected

| ID | Path | Role |
|---|---|---|
| root_01 | `<W1>` | Original / early history (V1 runs) |
| root_02 | `<W2>` | Integration bridge |
| root_03 | `<W3>` | Edge-aware trial branch |
| root_04 | `<W4>` | Feature-analysis bridge |
| root_05 | `<W5>` | Native-patch / Option B / refiners |

Git snapshots: `source_roots_snapshots/`. Primary root required one-shot `git -c safe.directory=...` (no git config write).

## Current scientific bottom line

**V1 remains the selected image-domain reference.** RBF and BCR refiners are documented negative results. Dosimetry and specialist review are pending.
