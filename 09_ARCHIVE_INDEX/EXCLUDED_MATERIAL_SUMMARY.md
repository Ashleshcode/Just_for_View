# Excluded material summary

Items inspected but **not** published (or skipped by policy):

| Category | Count |
|----------|------:|
| policy | 2 |
| privacy | 12 |

## Always excluded categories

- Raw/derived imaging (`.mha`, `.nii`, DICOM, prediction volumes, masks)
- Checkpoints / weight binaries
- Patient-level metric CSVs and case-ID linkage tables
- Secrets / `.env` / `local.yaml` with machine paths
- Large ZIP master archives (pointer only in indexes)
- Unreviewed screenshots / clinical figures

Total exclusion records: 14

## Sample exclusion records (sanitised paths)

- `EXTRACT:bundle_01_baseline_pix2pix_v1/v1_native_val_patient_metrics_n24.csv` — name_contains:patient_metrics (privacy)
- `EXTRACT:bundle_02_reconstruction_analyses/2p5d_patient_metrics_n24.csv` — name_contains:patient_metrics (privacy)
- `EXTRACT:bundle_02_reconstruction_analyses/a1_vs_v1_patient_metrics_n24.csv` — name_contains:patient_metrics (privacy)
- `EXTRACT:bundle_02_reconstruction_analyses/edge_protocol_a__patient_metrics_n24.csv` — name_contains:patient_metrics (privacy)
- `EXTRACT:bundle_02_reconstruction_analyses/edge_protocol_a__patient_metrics_sensitivity_n21.csv` — name_contains:patient_metrics (privacy)
- `EXTRACT:bundle_02_reconstruction_analyses/native_patch_vs_v1_protocol_a_20261122__paired_patient_deltas_n24.csv` — name_contains:paired_patient_deltas (privacy)
- `EXTRACT:bundle_03_option_b/option_b_seed_null_bias_shift_pr_audit_20261126__input_inventory.csv` — name_contains:input_inventory.csv (privacy)
- `EXTRACT:bundle_03_option_b/option_b_seed_null_bias_shift_pr_audit_20261126__seed_null_patient_differences.csv` — name_contains:patient_differences (privacy)
- `EXTRACT:bundle_03_option_b/seed_null__input_inventory.csv` — name_contains:input_inventory.csv (privacy)
- `EXTRACT:bundle_03_option_b/seed_null__seed_null_patient_differences.csv` — name_contains:patient_differences (privacy)
- `W5:src/synthrad_sct/evaluation/option_b_protocol_a/patient_metrics.py` — name_contains:patient_metrics (privacy)
- `W5:src/synthrad_sct.egg-info/PKG-INFO` — extension_not_in_allowlist (policy)
- `W5:configs/local.yaml.example` — extension_not_in_allowlist (policy)
- `W5:configs/experiments/.gitkeep` — dotfile (privacy)

## Remediation 2026-11-27

- Removed case-level `anon_id` rows from public dosimetry inventories (replaced with cohort aggregates).
- Per-case audit tables remain only in original local research worktrees (not re-copied here).

