# Requirement → Implementation → Test

| Requirement | Canonical / new code | Test |
|-------------|----------------------|------|
| Fail-closed default / auth env | `safety.assert_eval_authorised`, entrypoint | `test_default_entrypoint_refuses_without_auth`, `test_missing_auth_refuses_before_factories` |
| Reject test/holdout/unknown/D/wrong cohort | `safety.assert_validation_split_only`, `assert_task_and_centers` | `test_forbidden_splits_fail`, `test_centre_d_and_wrong_cohort_fail`, `test_entrypoint_rejects_test_split_before_auth` |
| Epoch-12 primary only | `safety.assert_primary_epoch_checkpoint`, `run_metadata` | `test_only_epoch12_accepted` |
| Unique output dir | `artefacts.create_unique_output_dir`, `assert_unique_output_dir` | `test_unique_output_dir` |
| Native ZYX / geometry / HU inverse | `geometry.*`, `normalization.denormalize_ct`, `patient_metrics` | `test_geometry_hu_inverse_and_shape`, `test_tiled_identity_preserves_hu_inverse` |
| Tiled coverage / Hann blend | `tiled_inference` + `verify_tile_coverage_synthetic` | `test_tile_coverage_odd_and_boundary` |
| Tissue thresholds / outline mask | `tissue_regions`, `patient_metrics` | `test_identity_tissue_thresholds_and_masking` |
| Patient-equal ≠ voxel pool | `aggregation.patient_equal_summary` | `test_patient_equal_vs_voxel_pool` |
| Empty tissue / non-finite | `region_error_stats` NaN; geometry finite assert | `test_empty_tissue_and_nonfinite_fail` |
| Occupancy + AUPRC | `bone_mask_overlap`, `occupancy_ext` | `test_occupancy_and_auprc_toy` |
| Edge / through-plane + labels | `edge_through_plane` (lifted) | `test_edge_and_through_plane_known_spacing` |
| Paired bootstrap 10k/42/stratified | `aggregation.bootstrap_arm_minus_m0` | `test_bootstrap_patient_level_deterministic`, `test_bootstrap_defaults_match_historical_constants` |
| Centre counts without real split | `constants.EXPECTED_*` | `test_centre_counts_checked_without_split_file` |
| G4 doc-only | `g45_adapters.run_g4_for_arm` → `g4_warning` | `test_g4_warning_does_not_gate_c` |
| G5 incomplete reject / fixture | `build_g5_input`, `run_g5_decision` | `test_g5_rejects_incomplete_and_accepts_fixture` |
| No test-split / real ckpt in tests | suite design | `test_no_real_checkpoint_path_in_tests` |
| E2E synthetic artefacts + determinism | `pipeline.run_synthetic_or_authorised_eval` | `test_e2e_synthetic_pipeline_and_determinism` |
| MAE/RMSE/SSIM/MS-SSIM | `volume_metrics.patient_volume_metrics` | e2e + identity tests |
| Dense bone ≥500 | `occupancy_ext.dense_bone_mae` | identity / e2e |
| Common support (arm∩M0) | `occupancy_ext.common_support_conditional_mae` | pipeline optional path |
| Artefacts contract | `artefacts.write_artefact_bundle` | e2e |
| Entrypoint isolated | `scripts/eval_option_b_protocol_a_validation.py` | entrypoint tests |

## Historical paths **not** modified

- `outputs/reports/*/run_eval.py`, edge/posthoc/bone-decomposition scripts
- `scripts/train_native_patch.py`
- G4/G5 decision rule numerics (only adapters)
