# G3 requirement → code → test

| Requirement | Code | Test |
|-------------|------|------|
| Auth before data/ckpt/CUDA | `assert_training_authorised`; entrypoint order | `test_auth_gate_blocks_before_factories`; `test_entrypoint_refuses_without_auth` |
| Dry validate (not dry-run training) | `--dry-validate-config` | `test_dry_validate_config_ok` |
| Reject test paths | `reject_test_split` | `test_reject_test_split_config` |
| Nested Option B loss in loop | `run_option_b_training_loop` + `option_b_total_loss` | `test_synthetic_12_epoch_m0_and_a`; `test_finite_losses_m0_a_b` |
| Dormant M0 occ head | `requires_grad_(False)` + Adam excludes occ | `test_synthetic_12_epoch_m0_and_a` |
| Active A updates occ | Adam includes occ params | same |
| HU independence | model API | `test_hu_independent_of_return_flag` |
| V1 SHA gate | `verify_file_sha256` / `load_v1_generator_weights` | `test_checkpoint_sha_verifier_synthetic`; `test_load_v1_weights_structure` |
| 12 ep / save 4,8,12 / primary 12 | `should_save_checkpoint`; loop | `test_schedule_and_constant_lr_and_no_best` |
| Constant LR | re-assign `param_groups['lr']` each step | same |
| Seed-101 digest store | `ensure_seed101_digests` atomic write/compare | `test_digest_mismatch_fails`; M0→A in 12-epoch test |
| M0-202 excluded from ref | `seed != 101` branch | `test_m0_202_does_not_write_seed101_reference` |
| C gate fail-closed | `validate_c_gate_artifact` | `test_c_gate_rejects_bad_artifacts` |
| Run dir no overwrite | `require_unique_run_dir` | `test_run_dir_collision` |
| Prior 27 tests | unchanged suite | collected together → 42 passed |
