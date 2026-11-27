# Requirement → Code → Test Mapping

## Part A — Digest reference

| Requirement | Code | Test(s) |
|-------------|------|---------|
| M0-101 sole creator (arm+seed) | `ensure_seed101_digests`, `write_digest_reference_atomic` | `test_m0_101_creates_complete_reference_once`, `test_wrong_arm_seed101_rejected`, `test_wrong_seed_for_seed101_protocol` |
| A/B never create/repair | `ensure_seed101_digests` consumer branch; write API arm check | `test_a_cannot_create_even_with_complete_digests`, `test_a_cannot_overwrite_via_write_api` |
| A/B fail before factories if missing ref | `assert_consumer_seed101_reference_ready`; entrypoint `_run_authorised`; `prepare_and_run_authorised_pilot` | `test_a_before_m0_fails`, `test_b_before_m0_fails`, `test_a_missing_reference_fails_before_checkpoint_factory` |
| Complete 12-epoch only | `_assert_complete_digest_map`, `validate_digest_reference_payload` | `test_m0_101_creates_complete_reference_once`, `test_reject_partial_and_malformed_references` |
| Atomic exclusive create | `os.open` `O_EXCL` | `test_second_m0_cannot_overwrite`, `test_concurrent_create_does_not_replace` |
| Immutable second M0 fails | `FileExistsError` → `PilotSafetyError` | `test_second_m0_cannot_overwrite` |
| Full epoch compare | `load_and_compare_digest_reference` | `test_a_and_b_compare_ok_after_m0`; G3 `test_digest_mismatch_fails` |
| Schema/version/identity validation | `validate_digest_reference_payload` | `test_reject_partial_and_malformed_references` |
| M0-202 excluded | `ensure_seed101_digests` seed==202 branch | `test_m0_202_neither_reads_nor_writes` |
| Auth not bypassed | `assert_training_authorised` unchanged order | `test_digest_hardening_does_not_bypass_auth` |
| Digest algorithm unchanged | `matched_seed101_digest_table` reused | G3 schedule/digest tests unchanged |

## Part B — Config resolution

| Requirement | Code | Test(s) |
|-------------|------|---------|
| Recursive `_base` deep-merge | `config.load_config`, `_deep_merge` | `test_shipped_arm_configs_resolve` (nested `patch_training`) |
| Cycle / missing / malformed / bad root | `load_config` guards | `test_missing_base_and_cycle_and_malformed` |
| Canonical resolver shared | `resolve_option_b_pilot_config`; entry `main` | `test_dry_validate_and_resolve_parity` |
| CLI override parity | `apply_cli_overrides` | `test_cli_override_applied_consistently` |
| Frozen arm settings | `validate_pilot_config` | `test_a_b_coefficients_frozen`, `test_incorrect_arm_seed_rejected` |
| No factories during validation | dry path + spies | `test_config_validation_never_calls_factories` |
| C gate contract ≠ auth | dry-validate + `validate_c_gate_artifact` | `test_c_config_blocked_until_gate_flag`, `test_c_gate_contract_without_auth` |

## Part C — Integration protection

| Requirement | Evidence |
|-------------|----------|
| Loop/LR/ckpt/loss/G4/G5 unchanged except digest+config | Existing G3 + synthetic acceptance suites still pass |
| `train_native_patch.py` untouched | Not modified in this task |
| Historical regressions | `test_native_patch_losses` + `test_native_patch_dense_bone_loss` — 24 passed |
