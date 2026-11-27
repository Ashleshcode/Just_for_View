# Option B Code Hardening Audit — 2026-11-24

## Verdict

**CODE HARDENING COMPLETE** (digest-reference ownership + canonical config resolution). Training remains unauthorised. No pilot arm was launched.

## Scope

Two hardening items only:

1. **Seed-101 draw-digest reference** — M0-101 is the sole creator of an immutable complete 12-epoch reference; A-101/B-101/C-101 compare only; M0-202 excluded.
2. **Production YAML config resolution** — `--dry-validate-config` and the authorised training path share `resolve_option_b_pilot_config` → `load_config` deep-merge of the full `_base` chain.

Out of scope (unchanged): Protocol A prediction-to-metrics pipeline, G4/G5 decision logic, pilot launches, `scripts/train_native_patch.py`, dense-auxiliary path.

## Implementation summary

### Digest reference

- Schema: `option_b_seed101_digest_reference_v1` with `complete=true`, `immutable=true`, `created_by_arm=M0`, `run_identity=M0_101`, `seed=101`, `n_epochs=12`, full `digests_by_epoch`.
- Creation: `write_digest_reference_atomic` uses `O_CREAT|O_EXCL` (no overwrite). Losing creators fail closed.
- Lifecycle: M0-101 computes the full 12-epoch digest map in memory via existing `matched_seed101_digest_table`, then publishes one complete artifact. Partial references are never accepted (`complete` must be true; epoch set must be exactly `{0..11}`).
- Consumers: `assert_consumer_seed101_reference_ready` runs **before** checkpoint/dataset/CUDA factory use in the entrypoint and in `prepare_and_run_authorised_pilot`; `ensure_seed101_digests` then compares epoch digests.
- M0-202: returns deterministic seed-202 digests for logging only; neither reads nor writes the seed-101 store.
- Auth gate unchanged and still precedes factories; digest hardening does not bypass `OPTION_B_TRAINING_AUTHORISED`.

### Config resolution

- Canonical path: `resolve_option_b_pilot_config` → `synthrad_sct.config.load_config` (recursive `_base` deep-merge, cycle detection, non-dict root rejection) → `apply_cli_overrides` → `validate_pilot_config`.
- Dry-validate and authorised entry both call the same resolver; no second shallow merge.
- Dry validation remains data-/checkpoint-/CUDA-/training-free. C gate contract is structural only (not training authorisation).

## Tests

| Suite | Count | Result |
|-------|------:|--------|
| `tests/occupancy_intensity_pilot` (incl. 26 hardening) | 68 | PASS |
| `tests/test_native_patch_losses.py` + `test_native_patch_dense_bone_loss.py` | 24 | PASS |
| **Total** | **92** | **PASS** |

Commands and full summaries: `synthetic_test_results.txt`.

Environment: `CUDA_VISIBLE_DEVICES=` ; `OPTION_B_TRAINING_AUTHORISED` unset.

## Remaining risks (before any real pilot)

- Authorised path still loads real split/index/manifest/checkpoint **after** auth; that path was not exercised here (by design).
- Digest identity uses train patient-ID list + sampler schedule; real-data ID list correctness is not proven by synthetic IDs.
- Windows file-mode `chmod(0o444)` is best-effort; immutability relies primarily on `O_EXCL` + fail-closed second create.
- Concurrent creators across processes are covered by `O_EXCL` + synthetic collision test; not a multi-host lock service.

## Safety confirmation

No training, inference, validation/test evaluation, CUDA init, real patient arrays/caches, or real V1 checkpoint access. No staging, commit, or push. HEAD and branch unchanged from task start.
