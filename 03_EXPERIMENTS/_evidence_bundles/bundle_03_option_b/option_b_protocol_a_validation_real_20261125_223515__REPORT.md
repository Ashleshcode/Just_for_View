# Option B — Checkpoint Integrity, G5 Freeze, Real Protocol A Validation, Decision Audit

**Report root:** `<W5>\outputs\reports\option_b_protocol_a_validation_real_20261125_223515`  
**Branch/HEAD at close:** `experiment/native-fov-patch-unet-2026-11-21` / `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b`

## Checkpoint / run integrity (Stage 1)

- All **12** checkpoints present; SHA-256 and byte sizes match local index.
- Epoch-12 hashes match the task-specified values for M0_101 / M0_202 / A_101 / B_101.
- COMPLETED.json / manifests / epoch logs / seed-101 digests reconciled; RUN_COMPLETE consistent.
- Epoch-12 checkpoints load on CPU into `UNetWithOccupancy` (occupancy head present on all arms).

## Coding changes and tests (Stage 2)

- High-HU support rule frozen (500 voxels / ≥8 patients / ≥3 A and ≥3 C); 250/1000 sensitivity descriptive only.
- Pairwise common support primary; all-three supplementary only.
- Real validation factory path completed in `scripts/eval_option_b_protocol_a_validation.py`.
- CPU suites: **166 passed / 0 failed** (see `test_results.txt`).

## High-HU support (Stage 4/5)

- Status: **EVALUABLE**
- Primary bins supported: `[1000,1500)`, `[1500,3071]`
- Sensitivity 250/1000: descriptive; does not replace primary rule.

## Common support

- Primary: pairwise candidate ∩ M0_101
- Supplementary: M0_101 ∩ A_101 ∩ B_101 tables written for A/B evals

## Real validation evaluation (Stage 4)

- Status: **COMPLETE** for M0_101, M0_202, A_101, B_101 (24/24 patients each)
- Auth: `OPTION_B_VALIDATION_EVAL_AUTHORISED=1` scoped to Stage4 child only; training auth unset
- C-101 / test eval: **not launched**

## G4 (documentation only)

- A_101 / B_101 G4 artefacts written; `controls_c_gate=false`; not used for C eligibility

## G5 results and C eligibility

| Arm | a_full_pass | b_full_pass | run_c |
|-----|-------------|-------------|-------|
| A_101 | False | False | False |
| B_101 | False | False | False |

**C-101: NOT ELIGIBLE for separate authorisation** from this decision (`run_c=false`). No automatic promotion.

## Failures / NaNs / limitations

- False process exit-1 quirk handled by artefact trust (completed successfully).
- Internal exploratory validation only.
- No clinical, dosimetric, treatment-readiness, or external-cohort claims.

## Git (final)

- Branch: `experiment/native-fov-patch-unet-2026-11-21`
- HEAD: `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b`
- Status snapshot: `git_status_short_final.txt`
- **No staging / commit / push performed.**
