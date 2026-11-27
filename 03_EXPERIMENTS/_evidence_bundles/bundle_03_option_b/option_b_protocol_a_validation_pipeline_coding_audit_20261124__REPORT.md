# Option B Protocol A Validation Pipeline — Coding Audit

## Verdict

**CODING COMPLETE (PARTIAL on scientific closure)** — fail-closed validation-only Protocol A evaluation pipeline implemented and covered by synthetic CPU tests.

**NO REAL-DATA EVALUATION PERFORMED.**

## Scope

Implemented a future-executable Option B validation Protocol A pipeline that:

- Reuses canonical tiled inference, HU mapping, tissue masks, volume metrics, occupancy overlap, paired-bootstrap convention, G4, and G5 harnesses.
- Lifts edge / through-plane / AUPRC / common-support helpers into the Option B evaluation namespace (historical report scripts untouched).
- Provides a dedicated fail-closed entrypoint (`scripts/eval_option_b_protocol_a_validation.py`).
- Writes versioned artefacts (patient table, cohort summary, paired effects, G4/G5, provenance, report).

Out of scope / unchanged: training, pilot arms, G5 decision rule numerics, historical `train_native_patch.py`, dense-aux path, historical Protocol A report runners.

## Limitations

1. **High-HU support threshold for G5 signal B remains UNDEFINED** — surfaced as a blocker; not invented.
2. Authorised real-data factory wiring is present as a boundary (`return 5` / coding-task stop) and was **not** executed.
3. Edge sampling is a faithful lift of historical profile definitions into a patient-level aggregator for G4 columns; very sparse synthetic volumes may yield NaN edge metrics (G4 → NOT_EVALUABLE), which is fail-safe.

## Tests

| Suite | Passed |
|------:|--------|
| `tests/occupancy_intensity_pilot` (incl. 26 Protocol A pipeline) | **94** |
| Historical native-patch loss regressions | **24** |
| **Total** | **118** (0 failed) |

CPU-only; `CUDA_VISIBLE_DEVICES=`; both auth env vars unset.

## Safety

No patient arrays/caches, real checkpoints, CUDA, training, real inference, validation/test evaluation, staging, commit, or push.
