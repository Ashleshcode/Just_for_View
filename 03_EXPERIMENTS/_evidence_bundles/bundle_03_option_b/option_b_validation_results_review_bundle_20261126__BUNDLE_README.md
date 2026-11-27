# Option B Validation Results Review Bundle

## Purpose
Uploadable ZIP for **independent review** of the Option B four-arm Protocol A **validation-only** evaluation
(`option_b_protocol_a_validation_real_20261125_223515`).

## Included categories
- Evaluation overview and Stage-5 decision
- Frozen protocol decisions (high-HU support + pairwise common support)
- Per-patient metrics for M0-101 / M0-202 / A-101 / B-101
- Cohort summaries and high-HU support tables
- Paired effects / bootstrap artefacts for A and B vs M0-101
- G4 warnings and full G5 decisions
- Training provenance (manifests, COMPLETED.json, digest metadata, configs, checkpoint **hashes only**)
- Evaluation implementation source reference
- Git / integrity snapshots

## Validation-only / sealed test
- Cohort: HN Centres A/C, n=24 (14A + 10C), frozen seed-42 validation split
- **No test-split data, metrics, or reports are included**

## Explicit exclusions
- Model checkpoint weights (`.pt` / etc.)
- Patient image/volume arrays and prediction volumes
- Caches, draw stores, venv, `.git`, secrets
- Unrelated historical reports

## Archive stats
- Files included: **110**
- Total uncompressed bytes: **571664**
- ZIP path: `<W5>\outputs\reports\option_b_validation_results_review_bundle_20261126\option_b_validation_results_review_bundle_20261126.zip`
- ZIP size bytes: **199964**
- ZIP SHA-256: `bbcad728f4c8f88fc8d730e86de5835e338bf003c591d33c964997bf4b1baea4`
- Hash verification: **PASS**

## Missing / excluded
- Missing expected sources: 0
- Explicit exclusions during packaging: 0
See `bundle_manifest.json` for details.

## Packaging safety
- No training / inference / evaluation / G4 / G5 rerun
- No source files, runs, checkpoints, or Git state modified
