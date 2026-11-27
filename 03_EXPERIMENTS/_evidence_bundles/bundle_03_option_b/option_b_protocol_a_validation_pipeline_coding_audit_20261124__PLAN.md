# Implementation plan (coding only — NO REAL-DATA EVAL)

1. Fail-closed entrypoint `scripts/eval_option_b_protocol_a_validation.py` with `OPTION_B_VALIDATION_EVAL_AUTHORISED` (never set here).
2. Package `src/synthrad_sct/evaluation/option_b_protocol_a/` reusing:
   - tiled inference, HU norm/denorm, tissue_regions, volume_metrics, bone_gap_diagnostics, paired_bootstrap, g4_warning, pilot_decision_harness
   - lifted occupancy AP / edge / through-plane logic from historical report scripts into Option B namespace (no change to historical scripts)
3. Artefact writers (patient table, cohort summary, paired effects, G4/G5 JSON, provenance).
4. Synthetic CPU tests only; historical regressions unchanged.
5. Document G5 high-HU support threshold as **USER DECISION BLOCKER** (undefined numerically).
