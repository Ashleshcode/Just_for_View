# Protocol decisions (frozen, prespecified; not tuned)

Source of truth in code: `src/synthrad_sct/evaluation/option_b_protocol_a/constants.py`,
`high_hu_support.py`, `occupancy_ext.py`. Full protocol: `docs/OPTION_B_PROTOCOL_A_VALIDATION_EVAL.md`.

## Decision 1 — high-HU patient-support rule for G5 signal B

- Primary bins for signal B: [1000, 1500) and [1500, 3071] only (NOT `bias_500_1000` for the support gate;
  `bias_500_1000` is descriptive only).
- A patient supports a bin when it has >= 500 reference-CT voxels in that bin inside the Protocol A outline mask.
- A bin is cohort-supported when >= 8 of 24 validation patients support it AND >= 3 Centre A AND >= 3 Centre C.
- Support uses reference CT + fixed outline mask ONLY (independent of predictions/arm). The same supported
  patients/bin apply to every arm.
- Sensitivity (descriptive only): 250 and 1000 voxels/patient with the same 8/3/3 cohort rule. Primary remains 500.
- If NEITHER primary bin is cohort-supported: G5 intensity signal B =
  `NOT_EVALUABLE_INSUFFICIENT_HIGH_HU_PATIENT_SUPPORT`; fail closed for C via signal B (no invented zeros;
  `both_required_pass=False`).
- This is a prespecified operational minimum for this internal pilot, not a universal medical/statistical standard.

## Decision 2 — pairwise common support

- Primary conditional detected-bone comparison: candidate ∩ M0_101 detected-bone voxels within the
  outline/reference-bone domain. A ∩ M0_101 and B ∩ M0_101 are computed separately.
- All-three M0_101 ∩ A ∩ B is SUPPLEMENTARY only.
- M0_202 is a seed-variance control; it is not in the pairwise denominator.

## Also frozen in the protocol doc

- Cohort: Head & Neck, Centres A/C, n=24 (14A + 10C) frozen seed-42 validation split; Centre D excluded; sealed test never used.
- Epoch 12 primary only.
- Patient-equal aggregation (never voxel-pooled); centre strata alongside combined.
- Paired bootstrap arm − M0_101: 10,000 replicates, seed 42, centre-stratified patient-level resampling.
- G4 documentation-only; G5 numeric thresholds unchanged; C needs G5 `c_gate` AND separate authorisation.
- Limitations: internal exploratory cohort, operational (not power-derived) support minima, high-HU bias noisy,
  pairwise conditioning hides missed-bone errors, no clinical/dosimetric claim.
