# Option B Protocol A Validation Evaluation Protocol

**Status:** Scientific rules **FROZEN** (prespecified, not tuned). The real-data path in
`scripts/eval_option_b_protocol_a_validation.py` executes only when separately authorised.
This document was written without running any real-data evaluation.

## Authorisation

- Real-data evaluation requires separate explicit authorisation:
  `OPTION_B_VALIDATION_EVAL_AUTHORISED=1`
- Plus `--split val|validation` and an explicit arm/run identity.
- Coding / hardening / training tasks do **not** grant this authorisation.
- The training auth env `OPTION_B_TRAINING_AUTHORISED` is unrelated, insufficient, and never read by the evaluator.
- Gate order: split/task/cohort/identity/epoch/output-dir → authorisation → manifest preflight →
  (`--dry-validate-only` stops) → real factories. Any refusal happens **before** dataset, checkpoint or CUDA factories.

## Cohort (frozen)

- Head & Neck only; Centres **A** and **C** only (Centre **D** excluded).
- Validation: **n=24** (14 A + 10 C), seed-42 frozen split (`split_seed42.json`).
- The cohort list is built from the split `val` list + manifest `center` column and must be exactly 24 patients
  with centres A:14, C:10; missing / duplicate / unknown patients, Centre D, any non-val split or any
  val/train overlap fail closed. The index file is cross-checked (val patients must be `split=val` with matching centre).
- Sealed test: n=22 (13A + 9C) — **permanently unsupported** by this entrypoint (already consumed for internal test
  Protocol A on **2026-11-24**). Test IDs are discarded unread; no test array is ever opened.

## Epoch selection

- **Epoch 12** is primary (`epoch_12_primary.pt`; `epoch`/`role=primary` verified inside the payload).
- No metric-based epoch selection among 4/8/12; no "best" checkpoint.

## Metrics, aggregation and uncertainty

- Metrics are computed per patient on the native volume inside the fixed Protocol A outline mask (MAE/RMSE/SSIM/MS-SSIM,
  air/soft/bone MAE, dense-bone, occupancy at 200 HU incl. AUPRC, edge/through-plane descriptive metrics, signed high-HU bias).
- **Patient-equal** aggregation: one value per patient, then mean/median across patients. Never voxel-pool the cohort.
- Centre strata A and C reported alongside the combined cohort.
- Arm − M0-101 paired bootstrap: **10,000** replicates, seed **42**, centre-stratified patient-level resampling.
- M0-202 reports seed variance separately and is **not** the seed-101 paired control or digest reference creator.
- Reference CT is read from the raw `.mha` (exact HU, no normalise/denormalise round trip at the 200/500/1000/1500 HU
  thresholds); MRI/mask/geometry come from the native-volume cache (cross-checked against the raw CT).
- Prediction volumes are not retained across patients; a SHA-256 per prediction is recorded (`prediction_sha256`).

## G4 / G5 roles

- **G4** (edge / through-plane): documentation-only warning. Never hard-fails an arm; never decides whether C runs.
- **G5**: existing harness decision rules and numeric thresholds, applied to pre-aggregated validation scalars.
  Missing/partial arm artefacts fail closed.
- **C** remains conditional on the existing G5 `c_gate` artefact **and** separate user authorisation.
  An evaluation artefact alone never authorises C.

## Frozen Decision 1 — high-HU patient-support rule for G5 signal B

- Primary bins for signal B: **[1000, 1500)** and **[1500, 3071]** reference-CT HU only.
  `bias_500_1000` is reported descriptively and is **not** part of the support gate or signal-B bias triggers.
- A **patient supports a bin** when it has **≥ 500** reference-CT voxels in that bin inside the Protocol A outline mask.
- A bin is **cohort-supported** when **≥ 8 of 24** validation patients support it **and ≥ 3 Centre A and ≥ 3 Centre C**
  patients are among them.
- Support uses the reference CT and the fixed outline mask **only**: it is independent of predictions and of the arm,
  and the same supported patients/bins apply to every arm (reference counts are asserted identical across arm/M0 tables).
- Only cohort-supported bins may fire a bias trigger. Within a supported bin, bias is aggregated over the supporting
  patients only (non-supporting patients and unsupported bins are `NaN`, **never 0**).
- **Sensitivity (descriptive only):** the same 8/3/3 cohort rule with 250 and 1000 voxels/patient. The primary
  threshold remains 500 and sensitivity results never change a gate.
- If **neither** primary bin is cohort-supported, G5 intensity signal B is
  `NOT_EVALUABLE_INSUFFICIENT_HIGH_HU_PATIENT_SUPPORT`: `both_required_pass=False`, `b_full_pass=False`, it is not
  treated as a pass, no zeros are invented, and C cannot be reached via signal B (signal A is unaffected).
- This is a **prespecified operational minimum for this internal pilot**, not a universal medical or statistical standard.

## Frozen Decision 2 — pairwise common support

- **Primary** conditional detected-bone comparison: voxels in the outline/reference-bone domain (≥ 200 HU reference)
  detected as bone (≥ 200 HU) by **both** the candidate and **M0_101**: **A ∩ M0_101** and **B ∩ M0_101**, computed
  separately. M0_101 is scored on the same pairwise set (`common_cond_mae_m0`).
- **All-three** (M0_101 ∩ A ∩ B) is **supplementary** only (`all3_*` columns / `common_support_all_three_supplementary.csv`).
- **M0_202** is a seed-variance control: it is scored on the pairwise set (`common_cond_mae_m0_202`) to size the
  seed-variance noise, but it is **not** part of the pairwise denominator and cannot shrink the set.
- If M0_202 is not scored on the pairwise set, the conditional-MAE trigger fails closed (non-finite delta); it is never
  filled in.
- Conditional-MAE metrics are conditional-comparability statistics, not strict all-model common support.

## Artefacts (per evaluated arm)

`patient_metrics.csv`, `cohort_summary.json`, `paired_effects.json` (when M0_101 table supplied), `g4_warning.*`,
`g5_input.json` / `g5_decision.*` (when M0_101 and M0_202 tables supplied), `high_hu_support.json` (primary + descriptive
sensitivity), `common_support_pairwise_primary.csv`, `common_support_all_three_supplementary.csv` (only with a peer
A/B run supplied), `provenance_manifest.json` (checkpoint/split/manifest SHA-256, patient ids), `REPORT.md`.

## Limitations

- Internal exploratory validation cohort (n=24, two centres); not external validation, not independent of model-selection
  history, and underpowered for fine-grained high-HU conclusions.
- Support thresholds (500 voxels, 8 patients, 3 per centre) are an operational minimum, not a statistical power analysis.
- Bias in high-HU bins is a signed mean over few patients/voxels and can be dominated by single patients; sensitivity
  tables are descriptive.
- Pairwise comparison conditions on both models detecting bone, so it is blind to missed-bone errors (reported
  separately by occupancy metrics and the support fractions).
- MAE/bias differences are engineering signals, not dosimetric or clinical accuracy.

## Claims

No clinical, dosimetric, treatment-readiness, or external-cohort claim is authorised by this pipeline.
