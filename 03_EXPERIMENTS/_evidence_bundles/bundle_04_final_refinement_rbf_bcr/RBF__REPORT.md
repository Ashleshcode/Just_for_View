# Final experiment — V1-preserving, bone-selective residual refinement (RBF)

**Label:** exploratory internal validation (the 24-patient validation cohort has prior use). The guardrails below are predeclared internal engineering screens, not clinical tolerances. No improvement is claimed beyond what is reported here.

## Outcome

**Decision: `NOT_ACCEPTED` — V1 remains the fallback for the dosimetric phase.**

All three seeds trained cleanly and the refiner did what it was designed to do in bone: bone MAE −7.8 HU and dense-bone MAE −20.0 HU (across-seed, every seed). It failed the screen because the correction leaks into soft tissue next to bone: soft-tissue MAE +2.58 HU [95% CI 2.39, 2.79] vs a ≤ +1.5 HU guardrail, worse in 24/24 patients. Overall MAE rose +0.91 HU [0.63, 1.19] (within the ≤ 1.5 HU operationalised guardrail, but worse in 21/24 patients). 5 of 8 predeclared criteria pass; 3 fail (soft tissue, severe-patient, centre subgroup — the latter two are both driven by the same soft-tissue regression).

## 1. Training runs (all COMPLETED)

| Run | Wall time | Non-finite steps | V1 unchanged | Primary checkpoint `epoch_12_primary.pt` SHA256 | Heads SHA256 |
|---|---|---|---|---|---|
| RBF-301 | 1292 s | 0 | yes | `19d3e4e7438daae8b56633e43953d0cfc59c08046876ac30e3bbccb2e9b03636` | `7061550f…6730a5` |
| RBF-302 | 1309 s | 0 | yes | `4063aa84042c8cf1075ea3c956da7d1b61dc30508a179e576d4936b0f1edc2f1` | `09bbb2b6…3bfe39` |
| RBF-303 | 1312 s | 0 | yes | `883de974a511ed3ef7f3246a8f4d3c0e3e1d3059dc5afb89dee131eb6d4fc2bf` | `6da2a31a…64a3ad` |

Epoch 4/8 hashes: `checkpoint_sha256_index.csv` (9/9 re-verified before evaluation and again by the report builder). V1 checkpoint SHA `7857967d…0164` verified at preflight, every epoch, and at evaluation. Frozen calibration (training patients only): δ_max = 1019 HU (unclamped p99.5), λ_occ = 5.08, λ_preserve = 0.803, τ = 0.5. Training loss curves were flat-to-slowly-decreasing (L_bone 0.119 → 0.116); gate-open fraction ≈ 0.81 on reference bone, ≈ 0.021 on non-bone (`fig1_training_curves.png`).

## 2. One-time validation evaluation

Completed once (exit 0, 531 s) on n = 24 (A 14, C 10), arms V1 + 3 seeds at epoch 12, 96 prediction volumes saved as `.mha` with array and file SHA256 (`validation_eval/prediction_volume_manifest.csv`). Patient-equal aggregation; 10,000 centre-stratified patient bootstrap, seed 42. The eval authorisation variable existed only in the child process (parent shell confirmed empty afterward).

**V1 path equivalence:** the V1 wrapper reproduces the historical legacy inference function to ≤ 1.2e-7 (normalised) / ≤ 0.00024 HU on every patient, and per-patient V1 metrics match the historical V1 native validation evaluation exactly (max |Δ| ≈ 1e-7 HU; `posthoc_v1_crosscheck_vs_historical_unet_l1_ssim_row.csv`). See deviation D4 for why the in-script figure of 6.77 HU is not a discrepancy.

## 3. Key results (Δ = candidate − V1; negative is better for errors)

| Metric | V1 mean | Across-seed Δ [95% CI] | Seeds (301 / 302 / 303) | Centre A / C |
|---|---|---|---|---|
| Overall MAE (HU) | 129.77 | +0.91 [0.63, 1.19] | +1.22 / +0.62 / +0.90 | +0.62 / +1.32 |
| Soft-tissue MAE (HU) | 89.35 | **+2.58 [2.39, 2.79]** | +3.15 / +2.03 / +2.55 | +1.83 / +3.62 |
| Air MAE (HU) | 175.13 | +0.23 [0.16, 0.34] | +0.26 / +0.21 / +0.24 | +0.09 / +0.43 |
| Bone MAE (HU) | 289.35 | **−7.80 [−9.31, −6.23]** | −8.57 / −7.15 / −7.67 | −6.70 / −9.34 |
| Dense-bone MAE (HU) | 377.94 | **−19.96 [−22.07, −17.82]** | −20.95 / −17.37 / −21.56 | −17.19 / −23.83 |
| Bone signed error (HU) | −199.13 | +27.5 [26.1, 29.0] | | |
| FP bone fraction | 0.0381 | +0.0021 [0.0020, 0.0023] | | |
| Bone Dice | 0.649 | +0.0021 [0.0012, 0.0030] | | |
| SSIM | 0.890 | −0.0002 | | |
| HU bin [200,500) MAE | 196.4 | +5.3 [4.2, 6.4] | | |
| HU bin [1000,1500) MAE | 467.3 | −31.3 [−34.3, −28.2] | | |

Full table (RMSE, MS-SSIM, all bins, recall, precision, AUPRC, seed SD): `key_results_table.md` / `.csv`. Per-patient deltas: `validation_eval/per_patient_*.csv`; `fig2_paired_deltas_vs_v1.png`, `fig3_per_patient_tradeoff.png`.

**Worst patients (across-seed):** REDACTED_CASE_ID overall +2.91 HU / soft +5.07 HU (worst single-seed soft +5.88 HU); REDACTED_CASE_ID +2.01 / +3.66; REDACTED_CASE_ID +1.85 / +3.09. Bone MAE improved in 22/24 patients; overall MAE worsened in 21/24; soft MAE worsened in 24/24. Centre C is consistently the more affected centre in both directions.

## 4. Predeclared screen

| Criterion | Observed | Result |
|---|---|---|
| Bone MAE improved, across-seed mean and all 3 seeds | −7.80; −8.57 / −7.15 / −7.67 | PASS |
| Dense-bone MAE improved in ≥ 2/3 seeds | 3/3 | PASS |
| Soft-tissue MAE upper CI ≤ +1.5 HU | upper CI 2.79 | **FAIL** |
| Air MAE upper CI ≤ +3 HU | upper CI 0.34 | PASS |
| FP bone fraction upper CI ≤ +0.005 | upper CI 0.0023 | PASS |
| Overall MAE upper CI ≤ +1.5 HU | upper CI 1.19 | PASS |
| No severe patient regression (overall or soft > +5 HU) | worst soft +5.07 HU (REDACTED_CASE_ID) | **FAIL** |
| No centre subgroup regression (soft ≤ +1.5 HU, FP ≤ 0.005) | soft A +1.83, C +3.62 | **FAIL** |

## 5. Why it failed (descriptive, from `correction_and_fp_anatomy_summary.csv`)

- The correction is sparse (~89% of in-mask voxels exactly zero) and bone-directed (65–68% of bone voxels changed, mean +23 to +30 HU; ~80% of dense bone changed).
- About 4% of in-mask voxels receive a correction outside reference bone ("FP corrections"); ~98% of those are soft tissue, with median distance 2.0 mm to reference bone and ~91% within 5 mm, mean |correction| 39–54 HU. This is a boundary effect: the gate opens in a 1–5 mm rim of soft tissue around bone, and the positive (bone-ward) correction raises its HU. Soft-tissue signed error moves +2.58 HU, essentially equal to the MAE change, so the harm is systematic bias, not noise.
- The [200,500) HU bin, which contains bone-boundary and cancellous voxels, worsens by +5.3 HU while higher bins improve by 15–33 HU.
- V1's bone underestimation is large (signed −199 HU); the bounded correction recovers only ~27.5 HU of it on average, so the bone benefit is real but modest relative to the remaining bias.

## 6. Deviations and amendments (all recorded before the step they affect)

- **D1 (00b, pre-calibration):** `filter_train_records` resolves the relative NPZ paths in `index.json` against the main repo root. Data selection unchanged.
- **D2 (01b, pre-training):** launcher preflight log parsing made encoding-aware (PowerShell wrote UTF-16 pytest logs). No training-code change.
- **D3 (pre-training):** the single-session full test suite has 2 pre-existing, order-dependent historical failures (historical Option B test modules set `CUDA_VISIBLE_DEVICES=''` at import); these reproduce without the new tests, and both pass in isolation. Tests were run in two groups, both exit 0.
- **D4 (post-evaluation, not decision-affecting):** the evaluation script's sanity cross-check compared V1 against the historical CSV row `model == "baseline"`, which is the older Pix2Pix generator, not V1 (V1 is `unet_l1_ssim`). This produced the reported `max_v1_mae_abs_diff_vs_historical_csv = 6.77 HU` in `evaluation_provenance.json`. Re-checked post hoc against the correct row: exact match. The generated file was left unedited.
- **D5 (post-evaluation, not decision-affecting):** `provenance_manifest.json`'s `git_status_new_entries` / `removed` fields are wrong because `git_status_start.txt` is UTF-16 and was decoded as UTF-8. The correct diff is in `git_status_diff_start_vs_end.json`. The generated file was left unedited.
- **AMP and EMA disabled** (fp32) so V1 outputs are bit-stable; EMA not used. Predeclared in the protocol.
- **V1 location:** the V1 checkpoint and historical run directory live in the main repo `<W1>`, read-only; the NPZ cache is resolved there too.
- The pre-evaluation freeze (`02_pre_evaluation_freeze_record.json`) shows training source unchanged since 01b; only the evaluation/report scripts and their tests were added before evaluation.

## 7. Limitations

- Exploratory internal validation on a cohort with prior use; n = 24 from 2 centres; CIs reflect patient resampling only, not training variability (seed SD reported separately).
- Image-domain metrics only; no dosimetry, no clinical review.
- About 2,300–2,700 voxels per patient outside the body mask receive a non-zero correction. They do not affect masked metrics, but would matter for a dose calculation if the refiner were used.
- Only epoch 12 was evaluated, per protocol; epochs 4/8 were saved but not evaluated and must not be used for post-hoc selection.
- No sweep over τ, δ_max, or λ values; the soft-tissue failure is not evidence that every refiner of this form would fail.

## 8. Test-set non-access

The 22-patient test cohort was never accessed. No test arrays, predictions, metrics, or caches were loaded or created. Test IDs were only counted (n = 22) from the frozen split file, which was not modified. Training used the 110 training patients only (A 64, C 46); evaluation used the 24 validation patients only; centre D excluded. Forbidden-path scans passed; `evaluation_provenance.json` records `test_accessed: false`.

## 9. Git

HEAD unchanged (`03ce1c8f57d082a3e83ba4c8bf3930c192e8503b`); nothing staged, committed, or pushed; all 44 pre-existing dirty/untracked entries unchanged; 10 new untracked entries, all in the new namespace (`src/synthrad_sct/final_refinement/`, `scripts/final_rbf_*.py`, `tests/final_refinement/`, this report directory). Run outputs are under `outputs/runs/final_v1_preserving_bone_refinement_20261126/`.

## Unresolved items

- Whether a boundary-aware gate (for example, eroding the gate or penalising soft-tissue change within 5 mm of predicted bone) would keep the bone gain without the soft-tissue bias is untested. Answering it needs a new, separately frozen protocol; it must not be explored by re-tuning on this validation cohort.
