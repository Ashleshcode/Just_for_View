# Final experiment — Conservative Bone-Core Refinement (V1-preserving)

**Label:** exploratory internal validation (24-patient validation cohort has prior use). Guardrails are predeclared internal engineering screens, not clinical tolerances. No clinical or dosimetric claim.

## Outcome

**Decision: `NOT_ACCEPTED` — V1 remains the fallback for the dosimetric phase.**

The experiment ran fully through Stages 0–7 within the 8-hour wall-clock budget (OOF clock start 2026-11-26T15:25:15Z; evaluation ended ~20:49Z; ~5.4 h to end of final training, ~5.7 h including evaluation).

Bone-core and dense-bone MAE improved in every seed, FP bone fraction was essentially unchanged vs V1, and hard zero-correction outside the MRI body mask held (0 changed voxels outside MRI body on all 5×24 volumes). Soft-tissue MAE still rose (+1.98 HU, upper CI 2.21 > 1.5), driven by Centre C (+3.11 HU). 6 of 8 criteria pass; 2 fail. Per protocol: no further reconstruction-model experiments on this validation cohort; retain V1.

The prior V1-preserving refiner result (soft +2.58 HU, NOT_ACCEPTED) is unchanged and not reinterpreted.

## Frozen hypothesis and inference

```
predicted_core_gate = (p_core >= 0.5) AND MRI_body_mask
delta_applied       = predicted_core_gate * tanh(raw) * 902 HU
final_sCT           = clip(V1_sCT + delta_applied, −1024, 3071)
```

- Training target: reference bone (CT≥200 in outline) eroded **2.0 mm in-plane** per axial slice (native spacing).
- MRI body mask: Otsu + close 3 mm + open 1 mm + fill holes + largest 3D CC on **raw MRI + spacing only**.
- Provided SynthRAD outline used only for V1 historical MRI normalisation / slice retention and training-domain diagnostics — **not** as the correction gate.
- Limitation recorded: V1 was trained on the 110-patient train set, so OOF calibrates the refiner against an in-sample V1 base.

## Stage 1 — mask audit (train n=110)

- Core retains mean **60.4%** of reference bone (range 46.9–68.9%).
- MRI body vs outline Dice mean **0.861** (min 0.743).
- Fraction of reference bone inside MRI body: mean **95.4%** (min 80.8%).
- 110/110 OK; 0 failures. Artefacts: `mask_audit/`, `RUN_ROOT/core_targets/`.

## Stage 3 — train-only freeze + OOF

| Item | Value |
|---|---|
| δ_max (p99 \|V1−CT\| in core) | **902 HU** (unclamped) |
| λ_occ | **9.63** |
| OOF folds | 5×22 patients, centre-stratified; each train patient held out once |
| OOF seeds / run ids | 451–455 / OOF-451…455 — all COMPLETED, V1 unchanged, nonfinite=0 |
| Frozen gate threshold | **0.5** (52 feasible; highest core recall among FPΔ≤0.005; mean FPΔ=+5.9e−5; mean OOF core recall 0.739) |

## Stage 4 — final five seeds (all COMPLETED, 12 epochs, V1 unchanged, nonfinite=0)

| Run | Wall (s) | Epoch-12 primary SHA-256 |
|---|---|---|
| BCR-401 | 2036 | `739af4a32be7a67879a9dbf8117c716e68a7ce97216ae3f1d9cfb8c3ed9d1f30` |
| BCR-402 | 1987 | `c2c1e841bdb222960a6f6cf437a079465bd4b03439977fc69524748f3cdd2ed1` |
| BCR-403 | 2000 | `f5da3172628dc00a8192169679c00548094a60c5448ce803da2198876dcf06cb` |
| BCR-404 | 2084 | `a993d028c12ad7cd9634165b806b54b9c6405dbf79cc8643fe4553bb73effc79` |
| BCR-405 | 2086 | `2d507c54f6e18c2d7106dae9e1503fb721c4a43a9538e1a410269de17897b0ce` |

## Stage 6 — locked validation evaluation (n=24, 14A+10C)

Completed once (exit 0, 847 s). Arms: V1 + BCR-401…405. 144 prediction volumes with SHA-256. Patient-equal; 10k centre-stratified bootstrap, seed 42. Auth env only in child process.

### Key across-seed deltas vs V1

| Metric | V1 | Δ [95% CI] | Notes |
|---|---|---|---|
| Bone MAE | 289.4 | **−1.82 [−3.89, +0.31]** | all 5 seed means < 0 |
| Dense-bone MAE | 377.9 | **−18.7 [−21.7, −15.6]** | all 5 seeds |
| Soft MAE | 89.4 | **+1.98 [1.80, 2.21]** | FAIL vs ≤1.5 |
| Air MAE | 175.1 | +0.19 [0.11, 0.31] | PASS |
| Overall MAE | 129.8 | +1.12 [0.82, 1.43] | PASS vs ≤1.5 |
| FP bone frac | 0.0381 | +3.5e−5 [1.6e−5, 6.3e−5] | PASS |
| [200,500) MAE | 196.4 | +16.3 | boundary/cancellous worsens |
| [1000,1500) MAE | 467.3 | −39.5 | dense improves |

Centre A soft +1.18 (within 1.5); Centre C soft **+3.11** (FAIL). Worst patient soft +4.88 HU (<5, PASS). Bone signed error moves +32 HU (V1 bone bias −199 HU).

### Hard structural invariants

- `corr_outside_mri_body_changed_voxels` = **0** for every patient and seed.
- Corrections sparse (~94% exact-zero in outline).
- Gate still opens ~25–35k soft-tissue voxels/patient inside the MRI body (predicted-core false positives); ~98% of FP corrections are soft tissue — the remaining failure mode.

### Eight acceptance criteria (copied unchanged from prior final-refiner protocol)

| # | Criterion | Result |
|---|---|---|
| 1 | Bone MAE improved, across-seed and all seeds | PASS |
| 2 | Dense-bone MAE improved in ≥2 seeds (here 5/5) | PASS |
| 3 | Soft MAE upper CI ≤ +1.5 HU | **FAIL** (2.21) |
| 4 | Air MAE upper CI ≤ +3 HU | PASS |
| 5 | FP bone frac upper CI ≤ +0.005 | PASS |
| 6 | Overall MAE upper CI ≤ +1.5 HU | PASS |
| 7 | No severe patient regression (>5 HU overall or soft) | PASS |
| 8 | No centre subgroup regression | **FAIL** (C soft +3.11) |

## Deviations / notes

- No MRI-only body mask existed; a new deterministic MRI-only mask was implemented as authorised (Stage 0 inventory).
- Same historical CSV row quirk as prior eval (`model=="baseline"` vs V1=`unet_l1_ssim`) can inflate `max_v1_mae_abs_diff_vs_historical_csv`; wrapper vs historical function remains ≤2.4e−4 HU.
- `git_status_start.txt` is UTF-16; corrected diff in `git_status_diff_start_vs_end.json`.
- AMP/EMA disabled (fp32), matching prior protocol.
- Grouped pytest (order-dependent historical Option B import side-effect); both groups exit 0.

## Test-set non-access

The 22-patient test cohort was never accessed. Test IDs counted only (n=22). Training/OOF: 110 train only. Evaluation: 24 validation only. Centre D excluded. `evaluation_provenance.json`: `test_accessed: false`.

## Git

- Branch unchanged: `experiment/native-fov-patch-unet-2026-11-21`
- HEAD unchanged: `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b`
- Nothing staged, committed, or pushed
- 54 pre-existing dirty/untracked entries preserved; 13 new untracked entries in the new namespace only

## Paths

- Report: `<W5>\outputs\reports\bone_core_refinement_final_audit_20261126\`
- Runs: `<W5>\outputs\runs\bone_core_refinement_final_20261126\`
