# Conservative Bone-Core Refinement — frozen hypothesis snapshot (2026-11-26)

Namespace: `src/synthrad_sct/bone_core_refinement/`, `scripts/bcr_*.py`, `tests/bone_core_refinement_final/`,
`outputs/runs/bone_core_refinement_final_20261126/`, `outputs/reports/bone_core_refinement_final_audit_20261126/`.
Prior experiments (`final_refinement`, RBF-301..303 NOT_ACCEPTED) are untouched.

## Hypothesis
A frozen V1 (SHA-256 `7857967d…0164`) plus two light heads can reduce bone/dense-bone error **only inside the
predicted bone core of the MRI body**, without the soft-tissue boundary leakage (median FP correction ~2 mm from bone)
that caused the prior refiner to fail. Everything else stays bit-identical to V1.

## Architecture (mandatory)
1. Frozen V1: eval, `requires_grad=False`, run under `no_grad`; heads see detached last-decoder feature + V1 output + MRI.
2. Two heads: occupancy (`p_core`, init prior 0.05) and residual (`delta = tanh(raw) * delta_max_hu`).
3. Training objective: `L = L_core + lambda_occ * L_occ`. **No preservation term.**
   * `L_core`: Huber (beta 50 HU on HU/1000) of `clip(V1 + tanh(raw)*delta_max, -1024, 3071)` vs CT, **only inside the
     reference bone-core mask** (never on boundary / non-bone voxels).
   * `L_occ`: BCE + batch SoftDice of occupancy logits vs the same core target, over the valid body domain
     (provided outline is acceptable as a *training* domain only).
4. Bone-core target: native `(CT >= 200 HU) ∩ provided outline`, per-axial-slice in-plane physical EDT erosion,
   `CORE_EROSION_MM = 2.0` (native spacing; Z not eroded). Training slice `z` uses native `core[z]` nearest-resized to
   256x256 and warped with the same sampled augmentation as MRI/CT/outline.
5. Inference (native, hard gate):
   `p_native = resize(p_core_256, order=1)`; `gate = (p_native >= frozen_threshold) & mri_body_mask`;
   `delta_applied = where(gate, resize(tanh(raw)*delta_max), 0)`; `final = clip(V1 + delta_applied, -1024, 3071)`.
   Bit-identical to V1 wherever `gate` is false (asserted on every volume). The gate sees only `p_core` and the MRI
   body mask — no reference CT, bone, core or outline.
6. MRI body mask (raw MRI + spacing only): Otsu (256 bins) -> in-plane closing 3 mm -> opening 1 mm -> per-slice hole
   fill -> largest 3D component; fail closed if empty or < 1e-4 of FOV. The provided outline is still used for V1's
   historical MRI normalisation / slice retention (bit-stable V1) and as the training/evaluation domain, never as the gate.

## Calibration (train-only, frozen before any OOF training)
* `delta_max_hu` = pooled p99 of |V1-CT| inside the training core domain, clamped to [200, 1200] HU.
* `lambda_occ` = median ||grad_res L_core|| / median ||grad_occ L_occ|| on 32 probe batches (forced, ungated residual path).
* Scale constants are computed once on all 110 training patients (no model weights involved).

## Stage 3: OOF gate threshold (training patients only)
* 5 centre-stratified folds of 110 patients (seed 450 split RNG); `OOF-451..455` hold out fold 0..4; each patient is held
  out exactly once and trained on by the other four folds (88 patients).
* Threshold grid {0.50..0.99 step 0.01, 0.995, 0.999}. Feasible iff patient-equal mean
  `fp_bone_frac(final) - fp_bone_frac(V1) <= 0.005` (exact `occupancy_ext` definition: pred bone & ~ref bone / outline voxels).
  Choose the most permissive feasible threshold (highest patient-equal gate core recall); exact ties -> higher threshold;
  none feasible -> `NO_FEASIBLE_GATE_THRESHOLD` stop.

## Final training / evaluation
* `BCR-401..405`, 12 epochs, Adam lr 1e-4 constant, batch 2, AMP off, EMA off, checkpoints at epochs 4/8/12 (12 primary),
  no validation during training, no checkpoint selection, V1 hash checked every epoch.
* One-time exploratory validation (24 patients; auth `BCR_VALIDATION_EVAL_AUTHORISED=BCR-ONE-TIME-VALIDATION`),
  patient-equal paired deltas vs V1, 10,000 centre-stratified bootstrap replicates (seed 42).
* Internal engineering screen (numbers unchanged from the prior frozen GUARDRAILS): soft MAE upper CI <= 1.5 HU,
  air MAE upper CI <= 3.0 HU, FP-bone-fraction upper CI <= 0.005, overall MAE upper CI <= 1.5 HU, no severe patient
  regression (+5 HU overall/soft), centre point limits (soft <= 1.5 HU, FP <= 0.005, bone MAE improved);
  bone MAE must improve in **all five** seeds and the across-seed mean; dense-bone MAE must improve in **>= 2 of 5** seeds.
* Test cohort (22 IDs) is only counted from the split file and never opened.
