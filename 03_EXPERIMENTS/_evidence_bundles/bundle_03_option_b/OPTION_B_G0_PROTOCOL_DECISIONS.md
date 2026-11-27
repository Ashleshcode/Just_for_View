# G0 protocol decisions (Option B coding task)

Encoded in configs under `configs/occupancy_intensity_pilot/` and evaluators in
`synthrad_sct.evaluation.g4_warning` / `pilot_decision_harness`.

## G4 — documentation-only warning

- Not a hard failure, not a promotion gate, **not** part of the C-arm launch gate.
- Validation Protocol A patient-level metrics only; reject test inputs.
- Reference: **M0-101** patient-level IQR. Report **M0-202** medians as seed context only (do not pool).
- Harmful directions: localisation error ↑, abs(width_ratio−1) ↑, abs(strength_ratio−1) ↑,
  through-plane gradient MAE ↑, through-plane correlation ↓.
- Flag metric if arm median is **beyond** the harmful-side IQR boundary (strict: `>` Q3 or `<` Q1).
- Combined G4 warning iff ≥1 edge-family flag **and** ≥1 through-plane-family flag.
- Missing family/metric → `NOT EVALUABLE` (never “clear”).

## Learning-rate / schedule

- Exactly **12** epochs; **constant** LR; `scheduler.type: none`.
- No warm-up, decay, or per-arm LR variation.
- Checkpoints at epochs **4, 8, 12**; primary = **12**.
- Metric early-stopping **disabled**; technical stop only (NaN/OOM/divergence) in future runs.

## Seeds / arms

- M0-101, A-101, B-101, (conditional C-101) use seed **101** with matched digests.
- M0-202 is the second control seed.
- C config refuses launch unless `c_gate_satisfied: true` (future authorised gate).

## Training authorisation

This coding task does **not** authorise training, inference, or real-data evaluation.
