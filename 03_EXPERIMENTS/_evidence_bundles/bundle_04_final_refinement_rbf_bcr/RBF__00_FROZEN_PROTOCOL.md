# FROZEN PROTOCOL — Final V1-preserving, bone-selective residual refinement (RBF)

Frozen before calibration, training and validation. Hash/timestamp: `00_protocol_freeze_record.json`.
Any deviation after this point must be reported as a deviation, never silently applied.

## Question
Can a frozen V1 sCT generator be improved in reference-bone reconstruction by a separately trained,
gated and bounded residual correction, while preserving V1 where a correction is not justified?
Structural guarantee (narrow): the correction is exactly zero wherever the gate is off.
False-positive gate activations remain possible; they are measured and penalised.

## Frozen inputs
- V1: `<W1>\outputs\runs\20261017_133339_unet_l1_ssim_256_hn_seed42_seed42\checkpoints\best_mae.pt`,
  SHA-256 `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164`. Frozen: eval mode,
  requires_grad=False, run under no_grad, not in the optimiser; InstanceNorm has no running stats; no EMA/weight decay.
- Data: Head & Neck, Centres A and C only. Split `split_seed42.json`: train 110 (64 A + 46 C), validation 24
  (14 A + 10 C), test 22 (sealed; IDs counted only, no arrays/predictions/metrics opened).
- V1 domain: 2D axial full-FOV, volume-level robust-percentile MRI normalisation, slice resize to 256x256,
  CT clipped to [-1024, 3071] and mapped to [-1, 1]. Training uses the existing 256x256 NPZ training slices.
- Evaluation domain: patient outline mask. Reference bone CT >= 200 HU; dense bone CT >= 500 HU;
  soft -500 <= CT < 200; air CT < -500.

## Model
`final_hu = clip(V1_hu + g(p_bone) * tanh(raw_delta) * delta_max_hu, -1024, 3071)`
- Heads attach to the V1 last-decoder feature (input of `generator.final`, captured by a forward pre-hook),
  plus the V1 normalised output and the MRI. Two separate heads (occupancy, residual); 1x1 reduce -> 3x3 -> 3x3 -> 1x1.
- Gate: `g(p) = 0` for `p <= 0.5`; `g = smoothstep((p-0.5)/0.5)` otherwise; bounded in [0, 1]. tau = 0.5 is fixed.
- Residual bound: `tanh(raw) * delta_max_hu`, delta_max_hu = pooled-voxel 99.5th percentile of |V1 - CT| in reference
  bone on training patients only (256x256 slice domain, no augmentation), clamped to [200, 1200] HU. Engineering bound only.
- Occupancy output bias initialised to logit(0.1) (gate closed at initialisation).
- Native evaluation: V1 via the historical legacy resize path; the 256x256 gated correction is resized to native
  (bilinear, no anti-aliasing) and multiplied by the nearest-neighbour gate-active indicator, so the native correction
  is exactly zero where the gate is off.

## Loss
`L = L_bone + lambda_occ * L_occ + lambda_preserve * L_preserve`
- L_bone: Huber (beta 50 HU, HU/1000 scale) between final_hu and reference CT on reference bone inside outline;
  per-slice masked mean, averaged over evaluable slices.
- L_occ: per-slice masked BCE + batch SoftDice on reference bone inside outline.
- L_preserve: mean |gated correction|/1000 on reference non-bone inside outline (per-slice); soft and air components logged.
- Non-evaluable terms (empty region) are omitted and counted, never converted to 0.
- Coefficients: gradient-ratio calibration at initialisation (calibration seed 300, 32 training-only probe batches):
  equal median gradient magnitude targets (see `calibration/coefficients.json`). Frozen once; identical for all seeds.

## Training (pre-registered)
Seeds 301, 302, 303 (RBF-301/302/303), sequential. 12 epochs, constant LR 1e-4 (Adam 0.9/0.999, no weight decay),
batch size 2, fp32 (AMP not enabled), no EMA, every training slice once per epoch (seed-specific order, V1 augmentation
settings, no bone oversampling). Save epochs 4, 8, 12; epoch 12 is primary. No validation during training, no early
stopping, no checkpoint selection. OOM / non-finite persistence / any guard failure -> stop and report.

## One-time validation evaluation (exploratory internal validation)
V1 + RBF-301/302/303 epoch 12 on the 24 validation patients, once. The validation cohort has prior use:
results are exploratory internal validation, not independent confirmation or external validation.
Patient-equal Protocol A metrics; paired candidate - V1 deltas; 10,000 centre-stratified patient bootstrap, seed 42.
Per-seed results plus an across-seed summary (per-patient mean of the three seed deltas, bootstrapped over patients);
seed variability reported separately. No pseudo-replication.

## Predeclared internal engineering screen (not clinical tolerances)
Guardrail numbers carried forward from the prior internal Option B screen for comparability.
1. Bone MAE: across-seed mean delta < 0 AND all three seed point estimates < 0.
2. Dense-bone MAE: improvement (delta < 0) in >= 2 of 3 seeds.
3. Soft-tissue MAE: upper 95% CI of across-seed mean delta <= +1.5 HU.
4. Air MAE: upper 95% CI of across-seed mean delta <= +3 HU.
5. False-positive bone fraction: upper 95% CI of across-seed mean delta <= +0.005.
6. Overall MAE (operationalisation of "no material degradation", fixed here before training):
   upper 95% CI of across-seed mean delta <= +1.5 HU.
7. Severe patient regression (operationalisation, fixed here): no patient with across-seed mean overall MAE delta
   > +5 HU or soft MAE delta > +5 HU.
8. Centre subgroups (operationalisation, fixed here, descriptive point estimates): in each of Centre A and C,
   across-seed mean soft MAE delta <= +1.5 HU, FP bone fraction delta <= +0.005, and bone MAE delta < 0.
Decision: all pass -> eligible only for supervised dosimetric evaluation (not clinically validated, not promoted).
Any fail -> not accepted; V1 remains the fallback. Guardrails are not altered after results.

## Out of scope
No Option B reruns, no C-101, no further sweeps/seeds, no test evaluation, no dosimetry, no clinical review,
no paper drafting, no Git staging/commit/push or destructive Git operations.
