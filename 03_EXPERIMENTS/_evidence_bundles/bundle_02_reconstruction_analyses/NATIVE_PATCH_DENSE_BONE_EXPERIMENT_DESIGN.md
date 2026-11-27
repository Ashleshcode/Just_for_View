# Design Freeze — Dense-Bone-Aware Native-Patch U-Net

**Document type:** Experiment design freeze + implementation record.
**Status:** Design frozen; **implementation complete** under separate authorization. **Training, inference, Protocol A/B, commit, and push remain unauthorized.**
**Worktree:** `<W5>`
**Branch:** `experiment/native-fov-patch-unet-2026-11-21`
**HEAD (unchanged; uncommitted implementation):** `d5949474175efd084ef87a50a03f8474a4cbd31d`
**Date:** 2026-11-22

**Related evidence (read-only):**

- `docs/NATIVE_PATCH_IMPLEMENTATION_FREEZE.md`
- `docs/NATIVE_PATCH_FULL_TRAINING_REPORT.md`
- `outputs/reports/native_patch_vs_v1_protocol_a_20261122/REPORT.md`
- `outputs/reports/native_patch_bone_fidelity_diagnostics_20261122/REPORT.md`
- Prior A1 (original worktree `<W1>`, inspected read-only):
  `src/synthrad_sct/losses/pix2pix_losses.py` → `dense_bone_l1_loss` / `generator_loss`
  `configs/unet_l1_ssim_dense_guide_hn_seed42.yaml`
  `configs/unet_l1_ssim_dense_guide_finetune_hn_seed42.yaml`
  `outputs/reports/bone_guidance_a1_training_report_2026-10-20.md`
  `outputs/reports/a1_vs_v1_native_validation_2026-10-20.md`

---

## 1. Motivation and measured evidence

### Research question

**Can a dense-bone-aware auxiliary training objective recover bone occupancy and high-HU fidelity while retaining the native-patch model’s soft-tissue and air improvements versus frozen V1?**

### Completed native-patch baseline (epoch-7 `best_monitor.pt`)

Paired Protocol A vs V1 (n=24; Δ = candidate − V1):

| Metric | Δ | Interpretation |
|--|--:|--|
| Overall MAE | −3.70 HU | Point estimate better; paired CI includes 0 |
| RMSE | −6.47 HU | Candidate favoured (CI excludes 0) |
| Soft / air MAE | −4.47 / −13.07 HU | Candidate favoured |
| Bone MAE (≥200) | **+20.10 HU** | V1 favoured |
| Dense-bone MAE (≥500) | **+30.94 HU** | V1 favoured |
| Signed bone error | **−46.09 HU** | Candidate more under-dense |
| Bone precision / recall | ↑ / ↓ | Fewer predicted bone voxels |

Bone-fidelity diagnostics (same caches; no new inference):

- Predicted bone fraction 0.107 → 0.085; recall 0.660 → 0.581; precision 0.642 → 0.726.
- High-HU **prediction compression** in reference bins ≥200 HU (largest at ≥1500 HU).
- Intermediate/interior bone Δ MAE larger than the thin &lt;3 mm boundary band.
- Bone MAE worse in **20/24** patients; both centers (A descriptively larger).

**Implication:** soft/air gains coexist with systematic dense/high-HU underestimation. A targeted dense-bone intensity term on the **reference** dense mask is the motivated next controlled change—not a boundary-only smoother and not a change to V1 as default.

### Explicit limitation of the prior native-patch run

Training stopped by early stopping at **epoch 15** (patience 8 / min_delta 0.5 HU after min_epochs 12), **before** learning-rate decay at epoch 20. This design **preserves** the frozen ES / schedule / max-40 rules and does **not** extend training to compensate. Any incomplete bone recovery under those rules is an experimental outcome, not a license to weaken the freeze.

---

## 2. Exact previous A1 formula and source references

### Source of truth (code, not coefficient folklore)

Function: `dense_bone_l1_loss` in
`<W1>\src\synthrad_sct\losses\pix2pix_losses.py` (also present identically in this worktree’s copy of that module).

Wiring: `generator_loss(..., dense_bone_l1=...)` multiplies the returned nested L1 by `l1_weight` and adds `ssim_weight * (1 − SSIM)`.

Config (authorized A1 fine-tune):
`configs/unet_l1_ssim_dense_guide_finetune_hn_seed42.yaml`
`lambda_dense: 0.015`, `dense_hu_threshold: 500.0`.

### Mask construction (A1)

\[
M_{\mathrm{dense}}
=
\{ \text{patient\_mask} > 0 \}
\cap
\{ x_{\mathrm{GT}} \ge t_{500} \}
\]

where \(x_{\mathrm{GT}}\) is **reference** CT in normalized training space (clamped to \([-1,1]\) for the comparison), and

\[
t_{500}
=
\mathrm{hu\_threshold\_to\_normalized}(500)
=
\frac{500 - (-1024)}{3071 - (-1024)}\cdot 2 - 1
\approx -0.25568.
\]

- Threshold uses **reference CT only** (never predictions).
- Scale: **normalized CT** \([-1,1]\) (same as L1/SSIM).
- Empty dense set → \(L_{\mathrm{dense}} = 0\) (finite, differentiable via `has_dense` gating).

### Loss nesting (A1)

\[
\begin{aligned}
L_{\mathrm{global}}
&=
\mathrm{mean}\lvert \hat{x} - x \rvert
\quad\text{(full tensor; ``F.l1_loss``)} \\
L_{\mathrm{dense}}
&=
\begin{cases}
\mathrm{mean}_{M_{\mathrm{dense}}}\lvert \hat{x} - x \rvert & |M_{\mathrm{dense}}|>0 \\
0 & \text{otherwise}
\end{cases} \\
L_{\mathrm{recon}}
&=
L_{\mathrm{global}} + \lambda\, L_{\mathrm{dense}},
\quad \lambda = 0.015 \\
L_{\mathrm{total}}
&=
100\, L_{\mathrm{recon}} + 50\,(1 - \mathrm{SSIM}).
\end{aligned}
\]

Equivalently:

\[
L_{\mathrm{total}}
=
100\,(L_{\mathrm{global}} + 0.015\, L_{\mathrm{dense}}) + 50\,(1 - \mathrm{SSIM}).
\]

**Coefficient meaning:** \(\lambda=0.015\) multiplies the **separately averaged** dense MAE **inside** the L1 nest **before** \(\times 100\). Effective contribution of the dense term to \(L_{\mathrm{total}}\) is:

\[
(100 \times 0.015)\, L_{\mathrm{dense}} = 1.5\, L_{\mathrm{dense}}.
\]

It does **not** multiply a “larger raw sum” of absolute errors; both \(L_{\mathrm{global}}\) and \(L_{\mathrm{dense}}\) are **means**.

### A1 empirical context (for coefficient transfer, not success claims)

Paired Protocol A (A1 − V1): overall MAE ≈ +0.07 HU; soft MAE ≈ +1.16; air ≈ −2.60; dense-bone MAE ≈ **−7.68**; signed bone ≈ +9.63 (less underestimation). A1 did **not** beat V1 overall; it did move dense bone in the intended direction at this scale. Native-patch already holds soft/air gains—so the same nested scale is a **hypothesis** for bone recovery **without** intending another soft-tissue sacrifice as large as A1’s.

**A1 vs this proposal (training regime difference):** A1 was a **fine-tune** of V1 slice-256 training at LR \(5\times10^{-5}\). This experiment is a **fresh native-patch** run from V1 weights-only init at LR \(1\times10^{-4}\) under the native-patch sampler/ES freeze—not a copy of A1’s optimizer schedule.

---

## 3. Native-patch adapted formula

### Baseline (unchanged)

Current frozen objective (`native_patch_reconstruction_loss`):

\[
L_{\mathrm{native\_baseline}}
=
100\, L1_{\mathrm{valid}} + 50\,(1 - \mathrm{SSIM}_{\mathrm{valid}}),
\]

with `ssim_data_range = 2.0`, gradient loss = 0, adversarial = off.

\[
L1_{\mathrm{valid}}
=
\frac{\sum M_{\mathrm{valid}}\,\lvert \hat{x} - x \rvert}{\sum M_{\mathrm{valid}}}
\quad(\text{empty } M_{\mathrm{valid}} \text{ is an error}).
\]

\(\mathrm{SSIM}_{\mathrm{valid}}\) uses the frozen valid-window SSIM rules (unpadded → exact V1 SSIM; padded → windows fully inside \(M_{\mathrm{valid}}\)).

### Dense mask (adapted)

Require **all three**:

\[
M_{\mathrm{dense}}
=
\{ x \ge t_{500} \}
\cap
\{ M_{\mathrm{body}} > 0 \}
\cap
\{ M_{\mathrm{valid}} > 0 \}.
\]

| Constraint | Role |
|--|--|
| \(x \ge t_{500}\) | Reference CT ≥ 500 HU (normalized threshold \(t_{500}\)) |
| \(M_{\mathrm{body}} > 0\) | Patient outline only — real out-of-body anatomy is never a dense target |
| \(M_{\mathrm{valid}} > 0\) | Synthetic pad (fill CT −1, body 0, valid 0) never enters the aux |

Batch tensors already expose `mask` (= \(M_{\mathrm{body}}\)) and `valid_mask` in `NativePatchTrainDataset` (`native_patch_dataset.py`); today’s train loop only forwards `valid_mask` into the loss—future implementation must pass body as well. **Not implemented in this design task.**

### Dense term

\[
L_{\mathrm{dense}}
=
\begin{cases}
\dfrac{\sum M_{\mathrm{dense}}\,\lvert \hat{x} - x \rvert}{\sum M_{\mathrm{dense}}} & \sum M_{\mathrm{dense}} > 0 \\
0 & \text{otherwise}
\end{cases}
\]

Same normalized CT space as \(L1_{\mathrm{valid}}\). Differentiable mean over a fixed reference mask (empty → 0).

### Total objective (frozen nesting, matching A1 algebra)

**Canonical nested form (preferred; matches A1 source):**

\[
\boxed{
L_{\mathrm{total}}
=
100\,\bigl(L1_{\mathrm{valid}} + 0.015\, L_{\mathrm{dense}}\bigr)
+
50\,(1 - \mathrm{SSIM}_{\mathrm{valid}})
}
\]

**Equivalent additive form (requested shape):**

\[
L_{\mathrm{total}}
=
L_{\mathrm{native\_baseline}}
+
L_{\mathrm{dense\_auxiliary}},
\qquad
L_{\mathrm{dense\_auxiliary}} = 1.5\, L_{\mathrm{dense}}.
\]

### Interaction with ordinary L1 / why this does not reward fewer bone voxels

- \(M_{\mathrm{dense}}\) is built from **GT** only. Predicting fewer voxels ≥200 HU does **not** shrink the aux denominator.
- Under-predicting HU on dense GT voxels **increases** \(L_{\mathrm{dense}}\).
- Soft/background pixels remain in \(L1_{\mathrm{valid}}\) and SSIM; the aux cannot replace them.
- Unlike a soft bone-weight on all bone, this targets **dense** GT (≥500), matching the diagnostic finding that compression is strongest at high HU / interior dense bone.

### A1 vs native-patch formulation comparison

| Item | A1 (slice 256) | Native-patch adaptation |
|--|--|--|
| Global L1 domain | Full tensor mean | Mean over \(M_{\mathrm{valid}}\) only |
| Dense mask | GT≥500 ∩ patient | GT≥500 ∩ \(M_{\mathrm{body}}\) ∩ \(M_{\mathrm{valid}}\) |
| Nesting | \(100(L_g + \lambda L_d)+50(1-\mathrm{SSIM})\) | Same nesting with \(L1_{\mathrm{valid}}\) |
| \(\lambda\) | 0.015 | **0.015** (hypothesis; §4) |
| Effective aux weight | \(1.5\, L_d\) | \(1.5\, L_d\) |
| Pad handling | N/A (no native pad) | Excluded by \(M_{\mathrm{valid}}\) and \(M_{\mathrm{body}}\) |
| Empty dense | \(L_d=0\) | \(L_d=0\) |

---

## 4. Coefficient rationale and uncertainty

### Previous A1

- Configured \(\lambda = 0.015\) nested inside L1.
- Effective \(L_{\mathrm{dense}}\) weight in \(L_{\mathrm{total}}\): **1.5**.
- Chosen historically to match Pix2Pix dense-aux nesting (`pix2pix_256_hn_dense_bone_aux_l015.yaml`), **not** by V1 optimality search.

### Candidate recommendation (hypothesis, not auto-tuned)

**Use the same nested \(\lambda = 0.015\)** (effective aux weight **1.5**).

**Why not invent a new number without training:**

1. Same CT norm, same outer L1/SSIM weights (100/50), same threshold 500 HU.
2. A1 at this scale moved dense-bone MAE ~−8 HU without destroying overall MAE.
3. Diagnostics show the native-patch failure mode is high-HU compression—the same tissue A1’s term targets.
4. Magnitude estimate (order-of-magnitude, from completed native-patch train logs + Protocol A dense MAE):
   - Logged \(L1_{\mathrm{valid}}\) ~ 0.027–0.036 → weighted L1 ~ 2.7–3.6.
   - Dense MAE ~380–410 HU ⇒ norm MAE ~ \(380 / 2047.5 \approx 0.19\) (rough; 2047.5 HU per unit of \([-1,1]\) half-range).
   - Aux contribution \(1.5 \times 0.19 \approx 0.28\) when dense voxels are present — small vs total loss ~11–13, i.e. a **targeted** nudge, not a soft-tissue override.
5. Many patches will have **empty** \(M_{\mathrm{dense}}\) (body_frac≥0.05 sampling ≠ dense-rich sampling) → intermittent zero aux; average batch contribution lower than the above upper bound.

### Uncertainty (must remain labeled)

| Uncertainty | Effect |
|--|--|
| Patch dense fraction vs full-slice A1 | Aux may fire less often → weaker effective bone pressure |
| Fresh native-patch LR \(1\mathrm{e}{-4}\) vs A1 fine-tune \(5\mathrm{e}{-5}\) | Different optimization dynamics |
| ES may stop ≤15 again before LR decay | Bone recovery may be incomplete under frozen ES |
| A1 soft MAE slightly worsened | Soft/air gains of native-patch are **not guaranteed** to fully persist |

**Bounded alternative (only if a future authorized design revision is requested):** keep nesting; consider \(\lambda \in \{0.010,\,0.015,\,0.020\}\) as a **separate** multi-run study—not part of this single controlled experiment. **This freeze selects a single coefficient: 0.015.**

**Do not** calibrate \(\lambda\) by training in this task.

---

## 5. Masking and normalization details

| Item | Rule |
|--|--|
| CT scale | Existing clip \([-1024,\,3071]\) → \([-1,\,1]\) |
| Threshold map | `hu_threshold_to_normalized(500)` ≈ −0.25568 |
| Pred / GT for aux | Same tensors as L1/SSIM (no re-normalization) |
| Denominator | Dense voxel count only (mean); not global N; not sum of abs |
| Empty dense | \(L_{\mathrm{dense}}=0\); no NaN; batch continues |
| Empty \(M_{\mathrm{valid}}\) | Still illegal for baseline L1 (unchanged) |
| Augmentation | Apply aux **after** aug on the augmented CT/body/valid (same as L1); pad fills remain excluded by masks |
| Inference | Aux is **training-only**; never an input channel; tiled inference unchanged |

---

## 6. Frozen experiment configuration

Preserve the completed native-patch scientific freeze except for the **single** dense-aux addition:

| Item | Value |
|--|--|
| Architecture | Same U-Net, 1 MRI → 1 sCT |
| Patches | 256×256 native; pad MR/CT −1; masks 0 |
| Halo / stride / blend | 128 / 128 / separable Hann ε=1e-3 |
| Sampler | Patient-balanced 8750 = 60×80 + 50×79; seed 42; frozen digests |
| Split | 110 / 24 / 22; Centers A+C; HN |
| Augmentation | Existing patch augment + pad semantics |
| Batch / AMP | 2 / enabled |
| Optimizer | Adam lr \(1\mathrm{e}{-4}\), β=(0.5, 0.999) |
| Schedule | Linear decay start epoch 20; max 40 epochs |
| Early stopping | enabled; monitor `native_patch_monitor_mae_hu`; min_epochs 12; patience 8; min_delta 0.5 HU |
| Val catalogue | Fixed 768 patches (32×24); no aug |
| Init | **Original V1 epoch-72** `best_mae.pt` only |
| Init path | `<W1>\outputs\runs\20261017_133339_unet_l1_ssim_256_hn_seed42_seed42\checkpoints\best_mae.pt` |
| Init SHA-256 | `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` |
| Forbidden init | Prior native-patch `best_monitor.pt` / `latest.pt` / failed-run ckpts |
| Resume | Forbidden for the scientific launch |
| Draw-store rotation | Preserve `d594947` lifecycle (≤1 live store) |
| Baseline loss weights | L1=100, SSIM=50, data_range=2.0, grad=0, GAN off |
| **Only change** | Nested dense aux \(\lambda=0.015\), thr=500 HU, mask §3 |

Same seed and sampler schedule as the completed native-patch baseline so draws remain comparable.

---

## 7. Validation and checkpoint-selection policy

### Primary (unchanged — selects `best_monitor.pt`)

- Patient-equal valid-region masked MAE in HU on the fixed 768-patch catalogue.
- Improvement rule unchanged (min_delta 0 after epoch&lt;12; else 0.5 HU).
- SSIM logged; **not** used for selection.
- Labels remain `native_patch_monitor` (not Protocol A/B).

### Secondary diagnostics only (log; never select checkpoints)

Computed on the **same fixed catalogue**, deterministic, using reference CT + \(M_{\mathrm{body}}\) ∩ \(M_{\mathrm{valid}}\) inside each patch (aggregate patient-equal over 24):

- Bone MAE (GT ≥200 HU)
- Dense-bone MAE (GT ≥500 HU)
- Mean signed bone error (pred − GT)
- Bone precision & recall at 200 HU
- Predicted bone fraction (within valid∩body)
- Dense predicted-intensity stats (mean / frac pred &lt;200 / &lt;500)

**Forbidden:** using these to retune \(\lambda\), override `best_monitor.pt`, or claim Protocol A during training.

### Final comparison (separate authorization)

One paired native-volume Protocol A (n=24) of this run’s `best_monitor.pt` (tiled) vs frozen V1 (legacy resize), plus descriptive comparison to the prior native-patch Protocol A table. No Protocol B; no test set; no n=21 unless separately authorized.

---

## 8. Reproducibility metadata

| Field | Value |
|--|--|
| Design doc | `docs/NATIVE_PATCH_DENSE_BONE_EXPERIMENT_DESIGN.md` |
| Code HEAD (design time) | `d5949474175efd084ef87a50a03f8474a4cbd31d` |
| Prior native-patch run | `20261122_104031_unet_l1_ssim_native_patch_256_hn_seed42` |
| Prior Protocol A | `outputs/reports/native_patch_vs_v1_protocol_a_20261122/` |
| Bone diagnostics | `outputs/reports/native_patch_bone_fidelity_diagnostics_20261122/` |
| A1 formula refs | `pix2pix_losses.dense_bone_l1_loss`; A1 finetune config/report |
| Init SHA-256 | `7857967d…0164` |
| Split SHA-256 (from prior run meta) | `d4c7911e57572235c4226937a76b3bc21d4c0e8f3e73c208f06948b507b7bb31` |

Future implementation must record: git commit, dirty flag, config hash, init SHA, catalogue hash, \(\lambda\), threshold, sampler digests, and explicit `dense_bone_aux: nested_lambda_0.015`.

---

## 9. Risks and stop criteria

| Risk | Mitigation / stop |
|--|--|
| Soft/air MAE regress vs native-patch baseline | Stop interpretation as failure of “retain soft gains”; still report vs V1 |
| Aux empty too often (no dense in patches) | Log `dense_fraction` / `n_dense`; if near-zero for many epochs, stop and redesign sampling—do not silently raise \(\lambda\) |
| Non-finite loss | Abort epoch; preserve artifacts; no auto-retry |
| Disk / draw-store | Same rotation gates as `d594947` |
| Init SHA mismatch | Hard stop |
| Accidental Protocol A in loop | Forbidden |
| Desire to weaken ES because epoch-15 stop | **Forbidden** under this freeze |
| Promoting candidate on dense MAE alone | Forbidden; full tissue trade-off required |

**Promising (predeclared, not “success”):** vs prior native-patch Protocol A — lower bone & dense MAE; signed bone closer to 0; recall↑ without unacceptable precision collapse; soft/air not materially worse; then judge vs V1 with the same n=24 Protocol A. V1 remains default until that evidence is reviewed.

---

## 10. Exact training command template (future authorization only)

**Do not run now.** Config exists; launch is still unauthorized.

```text
# AFTER separate TRAINING authorization only:
<W1>\.venv\Scripts\python.exe -u scripts/train_native_patch.py \
  --config configs/unet_l1_ssim_native_patch_dense_aux_256_hn_seed42.yaml \
  --init-generator "<W1>\outputs\runs\20261017_133339_unet_l1_ssim_256_hn_seed42_seed42\checkpoints\best_mae.pt"
# Never pass --resume.
# Verify init SHA-256 == 7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164 before launch.
```

Working directory / `PYTHONPATH` must resolve this worktree’s code and the main data root as in the completed native-patch scientific run.

---

## 11. Paired Protocol A evaluation plan (after training authorization)

1. Fresh isolated report directory (do not overwrite prior Protocol A).
2. Re-infer **both** V1 (`legacy_resize`) and candidate (`tiled_native_patch`) on the 24 val patients.
3. V1 baseline consistency gate: overall MAE rounds to **129.77**.
4. Same metric stack / bootstrap (10k, seed 42, center-stratified 14A/10C).
5. Report Δ vs V1 **and** descriptive Δ vs prior native-patch Protocol A means (not a second statistical “promotion” test unless authorized).
6. No Protocol B; no test; no n=21 unless authorized.
7. Do not compare patch-monitor HU to Protocol A HU.

---

## 12. Stop boundary (updated after implementation authorization)

**Done under implementation authorization:** loss, secondary bone diagnostics, config, unit tests, this implementation section.

**Still unauthorized:**

- Training (including smoke / single epoch)
- Inference on real patients
- Protocol A/B
- Test-set access
- Optimizer steps beyond isolated loss autograd in unit tests
- Commit / push

**Await review and separate authorization for the scientific run.**

---

## 13. Implementation record (2026-11-22)

### 13.1 Verified A1 source semantics

| Item | Source | Behavior |
|--|--|--|
| Function | `<W1>\src\synthrad_sct\losses\pix2pix_losses.py` → `dense_bone_l1_loss` | Same module copy in this worktree |
| Mask | `inside = patient_mask > 0`; `x = real_ct.clamp(-1,1)`; `t = hu_threshold_to_normalized(500)`; `dense = inside & (x >= t)` | Reference CT only |
| Threshold | `hu_threshold_to_normalized` | \(t_{500} \approx -0.25567765567765566\) |
| Reduction | Global selected-voxel mean: `sum(\|pred-gt\|·M) / n_dense` | **Not** per-sample then batch-average |
| Empty | `has_dense` gate → `L_dense = 0` finite | Autograd-safe (`denom.clamp_min(1)`) |
| Nesting | `L_recon = L_global + λ L_dense`; outer `l1_weight * L_recon` | λ inside L1 weight |
| Same tensors | Uses same `fake_ct` / `real_ct` as global L1 | Yes |

Native-patch adaptation adds \(M_{\mathrm{valid}}\) intersection (exclude synthetic pad) while preserving the A1 reduction and nesting algebra.

### 13.2 Native-patch loss implementation

| Item | Location |
|--|--|
| Mask / L_dense | `src/synthrad_sct/losses/native_patch_losses.py` → `dense_bone_mask_native`, `dense_bone_l1_native` |
| Total objective | `native_patch_reconstruction_loss(..., body_mask=, dense_bone_l1=)` |
| Threshold helper | Reuses `pix2pix_losses.hu_threshold_to_normalized` (no duplicated intensity map) |
| Body field | Batch key `mask` (`native_patch_dataset`); not confused with `valid_mask` |

Approved formula:

\[
L_{\mathrm{total}} = 100\cdot(L1_{\mathrm{valid}} + 0.015\cdot L_{\mathrm{dense}}) + 50\cdot(1-\mathrm{SSIM}_{\mathrm{valid}})
\]

Equivalent: \(L_{\mathrm{native\_baseline}} + 1.5\cdot L_{\mathrm{dense}}\).

\(M_{\mathrm{dense}} = (\mathrm{GT}_{HU}\ge 500) \cap M_{\mathrm{body}} \cap M_{\mathrm{valid}}\).

Logged components (normalized intensity, **not** HU): `l1_valid_raw`, `dense_l1_raw`, `dense_l1_weighted` (= \(1.5\times\) raw when λ=0.015, L1_w=100), `ssim_loss_raw`, `ssim_weighted`, `total_loss`. Legacy aliases `l1` / `ssim` / `total` retained.

`λ=0` or `enabled=false` reproduces the prior native-patch baseline within existing test tolerance; global valid L1 / valid-window SSIM unchanged.

### 13.3 Secondary bone diagnostics

| Item | Location |
|--|--|
| Per-patch metrics | `src/synthrad_sct/training/native_patch_bone_diagnostics.py` → `patch_bone_diagnostics` |
| Patient-equal aggregate | `aggregate_patient_equal_bone_diagnostics` |
| Monitor hook | `monitor_native_patches(..., compute_bone_diagnostics=True)` |
| Names | Prefix `native_patch_bone_diagnostic_*` only; never Protocol A/B |
| Selection | Unchanged: sole checkpoint metric remains `native_patch_monitor_mae_hu` |

Metrics (body ∩ valid; reference CT labels): bone MAE ≥200; dense MAE ≥500; signed bone mean (pred−GT); precision/recall @200; pred bone fraction; dense pred mean + p25/p50/p75; % patches with dense; per-patient then equal cohort mean. Empty regions → `None` / NR, never NaN metrics.

### 13.4 Configuration

`configs/unet_l1_ssim_native_patch_dense_aux_256_hn_seed42.yaml` inherits the baseline native-patch YAML and changes only:

- `project.name` / `project.description`
- `loss.dense_bone_l1.enabled: true`
- `loss.dense_bone_l1.lambda_dense: 0.015`
- `loss.dense_bone_l1.dense_hu_threshold: 500.0`

Baseline config file left unmodified. Resolved flatten-diff vs baseline confirms no other scientific keys differ.

### 13.5 Unit tests

| File | Coverage |
|--|--|
| `tests/test_native_patch_dense_bone_loss.py` | Threshold; body/valid/pad/background; A1 reduction; uneven occupancy; empty finite zero + grads; dense-only grads; weighted 1.5×; total formula; λ=0 baseline match; body required; CPU |
| `tests/test_native_patch_bone_diagnostics.py` | Eval mask; pad/body exclusion; empty → None; P/R; patient-equal aggregation + prefix |

No training, real-patient inference, or optimizer steps in tests (isolated `loss.backward()` only).

### 13.6 Unresolved differences from A1

| Difference | Reason |
|--|--|
| Extra \(M_{\mathrm{valid}}\) in dense mask | Native patches have synthetic pad; A1 full-frame tensors did not |
| Global L1 domain is valid-region mean, not full-tensor `F.l1_loss` | Pre-existing native-patch baseline; dense nests beside that L1, not A1’s full-frame global |
| No GAN / discriminator | Native-patch / generator-only path (same as native-patch baseline) |

Reduction of \(L_{\mathrm{dense}}\) itself matches A1 (global selected-voxel mean). Coefficient \(0.015\) frozen; not retuned.
