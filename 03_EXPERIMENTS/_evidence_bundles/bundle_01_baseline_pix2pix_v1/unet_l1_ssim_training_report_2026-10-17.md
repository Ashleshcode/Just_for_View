# U-Net L1 + SSIM training report

**Report date:** 2026-10-17  
**Scope:** Reporting and artifact audit only. No training, fine-tuning, new inference, or test-set evaluation was performed for this document.  
**Dataset:** SynthRAD2025 Task 1, Head & Neck, Centers **A** and **C** only (Center **D** excluded).  
**Split:** seed **42** — train 110 / validation 24 / internal test 22 (test unused here).

---

## Run identity (verified)

| Field | Value |
|-------|--------|
| Authorized config | `configs/unet_l1_ssim_256_hn_seed42.yaml` |
| Preflight config hash | `87aa8a4aefd7f3dedaf7aa272a05073487850e8c6ed8a0e05730bb22cdd950eb` (`final_launch_preflight.json`) |
| Matching run directories under `outputs/runs/` | **One:** `outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42` |
| Saved effective config | `…/config.yaml` (project name `unet_l1_ssim_256_hn_seed42`) |
| Run `reproducibility.json` config hash | **Identical** to preflight hash |
| Checkpoint `experiment_id` | `20261017_133339_unet_l1_ssim_256_hn_seed42_seed42` |
| Checkpoint `adversarial_training` / discriminator | `False` / `None` |
| Exit status | `stop_status=completed` in `best_scores.json`; log line `Training complete: … \| status=completed` |

**Identity conclusion:** The authorized run is uniquely identified by project name, config hash match to the launch preflight, and checkpoint metadata. It is not assumed merely because it is the newest folder.

| Timing / epochs | Source | Value |
|-----------------|--------|-------|
| Log start | `outputs/logs/unet_l1_ssim_train_2026-10-17.log` | 2026-10-17 **13:33:38** |
| First train epoch log | same | 2026-10-17 **13:37:12** (epoch 0) |
| Final val epoch log | same | 2026-10-17 **21:13:09** (epoch 99) |
| Wall-clock (log span) | start→end above | **≈7.66 h** |
| Sum of `train_metrics.csv` `epoch_seconds` | CSV | **≈5.40 h** (train only; validation time not in that column) |
| Configured epochs | effective config | **100** (epochs 0–99) |
| Completed epochs | `val_metrics.csv` / `train_metrics.csv` | **100 / 100** |
| Early stopping | config + ckpt | **disabled** |

---

## A. Executive summary

This experiment tested a **non-adversarial** reconstruction strategy: the same U-Net generator as the Pix2Pix baseline, **without** a discriminator, optimized with weighted **L1** plus differentiable **(1 − SSIM)** on normalized CT. The change from Pix2Pix is removal of adversarial training and addition of the SSIM training term; architecture capacity and data split are otherwise matched.

Training **completed successfully** for all 100 configured epochs. The checkpoint selected for evaluation is `checkpoints/best_mae.pt` at **epoch 72**, chosen by **primary slice-level validation MAE** during training (**117.93 HU**), not by SSIM and not by the n=21 sensitivity cohort.

On **native-volume** patient-equal primary validation (**n=24**), overall MAE is **129.77 HU** versus reproduced Pix2Pix baseline **130.37 HU** (Δ **−0.60 HU**). Bone and dense-bone (≥500 HU) MAE improve more clearly; soft-tissue MAE improves slightly; **air MAE worsens** (~+9.6 HU). Evaluation SSIM / MS-SSIM rise only by ~0.001 / ~0.002. The **n=21** sensitivity analysis (excluding three registration-flagged cases) shows the **same directional pattern**. Corrected soft/bone-window qualitative figures exist under the run’s `phase4_bone_and_visuals/figures/`.

**Main conclusion:** Training completion is verified, but the scientific result is a **small overall HU gain with a bone-favourable / air-unfavourable trade-off**, not a decisive win. The hypothesis of large structural gains is **only weakly supported** numerically. Residual bone error remains large (~289 HU MAE). This is **not** clinical readiness, dose agreement, or registration certification.

**Unresolved limitations:** small two-center cohort; unresolved MRI–CT visual alignment for REDACTED_CASE_ID / REDACTED_CASE_ID / REDACTED_CASE_ID; no dose metrics; no external validation; checkpoint `git_commit` is null; no paired bootstrap CI for this candidate (outstanding).

---

## B. Experiment objective and hypothesis

**Hypothesis (under test, not proven):**  
Removing the adversarial discriminator and optimizing a weighted combination of L1 reconstruction loss and SSIM loss may preserve or improve structural similarity of generated CT while maintaining acceptable intensity accuracy relative to prior Pix2Pix and tissue-weighted variants.

**Objective:** Compare this non-adversarial reconstruction recipe against existing project approaches (Pix2Pix baseline, bone-weighted L1, adaptive tissue weighting, dense-bone auxiliary L1) on the **same** seed-42 validation cohort, without changing the split or evaluating the internal test set for selection.

Pre-authorization packaging lived under `outputs/reports/training_readiness_2026-10-15/unet_l1_ssim_pretraining_review/` (`preflight_pass: true`, `authorized_to_train: true` in `final_launch_preflight.json`).

---

## C. Exact implementation and configuration

### Verified loss

Intended and **executed** objective (effective config + checkpoint-embedded config + train logs):

\[
\mathcal{L}_{\mathrm{total}} = 100 \cdot \mathrm{L1} + 50 \cdot (1 - \mathrm{SSIM})
\]

on **normalized** CT in approximately **[-1, 1]**, with `ssim_data_range: 2.0`.

| Setting | Effective value | Evidence |
|---------|-----------------|----------|
| `loss.l1_weight` | 100.0 | `config.yaml`, ckpt `config` |
| `loss.ssim_weight` | 50.0 | same |
| `loss.ssim_data_range` | 2.0 | same |
| `loss.adversarial_weight` | 0.0 | same |
| `training.adversarial_training` | **false** | config, logs (`adversarial_training=false`), ckpt |
| Discriminator built | **No** (`discriminator` state `None` in ckpt) | `best_mae.pt` |
| Bone / adaptive / dense aux losses | **disabled** | effective config |

**Implementation:** `ssim_reconstruction_loss` and `generator_loss(..., adversarial_training=False, ssim_weight=…)` in `src/synthrad_sct/losses/pix2pix_losses.py` (torchmetrics SSIM, `data_range` as configured). Preflight verification log: **24 focused tests passed (SSIM + generator-only)** (`verification_test_log.txt`).

### Domain distinction (mandatory)

| Domain | What it is | Where reported |
|--------|------------|----------------|
| **Training SSIM term** | Differentiable `1−SSIM` on **normalized** CT; torchmetrics; contributes to `g_ssim` / `g_total` | `train_metrics.csv`, train log |
| **Evaluation SSIM / MS-SSIM** | Image similarity on **HU** volumes via the evaluation stack (skimage-based path used by native metrics) | `val_metrics.csv` (slice), native patient metrics |

These are **not interchangeable**. A lower training `g_ssim` does not equal higher evaluation SSIM.

### Generator and training recipe

| Item | Value |
|------|--------|
| Model registry name | `pix2pix` with `generator: unet` |
| Channels / depth | `base_channels: 64`, `num_downs: 8`, 1→1 |
| Image size | 256×256 |
| CT clip / normalize | [-1024, 3071] HU ↔ [-1, 1] |
| MRI normalization | `robust_percentile` |
| Batch size | 2 |
| Optimizer | Adam, lr 0.0002, β1=0.5, β2=0.999 |
| Scheduler | linear decay from epoch 50 over 100 epochs |
| AMP | true |
| Seed | 42 |
| Epochs | 100 |
| Validate every | 1 |
| Save every | 5 (+ best_* / latest) |
| Checkpoint selection | **min primary validation MAE** → `best_mae.pt` |
| Manifest / split | `data/manifests/full_manifest.csv`, `data/splits/split_seed42.json` |
| Centers | A, C allowed; D excluded |

### Environment (from run `environment.json` / train log GPU block)

| Item | Value |
|------|--------|
| OS | Windows 10 (build 26300) |
| Python | 3.11.7 |
| PyTorch / CUDA | 2.6.0+cu124 / 12.4 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB) |
| torchmetrics | 1.9.0 |
| Git commit in checkpoint | **null** (`git_info.json`: `"available": false`) |

---

## D. Training execution and convergence

**Sources:** `outputs/logs/unet_l1_ssim_train_2026-10-17.log`, `train_metrics.csv`, `val_metrics.csv`, `best_scores.json`.

| Quantity | Epoch 0 | Epoch 99 | Best (epoch 72) |
|----------|---------|----------|-----------------|
| Train `g_total` | 14.621 | 6.978 | — |
| Train `g_l1` (unweighted mean L1) | 0.0405 | 0.0111 | — |
| Train `g_ssim` (`1−SSIM` mean) | 0.2115 | 0.1174 | — |
| Train `g_gan` | **0.0** every epoch | 0.0 | — |
| Train `d` (discriminator loss) | **NaN** (D inactive) | NaN | — |
| Slice-val MAE (HU) | 157.57 | 118.38 | **117.93** |
| Slice-val SSIM | 0.8669 | 0.9089 | 0.9091 (at best MAE epoch in CSV) |

**Trajectory notes (from CSVs/logs, no re-training):**

- Generator loss declined smoothly; no NaN/`inf` train G losses logged.
- `adversarial_training=false` printed every train epoch.
- Validation MAE improved from ~158 HU early to a plateau near ~118–119 HU after mid-training; absolute minimum at epoch **72**.
- Early stopping disabled; run continued to epoch 99 as configured.
- No resume/recovery event appears in the training log; status=`completed`.
- **Dedicated convergence-plot PNG:** **not found** under the run `figures/` tree. Curves can be reconstructed from `train_metrics.csv` / `val_metrics.csv`; TensorBoard event dir `tb/` **exists**.

**Plan vs execution:** Configured 100 epochs with adversarial training off — **executed as planned**. Config file header still says “DRAFT / NOT APPROVED” textually; launch was authorized via preflight (`authorized_to_train: true`) and user task — the **effective run config** matches the approved coefficients and flags.

---

## E. Primary validation results — n=24

**Protocol:** native-volume patient metrics, patient-equal mean over **24** seed-42 validation patients (A=14, C=10).  
**Checkpoint:** `best_mae.pt` epoch **72** (selected by **slice-level** primary val MAE during training).  
**Artifacts:**  
`…/reports/native_val_comparison/summary_metrics.json`, `patient_metrics_n24.csv`,  
`…/reports/phase4_bone_and_visuals/bone_and_visual_summary.json`, `patient_bone_metrics_n24.csv`.  
**Test overlap:** none (verified against `split_seed42.json`).

### Important: slice-wise vs native-volume

| Metric family | Definition | Best-epoch value / use |
|---------------|------------|-------------------------|
| **Slice-val MAE** | Trainer validation on 256² retained slices | **117.93 HU** @72 — **checkpoint selection only** |
| **Native-volume MAE** | Full-resolution patient volumes after inference | **129.77 HU** (cohort mean) — **reported research comparison** |

Do **not** compare 117.93 directly to another model’s native MAE without stating the protocol.

### Cohort means (native-volume, patient-equal)

Against **reproduced Pix2Pix baseline** (`20261009_084905_…` / `best_mae.pt` epoch 70) in the same eval scripts:

| Metric | Baseline | U-Net L1+SSIM | Δ (cand − base) |
|--------|----------:|--------------:|----------------:|
| Overall MAE (HU) | 130.37 | 129.77 | **−0.60** |
| Overall RMSE (HU) | 244.80 | 239.46 | **−5.34** |
| SSIM | 0.8888 | 0.8899 | **+0.0011** |
| MS-SSIM | 0.9224 | 0.9246 | **+0.0022** |
| Soft-tissue MAE (HU) | 90.93 | 89.35 | **−1.59** |
| Air MAE (HU) | 165.49 | 175.13 | **+9.64** |
| Bone MAE (HU) | 305.72 | 289.35 | **−16.37** |
| Bone signed mean (HU) | −210.17 | −199.13 | **+11.05** (less negative) |
| Dense-bone MAE ≥500 HU | 393.55 | 377.94 | **−15.61** |
| Bone mask precision | 0.648 | 0.642 | −0.006 |
| Bone mask recall | 0.630 | 0.660 | **+0.030** |
| Bone mask Dice | 0.637 | 0.649 | **+0.012** |
| Bone mask specificity | 0.960 | 0.957 | −0.003 |
| Bone/non-bone voxel accuracy | 0.926 | 0.927 | +0.001 |

**Accuracy note:** “mask accuracy” is **thresholded bone vs non-bone voxel classification inside the patient mask** (bone HU threshold from the verified diagnostic code). It is **not** general CT reconstruction accuracy.

**Patient-level paired MAE deltas** (from `patient_metrics_n24.csv`): mean Δ **−0.60 HU**, sample SD **3.16**, improved in **15/24** patients. **Paired bootstrap CIs for this candidate:** **not present** in artifacts (outstanding; prior dense-aux work had separate bootstrap files).

---

## F. Secondary registration sensitivity — n=21

**Excluded from this analysis only:** `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, `REDACTED_CASE_ID` (still included in primary n=24).  
**Why flagged:** Registration QC resolution (`registration_qc_resolution_2026-10-15/`): shared physical grid verified, but **visual MRI–CT edge mismatch** remains (strong for 085/066; milder/possible for 039). Anatomical correspondence is **not certified**.  
**Role of n=21:** sensitivity check — **not** a replacement validation cohort and **not** used for checkpoint selection.

| Metric | Baseline n=21 | L1+SSIM n=21 | Δ |
|--------|--------------:|-------------:|--:|
| Overall MAE (HU) | 123.07 | 122.69 | **−0.38** |
| RMSE (HU) | 232.54 | 227.58 | **−4.95** |
| SSIM | 0.8978 | 0.8988 | **+0.0010** |
| MS-SSIM | 0.9333 | 0.9354 | **+0.0021** |
| Soft MAE (HU) | 84.67 | 83.48 | **−1.19** |
| Air MAE (HU) | 155.97 | 166.34 | **+10.37** |
| Bone MAE (HU) | 298.83 | 280.96 | **−17.87** |
| Dense ≥500 MAE (HU) | 378.53 | 359.92 | **−18.61** |
| Bone Dice | 0.650 | 0.663 | **+0.013** |

**Do conclusions change?** **No material change in direction:** still a small overall MAE edge, clearer bone/dense-bone gains, soft slightly better, air worse. Absolute MAE is lower for both models once flagged cases are removed (as expected if those cases are hard / confounded).

---

## G. Visual-quality assessment

### Display QA (pre-train)

`outputs/reports/visualization_qa_2026-10-17/`

- Cached CT/sCT arrays are **HU**; normalize↔denormalize round-trip **PASS**.
- Soft window W/L **400 / 40** → **[-160, 240] HU**; bone W/L **1500 / 300** → **[-450, 1050] HU**.
- Corrected display yields hundreds of unique gray levels; legacy `clip(window)` path was near-binary (**2** levels).
- Display mapping **does not mutate** source arrays; model preprocessing **unchanged**; stop condition **not** triggered.

### Qualitative comparison figures (post-train)

**Dir:** `outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42/reports/phase4_bone_and_visuals/figures/` (**9** PNGs).  
**Selection rule** (`selection.json`): model-independent on **baseline** metrics — median overall MAE, median bone MAE, highest/lowest overall MAE per center A and C, plus the three flagged cases with explicit alignment labels. **Not** cherry-picked best L1+SSIM outputs.

**Panels:** MRI | reference CT | baseline Pix2Pix sCT | U-Net L1+SSIM sCT; soft and bone windows; MRI not CT-windowed.

**Observed (visual, not clinical claims):**

- Soft-tissue windows are usable (not binary).
- L1+SSIM often appears **smoother / less grainy** than Pix2Pix (consistent with dropping GAN and adding SSIM).
- Fine bone / cortical detail remains **under-resolved** vs reference for **both** models; numerical bone gains do not restore reference sharpness.
- Soft-tissue contrast is broadly preserved; air-cavity behaviour is harder to judge visually than via air MAE.
- Flagged cases must be read as **alignment-confounded**, not as clean model-failure demos.

**Agreement with metrics:** Mild SSIM gains and smoother looks align; the **air MAE regression** is a quantitative finding that visuals alone can understate. Sharpness ≠ correctness.

---

## H. Comparison with previous project experiments

**Shared protocol where claimed:** seed-42 **validation n=24**, Centers A+C, native-volume patient-equal means, outside-mask ignored per tissue/volume metric code.  
**Caveats:** Dense-bone MAE (≥500 HU) and bone Dice are tabulated only where the **same diagnostic definition** was computed. Bone-weighted / adaptive **dense_hu500** under that definition: **unavailable** in their native summaries (bone-gap CSV for those models lacks `dense_hu500_mae_hu`). Paired bootstrap CIs exist for some prior experiments, **not** for L1+SSIM.

| Method | Run (best_mae epoch) | Overall MAE | Soft MAE | Air MAE | Bone MAE | Dense ≥500 MAE | SSIM | Bone Dice |
|--------|----------------------|------------:|---------:|--------:|---------:|---------------:|-----:|----------:|
| Pix2Pix baseline | `20261009_084905_…` (70) | **130.37** | 90.93 | 165.49 | 305.72 | 393.55 | 0.8888 | 0.637 |
| Bone-weighted L1 (w=2) | `20261010_082006_…` | 135.00 | 96.28 | 175.60 | 294.15 | *unavailable* | 0.8840 | 0.641† |
| Adaptive tissue (review75) | `20261011_074500_…` (61) | 132.30 | 93.21 | 167.51 | 308.11 | *unavailable* | 0.8867 | 0.630† |
| Dense-aux λ=0.015 | `20261012_075845_…` (68) | 130.97 | 95.61 | 164.82 | **284.46** | **350.86** | 0.8887 | 0.649 |
| **U-Net L1+SSIM (this)** | `20261017_133339_…` (**72**) | **129.77** | **89.35** | 175.13 | 289.35 | 377.94 | **0.8899** | 0.649 |

† Dice from `bone_gap_diagnostic/summary_bone_metrics.csv` (ALL); dense-aux / baseline / L1+SSIM Dice from matching diagnostic pipelines (dense-aux final report / phase4).  
Sources: bone-weighted `summary_metrics.json`; adaptive `native_val_adaptive/summary.json`; dense-aux `native_val_dense_aux_l015/summary_metrics.json` + final evaluation report; this run phase4/native summaries.

**Highlights (multi-metric, no universal winner):**

- **Best overall MAE among these verified native tables:** U-Net L1+SSIM (129.77), narrowly ahead of Pix2Pix (130.37). Margin is small vs cohort spread.
- **Best bone / dense-bone MAE:** dense-aux still leads bone (284.46) and dense (350.86); L1+SSIM is second on bone among listed and improves dense vs Pix2Pix but not vs dense-aux.
- **Soft-tissue:** L1+SSIM best among listed; dense-aux and bone-weighted regress soft.
- **Air:** L1+SSIM and bone-weighted worsen air; dense-aux roughly neutral vs baseline.
- **SSIM:** L1+SSIM slightly highest; differences are tiny.
- **Hypothesis support:** Partial — intensity accuracy roughly preserved/slightly improved and bone somewhat better without adversarial loss, but SSIM gains are minimal and air degrades; not a strong confirmation of large structural benefit.

---

## I. Interpretation and scientific discussion

1. **Removing the discriminator — quantitative reconstruction?** Slight **improvement** in overall native MAE/RMSE vs Pix2Pix; not a large effect.
2. **Structural loss → evaluation SSIM/MS-SSIM?** **Yes, slightly** (+0.001 / +0.002). Training SSIM loss fell substantially; evaluation SSIM did not jump proportionally (different domain/implementation).
3. **Bone?** **Improved** vs Pix2Pix (MAE, signed bias toward zero, recall/Dice); still far from solved; dense-aux remains stronger on bone/dense HU.
4. **Smoother / less detail vs Pix2Pix?** Existing figures support **smoother** L1+SSIM outputs and less GAN-like grain; high-frequency bone detail remains limited for both.
5. **Primary vs sensitivity?** **Consistent story** (same trade-offs).
6. **Robust vs uncertain:** Robust — air regression and bone MAE direction across n=24/n=21; completion of training; display-only viz fix. Uncertain — clinical meaning; registration-confounded cases; whether small MAE delta is reproducible under bootstrap (not run here); generalization beyond A/C.
7. **Justified next (reporting/eval, not automatically more training):** (a) optional paired bootstrap on existing patient CSVs; (b) paper table freeze with explicit slice vs native footnote; (c) mentor decision on whether air trade-off is acceptable; (d) continue **not** using test for selection. New training is **not** required solely because gains are small.

**Facts vs visuals vs hypotheses:** Numbers above are measured. Smoothing is a visual observation. “SSIM loss yields better structure” remains a **weakly supported hypothesis** at evaluation SSIM scale.

---

## J. Limitations and threats to validity

- Validation **n=24** (sensitivity **n=21**); only Centers **A** and **C**.
- Unresolved visual alignment for **REDACTED_CASE_ID / REDACTED_CASE_ID / REDACTED_CASE_ID**; sensitivity analysis does not fix anatomy.
- Conventional challenge MRI (not dedicated ZTE) as input.
- **No** radiotherapy dose / gamma results in this workflow.
- **No** external independent cohort.
- Bone/non-bone voxel accuracy and SSIM do **not** establish clinical readiness.
- Checkpoint **`git_commit` null**; local git metadata unavailable at train time.
- Earlier project phases may have performed test-set **diagnostic** inspection for other runs; this workflow **did not evaluate the test set**, but the project does **not** claim the test set was never inspected historically.
- No paired CI for L1+SSIM deltas in artifacts.

---

## K. Reproducibility and artifact inventory

| Artifact | Path | Exists |
|----------|------|--------|
| Approved config | `configs/unet_l1_ssim_256_hn_seed42.yaml` | Yes |
| Effective run config | `outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42/config.yaml` | Yes |
| Preflight / review | `outputs/reports/training_readiness_2026-10-15/unet_l1_ssim_pretraining_review/` | Yes |
| Final launch preflight JSON | `…/final_launch_preflight.json` | Yes |
| Training log | `outputs/logs/unet_l1_ssim_train_2026-10-17.log` | Yes |
| Train / val CSVs | `…/train_metrics.csv`, `…/val_metrics.csv` | Yes |
| Best scores / env / repro | `…/best_scores.json`, `environment.json`, `reproducibility.json` | Yes |
| Selected checkpoint | `…/checkpoints/best_mae.pt` (epoch 72) | Yes |
| Other ckpts | `best_psnr.pt`, `best_ssim.pt`, `latest.pt`, periodic `epoch_*.pt` | Yes |
| Native eval summary | `…/reports/native_val_comparison/summary_metrics.json` | Yes |
| Native patient CSVs | `…/patient_metrics_n24.csv`, `…/patient_metrics_sensitivity_n21.csv` | Yes |
| Bone + visuals summary | `…/reports/phase4_bone_and_visuals/bone_and_visual_summary.json` | Yes |
| Qualitative figures (9) | `…/phase4_bone_and_visuals/figures/*.png` | Yes |
| Viz QA | `outputs/reports/visualization_qa_2026-10-17/` | Yes |
| Run completion note | `…/reports/completion_report.md` | Yes |
| **This report** | `outputs/reports/unet_l1_ssim_training_report_2026-10-17.md` | Yes |
| Loss / model source | `src/synthrad_sct/losses/pix2pix_losses.py`, `models/pix2pix.py`, `training/trainer.py` | Yes |
| Tests | `tests/test_ssim_reconstruction_loss.py`, `tests/test_ct_display_windowing.py` | Yes |
| TensorBoard dir | `…/tb/` | Yes |
| Dedicated convergence PNG | under run `figures/` | **Missing** |
| L1+SSIM paired bootstrap JSON | — | **Missing** |
| Git commit in checkpoint | — | **null** |

---

## L. Conclusion and next steps

**Learned:** A generator-only U-Net with `100·L1 + 50·(1−SSIM)` trains stably for 100 epochs and yields a **small** native overall MAE improvement over Pix2Pix with **better bone / dense-bone** metrics and a clear **air MAE penalty**. Evaluation SSIM gains are minor; visuals look smoother but are not proof of anatomical superiority.

**Keep / reject / investigate:** Treat as a **candidate to keep in the comparison set and investigate further in reporting**, not as a production or clinical replacement, and not as a reason to discard Pix2Pix solely on overall MAE. Dense-aux remains preferable if the sole goal is dense-bone MAE (with its own soft-tissue cost).

**Strongest evidence:** Verified native n=24/n=21 tables + matched baseline reproduction + checkpoint/config/hash consistency + completed training logs.

**Before paper prep:** freeze metric definitions (slice vs native); disclose registration sensitivity; state air trade-off; note null `git_commit`; optionally add paired bootstrap from existing CSVs **without** new training.

**Most justified next action:** Reporting/statistics freeze and mentor review of trade-offs — **not** an automatic new training run.

---

## Confirmations

- Primary validation remains **n=24**; sensitivity **n=21** is separate.
- Checkpoint selection used **primary validation MAE only**.
- **Test set was not evaluated** in the U-Net L1+SSIM training/eval workflow documented here.
- No new training or inference was run to produce this report.
