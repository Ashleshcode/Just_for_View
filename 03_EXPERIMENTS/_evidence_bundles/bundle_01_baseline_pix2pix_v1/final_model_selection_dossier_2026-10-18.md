# Final model-selection dossier

**Date:** 2026-10-18  
**Project:** Interpretable MRI-to-sCT Translation for Head & Neck Radiotherapy  
**Scope:** SynthRAD2025 Task 1 HN, Centers **A** and **C** only  
**Mode:** Existing-evidence analysis only (no training, inference, or test-set selection)  
**Analysis bundle:** `outputs/reports/final_model_selection_analysis_2026-10-18/`

This dossier prepares a mentor-facing decision. It does **not** freeze a method or authorize further training.

---

## Executive summary (mentor-facing)

We compared five already-trained MRI→synthetic-CT methods on the same **24 validation patients**. Numbers below are **patient-average native-volume errors in Hounsfield units (HU)** unless noted. Lower MAE is better for intensity error; higher SSIM is better for structural similarity.

| Method | Overall MAE | Soft MAE | Air MAE | Bone MAE | Dense-bone MAE (≥500 HU) |
|--------|------------:|---------:|--------:|---------:|-------------------------:|
| Pix2Pix baseline | **130.37** | 90.93 | 165.49 | 305.72 | 393.55 |
| Bone-weighted L1 | 135.00 | 96.28 | 175.60 | 294.15 | *(not in native table)* |
| Adaptive tissue | 132.30 | 93.21 | 167.51 | 308.11 | *(not in native table)* |
| Dense-bone aux λ=0.015 | 130.97 | 95.61 | 164.82 | **284.46** | **350.86** |
| **U-Net L1+SSIM (no GAN)** | **129.77** | **89.35** | 175.13 | 289.35 | 377.94 |

**Plain-language takeaways**

1. **U-Net L1+SSIM** is the strongest *overall* intensity candidate among these five (lowest overall and soft-tissue MAE), with clearer bone improvement than the Pix2Pix baseline.  
2. Gains vs baseline are **modest** for overall MAE (~0.6 HU). Patient-level bootstrap **does not** show that overall MAE improvement is distinguishable from noise (95% CI crosses zero). Bone, dense-bone, soft-tissue, RMSE, and SSIM deltas vs baseline **do** exclude zero. Air error **worsens** with a CI entirely above zero.  
3. **Dense-aux** remains the strongest *dense-bone* specialist (~43 HU dense MAE gain vs baseline; CI excludes zero) but **hurts soft tissue** (~+4.7 HU; CI excludes zero) and does not win overall MAE.  
4. Bone-weighted and adaptive methods are **not** competitive overall.  
5. Visual evidence: L1+SSIM often looks smoother than Pix2Pix; neither restores fine cortical detail to reference CT quality. Three Center-C cases have **unresolved registration concerns** (sensitivity n=21).  
6. **Recommendation for review (not an automatic freeze):** Prefer **U-Net L1+SSIM** as the default research candidate for “overall + soft + moderate bone,” with dense-aux kept as the bone-specialist comparator. Do **not** claim clinical readiness or dose agreement.

Historical diagnostic inspection of the internal test set has occurred earlier in the project; this selection **did not** use the test set.

---

## A. Artifact provenance (five methods)

Checkpoint selection rule for all five: **minimum slice-level validation MAE** → `best_mae.pt` (never test; never sensitivity n=21).

| Method | Run | Config | Best epoch | Status | Native / comparison sources |
|--------|-----|--------|------------|--------|-----------------------------|
| Pix2Pix | `outputs/runs/20261009_084905_pix2pix_256_hn_seed42` | `configs/pix2pix_256.yaml` | 70 | completed | Phase-4 paired CSV; bone-weighted & dense reports |
| Bone-weighted | `…/20261010_082006_pix2pix_256_hn_bonew2_seed42` | `configs/pix2pix_256_hn_bonew2.yaml` | 71 | early_stopped | `bone_weighted_validation_comparison/` |
| Adaptive | `…/20261011_074500_…review75…` | `configs/pix2pix_256_hn_adaptive_tissue_review75.yaml` | 61 | early_stopped | `native_val_adaptive/` |
| Dense-aux | `…/20261012_075845_…dense_aux_l015…` | `configs/pix2pix_256_hn_dense_bone_aux_l015.yaml` | 68 | completed | `native_val_dense_aux_l015/` + bone-gap |
| U-Net L1+SSIM | `…/20261017_133339_…unet_l1_ssim…` | `configs/unet_l1_ssim_256_hn_seed42.yaml` | 72 | completed | run `native_val_comparison/` + `phase4_bone_and_visuals/` |

**Slice vs native:** Trainer `val_metrics.csv` MAE (e.g. U-Net 117.93 @72) is **not** interchangeable with native patient-mean MAE (~130 HU). Comparisons in this dossier use **native patient-equal** metrics unless labelled slice-val.

**Missing / partial:** Dense-bone MAE and full mask specificity/accuracy are not in every native CSV; enriched from bone-gap diagnostics where available (documented in `analysis_summary.json`). Bone-weighted/adaptive lack `dense_hu500_mae_hu` in the master native table.

---

## B. Metric definitions

| Metric | Better | Definition (verified pipeline) |
|--------|--------|--------------------------------|
| MAE / RMSE (HU) | ↓ | Absolute / RMS error inside patient mask, patient-mean then cohort-mean |
| SSIM / MS-SSIM | ↑ | Structural similarity on HU volumes (evaluation stack; ≠ training torchmetrics SSIM) |
| Soft / air / bone MAE | ↓ | Tissue regions by HU thresholds on **reference** CT |
| Dense-bone MAE | ↓ | Reference CT **≥ 500 HU** inside mask |
| Signed bone mean | closer to 0 | Mean (pred−ref) on bone; baseline strongly negative (underestimation) |
| Bone precision/recall/Dice | context | Thresholded bone occupancy (~≥200 HU); **not** general reconstruction accuracy |
| Mask specificity / accuracy | context | Bone vs non-bone voxel classification inside mask |

---

## C. Master comparison (native n=24 means)

Source table: `final_model_selection_analysis_2026-10-18/master_comparison_means_n24.csv`

| Model | MAE | RMSE | SSIM | MS-SSIM | Soft | Air | Bone | Dense≥500 | Dice |
|-------|----:|-----:|-----:|--------:|-----:|----:|-----:|----------:|-----:|
| baseline | 130.37 | 244.80 | 0.8888 | 0.9224 | 90.93 | 165.49 | 305.72 | 393.55 | 0.637 |
| bone_weighted | 135.00 | 249.82 | 0.8840 | 0.9198 | 96.28 | 175.60 | 294.15 | — | 0.641† |
| adaptive | 132.30 | 247.33 | 0.8867 | 0.9207 | 93.21 | 167.51 | 308.11 | — | 0.630† |
| dense_aux_l015 | 130.97 | 243.64 | 0.8887 | 0.9239 | 95.61 | 164.82 | **284.46** | **350.86** | 0.649 |
| unet_l1_ssim | **129.77** | **239.46** | **0.8899** | **0.9246** | **89.35** | 175.13 | 289.35 | 377.94 | 0.649 |

† Dice from bone-gap diagnostic CSV (same threshold family), not the phase-4 native enrich path.

**Trade-offs:** U-Net wins overall/soft/SSIM-ish margins and improves bone vs baseline, but **degrades air**. Dense-aux wins bone/dense-bone hardest, **degrades soft**. Bone-weighted improves bone somewhat while worsening overall/soft/air. Adaptive is near-baseline with no clear win.

---

## D. Patient-level uncertainty (bootstrap)

**Method:** Center-stratified patient bootstrap, **10 000** resamples, seed **42**, percentile 95% CI on mean paired delta (candidate − baseline). Statistical unit = **patient**, not voxel/slice.  
**Artifacts:** `…/bootstrap_results.json`

### Baseline vs U-Net L1+SSIM (n=24)

| Metric | Δ | 95% CI | Excludes 0? |
|--------|--:|--------|:-----------:|
| MAE | −0.60 | [−1.83, +0.61] | No |
| RMSE | −5.34 | [−7.37, −3.24] | **Yes** |
| Soft MAE | −1.59 | [−2.55, −0.68] | **Yes** |
| Air MAE | +9.64 | [+6.52, +13.04] | **Yes** (worse) |
| Bone MAE | −16.37 | [−20.65, −12.86] | **Yes** |
| Dense≥500 MAE | −15.61 | [−22.99, −9.51] | **Yes** |
| SSIM | +0.0011 | [+0.0002, +0.0020] | **Yes** |

Sensitivity **n=21** (exclude REDACTED_CASE_ID/066/039): same directions; overall MAE CI still includes 0; bone/air/soft CIs still exclude 0.

### Baseline vs dense-aux (n=24)

| Metric | Δ | 95% CI | Excludes 0? |
|--------|--:|--------|:-----------:|
| MAE | +0.60 | [−0.87, +2.04] | No |
| Soft MAE | +4.67 | [+3.36, +6.19] | **Yes** (worse) |
| Bone MAE | −21.26 | [−26.45, −17.11] | **Yes** |
| Dense≥500 (bone-gap) | −42.69 | [−50.97, −36.40] | **Yes** |

**What CIs establish / do not:** They quantify sampling uncertainty over this 24-patient validation cohort under the stated resampling scheme. They do **not** prove clinical benefit, external generalization, or dose agreement.

---

## E. Convergence and qualitative evidence

**New plots (from existing CSVs only):**  
`final_model_selection_analysis_2026-10-18/figures/convergence_*.png`

All five runs show decreasing train loss / improving or plateauing slice-val MAE without evidence of crash/NaN termination in the saved CSVs. Early-stopped runs (bone-weighted, adaptive) stopped by configured patience, not by this analysis.

**Existing qualitative figures (not regenerated):**

- Soft W/L 400/40 and bone W/L 1500/300 display QA: `visualization_qa_2026-10-17/`
- U-Net vs Pix2Pix panels: run `…/phase4_bone_and_visuals/figures/` (model-independent selection + labelled flagged cases)

**Interpretation:** Soft-tissue windows are usable after the display fix. L1+SSIM often appears smoother / less GAN-grainy. Fine cortical bone remains under-resolved for both. Air-region numerical regression is clearer in metrics than in casual viewing. Flagged registration cases must not be read as pure model failure.

---

## F. Recommendation (pending user freeze decision)

| Role | Candidate |
|------|-----------|
| **Strongest overall research candidate** | **U-Net L1+SSIM** |
| **Strongest bone / dense-bone specialist** | **Dense-aux λ=0.015** |
| Relative ranking (overall MAE) | U-Net ≲ Pix2Pix ≲ dense-aux < adaptive < bone-weighted |

**Are gains substantial?** Overall MAE: **modest / uncertain** (CI includes 0). Bone/dense and soft (U-Net) or bone/dense (dense-aux): **clearer**, with explicit tissue trade-offs.

**Does evidence support freezing?** **Conditionally yes** for paper writing around **U-Net L1+SSIM** as the primary reported method, with dense-aux as the bone-focused ablation—**after** the user explicitly freezes. This task does not freeze.

**One more experiment?** Only if the user prioritizes a *named* gap with a predeclared metric gate, e.g. “reduce air MAE without raising overall MAE above baseline.” Deadline pressure (target 30 Nov 2026) argues against open-ended search. No experiment is authorized here.

**Stopping criteria for further experimentation**

1. No new training without a written hypothesis, primary metric, and non-negotiable soft/air/overall guards.  
2. Do not chase overall MAE improvements smaller than the bootstrap noise scale (~1–2 HU) without a new evaluation design.  
3. Do not use the test set for selection.  
4. Registration for 085/066/039 remains a disclosure, not a silent exclusion from primary n=24.

---

## G. Paper-readiness checklist

| Item | Status |
|------|--------|
| Methods / preprocessing / HU normalization | Largely available in configs + docs |
| Dataset / split (110/24/22, A+C) | Available |
| Model & loss descriptions (incl. L1+SSIM, no D) | Available |
| Metric definitions (slice vs native; tissue; dense≥500) | Available — must be explicit in paper |
| Main comparison table | This dossier + CSVs |
| Uncertainty (bootstrap) | **Done** for U-Net & dense-aux vs baseline |
| Convergence figures | **New** plots generated |
| Qualitative figures | Existing phase-4 / mentor packs |
| Related work / novelty | Still needed |
| Registration uncertainty + sensitivity | Available — must disclose |
| Limitations / reproducibility (`git_commit` null on some ckpts) | Disclose |
| Historical test-set diagnostic inspection disclosure | **Required** — do not claim test was never inspected |
| Dose / clinical endpoints | **Absent** — out of scope for claims |

**Missing for a defensible clinical claim:** dose agreement, external validation, certified registration — correctly **out of scope** for “method selection,” but must appear as limitations.

---

## H. Integrity for this analysis

- No training or inference launched.  
- No test-set evaluation for selection.  
- No deletion/move of research artifacts.  
- New files only under `final_model_selection_analysis_2026-10-18/` and this report path.
