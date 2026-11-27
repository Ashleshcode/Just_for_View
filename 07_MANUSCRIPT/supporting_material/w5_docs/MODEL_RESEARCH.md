# Model Research & Experiment Tracking

This document serves as the centralized experiment log and research registry for MRI-to-sCT (synthetic CT) synthesis on the SynthRAD2025 Head & Neck cohort.

All **reported model-selection metrics** must strictly adhere to **Protocol A** (native-volume, patient-equal aggregation inside the patient outline mask in Hounsfield Units) as defined in [`docs/METRICS.md`](METRICS.md) and [`src/synthrad_sct/evaluation/tissue_regions.py`](../src/synthrad_sct/evaluation/tissue_regions.py).

Per-tissue CSV tooling: `scripts/analyze_tissue_breakdown.py` defaults to Protocol A bins and **requires a patient mask**. An optional `--tissue-bins exploratory_m100_b300` mode preserves older alternate thresholds for exploration only and must **never** be labelled Protocol A.

---

## 1. Experiment Tracking Master Table

### 1.1 Completed model / comparator experiments (Protocol A where stated)

| Experiment Name | Config Modifications | Global MAE (HU) | Soft Tissue MAE (HU) | Bone MAE (HU) | Clinical Key Takeaways | Status |
|---|---|:---:|:---:|:---:|---|:---:|
| **Pix2Pix Baseline** (`20261009_084905`) | Baseline `configs/pix2pix_256.yaml`: U-Net + PatchGAN-70, \(\lambda_{\text{L1}}=100, \lambda_{\text{GAN}}=1.0\), Adam 2e-4, seed 42. | 130.37 | 90.93 | 305.72 | Establishes historical baseline. Exhibits systematic bone under-density (signed bone error −210.17 HU) and high-frequency GAN boundary artefacts near air-cavity interfaces. | Historical Baseline |
| **Bone-Weighted L1 (w=2)** | `configs/pix2pix_256_hn_bonew2.yaml`: \(w_{\text{bone}}=2.0\) for GT \(\text{HU} \ge 200\), renormalized mean 1.0; early stopping enabled. | 135.00 | 96.28 | 294.15 | Reduced bone MAE vs baseline, but soft-tissue and global MAE worsened. Trade-off unacceptable for clinical target delineation. | Archived (Rejected) |
| **Dense-Aux (\(\lambda=0.015\))** (`20261012_075845`) | Auxiliary loss on dense bone voxels (\(\text{HU} \ge 500\)), weight \(\lambda=0.015\). Checkpoint epoch 68. | 130.97 | 95.61 | 284.46 | Strong dense-bone reconstruction; soft-tissue margins penalized. Bone specialist rather than balanced sCT generator. | Comparator |
| **U-Net L1 + SSIM (V1)** (`20261017_133339`) | `configs/unet_l1_ssim_256_hn_seed42.yaml`: Non-adversarial; \(\mathcal{L} = 100 \cdot \text{L1} + 50 \cdot (1 - \text{SSIM})\); `best_mae.pt` epoch 72. | **129.77** | **89.35** | **289.35** | Bone and soft-tissue gains vs Pix2Pix; air MAE regressed. Preserves anatomical boundaries well; frozen default reference. | **Current Reference (V1)** |
| **2.5D U-Net** (`20261019_084803`) | 3-channel axial MRI (`mri_neighbour_radius=1`), single-slice sCT target; architecture identical to V1. Epoch 51. Incomplete run `20261019_082139` **not** used. | 128.19 | 89.21 | 292.13 | Modest overall MAE vs V1; mixed tissue trade-offs; bootstrap overall MAE CI includes 0. Not promoted. | Research Comparator |
| **A1 dense-bone guidance FT** (`20261020_094624`) | V1 warm-start + nested dense-bone aux L1 (\(\lambda=0.015\), thr 500). Epoch 15. | 129.85 | 90.50 | 288.00 | Dense-bone improved (−7.68 HU; CI excludes 0); soft-tissue worsened (+1.16 HU; CI excludes 0); bone MAE Δ CI includes 0. Mixed; do not replace V1. | Research Comparator |

Sources for 2.5D / A1 soft and bone means: [`docs/team/MODEL_RESULTS.md`](team/MODEL_RESULTS.md) (Protocol A, n=24). Do not invent or estimate figures; if a printout disagrees with that file and the linked native-validation reports, the reports win.

### 1.2 Completed diagnostic / appearance audits (not model promotions)

These audits measure **appearance / sharpness**, not Protocol A model-accuracy improvements. They must not be mixed into §1.1 soft/bone MAE columns or used to change the frozen default.

| Audit | Date | What was tested | Outcome | Status |
|---|---|---|---|---|
| **sCT sharpness audit** | 2026-10-28 | Quantify why V1 sCT looks smoother than CT (gradients / Laplacian / HF) on `REDACTED_CASE_ID`. | Smoothness has a designed 256×256 floor plus generator residual; not primarily bilinear upsample. | Completed (diagnostic) |
| **Stage isolation** | 2026-10-28 | Separate downsample vs generator vs upsample contributions to edge loss. | Generator already much smoother than CT@256; upsample is not the main remaining gap. | Completed (diagnostic) |
| **Unsharp-masking trial** | 2026-10-28 | Appearance-only unsharp mask α=0.10 / 0.20 on frozen V1 sCT (no CT-driven tuning). | Negligible boundary gain; mild halo / HU undershoot at α=0.20. **Do not use for presentation.** | Completed (rejected for presentation) |

Reports live under `outputs/reports/sct_sharpness_audit_2026-10-28/`, `sct_sharpness_stage_isolation_2026-10-28/`, `sct_sharpening_trial_2026-10-28/` (local research workspace).

### 1.3 Proposed / in-progress (not selection evidence until evaluated)

| Experiment | Intent | Status |
|---|---|---|
| *[Template: New Exp]* | Config diff vs V1; Protocol A n=24 + n=21 | Planned / WIP |
| Edge-aware gradient-consistency fine-tune of V1 | Isolated experiment worktree; not frozen; do not treat as default | Experimental / incomplete unless a signed Protocol A report says otherwise |

---

## 2. Standard Evaluation Protocols & Metric Definitions

To ensure scientific rigor and parity across experiments, strictly adhere to the following protocol rules:

### Tissue Partitioning (GT CT Thresholds) — Protocol A

Defined in [`src/synthrad_sct/evaluation/tissue_regions.py`](../src/synthrad_sct/evaluation/tissue_regions.py) inside the patient outline mask:

- **Air / Low Density:** \(\text{GT HU} < -500\)
- **Soft Tissue / Mid-range:** \(-500 \le \text{GT HU} < 200\)
- **Bone / High Density:** \(\text{GT HU} \ge 200\)
- **Dense Bone:** \(\text{GT HU} \ge 500\)

### Evaluation Protocols

- **Protocol A (Reporting / Model Selection):** Native-volume, patient-equal aggregation. Metrics calculated on 3D volumes inside `patient_mask`, computed per-patient, then averaged across cohort (Validation \(n=24\); sensitivity cohort \(n=21\) excluding registration outliers `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, `REDACTED_CASE_ID`).
- **Protocol B (Training Checkpoint Selection only):** Retained 2D slice-equal MAE during `scripts/train.py` (e.g., V1 epoch 72 = 117.93 HU). **Never compare Protocol B directly with Protocol A.**

### Analysis script tissue modes

| `--tissue-bins` | Soft / bone rules | Mask | Label |
|---|---|---|---|
| `protocol_a` (default) | Protocol A (above) | **Required** | `protocol_a` |
| `exploratory_m100_b300` | Soft \([-100,200]\), bone \(>300\); gaps unclassified | Optional | `exploratory_not_protocol_a` |

Do not paste exploratory soft/bone MAE into Protocol A tables. Batch discovery rejects a global `--mask`; each patient directory must supply its own mask for Protocol A.

---

## 3. Deep-Dive Experiment Log Template

For every experiment entered into the tracking table, append an experiment card following this standardized schema:

```markdown
### Experiment: [Experiment Name / Identifier]

- **Date:** YYYY-MM-DD
- **Author:** [Name / Team]
- **Run Directory:** `outputs/runs/<timestamp>_<run_name>/`
- **Config File:** `configs/<config_file>.yaml`
- **Git Commit:** `<hash>`
- **Random Seed:** 42 (primary) / 7 / 21 / 123
- **Status:** [Planned | In Progress | Evaluated | Discarded | Promoted]

#### 1. Hypothesis & Motivation
- **Clinical/Technical Motivation:** What anatomical or dosimetric issue does this address? (e.g., bone under-density, mastoid air cavitation, soft-tissue contrast).
- **Hypothesis:** What quantitative change is expected (e.g., Bone MAE reduction of \(\ge 15\) HU without exceeding \(+2\) HU Soft Tissue MAE)?

#### 2. Exact Config Modifications (Diff vs Reference V1)
| Parameter | Reference (V1) | This Experiment | Rationale |
|---|---|---|---|
| `model.architecture` | `unet_2d` | `...` | ... |
| `loss.terms` | `L1=100, SSIM=50` | `...` | ... |
| `training.lr` | `2e-4` | `...` | ... |

#### 3. Quantitative Results (Validation n=24, Protocol A)
- **Best Checkpoint:** `best_mae.pt` (Epoch `XX`, Protocol B Val MAE: `XX.XX` HU)

| Metric | Reference (V1) | This Experiment | Absolute Δ | 95% CI (Stratified Bootstrap) |
|---|:---:|:---:|:---:|:---:|
| **Global MAE (HU)** | 129.77 | — | — | [—, —] |
| **Soft Tissue MAE (HU)** | 89.35 | — | — | [—, —] |
| **Bone MAE (≥200 HU)** | 289.35 | — | — | [—, —] |
| **Dense Bone MAE (≥500 HU)** | 377.94 | — | — | [—, —] |
| **Air MAE (<-500 HU)** | 175.13 | — | — | [—, —] |
| **PSNR (dB)** | 26.85 | — | — | [—, —] |
| **SSIM** | 0.8899 | — | — | [—, —] |
| **Signed Bone Mean (HU)** | -199.13 | — | — | [—, —] |

#### 4. Qualitative & Spatial Error Analysis
- **Bone vs Air Trade-offs:** Did bone improvements cause hallucinations in sinuses or mastoid air cells?
- **Center Variations:** Did performance diverge between Center A and Center C?
- **Outlier Sensitivity (n=21 check):** How did exclusion of `REDACTED_CASE_ID`, `REDACTED_CASE_ID`, and `REDACTED_CASE_ID` affect conclusions?
- **Artifacts:** Any checkerboard, blur, or boundary drift observed in axial montages?

#### 5. Clinical Key Takeaways
- **Dosimetric Implications:** Does the HU accuracy in bone (electron density mapping for beam attenuation) justify soft-tissue differences?
- **Organ at Risk (OAR) / Target Impact:** Were soft-tissue boundary gradients preserved for organ delineation?
- **Conclusion & Next Steps:** [Go / No-Go decision on promoting this modification].
```

---

## 4. Experiment Workflow & Guardrails

1. **Test Set Protection:** Never tune hyperparameters, loss weights, or stopping conditions on the test set (\(n=22\)). The test set is strictly reserved for one-time reporting of finalized candidates.
2. **Deterministic Seeds:** Default report seed is `42`. Multi-seed validation uses `7, 21, 42, 123`.
3. **Artifact Integrity:** Log git commit hash, configuration file, and model checkpoint path in `outputs/runs/` before logging results.
4. **Clinical Priority:** An experiment cannot be deemed successful solely on global MAE if soft-tissue MAE regresses significantly, as soft-tissue contrast is critical for tumor and OAR segmentation.
5. **Frozen default:** V1 remains the authoritative reference until a separately documented Protocol A candidate is approved.
6. **Appearance ≠ accuracy:** Sharpness / unsharp audits and presentation post-processing do not change the frozen model or Protocol A ranking.
7. **Protocol A vs Protocol B:** Never mix slice-equal training MAE with native-volume reporting metrics when ranking models.
