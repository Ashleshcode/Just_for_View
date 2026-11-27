# Environment and reproducibility

**Remediation note:** This public archive does **not** claim full end-to-end reproducibility.  
Checkpoint binaries and raw SynthRAD volumes are excluded. SHA-256 values are integrity references for local artefacts, not downloadable weights.

Generated: 2026-11-27T05:54:40Z

## What an independent researcher must obtain separately

1. SynthRAD2025 Task 1 Head & Neck data under challenge/licensing terms (centres **A/C** only; centre **D** excluded here).
2. Local model checkpoint files if re-running inference (V1 SHA `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` as integrity check when you possess `best_mae.pt`).
3. A Python environment matching the verified versions below as closely as practical.
4. Authorisation for any validation/test protocols that the original project gated behind environment flags.

## Verified environment records (from archived reports/manifests)

### Frozen V1 training (2026-10-17) — verified in training report

Source: `03_EXPERIMENTS/frozen_v1/unet_l1_ssim_training_report_2026-10-17.md`

| Component | Recorded value |
|-----------|----------------|
| Python | 3.11.7 |
| PyTorch / CUDA | 2.6.0+cu124 / 12.4 |
| torchmetrics | 1.9.0 |

### Option B experiments — partially verified

Source: Option B provenance / protocol docs in `03_EXPERIMENTS/_evidence_bundles/bundle_03_option_b/`.

| Item | Recorded value |
|------|----------------|
| Interpreter / auth flags | Validation required `OPTION_B_VALIDATION_EVAL_AUTHORISED` (scoped); training auth unset in one provenance record |
| Full package lockfile | **Not found** in this public archive |

Exact torch/python pins for every Option B training arm were **not** located as a single lockfile in the public package. Treat Option B environment as **same research stack family** as V1/RBF unless a future export adds verified pins.

### RBF / BCR experiments — verified in run manifests

Source: `03_EXPERIMENTS/_evidence_bundles/bundle_04_final_refinement_rbf_bcr/run_manifest__RBF-301.json` (representative; other seed manifests present).

| Component | Recorded value (RBF-301) |
|-----------|---------------------------|
| Python | 3.11.7 |
| PyTorch | 2.6.0+cu124 |
| CUDA | 12.4 |
| Platform | Windows-10-10.0.26300-SP0 |
| GPU (host-specific) | NVIDIA GeForce RTX 4060 Laptop GPU |

Host GPU identity is historical provenance only; reproduction does not require the same laptop GPU.

## Dependency hints from original project packaging (not a lockfile)

The original research `pyproject.toml` (not copied wholesale into early archive packaging) declared `requires-python = ">=3.11,<3.13"` and dependencies including numpy, pandas, PyYAML, OmegaConf, SimpleITK, nibabel, scikit-image, scipy, matplotlib, tensorboard, torchmetrics, tqdm, torch, torchvision, with optional pytest/ruff/black.

**This archive does not ship `requirements.txt` / `environment.yml` lockfiles.**  
A trimmed dependency-range excerpt is provided as `pyproject.toml.excerpt` (not a lockfile). Do not invent pinned versions beyond the verified table rows above.

## Dosimetry / DICOM tooling

- Scanner entry point: `08_SOURCE_CODE/scripts/audit_dicom_inventory.py` (aggregate counts only; no PHI/paths).
- Remediation re-scan of the labelled original-audit roots completed successfully with pydicom (temporary local install, not committed): **0** Part-10 and **0** valid non-Part-10 DICOM datasets. See `06_DOSIMETRY/readiness_audit_20261127_084803/dicom_extension_independent_scan.json`.

## Reproducibility limits (explicit)

- No raw MRI/CT/sCT volumes.
- No checkpoint binaries.
- Validation cohort was reused for model selection → late comparisons are exploratory internal validation.
- Historical test-set analyses exist; test is **not** a pristine untouched holdout for those analyses.
- Dosimetry class **C — NOT READY** (missing RT plans/structures, TPS, CT-ED).
