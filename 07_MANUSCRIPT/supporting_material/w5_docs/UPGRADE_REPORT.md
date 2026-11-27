# Upgrade Report — Interpretable MRI-to-sCT Translation

**Date:** 2026-10-07 / 2026-10-08  
**Project:** Interpretable MRI-to-sCT Translation for Head & Neck Radiotherapy  
**Primary scope:** SynthRAD2025 Task 1 HN · Pix2Pix (U-Net + PatchGAN) · 2D axial slices  

This document summarizes the repository audit, what was wrong, what was changed, and what is ready vs blocked. It is intended for sharing with collaborators.

---

## A. Prior state (what we found)

The repository already had a clean-looking research folder layout (`configs/`, `src/synthrad_sct/`, `scripts/`, `tests/`, `docs/`), but most of it was a **stub scaffold**, not a research-grade pipeline.

### Critical issues

| Issue | Detail |
|-------|--------|
| Fake MS-SSIM | `ms_ssim` was silently set equal to `ssim` in `image_metrics.py` |
| Toy generator | U-Net was only ~3 levels, not a Pix2Pix-depth encoder–decoder |
| Incomplete trainer | No proper AMP loop, LR decay wiring, best-checkpoint selection, TensorBoard, or rich resume metadata |
| Wrong center IDs | Center parsed as `patient_id[:3]` → `"1HN"` instead of letter `"A"` / `"C"` / `"D"` from IDs like `REDACTED_CASE_ID` |
| Missing MRI-only path | No inference that produces sCT **without** inventing an error map |
| Thin scripts & tests | Most scripts/tests were ~5–20 lines and did not exercise a real pipeline |
| No real end-to-end | Could not train → checkpoint → reconstruct → evaluate → error map on synthetic data |

### What was already conceptually correct

- Patient-level (not slice-level) split intent  
- CT HU clip `[-1024, 3071]` → `[-1, 1]` with inverse for metrics  
- Volume-level MRI normalization idea  
- NPZ paired slices (not PNG as scientific storage)  
- Explicit distinction that spatial error maps need ground-truth CT  
- Conservative licensing / no auto-download of the multi-GB dataset  
- Package name `synthrad_sct` and overall directory layout  

---

## B. What was changed

The package was upgraded in place (kept `src/synthrad_sct/`; did not rename to a different top-level package).

### Data layer

- Manifest + validation with geometry checks and optional resample-to-CT  
- Correct center extraction from SynthRAD-style patient IDs  
- Licensing filter: default `allowed_centers: ["A", "C"]`, Center D excluded unless explicitly enabled  
- Deterministic patient-level 70/15/15 split (seed 42), center-stratified, no overwrite by default  
- Preprocessing: volume MRI norm, CT normalize, mask-based slice retention, resize, lossless NPZ + index  
- Paired augmentation (same geometric transform on MRI/CT/mask)  

### Models & losses

- Pix2Pix U-Net generator (configurable depth, Tanh, skip connections)  
- Conditional PatchGAN on `[MRI, CT]`  
- Separable GAN + L1 losses (`λ_L1 = 100` by default)  
- Model registry for future CycleGAN / other models  
- InstanceNorm with no norm on 1×1 bottleneck (stable for small batches / 8 GB GPU)  

### Training

- `Pix2PixTrainer`: AMP, Adam, linear LR decay, grad accumulation hook  
- Checkpoints: `latest`, `epoch_XXXX`, `best_mae`, `best_psnr`, `best_ssim`  
- Resume support  
- TensorBoard + CSV metrics  
- Fixed validation sample panels each epoch  
- `--debug` / `configs/debug.yaml` for fast smoke runs  

### Evaluation & interpretability

- Masked HU MAE, RMSE, PSNR, SSIM  
- **Real MS-SSIM** via `torchmetrics` (not an SSIM alias)  
- Patient-level then cohort aggregation  
- Ground-truth spatial error maps: `\|CT_HU − sCT_HU\|`  
- Comparison panels + CT window/level display + film-style export  

### Inference

- MRI-only: MRI → sCT volume (**no** error map)  
- Paired eval path: sCT + GT error volume when CT exists  
- Geometry-preserving MHA export  

### Extension points (intentionally not fully implemented)

- `dosimetry/DoseEvaluator` → `NotImplementedError`  
- `evaluation/gamma.py` → interface only  
- `inference/uncertainty.py` → future confidence ≠ error  
- `models/cyclegan.py` → stub  
- `challenge_metrics.py` → reserved; no false claim of official evaluator parity  

### Tooling & docs

- `pyproject.toml` v0.2.0, CUDA setup script, `requirements.lock.txt`  
- Rewritten `README.md` + `docs/*`  
- Meaningful pytest suite + `scripts/synthetic_e2e.py`  
- CI workflow installs CPU torch and uses `--allow-cpu` for verify  

---

## C. Current architecture (brief)

```text
Paired MRI + CT
      ↓
Patient-level split (seed 42)
      ↓
Preprocess → 2D paired NPZ slices
      ↓
Pix2Pix cGAN (U-Net + PatchGAN)
      ↓
Synthetic CT (sCT)
      ↓
MAE / RMSE / PSNR / SSIM / MS-SSIM  (HU, masked)
      ↓
Ground-truth spatial error heatmap  (only when CT exists)
```

**MRI-only deployment path:** MRI → model → sCT (no claim of GT error availability).

---

## D. Functional status

| Component | Status |
|-----------|--------|
| Environment setup (Python 3.11, CUDA PyTorch) | Ready |
| Config system (YAML + `SYNTHRAD_DATASET_ROOT`) | Ready |
| Dataset inspect / manifest / validate | Ready (needs data on disk) |
| Patient split + leakage checks | Ready + tested |
| Preprocessing + SliceDataset | Ready + tested |
| Pix2Pix models + losses | Ready + tested |
| Training / checkpoint / resume / logging | Ready (verified on synthetic e2e) |
| Volume reconstruction | Ready + tested |
| HU metrics + real MS-SSIM | Ready + tested |
| GT spatial error heatmaps | Ready + tested |
| MRI-only inference | Ready + tested |
| Visualization / film export | Ready |
| Docs / model card / limitations | Ready |
| Unit + synthetic e2e tests | **21 passed**; ruff clean |
| Dosimetry / gamma / uncertainty / CycleGAN / official challenge metrics | Placeholder / future |
| Full training on real SynthRAD HN | **Not run** — dataset absent |

### Verification snapshot (this machine)

- Python 3.11.7  
- PyTorch 2.6.0+cu124  
- CUDA available — RTX 4060 Laptop GPU, 8 GB  
- Synthetic e2e: **PASS** (software integrity only — not a scientific result)  
- Dataset path `data/raw/Task1/HN`: **NOT FOUND**  
- Manifest / split / processed index: **NOT READY** until data is placed  

---

## E. Commands for collaborators

```powershell
# Environment
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
# or activate existing venv:
.\.venv\Scripts\Activate.ps1

# After placing SynthRAD2025 Task1 HN data:
python scripts/inspect_dataset.py
python scripts/build_manifest.py
python scripts/validate_dataset.py
python scripts/make_split.py
python scripts/preprocess.py

# Debug smoke train
python scripts/train.py --config configs/debug.yaml --debug

# Full baseline
python scripts/train.py --config configs/pix2pix_256.yaml

# Evaluate / infer / visualize
python scripts/evaluate.py --config configs/evaluation.yaml --checkpoint <ckpt> --split test
python scripts/infer.py --checkpoint <ckpt> --mr path\to\mr.mha --mask path\to\mask.mha
python scripts/visualize.py --pred-dir outputs/predictions/test\<patient> --mr path\to\mr.mha

# Tests
python -m pytest
python scripts/synthetic_e2e.py
```

Expected data layout:

```text
data/raw/Task1/HN/<patient_id>/{mr.mha, ct.mha, mask.mha}
```

Or set environment variable `SYNTHRAD_DATASET_ROOT`.

---

## F. Remaining blockers / notes

1. **Dataset** — SynthRAD2025 Task 1 HN must be obtained and placed manually (no auto-download).  
2. **Licensing** — Center D excluded by default; enable only if rules allow.  
3. **Git ownership** — On some Windows setups git may report “dubious ownership” for `<W1>`; fix locally with `git config --global --add safe.directory <W1>` if needed.  
4. **Scientific honesty** — Do not call this clinically validated; do not present GT error heatmaps as available for MRI-only patients; do not fabricate dose/gamma results.  
5. **Challenge metrics** — Internal metrics are not claimed identical to the official SynthRAD2025 evaluator until wired/verified in `challenge_metrics.py`.  

---

## G. Definition of done (codebase)

The following coherent pipeline is implemented and verified on **synthetic** data:

**dataset input → patient split → MRI/CT preprocess → paired slices → Pix2Pix train → checkpoint → inference → volume reconstruction → MAE/RMSE/PSNR/SSIM/MS-SSIM → GT spatial error heatmap → visualizations**

plus **MRI-only → sCT** without requiring CT.

Actual research experiments on the real 221-case (or licensing-filtered) HN cohort can start once the dataset is placed and the documented commands are run.
