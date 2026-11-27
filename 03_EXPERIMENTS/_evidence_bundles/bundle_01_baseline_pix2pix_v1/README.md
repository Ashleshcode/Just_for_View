# Interpretable MRI-to-sCT (SynthRAD2025 Task 1, Head & Neck)

Research prototype for paired MRI → synthetic CT (sCT) on **SynthRAD2025 Task 1 Head & Neck**, using **Centers A and C only**. The goal is image-domain reconstruction quality that can be inspected, compared, and written up — not a clinical planning system.

**Research question.** Can a frozen, non-adversarial 2D U-Net trained with L1 + SSIM produce more accurate and more interpretable head-and-neck sCT than the earlier Pix2Pix baseline and tissue-weighted variants, without claiming dose agreement or clinical validity?

## Scope (strict)

| In scope | Out of scope |
|----------|----------------|
| SynthRAD2025 **Task 1** | Task 2 (CBCT→CT) |
| **Head & Neck (HN)** | Thorax, abdomen, other anatomies |
| Centers **A** and **C** | **Center D** (restricted license) and any other center |
| Internal seed-42 split (train 110 / val 24 / test 22) | Official challenge test-set leaderboard use |
| Image-domain HU metrics inside the patient mask | Clinical planning, dose, gamma (stubs only) |

Center D, other anatomies, and challenge-expired Center D copies must not be added to this repository or to default configs.

Raw data, checkpoints, and generated patient images stay **outside Git**. Obtain the dataset through official SynthRAD channels and keep it local. See [docs/team/START_HERE.md](docs/team/START_HERE.md).

## Pipeline (concise)

1. Place Task 1 HN volumes locally (`mr.mha`, `ct.mha`, `mask.mha` per patient).
2. Build a manifest and freeze the patient-level seed-42 split (Centers A+C).
3. Preprocess to masked, normalized axial slices (NPZ; not committed).
4. Train 2D (or 2.5D) models; select `best_mae.pt` by **validation** slice MAE only.
5. Compare candidates with **native-volume, patient-equal** validation metrics.
6. MRI-only inference writes an sCT volume from MRI + mask. Reference CT is optional and is **not** an inference input.

Arrays follow SimpleITK `[z, y, x]`. Metrics are computed in HU inside the patient outline mask. Slice-equal training MAE and native-volume patient-equal MAE are **different protocols** — do not mix them.

## Current model status

| Role | Model | Status |
|------|--------|--------|
| **Default reference** | Frozen single-slice L1+SSIM U-Net **V1** | Trained and evaluated; keep as default |
| Research comparator | 2.5D 3-channel MRI U-Net (same loss) | Completed; mixed vs V1; **not** the new default |
| Research comparator | **A1** dense-bone-guidance fine-tune of V1 | Completed; mixed vs V1; **not** the new default |
| Earlier family | Pix2Pix, bone-weighted L1, adaptive tissue, dense-aux λ=0.015 | Completed; documented; none replaces V1 |

**Principal limitation.** Residual bone error remains large (native-volume V1 bone MAE ≈ 289 HU). MRI–CT registration is **not certified** for three Center C validation cases. Air vs bone trade-offs appear across methods. **None of the results establishes clinical validity or dose accuracy.**

Further model-selection decisions use **validation only**. The internal test set has been explored diagnostically in earlier project work and must not be used to pick a winner.

## Environment

**Python:** `>=3.11,<3.13` (`pyproject.toml`). Windows setup script expects **Python 3.11**.

CPU-only contributors (viewer / application / mock inference) do **not** need a GPU, CUDA, checkpoints, or the dataset:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts\verify_environment.py --allow-cpu
.\.venv\Scripts\python.exe -m pytest -q
```

GPU training setup (project-lead machine; **do not start training** unless explicitly authorized): `scripts/setup_windows.ps1`. That script installs CUDA PyTorch (cu124) and fails verification if CUDA is missing unless you pass `--allow-cpu` to `verify_environment.py`.

CI (`.github/workflows/tests.yml`) uses the CPU wheel path above.

## Team documentation

| Document | Purpose |
|----------|---------|
| [docs/team/START_HERE.md](docs/team/START_HERE.md) | Clone, setup, folder map, first tasks |
| [docs/team/PROJECT_STATUS.md](docs/team/PROJECT_STATUS.md) | What exists, what is open, what is not proven |
| [docs/team/MODEL_RESULTS.md](docs/team/MODEL_RESULTS.md) | Verified native-volume comparisons vs V1 |
| [docs/team/ARTIFACTS_INDEX.md](docs/team/ARTIFACTS_INDEX.md) | Configs, reports, metrics, checkpoint metadata |
| [docs/team/CONTRIBUTING.md](docs/team/CONTRIBUTING.md) | Branch / PR / freeze rules |
| [docs/team/INTERFACE_CONTRACT.md](docs/team/INTERFACE_CONTRACT.md) | Viewer ↔ app ↔ inference boundary |

Related project docs: [docs/MODEL_CARD.md](docs/MODEL_CARD.md), [docs/DATASET_PROVENANCE.md](docs/DATASET_PROVENANCE.md), [docs/LIMITATIONS.md](docs/LIMITATIONS.md), [docs/project_storage_policy.md](docs/project_storage_policy.md), [docs/METRICS.md](docs/METRICS.md), [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md).

## License

Code: MIT (`LICENSE`). **Dataset licensing is separate** (Centers A/C: CC-BY-NC 4.0 per SynthRAD2025; Center D is excluded here).
