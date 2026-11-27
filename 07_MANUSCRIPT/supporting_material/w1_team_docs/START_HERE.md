# Start here (contributors)

This file is enough to begin without a meeting. You do **not** need the training GPU, model checkpoints, or patient data to start the viewer, application, or mock inference adapter.

Repository: `https://github.com/Ashleshcode/3rd_sem_EL.git`

## 1. Clone

```powershell
git clone https://github.com/Ashleshcode/3rd_sem_EL.git
cd 3rd_sem_EL
git checkout docs/collaboration-onboarding
```

If that branch is not on the remote yet, use `main` and ask the project lead for the onboarding branch.

**GitHub `main` can lag the project-lead working tree.** Completed V1 / 2.5D / A1 *results* are documented in `docs/team/` and in tracked reports under `outputs/reports/`. Full `.pt` weights, the SynthRAD extract, and some local library changes are **not** in Git. Do not assume a clone can run training or real inference.

## 2. Windows setup (CPU — supported for UI work)

Verified from `pyproject.toml` (`requires-python = ">=3.11,<3.13"`), `.github/workflows/tests.yml`, and `scripts/setup_windows.ps1` (3.11).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts\verify_environment.py --allow-cpu
```

- Do **not** run `scripts/setup_windows.ps1` unless you have NVIDIA CUDA and intend to use the GPU path. That script installs cu124 wheels and treats missing CUDA as failure.
- `requirements.lock.txt` records a CUDA-enabled lead-machine freeze (`torch 2.6.0+cu124`) and is not required for CPU onboarding.
- Python 3.13 is outside the declared range.

## 3. Lightweight tests

From the project root, with the venv active:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

CI also runs `ruff check src scripts tests`. Tests use synthetic arrays. They are **not** scientific results and do not need the dataset.

Do not retune frozen experiment YAML to silence a test. `configs/pix2pix_256_hn_adaptive_tissue_review75.yaml` is supposed to use **full** validation (`mode: full`); the parent fast config remains `configs/pix2pix_256_hn_adaptive_tissue_fast.yaml`.

Optional synthetic smoke (not a research run): `python scripts/synthetic_e2e.py` — only if that script exists in your checkout.

## 4. Folder map

| Path | What it is |
|------|------------|
| `README.md` | Project entry point |
| `docs/team/` | This onboarding set |
| `docs/` | Protocols, limitations, provenance, storage policy |
| `configs/` | Experiment YAML. Copy `configs/local.yaml.example` → `configs/local.yaml` (gitignored) for a local dataset root |
| `src/synthrad_sct/` | Library (data, models, training, evaluation, inference) |
| `scripts/` | CLI: setup, verify, train, infer, evaluate (do not launch train/eval unless authorized) |
| `tests/` | CPU unit tests |
| `outputs/reports/` | Compact tracked reports + local-only caches/figures |
| `outputs/runs/` | **Local-only** run directories and checkpoints |
| `data/` | Placeholders only in Git. Splits/processed data are gitignored |
| `SynthRAD2025/` | **Local-only** official extract; never commit |

## 5. Dataset, docs, and license (data stays out of Git)

Contributors who need real volumes must obtain them through **permitted SynthRAD2025 channels**. Do not copy patient files into this repo, into PRs, or into chat.

| Resource | URL |
|----------|-----|
| Challenge site | https://synthrad2025.grand-challenge.org/ |
| Data page (access, licenses, Center D warning) | https://synthrad2025.grand-challenge.org/data/ |
| Rules | https://synthrad2025.grand-challenge.org/rules |
| Dataset collection (Zenodo) | https://doi.org/10.5281/zenodo.14918089 |
| Training subset (Zenodo) | https://doi.org/10.5281/zenodo.14918213 |
| Dataset paper | https://doi.org/10.1002/mp.17981 |
| CC-BY-NC 4.0 (Centers A, B, C, E) | https://creativecommons.org/licenses/by-nc/4.0/ |

This project uses **Task 1 HN, Centers A and C only**. Center D is challenge-restricted and **excluded**. Local layout expected by provenance docs:

`SynthRAD2025/synthRAD2025_Task1_Train/Task1/HN/<patient_id>/{mr,ct,mask}.mha`

Or set `SYNTHRAD_DATASET_ROOT` / `configs/local.yaml`. Project-relative details: `docs/DATASET_PROVENANCE.md`, `docs/DATA_PROTOCOL.md`.

## 6. Three contributor workstreams

Work independently. Do not wait on checkpoints. Real GPU inference stays on the project-lead machine.

| Workstream | First deliverable |
|------------|-------------------|
| **1. Imaging viewer** | Load **mock** MRI + sCT (and optional labelled reference CT), axial slice slider, soft/bone display windows. No training. |
| **2. Application / session** | Identify patient/session + model version; wire file paths; keep optional CT clearly separate from MRI-only inference. |
| **3. Inference adapter** | Implement the [INTERFACE_CONTRACT.md](INTERFACE_CONTRACT.md) with a **mock backend** and fixtures so the UI runs without weights. |

Shared rules: MRI + mask are the production inputs. Reference CT is overlay/evaluation only. Dense-bone labels and other CT-derived guidance must **not** appear on the production inference path.

## 7. CPU-friendly first tasks (no training, no GPU)

- Read [PROJECT_STATUS.md](PROJECT_STATUS.md) and [MODEL_RESULTS.md](MODEL_RESULTS.md); do not re-run experiments.
- Build viewer windowing using `src/synthrad_sct/constants.py` (`DEFAULT_CT_WINDOW_*` = W/L 400/40; `BONE_CT_WINDOW_*` = 1500/300) and `src/synthrad_sct/evaluation/visualization.py`.
- Add **synthetic** (non-patient) fixtures for the interface contract; never commit `.mha` from SynthRAD.
- Validate geometry helpers in `src/synthrad_sct/data/mha_io.py` (`spacing`, `origin`, `direction`, `size`).
- Unit-test missing-file and shape-mismatch reporting without calling `scripts/train.py`.
- Expand UI copy so “reference CT” cannot be confused with an inference input.
- Keep new dependencies documented (see [CONTRIBUTING.md](CONTRIBUTING.md)).

Do **not**: start `scripts/train.py`, bulk `evaluate.py`, or any new experiment; modify frozen configs/metrics/splits; add Center D or other anatomies; commit datasets, `*.pt`, prediction caches, secrets, or `.venv`.

## 8. Next reading

1. [PROJECT_STATUS.md](PROJECT_STATUS.md)
2. [MODEL_RESULTS.md](MODEL_RESULTS.md)
3. [ARTIFACTS_INDEX.md](ARTIFACTS_INDEX.md)
4. [INTERFACE_CONTRACT.md](INTERFACE_CONTRACT.md)
5. [CONTRIBUTING.md](CONTRIBUTING.md)
