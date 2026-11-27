# Contributing

Lightweight workflow for four-person development. The project lead owns training GPU, frozen weights, and experiment authorization.

## Branches and pull requests

- One branch per contributor or feature, for example `viewer/slice-nav`, `app/session-load`, `adapter/mock-backend`.
- Do **not** commit directly to `main`.
- Open a pull request into the integration branch (**`main`**, unless the lead names another branch).
- This onboarding work used `docs/collaboration-onboarding` — review that PR; do not merge it yourself unless you are the lead.
- Keep branches short-lived. Rebase/merge from `main` when asked; do not force-push `main`.

## Commits

- Small, focused commits (one concern each: viewer windowing, mock fixture schema, docs fix).
- Messages should say **why**. Example: “Add mock InferenceBackend so the viewer runs without checkpoints.”
- Do not bundle unrelated refactors with feature work.

## Before you open a PR

1. `python -m pytest -q` (CPU). Fix failures you introduced. Do not retune frozen experiment YAML to silence a test.
2. Update the docs that your change affects (`INTERFACE_CONTRACT.md`, `START_HERE.md`, or a short note in the PR).
3. Explain **every new dependency**: why it is needed, license, and the exact install command (CPU-friendly if the feature is UI).
4. Describe how to run the change without GPU and without patient data.

## Frozen research artifacts

Do **not** change without written approval from the project lead:

- Frozen V1 config, checkpoint contents, and SHA
- Existing metric tables, bootstrap JSON, and native-volume reports
- Split definitions (`data/splits/…`)
- Dataset files, Center membership, or anatomy scope
- Model architectures, losses, or training-loop behaviour “to get a better number”

If you need a code fix in training/eval, isolate it, add a test, and wait for review. Do not silently rewrite history of `outputs/reports/`.

## Training and evaluation

- **No new model training** unless the project lead explicitly authorizes a named config and stop rule.
- No extra inference, native-volume eval, or test-set scoring “while you are here.”
- Do not start `scripts/train.py`, bulk `scripts/evaluate.py`, or GPU jobs from a contributor machine unless authorized.
- Further model-selection decisions stay on **validation**. The internal test set is not a tuning knob.

## What never goes in Git

Already gitignored; do not force-add:

- Raw / processed patient data (`SynthRAD2025/`, `data/raw`, `data/processed`, `*.mha`, `*.nii*`, `*.dcm`)
- Checkpoints and weights (`*.pt`, `*.pth`, `*.ckpt`)
- Prediction caches, generated patient images, TensorBoard events
- Virtualenvs (`.venv/`), secrets (`.env`, `configs/local.yaml`)
- Large binary dumps and run directories under `outputs/runs/`

Compact markdown/csv/json **research summaries** under `outputs/reports/` may be tracked. PNG montages, NPZ caches, and `prediction_cache/` stay local.

## Scope lock

SynthRAD2025 Task 1, Head & Neck, Centers **A** and **C** only. Never introduce Center D or other anatomies in default paths, fixtures labelled as challenge data, or docs that imply they are in-scope.

## Interface work

Viewer, application, and adapter must follow [INTERFACE_CONTRACT.md](INTERFACE_CONTRACT.md). Production inference inputs are **MRI + mask only**. Mock fixtures are required so UI work does not depend on the lead GPU.

## Review bar

- Tests + docs for behaviour you add
- No unexplained new dependencies
- No frozen-result edits
- No data/weight leaks in the diff
