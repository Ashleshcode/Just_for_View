# Data protocol

1. Place SynthRAD2025 Task1 HN under `data/raw/Task1/HN/` or set `SYNTHRAD_DATASET_ROOT`.
2. `build_manifest.py` — validate geometry, intensities, licensing.
3. `make_split.py` — patient-level 70/15/15, seed 42, stratified by center; reuse existing split file.
4. `preprocess.py` — volume normalize, slice filter, write NPZ + `index.json`.
5. Never commit `data/raw`, `data/processed`, or patient files.
6. Never fit normalization on the test cohort globally; MRI stats are **per-volume**.
