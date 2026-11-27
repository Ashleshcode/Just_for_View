# Loss functions

See source modules:

- `src/synthrad_sct/losses/` — Pix2Pix / L1 / SSIM / bone-weighted / dense-aux families
- `src/synthrad_sct/final_refinement/losses.py` — RBF objectives
- `src/synthrad_sct/bone_core_refinement/losses.py` — BCR objectives

Public configs under `02_MODEL_IMPLEMENTATION/configs/` name the active terms per experiment.  
Loss code is copied under `08_SOURCE_CODE/`.
