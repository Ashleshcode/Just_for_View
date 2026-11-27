# Preprocessing methodology (summary)

From project documentation and implementation (`08_SOURCE_CODE/src/synthrad_sct/data/`):

- Patient-level manifests and seed-42 splits; no test-fitting of global MRI normalisation.
- MRI intensity normalisation is **per-volume**.
- V1 path: axial slices resized to 256×256 full-FOV for training; evaluation reports include native-resolution comparisons where specified.
- Native-patch path: patches sampled in native resolution with documented padding/sampling utilities.
- Geometry metadata (spacing/origin/direction) carried via SimpleITK/MHA in the research pipeline.

Exact YAML hyperparameters are in `02_MODEL_IMPLEMENTATION/configs/`.
