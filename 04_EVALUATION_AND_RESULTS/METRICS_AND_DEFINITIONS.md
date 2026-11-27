# Metrics and definitions

Prefer definitions in code and `07_MANUSCRIPT/supporting_material/w1_docs/METRICS.md`.

Common image-domain metrics in this project:

- Overall MAE / RMSE (HU), SSIM, MS-SSIM, PSNR
- Tissue-region MAE / signed bias: air, soft tissue, bone, dense-bone (HU thresholds per Protocol A / `tissue_regions.py`)
- Overlap metrics on thresholded bone masks: Dice, precision, recall (and related)
- Paired patient-equal aggregation with bootstrap CIs in later pilots/refiners
- False-positive bone fractions / occupancy endpoints in Option B and refiners

**MS-SSIM** is documented as torchmetrics-based and **not** claimed identical to an official challenge evaluator.

**Dose-domain gamma / DVH metrics:** interfaces exist but were **not implemented / not executed** (see dosimetry section).
