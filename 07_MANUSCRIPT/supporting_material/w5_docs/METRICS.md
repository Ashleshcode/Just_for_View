# Metrics

All primary metrics are computed in **HU** after inverse CT normalization, inside the **patient outline mask**, unless explicitly configured otherwise.

| Metric | Definition | Notes |
|--------|------------|-------|
| MAE | mean(\|pred−gt\|) | HU |
| RMSE | sqrt(mean((pred−gt)²)) | HU |
| PSNR | from MSE with data_range = 4095 | HU domain |
| SSIM | skimage structural_similarity | per-slice; patient mean of slices |
| MS-SSIM | torchmetrics MultiScaleSSIM | **real multi-scale**, not SSIM alias |

## Aggregation

1. Compute patient-level metrics  
2. Aggregate patients (equal weight) with mean/median/std/min/max  

Do not let patients with more slices dominate cohort means.

## Challenge alignment

See `src/synthrad_sct/evaluation/challenge_metrics.py`. Official parity is **not** claimed until verified.
