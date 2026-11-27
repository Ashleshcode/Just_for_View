# Project specification

## Problem

MRI → synthetic CT (sCT) for head-and-neck radiotherapy planning research using paired SynthRAD2025 Task 1 HN data.

## Primary architecture

- **Model:** Pix2Pix conditional GAN  
- **Generator:** U-Net (Tanh output, skip connections)  
- **Discriminator:** conditional PatchGAN on `[MRI, CT]`  
- **Training:** 2D axial paired slices  
- **Ground truth:** paired CT (HU)

## Metrics

- Primary: MAE (HU), RMSE (HU), PSNR, SSIM  
- Benchmark-aligned: MS-SSIM (torchmetrics multi-scale; not claimed identical to official evaluator)  
- Aggregation: patient-level first, then cohort statistics

## Interpretability

Ground-truth-based spatial error heatmaps: `|CT_HU − sCT_HU|` inside the patient mask.  
Requires ground-truth CT. **Not** available at MRI-only deployment time. **Not** an uncertainty map.

## Licensing

Default allowed centers: A, C. Center D excluded unless explicitly enabled.

## Future extensions

- Uncertainty / confidence (MC dropout, ensembles, …)  
- 3D models (`VolumeSample` abstractions already present)  
- CycleGAN registry stub  
- Dosimetry / gamma (`DoseEvaluator`, `GammaAnalyzer` interfaces)  
- Leave-one-center-out generalization protocols
