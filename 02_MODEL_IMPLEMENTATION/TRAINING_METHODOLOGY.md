# Training methodology (summary)

- Primary split seed: 42.
- V1 trained as generator-focused L1+SSIM U-Net on full-FOV 256 slices.
- Later pilots often used short schedules (e.g. 12 epochs for Option B arms and refiners) under predeclared screens.
- Checkpoint selection commonly `best_mae` unless a report specifies epoch-fixed primary.
- Do not assume identical preprocess between full-FOV V1 and native-patch arms without reading the matching config/report pair.
