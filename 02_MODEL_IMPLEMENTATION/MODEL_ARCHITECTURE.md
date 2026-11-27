# Model architecture notes

## Frozen V1 (selected reference)

- Full-FOV 2D U-Net, MRI→CT HU, Tanh-scaled output decoded to HU.
- Loss: L1 + SSIM (see configs `unet_l1_ssim_256_hn_seed42.yaml`).
- Checkpoint identity: SHA-256 `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` (weights not published).

## Pix2Pix baseline

- Conditional GAN (U-Net generator + PatchGAN discriminator).
- Historical HN baseline before V1 selection.

## Native-patch U-Net

- Native-resolution patch training / tiled inference path in W5.
- Dense-bone auxiliary variants exist in configs and losses.

## Option B occupancy/intensity pilot

- Arms M0-101, M0-202, A-101, B-101, C-101 (configs under `occupancy_intensity_pilot/`).
- **C-101 was never launched** (evidence in Option B reports).

## Residual refiner (RBF)

- Frozen V1 + gated residual heads; seeds 301–303; **NOT_ACCEPTED**.

## Bone-core refinement (BCR)

- Conservative core-gated refinement; seeds 401–405 (+ OOF calibration); **NOT_ACCEPTED**.

Implementation lives under `08_SOURCE_CODE/src/synthrad_sct/`.
