# Experiment protocol

1. Freeze split file after creation.  
2. Tune only on train/val. Never tune on test.  
3. Log config, environment, git hash, manifest/split hashes per run under `outputs/runs/`.  
4. Select checkpoints by validation MAE (also keep best PSNR/SSIM).  
5. Report patient-level test metrics + spatial error analysis.  
6. Label synthetic smoke tests clearly — never as scientific results.  
7. Multi-seed runs: 7, 21, 42, 123 (primary report seed = 42).

## Controlled variants

- **Baseline Pix2Pix 256:** `configs/pix2pix_256.yaml` (bone-weighted L1 **off**).
- **Bone-weighted L1 (w=2) experiment:** `configs/pix2pix_256_hn_bonew2.yaml` — see `docs/EXPERIMENT_BONE_WEIGHTED_L1.md`.  
  Do not overwrite the baseline run directory; compare on validation first.
