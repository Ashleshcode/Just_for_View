# Experiment: bone-weighted L1 reconstruction (w_bone = 2)

**Status:** implemented, **not yet trained**.  
**Baseline (unchanged):** `configs/pix2pix_256.yaml` → run `20261009_084905_pix2pix_256_hn_seed42`, `best_mae.pt` @ epoch 70.

**Early stopping (this experiment only):** validation MAE (`val_mae` / `mae_hu`), `min_epochs=50`, `patience=10` validation checks, `min_delta=0.5` HU, `validate_every=2`. Checkpoint selection and early stopping use **validation data only**; the test set must not influence training decisions. Baseline config keeps early stopping disabled. `reuse_generator_forward` remains `false` (baseline Dropout resampling).

## Hypothesis

Native-volume diagnostics showed systematic **bone under-density** in sCT (GT HU ≥ 200), with larger errors at Center C and at air–bone interfaces. Increasing the L1 penalty on bone voxels (while keeping mean weight ≈ 1) should reduce bone MAE without changing the Pix2Pix architecture or the patient split.

## Exact changes (vs baseline)

| Item | Baseline | This experiment |
|------|----------|-----------------|
| Config | `configs/pix2pix_256.yaml` | `configs/pix2pix_256_hn_bonew2.yaml` |
| Architecture | U-Net + PatchGAN-70 | identical |
| λ_GAN / λ_L1 | 1.0 / 100.0 | identical |
| Optimizer / schedule / seed / aug | Adam 2e-4, decay@50, seed 42 | identical |
| Cohort / split | HN A+C, `split_seed42.json` | identical |
| Reconstruction L1 | Unmasked mean `F.l1_loss` over all pixels | Same **full-image** reduction domain; bone weight **2.0** only on in-mask GT HU≥200; base **1.0** elsewhere; weights renormalized to mean 1 over all pixels |
| Bone definition | n/a | GT CT **HU ≥ 200** after inverse of training CT normalization `[-1024, 3071] ↔ [-1, 1]`, **and** patient mask > 0 |
| Validation cadence | every epoch | every **2** epochs |
| Early stopping | disabled (always 100 epochs) | enabled: monitor `val_mae`, mode `min`, floor epoch **50**, patience **10** checks, `min_delta` **0.5** HU |
| `reuse_generator_forward` | false | false (explicit) |

### Loss equations (controlled ablation)

**Baseline / disabled (`enabled: false`):**

\[
\mathcal{L}_{L1} = \frac{1}{N}\sum_{i=1}^{N}\lvert \hat{y}_i - y_i\rvert
\quad\equiv\quad \texttt{F.l1\_loss}
\]

**Bone-weighted (`enabled: true`):**

\[
w_i =
\begin{cases}
2 & \text{if } m_i>0 \land \mathrm{HU}(y_i)\ge 200\\
1 & \text{otherwise}
\end{cases}
\qquad
\tilde{w}_i = \frac{w_i}{\frac{1}{N}\sum_j w_j}
\qquad
\mathcal{L}_{L1} = \frac{1}{N}\sum_{i=1}^{N}\tilde{w}_i\,\lvert \hat{y}_i - y_i\rvert
\]

The patient mask selects **which voxels get the 2× boost**, not which voxels enter the mean. Background pixels keep weight 1 and still contribute, matching the baseline reduction domain.

When `loss.bone_weighted_l1.enabled: false` (default in `configs/base.yaml`), training uses the **original** unmasked L1.

**Note:** An earlier draft reduced L1 over the patient mask only; that would confound bone weighting with a masking change. The implementation above is the intended controlled ablation. A separate masked-unweighted control is **not** required for this experiment.

## Comparison protocol

1. Train with the experiment config (val-only checkpoint selection by `mae_hu`; early stopping also val-only).
2. Evaluate **native-volume** metrics on **validation** with the same protocol as the baseline (`scripts/evaluate.py --split val`).
3. Compare to baseline val MAE **130.37 HU** and tissue-region bone MAE from the center audit.
4. Only after freezing the val-selected checkpoint, run **one** test evaluation for reporting — **never** tune `bone_weight` or stopping policy on test.

### Early-stopping rules (validation checks only)

- A check improves only when validation MAE falls by **≥ 0.5 HU** vs the best recorded value.
- Meaningful improvement resets the unsuccessful-check counter.
- No stop before epoch **50**; after that, stop after **10** consecutive non-improving validation checks, or finish at epoch **100**.
- Epochs skipped by `validate_every` are **not** counted as checks.
- `latest.pt` continues to be written for resume; resume restores best metric and patience counter when present in the checkpoint.

Primary comparison metrics: patient-level MAE / RMSE / PSNR / SSIM / MS-SSIM; bone / soft / air region MAE (HU thresholds as in the audit).

## Intended output directory

Training writes under:

```text
outputs/runs/<YYYYMMDD_HHMMSS>_pix2pix_256_hn_bonew2_seed42/
```

Do **not** overwrite:

```text
outputs/runs/20261009_084905_pix2pix_256_hn_seed42/
```

Suggested prediction outputs (after training):

```text
outputs/predictions/val_bonew2_best_mae/
outputs/predictions/test_bonew2_best_mae/   # reporting only; not for selection
```

## Future training command (do not run until ready)

```powershell
python scripts/train.py --config configs/pix2pix_256_hn_bonew2.yaml
```

## Safeguards

- HN Centers A+C only; split frozen.
- No test-set tuning of `bone_weight` or checkpoint choice.
- Baseline checkpoints and `pix2pix_256.yaml` research results remain the reference.
