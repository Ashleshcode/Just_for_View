# Training performance optimization (RTX 4060 8 GB)

This document describes **optional execution settings** for Pix2Pix HN training.
They do not change the HN A+C cohort, patient split, architecture, or the
bone-weighted L1 **formula**. Some flags can change stochasticity or D/G
gradient coupling; those are labeled below.

## Reference baseline

- Run: `outputs/runs/20261009_084905_pix2pix_256_hn_seed42` (~8 h / 100 epochs)
- Config: `configs/pix2pix_256.yaml`
- Bone-weighted scientific config: `configs/pix2pix_256_hn_bonew2.yaml`
- Optimized bone-weighted launch config: `configs/pix2pix_256_hn_bonew2_fast.yaml`
- Screening (short): `configs/pix2pix_256_hn_screening.yaml`

## Flag inventory (`performance:` / `validation:` / `training:`)

| Flag | Type | Effect |
|------|------|--------|
| `training.num_workers` / `persistent_workers` / `prefetch_factor` | Execution | DataLoader throughput |
| `performance.cudnn_benchmark` | Execution | cuDNN autotune (already True via `set_seed` when not deterministic) |
| `performance.allow_tf32` | Numeric (mild) | TF32 for FP32 matmul/conv |
| `performance.channels_last` | Execution / mild numeric | NHWC convolution path |
| `performance.reuse_generator_forward` | Stochastic | One G forward/step (shared Dropout sample) |
| `performance.freeze_discriminator_for_generator` | Methodological | Block D grads during G adversarial term |
| `performance.fused_adam` | Execution / mild numeric | CUDA fused Adam if available |
| `performance.torch_compile` | Execution / numeric | Optional `torch.compile` on G/D |
| `validation.mode: fast` | Checkpoint metrics | GPU MAE/RMSE/PSNR only during training |
| `validation.skip_ms_ssim` | Checkpoint metrics | Skip MS-SSIM in full val path |
| `training.validate_every` | Checkpoint selection cadence | Fewer val epochs → coarser best_mae search |

## Recommended controlled experiment launch

Scientific bone-weighted run (early stopping on val MAE; `reuse_generator_forward: false`):

```powershell
python scripts/train.py --config configs/pix2pix_256_hn_bonew2.yaml
```

Faster execution overlay (inherits early stopping; also keeps `reuse_generator_forward: false`
so Dropout resampling matches the scientific config):

```powershell
python scripts/train.py --config configs/pix2pix_256_hn_bonew2_fast.yaml
```

## Screening

```powershell
python scripts/train.py --config configs/pix2pix_256_hn_screening.yaml
```

Screening is **not** equivalent to a 100-epoch research run. Promote candidates
using **validation** MAE only; never tune on the internal test set.

## Benchmark

```powershell
python scripts/benchmark_training_performance.py --config configs/pix2pix_256_hn_bonew2.yaml --warmup 8 --steps 60
```

Results: `outputs/reports/performance_optimization/benchmark_results.json` (local).
