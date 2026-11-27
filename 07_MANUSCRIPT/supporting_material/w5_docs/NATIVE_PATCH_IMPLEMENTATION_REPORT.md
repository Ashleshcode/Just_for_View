# Native-FOV Patch U-Net — Implementation Report (Phases 1–8)

**Worktree:** `<W5>`
**Branch:** `experiment/native-fov-patch-unet-2026-11-21`
**HEAD (unchanged):** `f757ef904713fd22fb59a5ca27e9f9346e056049`
**Freeze:** `docs/NATIVE_PATCH_IMPLEMENTATION_FREEZE.md`
**Date:** 2026-11-21

**Status:** Implementation + CPU tests + GPU microbench + bounded smoke **complete**.
**Not done (by design):** stage/commit/push; full 40-epoch scientific train; Protocol A evaluation.
**Frozen V1 remains the default model.**

---

## 1. Phase-by-phase summary

| Phase | Result |
|-------|--------|
| **1** Padding + valid L1/SSIM | Reviewed existing modules; added §D.6 geometry helpers; **25** prior tests still pass; V1 SSIM params pinned (TM 1.9.0) |
| **2** Paired patch augmentor | `native_patch_augment.py` — fills −1/−1/0/0; valid tracking; body-frac retries |
| **3** Native volume store | Spacing ±1e-4 fail-closed; memmap cache; LRU capacity default 4 |
| **4** Sampler | **8750 gate verified** on frozen index; 60×80+50×79; seeds; vectorized eligible origins |
| **5** Val catalogue + monitor | 24×32=768; `native_patch_monitor`; `best_monitor.pt` |
| **6** Tiled inference | Halo 128; stride 128; **separable Hann + ε=1e-3**; optional backend on `infer_patient_volume` |
| **7** Training integration | Separate `train_native_patch.py` + configs; V1 `train.py` untouched |
| **8** Tests / GPU / smoke | Full suite green; batch-2 ~1.0 GB; smoke OK |

---

## 2. File inventory

### New
- `src/synthrad_sct/data/patch_padding.py`
- `src/synthrad_sct/data/native_patch_augment.py`
- `src/synthrad_sct/data/native_volume_store.py`
- `src/synthrad_sct/data/patch_sampling.py`
- `src/synthrad_sct/data/native_patch_val_catalogue.py`
- `src/synthrad_sct/data/native_patch_dataset.py`
- `src/synthrad_sct/losses/native_patch_losses.py`
- `src/synthrad_sct/training/native_patch_monitor.py`
- `src/synthrad_sct/inference/tiled_inference.py`
- `scripts/train_native_patch.py`
- `scripts/gpu_microbench_native_patch.py`
- `configs/unet_l1_ssim_native_patch_256_hn_seed42.yaml`
- `configs/unet_l1_ssim_native_patch_smoke.yaml`
- Tests: `test_patch_padding.py`, `test_native_patch_losses.py`, `test_native_patch_augment.py`, `test_native_volume_store.py`, `test_patch_sampling.py`, `test_native_patch_val_catalogue.py`, `test_tiled_inference.py`

### Modified (V1-safe)
- `src/synthrad_sct/inference/volume_inference.py` — optional `inference_backend="tiled_native_patch"`; **default remains `legacy_resize`**

### Unchanged
- `pix2pix_losses.py`, V1 configs, U-Net, frozen design docs, V1 checkpoint

---

## 3–4. Test results

| Suite | Result |
|-------|--------|
| Focused Phase 1–6 | All passed (45 in combined focused run earlier; included in full suite) |
| Full `pytest tests` | **280 passed, 3 skipped** |
| `git diff --check` (tracked) | Clean |

---

## 5. GPU microbenchmark (RTX 4060 Laptop)

| Metric | Value |
|--------|-------|
| Device | NVIDIA GeForce RTX 4060 Laptop GPU |
| Batch 2 + AMP forward/backward | **~0.044 s/step** |
| Peak allocated | **~1.02 GB** |
| Recommendation | **Batch 2 is safe** (well under 6.5–7 GB) |

---

## 6. Bounded smoke test

| Item | Value |
|------|-------|
| Run dir | `outputs/runs/20261121_235849_unet_l1_ssim_native_patch_smoke` |
| Init SHA | `7857967d…0164` (verified) |
| Train | 40 smoke draws, ≤20 batches, 1 epoch |
| Monitor | **768** patches / **24** patients |
| `native_patch_monitor_mae_hu` | **122.94 HU** (finite) |
| SSIM (logged) | ~0.88 |
| Checkpoint | `checkpoints/best_monitor.pt` present |
| Metric labels | `native_patch_monitor`; `not_protocol_a/b: true` |
| Outputs | Under experiment worktree only |

---

## 7. Confirmed training configuration (scientific)

See `configs/unet_l1_ssim_native_patch_256_hn_seed42.yaml`:

- L1=100, SSIM=50, data_range=2.0; GAN/grad off
- Batch 2, AMP, LR `1e-4`, max 40 epochs, decay from 20
- ES: min_epochs 12, patience 8, min_delta 0.5 HU on `native_patch_monitor_mae_hu`
- Draws/epoch 8750; halo/stride 128; Hann blend ε=1e-3

---

## 8. Reproducibility checks

| Check | Status |
|-------|--------|
| Train index 8750 | **Verified** |
| Split 110/24/22 | **Verified** |
| V1 SHA | **Verified** |
| In-plane spacing guard | Implemented fail-closed ±1e-4 |
| Git HEAD for report | `f757ef9` (implementation **uncommitted**) |

---

## 9. Limitations / blockers

1. Implementation is **uncommitted** (per instructions).
2. Full-epoch sampling (8750) + first-time volume cache build is I/O heavy (~minutes).
3. Val catalogue build for 24 patients is one-time expensive (completed for smoke).
4. `train_native_patch.py` uses deprecated `torch.cuda.amp` APIs (warnings only).
5. Scientific 40-epoch run and Protocol A **not** authorized/executed.

---

## 10. Exact command for eventual full training

```powershell
Set-Location <W1>
<W1>\.venv\Scripts\python.exe `
  <W5>\scripts\train_native_patch.py `
  --config <W5>\configs\unet_l1_ssim_native_patch_256_hn_seed42.yaml `
  --init-generator <W1>\outputs\runs\20261017_133339_unet_l1_ssim_256_hn_seed42_seed42\checkpoints\best_mae.pt `
  --split <W1>\data\splits\split_seed42.json `
  --index <W1>\data\processed\index.json `
  --manifest <W1>\data\manifests\full_manifest.csv `
  --output <W5>\outputs\runs
```

Requires: commit of implementation (when authorized), disk for native volume cache, GPU free.

---

## 11. Ready for 40-epoch experiment?

**Yes — engineering-ready**, pending:

1. Explicit authorization to commit and then train.
2. Confirmation of disk budget for `outputs/native_volume_cache` (110 patients).
3. Separate later authorization for Protocol A vs frozen V1.

No silent design changes were made. Frozen V1 remains default.

---

## 12. Git snapshot (end of Phase 8)

```
branch: experiment/native-fov-patch-unet-2026-11-21
HEAD:   f757ef904713fd22fb59a5ca27e9f9346e056049
ahead:  1 (design commit only)

Modified:
  src/synthrad_sct/inference/volume_inference.py

Untracked: (implementation modules, configs, scripts, tests, this report)
```

**Not staged / not committed / not pushed.**

---

## 13. Addendum — epoch draw-store rotation (2026-11-22)

After the host-RAM sampler repair, a full run still exhausted disk by retaining every
`epoch_XXXX_draws.npy` (~8.55 GiB × N). A Windows-safe lifecycle now:

- Allows at most one live draw store per active run directory
- Deletes the store only after train + val + checkpoints + durable metrics succeed
- Retains the store on interruption; blocks the next epoch if any leftover remains
- Appends `metrics/train_val_epoch.csv` (+ JSONL) once per completed epoch

See `docs/NATIVE_PATCH_FULL_TRAINING_REPORT.md` and
`src/synthrad_sct/training/epoch_draw_store_lifecycle.py`. Frozen sampling/science
unchanged. Expected peak footprint with rotation ≈ cache (~19 GB) + one store (~9 GB)
+ checkpoints (≲6 GB).
