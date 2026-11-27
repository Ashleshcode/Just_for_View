# Dense-Bone-Aware Native-Patch U-Net — Training Report

**Date:** 2026-11-22  
**Workspace:** `<W5>`  
**Branch:** `experiment/native-fov-patch-unet-2026-11-21`  
**Implementation commit (local only; not pushed):** `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b` — `feat: add dense bone auxiliary native patch objective`  
**Parent HEAD before commit:** `d5949474175efd084ef87a50a03f8474a4cbd31d`  
**Protocol A / Protocol B / test-set evaluation:** **not performed** — stop boundary for review

---

## 1. Final status

| Field | Value |
|-------|-------|
| **Status** | **COMPLETED — early stopping** |
| **Run directory** | `outputs/runs/20261122_164949_unet_l1_ssim_native_patch_dense_aux_256_hn_seed42` |
| **Epochs completed** | 0–15 (16 successful epochs) |
| **Stop reason** | Early stopping at epoch 15 (`min_epochs=12`, `patience=8`, `min_delta=0.5` HU) |
| **Max epochs (frozen)** | 40 (not reached) |
| **Resume / failed-run init** | None — fresh directory; original V1 epoch-72 weights-only init |
| **Console** | `outputs/runs/dense_aux_train_console_20261122_164943.log` |

```text
Early stopping at epoch 15
Done. run_dir=.../20261122_164949_unet_l1_ssim_native_patch_dense_aux_256_hn_seed42 best_monitor_mae=53.15867395326495
```

---

## 2. Launch provenance

| Field | Value |
|-------|-------|
| Launch stamp | `20261122_164943` |
| Free disk at launch | **46.40 GB** |
| Git HEAD at launch | `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b` |
| `run_meta.git.dirty` | **true** (expected) |
| Uncommitted at launch (preserved) | `M docs/NATIVE_PATCH_FULL_TRAINING_REPORT.md`; `??` Protocol A report tree; `??` bone-fidelity diagnostics tree |
| Config | `configs/unet_l1_ssim_native_patch_dense_aux_256_hn_seed42.yaml` |
| Resolved config SHA-256 | `dc8547641eee8303bc23ca73aad1eac559684c7476c1536b656538251d82418f` |
| Python | `<W1>\.venv\Scripts\python.exe` |
| `PYTHONPATH` | `<W5>\src` |
| PID (worker) | 34844 |

CLI (no `--resume`):

```text
python -u scripts/train_native_patch.py \
  --config configs/unet_l1_ssim_native_patch_dense_aux_256_hn_seed42.yaml \
  --init-generator <W1>\outputs\runs\20261017_133339_unet_l1_ssim_256_hn_seed42_seed42\checkpoints\best_mae.pt \
  --split <W1>\data\splits\split_seed42.json \
  --index <W1>\data\processed\index.json \
  --manifest <W1>\data\manifests\full_manifest.csv \
  --output outputs\runs
```

Focused pre-commit test suite: **51 passed / 0 failed / 0 skipped**.

---

## 3. Preflight gates (all passed)

| Gate | Result |
|------|--------|
| Worktree | `<W5>` only |
| Branch | `experiment/native-fov-patch-unet-2026-11-21` |
| Implementation commit | `03ce1c8` (9 approved files only) |
| V1 init SHA-256 | `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` (exact match) |
| Init source | Original V1 epoch-72 `best_mae.pt` — **not** native-patch baseline / smoke / failed-run |
| Split | HN; centers A+C (train 64A/46C, val 14A/10C, test 13A/9C); **110 / 24 / 22** |
| Train slices | **8750** (gate verified) |
| Catalogue | **768** patches; **32×24**; SHA `f2d3d08f726ca62d1e2cee60372ebc8ba50c10d0d633357366fd8ab04024f452` |
| Native cache | **Reused** `outputs/native_volume_cache` — 134 patients (110+24); **0 test**; 18.77 GB; in-plane spacing 1.0 mm |
| Split / index / manifest SHA | Match prior baseline run_meta (`d4c7911e…`, `87294a64…`, `2be136fc…`) |
| Config vs baseline flatten | Only `project.name`, `project.description`, `dense_bone_l1.enabled`, `lambda_dense` (→0.015) |
| Disk budget | Free 46.4 GB ≥ draw(~8.55)+ckpt(~6)+15 GB margin |
| Leftover draw stores | None at launch |
| Baseline native-patch run | Untouched (`20261122_104031_…`) |

---

## 4. Dense auxiliary objective (as trained)

\[
L_{\mathrm{total}} = 100\cdot(L1_{\mathrm{valid}} + 0.015\cdot L_{\mathrm{dense}}) + 50\cdot(1-\mathrm{SSIM}_{\mathrm{valid}})
\]

Equivalent: \(L_{\mathrm{native\_baseline}} + 1.5\cdot L_{\mathrm{dense}}\).

- \(M_{\mathrm{dense}} = (\mathrm{GT}_{HU}\ge 500) \cap M_{\mathrm{body}} \cap M_{\mathrm{valid}}\)
- Threshold via frozen `hu_threshold_to_normalized(500)`
- \(L_{\mathrm{dense}}\): A1 global selected-voxel mean; empty → finite 0
- Checkpoint selection: **only** `native_patch_monitor_mae_hu` (bone metrics never select)

---

## 5. Best native-patch monitor (official)

Frozen selection: improve iff `mae < best − (0 if epoch < 12 else 0.5)`.

| Field | Value |
|------:|-------|
| **Best epoch** | **7** |
| **Best monitor MAE (HU)** | **53.15867395326495** |
| **Best monitor SSIM** | **0.9176640475634485** |
| **Checkpoint** | `checkpoints/best_monitor.pt` |
| **SHA-256** | `9fcc88d536e0d5f01671c8ef69cfd3c02808ba3523ce29afaa288a4e0f2f9c07` |
| Checkpoint `epoch` field | 7 |
| Checkpoint `best_scores` | `native_patch_monitor_mae_hu: 53.15867395326495` |
| Checkpoint `git_commit` | `03ce1c8f57d082a3e83ba4c8bf3930c192e8503b` |

**Note:** Epoch 15 recorded a lower raw catalogue MAE (**52.659442**) and higher SSIM (**0.918108**), but the gain vs epoch-7 best was only ≈0.499 HU (&lt; `min_delta` 0.5 HU). Per frozen rules, `best_monitor.pt` was **not** updated; stale counter reached 8 and early stopping fired. Official scientific best remains **epoch 7 / 53.159 HU**.

For reference, the completed **baseline** native-patch run selected epoch 7 at **52.832 HU**. This dense-aux best monitor MAE is **higher** (worse) on the fixed patch catalogue than that baseline. That comparison is **not** Protocol A and does **not** authorize claiming whole-volume improvement or regression without a separately authorized paired Protocol A.

---

## 6. Secondary bone diagnostics at official best (epoch 7)

These are **fixed 768-patch catalogue diagnostics** (`native_patch_bone_diagnostic_*`), patient-equal over 24 validation patients. **Not Protocol A. Not Protocol B. Never used for checkpoint selection.**

| Diagnostic | Value |
|--|--:|
| Bone MAE (GT ≥200 HU) | 325.23 HU |
| Dense-bone MAE (GT ≥500 HU) | 499.77 HU |
| Signed bone error (pred − GT) | −278.66 HU |
| Bone precision / recall @200 | 0.4929 / 0.3859 |
| Predicted bone fraction | 0.0780 |
| Dense pred mean / p25 / p50 / p75 | 308.75 / 160.40 / 288.95 / 444.15 HU |
| % catalogue patches with dense | 89.19% |

Do **not** interpret these patch-catalogue bone numbers as whole-volume Protocol A tissue metrics.

---

## 7. Per-epoch metrics

Paths (append-only, flushed each successful epoch):

- `…/20261122_164949_…/metrics/train_val_epoch.csv`  
  SHA-256 `9441cee393bbd114b26cb5564a78b0912b5d20c7a4cab170aaf42ceb667e27cb` (9529 bytes)
- `…/20261122_164949_…/metrics/train_val_epoch.jsonl`  
  SHA-256 `4e0c3947e309da9091ba42efb8be4879f6430cb551d74ce52e21975a8fb6c4b9` (24516 bytes, 16 lines)

| Ep | train_loss | L1_raw | dense_raw | dense_w (1.5×) | SSIM_raw | monitor MAE | monitor SSIM | bone MAE | dense MAE | signed | prec | rec | pred frac | lr | sec | digest |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--|
| 0 | 13.4076 | 0.03588 | 0.20049 | 0.30074 | 0.19038 | 58.365 | 0.9140 | 340.56 | 523.07 | −299.48 | 0.424 | 0.372 | 0.080 | 1e-4 | 687.9 | `5c8acced4dfcaaab` |
| 1 | 12.6475 | 0.03177 | 0.18104 | 0.27155 | 0.18398 | 59.644 | 0.9139 | 318.02 | 490.01 | −269.49 | 0.434 | 0.411 | 0.086 | 1e-4 | 755.1 | `dac61c4cff71fba0` |
| 2 | 12.4192 | 0.03051 | 0.17280 | 0.25920 | 0.18219 | 55.781 | 0.9163 | 312.79 | 480.43 | −255.15 | 0.443 | 0.424 | 0.091 | 1e-4 | 641.1 | `3ebb5ea84c3f59b7` |
| 3 | 12.2583 | 0.02987 | 0.17040 | 0.25560 | 0.18032 | 53.584 | 0.9176 | 332.49 | 509.05 | −283.07 | 0.472 | 0.374 | 0.076 | 1e-4 | 676.8 | `7784864d47167e52` |
| 4 | 12.1644 | 0.02930 | 0.16654 | 0.24982 | 0.17969 | 53.715 | 0.9174 | 315.69 | 479.83 | −256.77 | 0.472 | 0.409 | 0.083 | 1e-4 | 662.4 | `f1fea93ec07591e1` |
| 5 | 12.0901 | 0.02890 | 0.16610 | 0.24915 | 0.17901 | 53.691 | 0.9177 | 314.90 | 483.37 | −262.11 | 0.476 | 0.410 | 0.083 | 1e-4 | 681.6 | `047711abdadc9d5a` |
| 6 | 12.1252 | 0.02906 | 0.16432 | 0.24648 | 0.17946 | 53.651 | 0.9174 | 312.21 | 472.30 | −257.98 | 0.475 | 0.431 | 0.089 | 1e-4 | 661.8 | `a7ec9d8d8b947cfb` |
| **7** | **11.9963** | **0.02832** | **0.16247** | **0.24370** | **0.17842** | **53.159** | **0.9177** | **325.23** | **499.77** | **−278.66** | **0.493** | **0.386** | **0.078** | 1e-4 | 677.8 | `673d9bf9dc27e066` |
| 8 | 11.9535 | 0.02814 | 0.16029 | 0.24043 | 0.17798 | 54.971 | 0.9168 | 314.68 | 475.52 | −253.42 | 0.481 | 0.418 | 0.086 | 1e-4 | 771.8 | `a736770a8e9a7f7d` |
| 9 | 11.9347 | 0.02797 | 0.15900 | 0.23850 | 0.17798 | 58.798 | 0.9150 | 316.27 | 474.72 | −261.63 | 0.483 | 0.417 | 0.082 | 1e-4 | 741.9 | `18e8c7b51052a58d` |
| 10 | 11.9119 | 0.02788 | 0.15884 | 0.23826 | 0.17771 | 53.615 | 0.9177 | 304.49 | 462.63 | −243.98 | 0.471 | 0.440 | 0.090 | 1e-4 | 737.7 | `7127b858812a3ff0` |
| 11 | 11.8541 | 0.02763 | 0.15684 | 0.23526 | 0.17711 | 54.081 | 0.9166 | 303.84 | 449.03 | −222.51 | 0.467 | 0.453 | 0.095 | 1e-4 | 743.0 | `d8d5da2d6fdb12b1` |
| 12 | 11.7883 | 0.02725 | 0.15695 | 0.23542 | 0.17655 | 54.667 | 0.9167 | 310.11 | 467.52 | −245.51 | 0.481 | 0.422 | 0.087 | 1e-4 | 726.9 | `787fecfa345b153d` |
| 13 | 11.7738 | 0.02721 | 0.15623 | 0.23434 | 0.17637 | 53.303 | 0.9177 | 316.27 | 480.90 | −261.87 | 0.489 | 0.405 | 0.080 | 1e-4 | 716.1 | `bb7ae432e7a71327` |
| 14 | 11.8016 | 0.02733 | 0.15564 | 0.23346 | 0.17671 | 53.771 | 0.9174 | 316.32 | 482.64 | −261.13 | 0.484 | 0.409 | 0.082 | 1e-4 | 720.1 | `9f2450ea3e8caf62` |
| 15 | 11.6749 | 0.02677 | 0.15341 | 0.23012 | 0.17535 | 52.659† | 0.9181 | 317.81 | 482.42 | −268.27 | 0.486 | 0.409 | 0.082 | 1e-4 | 745.7 | `b093cf3978854113` |

† Raw MAE lower than best but did not satisfy `min_delta`; not selected.

Total epoch compute ≈ **3.15 h** (11348 s). LR remained **1e-4** (decay@20 not reached). Same early-stop-before-decay limitation as the baseline native-patch run.

Sampler digests for epochs 0–2 match the baseline native-patch run (`5c8acced…`, `dac61c4c…`, `3ebb5ea8…`), confirming frozen seed/sampler derivation.

Mean `train_n_dense` stayed ~1.9k voxels/batch-item (dense aux active throughout). Catalogue `% patches with dense` constant at **89.19%**.

---

## 8. Checkpoint inventory

| File | Epoch | Bytes | SHA-256 |
|------|------:|------:|---------|
| `best_monitor.pt` | 7 | 652963554 | `9fcc88d536e0d5f01671c8ef69cfd3c02808ba3523ce29afaa288a4e0f2f9c07` |
| `latest.pt` | 15 | 652957522 | `2d4ce88e8656817bca1572a9a97707dc4f5a1871b33c05a1dc81290995be8f6a` |
| `epoch_0004.pt` | 4 | 652963186 | `80093ff4c730b0ac23a143cc3168cccf1637436291a4be3f0c860afe9d91be19` |
| `epoch_0009.pt` | 9 | 652963186 | `5f23c9dbdfceffb69732abf125f5c157eeb47bf34f3fc4f40a878e3d1e0053e5` |
| `epoch_0014.pt` | 14 | 652963186 | `3e898356f371237845a5f50d1348e844e51d9af5ef8bdf2403ada4d4e4a06248` |

Periodic saves followed frozen `save_every=5` (epochs 4, 9, 14). `latest.pt` = epoch 15.

---

## 9. Resources and draw-store lifecycle

| Item | Observation |
|--|--|
| Disk at launch | 46.40 GB free |
| During training | Typically ~35–36 GB free while one live ~8.5 GiB draw store present |
| After completion | **43.36 GB** free |
| Draw stores | Exactly one live store per epoch; **all 16** `draw_store_deleted` events observed (epochs 0–15) |
| Leftover stores at end | **0** |
| GPU | CUDA AMP; ~2.1–2.2 GiB reserved during run |
| Host | Training completed without OOM; LRU capacity 4 throughout |
| stderr | Only deprecated `GradScaler` / `autocast` FutureWarnings — no errors |

---

## 10. Explicit non-claims

- Bone / dense-bone validation metrics above are **patch-catalogue diagnostics**, not Protocol A.
- No paired whole-volume Protocol A was run; **do not claim** that dense-aux improves (or worsens) whole-volume performance versus V1 or versus the native-patch baseline without that evaluation.
- No Protocol B, n=21 sensitivity, or test-set inference.
- No hyperparameter retuning; λ=0.015 frozen.
- No commit after training; no push.

---

## 11. Stop boundary

Authorized work in this task is complete: local implementation commit, preflight, fresh dense-aux scientific training, and this report.

**Await review.** Do not launch Protocol A until separately authorized.
