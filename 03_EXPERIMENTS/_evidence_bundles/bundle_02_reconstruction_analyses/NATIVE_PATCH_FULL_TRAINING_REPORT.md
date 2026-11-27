# Native-FOV Patch U-Net — Full Scientific Training Report

**Updated:** 2026-11-22 (fresh full scientific run completed — early stopping)  
**Workspace:** `<W5>`  
**Branch:** `experiment/native-fov-patch-unet-2026-11-21`  
**HEAD:** `d5949474175efd084ef87a50a03f8474a4cbd31d` — `fix: rotate native patch epoch draw stores`  
**Working tree at launch / end:** clean (no uncommitted changes)  
**Protocol A / Protocol B / test-set evaluation:** **not performed** — stop boundary for review

---

## 1. Final status

| Field | Value |
|-------|-------|
| **Status** | **COMPLETED — early stopping** |
| **Run directory** | `outputs/runs/20261122_104031_unet_l1_ssim_native_patch_256_hn_seed42` |
| **Epochs completed** | 0–15 (16 successful epochs) |
| **Stop reason** | Early stopping at epoch 15 (`min_epochs=12`, `patience=8`, `min_delta=0.5` HU) |
| **Max epochs (frozen)** | 40 (not reached) |
| **Resume / failed-run init** | None — fresh directory; V1 weights-only init |

Console:

```text
Early stopping at epoch 15
Done. run_dir=.../20261122_104031_unet_l1_ssim_native_patch_256_hn_seed42 best_monitor_mae=52.83246526742975
```

---

## 2. Preflight gates (all passed before launch)

| Gate | Result |
|------|--------|
| Worktree | `<W5>` only |
| Branch / commit | `experiment/native-fov-patch-unet-2026-11-21` @ `d594947…` |
| Four experiment commits present | `f757ef9`, `c6444ee`, `4c7df17`, `d594947` |
| Clean tree / no push / no other-worktree edits | Yes |
| V1 init checkpoint SHA-256 | `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` |
| Init source | Original V1 epoch-72 `best_mae.pt` (weights only) — **not** failed native-patch epoch-3 |
| Split | HN; centers A+C; train 110 / val 24 / test 22 |
| Draws / catalogue | 8,750 train draws/epoch; 768 val patches (32×24) |
| Native cache | Rebuilt; **110 train + 24 val**; **0 test**; 18.77 GB |
| Disk before cache | ≳ 50 GB free required — passed |
| Failed run preserved | `20261122_085816_…` `best_monitor.pt` SHA `ce350129…97345` untouched |
| Config | Batch 2, AMP on, L1+SSIM, LR 1e-4, ES frozen, no `--resume` |

`run_meta.json` records the same git commit, V1 SHA, split/index/manifest/catalogue digests, `draws_per_epoch=8750`, `draw_store_rotation=delete_after_successful_epoch`, and `not_protocol_a/b=true`.

---

## 3. Best native-patch monitor (official)

Frozen selection: improve iff `mae < best − (0 if epoch < 12 else 0.5)`.

| Field | Value |
|------:|-------|
| **Best epoch** | **7** |
| **Best monitor MAE (HU)** | **52.83246526742975** |
| **Best monitor SSIM** | **0.9179777171617994** |
| **Checkpoint** | `checkpoints/best_monitor.pt` |
| **SHA-256** | `65dd34a435c080add7a740953ecb761083bf8acc7f1942e6ee11a03835d302e2` |
| Checkpoint `epoch` field | 7 |
| Checkpoint `best_scores` | `native_patch_monitor_mae_hu: 52.83246526742975` |

**Note:** Epoch 15 recorded a lower raw catalogue MAE (**52.721001**) and higher SSIM (**0.918047**), but the gain vs epoch-7 best was only ~0.111 HU (&lt; `min_delta` 0.5 HU). Per frozen rules, `best_monitor.pt` was **not** updated; stale counter reached 8 and early stopping fired. Official scientific best remains **epoch 7 / 52.832 HU**.

---

## 4. Per-epoch metrics

Paths (append-only, flushed each successful epoch):

- `…/20261122_104031_…/metrics/train_val_epoch.csv`  
  SHA-256 `4f7cc7abe6476bc27eeb3e0fcf91900b53f1952acfeca2aa34d6864a38539c40` (6123 bytes)
- `…/20261122_104031_…/metrics/train_val_epoch.jsonl`  
  SHA-256 `194c33b84add7379eb9e0917940abef894c55370e34018e5f8df537e52eae747` (13883 bytes, 16 lines)

| Epoch | train_loss | monitor MAE (HU) | monitor SSIM | lr | elapsed (s) |
|------:|-----------:|-----------------:|-------------:|---:|------------:|
| 0 | 13.1029 | 58.077 | 0.9143 | 1e-4 | 689.8 |
| 1 | 12.3746 | 59.207 | 0.9142 | 1e-4 | 658.5 |
| 2 | 12.1594 | 55.485 | 0.9165 | 1e-4 | 651.8 |
| 3 | 12.0015 | 53.804 | 0.9176 | 1e-4 | 623.5 |
| 4 | 11.9121 | 53.645 | 0.9175 | 1e-4 | 644.4 |
| 5 | 11.8363 | 53.523 | 0.9178 | 1e-4 | 625.0 |
| 6 | 11.8736 | 53.396 | 0.9176 | 1e-4 | 636.8 |
| **7** | **11.7497** | **52.832** | **0.9180** | 1e-4 | 635.5 |
| 8 | 11.7118 | 54.698 | 0.9171 | 1e-4 | 647.8 |
| 9 | 11.6939 | 56.557 | 0.9162 | 1e-4 | 664.5 |
| 10 | 11.6691 | 53.809 | 0.9174 | 1e-4 | 657.4 |
| 11 | 11.6149 | 53.939 | 0.9168 | 1e-4 | 629.8 |
| 12 | 11.5480 | 54.822 | 0.9165 | 1e-4 | 624.7 |
| 13 | 11.5371 | 52.871 | 0.9179 | 1e-4 | 688.4 |
| 14 | 11.5669 | 53.680 | 0.9173 | 1e-4 | 770.9 |
| 15 | 11.4413 | 52.721† | 0.9180 | 1e-4 | 770.2 |

† Raw MAE lower than best but did not satisfy `min_delta`; not selected.

Total wall time ≈ **2.95 h** of epoch compute (excluding cache rebuild). LR remained 1e-4 (decay@20 not reached).

Console log: `outputs/runs/full_train_console_20261122_104024.log`.

---

## 5. Checkpoint inventory

| File | Epoch | Bytes | SHA-256 |
|------|------:|------:|---------|
| `best_monitor.pt` | 7 | 652963490 | `65dd34a435c080add7a740953ecb761083bf8acc7f1942e6ee11a03835d302e2` |
| `latest.pt` | 15 | 652957458 | `d76773bbca82fbe7a4ea7829499d4748f67a217f18bf4b3f3972cb1e42defa62` |
| `epoch_0004.pt` | 4 | 652963122 | `e1b4384e3bba73c826a551c3048acefc39333fe360b7fd023547818d03066336` |
| `epoch_0009.pt` | 9 | 652963122 | `5eef56e8d2facf4889b7fd1f2d905334f05993ec4d40c434cce6e9569d81beff` |
| `epoch_0014.pt` | 14 | 652963122 | `72ac62ff91e9838e28d291c81ca98fc5d8836f44783b9cbfc4d823914b7559eb` |

Periodic saves followed frozen `save_every` (epochs 4, 9, 14). `latest.pt` rewritten every completed epoch; final = epoch 15.

---

## 6. Draw-store lifecycle verification

- **16/16** completed epochs logged `draw_store_deleted` for `epoch_0000` … `epoch_0015`.
- Post-run `epoch_draw_store/` file count: **0**.
- No residual `*draws*.npy` under the run directory.
- Mid-run free disk stayed ~40–42 GB with a single live store; final free **~48.58 GB** after last deletion.
- No `ERROR` / `No space left on device` in the console log.
- Only non-fatal messages: PyTorch AMP `FutureWarning` on `GradScaler` / `autocast` deprecation.

---

## 7. Disk and memory behavior

| Item | Observed |
|------|----------|
| Native volume cache | 18.77 GB; 134 patients (110+24); 0 test IDs |
| Peak live draw store | one × ~8.55 GiB (rotated every epoch) |
| Run directory final size | ~3.04 GB (checkpoints + metrics + quotas) |
| Free disk after run | ~48.58 GB on D: |
| Host RAM | Worker stayed healthy (~8 GB WS observed late run); no ArrayMemoryError |
| GPU | Training completed with AMP; no OOM |

Rotation fix (`d594947`) prevented the prior Errno-28 accumulation failure.

---

## 8. Preserved failed run (untouched)

`outputs/runs/20261122_085816_unet_l1_ssim_native_patch_256_hn_seed42`

- `best_monitor.pt` SHA-256 still `ce350129409f3d1dea257c5bb7b9404d3e6898cc327df4d1a550aa7823d97345`
- mtime unchanged (2026-11-22 09:44:04)
- Not used for init or resume

---

## 9. Prior failures (context only)

1. **Host RAM** (origin-list explosion) → fixed in `4c7df17` (CSR/rank sampler + disk draws).  
2. **Disk** (retained multi-epoch draw stores) → fixed in `d594947` (rotate-after-success).  
3. This run (`20261122_104031_…`) is the **first successful full scientific completion** under frozen rules.

---

## 10. Stop boundary / next review

**Awaiting review before any paired Protocol A evaluation.**

Strictly not done in this task:

- Protocol A / Protocol B
- Test-set inference or evaluation
- Any change to frozen scientific definitions
- Push to remote
- Auto-retry / resume

Recommended next step (human authorization required): paired Protocol A on `best_monitor.pt` (epoch 7, SHA above) vs V1 baseline — outside this report’s scope.
