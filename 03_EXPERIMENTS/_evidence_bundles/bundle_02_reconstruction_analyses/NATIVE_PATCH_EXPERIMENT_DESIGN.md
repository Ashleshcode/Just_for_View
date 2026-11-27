# Native-FOV Overlapping 256×256 Patch U-Net — Design Review (Revised)

**Status:** Design-only. Final implementation requirements live in  
**`docs/NATIVE_PATCH_IMPLEMENTATION_FREEZE.md`** (authoritative).  
This document retains the architecture trace and records that recommendations are now **frozen** there.

**Worktree:** `<W5>`  
**Branch:** `experiment/native-fov-patch-unet-2026-11-21`  
**Base commit:** `e46887f146ec864f19f407493dfc736ae090886d`  
**Revised:** 2026-11-21 (implementation-freeze pass; boundary-geometry §D.6 amendment)

Do **not** implement, train, preprocess, or evaluate without separate authorization.  
Do not modify `<W1>`, the edge-aware worktree, or the integration worktree.

---

## 0. Worktree creation record

| Check | Result |
|-------|--------|
| Integration WT clean @ create | Yes (`e46887f` ≡ `origin/main`) |
| New path / branch unused before create | Confirmed |
| Create command | `git worktree add -b experiment/native-fov-patch-unet-2026-11-21 <W5> origin/main` |
| Existing worktrees modified | No |

---

## 1. Existing architecture trace (read-only)

Unchanged from the initial review. Summary:

| Stage | Module(s) |
|-------|-----------|
| MHA I/O + align | `mha_io.py`, `preprocessing.load_aligned_case` (ZYX arrays; SITK XYZ meta) |
| MRI / CT norm | `normalization.py` — volume robust-percentile; HU clip → `[−1,1]` |
| Retained slices | `slicing.retained_indices` (`min_mask_fraction=0.01`) |
| V1 dataset | `preprocess_case` **resizes** each slice to 256; `SliceDataset` + shuffle DataLoader |
| Split | Patient-level 110/24/22 seed 42; A+C |
| Augment | `PairedAugmentor` — **not** reused as-is (zero mid-HU fill) |
| Loss | L1 100 + SSIM 50, data_range 2.0; no GAN/grad in V1 L1+SSIM |
| Init / ckpt | `--init-generator`; V1 selects `best_mae.pt` via Protocol B slice MAE |
| Infer / Protocol A | `infer_patient_volume` resize path; `patient_volume_metrics` patient-equal HU |

**Contract break for this trial:** eliminate whole-slice resize; train/infer on native 256 patches with overlap blend.

Full module add/modify/untouched lists: see freeze doc + §2 below.

---

## 2. Modules to add / modify / leave untouched

### Add (future)

`native_patch_dataset.py`, `patch_sampling.py`, `patch_padding.py`, patch `PairedPatchAugmentor`, `tiled_inference.py`, tests, draft config `unet_l1_ssim_native_patch_256_hn_seed42.yaml`, optional `preprocess_native_volumes.py`.

### Modify (future)

`scripts/train.py`, `training/validation.py` (monitor only), `volume_inference.py` (tiled branch), preprocess path without resize, losses for valid-window SSIM / valid L1, thin `evaluate.py` backend switch.

### Untouched

`unet.py`, `normalization.py` API, frozen split, V1 configs/checkpoints, Protocol A metric definitions, other worktrees.

---

## 3. Final decisions (pointer to freeze)

The following supersede earlier “recommendations” in this file. **Normative text:** `NATIVE_PATCH_IMPLEMENTATION_FREEZE.md`.

| Topic | Final decision |
|-------|----------------|
| **Pad fills** | MRI −1.0, CT −1.0, body mask 0, valid-geometry mask 0 |
| **Body vs valid** | Body → sampling (≥0.05); valid → loss exclusion only |
| **L1** | Mean over **all valid real pixels**, including real background |
| **SSIM** | Only windows **entirely** inside valid geometry; `data_range=2.0`; weights 100/50; no grad/GAN |
| **Unpadded parity** | Must match V1 L1+SSIM within tolerance |
| **Augmentation** | New paired augmentor; fills −1/0; nearest masks; track `M_valid`; **no** V1 zero mid-HU pad |
| **Train draws** | 8750/epoch after index verify; **60×80 + 50×79**; deterministic per-epoch shuffle of who gets 80 |
| **Val monitor** | **32×24 = 768** fixed patches; patient-equal valid-MAE HU → `best_monitor.pt`; label `native_patch_monitor`; SSIM logged only |
| **Protocol A** | **Not** for ckpt selection; **one** post-train paired Protocol A vs V1 |
| **Patch origins** | Shared §D.6 geometry: legal `(y0,x0) ∈ [−128, H−128]×[−128, W−128]`; extract pads with `M_valid`; `body_frac = sum(M_body)/(256²)` |
| **Inference** | Same generator: **128 px** −1 halo; patch 256; stride 128; flush cover; positive-floor blend; crop to native YX |
| **I/O** | Memmap or bounded LRU; **not** all 110 volumes in RAM |
| **Spacing** | In-plane 1.0 mm ± **1e-4**; fail closed; Z native; verify XYZ meta vs ZYX arrays |
| **Schedule** | Proposed: LR `1e-4`, max 40 epochs, decay from 20, batch 2 AMP, ES patience 8 / min_epochs 12 → see freeze §G (**H** vs **E** tags) |

---

## 4. Padding and loss (summary)

See freeze **§B**.

- Synthetic pad never enters L1 or SSIM.  
- Real FOV background (`M_body=0`, `M_valid=1`) **does** enter L1.  
- Feasibility context: 41/110 train and 6/24 val need pad for dim &lt; 256 (prior audit).

---

## 5. Augmentation (summary)

See freeze **§C**. Do not call legacy `PairedAugmentor` for this experiment path.

---

## 6. Sampling and epoch (summary)

See freeze **§D** and **§D.6**.

- With-replacement origins; retained-z uniform per patient; **8750 / 60×80+50×79 unchanged**.  
- Seed: `stream_seed = 42 ^ 0x4E415450`; per-epoch `SeedSequence([stream_seed, epoch, 0x44524157])`.  
- **Boundary review:** earlier §D only spelled out pad-to-256 for `H,W < 256`, which did **not** guarantee partial-pad training for larger FOVs despite §F.1. Freeze **§D.6** now requires halo-limited edge origins for all sizes.  
- Record quota assignment + RNG digest (full jsonl optional).

---

## 7. Validation and checkpoints (summary)

See freeze **§E**.

- 32 patches/patient with **4×4 spatial stratification** over the §D.6.2 origin box.  
- Alternative 48/64 only if smoke shows unstable monitor (documented, not silent).  
- Never confuse monitor MAE with Protocol A or historical Protocol B / `best_mae.pt`.

---

## 8. Tiled inference (summary)

See freeze **§F** / **§F.1**.

- Inference tile native origins come only from §D.6.1; training samples all integers in the same box.  
- Required tests: identity, constant, ramp, sinusoidal, global-boundary/halo, small FOV, coverage, stride edge, train-box ⊇ infer origins, extract parity.

---

## 9. Data loading and spacing (summary)

See freeze **§A**. Default LRU capacity 4 (tunable as unresolved I/O detail).

---

## 10. Training schedule (summary)

See freeze **§G**. Conservative warm-start proposal; smoke-gated before full run. **No training launched.**

---

## 11. GPU note

Unprofiled. Batch 2 + AMP hypothesized feasible by V1 analogy. Microbenchmark only after implementation authorization.

---

## 12. Risks / stop criteria

Authoritative list: freeze **§J**. Hard stops include resize regression, Protocol A selection, index ≠ 8750 without quota revision, test leakage, worktree contamination.

---

## 13. Explicit non-actions (this revision)

- Updated/created **docs only** in this worktree.  
- No source, config, test, checkpoint, dataset, or existing scientific report edits.  
- No train/infer; no git stage/commit/push/branch switch.

---

## 14. Suggested implementation order (unchanged intent)

1. Pad + loss helpers + tests (incl. V1 unpadded parity).  
2. Augmentor with valid tracking.  
3. Native volume export + spacing ±1e-4.  
4. Exact 80/79 sampler + recording.  
5. Fixed val catalogue + `best_monitor.pt` wiring.  
6. Halo tiled inference + §F.2 tests.  
7. Microbenchmark → smoke → authorized full train → one Protocol A vs V1.

---

*Design review revised to match implementation freeze. Prefer `NATIVE_PATCH_IMPLEMENTATION_FREEZE.md` on conflicts.*
