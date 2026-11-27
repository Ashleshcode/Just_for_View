# Native-FOV Patch U-Net — Implementation Freeze Specification

**Document type:** Implementation freeze (design-only).  
**Status:** Frozen decisions below govern a future implementation. **Do not implement, train, or evaluate from this document without separate authorization.**  
**Worktree:** `<W5>`  
**Branch:** `experiment/native-fov-patch-unet-2026-11-21`  
**Base commit:** `e46887f146ec864f19f407493dfc736ae090886d`  
**Companion design:** `docs/NATIVE_PATCH_EXPERIMENT_DESIGN.md`  
**Date frozen:** 2026-11-21  
**Boundary-geometry amendment:** 2026-11-21 (§D.6 / §F.1 — train↔inference origin consistency)

This document separates **FROZEN** decisions from **UNRESOLVED** assumptions. Only FROZEN items may be treated as implementation requirements.

---

## A. Data contract (FROZEN)

| Item | Frozen value |
|------|----------------|
| Array order | NumPy / torch spatial volumes **ZYX** |
| SimpleITK size / spacing order | **XYZ** in metadata; convert consciously when checking in-plane spacing |
| In-plane spacing | Must satisfy `abs(spacing_x - 1.0) ≤ 1e-4` **and** `abs(spacing_y - 1.0) ≤ 1e-4` (mm) |
| Spacing guard | **Fail closed** (raise; do not resample FOV) if the check fails |
| Z spacing | **Unchanged** (native; typically ~3 mm HN) |
| Patch size | **256×256** pixels |
| Whole-slice / whole-FOV resize to 256 | **Forbidden** |
| MRI channels | **1** (`mri_neighbour_radius = 0`) |
| MRI normalization | Existing volume-level `robust_percentile`, **once per patient volume** |
| CT normalization | Existing HU clip `[−1024, 3071]` → `[−1, 1]` |
| Slice retention gate | Existing `min_mask_fraction = 0.01` on body mask |
| Patch sampling gate | Body-mask fraction inside the 256×256 window ≥ **0.05** |
| Split | Frozen seed-42 patient split **110 / 24 / 22**; test never in train/val sampling |
| Centers | A+C only |
| Warm-start | Frozen V1 `best_mae.pt` epoch **72**, SHA-256 `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` |

### A.1 On-disk / memory plan (FROZEN)

- Store **per-patient** volume-normalized arrays (memmap-friendly: `.npy` memmap or NPZ→extracted memmap), plus JSON meta (`geometry`, `normalization`, `retained_indices`, spacing checks).
- **Do not** keep all 110 full volumes resident in RAM.
- Loader uses either:
  - memory-mapped files opened per access, or
  - a **bounded LRU** patient cache (recommended default capacity: **4** patients; tunable after smoke I/O test).
- Train sampling indexes **patients + retained z + origins**, not a materialised list of 8750 unique patches on disk.

### A.2 Prerequisite verification (FROZEN gate before any train)

Re-verify the frozen train `index.json` (legacy V1 slice index) contains exactly **8,750** retained slice records for the 110 train patients.  
If the count ≠ 8750, **stop** and revise `draws_per_epoch` / per-patient quotas before implementation proceeds—do not silently keep 8750.

---

## B. Padding and loss definitions (FROZEN)

### B.1 Two distinct masks

| Mask | Role | Pad value |
|------|------|-----------|
| **Body mask** `M_body` | Anatomy outline; used for **slice retention** and **patch sampling** (fraction ≥ 0.05) | **0** |
| **Valid-geometry mask** `M_valid` | Marks **real image pixels** vs **synthetic pad**; used for **loss exclusion** | **0** |

- `M_valid = 1` on pixels that originate from the native (or post-augmentation real) geometry.
- `M_valid = 0` on synthetic constant padding introduced to form a 256×256 tensor (and on any aug-induced fill outside the transformed valid region).
- **Sampling must not use `M_valid` as a substitute for `M_body`.**  
- **Loss must not use `M_body` alone to drop real background:** real outside-body FOV pixels that are still real geometry remain in L1 (see B.3).

### B.2 Constant pad fill values

| Tensor | Pad / fill value |
|--------|------------------|
| MRI (normalized) | **−1.0** |
| CT (normalized) | **−1.0** |
| Body mask | **0** |
| Valid-geometry mask | **0** |

No mid-HU **0.0** fill for MRI/CT.

### B.3 Training objective

| Term | Definition |
|------|------------|
| L1 | Mean absolute error over **all pixels with `M_valid = 1`**, including real background (`M_body = 0` but still valid geometry). Synthetic pad (`M_valid = 0`) **excluded**. |
| SSIM | Differentiable `1 − SSIM` with **`ssim_data_range = 2.0`**. Average only over local SSIM windows whose **entire support** lies inside `M_valid = 1`. Windows that touch any invalid pixel are **dropped**. |
| Weights | `λ_L1 = 100`, `λ_SSIM = 50` |
| Gradient loss | **Disabled** (`0`) |
| Adversarial / GAN | **Disabled** |

**Total loss:**  
`L = 100 * L1_valid + 50 * (1 − SSIM_valid_windows)`.

If a padded patch has **zero** fully-valid SSIM windows (pathological tiny valid region), that sample’s SSIM term is defined as **0** and a counter `ssim_skipped_no_valid_window` is incremented (must remain rare; fail training smoke if rate is non-trivial).

### B.4 Parity with V1 on unpadded patches (FROZEN)

When `M_valid` is identically 1 on the full 256×256 patch:

- L1 must match V1 `F.l1_loss(pred, target)` (unmasked mean) within numerical tolerance (AMP aside: fp32 reference ≤ `1e-5` relative or absolute as appropriate).
- SSIM term must match V1 `ssim_reconstruction_loss` / torchmetrics full-image SSIM with `data_range=2.0` within tolerance.

When any `M_valid = 0` pixel exists, synthetic padding **must not** contribute to L1 or SSIM.

### B.5 SSIM window parameter (FROZEN + one implementation detail)

- Use the **same kernel / window size as V1’s torchmetrics SSIM path** (currently torchmetrics default **11×11** Gaussian unless V1 code pins otherwise—implementation must read and pin the live V1 call site).
- “Entirely contained within valid geometry” is evaluated on that window’s footprint.

---

## C. Augmentation semantics (FROZEN)

**Do not** reuse `PairedAugmentor` unchanged (V1 zero-fill / nearest-rotate without valid tracking).

### C.1 New paired patch augmentor requirements

| Rule | Requirement |
|------|-------------|
| Geometric ops | Horizontal flip; rotation (±7°); translation (fraction 0.02); scale (0.95–1.05)—same magnitude ranges as V1 config unless a smoke test forces a documented reduction |
| MRI / CT interpolation | Same as V1 intensity paths (bilinear/order 1) |
| Body + valid masks | **Nearest** interpolation / order 0 |
| Fill MRI | **−1.0** |
| Fill CT | **−1.0** |
| Fill body mask | **0** |
| Fill valid mask | **0** |
| Coupling | **Identical** spatial transform parameters applied to MRI, CT, body mask, and valid mask |
| Mid-HU zero pad | **Forbidden** |
| Valid tracking | After every geometric op, `M_valid` must mark only pixels that map from pre-transform valid geometry (fills are 0) |
| Intensity MRI aug | **Off** (match V1) |
| Validation | Augmentation **disabled** |

After augmentation, re-check body-mask fraction ≥ 0.05 on the final 256 window used for training; if failed, **resample** the draw (cap retries; log). Optional unresolved: whether to skip re-check and accept post-aug fraction drift—default FROZEN choice is **resample with max 10 retries, then redraw z/origin**.

---

## D. Sampling algorithm and epoch definition (FROZEN)

### D.1 Epoch size

Subject to §A.2 verification of **8750** train retained slices:

- **`draws_per_epoch = 8750`**
- **`batch_size = 2`** → **`steps_per_epoch = 4375`**
- An epoch is exactly these 8750 patch draws (with replacement), **not** one pass over slices.

### D.2 Exact patient-balanced quotas

Each epoch, over **110** training patients:

- **60** patients receive **80** draws  
- **50** patients receive **79** draws  
- Check: `60*80 + 50*79 = 4800 + 3950 = 8750`

**Extra-draw allocation (the “80th” draw):**

1. Let `P = sorted(train_patient_ids)` (stable lexicographic order).  
2. Each epoch `e`, build RNG from §D.4.  
3. Shuffle a copy of `P` with that RNG → `P_shuf`.  
4. Assign **80** draws to the first **60** IDs in `P_shuf`; **79** draws to the remaining **50**.  
5. Expand to a multiset of patient IDs (80 or 79 copies each), then **shuffle** that multiset with the same epoch RNG to form the epoch draw order of length 8750.

### D.3 Per-draw procedure

For each patient slot in the epoch sequence:

1. Assert patient ID ∈ train set; **never** val/test.  
2. Select retained axial index `z` **uniformly** among that patient’s retained slices.  
3. Build the **eligible origin set** for that slice via **§D.6** (shared with inference geometry). Keep only origins with body-mask fraction ≥ **0.05** (§D.6.4).  
4. Select origin **uniformly** among eligible origins (**with replacement** across draws).  
5. Extract the 256×256 patch with **§D.6.3** padding / mask rules; emit `mr`, `ct`, `M_body`, `M_valid` (then augmentation if training).

> **Review finding (2026-11-21):** Prior §D.3 text only mentioned pad-to-256 when `H<256` or `W<256`, while §F.1 claimed FOV-edge partial pads for larger slices. That left **ambiguous** whether `H,W > 256` training draws ever produced partially padded patches aligned with the 128 px inference halo. **§D.6 freezes the answer: yes**—eligible origins include halo-overhang positions for every native size.

### D.4 Seed derivation (FROZEN)

```
base_seed = int(reproducibility.seed)   # 42
EXPERIMENT_SALT = 0x4E415450            # 'NATP' — fixed 32-bit salt for this experiment
stream_seed = base_seed ^ EXPERIMENT_SALT

# Per epoch:
ss = numpy.random.SeedSequence([stream_seed, int(epoch), 0x44524157])  # 'DRAW'
rng = numpy.random.default_rng(ss)
```

- DataLoader `worker_init_fn`: derive child seeds from `stream_seed`, `epoch`, `worker_id` via `SeedSequence` (no silent global `np.random` use).
- Torch CUDA / Python hash seeds follow existing `set_seed(base_seed)` at process start; patch **schedule** uses the numpy `SeedSequence` above so draws are auditable independent of DataLoader shuffle.

### D.5 Recording patch-origin sampling (FROZEN)

Each run directory must be able to reconstruct or audit draws:

- Write `patch_draw_schedule_schema.json` describing fields.  
- For smoke / debug: optional `epoch_XXXX_draws.jsonl` with one line per draw:  
  `{epoch, draw_index, patient_id, z, y0, x0, body_frac, padded, rng_digest}`  
- For full training (disk-conscious): store at least  
  - per-epoch `patient_quota_assignment.json` (which 60 IDs got 80),  
  - `rng_digest` = first 16 hex chars of SHA-256 over the epoch’s ordered `(patient_id,z,y0,x0)` tuples (computed in-memory even if full jsonl is disabled).  
- Config flag `patch_training.record_full_draws: false` by default; `true` for smoke.

### D.6 Shared patch / tile geometry (FROZEN) — train ↔ inference

Constants (shared by training extraction and tiled inference):

```
P     = 256          # patch / tile size
S     = 128          # inference stride (= halo)
HALO  = 128          # constant pad on each side at inference; max train overhang
```

Native axial slice shape: `H × W` (Y×X). Origins `(y0, x0)` are the top-left corner of a `P×P` window in **native** coordinates (may be **negative** or extend past `H`/`W`).

#### D.6.1 Inference canvas and tile origins (canonical generator)

```
Hc = H + 2 * HALO
Wc = W + 2 * HALO

def cover_starts(length_c: int) -> list[int]:
    last = length_c - P          # always >= 0 because length_c = native + 256
    starts = list(range(0, last + 1, S))
    if starts[-1] != last:
        starts.append(last)      # flush final window
    return starts

# Canvas-frame tile origins (yc, xc), then map to native:
#   y0 = yc - HALO
#   x0 = xc - HALO
```

Every inference tile’s native origin is therefore one of:

`{(yc - HALO, xc - HALO) | yc ∈ cover_starts(Hc), xc ∈ cover_starts(Wc)}`.

#### D.6.2 Legal training origin range (integer, inclusive)

Training does **not** restrict draws to the stride grid alone (that would starve spatial diversity). It **does** restrict overhang to the same envelope as inference tiles:

```
y0 ∈ [y_min, y_max] ∩ ℤ
x0 ∈ [x_min, x_max] ∩ ℤ

y_min = -HALO                              # = -128
y_max = H + HALO - P                       # = H - 128
x_min = -HALO                              # = -128
x_max = W + HALO - P                       # = W - 128
```

These bounds are exactly `min/max` of native coordinates produced by §D.6.1.  
Therefore:

- For **`H > 256` and `W > 256`**: the set includes (a) fully interior origins with **no** synthetic pad (`y0 ∈ [0, H−P]`, `x0 ∈ [0, W−P]`), and (b) **boundary** origins with up to **128** px synthetic pad on one or more sides—**the same maximum exterior context as the inference halo**.  
- Every inference tile native origin is a member of this integer range (when its body fraction passes §D.6.4).  
- Overhang **deeper than 128 px is illegal** for training (would exceed inference halo context).

#### D.6.3 Patch extraction: padding, `M_valid`, `M_body`

Given origin `(y0, x0)` on slice arrays `mr[H,W]`, `ct[H,W]`, `body[H,W]`:

For each patch pixel `(i, j)` with `i,j ∈ {0,…,P−1}`:

```
ny, nx = y0 + i, x0 + j
if 0 <= ny < H and 0 <= nx < W:
    MR[i,j]     = mr[ny, nx]
    CT[i,j]     = ct[ny, nx]
    M_body[i,j] = 1 if body[ny, nx] > 0 else 0
    M_valid[i,j] = 1
else:
    MR[i,j]     = -1.0
    CT[i,j]     = -1.0
    M_body[i,j] = 0
    M_valid[i,j] = 0
```

Same fill table as §B.2. Applies for **all** `H,W` (both ≥256 and &lt;256). There is **no** separate “center crop only” path for small FOVs.

#### D.6.4 Body-mask fraction (sampling gate)

```
body_frac = sum(M_body) / (P * P)     # denominator always 65536
```

- Count is over the **full** 256×256 window, **including** synthetic pad pixels (which contribute 0 to the numerator).  
- Eligible iff `body_frac ≥ 0.05`.  
- **Not** `sum(M_body)/sum(M_valid)` (that would ignore pad area and inflate edge fractions).  
- **Not** computed on the unpadded native crop alone.

#### D.6.5 Dimensions smaller than 256

If `H < P` and/or `W < P`:

- Interior unpadded origins **do not exist** (`H−P < 0`).  
- Legal range §D.6.2 still applies (e.g. `H=200` → `y0 ∈ [−128, 72]`).  
- Every extracted patch has `M_valid` partial; padding uses §D.6.3.  
- Inference uses the **same** halo canvas + `cover_starts` (§D.6.1 / §F)—no alternate small-FOV resizer.  
- Forbidden: single ad-hoc “pad native to 256 at (0,0) only” unless that origin happens to lie in the legal set **and** is sampled by the RNG (it is not the sole origin).

#### D.6.6 Correspondence summary

| Role | Origins |
|------|---------|
| Inference tiles | Discrete §D.6.1 set on the stride/flush grid |
| Training candidates | **All integers** in the §D.6.2 box, filtered by `body_frac ≥ 0.05` |
| Shared | Identical extract/pad/mask rules; identical max overhang **128**; identical constants `P,S,HALO` |

Val catalogue origins (§E) must also be drawn from the §D.6.2 eligible set (same fraction gate).

---

## E. Validation monitor (FROZEN)

### E.1 Fixed catalogue

| Item | Value |
|------|-------|
| Val patients | **24** (frozen split) |
| Patches per patient | **32** |
| Total monitor patches | **768** |
| Augmentation | **None** |
| Catalogue | Built **once**, persisted as `native_patch_val_catalogue_seed42.json`, hashed into run meta |

**Catalogue construction (deterministic):**

1. Sorted val patient IDs.  
2. RNG: `SeedSequence([stream_seed, 0x56414C43, patient_index])` (`VALC`).  
3. For each patient / retained `z`, candidate `(y0, x0)` must lie in the **§D.6.2** legal range and pass **§D.6.4** (`body_frac ≥ 0.05`) using **§D.6.3** extraction.  
4. Sample **32** pairs `(z, y0, x0)` **without replacement** when enough distinct eligible origins exist; if fewer than 32 distinct origins (small FOV / sparse mask), allow replacement **after** exhausting the distinct set and record `replacement_used: true`.  
5. Prefer spatial coverage: stratify eligible origins into a **4×4** coarse grid over the §D.6.2 bounding box and round-robin sample strata before pure uniform fill.

### E.2 Coverage note on “32 per patient”

Concern: 32 patches undersample large FOVs relative to train’s ~80 draws/patient/epoch.

**Frozen mitigation (not a count change):** the **4×4 stratified** catalogue construction above is mandatory so 32 patches are spatially dispersed.  

**Documented alternative (not adopted unless smoke shows monitor variance too high):** raise to **48** or **64** patches/patient (1152 or 1536 total) with the same stratification. Changing `K` requires updating this freeze and the catalogue hash—do not change silently.

### E.3 Metrics and checkpointing

| Item | Frozen rule |
|------|-------------|
| Primary monitor | **Valid-region masked MAE in HU**, then **patient-equal** mean over 24 patients (mean of each patient’s 32-patch mean) |
| SSIM | Logged independently (valid-window rule); **not** used for `best_monitor` selection |
| Checkpoint file | **`best_monitor.pt`** when patient-equal monitor MAE improves |
| Also save | `latest.pt`, periodic `epoch_XXXX.pt` |
| Metric labels | Must be tagged **`native_patch_monitor`** in CSV/TB/JSON — **not** “Protocol A”, **not** historical “Protocol B” / `best_mae` semantics |
| Protocol A in training loop | **Forbidden** for checkpoint selection |

### E.4 Final primary comparison (FROZEN procedure; run only after training authorization)

After training stops, **one** paired native-volume **Protocol A** evaluation (patient-equal, n=24 val) of `best_monitor.pt` (tiled inference) vs frozen V1—outside the training loop. Optional second Protocol A on `latest.pt` for sensitivity only; primary report uses `best_monitor.pt`.

---

## F. Tiled inference algorithm (FROZEN)

For each retained axial native slice of shape `H×W`, use **§D.6.1** as the sole tile-origin generator:

1. **Halo pad:** build canvas size `Hc×Wc = (H+2·HALO)×(W+2·HALO)` with MRI fill **−1.0** (tests may also fill CT −1.0 / valid 0 on halo).  
2. Place **256×256** tiles at every `(yc, xc)` from `cover_starts` (§D.6.1), stride **128**, including the flush final origin.  
3. Predict each tile (equivalent native origin `(y0, x0) = (yc−HALO, xc−HALO)`).  
4. Blend on the canvas with positive-floor weights (separable Hann or distance-to-edge; floor `ε = 1e-3`):  
   `out = sum_w_pred / sum_w`, `sum_w ≥ ε` everywhere on the canvas.  
5. **Crop** the blended prediction back to the **original native `H×W`** (discard halo).  
6. Stack retained slices; non-retained → air; `denormalize_ct`; preserve geometry.

**Forbidden:** whole-FOV resize; changing spacing; per-slice MRI re-normalization; a second ad-hoc origin formula that disagrees with §D.6.1.

### F.1 Train/inference boundary consistency (FROZEN)

**Prior ambiguity resolved by §D.6.**

| Question | Frozen answer |
|----------|----------------|
| Do train patches for `H,W > 256` include partial pads? | **Yes**, whenever a sampled origin has `y0 < 0`, `x0 < 0`, `y0 > H−P`, or `x0 > W−P` within the §D.6.2 box |
| Max exterior context vs inference halo | **Identical: 128 px** constant −1 |
| How origins relate | Inference uses the **discrete** §D.6.1 grid; training samples **all integers** in the same bounding box (plus body-fraction filter) so every inference tile position is a legal train origin |
| Small FOV (`H` or `W` &lt; 256) | Same extractor and legal range; no single-origin special case |
| Augmentation | Still uses −1/0 fills and must update `M_valid` (§C); does not expand legal pre-aug origins beyond §D.6.2 |

Training therefore sees the same class of volume-boundary contexts that inference boundary tiles consume (corner/edge overhang ≤ one stride), while retaining denser interior sampling than the stride grid alone.

### F.2 Required inference tests (FROZEN)

| Test | Criterion |
|------|-----------|
| Identity | Identity model + blend reconstructs input on native YX within `atol=1e-5` |
| Constant | Constant field preserved (no seams) |
| Ramp | Linear ramp: max absolute error / seam metric below agreed bound (e.g. `1e-4` relative to ramp amplitude) |
| Sinusoidal | Low-frequency sinusoid: no visible tiling seams; max error bound as in test code |
| Global-boundary / halo | Images with structure at FOV edge; after halo+crop, edge pixels match a reference single-pass on an explicitly padded oracle |
| Small &lt;256 | Halo+pad path restores native shape; no NaN/Inf; origins obey §D.6 |
| Coverage | No zero-weight pixels on canvas before crop |
| Stride edge | Dimensions not divisible by 128 still fully covered |
| Train box ⊇ infer origins | Every §D.6.1 native origin lies in the §D.6.2 integer box |
| Extract parity | Patch tensors from §D.6.3 at an inference native origin equal the corresponding canvas tile crop |

---

## G. Proposed training schedule (FROZEN proposal; smoke-gated)

Values marked **E** = supported by V1 / same-hardware evidence.  
Values marked **H** = hypotheses for patch-domain shift; must pass a **short smoke** before full train.

| Parameter | Proposed value | Evidence tag |
|-----------|----------------|--------------|
| Init | V1 epoch-72 generator weights | **E** |
| Batch size | **2** | **E** (V1 on 8 GB class) |
| AMP | **true** | **E** |
| Optimizer | Adam, `β1=0.5`, `β2=0.999` | **E** |
| Learning rate | **`1e-4`** (half of V1 `2e-4`) | **H** — warm-start + FOV distribution shift |
| Epochs (max) | **40** | **H** — shorter than V1 100 because warm-start |
| Scheduler | Linear decay to 0 starting at epoch **20** through **40** | **H** — scaled V1 pattern (V1: decay 50→100 @ `2e-4`) |
| `validate_every` | **1** | **E** pattern |
| `save_every` | **5** | **E** pattern |
| Early stopping | **Enabled** | **H** (V1 L1+SSIM run used early_stopping false) |
| Monitor | `native_patch_monitor` patient-equal valid-MAE HU | new |
| `min_epochs` | **12** | **H** |
| `patience` | **8** | **H** |
| `min_delta` | **0.5** HU | **E**-like (V1 ES config used 0.5) |
| Primary ckpt | **`best_monitor.pt`** | new naming |
| Grad / GAN | Off | **E** (V1 L1+SSIM) |
| Loss weights | 100 / 50, data_range 2.0 | **E** |

**Smoke test (authorized later, before full 40-epoch run):** ≤ 2 epochs or `max_batches` small; confirm finite losses, LR, GPU memory, monitor CSV labels, no val/test leakage. If loss explodes or monitor MAE rises &gt;25% vs epoch-0 within 1 epoch, **stop** and revise LR (**H**) downward (e.g. `5e-5`) before full train—do not improvise other contract changes.

---

## H. Reproducibility metadata (FROZEN checklist)

Every future run directory must include:

- Git commit, branch, dirty flag  
- This freeze doc hash + design doc hash  
- Resolved config YAML  
- Split / manifest / native-volume index hashes  
- Train retained-slice count verification (8750 gate)  
- V1 init path + SHA-256  
- `EXPERIMENT_SALT`, `stream_seed`, per-epoch quota assignment hashes  
- Val catalogue hash (`32×24`)  
- Pad values, halo 128, stride 128, blend `ε`  
- Statement: **Protocol A not used for checkpoint selection**  
- PyTorch / CUDA / GPU name  
- LRU/memmap cache settings  

---

## I. Test requirements summary (FROZEN)

1. Spacing guard ±`1e-4` mm; XYZ vs ZYX documented assertions.  
2. Unpadded patch loss parity vs V1 L1+SSIM.  
3. Padded patch: pad pixels excluded from L1 and SSIM.  
4. Body mask vs valid mask roles (sampling vs loss).  
5. Augmentor fill values and valid tracking.  
6. Exact 80/79 quota math and seed replay.  
7. No val/test IDs in train draws.  
8. Val catalogue determinism (768 patches); catalogue origins ⊆ §D.6.2.  
9. Tiled inference suite (§F.2), including train-box ⊇ infer origins and extract parity.  
10. Monitor metric naming ≠ Protocol A/B.  
11. §D.6.4: `body_frac = sum(M_body)/(P*P)`; edge origin with known pad area matches hand calculation.  
12. For a synthetic `H=W=400` slice, eligible set includes negative and `> H-P` origins; max overhang is 128.  
13. For a synthetic `H=W=200` slice, no fully `M_valid≡1` patch exists; extraction still follows §D.6.3.  

---

## J. Explicit stop criteria (FROZEN)

Stop implementation or training authorization if:

1. Train index count ≠ 8750 and quotas not revised.  
2. Spacing guard would need loosening beyond `1e-4` without new approval.  
3. Any path reintroduces whole-FOV resize to 256.  
4. `PairedAugmentor` zero-fill reused without valid tracking.  
5. Protocol A wired into checkpoint selection.  
6. Metrics labeled as Protocol A/B for the patch monitor.  
7. Batch-2 AMP OOM without successful batch-1 fallback plan.  
8. Smoke loss non-finite or catastrophic monitor divergence (§G).  
9. Test/val ID appears in any train draw record.  
10. Modification of V1 configs, other worktrees, or frozen checkpoints.

---

## K. Unresolved assumptions (NOT frozen)

These require a decision or measurement **before or during** implementation smoke—not silent defaults beyond what §G already proposes:

| ID | Topic | Notes |
|----|-------|-------|
| U1 | Exact torchmetrics SSIM kwargs pin | Must match live V1 call; confirm `kernel_size` / `sigma` at implement time |
| U2 | Blend kernel shape | Hann vs distance-to-edge — both allowed if tests pass; pick one in code and record |
| U3 | LRU capacity | Default 4; may change after I/O smoke without changing science contract |
| U4 | Val catalogue size 32 vs 48/64 | 32+stratification frozen; raise only if monitor variance fails smoke |
| U5 | Post-aug body-fraction retry cap | Frozen default 10; may tune |
| U6 | Full 40-epoch necessity | Early stop may end earlier; Protocol A still once on `best_monitor.pt` |
| U7 | Whether final-epoch Protocol A is reported alongside best_monitor | Optional sensitivity only |
| U8 | Host path to frozen V1 checkpoint / dataset root on this machine | Environment-specific |
| U9 | GPU microbenchmark numbers | Explicitly unprofiled until authorized |
| U10 | ~~Train origin range vs inference halo~~ | **Resolved 2026-11-21** in §D.6 / §F.1 |

---

## L. Non-actions for this document revision

- No source, config, test, checkpoint, dataset, or existing report modifications.  
- No training or inference.  
- No git stage / commit / push / branch switch.  

---

*End of implementation freeze.*
