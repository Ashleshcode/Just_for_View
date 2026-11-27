# Interface contract (viewer ↔ application ↔ inference)

This contract is **implementation-independent**. It is derived from the existing imaging pipeline. Where the repo already behaves a certain way, that is marked **verified**. Where the UI does not exist yet, the schema is **proposed**.

Production inference must **not** receive ground-truth CT or CT-derived dense-bone / tissue guidance. Training-time A1 labels stay in the training loss, not in the deploy path.

## Verified pipeline facts

Inspected: `scripts/infer.py`, `src/synthrad_sct/inference/volume_inference.py`, `src/synthrad_sct/data/mha_io.py`, `src/synthrad_sct/constants.py`, `src/synthrad_sct/evaluation/visualization.py`, `configs/evaluation.yaml`, `docs/DATASET_PROVENANCE.md`.

### Image files

| Role | Typical path | Required for MRI-only sCT? |
|------|----------------|----------------------------|
| MRI | `<patient_dir>/mr.mha` | **Yes** |
| Patient outline mask | `<patient_dir>/mask.mha` | **Yes** |
| Reference CT | `<patient_dir>/ct.mha` | **No** — research overlay / metrics only |
| Output sCT | `<out_dir>/<patient_id>/sct.mha` | Written by inference |

Official extract layout (verified in provenance docs):

`SynthRAD2025/synthRAD2025_Task1_Train/Task1/HN/<patient_id>/{mr,ct,mask}.mha`

Patient IDs look like `REDACTED_CASE_ID` (task + anatomy + center + index). This project only uses centers **A** and **C**.

Format: MetaImage **MHA** (SimpleITK also reads MHD / NIfTI in `read_mha`, but challenge data and `infer.py` are MHA). Arrays are **float32** `[z, y, x]` after `sitk.GetArrayFromImage`.

### Geometry metadata (verified)

`read_mha` returns:

```text
spacing:   tuple[float, float, float]   # SimpleITK (x, y, z)
origin:    tuple[float, float, float]
direction: tuple[float, ...]            # 9-element direction cosine
size:      tuple[int, int, int]         # SimpleITK (x, y, z)
path:      str
```

`write_mha` copies `spacing` / `origin` / `direction` onto the sCT so geometry matches the MRI used for inference. `geometries_match` compares size, spacing, origin, and direction (`atol=1e-5`).

MRI and mask must have the **same array shape**. Mismatch raises `ValueError` (`infer_patient_volume`). Missing files raise `FileNotFoundError` (`read_mha`).

### MRI-only inference CLI (verified)

```text
python scripts/infer.py --config <yaml> --checkpoint <best_mae.pt> --mr <mr.mha> --mask <mask.mha> --patient-id <id> --output <dir>
```

`ct_path` is hard-coded `None`. Do not add a CT flag to the production path.

Output bundle (`save_prediction_bundle`):

```text
<output>/<patient_id>/sct.mha
<output>/<patient_id>/metadata.json
<output>/<patient_id>/mri_sct_slice_<zzzz>.png   # preview from infer.py (soft W/L)
```

`metadata.json` fields (verified): `patient_id`, `has_ground_truth` (false on this path), `mri_normalization`, `retained_indices`, `generator_in_channels`, `note`, `error_summary` (absent / unused without CT).

If CT *were* passed inside the library (research/eval only), the bundle would also write `gt_ct.mha` and `error_map.mha`. That is **not** the production workflow. Error maps are `|CT_HU − sCT_HU|` and must never be labelled as uncertainty.

Default `infer.py` `--config` is still `configs/pix2pix_256.yaml`. The **research default model** is frozen V1 (`configs/unet_l1_ssim_256_hn_seed42.yaml`). Callers should pass the V1 config explicitly when running real inference on the lead machine.

### Display windows (verified; display only)

| Preset | Width | Level | HU interval | Source |
|--------|------:|------:|-------------|--------|
| Soft tissue (default) | 400 | 40 | [−160, 240] | `DEFAULT_CT_WINDOW_*`; `configs/evaluation.yaml` |
| Bone | 1500 | 300 | [−450, 1050] | `BONE_CT_WINDOW_*` |

Windowing must not mutate arrays used for metrics. MRI is shown without CT windowing in `save_mri_sct_pair`.

Slice navigation: axial index along **z** (`retained_indices` is the list of slices the model actually predicted; other slices may be filled with air-like HU).

### Model identification (verified on disk, local weights)

| `model_version` string (proposed name) | Config | Checkpoint (local-only) |
|----------------------------------------|--------|-------------------------|
| `v1_unet_l1_ssim` | `configs/unet_l1_ssim_256_hn_seed42.yaml` | `outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42/checkpoints/best_mae.pt` epoch 72 |
| `unet_2p5d3` | `configs/unet_l1_ssim_2p5d3_256_hn_seed42.yaml` | `…/20261019_084803_…/checkpoints/best_mae.pt` epoch 51 |
| `a1_dense_guide` | `configs/unet_l1_ssim_dense_guide_finetune_hn_seed42.yaml` | `…/20261020_094624_…/checkpoints/best_mae.pt` epoch 15 |

`generator_in_channels` is 1 for V1/A1 and 3 for 2.5D. The adapter must not silently feed 1-channel tensors to a 3-channel generator.

## Proposed UI session document

**Status: proposed** — no `session.json` is implemented in the repo today. Use this shape so the three workstreams share names.

```json
{
  "schema": "synthrad-sct-ui/v0-proposed",
  "patient_id": "mock_001",
  "session_id": "local-dev-001",
  "model_version": "v1_unet_l1_ssim",
  "workflow": "mri_only",
  "paths": {
    "mr": "fixtures/mock_001/mr.mha",
    "mask": "fixtures/mock_001/mask.mha",
    "sct": "fixtures/mock_001/sct.mha",
    "ct": null
  },
  "geometry": {
    "spacing": [1.0, 1.0, 1.0],
    "origin": [0.0, 0.0, 0.0],
    "direction": [1, 0, 0, 0, 1, 0, 0, 0, 1],
    "size": [32, 32, 8]
  },
  "display": {
    "axis": "axial",
    "slice_index": 4,
    "ct_window_preset": "soft",
    "ct_window_width": 400,
    "ct_window_level": 40
  }
}
```

Rules:

- `workflow: "mri_only"` is the production setting. `paths.ct` must be `null`.
- `workflow: "research_overlay"` may set `paths.ct` to a reference CT. The UI **must** label it “reference CT (not an inference input)”.
- Never put dense-bone masks, CT HU thresholds, or split membership into the production request.
- `model_version` is an identifier, not a path to weights. The backend maps it to a config/checkpoint **only on the lead machine**.

## Proposed error objects

Map verified exceptions to UI-stable codes (**proposed** names):

| Code | When | HTTP/UI hint |
|------|------|----------------|
| `MISSING_MR` | MRI path missing | Ask for `mr.mha` |
| `MISSING_MASK` | Mask path missing | Ask for `mask.mha` |
| `MISSING_SCT` | Viewer expected an sCT and none exists | Run mock/real inference or load fixture |
| `UNSUPPORTED_FORMAT` | Not MHA/MHD/NIfTI readable by SimpleITK | Reject |
| `SHAPE_MISMATCH` | MRI vs mask (or CT vs sCT) array shape | Show both shapes |
| `GEOMETRY_MISMATCH` | `geometries_match` is false | Show spacing/origin/direction/size |
| `MODEL_UNAVAILABLE` | Real backend selected but checkpoint/GPU missing | Fall back to mock; do not crash the UI |
| `CENTER_OUT_OF_SCOPE` | Patient ID center not A or C | Refuse as project-scope error |

Do not swallow these as generic “failed.”

## Separation of UI and inference

```text
[Viewer]  --reads-->  Session document + volumes
[Application]  --owns-->  patient_id, session_id, paths, model_version, workflow
[InferenceBackend]  --implements-->  predict(session) -> sct path + metadata
```

**Verified library entry:** `infer_patient_volume(generator, mr_path, mask_path, device, ct_path=None, ...)`.

**Proposed interface** (Python protocol; not yet a package API):

```python
class InferenceBackend:
    def predict(self, request: dict) -> dict:
        """Return {sct_path, metadata, backend: 'mock'|'file'}."""
```

- The viewer never imports `scripts.train` or loads `.pt` files.
- The application never computes dense-bone labels.
- A `FileBackend` (lead machine only) may call `scripts/infer.py` or `infer_patient_volume` with MRI+mask.
- A `MockBackend` returns a fixture `sct.mha` + `metadata.json` with `has_ground_truth: false` and `note: "mock inference; not a model output"`.

## Mock fixtures (proposed; do not use patient data)

Suggested location (not created by this documentation task):

```text
tests/fixtures/interface/mock_001/mr.mha
tests/fixtures/interface/mock_001/mask.mha
tests/fixtures/interface/mock_001/sct.mha
tests/fixtures/interface/mock_001/metadata.json
```

Requirements when someone adds them:

- Tiny synthetic arrays (for example 8×32×32), **not** copied from SynthRAD.
- Optional `ct.mha` only in a clearly named `research_overlay` fixture.
- Still subject to `*.mha` gitignore — prefer generating fixtures in tests at runtime, or store JSON + a tiny generator script instead of binary volumes in Git.

The viewer must be demoable with MockBackend and **zero** checkpoints.

## What this contract does not claim

- No existing desktop/web viewer.
- No REST server.
- No DICOM export in the production path (`docs/FUTURE_DICOM_EXPORT.md` is future work).
- No official SynthRAD evaluator parity.
- `infer.py` default config is not automatically V1 until callers pass the V1 YAML.
