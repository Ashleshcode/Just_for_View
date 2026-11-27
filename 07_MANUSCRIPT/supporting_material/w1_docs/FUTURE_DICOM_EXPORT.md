# Future work — sCT → DICOM CT series export

**Status:** FUTURE WORK (do not block the Pix2Pix baseline)

## Research output today

```text
MRI → trained Pix2Pix → sCT volume (HU)
```

Stored primarily as geometry-preserving **MHA** (and internal NumPy/NPZ during training).

## Planned physical / clinical-adjacent workflow

```text
sCT volume (HU, with spacing/origin/direction)
  → DICOM CT Series (multi-slice)
  → PACS / radiology viewer compatible representation
  → radiology-film style printing of selected slices
```

## Requirements for the future exporter

- Export a **DICOM CT SERIES**, not a single image file.
- Preserve:
  - voxel spacing
  - image dimensions
  - orientation / direction
  - axial slice ordering
  - spatial position / geometry (origin / Image Position Patient as appropriate)
- Use synthetic-study metadata (synthetic Accession/Study UIDs, clear Series Description).
- **Do not** falsely identify the study as an acquired clinical CT.
- Label as synthetic / AI-generated where DICOM and display conventions allow.

## Suggested extension point (not implemented yet)

```text
src/synthrad_sct/export/dicom_ct.py  →  class SyntheticCTDicomExporter
scripts/export_dicom_ct.py
```

Inputs: `sct.mha` (or array + geometry metadata) + patient/case ID.  
Outputs: directory of `.dcm` instances forming one CT series.

## Non-goals for now

- No PACS integration
- No dose DICOM (RTDOSE)
- No claim of clinical validation
