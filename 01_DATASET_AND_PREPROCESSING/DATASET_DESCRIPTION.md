# Dataset description

- **Source challenge:** SynthRAD2025 Task 1 (MRI→CT), Head & Neck subset.
- **Permitted research centres in this project:** A and C.
- **Excluded:** Centre D (licensing restrictions) unless explicitly re-enabled under governance (not done for this public archive).
- **Packaging observed in research trees:** per-case `{mr,ct,mask}.mha` (MetaImage). **Raw volumes are not published here.**

## Mask semantics (critical)

`mask.mha` is a **dilated body-outline / patient exterior label** used for training/eval masking.  
It is **not** a DICOM RTSTRUCT and does **not** provide PTV or OAR contours.
