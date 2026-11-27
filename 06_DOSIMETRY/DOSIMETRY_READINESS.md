# Dosimetry readiness

Latest audit (`readiness_audit_20261127_084803/`):

**Classification C — NOT READY** for expert-supervised patient-specific dose calculation.

Available: research CT/MRI MHA and validation V1 sCT predictions (not published here).  
Missing: DICOM RTSTRUCT/RTPLAN/RTDOSE, PTV/OAR, clinical TPS, CT-ED calibration.

Registration geometry PASS ≠ dose-grade registration certification.

## Inventory privacy / DICOM scan notes

- Availability CSVs are **split×centre aggregates** (no case-level IDs).
- Prior inventory recorded **0** files with the `.dcm` extension.
- Extension-independent labelled-root scan (**result of record** in `readiness_audit_20261127_084803/dicom_extension_independent_scan.json`):
  - **19825** files examined
  - **0** Part-10 DICOM
  - **0** valid non-Part-10 DICOM datasets
  - **0** unreadable files
  - pydicom available
  - scan completed successfully according to the recorded result
- **Scope:** labelled roots `<W1|W5>/{data,outputs,docs,downloads}` after directory-skip policy (includes skipping raw `SynthRAD2025`, checkpoints, caches). Does **not** prove absence of DICOM outside those roots or among non-candidate file classes.
- Classification remains **C — NOT READY** due to missing plans/structures/TPS/CT-ED independently of the DICOM inventory.
