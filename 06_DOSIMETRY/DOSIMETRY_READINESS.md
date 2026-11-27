# Dosimetry readiness

Latest audit (`readiness_audit_20261127_084803/`):

**Classification C — NOT READY** for expert-supervised patient-specific dose calculation.

Available: research CT/MRI MHA and validation V1 sCT predictions (not published here).  
Missing: DICOM RTSTRUCT/RTPLAN/RTDOSE, PTV/OAR, clinical TPS, CT-ED calibration.

Registration geometry PASS ≠ dose-grade registration certification.

## Inventory privacy / DICOM scan notes (2026-11-27 remediation)

- Availability CSVs are **split×centre aggregates** (no case-level IDs).
- Zero files with the `.dcm` extension were recorded by the previous inventory. An extension-independent DICOM signature/header scan completed on labelled roots with **0** DICOM datasets verified.
- Classification remains **C — NOT READY** due to missing plans/structures/TPS/CT-ED independently of the DICOM scan gap.

