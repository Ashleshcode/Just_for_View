# HN MRI-to-sCT dosimetry readiness audit

**Report ID:** dosimetry_readiness_audit_20261127_084803  
**Generated (UTC):** 2026-11-27T03:21:14Z  
**Mode:** READ-ONLY (no training, inference, registration, dose calculation, checkpoint byte access, sealed-test access, or Git changes)  
**Project roots:** `<W1>`, `<W5>`  
**Selected model:** Frozen V1 full-FOV U-Net  
**Checkpoint SHA256 (documentation / eval provenance only):** `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164`  
**Research scope:** SynthRAD2025 Task 1 Head & Neck, centres A and C; sealed test not accessed

---

## Executive verdict

**Classification: C — Not ready** because required **plans, structures, and TPS / CT-ED calibration** are missing.

Image-domain CT and validation sCT volumes exist for research comparison, but **no path to expert-supervised dose recalculation is open** without external clinical RT objects and a commissioned dose engine.

---

## Stage 1 — Inventory summary

| Item | Availability | Count / note |
|------|--------------|--------------|
| 1. Reference CT images | **PASS** (research MHA) | 134/134 train+val `ct.mha`; sealed test n=22 **not accessed** |
| 2. V1 sCT images | **PARTIAL** | n=24 validation `*_sct.mha` with provenance SHA = frozen V1; train sCT absent; `val_best_mae_epoch70` is epoch-labelled differently — not treated as certified V1 |
| 3. DICOM RTSTRUCT | **NOT AVAILABLE** | Prior inventory: 0 .dcm. Extension-independent labelled-root scan completed (19825 files; 0 Part-10; 0 non-Part-10 valid; 0 unreadable; pydicom available). mask.mha is outline only (**not** RTSTRUCT). Scope-limited — see dicom_extension_independent_scan.json. |
| 4. DICOM RTPLAN | **NOT AVAILABLE** | Prior inventory: 0 .dcm. Labelled-root signature/header scan completed: 0 DICOM datasets verified (scope-limited). |
| 5. DICOM RTDOSE | **NOT AVAILABLE** | Prior inventory: 0 .dcm. Labelled-root scan completed: 0 DICOM datasets; DoseEvaluator NotImplemented. |
| 6. Spatial registration objects | **PARTIAL** | No DICOM REG; val-24 MHA geometry QC exists (`PASS_GEOMETRY` 24/24; does not certify full registration) |
| 7. PTV / OAR contours | **NOT AVAILABLE** | No RT structure sets |
| 8. Existing dose-calculation results | **NOT AVAILABLE** | No RTDOSE / DVH / gamma results; stubs only |

DICOM PHI: **not published**. Inventory tables are **cohort-level aggregates only** (no case-level IDs).

DICOM scan (result of record): Zero files with the .dcm extension were recorded by the previous inventory. An extension-independent signature/header scan of the labelled roots completed successfully with pydicom available: **19825** files examined; **0** Part-10 DICOM; **0** valid non-Part-10 DICOM datasets; **0** unreadable files. This does **not** prove that no DICOM exists outside those labelled roots, skipped directory names (including raw SynthRAD2025), or non-candidate file classes. See dicom_extension_independent_scan.json.

Supporting files: `data_inventory.csv` (aggregate), `anonymised_case_availability.csv` (aggregate), `dicom_rt_inventory.csv`, `sct_prediction_inventory.json`.

---

## Stage 2 — TPS inventory

See `tps_inventory.md`.

| Prerequisite | Status |
|--------------|--------|
| RayStation / Eclipse / Monaco / other clinical TPS installed | **NOT AVAILABLE** |
| Commissioned photon dose algorithm documented | **NOT AVAILABLE** |
| Applicable CT-to-electron-density calibration | **NOT AVAILABLE** |

---

## Stage 3 — Geometry

See `geometry_readiness.md`.

- CT/sCT research volumes use MHA spacing/origin/direction; val QC reports geometry pass for n=24.  
- RTSTRUCT cannot be applied: **absent**.  
- Registration for dose: **required and undocumented** for any future clinical DICOM RT linkage.  
- Missing FoR/RT/plan/calibration **prevents** dose recalculation.

---

## Stage 4 — Readiness matrix

### Prerequisite classes

| Prerequisite | Class |
|--------------|-------|
| Reference CT (train+val MHA) | **PASS** |
| Frozen V1 sCT (validation, SHA-linked) | **PARTIAL** (val only; train absent; per-case path mapping suppressed) |
| DICOM RTSTRUCT / PTV-OAR | **NOT AVAILABLE** |
| DICOM RTPLAN | **NOT AVAILABLE** |
| DICOM RTDOSE / prior dose results | **NOT AVAILABLE** |
| DICOM REG / dose-grade registration QA | **BLOCKED** / **PARTIAL** (image QC only) |
| Clinical TPS + commissioned algorithm | **NOT AVAILABLE** |
| CT-ED calibration | **NOT AVAILABLE** |
| Matched CT+sCT+plan+structures for dose | **BLOCKED** |

### Matched-case availability (cohort aggregate)

`anonymised_case_availability.csv` — cohort-level counts by split×centre (no case IDs).  
**Matched for CT vs sCT dose:** **0 / 134** (blocked by missing RT + TPS).

### Overall

| Option | Selected |
|--------|----------|
| A. Ready for expert-supervised dose calculation | No |
| B. Ready after specifically named blockers | No — blockers are foundational absences, not minor gaps |
| **C. Not ready** (plans, structures, or TPS missing) | **YES** |

**Named blockers if pursuing B later (not currently “ready after”):**  
1. Obtain authorised RTSTRUCT + RTPLAN (and preferably reference RTDOSE) with FoR to CT.  
2. Install/access commissioned TPS (or validated dose engine) + CT-ED table.  
3. Export or import SHA-linked frozen V1 sCT into that engine.  
4. Complete registration QA and physicist-signed metric criteria.

---

## Stage 5 — Draft protocol

See `dosimetric_protocol.md` and `qa_checklist.md`.  
Workflow, DVH metric **names**, spatial comparison **methods**, registration QA, CT-density requirements, and physicist approval gates are drafted.  
**No clinical acceptance thresholds were invented.**

---

## Provenance

`provenance_manifest.json` lists artefact hashes for this audit directory.  
Checkpoint files were **not** opened; SHA quoted from prior freeze / evaluation provenance documents only.
