# Geometry readiness (Stage 3)

**Audit timestamp:** 20261127_084803  
**Actions not performed:** registration, resampling, dose calc, sealed-test access

## Physical coordinate systems (research MHA)

| Volume | Format | Geometry source | Notes |
|--------|--------|-----------------|-------|
| Reference CT | `ct.mha` | SimpleITK spacing / origin / direction (LPS) | Present for all inventorable train+val cases (n=134) |
| MRI | `mr.mha` | Same MHA geometry metadata | Paired with CT in challenge packaging |
| Outline mask | `mask.mha` | Same grid as packaged volumes | **Not** RTSTRUCT / PTV / OAR |
| V1 sCT (val) | `*_sct.mha` | Written on CT geometry in prior validation evals (provenance) | n=24 val; arrays not re-read this audit |

Registration QC (`outputs/reports/registration_qc_validation24_corrected`):

- Cohort: seed42 validation n=24 (A=14, C=10)
- Geometry status: **PASS_GEOMETRY = 24 / 24**; FLAG = 0
- Explicit disclaimer: geometry pass **≠** full registration certification
- `certifies_full_registration`: **false**
- Visual policy: human review still required
- Test set used: **false**

## RTSTRUCT in CT and sCT frames

| Question | Finding |
|----------|---------|
| Can DICOM RTSTRUCT contours be used on reference CT? | **BLOCKED** — no RTSTRUCT files present |
| Can the same contours be used on sCT without new registration? | **Not assessable** — no RTSTRUCT; if plans/structures were acquired on clinical DICOM CT FoR, research MHA FoR linkage is undocumented |
| Shared frame of reference (DICOM FoR UID) CT ↔ sCT ↔ RT? | **NOT AVAILABLE** — volumes are MHA; no DICOM FoR UIDs in research pack for RT linkage |
| Is registration required for dose recalculation? | **Likely yes for any clinical DICOM RT** brought from outside; **within challenge MHA pair**, CT/MR/sCT are packaged as co-registered grids, but that does **not** substitute for RT structure FoR QA |
| Is registration uncertainty documented for dose use? | **PARTIAL** — image registration QC exists for val-24; **does not** quantify residual uncertainty for dosimetry; no DICOM REG object |

## Missing geometry that prevents dose recalculation

1. **No RTSTRUCT** → no PTV/OAR in a TPS-importable form.  
2. **No RTPLAN** → no beam geometry / MU / energy / isocentre for recalculation.  
3. **No DICOM REG / FoR chain** linking clinical RT objects (if obtained later) to research MHA CT/sCT.  
4. **No commissioned CT-ED table** tied to the density model a TPS would use for these HU.  
5. Outline `mask.mha` must **not** be used as a substitute structure set.

## Classification

**Geometry for image-domain CT↔sCT comparison (val MHA):** PARTIAL (QC PASS_GEOMETRY; not dose-certified)  
**Geometry for CT vs sCT dose recalculation with clinical RT:** **BLOCKED**
