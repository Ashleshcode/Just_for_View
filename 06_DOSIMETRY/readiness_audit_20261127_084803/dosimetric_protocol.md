# Draft dosimetric protocol (non-clinical; no acceptance thresholds invented)

**Audit timestamp:** 20261127_084803  
**Selected image model (reference):** Frozen V1 full-FOV U-Net  
**Checkpoint SHA256 (from freeze / eval provenance docs only; checkpoint bytes not accessed):** `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164`  
**Scope:** SynthRAD2025 Task 1 HN, centres A and C; sealed test excluded until unsealed under separate protocol.

This draft defines **what to measure and how to organise work** once prerequisites exist.  
**It does not set clinical pass/fail dose tolerances.** All numeric acceptance criteria must be supplied and signed by a responsible medical physicist.

---

## 1. CT versus sCT dose recalculation workflow (draft)

**Preconditions (all must be true before calculation):**

1. Expert-approved pairing of reference CT and frozen-V1 sCT for each case (SHA-linked predictions).  
2. DICOM RTSTRUCT and RTPLAN (or TPS-native plan) with documented FoR relationship to the reference CT.  
3. Commissioned photon dose algorithm + applicable CT-ED / density calibration for the HU scale in use.  
4. Medical physicist approval to run recalculation (see `qa_checklist.md`).  
5. sCT available as TPS-importable CT-like series **or** native import path validated by physics (exporter currently FUTURE only).

**Proposed sequence (when unblocked):**

1. **Import / associate** reference CT + structures + plan in the commissioned TPS (or validated research dose engine).  
2. **QA geometry:** confirm FoR / registration; document residual uncertainty; do not proceed if FoR chain fails.  
3. **Calculate dose on reference CT** with fixed plan parameters (beams, MU, energy, calculation grid).  
4. **Swap density image to sCT** (same grid / FoR as approved); **recalculate dose** with **identical** plan and algorithm settings.  
5. **Export** both dose distributions (preferably DICOM RTDOSE) and DVH for PTV/OARs.  
6. **Compare** DVH metrics and spatial dose (sections 2–3) under physicist-defined criteria.  
7. **Archive** inputs, algorithm version, CT-ED table ID, grid, and hashes in a run provenance file.

**Hard rules:**

- Do not edit beams between CT and sCT legs.  
- Do not use `mask.mha` as RTSTRUCT.  
- Do not invent gamma/DVH pass rates.  
- Sealed test cases remain out of scope until separately authorised.

---

## 2. DVH metrics specification (names only; thresholds TBD by physics)

Report, for each structure approved for analysis:

| Structure class | Metrics to extract (values compared CT-dose vs sCT-dose) | Acceptance |
|-----------------|----------------------------------------------------------|------------|
| PTV / CTV (as labelled clinically) | D98, D95, D50, D2, Dmean; optionally V95% / V100% of prescription | **TBD — medical physicist** |
| Serial OARs (e.g. spinal cord, brainstem — if contoured) | Dmax / D0.03cc / D1cc as applicable per local protocol | **TBD — medical physicist** |
| Parallel OARs (e.g. parotids — if contoured) | Dmean; volume receiving clinically relevant dose levels | **TBD — medical physicist** |
| Global | Plan prescription dose / normalisation point consistency between legs | Must match by construction |

Differences may be reported as absolute (Gy) and relative (% of prescription).  
**No default numerical gate is stated in this audit.**

---

## 3. Spatial dose comparison specification

| Analysis | Description | Criteria |
|----------|-------------|----------|
| Dose difference map | sCT_dose − CT_dose on common grid | Display + summary stats; **pass criteria TBD** |
| Gamma analysis | Dose percent / DTA as configured by physics (toolkit stub mentions illustrative 3%/3 mm defaults in code comments only) | **TBD — medical physicist**; implementation currently NotImplemented |
| VOI-restricted gamma | Gamma inside PTV and outside PTV / in OARs | **TBD** |
| Hot/cold spot localisation | Overlay of largest discrepancies on anatomy | Qualitative review required |

Code stubs (`GammaAnalyzer`, `DoseEvaluator`) must be replaced or bypassed by a **validated** engine before any result is reported.

---

## 4. Registration QA checklist (pre-dose)

See also `qa_checklist.md`. Minimum documentation before dose legs:

- [ ] FoR UID / transform chain recorded (DICOM REG or TPS registration report)  
- [ ] Visual review of CT–MR or CT–sCT overlays at superior / mid / inferior  
- [ ] Residual uncertainty estimate **or** explicit statement that uncertainty is unknown  
- [ ] Confirmation that RTSTRUCT voxels map correctly on the density image used for each leg  
- [ ] Statement that research `PASS_GEOMETRY` alone is insufficient certification for clinical RT FoR  

---

## 5. CT-density calibration requirements

Before photon dose calculation:

1. Identify the **commissioned CT-ED or HU-to-mass-density table** ID used by the TPS algorithm.  
2. Confirm research / exported HU are on a scale compatible with that table (or apply a physics-approved remapping).  
3. Record scanner / reconstruction assumptions for centres A and C if clinical calibration differs by centre.  
4. Do **not** treat bone-intensity research audits as a substitute CT-ED commission.  
5. Freeze and hash the density table artefact used for both CT and sCT legs.

---

## 6. Medical physicist approval checklist

Gate items before any supervised calculation:

- [ ] Clinical / research governance approval for using these cases  
- [ ] TPS / algorithm version confirmed commissioned for the beam quality  
- [ ] CT-ED table approved for this HU source  
- [ ] Structures and plan provenance verified  
- [ ] Frozen V1 sCT SHA verified against `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164`  
- [ ] Registration / FoR QA completed and signed  
- [ ] Comparison metrics and **numeric acceptance criteria** written and signed (not taken from this draft)  
- [ ] Sealed test exclusion confirmed or separately waived in writing  

**Until the above are complete, the project remains classification C (not ready).**
