# Dosimetry readiness — QA checklist

**Audit timestamp:** 20261127_084803  
**Purpose:** Gatekeeping before expert-supervised CT vs sCT dose recalculation.  
**Rule:** Check boxes only when evidence exists; this audit found most items unmet.

## A. Data identity

- [ ] Case list limited to centres A/C, authorised splits only  
- [ ] Sealed test not used (or written waiver on file)  
- [ ] Reference CT present and hash-recorded  
- [ ] Frozen V1 sCT present with checkpoint SHA `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164` verified from provenance  
- [ ] No PHI in shared audit tables  

## B. Structures and plan

- [ ] DICOM RTSTRUCT (or TPS structures) present — **currently FAIL**  
- [ ] PTV and required OARs named and approved — **currently FAIL**  
- [ ] `mask.mha` explicitly **not** used as RTSTRUCT — policy  
- [ ] DICOM RTPLAN / TPS plan present — **currently FAIL**  
- [ ] Plan parameters frozen between CT and sCT dose legs  

## C. Geometry / registration

- [ ] FoR / registration object documented  
- [ ] Registration uncertainty documented or explicitly unknown  
- [ ] Contours usable on both CT and sCT density images  
- [ ] Research registration QC reviewed (val-24 PASS_GEOMETRY ≠ dose certification)  

## D. TPS and calibration

- [ ] Commissioned TPS / photon algorithm available — **currently FAIL**  
- [ ] CT-ED / density calibration applicable and approved — **currently FAIL**  
- [ ] Calculation grid and algorithm settings recorded  

## E. Comparison design

- [ ] DVH metric list agreed  
- [ ] Spatial / gamma criteria agreed **by medical physicist** (no invented thresholds)  
- [ ] Output archival path and provenance template ready  

## F. Sign-off

- [ ] Medical physicist name / date / signature  
- [ ] Secondary checker (if required by local policy)  

**Audit result against this checklist:** prerequisites for supervised dose calculation are **not** met (see REPORT.md classification **C**).
