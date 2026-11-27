# Remediation report — public research archive

**Date (UTC):** 2026-11-27  
**Repository:** Ashleshcode/Just_for_View  
**Local clone verified:** `D:/mri_sct_public_review_staging`  
**Starting HEAD:** `e419f7694a7b6900deec464b65518229a4d06a27`  
**HEAD after remediation (unchanged; no commit):** `e419f7694a7b6900deec464b65518229a4d06a27`  
**Branch:** `main`  
**Remote:** `https://github.com/Ashleshcode/Just_for_View.git`

## Phase 0 — preflight

- Confirmed Git root and `origin` point at Ashleshcode/Just_for_View.
- Working tree was clean at start.
- Original research worktrees were not modified.
- No training, inference, checkpoint changes, metric changes, commit, push, or history rewrite.

## Issue status matrix

| Issue | Status | Notes |
|-------|--------|-------|
| Case-level `anon_id` inventories in public dosimetry CSVs | **FIXED** | Replaced with split×centre aggregates; matched dose still **0/134** |
| Other case-level identifiers in the public tree | **FIXED** | Residual scan after remediation: **0 hits** |
| DICOM inventory methodology / hardcoded zeros | **FIXED** | Implemented scanner; labelled-root scan completed |
| Wording implying “no DICOM anywhere” without a signature scan | **FIXED** | Updated; scan JSON published (aggregates only) |
| Overall dosimetry CLASS C | **NOT APPLICABLE / PRESERVED** | Still **CLASS C — NOT READY** |
| V1 config “DRAFT — NOT APPROVED” vs completed run | **FIXED** | Header/comments only; parameters unchanged |
| Missing environment/reproducibility documentation | **FIXED** | Added `ENVIRONMENT_AND_REPRODUCIBILITY.md` (verified pins only) |
| Manifest / SHA reconciliation | **FIXED** | Regenerated; safety auditor verifies hashes/sizes/checksum |
| Safety audit fail-closed + expanded checks | **FIXED** | `audit_public_safety.py` + tests; **PASSED** |
| Commit / push of remediation | **NOT APPLICABLE** | Deferred for explicit approval |

## Privacy remediation (Phase 1)

Replaced:

- `06_DOSIMETRY/readiness_audit_20261127_084803/data_inventory.csv`
- `06_DOSIMETRY/readiness_audit_20261127_084803/anonymised_case_availability.csv`

with **cohort-level** tables keyed by `split` × `center` only.

Preserved aggregate facts:

- train A/C and val A/C counts (64/46/14/10)
- reference CT / MRI / outline-mask presence counts
- V1 sCT present for validation centres only (14+10=24)
- RTSTRUCT/RTPLAN/RTDOSE/REG/PTV-OAR/dose results: 0
- **Matched for CT vs sCT dose: 0/134**

Removed: `anon_id`, case hashes, case-to-file mapping.

No additional risky case-level tables were found beyond these two CSVs (plus a REPORT.md mention, now updated).

## DICOM scanner (Phase 2)

Added:

- `08_SOURCE_CODE/scripts/audit_dicom_inventory.py`
- `08_SOURCE_CODE/tests/test_audit_dicom_inventory.py`
- `06_DOSIMETRY/readiness_audit_20261127_084803/dicom_extension_independent_scan.json`

Real-data scan of the original labelled roots (`<W1|W5>/{data,outputs,docs,downloads}`):

| Metric | Value |
|--------|------:|
| Files examined | 19825 |
| Part-10 DICOM | 0 |
| Non-Part-10 valid DICOM | 0 |
| Class counts | (empty) |
| Scan completed successfully | true |
| Wall time (s) | ~19.4 |

Skip policy includes raw `SynthRAD2025`, checkpoints, caches, and package trees (documented in scanner). Public outputs contain **no** patient names, IDs, UIDs, filenames, or absolute paths.

CLASS C remains justified by missing plans/structures/TPS/CT-ED independently of the DICOM zero-find.

## V1 configuration (Phase 3)

Updated comments/header only in:

`02_MODEL_IMPLEMENTATION/configs/unet_l1_ssim_256_hn_seed42.yaml`

- Labels the file as the archived completed V1 configuration.
- References training report + model-selection dossier.
- Distinguishes obsolete pre-training “DRAFT” status from the completed approved run.
- **No parameter/value changes.**

## Environment documentation (Phase 4)

Added `05_AUDITS_AND_REPRODUCIBILITY/ENVIRONMENT_AND_REPRODUCIBILITY.md` with verified pins from:

- V1 training report (Python 3.11.7, torch 2.6.0+cu124, CUDA 12.4, torchmetrics 1.9.0)
- RBF run manifests (same torch/python/CUDA family)
- Option B auth-flag notes without inventing a lockfile

Explicitly states the archive is **not** fully end-to-end reproducible without external SynthRAD data and local checkpoints. SHA values remain integrity references only.

## Manifest and safety (Phases 5–7)

- Regenerated `FILE_MANIFEST.csv` + `FILE_MANIFEST.sha256.txt`
- Extended auditor: `08_SOURCE_CODE/scripts/audit_public_safety.py`
- Tests: `08_SOURCE_CODE/tests/test_audit_public_safety.py`
- Final safety result: **passed=true**, n_fails=0, fail_closed=true
- Updated `SAFETY_AUDIT_PASSED.md` only after pass
- README / governance / dosimetry docs updated for aggregate-only inventories and DICOM scan outcome

### Tests executed

| Test | Result |
|------|--------|
| `test_audit_dicom_inventory.py` | **9 passed** with temporary local pydicom; final interpreter without committed pydicom: **5 passed, 2 skipped** (pydicom-gated) |
| `test_audit_public_safety.py` | **3 passed** |
| Residual case-ID repository scan | **0 hits** |
| Manifest path/SHA/size verification via safety auditor | **PASS** (`passed=true`, fail-closed) |
| Full historical training suite | **NOT RUN** (by design) |

## Approval and publication

User approved commit, push, and the trimmed `pyproject.toml` excerpt on 2026-11-27.

- Added: `05_AUDITS_AND_REPRODUCIBILITY/pyproject.toml.excerpt`
- Commit and push to `origin/main` performed after that approval.

Original research worktrees were not altered.
