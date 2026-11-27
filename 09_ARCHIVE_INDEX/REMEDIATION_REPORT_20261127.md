# Remediation report — public research archive

**Repository:** Ashleshcode/Just_for_View  
**Local context:** staging clone of the public review archive (absolute path omitted)  
**Branch:** `main`  
**Remote:** `https://github.com/Ashleshcode/Just_for_View.git`

## Git metadata

| Item | Value |
|------|-------|
| Starting HEAD (pre-remediation archive commit) | `e419f7694a7b6900deec464b65518229a4d06a27` |
| Remediation commit on `main` | `89512260e9aa3156ee0363be9487d4655dd501a3` |
| Follow-up remediation (this update) | **Uncommitted** local changes on top of `8951226` |

The earlier draft of this report incorrectly stated that HEAD remained unchanged / that no remediation commit existed. That statement was wrong after `8951226` was created and pushed. This revision corrects the Git metadata.

Conversation-supported publication events:

- User approved commit/push of the first remediation package and the trimmed `pyproject.toml` excerpt; those actions produced `8951226` on `main`.
- This follow-up pass is explicitly **not** committed or pushed (per current task instructions).

## Issue status matrix (cumulative)

| Issue | Status | Notes |
|-------|--------|-------|
| Case-level `anon_id` inventories | **FIXED** | Cohort aggregates; matched dose **0/134** |
| Other case-level identifiers | **FIXED** | Residual scans clean after first remediation; rechecked in follow-up |
| DICOM report contradictions (“scan not completed”) | **FIXED** | REPORT / readiness / summaries aligned to result of record |
| DICOM scan over-claim (no DICOM anywhere) | **FIXED** | Explicit labelled-root scope + exclusions documented |
| Scanner: missing roots silently ignored | **FIXED** | Missing roots recorded by label; completion fails |
| Scanner: traversal errors | **FIXED** | Counted by exception kind; no paths in public JSON |
| Scanner: success == pydicom import | **FIXED** | Success requires roots present, no traversal errors, and pydicom for full classification |
| Scanner: force_read_attempted semantics | **FIXED** | Set only when `dcmread(..., force=True)` is attempted; attempt count recorded |
| Scanner: policy skips vs not-DICOM | **FIXED** | Separate extension/size skip counters |
| Recorded scan JSON numeric result of record | **NOT APPLICABLE / PRESERVED** | 19825 / 0 / 0 / 0 kept; accounting caveat documented |
| Overall dosimetry CLASS C | **NOT APPLICABLE / PRESERVED** | Still **CLASS C — NOT READY** |
| V1 config DRAFT header | **FIXED** | Comments only (prior remediation commit) |
| Environment / pyproject excerpt | **FIXED** | Prior remediation commit |
| Remediation report Git metadata / absolute path | **FIXED** | This revision |
| Safety auditor Windows absolute paths | **FIXED** | Generic `[A-Z]:/` / `[A-Z]:\` detector + regression test |
| Manifest / safety after follow-up | see verification section | Regenerated after this pass |
| Commit/push of this follow-up | **NOT APPLICABLE** | Forbidden by current task |

## DICOM result of record (labelled roots)

From `06_DOSIMETRY/readiness_audit_20261127_084803/dicom_extension_independent_scan.json`:

| Metric | Value |
|--------|------:|
| Files examined | 19825 |
| Part-10 DICOM | 0 |
| Valid non-Part-10 DICOM | 0 |
| Unreadable files | 0 |
| pydicom available | true |
| Scan completed successfully (recorded) | true |

**Scope:** `<W1|W5>/{data,outputs,docs,downloads}` with directory-skip policy (includes `SynthRAD2025`, checkpoints, caches, etc.). Not a machine-wide proof of DICOM absence.

## Follow-up code / tests

- Updated `08_SOURCE_CODE/scripts/audit_dicom_inventory.py`
- Updated `08_SOURCE_CODE/scripts/audit_public_safety.py`
- Expanded `08_SOURCE_CODE/tests/test_audit_dicom_inventory.py`
- Expanded `08_SOURCE_CODE/tests/test_audit_public_safety.py`

## Verification (this follow-up)

Filled in after the verification commands in the same work session:

| Check | Result |
|-------|--------|
| Synthetic DICOM + safety unit tests | **14 passed** (with temporary local pydicom for gated tests) |
| Public safety audit | **PASSED** (passed=true, udit_finished=true, n_fails=0) |
| Manifest refresh + hash/size verification | **PASS** via safety auditor after regenerating FILE_MANIFEST |
| Dosimetry CSVs remain aggregate-only | **PASS** (split/center counts only; no anon_id) |
| Residual case-IDs / absolute Windows paths | **PASS** (0 case-ID hits; 0 absolute drive paths in public tree text) |

Original research worktrees, datasets, checkpoints, training configs, metrics, and historical experiment report bodies were not modified for scientific content.
