# Safety audit

**Status:** PASSED (fail-closed; follow-up remediation after commit 8951226)

Checks:
- Prohibited imaging/checkpoint extensions absent
- No anon_id / patient_id / case_id CSV columns
- No SynthRAD-style case IDs or train/val hash-like case tokens
- Generic Windows absolute drive-path patterns absent
- Secret/token regex scan clean
- FILE_MANIFEST paths exist; SHA-256 and byte sizes verified
- Manifest checksum verified
- README relative Markdown links resolve
- passed claimed only after audit_finished without crash

Dosimetry inventories remain cohort aggregates only.
