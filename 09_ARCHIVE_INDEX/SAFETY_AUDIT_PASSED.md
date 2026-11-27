# Safety audit

**Status:** PASSED (automated allowlist + content scans)

Checks performed before publication:
- Prohibited imaging/checkpoint extensions absent
- No SynthRAD-style case ID patterns (`1HNA***/1HNC***`) remaining in text artefacts
- No `patient_id` CSV columns
- Absolute local worktree/username path patterns scrubbed
- Secret/token regex scan clean
- FILE_MANIFEST.csv paths exist; SHA-256 verified
- README relative links resolve

Excluded by policy (see EXCLUDED_MATERIAL_SUMMARY.md): raw volumes, checkpoints, patient-level CSVs, secrets, large ZIPs, unreviewed clinical figures.
