# Future Protocol A validation evaluation checklist

## NOT AUTHORISED

This checklist is documentation only. Completing items here does **not** authorise evaluation or training.

- [ ] User explicitly authorises validation evaluation for named arms.
- [ ] Set `OPTION_B_VALIDATION_EVAL_AUTHORISED=1` only under that authorisation (not during coding tasks).
- [ ] Confirm `--split val` / validation only (never test).
- [ ] Confirm frozen cohort declaration n=24 (14A+10C); do not regenerate split.
- [ ] Confirm each Option B run has `run_manifest.json` + `checkpoints/epoch_12_primary.pt`.
- [ ] Unique new output directory per arm evaluation (no overwrite).
- [ ] Evaluate M0-101, M0-202, and candidate arm(s) to complete G5 inputs.
- [ ] Resolve **high-HU support threshold** user decision before treating G5 as scientifically closed.
- [ ] Confirm common-support definition (arm∩M0 vs all-3) with the user.
- [ ] Keep G4 documentation-only; do not use it as a C gate.
- [ ] C still requires existing G5 gate artefact **and** separate training authorisation — evaluation artefacts alone are insufficient.
- [ ] No clinical / dosimetric / external-cohort claims in reports.

**Status after this coding task:** NOT AUTHORISED — no real-data evaluation performed.
