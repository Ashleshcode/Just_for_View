# Dosimetry limitations

- No dose calculation performed in the audited environment.
- `DoseEvaluator` / `GammaAnalyzer` raise `NotImplementedError`.
- No TPS (RayStation/Eclipse/Monaco/other) found installed for the audit host.
- No CT-ED calibration table available.
- Outline masks must not be used as RT structures.
- Do not claim DVH or gamma results exist unless new evidence appears.
