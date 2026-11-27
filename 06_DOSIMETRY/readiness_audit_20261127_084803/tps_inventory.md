# TPS inventory (read-only)

**Audit timestamp:** 20261127_084803  
**Hosts scanned (path existence / PATH only):** local Windows project machine  
**Actions not performed:** TPS launch, plan open, dose calc, config edit

## Clinical TPS packages

| System | Installed / on PATH | Documented in project | Commissioned photon algorithm documented |
|--------|---------------------|------------------------|------------------------------------------|
| RayStation | NOT FOUND | NOT FOUND | NOT AVAILABLE |
| Eclipse (Varian) | NOT FOUND | NOT FOUND | NOT AVAILABLE |
| Monaco (Elekta) | NOT FOUND | NOT FOUND | NOT AVAILABLE |
| Pinnacle / TomoTherapy / other commercial TPS | NOT FOUND | NOT FOUND | NOT AVAILABLE |

Search: host Program Files directories and top-level product folders on the audit machine; `Get-Command` for RayStation/eclipse/monaco (absolute drive paths omitted from this public report).

## Research dose tooling in repo

| Component | Path | Status |
|-----------|------|--------|
| `DoseEvaluator` | `src/synthrad_sct/dosimetry/evaluator.py` | Stub — raises `NotImplementedError` |
| `dose.py` re-export | `src/synthrad_sct/dose.py` | Re-exports stub only |
| `GammaAnalyzer` | `src/synthrad_sct/evaluation/gamma.py` | Stub — raises `NotImplementedError` |
| DICOM CT exporter | `docs/FUTURE_DICOM_EXPORT.md` | FUTURE WORK — not implemented; explicitly no RTDOSE |

## CT-to-electron-density (CT-ED) calibration

| Item | Status |
|------|--------|
| Clinical CT-ED / HU-to-mass-density table for a commissioned TPS | **NOT AVAILABLE** |
| Scanner-specific calibration curve files in research data dirs | **NOT AVAILABLE** |
| Image-domain “HU calibration” reports (bone intensity audits) | Present as **research HU intensity audits only** — not a TPS density calibration |
| Applicable centre A / C clinical density tables | **NOT AVAILABLE** |

## Classification

**TPS / commissioned dose engine:** NOT AVAILABLE  
**CT-ED calibration for photon dose calc:** NOT AVAILABLE  

No TPS was launched or modified during this audit.
