# Limitations

- This is a **research prototype**, not a clinically validated system.
- It must **not** be described as ready for clinical use, as replacing CT, or as guaranteeing dose accuracy.
- **Spatial error heatmaps** require ground-truth CT and are for development/validation/testing only.
- MRI-only inference produces sCT **without** a true error map.
- Future uncertainty maps are a **separate** research branch and must not be labeled as error maps.
- `DoseEvaluator` / `GammaAnalyzer` raise `NotImplementedError`; no gamma or DVH results are fabricated.
- Internal image metrics are **not** claimed identical to the official SynthRAD2025 evaluator unless verified in `challenge_metrics.py`.
- Domain shift across scanners/centers can degrade performance; Center D usage is licensing-restricted.
