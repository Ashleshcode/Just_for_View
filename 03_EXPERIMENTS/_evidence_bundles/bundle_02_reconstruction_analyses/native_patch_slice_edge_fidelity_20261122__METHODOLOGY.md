# Methodology and Limitations — Slice Edge Fidelity

Machine-readable twin: `artifacts/methodology.json`.

## Scope
Paired axial-slice analysis of existing Protocol A predictions (V1 legacy_resize, native-patch tiled, dense-aux tiled) against reference CT for the 24 validation patients. No new inference.

## Metrics
- **Sharpness:** Sobel gradient MAE/correlation vs CT; mean gradient ratio; FFT high-frequency energy ratio (supporting).
- **Edge fidelity:** Reference-defined edges; 10–90% transition width; peak localisation error; strength ratio to reference (closer to 1 preferred).
- **HU accuracy:** Slice MAE inside mask (reported separately; not a sharpness metric).

## Aggregation and statistics
Slice → patient mean → patient-equal cohort. Paired patient-level bootstrap: 10 000 replicates, seed 42, 14A+10C stratified.

## Limitations
1. Automatic strong-gradient sampling can miss thin structures.
2. High-frequency energy rises with both anatomy and noise.
3. Sharp but displaced edges are not anatomically faithful — localisation is mandatory context.
4. Centre heterogeneity (A vs C) limits cohort-mean interpretation.
5. Flagged patients: matching geometry ≠ matching anatomy.
6. Adjacent-slice consistency is secondary only.

## Non-claims
No clinical benefit, treatment readiness, or model promotion from sharpness alone.
