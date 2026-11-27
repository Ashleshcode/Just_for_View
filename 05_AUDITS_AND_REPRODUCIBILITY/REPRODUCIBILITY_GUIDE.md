# Reproducibility guide (public)

1. Obtain SynthRAD2025 Task 1 HN data under challenge terms (not in this repo).
2. Use centres A/C only; honour centre D exclusion.
3. Recreate seed-42 split with project splitting utilities.
4. Install dependencies from the source project environment specs if present in `08_SOURCE_CODE` supporting files.
5. Train/eval using published configs; compare metrics with Protocol A definitions in code.
6. Checkpoint binaries are **not** provided — only hashes for integrity when you have local weights.
7. Do not interpret aggregate tables as permission to redistribute patient-level outputs.
