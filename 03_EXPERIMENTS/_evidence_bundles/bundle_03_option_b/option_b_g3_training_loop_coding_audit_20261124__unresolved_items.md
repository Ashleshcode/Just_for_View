# Unresolved / notes

1. **Real-data draw digests** are not generated in this task (by design). First authorised seed-101 run will create the immutable reference.  
2. **Full YAML `_base` chain** in the authorised entrypath prefers `load_config` when available; shallow merge remains for dry-validate. If `load_config` fails on a partial tree, authorised runs should use the project’s standard config loader paths.  
3. **AMP** is enabled only when device is CUDA in the authorised path; synthetic tests force CPU/no-AMP.  
4. No design ambiguity blocked G3 completion under the safety boundary.
