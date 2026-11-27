# Future uncertainty estimation

Ground-truth spatial error heatmaps require CT and are **evaluation-only**.

MRI-only deployment flow:

```text
MRI → trained model → sCT   (+ optional future uncertainty/confidence)
```

Candidate future methods (not implemented):

- MC dropout  
- Deep ensembles  
- Heteroscedastic prediction  
- Diffusion-derived uncertainty  

Interface stub: `src/synthrad_sct/inference/uncertainty.py`.

**Never** present uncertainty as a ground-truth error map.
