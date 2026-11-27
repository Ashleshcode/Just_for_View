# Experiment register (public summary)

Full machine-readable rows (sanitised) also appear under `05_AUDITS_AND_REPRODUCIBILITY/_master_indexes/`.  
**Weights are not included**; SHA strings identify artefacts without publishing binaries.

| Experiment | Worktree | Seeds / run | Eval cohort | Decision |
|------------|----------|-------------|-------------|----------|
| Pix2Pix HN baseline | W1 | seed 42; run `20261009_084905_pix2pix_256_hn_seed42` | historical reports | Historical baseline |
| Bone-weighted / adaptive / dense-aux Pix2Pix | W1 | seed 42 families | historical | Historical; not final reference |
| **Frozen V1 U-Net L1+SSIM** | W1 | seed 42; `20261017_133339_...`; ep72 | val (+ later Protocol A) | **ACCEPTED as image reference** |
| A1 dense-guide / 2.5D | W1 | seed 42 | native val n=24 | Comparators |
| Edge-aware | W3/W1 reports | trial 2026-10-28 | Protocol A extracts | Exploratory |
| Native-patch U-Net ± dense-aux | W5 | seed 42 | Protocol A val | Not promoted over V1 |
| Option B M0-101, M0-202, A-101, B-101 | W5 | 12 epochs | val n=24 | **G5: do not progress**; A/B failed full-pass |
| Option B C-101 | W5 | — | — | **NOT LAUNCHED** |
| Option B seed-null audit | W5 | — | val | Partial; seed-variation caveats |
| RBF-301..303 | W5 | 301–303; 12 ep | val n=24 exploratory | **NOT_ACCEPTED** (5/8; soft leakage) |
| BCR-401..405 | W5 | 401–405; 12 ep | val n=24 exploratory | **NOT_ACCEPTED**; fallback V1 |

V1 checkpoint SHA-256: `7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164`
