# Research timeline (verified spine)

Dates refer to report/run timestamps in the five worktrees. See also `05_AUDITS_AND_REPRODUCIBILITY/_master_indexes/`.

| Period | Phase | Outcome (as evidenced) |
|--------|-------|-------------------------|
| 2026-10 early | Pix2Pix HN baseline + bone-weighted / adaptive / dense-aux lineages | Historical; not final reference |
| 2026-10-14/15 | Training readiness for U-Net L1 / L1+SSIM | Specs and gates drafted |
| 2026-10-17 | **V1** full-FOV U-Net L1+SSIM training | best_mae epoch 72; SHA recorded |
| 2026-10-18 | Model selection dossier | **V1 selected** as image reference |
| 2026-10-19/20 | 2.5D and A1 dense-guide vs V1 | Comparators on native validation |
| 2026-10-28 | Edge-aware trial (W3) | Edge/sharpness experiments |
| 2026-11-12 | Feature-analysis integration review (W4→W1 reports) | Analysis tooling alignment |
| 2026-11-21/22 | Native-patch U-Net + dense-aux (W5) | Protocol A comparisons; not promoted over V1 |
| 2026-11-24/25 | Option B occupancy/intensity pilot | M0-101, M0-202, A-101, B-101 trained (12 ep); **C-101 never launched**; G5 did not approve A/B |
| 2026-11-26 | Option B seed-null audit | Seed-control caveats; stages 2–3 incomplete |
| 2026-11-26 | Residual bone refiner RBF-301..303 | **NOT_ACCEPTED** (soft-tissue guardrails) |
| 2026-11-26 | Bone-core refinement BCR-401..405 | **NOT_ACCEPTED**; V1 remains fallback |
| 2026-11-27 | Dosimetry readiness audit | **Class C — NOT READY** |

**Test-set note:** Frozen split includes 22 test cases. Prior internal Protocol A / post-hoc analyses have used test data historically. Latest refiner evals document `test_accessed: false`, but the test cohort must **not** be described as pristine/independently sealed.
