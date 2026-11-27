# Unresolved items / scientific blockers

## 1. G5 high-HU support threshold — **USER DECISION REQUIRED**

Amended Option B decision rules require ≥1 **supported** high-HU bias bin with patient support for intensity signal B.

The existing G5 harness only checks that bias-bin **keys are present** in the pre-aggregated metric dict. **No numeric minimum** (voxels per patient, patients per bin, or fraction of reference bone) is frozen.

**This coding task did not invent a threshold.** Status string: see `HIGH_HU_SUPPORT_RULE_STATUS` in `constants.py`.

Until the user freezes a number (or explicitly accepts key-presence-only), scientific G5 closure for real validation remains blocked even after authorised evaluation runs.

## 2. Authorised real-data path not executed

By design. Real validation volumes, epoch-12 checkpoints, and CUDA were not opened. End-to-end correctness on real data is unproven.

## 3. Common-support set definition across three models

Harness expects pre-aggregated `common_cond_mae` / `common_support_fraction`. This pipeline implements **arm ∩ M0-101** common detection (decision-doc pairwise). Historical three-model “all-3 common” audits differ. Confirm which set is binding for Option B G5 before real runs.

## 4. Sparse-edge NaNs on tiny synthetics

G4 may return `NOT_EVALUABLE` when edge/through-plane columns are non-finite. Real validation volumes are expected to provide support; still, missingness must fail closed rather than invent zeros.
