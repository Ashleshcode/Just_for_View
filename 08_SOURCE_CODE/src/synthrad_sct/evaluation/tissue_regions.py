"""Ground-truth CT HU tissue-region partitions for diagnostic analysis.

These thresholds are research diagnostics, not clinical tissue segmentations.
They are applied inside the patient outline mask only.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Documented HU thresholds (GT CT), used consistently across audits.
AIR_HU_MAX: float = -500.0
SOFT_HU_MIN: float = -500.0
SOFT_HU_MAX: float = 200.0
BONE_HU_MIN: float = 200.0

TISSUE_REGION_THRESHOLDS: dict[str, dict[str, float | str]] = {
    "air": {
        "rule": "gt_hu < -500",
        "hu_max_exclusive": AIR_HU_MAX,
        "note": "air / very low density (approximate)",
    },
    "soft": {
        "rule": "-500 <= gt_hu < 200",
        "hu_min_inclusive": SOFT_HU_MIN,
        "hu_max_exclusive": SOFT_HU_MAX,
        "note": "soft tissue / mixed mid-range (approximate)",
    },
    "bone": {
        "rule": "gt_hu >= 200",
        "hu_min_inclusive": BONE_HU_MIN,
        "note": "bone / high-density (approximate; may include metal/dental)",
    },
}


def tissue_masks_from_gt_ct(gt_hu: np.ndarray, patient_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean tissue masks inside the patient outline."""
    valid = patient_mask.astype(bool)
    gt = gt_hu.astype(np.float32)
    return {
        "air": valid & (gt < AIR_HU_MAX),
        "soft": valid & (gt >= SOFT_HU_MIN) & (gt < SOFT_HU_MAX),
        "bone": valid & (gt >= BONE_HU_MIN),
        "patient": valid,
    }


def region_error_stats(
    pred_hu: np.ndarray,
    gt_hu: np.ndarray,
    patient_mask: np.ndarray,
) -> dict[str, Any]:
    """MAE and signed error (pred-gt) per tissue region for one patient volume."""
    if pred_hu.shape != gt_hu.shape or gt_hu.shape != patient_mask.shape:
        raise ValueError("pred/gt/mask shape mismatch")
    regions = tissue_masks_from_gt_ct(gt_hu, patient_mask)
    out: dict[str, Any] = {"thresholds": TISSUE_REGION_THRESHOLDS}
    for name, mask in regions.items():
        n = int(mask.sum())
        if n == 0:
            out[name] = {
                "n_voxels": 0,
                "fraction_of_patient": 0.0,
                "mae_hu": float("nan"),
                "signed_mean_hu": float("nan"),
                "rmse_hu": float("nan"),
            }
            continue
        diff = pred_hu[mask].astype(np.float64) - gt_hu[mask].astype(np.float64)
        patient_n = max(int(regions["patient"].sum()), 1)
        out[name] = {
            "n_voxels": n,
            "fraction_of_patient": float(n / patient_n),
            "mae_hu": float(np.abs(diff).mean()),
            "signed_mean_hu": float(diff.mean()),
            "rmse_hu": float(np.sqrt(np.mean(diff * diff))),
        }
    return out
