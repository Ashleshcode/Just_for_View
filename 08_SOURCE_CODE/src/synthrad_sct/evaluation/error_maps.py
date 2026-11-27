"""Ground-truth-based spatial error maps.

CRITICAL
--------
These maps require a ground-truth CT:

    error_map = |CT_HU - sCT_HU|

They are a **research-time spatial error analysis** feature for
validation/test when paired CT exists.

They are NOT:
- clinical uncertainty maps
- deployment error maps
- ground-truth-free error estimates

MRI-only inference must not invent an error map.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def spatial_error_map(
    pred_hu: np.ndarray,
    gt_hu: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute absolute HU error volume masked to the patient outline."""
    if pred_hu.shape != gt_hu.shape or gt_hu.shape != mask.shape:
        raise ValueError("Prediction, ground-truth CT, and mask must share shape")
    error = np.abs(pred_hu.astype(np.float32) - gt_hu.astype(np.float32))
    valid = mask.astype(bool)
    error[~valid] = 0.0
    values = error[valid]
    if values.size == 0:
        raise ValueError("Empty mask for spatial error map")
    summary = {
        "mean_error_hu": float(values.mean()),
        "median_error_hu": float(np.median(values)),
        "p95_error_hu": float(np.percentile(values, 95)),
        "max_error_hu": float(values.max()),
    }
    return error.astype(np.float32), summary


def worst_error_slices(error: np.ndarray, mask: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
    """Rank axial slices by mean masked absolute error."""
    scores: list[dict[str, Any]] = []
    for z in range(error.shape[0]):
        valid = mask[z].astype(bool)
        if not valid.any():
            continue
        scores.append({"slice_index": z, "mean_error_hu": float(error[z][valid].mean())})
    scores.sort(key=lambda r: r["mean_error_hu"], reverse=True)
    return scores[:top_k]


def best_error_slices(error: np.ndarray, mask: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
    scores: list[dict[str, Any]] = []
    for z in range(error.shape[0]):
        valid = mask[z].astype(bool)
        if not valid.any():
            continue
        scores.append({"slice_index": z, "mean_error_hu": float(error[z][valid].mean())})
    scores.sort(key=lambda r: r["mean_error_hu"])
    return scores[:top_k]
