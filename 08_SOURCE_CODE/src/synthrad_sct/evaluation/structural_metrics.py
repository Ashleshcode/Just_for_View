"""Structural similarity helpers (SSIM and true MS-SSIM)."""

from __future__ import annotations

import numpy as np

from synthrad_sct.evaluation.image_metrics import image_metrics


def ssim_and_ms_ssim(
    pred: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Return SSIM and MS-SSIM. MS-SSIM is multi-scale (not an SSIM alias)."""
    metrics = image_metrics(pred, ground_truth, mask)
    return {"ssim": metrics["ssim"], "ms_ssim": metrics["ms_ssim"]}
