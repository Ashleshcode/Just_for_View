"""Image-domain metrics in HU (masked).

Every returned metric includes domain metadata via :func:`metric_metadata`.
MS-SSIM is a true multi-scale implementation (torchmetrics), not an SSIM alias.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from synthrad_sct.constants import CT_HU_RANGE, CT_MAX_HU, CT_MIN_HU


def metric_metadata() -> dict[str, Any]:
    return {
        "domain": "HU",
        "ct_clip_range": [CT_MIN_HU, CT_MAX_HU],
        "psnr_data_range": CT_HU_RANGE,
        "mask_convention": "patient-outline mask; metrics over mask>0 voxels",
        "aggregation": "caller-defined (prefer patient-level then cohort mean)",
        "ssim_implementation": "skimage.metrics.structural_similarity",
        "ms_ssim_implementation": "torchmetrics.image.MultiScaleStructuralSimilarityIndexMeasure",
        "ms_ssim_note": (
            "Internal research metric. Not claimed identical to official SynthRAD2025 "
            "evaluator unless verified in challenge_metrics.py."
        ),
    }


def _ms_ssim_torch(pred: np.ndarray, gt: np.ndarray, data_range: float) -> float:
    """Compute MS-SSIM via torchmetrics (real multi-scale, not SSIM alias)."""
    import torch
    from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure

    # MS-SSIM needs sufficient spatial size for the default scale pyramid.
    if min(pred.shape[-2:]) < 160:
        # Fall back to fewer scales for small debug images.
        betas = (0.0448, 0.2856, 0.3001)
        metric = MultiScaleStructuralSimilarityIndexMeasure(
            data_range=data_range,
            betas=betas,
        )
    else:
        metric = MultiScaleStructuralSimilarityIndexMeasure(data_range=data_range)

    a = torch.from_numpy(np.asarray(pred, dtype=np.float32))[None, None]
    b = torch.from_numpy(np.asarray(gt, dtype=np.float32))[None, None]
    # Normalize to [0, data_range] relative intensities if values can be negative HU.
    # torchmetrics MS-SSIM expects images in a consistent range; shift by -CT_MIN_HU.
    a = a - CT_MIN_HU
    b = b - CT_MIN_HU
    a = torch.clamp(a, 0.0, data_range)
    b = torch.clamp(b, 0.0, data_range)
    val = metric(a, b)
    return float(val.item())


def image_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray | None = None,
    data_range: float = CT_HU_RANGE,
) -> dict[str, float]:
    """Masked MAE/RMSE/PSNR/SSIM/MS-SSIM. Inputs must already be in HU."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch pred{pred.shape} gt{gt.shape}")

    if mask is not None:
        valid = mask.astype(bool)
        if not valid.any():
            raise ValueError("Metric mask is empty")
        p, g = pred[valid], gt[valid]
    else:
        valid = None
        p, g = pred.ravel(), gt.ravel()

    mae = float(np.abs(p - g).mean())
    rmse = float(np.sqrt(np.square(p - g).mean()))
    if rmse == 0.0:
        psnr = float("inf")
    else:
        psnr = float(peak_signal_noise_ratio(g, p, data_range=data_range))

    # SSIM on spatial arrays; zero outside mask so background does not dominate.
    a, b = pred.copy(), gt.copy()
    if valid is not None:
        a[~valid] = 0.0
        b[~valid] = 0.0
    # skimage SSIM for 2D; for 3D volumes compute mean over axial slices elsewhere.
    if a.ndim == 2:
        ssim = float(structural_similarity(a, b, data_range=data_range))
        try:
            ms_ssim = _ms_ssim_torch(a, b, data_range=data_range)
        except Exception:
            # Extremely small arrays: report NaN rather than silently aliasing SSIM.
            ms_ssim = float("nan")
    else:
        raise ValueError("image_metrics expects 2D arrays; use volume_metrics for 3D")

    return {
        "mae_hu": mae,
        "rmse_hu": rmse,
        "psnr": psnr,
        "ssim": ssim,
        "ms_ssim": ms_ssim,
    }
