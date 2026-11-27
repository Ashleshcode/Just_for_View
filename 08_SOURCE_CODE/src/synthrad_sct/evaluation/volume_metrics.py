"""Patient-level volume metrics with proper aggregation."""

from __future__ import annotations

from typing import Any

import numpy as np

from synthrad_sct.evaluation.image_metrics import image_metrics


def slice_metrics_for_volume(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for z in range(pred.shape[0]):
        if not mask[z].any():
            continue
        rows.append(image_metrics(pred[z], gt[z], mask[z]))
    return rows


def aggregate_metric_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    out: dict[str, float] = {}
    for key in keys:
        values = np.array([r[key] for r in rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            out[key] = float("nan")
            continue
        out[f"{key}_mean"] = float(values.mean())
        out[f"{key}_median"] = float(np.median(values))
        out[f"{key}_std"] = float(values.std())
        out[f"{key}_min"] = float(values.min())
        out[f"{key}_max"] = float(values.max())
    return out


def patient_volume_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute patient-level metrics.

    Primary patient score uses voxel-wise aggregation inside the full 3D mask
    for MAE/RMSE/PSNR, plus mean of per-slice SSIM/MS-SSIM (structural metrics
    require spatial context).
    """
    if pred.shape != gt.shape or gt.shape != mask.shape:
        raise ValueError("pred/gt/mask shape mismatch")

    valid = mask.astype(bool)
    if not valid.any():
        raise ValueError("Empty mask for patient metrics")

    p, g = pred[valid], gt[valid]
    mae = float(np.abs(p - g).mean())
    rmse = float(np.sqrt(np.square(p - g).mean()))
    data_range = 4095.0
    mse = float(np.square(p - g).mean())
    psnr = float(10.0 * np.log10((data_range**2) / (mse + 1e-12)))

    slice_rows = slice_metrics_for_volume(pred, gt, mask)
    ssim_vals = [r["ssim"] for r in slice_rows if np.isfinite(r["ssim"])]
    ms_vals = [r["ms_ssim"] for r in slice_rows if np.isfinite(r["ms_ssim"])]

    return {
        "mae_hu": mae,
        "rmse_hu": rmse,
        "psnr": psnr,
        "ssim": float(np.mean(ssim_vals)) if ssim_vals else float("nan"),
        "ms_ssim": float(np.mean(ms_vals)) if ms_vals else float("nan"),
        "n_slices_scored": len(slice_rows),
        "slice_stats": aggregate_metric_rows(slice_rows),
    }


def cohort_patient_summary(patient_metrics: list[dict[str, float]]) -> dict[str, Any]:
    """Aggregate patient-level scores (each patient weighted equally)."""
    keys = ["mae_hu", "rmse_hu", "psnr", "ssim", "ms_ssim"]
    summary: dict[str, Any] = {"n_patients": len(patient_metrics)}
    for key in keys:
        values = np.array([p[key] for p in patient_metrics if key in p], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        summary[key] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return summary
