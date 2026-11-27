"""MRI / CT intensity normalization with reversible CT HU transforms."""

from __future__ import annotations

from typing import Any

import numpy as np

from synthrad_sct.constants import CT_MAX_HU, CT_MIN_HU


def normalize_ct(
    ct: np.ndarray,
    low: float = CT_MIN_HU,
    high: float = CT_MAX_HU,
) -> np.ndarray:
    """Clip HU to ``[low, high]`` then map linearly to ``[-1, 1]``."""
    if high <= low:
        raise ValueError(f"Invalid CT range: [{low}, {high}]")
    clipped = np.clip(ct, low, high)
    return ((clipped - low) / (high - low) * 2.0 - 1.0).astype(np.float32)


def denormalize_ct(
    value: np.ndarray,
    low: float = CT_MIN_HU,
    high: float = CT_MAX_HU,
) -> np.ndarray:
    """Inverse of :func:`normalize_ct` (network outputs clipped to [-1, 1])."""
    if high <= low:
        raise ValueError(f"Invalid CT range: [{low}, {high}]")
    x = np.clip(value, -1.0, 1.0)
    return (((x + 1.0) * 0.5 * (high - low)) + low).astype(np.float32)


def normalize_mri(
    mri: np.ndarray,
    mask: np.ndarray,
    method: str = "robust_percentile",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Volume-level MRI normalization using intensities inside the patient mask.

    Parameters
    ----------
    mri:
        Full MRI volume ``[z, y, x]``.
    mask:
        Patient outline mask (nonzero = anatomy).
    method:
        ``robust_percentile`` (default): clip to [p0.5, p99.5] inside mask,
        then scale to ``[-1, 1]``.
        ``zscore``: subtract mean / divide by std inside mask, then tanh-scale
        lightly into ``[-1, 1]`` via clipping to ±3σ then linear map.

    Notes
    -----
    Normalization is computed once per volume — never per slice.
    Parameters are returned so inference can reproduce the transform.
    """
    valid = mask.astype(bool)
    if not valid.any():
        raise ValueError("MRI normalization requires a non-empty patient mask")
    intensities = mri[valid].astype(np.float64)

    if method in ("robust_percentile", "robust_volume", "robust_zscore"):
        # robust_zscore historically meant robust clipping then scale; keep alias.
        lo, hi = np.percentile(intensities, (0.5, 99.5))
        if hi <= lo:
            hi = lo + 1.0
        clipped = np.clip(mri, lo, hi)
        out = (clipped - lo) / (hi - lo) * 2.0 - 1.0
        params: dict[str, Any] = {
            "method": "robust_percentile",
            "p0_5": float(lo),
            "p99_5": float(hi),
            "target_range": [-1.0, 1.0],
        }
        return np.clip(out, -1.0, 1.0).astype(np.float32), params

    if method == "zscore":
        mean = float(intensities.mean())
        std = float(intensities.std())
        if std < 1e-8:
            std = 1.0
        z = (mri - mean) / std
        # Map ±3σ to [-1, 1] for tanh-friendly generator inputs.
        out = np.clip(z / 3.0, -1.0, 1.0)
        params = {
            "method": "zscore",
            "mean": mean,
            "std": std,
            "clip_sigma": 3.0,
            "target_range": [-1.0, 1.0],
        }
        return out.astype(np.float32), params

    raise ValueError(f"Unknown MRI normalization method: {method}")


def apply_mri_normalization(mri: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Apply stored volume-level MRI normalization parameters (for inference)."""
    method = params.get("method", "robust_percentile")
    if method == "robust_percentile":
        lo, hi = float(params["p0_5"]), float(params["p99_5"])
        if hi <= lo:
            hi = lo + 1.0
        clipped = np.clip(mri, lo, hi)
        out = (clipped - lo) / (hi - lo) * 2.0 - 1.0
        return np.clip(out, -1.0, 1.0).astype(np.float32)
    if method == "zscore":
        mean = float(params["mean"])
        std = float(params["std"]) or 1.0
        clip_sigma = float(params.get("clip_sigma", 3.0))
        z = (mri - mean) / std
        return np.clip(z / clip_sigma, -1.0, 1.0).astype(np.float32)
    raise ValueError(f"Unknown stored MRI normalization method: {method}")
