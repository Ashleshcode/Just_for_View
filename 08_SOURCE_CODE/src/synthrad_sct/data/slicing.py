"""Slice / volume sample abstractions for 2D training and future 3D models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SliceSample:
    """One axial paired training / evaluation item."""

    patient_id: str
    slice_index: int
    mr: np.ndarray
    ct: np.ndarray
    mask: np.ndarray
    geometry: dict[str, Any] = field(default_factory=dict)
    normalization: dict[str, Any] = field(default_factory=dict)
    volume_shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class VolumeSample:
    """Full patient volume (future 3D / reconstruction path)."""

    patient_id: str
    mr: np.ndarray
    ct: np.ndarray | None
    mask: np.ndarray
    geometry: dict[str, Any] = field(default_factory=dict)
    normalization: dict[str, Any] = field(default_factory=dict)


def retained_indices(mask: np.ndarray, min_mask_fraction: float) -> list[int]:
    """Return axial ``z`` indices whose mask occupancy meets the threshold."""
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask [z,y,x], got shape {mask.shape}")
    keep: list[int] = []
    for z in range(mask.shape[0]):
        frac = float((mask[z] > 0).mean())
        if frac >= min_mask_fraction:
            keep.append(z)
    return keep
