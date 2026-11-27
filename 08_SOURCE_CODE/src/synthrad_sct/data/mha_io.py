"""SimpleITK medical-image I/O with geometry preservation.

Arrays are always returned / expected as ``[z, y, x]`` float32 NumPy arrays.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def read_mha(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read an MHA/MHD/NIfTI volume via SimpleITK."""
    import SimpleITK as sitk

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    metadata = {
        "spacing": tuple(float(x) for x in image.GetSpacing()),
        "origin": tuple(float(x) for x in image.GetOrigin()),
        "direction": tuple(float(x) for x in image.GetDirection()),
        "size": tuple(int(x) for x in image.GetSize()),  # SimpleITK (x, y, z)
        "path": str(path),
    }
    return array, metadata


def write_mha(array: np.ndarray, path: str | Path, metadata: dict[str, Any]) -> None:
    """Write a ``[z, y, x]`` volume with reference geometry metadata."""
    import SimpleITK as sitk

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(np.asarray(array, dtype=np.float32))
    image.SetSpacing(tuple(metadata["spacing"]))
    image.SetOrigin(tuple(metadata["origin"]))
    image.SetDirection(tuple(metadata["direction"]))
    sitk.WriteImage(image, str(path))


def geometries_match(a: dict[str, Any], b: dict[str, Any], atol: float = 1e-5) -> bool:
    return (
        a["size"] == b["size"]
        and np.allclose(a["spacing"], b["spacing"], atol=atol)
        and np.allclose(a["origin"], b["origin"], atol=atol)
        and np.allclose(a["direction"], b["direction"], atol=atol)
    )


def resample_to_reference(
    moving_array: np.ndarray,
    moving_meta: dict[str, Any],
    reference_meta: dict[str, Any],
    *,
    is_label: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resample ``moving`` onto the reference CT geometry when shapes disagree."""
    import SimpleITK as sitk

    moving = sitk.GetImageFromArray(moving_array.astype(np.float32))
    moving.SetSpacing(tuple(moving_meta["spacing"]))
    moving.SetOrigin(tuple(moving_meta["origin"]))
    moving.SetDirection(tuple(moving_meta["direction"]))

    reference = sitk.Image(reference_meta["size"], sitk.sitkFloat32)
    reference.SetSpacing(tuple(reference_meta["spacing"]))
    reference.SetOrigin(tuple(reference_meta["origin"]))
    reference.SetDirection(tuple(reference_meta["direction"]))

    interpolator = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    resampled = sitk.Resample(moving, reference, sitk.Transform(), interpolator, 0.0)
    out = sitk.GetArrayFromImage(resampled).astype(np.float32)
    return out, dict(reference_meta)
