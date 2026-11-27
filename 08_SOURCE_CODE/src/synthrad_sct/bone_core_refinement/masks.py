"""Bone-core training target and MRI-only body mask (inference correction gate).

Bone-core target
----------------
Reference bone = CT HU >= 200 inside the *training* valid body domain (provided
outline may be used here as a training-only domain). Core = that bone mask
eroded by CORE_EROSION_MM in-plane per axial slice via a physical XY distance
transform. Never used as an inference-time gate.

MRI-only body mask
------------------
Deterministic procedure on raw MRI intensities + physical spacing only:
1. Otsu threshold on finite MRI voxels (256 bins).
2. Morphological closing with disk of radius MRI_BODY_CLOSE_MM.
3. Morphological opening with disk of radius MRI_BODY_OPEN_MM.
4. Fill holes independently on each axial slice.
5. Keep the single largest 3D connected component.
6. Fail closed if empty or below MRI_BODY_MIN_VOLUME_FRACTION of the FOV.

The provided SynthRAD outline is NOT an input to this function and must not
construct or modify the returned mask. It may only be compared for diagnostics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from synthrad_sct.bone_core_refinement import constants as K


def _disk_structure(radius_px: float) -> np.ndarray:
    r = max(float(radius_px), 0.0)
    if r < 0.5:
        return np.ones((1, 1), dtype=bool)
    rad = int(np.ceil(r))
    yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
    return (yy * yy + xx * xx) <= (r * r)


def erode_bone_core_2d(
    bone_mask: np.ndarray,
    *,
    spacing_yx: tuple[float, float],
    erosion_mm: float = K.CORE_EROSION_MM,
) -> np.ndarray:
    """In-plane physical erosion of a 2D bone mask (y, x).

    Uses a Euclidean distance transform scaled by ``spacing_yx`` (row, col) in mm.
    Through-plane (Z) is never eroded.
    """
    if bone_mask.ndim != 2:
        raise ValueError(f"expected 2D bone mask, got {bone_mask.shape}")
    sy, sx = float(spacing_yx[0]), float(spacing_yx[1])
    if sy <= 0 or sx <= 0:
        raise ValueError(f"invalid spacing_yx={spacing_yx}")
    bone = bone_mask.astype(bool)
    if not bone.any():
        return np.zeros_like(bone, dtype=bool)
    # Distance to background inside bone, in mm.
    # edt sampling = spacing per axis; distance outside bone is 0 after mask.
    dist = ndimage.distance_transform_edt(bone, sampling=(sy, sx))
    return (dist >= float(erosion_mm)) & bone


def erode_bone_core_volume(
    bone_mask: np.ndarray,
    *,
    spacing_zyx: tuple[float, float, float],
    erosion_mm: float = K.CORE_EROSION_MM,
) -> np.ndarray:
    """Per-slice in-plane erosion of a 3D bone mask [z, y, x]."""
    if bone_mask.ndim != 3:
        raise ValueError(f"expected 3D bone mask, got {bone_mask.shape}")
    _, sy, sx = (float(spacing_zyx[0]), float(spacing_zyx[1]), float(spacing_zyx[2]))
    out = np.zeros_like(bone_mask, dtype=bool)
    for z in range(bone_mask.shape[0]):
        out[z] = erode_bone_core_2d(bone_mask[z], spacing_yx=(sy, sx), erosion_mm=erosion_mm)
    return out


def reference_bone_mask(ct_hu: np.ndarray, body_domain: np.ndarray, *, bone_hu: float = K.BONE_HU) -> np.ndarray:
    """Training-only reference bone: CT >= bone_hu inside a body domain."""
    return (ct_hu >= float(bone_hu)) & body_domain.astype(bool)


def mri_body_mask(
    mri: np.ndarray,
    *,
    spacing_zyx: tuple[float, float, float],
    close_mm: float = K.MRI_BODY_CLOSE_MM,
    open_mm: float = K.MRI_BODY_OPEN_MM,
    otsu_bins: int = K.MRI_BODY_OTSU_BINS,
    min_volume_fraction: float = K.MRI_BODY_MIN_VOLUME_FRACTION,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a deterministic MRI-only body mask. MRI and spacing only — no CT/outline."""
    if mri.ndim != 3:
        raise ValueError(f"expected 3D MRI, got {mri.shape}")
    sz, sy, sx = (float(spacing_zyx[0]), float(spacing_zyx[1]), float(spacing_zyx[2]))
    if min(sy, sx) <= 0 or sz <= 0:
        raise ValueError(f"invalid spacing_zyx={spacing_zyx}")

    x = np.asarray(mri, dtype=np.float64)
    finite = np.isfinite(x)
    if not finite.any():
        raise RuntimeError("MRI body mask failed: no finite voxels")

    vals = x[finite]
    # Otsu on the intensity histogram (same result as skimage threshold_otsu for dense hist).
    hist, bin_edges = np.histogram(vals, bins=int(otsu_bins))
    hist = hist.astype(np.float64)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    if weight1[-1] <= 0:
        raise RuntimeError("MRI body mask failed: empty histogram")
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]
    variance = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    if not np.isfinite(variance).any() or variance.max() <= 0:
        raise RuntimeError("MRI body mask failed: Otsu variance degenerate")
    idx = int(np.nanargmax(variance))
    thr = float(bin_centers[idx])

    binary = finite & (x > thr)
    # In-plane morph with physical radii (applied per Z slice for anisotropy safety).
    close_r = float(close_mm) / min(sy, sx)
    open_r = float(open_mm) / min(sy, sx)
    close_st = _disk_structure(close_r)
    open_st = _disk_structure(open_r)
    closed = np.empty_like(binary)
    opened = np.empty_like(binary)
    for z in range(binary.shape[0]):
        closed[z] = ndimage.binary_closing(binary[z], structure=close_st)
        opened[z] = ndimage.binary_opening(closed[z], structure=open_st)

    filled = np.empty_like(opened)
    for z in range(opened.shape[0]):
        filled[z] = ndimage.binary_fill_holes(opened[z])

    labeled, nlab = ndimage.label(filled)
    if nlab == 0:
        raise RuntimeError("MRI body mask failed: empty after morphology")
    counts = ndimage.sum(filled, labeled, index=np.arange(1, nlab + 1))
    best = int(np.argmax(counts)) + 1
    mask = labeled == best
    frac = float(mask.mean())
    if frac < float(min_volume_fraction):
        raise RuntimeError(f"MRI body mask failed: largest CC fraction {frac} < {min_volume_fraction}")

    meta = {
        "otsu_threshold": thr,
        "n_components_before_keep_largest": int(nlab),
        "kept_component_fraction": frac,
        "close_mm": float(close_mm),
        "open_mm": float(open_mm),
        "spacing_zyx": [sz, sy, sx],
        "algorithm": "otsu+close+open+fill_holes_z+largest_cc3d",
        "inputs": "raw_mri_and_spacing_only",
    }
    return mask.astype(bool), meta


def core_support_stats(
    ct_hu: np.ndarray,
    body_domain: np.ndarray,
    core: np.ndarray,
    *,
    spacing_zyx: tuple[float, float, float],
) -> dict[str, Any]:
    """Training-only diagnostics for one patient."""
    bone = reference_bone_mask(ct_hu, body_domain)
    dense = (ct_hu >= K.DENSE_BONE_HU) & body_domain.astype(bool)
    n_bone = int(bone.sum())
    n_core = int(core.sum())
    n_dense = int(dense.sum())
    n_dense_core = int((dense & core).sum())
    return {
        "n_bone": n_bone,
        "n_core": n_core,
        "core_frac_of_bone": (n_core / n_bone) if n_bone else float("nan"),
        "n_dense_bone": n_dense,
        "n_dense_in_core": n_dense_core,
        "dense_core_frac": (n_dense_core / n_dense) if n_dense else float("nan"),
        "n_empty_core_slices": int(sum(1 for z in range(core.shape[0]) if bone[z].any() and not core[z].any())),
        "spacing_zyx": [float(x) for x in spacing_zyx],
        "voxel_volume_mm3": float(spacing_zyx[0] * spacing_zyx[1] * spacing_zyx[2]),
    }
