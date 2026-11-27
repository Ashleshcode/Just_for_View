"""Physical-coordinate slice labeling for registration QC (LPS / SimpleITK).

Arrays are ``[z, y, x]`` from ``sitk.GetArrayFromImage``. Metadata spacing,
origin, and direction follow SimpleITK ``(x, y, z)`` conventions. Patient
coordinates are treated as LPS: the third physical component increases toward
**superior**.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def direction_matrix(direction: tuple[float, ...] | list[float]) -> np.ndarray:
    return np.asarray(direction, dtype=np.float64).reshape(3, 3)


def physical_point_xyz(
    index_xyz: tuple[float, float, float],
    *,
    origin: tuple[float, ...] | list[float],
    spacing: tuple[float, ...] | list[float],
    direction: tuple[float, ...] | list[float],
) -> np.ndarray:
    """Map continuous SimpleITK index (x, y, z) → physical LPS point (mm)."""
    o = np.asarray(origin, dtype=np.float64)
    s = np.asarray(spacing, dtype=np.float64)
    d = direction_matrix(direction)
    scaled = np.asarray(index_xyz, dtype=np.float64) * s
    return o + d @ scaled


def superior_coordinate_mm(
    array_z: int,
    *,
    shape_zyx: tuple[int, int, int],
    origin: tuple[float, ...] | list[float],
    spacing: tuple[float, ...] | list[float],
    direction: tuple[float, ...] | list[float],
) -> float:
    """LPS superior coordinate (physical Z) at the center of array slice ``array_z``."""
    nz, ny, nx = shape_zyx
    if array_z < 0 or array_z >= nz:
        raise ValueError(f"array_z={array_z} out of range for nz={nz}")
    ix = (nx - 1) * 0.5
    iy = (ny - 1) * 0.5
    iz = float(array_z)
    phys = physical_point_xyz(
        (ix, iy, iz), origin=origin, spacing=spacing, direction=direction
    )
    return float(phys[2])


def image_z_increases_superior(
    *,
    origin: tuple[float, ...] | list[float],
    spacing: tuple[float, ...] | list[float],
    direction: tuple[float, ...] | list[float],
    shape_zyx: tuple[int, int, int] = (8, 8, 8),
) -> bool:
    """True if increasing array z increases LPS superior coordinate."""
    s0 = superior_coordinate_mm(
        0, shape_zyx=shape_zyx, origin=origin, spacing=spacing, direction=direction
    )
    s1 = superior_coordinate_mm(
        1, shape_zyx=shape_zyx, origin=origin, spacing=spacing, direction=direction
    )
    return s1 > s0


def slice_indices_physical(
    mask: np.ndarray,
    *,
    origin: tuple[float, ...] | list[float],
    spacing: tuple[float, ...] | list[float],
    direction: tuple[float, ...] | list[float],
) -> list[tuple[str, int, dict[str, Any]]]:
    """Select superior / central / inferior slices using physical LPS superior axis.

    Central selection matches the historical densest-middle-third rule.
    Superior/inferior labels are assigned by comparing LPS superior coordinates
    of the end-of-span candidates (not by assuming array index direction).

    Returns ``(label, z, meta)`` tuples. Raises ``ValueError`` if orientation
    cannot be determined reliably.
    """
    if mask.ndim != 3:
        raise ValueError(f"mask must be 3D [z,y,x], got shape {mask.shape}")
    shape_zyx = (int(mask.shape[0]), int(mask.shape[1]), int(mask.shape[2]))
    n_z = shape_zyx[0]
    per_z = (mask > 0).sum(axis=(1, 2))
    occupied = np.where(per_z > 0)[0]

    if occupied.size == 0:
        z_lo_idx = max(0, n_z // 6)
        z_mid = n_z // 2
        z_hi_idx = min(n_z - 1, (5 * n_z) // 6)
        empty_mask = True
    else:
        lo, hi = int(occupied[0]), int(occupied[-1])
        span = max(0, hi - lo)
        z_lo_idx = lo + span // 6
        z_hi_idx = hi - span // 6
        third = occupied[len(occupied) // 3 : (2 * len(occupied)) // 3]
        if third.size:
            z_mid = int(third[np.argmax(per_z[third])])
        else:
            z_mid = int(occupied[len(occupied) // 2])
        empty_mask = False

    z_lo_idx = int(np.clip(z_lo_idx, 0, n_z - 1))
    z_hi_idx = int(np.clip(z_hi_idx, 0, n_z - 1))
    z_mid = int(np.clip(z_mid, 0, n_z - 1))

    phys_lo = superior_coordinate_mm(
        z_lo_idx, shape_zyx=shape_zyx, origin=origin, spacing=spacing, direction=direction
    )
    phys_hi = superior_coordinate_mm(
        z_hi_idx, shape_zyx=shape_zyx, origin=origin, spacing=spacing, direction=direction
    )
    if abs(phys_lo - phys_hi) < 1e-6:
        raise ValueError(
            f"Cannot determine superior axis: z={z_lo_idx} and z={z_hi_idx} "
            f"have nearly identical LPS superior coords ({phys_lo}, {phys_hi})"
        )

    # Higher LPS superior mm = more cranial (superior)
    if phys_hi > phys_lo:
        z_sup, z_inf = z_hi_idx, z_lo_idx
        phys_sup, phys_inf = phys_hi, phys_lo
    else:
        z_sup, z_inf = z_lo_idx, z_hi_idx
        phys_sup, phys_inf = phys_lo, phys_hi

    z_increases_sup = image_z_increases_superior(
        origin=origin, spacing=spacing, direction=direction, shape_zyx=shape_zyx
    )

    ordered: list[tuple[str, int, dict[str, Any]]] = []
    for lab, z, phys in (
        ("superior", z_sup, phys_sup),
        ("central", z_mid, superior_coordinate_mm(
            z_mid, shape_zyx=shape_zyx, origin=origin, spacing=spacing, direction=direction
        )),
        ("inferior", z_inf, phys_inf),
    ):
        meta = {
            "label": lab,
            "array_z": int(z),
            "lps_superior_mm": float(phys),
            "empty_mask_fallback": empty_mask,
            "image_z_increases_superior": z_increases_sup,
        }
        ordered.append((lab, int(z), meta))

    # Deduplicate z while keeping superior/central/inferior preference order
    seen: set[int] = set()
    out: list[tuple[str, int, dict[str, Any]]] = []
    for lab, z, meta in ordered:
        if z in seen:
            continue
        seen.add(z)
        out.append((lab, z, meta))

    if len(out) >= 2:
        # Sanity: superior must be more cranial than inferior when both present
        by_lab = {lab: (z, meta) for lab, z, meta in out}
        if "superior" in by_lab and "inferior" in by_lab:
            if by_lab["superior"][1]["lps_superior_mm"] <= by_lab["inferior"][1]["lps_superior_mm"]:
                raise ValueError("Internal error: superior not cranial to inferior")
    return out
