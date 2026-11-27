"""Native 256×256 patch extraction with frozen pad / mask semantics.

Implements Phase-1 helpers from ``docs/NATIVE_PATCH_IMPLEMENTATION_FREEZE.md`` §B / §D.6.3–4.
Does **not** choose origins or sample patients (later phases).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Frozen constants (NATIVE_PATCH_IMPLEMENTATION_FREEZE.md §D.6).
DEFAULT_PATCH_SIZE: int = 256
INFER_STRIDE: int = 128
HALO: int = 128
PAD_VALUE_MR: float = -1.0
PAD_VALUE_CT: float = -1.0
PAD_VALUE_BODY: float = 0.0
PAD_VALUE_VALID: float = 0.0
MIN_PATCH_BODY_FRACTION: float = 0.05


def cover_starts(length_c: int, *, patch_size: int = DEFAULT_PATCH_SIZE, stride: int = INFER_STRIDE) -> list[int]:
    """Flush-covering 1D tile origins on a canvas of length ``length_c``."""
    last = int(length_c) - int(patch_size)
    if last < 0:
        raise ValueError(f"canvas length {length_c} < patch_size {patch_size}")
    starts = list(range(0, last + 1, int(stride)))
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def legal_origin_bounds(
    height: int,
    width: int,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    halo: int = HALO,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Inclusive native ``(y0_min, y0_max), (x0_min, x0_max)`` (§D.6.2)."""
    y_min = -int(halo)
    y_max = int(height) + int(halo) - int(patch_size)
    x_min = -int(halo)
    x_max = int(width) + int(halo) - int(patch_size)
    return (y_min, y_max), (x_min, x_max)


def inference_tile_origins_native(
    height: int,
    width: int,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = INFER_STRIDE,
    halo: int = HALO,
) -> list[tuple[int, int]]:
    """Discrete inference tile origins in native coordinates (§D.6.1)."""
    hc = int(height) + 2 * int(halo)
    wc = int(width) + 2 * int(halo)
    out: list[tuple[int, int]] = []
    for yc in cover_starts(hc, patch_size=patch_size, stride=stride):
        for xc in cover_starts(wc, patch_size=patch_size, stride=stride):
            out.append((yc - int(halo), xc - int(halo)))
    return out


def _as_2d_float32(name: str, arr: np.ndarray) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(arr)!r}")
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (H, W), got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be numeric, got dtype {arr.dtype}")
    return np.asarray(arr, dtype=np.float32)


def _as_2d_body_mask(name: str, arr: np.ndarray) -> np.ndarray:
    """Body mask as float32 {0,1}; nonzero → 1."""
    m = _as_2d_float32(name, arr)
    return (m > 0).astype(np.float32)


def _validate_origin(origin: Any) -> tuple[int, int]:
    if not isinstance(origin, (tuple, list)) or len(origin) != 2:
        raise TypeError(f"origin must be a length-2 (y0, x0) tuple, got {origin!r}")
    y0, x0 = origin
    if isinstance(y0, bool) or isinstance(x0, bool):
        raise TypeError("origin coordinates must be integers, not bool")
    if not isinstance(y0, (int, np.integer)) or not isinstance(x0, (int, np.integer)):
        raise TypeError(f"origin coordinates must be integers, got {type(y0)!r}, {type(x0)!r}")
    return int(y0), int(x0)


def extract_native_patch(
    mr: np.ndarray,
    ct: np.ndarray,
    body_mask: np.ndarray,
    origin: tuple[int, int] | list[int],
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> dict[str, np.ndarray]:
    """Extract a paired ``patch_size×patch_size`` window with frozen padding.

    Parameters
    ----------
    mr, ct:
        Normalized 2D arrays ``(H, W)``.
    body_mask:
        Anatomy outline ``(H, W)``; nonzero = body.
    origin:
        Integer top-left ``(y0, x0)`` in **native** coordinates. May be negative
        or extend past ``H`` / ``W``.
    patch_size:
        Spatial size (default 256).

    Returns
    -------
    dict with float32 arrays:
        ``mr``, ``ct``, ``body_mask`` (``M_body``), ``valid_mask`` (``M_valid``),
        each shaped ``(patch_size, patch_size)``.

    Notes
    -----
    - Real in-bounds background: ``M_body=0``, ``M_valid=1``.
    - Synthetic pad: MRI/CT ``-1``, both masks ``0``.
    - Source arrays are never mutated.
    """
    if int(patch_size) < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}")
    patch_size = int(patch_size)

    mr_a = _as_2d_float32("mr", mr)
    ct_a = _as_2d_float32("ct", ct)
    body_a = _as_2d_body_mask("body_mask", body_mask)
    if mr_a.shape != ct_a.shape or ct_a.shape != body_a.shape:
        raise ValueError(
            f"mr/ct/body_mask shape mismatch: {mr_a.shape}, {ct_a.shape}, {body_a.shape}"
        )

    y0, x0 = _validate_origin(origin)
    h, w = mr_a.shape

    out_mr = np.full((patch_size, patch_size), PAD_VALUE_MR, dtype=np.float32)
    out_ct = np.full((patch_size, patch_size), PAD_VALUE_CT, dtype=np.float32)
    out_body = np.full((patch_size, patch_size), PAD_VALUE_BODY, dtype=np.float32)
    out_valid = np.full((patch_size, patch_size), PAD_VALUE_VALID, dtype=np.float32)

    # Overlap between patch window [y0, y0+P) × [x0, x0+P) and native [0,H)×[0,W).
    src_y0 = max(0, y0)
    src_x0 = max(0, x0)
    src_y1 = min(h, y0 + patch_size)
    src_x1 = min(w, x0 + patch_size)
    if src_y0 < src_y1 and src_x0 < src_x1:
        dst_y0 = src_y0 - y0
        dst_x0 = src_x0 - x0
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        out_mr[dst_y0:dst_y1, dst_x0:dst_x1] = mr_a[src_y0:src_y1, src_x0:src_x1]
        out_ct[dst_y0:dst_y1, dst_x0:dst_x1] = ct_a[src_y0:src_y1, src_x0:src_x1]
        out_body[dst_y0:dst_y1, dst_x0:dst_x1] = body_a[src_y0:src_y1, src_x0:src_x1]
        out_valid[dst_y0:dst_y1, dst_x0:dst_x1] = 1.0

    return {
        "mr": out_mr,
        "ct": out_ct,
        "body_mask": out_body,
        "valid_mask": out_valid,
    }


def body_mask_fraction(body_mask_patch: np.ndarray, *, patch_size: int | None = None) -> float:
    """``sum(M_body) / (P * P)`` with pad zeros included in the denominator.

    Parameters
    ----------
    body_mask_patch:
        Extracted ``M_body`` of shape ``(P, P)`` (or any 2D array if ``patch_size`` given).
    patch_size:
        If provided, denominator is ``patch_size**2`` and the array must match that shape.
        If ``None``, denominator is ``body_mask_patch.size`` (must be square for freeze use).
    """
    if not isinstance(body_mask_patch, np.ndarray):
        raise TypeError(f"body_mask_patch must be ndarray, got {type(body_mask_patch)!r}")
    if body_mask_patch.ndim != 2:
        raise ValueError(f"body_mask_patch must be 2D, got shape {body_mask_patch.shape}")
    m = (body_mask_patch > 0).astype(np.float64)
    if patch_size is not None:
        p = int(patch_size)
        if m.shape != (p, p):
            raise ValueError(f"body_mask_patch shape {m.shape} != ({p}, {p})")
        denom = float(p * p)
    else:
        denom = float(m.size)
    if denom <= 0:
        raise ValueError("empty body_mask_patch")
    return float(m.sum() / denom)
