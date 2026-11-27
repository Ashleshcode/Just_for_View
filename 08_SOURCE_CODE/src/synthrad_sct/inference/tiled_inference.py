"""Overlapping native-FOV tiled inference with 128 px halo (freeze §F).

Blend kernel: separable Hann window with positive floor ε=1e-3.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from synthrad_sct.data.normalization import denormalize_ct
from synthrad_sct.data.patch_padding import (
    DEFAULT_PATCH_SIZE,
    HALO,
    INFER_STRIDE,
    PAD_VALUE_MR,
    cover_starts,
)
from synthrad_sct.data.slicing import retained_indices

BLEND_EPS = 1e-3
BLEND_KERNEL_NAME = "separable_hann_positive_floor"


def hann_1d(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones((n,), dtype=np.float64)
    # Periodic Hann commonly used for overlap-add; values in (0, 1].
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / n)


def tile_weight_2d(patch_size: int = DEFAULT_PATCH_SIZE, eps: float = BLEND_EPS) -> np.ndarray:
    w1 = hann_1d(int(patch_size))
    w = np.outer(w1, w1).astype(np.float32)
    return np.maximum(w, float(eps))


def predict_slice_tiled(
    generator: torch.nn.Module,
    mr_slice: np.ndarray,
    device: torch.device,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = INFER_STRIDE,
    halo: int = HALO,
    pad_value: float = PAD_VALUE_MR,
    eps: float = BLEND_EPS,
) -> np.ndarray:
    """Predict one native axial slice via halo + overlapping 256 tiles."""
    if mr_slice.ndim != 2:
        raise ValueError(f"mr_slice must be 2D, got {mr_slice.shape}")
    h, w = mr_slice.shape
    p = int(patch_size)
    s = int(stride)
    ha = int(halo)

    canvas = np.full((h + 2 * ha, w + 2 * ha), float(pad_value), dtype=np.float32)
    canvas[ha : ha + h, ha : ha + w] = np.asarray(mr_slice, dtype=np.float32)

    hc, wc = canvas.shape
    ys = cover_starts(hc, patch_size=p, stride=s)
    xs = cover_starts(wc, patch_size=p, stride=s)
    weight = tile_weight_2d(p, eps=eps)
    acc = np.zeros_like(canvas, dtype=np.float64)
    wacc = np.zeros_like(canvas, dtype=np.float64)

    generator.eval()
    with torch.no_grad():
        for yc in ys:
            for xc in xs:
                tile = canvas[yc : yc + p, xc : xc + p]
                if tile.shape != (p, p):
                    raise RuntimeError(f"bad tile shape {tile.shape} at {(yc, xc)}")
                t = torch.from_numpy(tile[None, None]).to(device=device, dtype=torch.float32)
                pred = generator(t).detach().float().cpu().numpy()[0, 0]
                acc[yc : yc + p, xc : xc + p] += pred.astype(np.float64) * weight
                wacc[yc : yc + p, xc : xc + p] += weight

    if not np.all(wacc > 0):
        raise RuntimeError("tiled inference left uncovered canvas pixels (zero weight)")
    out_canvas = (acc / wacc).astype(np.float32)
    if not np.isfinite(out_canvas).all():
        raise RuntimeError("tiled inference produced NaN/Inf")
    return out_canvas[ha : ha + h, ha : ha + w]


def infer_patient_volume_tiled(
    generator: torch.nn.Module,
    mr: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
    *,
    geometry: dict[str, Any],
    mri_norm_params: dict[str, Any] | None = None,
    ct: np.ndarray | None = None,
    min_mask_fraction: float = 0.01,
    ct_min_hu: float = -1024.0,
    ct_max_hu: float = 3071.0,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = INFER_STRIDE,
    halo: int = HALO,
) -> dict[str, Any]:
    """Native-volume MRI→sCT via tiled patches; Protocol-A-compatible result keys."""
    if mr.shape != mask.shape:
        raise ValueError(f"MRI/mask shape mismatch: {mr.shape} vs {mask.shape}")
    if mr.ndim != 3:
        raise ValueError(f"expected ZYX volume, got {mr.shape}")

    # MRI assumed already volume-normalized by caller when mri_norm_params provided
    # and ``mr`` is normalized; if params is None, caller must pass normalized mr.
    mr_n = np.asarray(mr, dtype=np.float32)
    keep = retained_indices(mask, min_mask_fraction)
    z_dim, h, w = mr_n.shape
    sct_norm = np.full((z_dim, h, w), -1.0, dtype=np.float32)
    for z in keep:
        sct_norm[int(z)] = predict_slice_tiled(
            generator,
            mr_n[int(z)],
            device,
            patch_size=patch_size,
            stride=stride,
            halo=halo,
        )
    sct_hu = denormalize_ct(sct_norm, ct_min_hu, ct_max_hu)
    result: dict[str, Any] = {
        "sct_hu": sct_hu,
        "geometry": geometry,
        "mri_normalization": mri_norm_params,
        "retained_indices": keep,
        "has_ground_truth": ct is not None,
        "generator_in_channels": int(getattr(generator, "in_channels", 1)),
        "inference_backend": "tiled_native_patch",
        "blend_kernel": BLEND_KERNEL_NAME,
        "blend_eps": float(BLEND_EPS),
        "patch_size": int(patch_size),
        "stride": int(stride),
        "halo": int(halo),
        "mask": mask,
    }
    if ct is not None:
        from synthrad_sct.evaluation.error_maps import spatial_error_map

        ct_a = np.asarray(ct, dtype=np.float32)
        if ct_a.shape != sct_hu.shape:
            raise ValueError(f"CT/sCT shape mismatch: {ct_a.shape} vs {sct_hu.shape}")
        error, summary = spatial_error_map(sct_hu, ct_a, mask)
        result.update({"gt_ct_hu": ct_a, "error_map_hu": error, "error_summary": summary})
    return result


class IdentityGenerator(torch.nn.Module):
    """Test double: output equals input."""

    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
