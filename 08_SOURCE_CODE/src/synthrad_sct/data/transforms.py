"""Paired geometric augmentations applied identically to MRI, CT, and mask."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import affine_transform, rotate, zoom


def paired_horizontal_flip(
    mr: np.ndarray, ct: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return mr[:, ::-1].copy(), ct[:, ::-1].copy(), mask[:, ::-1].copy()


def paired_rotate(
    mr: np.ndarray,
    ct: np.ndarray,
    mask: np.ndarray,
    angle_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if abs(angle_deg) < 1e-6:
        return mr, ct, mask
    kw = {"reshape": False, "mode": "nearest"}
    return (
        rotate(mr, angle_deg, order=1, **kw).astype(np.float32),
        rotate(ct, angle_deg, order=1, **kw).astype(np.float32),
        rotate(mask, angle_deg, order=0, **kw).astype(np.float32),
    )


def paired_scale(
    mr: np.ndarray,
    ct: np.ndarray,
    mask: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if abs(scale - 1.0) < 1e-6:
        return mr, ct, mask
    h, w = mr.shape
    mr_z = zoom(mr, scale, order=1)
    ct_z = zoom(ct, scale, order=1)
    mask_z = zoom(mask, scale, order=0)
    return _center_crop_or_pad(mr_z, h, w), _center_crop_or_pad(ct_z, h, w), _center_crop_or_pad(
        mask_z, h, w
    )


def paired_translate(
    mr: np.ndarray,
    ct: np.ndarray,
    mask: np.ndarray,
    shift_y: float,
    shift_x: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if abs(shift_y) < 1e-6 and abs(shift_x) < 1e-6:
        return mr, ct, mask
    matrix = np.eye(2)
    offset = np.array([-shift_y, -shift_x], dtype=np.float64)
    return (
        affine_transform(mr, matrix, offset=offset, order=1).astype(np.float32),
        affine_transform(ct, matrix, offset=offset, order=1).astype(np.float32),
        affine_transform(mask, matrix, offset=offset, order=0).astype(np.float32),
    )


def _center_crop_or_pad(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.float32)
    ah, aw = arr.shape
    src_y0 = max(0, (ah - h) // 2)
    src_x0 = max(0, (aw - w) // 2)
    dst_y0 = max(0, (h - ah) // 2)
    dst_x0 = max(0, (w - aw) // 2)
    copy_h = min(h, ah)
    copy_w = min(w, aw)
    out[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = arr[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]
    return out


class PairedAugmentor:
    """Config-driven paired augmentation for training only."""

    def __init__(self, cfg: dict[str, Any], rng: np.random.Generator | None = None):
        self.cfg = cfg or {}
        self.enabled = bool(self.cfg.get("enabled", False))
        self.rng = rng or np.random.default_rng()

    def _sample_geom(self, height: int, width: int) -> dict[str, Any]:
        """Sample geometric transform parameters once (shared across all planes)."""
        do_flip = bool(self.cfg.get("horizontal_flip", True)) and self.rng.random() < 0.5
        rot = float(self.cfg.get("rotation_deg", 0.0))
        angle = float(self.rng.uniform(-rot, rot)) if rot > 0 else 0.0
        tfrac = float(self.cfg.get("translation_fraction", 0.0))
        if tfrac > 0:
            sy = float(self.rng.uniform(-tfrac, tfrac) * height)
            sx = float(self.rng.uniform(-tfrac, tfrac) * width)
        else:
            sy, sx = 0.0, 0.0
        smin = float(self.cfg.get("scale_min", 1.0))
        smax = float(self.cfg.get("scale_max", 1.0))
        if abs(smax - smin) > 1e-6 or abs(smin - 1.0) > 1e-6:
            scale = float(self.rng.uniform(smin, smax))
        else:
            scale = 1.0
        return {"flip": do_flip, "angle": angle, "sy": sy, "sx": sx, "scale": scale}

    @staticmethod
    def _apply_geom_2d(
        mr: np.ndarray,
        ct: np.ndarray,
        mask: np.ndarray,
        geom: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if geom["flip"]:
            mr, ct, mask = paired_horizontal_flip(mr, ct, mask)
        if abs(float(geom["angle"])) >= 1e-6:
            mr, ct, mask = paired_rotate(mr, ct, mask, float(geom["angle"]))
        if abs(float(geom["sy"])) >= 1e-6 or abs(float(geom["sx"])) >= 1e-6:
            mr, ct, mask = paired_translate(mr, ct, mask, float(geom["sy"]), float(geom["sx"]))
        if abs(float(geom["scale"]) - 1.0) >= 1e-6:
            mr, ct, mask = paired_scale(mr, ct, mask, float(geom["scale"]))
        return (
            mr.astype(np.float32),
            ct.astype(np.float32),
            mask.astype(np.float32),
        )

    def __call__(
        self, mr: np.ndarray, ct: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Augment a single 2D MRI plane with paired CT and mask (V1 path)."""
        if not self.enabled:
            return mr, ct, mask
        if mr.ndim != 2 or ct.ndim != 2 or mask.ndim != 2:
            raise ValueError(
                "PairedAugmentor.__call__ expects 2D arrays (H, W); "
                f"got mr={mr.shape}, ct={ct.shape}, mask={mask.shape}. "
                "Use apply_synced() for multi-plane MRI stacks."
            )
        geom = self._sample_geom(mr.shape[0], mr.shape[1])
        return self._apply_geom_2d(mr, ct, mask, geom)

    def apply_synced(
        self,
        mr_planes: list[np.ndarray],
        ct: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        """Apply one sampled geometric transform to every MRI plane, CT, and mask.

        MRI planes remain separate 2D arrays so existing 2D helpers stay correct.
        Stack into channels only after this method returns.
        """
        if not mr_planes:
            raise ValueError("mr_planes must be a non-empty list of 2D arrays")
        for i, plane in enumerate(mr_planes):
            if plane.ndim != 2:
                raise ValueError(f"mr_planes[{i}] must be 2D (H, W), got shape {plane.shape}")
            if plane.shape != mr_planes[0].shape:
                raise ValueError(
                    f"mr_planes[{i}] shape {plane.shape} != mr_planes[0] shape {mr_planes[0].shape}"
                )
        if ct.ndim != 2 or mask.ndim != 2:
            raise ValueError(f"ct and mask must be 2D, got {ct.shape}, {mask.shape}")
        if ct.shape != mr_planes[0].shape or mask.shape != mr_planes[0].shape:
            raise ValueError(
                f"ct/mask shape must match MRI planes {mr_planes[0].shape}, "
                f"got ct={ct.shape}, mask={mask.shape}"
            )

        if not self.enabled:
            return (
                [p.astype(np.float32) for p in mr_planes],
                ct.astype(np.float32),
                mask.astype(np.float32),
            )

        geom = self._sample_geom(mr_planes[0].shape[0], mr_planes[0].shape[1])
        # Apply the same geometry to each MRI plane with a fresh CT/mask copy so
        # intermediate ops do not accumulate; final CT/mask come from the last
        # consistent application (identical ops → identical CT/mask each time).
        out_planes: list[np.ndarray] = []
        ct_out = ct
        mask_out = mask
        for plane in mr_planes:
            p, ct_out, mask_out = self._apply_geom_2d(plane, ct, mask, geom)
            out_planes.append(p)
        return out_planes, ct_out, mask_out

    def describe(self) -> str:
        if not self.enabled:
            return "augmentation: disabled"
        keys = (
            "horizontal_flip",
            "rotation_deg",
            "translation_fraction",
            "scale_min",
            "scale_max",
        )
        parts = [f"{k}={self.cfg.get(k)}" for k in keys]
        return "augmentation: enabled (" + ", ".join(parts) + ")"
