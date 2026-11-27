"""Paired native-patch augmentation with valid-geometry tracking.

Freeze §C — do **not** reuse legacy ``PairedAugmentor`` (mid-HU zero fill).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import affine_transform, rotate, zoom

from synthrad_sct.data.patch_padding import (
    MIN_PATCH_BODY_FRACTION,
    PAD_VALUE_BODY,
    PAD_VALUE_CT,
    PAD_VALUE_MR,
    PAD_VALUE_VALID,
    body_mask_fraction,
)


def _require_2d_quad(
    mr: np.ndarray,
    ct: np.ndarray,
    body: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arrays = {"mr": mr, "ct": ct, "body_mask": body, "valid_mask": valid}
    for name, arr in arrays.items():
        if not isinstance(arr, np.ndarray) or arr.ndim != 2:
            raise ValueError(f"{name} must be 2D ndarray, got {type(arr)} shape={getattr(arr, 'shape', None)}")
    if not (mr.shape == ct.shape == body.shape == valid.shape):
        raise ValueError(
            f"shape mismatch mr{mr.shape} ct{ct.shape} body{body.shape} valid{valid.shape}"
        )
    return (
        np.asarray(mr, dtype=np.float32),
        np.asarray(ct, dtype=np.float32),
        (np.asarray(body, dtype=np.float32) > 0).astype(np.float32),
        (np.asarray(valid, dtype=np.float32) > 0).astype(np.float32),
    )


def _flip_h(arr: np.ndarray) -> np.ndarray:
    return arr[:, ::-1].copy()


def _rotate_fill(
    arr: np.ndarray,
    angle: float,
    *,
    order: int,
    cval: float,
) -> np.ndarray:
    if abs(angle) < 1e-6:
        return arr.astype(np.float32, copy=True)
    # Explicit cval — never rely on mid-HU zeros.
    return rotate(
        arr,
        angle,
        reshape=False,
        order=order,
        mode="constant",
        cval=float(cval),
        prefilter=order > 0,
    ).astype(np.float32)


def _translate_fill(
    arr: np.ndarray,
    shift_y: float,
    shift_x: float,
    *,
    order: int,
    cval: float,
) -> np.ndarray:
    if abs(shift_y) < 1e-6 and abs(shift_x) < 1e-6:
        return arr.astype(np.float32, copy=True)
    matrix = np.eye(2)
    offset = np.array([-shift_y, -shift_x], dtype=np.float64)
    return affine_transform(
        arr,
        matrix,
        offset=offset,
        order=order,
        mode="constant",
        cval=float(cval),
        prefilter=order > 0,
    ).astype(np.float32)


def _center_crop_or_pad_fill(arr: np.ndarray, h: int, w: int, *, cval: float) -> np.ndarray:
    out = np.full((h, w), float(cval), dtype=np.float32)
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


def _scale_fill(
    arr: np.ndarray,
    scale: float,
    *,
    order: int,
    cval: float,
) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return arr.astype(np.float32, copy=True)
    h, w = arr.shape
    zoomed = zoom(arr, scale, order=order, mode="constant", cval=float(cval), prefilter=order > 0)
    return _center_crop_or_pad_fill(zoomed.astype(np.float32), h, w, cval=cval)


def apply_geom_quad(
    mr: np.ndarray,
    ct: np.ndarray,
    body: np.ndarray,
    valid: np.ndarray,
    geom: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply one geometry dict to all four tensors with frozen fills."""
    mr, ct, body, valid = _require_2d_quad(mr, ct, body, valid)
    if geom.get("flip"):
        mr, ct, body, valid = _flip_h(mr), _flip_h(ct), _flip_h(body), _flip_h(valid)
    angle = float(geom.get("angle", 0.0))
    if abs(angle) >= 1e-6:
        mr = _rotate_fill(mr, angle, order=1, cval=PAD_VALUE_MR)
        ct = _rotate_fill(ct, angle, order=1, cval=PAD_VALUE_CT)
        body = _rotate_fill(body, angle, order=0, cval=PAD_VALUE_BODY)
        valid = _rotate_fill(valid, angle, order=0, cval=PAD_VALUE_VALID)
        body = (body > 0.5).astype(np.float32)
        valid = (valid > 0.5).astype(np.float32)
        # Body cannot exist outside valid geometry.
        body = body * valid
    sy, sx = float(geom.get("sy", 0.0)), float(geom.get("sx", 0.0))
    if abs(sy) >= 1e-6 or abs(sx) >= 1e-6:
        mr = _translate_fill(mr, sy, sx, order=1, cval=PAD_VALUE_MR)
        ct = _translate_fill(ct, sy, sx, order=1, cval=PAD_VALUE_CT)
        body = _translate_fill(body, sy, sx, order=0, cval=PAD_VALUE_BODY)
        valid = _translate_fill(valid, sy, sx, order=0, cval=PAD_VALUE_VALID)
        body = (body > 0.5).astype(np.float32) * (valid > 0.5).astype(np.float32)
        valid = (valid > 0.5).astype(np.float32)
    scale = float(geom.get("scale", 1.0))
    if abs(scale - 1.0) >= 1e-6:
        mr = _scale_fill(mr, scale, order=1, cval=PAD_VALUE_MR)
        ct = _scale_fill(ct, scale, order=1, cval=PAD_VALUE_CT)
        body = _scale_fill(body, scale, order=0, cval=PAD_VALUE_BODY)
        valid = _scale_fill(valid, scale, order=0, cval=PAD_VALUE_VALID)
        body = (body > 0.5).astype(np.float32) * (valid > 0.5).astype(np.float32)
        valid = (valid > 0.5).astype(np.float32)
    return (
        mr.astype(np.float32),
        ct.astype(np.float32),
        body.astype(np.float32),
        valid.astype(np.float32),
    )


class NativePatchAugmentor:
    """Config-driven paired augmentor for native patches (train only)."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        rng: np.random.Generator | None = None,
        min_body_fraction: float = MIN_PATCH_BODY_FRACTION,
        max_retries: int = 10,
    ):
        self.cfg = cfg or {"enabled": False}
        self.enabled = bool(self.cfg.get("enabled", False))
        self.rng = rng or np.random.default_rng()
        self.min_body_fraction = float(min_body_fraction)
        self.max_retries = int(max_retries)
        self.n_attempts = 0
        self.n_accepted = 0
        self.n_rejected_body_frac = 0
        self.n_failures = 0

    def sample_geom(self, height: int, width: int) -> dict[str, Any]:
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

    def __call__(
        self,
        mr: np.ndarray,
        ct: np.ndarray,
        body_mask: np.ndarray,
        valid_mask: np.ndarray,
    ) -> dict[str, Any]:
        """Augment with body-fraction gate and retries.

        Returns dict with ``mr, ct, body_mask, valid_mask, body_frac, n_retries, accepted``.
        """
        mr0, ct0, body0, valid0 = _require_2d_quad(mr, ct, body_mask, valid_mask)
        if not self.enabled:
            frac = body_mask_fraction(body0)
            self.n_attempts += 1
            self.n_accepted += 1
            return {
                "mr": mr0,
                "ct": ct0,
                "body_mask": body0,
                "valid_mask": valid0,
                "body_frac": frac,
                "n_retries": 0,
                "accepted": True,
            }

        h, w = mr0.shape
        last: dict[str, Any] | None = None
        for attempt in range(self.max_retries + 1):
            self.n_attempts += 1
            geom = self.sample_geom(h, w)
            mr_a, ct_a, body_a, valid_a = apply_geom_quad(mr0, ct0, body0, valid0, geom)
            frac = body_mask_fraction(body_a)
            last = {
                "mr": mr_a,
                "ct": ct_a,
                "body_mask": body_a,
                "valid_mask": valid_a,
                "body_frac": frac,
                "n_retries": attempt,
                "accepted": frac >= self.min_body_fraction,
                "geom": geom,
            }
            if last["accepted"]:
                self.n_accepted += 1
                return last
            self.n_rejected_body_frac += 1
        self.n_failures += 1
        assert last is not None
        last["accepted"] = False
        return last

    def counters(self) -> dict[str, int]:
        return {
            "n_attempts": int(self.n_attempts),
            "n_accepted": int(self.n_accepted),
            "n_rejected_body_frac": int(self.n_rejected_body_frac),
            "n_failures": int(self.n_failures),
        }
