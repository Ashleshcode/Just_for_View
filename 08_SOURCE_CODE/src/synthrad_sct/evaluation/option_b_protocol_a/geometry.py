"""Geometry / coverage asserts for Protocol A native-volume evaluation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from synthrad_sct.data.mha_io import geometries_match
from synthrad_sct.data.native_volume_store import assert_inplane_spacing_1mm
from synthrad_sct.evaluation.option_b_protocol_a.constants import SPACING_ATOL_MM
from synthrad_sct.evaluation.option_b_protocol_a.safety import ProtocolAEvalSafetyError


def assert_zyx_volumes_match(
    *arrays: np.ndarray,
    names: Sequence[str] | None = None,
) -> None:
    if len(arrays) < 2:
        return
    ref = arrays[0]
    if ref.ndim != 3:
        raise ProtocolAEvalSafetyError(f"expected ZYX 3D volume, got shape {ref.shape}")
    labels = list(names) if names is not None else [f"arr{i}" for i in range(len(arrays))]
    for name, arr in zip(labels[1:], arrays[1:], strict=False):
        if arr.shape != ref.shape:
            raise ProtocolAEvalSafetyError(
                f"shape mismatch: {labels[0]}={ref.shape} vs {name}={arr.shape}"
            )


def assert_geometry_match(a: Mapping[str, Any], b: Mapping[str, Any]) -> None:
    if not geometries_match(dict(a), dict(b), atol=SPACING_ATOL_MM):
        raise ProtocolAEvalSafetyError(
            f"geometry mismatch (spacing/origin/direction); a={a} b={b}"
        )
    assert_inplane_spacing_1mm(dict(a), atol=SPACING_ATOL_MM)


def assert_finite_prediction(pred: np.ndarray) -> None:
    if not np.isfinite(pred).all():
        raise ProtocolAEvalSafetyError("prediction contains non-finite values")


def assert_outline_mask(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    if not m.any():
        raise ProtocolAEvalSafetyError("patient outline mask is empty")
    return m


def assert_tile_coverage_complete(weight_canvas: np.ndarray) -> None:
    """Reject uncovered or all-zero weight accumulation from tiled blend."""
    if weight_canvas.size == 0:
        raise ProtocolAEvalSafetyError("empty tile weight canvas")
    if not np.all(weight_canvas > 0):
        raise ProtocolAEvalSafetyError("tiled inference left uncovered voxels (zero weight)")
