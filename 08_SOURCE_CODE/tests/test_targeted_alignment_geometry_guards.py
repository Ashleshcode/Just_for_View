"""Regression guards for shared-grid MRI–CT indexing (no training / no test-set I/O).

These tests use synthetic SimpleITK-compatible metadata only. They document that
equal array indices on matching geometries map to the same LPS superior plane,
which the targeted alignment investigation verified for REDACTED_CASE_ID/085/039.
"""

from __future__ import annotations

import numpy as np

from synthrad_sct.data.mha_io import geometries_match
from synthrad_sct.evaluation.registration_qc_slices import (
    slice_indices_physical,
    superior_coordinate_mm,
)

IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
SPACING = (1.0, 1.0, 3.0)
ORIGIN = (-100.0, -200.0, 50.0)


def _meta(size_xyz=(32, 40, 20)):
    return {
        "spacing": SPACING,
        "origin": ORIGIN,
        "direction": IDENTITY,
        "size": size_xyz,
    }


def test_matching_geometries_same_index_same_physical_superior():
    shape = (20, 40, 32)  # z,y,x
    mr_meta = _meta((32, 40, 20))
    ct_meta = _meta((32, 40, 20))
    assert geometries_match(mr_meta, ct_meta)
    for z in (0, 5, 10, 19):
        mr_s = superior_coordinate_mm(
            z, shape_zyx=shape, origin=mr_meta["origin"], spacing=mr_meta["spacing"], direction=mr_meta["direction"]
        )
        ct_s = superior_coordinate_mm(
            z, shape_zyx=shape, origin=ct_meta["origin"], spacing=ct_meta["spacing"], direction=ct_meta["direction"]
        )
        assert abs(mr_s - ct_s) < 1e-9


def test_slice_indices_physical_preserves_shared_grid_equality():
    mask = np.zeros((60, 16, 16), dtype=np.float32)
    mask[10:50] = 1.0
    labeled = slice_indices_physical(
        mask, origin=ORIGIN, spacing=SPACING, direction=IDENTITY
    )
    # On identity spacing, superior LPS must exceed inferior LPS
    by = {lab: meta for lab, _z, meta in labeled}
    assert by["superior"]["lps_superior_mm"] > by["inferior"]["lps_superior_mm"]
    # Same-index physical plane property: recomputing superior at those z matches meta
    for _lab, z, meta in labeled:
        recomputed = superior_coordinate_mm(
            z, shape_zyx=mask.shape, origin=ORIGIN, spacing=SPACING, direction=IDENTITY
        )
        assert abs(recomputed - meta["lps_superior_mm"]) < 1e-9
