"""Unit tests for physical superior/inferior slice labeling."""

from __future__ import annotations

import numpy as np
import pytest

from synthrad_sct.evaluation.registration_qc_slices import (
    image_z_increases_superior,
    slice_indices_physical,
    superior_coordinate_mm,
)

IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
FLIP_Z = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
SPACING = (1.0, 1.0, 3.0)
ORIGIN = (0.0, 0.0, -100.0)


def _mask_occupied(n_z: int = 120, y: int = 32, x: int = 32, lo: int = 20, hi: int = 100) -> np.ndarray:
    m = np.zeros((n_z, y, x), dtype=np.float32)
    m[lo : hi + 1] = 1.0
    return m


def test_identity_direction_z_increases_superior():
    assert image_z_increases_superior(
        origin=ORIGIN, spacing=SPACING, direction=IDENTITY
    )


def test_flipped_z_direction_decreases_superior():
    assert not image_z_increases_superior(
        origin=ORIGIN, spacing=SPACING, direction=FLIP_Z
    )


def test_identity_labels_high_index_superior():
    mask = _mask_occupied()
    labeled = slice_indices_physical(
        mask, origin=ORIGIN, spacing=SPACING, direction=IDENTITY
    )
    by = {lab: (z, meta) for lab, z, meta in labeled}
    assert by["superior"][0] > by["inferior"][0]
    assert by["superior"][1]["lps_superior_mm"] > by["inferior"][1]["lps_superior_mm"]
    assert by["superior"][1]["image_z_increases_superior"] is True


def test_flipped_z_labels_low_index_superior():
    mask = _mask_occupied()
    labeled = slice_indices_physical(
        mask, origin=ORIGIN, spacing=SPACING, direction=FLIP_Z
    )
    by = {lab: (z, meta) for lab, z, meta in labeled}
    # With FLIP_Z, low array z is more superior
    assert by["superior"][0] < by["inferior"][0]
    assert by["superior"][1]["lps_superior_mm"] > by["inferior"][1]["lps_superior_mm"]
    assert by["superior"][1]["image_z_increases_superior"] is False


def test_empty_mask_fallback_identity():
    mask = np.zeros((90, 16, 16), dtype=np.float32)
    labeled = slice_indices_physical(
        mask, origin=ORIGIN, spacing=SPACING, direction=IDENTITY
    )
    by = {lab: (z, meta) for lab, z, meta in labeled}
    assert by["superior"][1]["empty_mask_fallback"] is True
    assert by["superior"][0] > by["inferior"][0]
    assert by["superior"][1]["lps_superior_mm"] > by["inferior"][1]["lps_superior_mm"]


def test_empty_mask_fallback_flipped():
    mask = np.zeros((90, 16, 16), dtype=np.float32)
    labeled = slice_indices_physical(
        mask, origin=ORIGIN, spacing=SPACING, direction=FLIP_Z
    )
    by = {lab: (z, meta) for lab, z, meta in labeled}
    assert by["superior"][0] < by["inferior"][0]
    assert by["superior"][1]["lps_superior_mm"] > by["inferior"][1]["lps_superior_mm"]


def test_central_unchanged_densest_middle_third():
    mask = _mask_occupied(lo=10, hi=109)
    # Occupancy density is (mask > 0).sum — sparse all slices then fill z=60
    mask[10:110] = 0.0
    mask[10:110, 0, 0] = 1.0  # keep span occupied
    mask[60] = 1.0  # densest in middle third
    labeled = slice_indices_physical(
        mask, origin=ORIGIN, spacing=SPACING, direction=IDENTITY
    )
    by = {lab: z for lab, z, _ in labeled}
    assert by["central"] == 60


def test_superior_coord_matches_affine():
    # identity: phys_z = origin_z + array_z * spacing_z
    z = 40
    got = superior_coordinate_mm(
        z,
        shape_zyx=(100, 8, 8),
        origin=ORIGIN,
        spacing=SPACING,
        direction=IDENTITY,
    )
    assert got == pytest.approx(ORIGIN[2] + z * SPACING[2])
