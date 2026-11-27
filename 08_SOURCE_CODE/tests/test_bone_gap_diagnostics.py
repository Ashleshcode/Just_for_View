"""Unit tests for bone-gap diagnostic helpers (synthetic volumes)."""

from __future__ import annotations

import numpy as np

from synthrad_sct.evaluation.bone_gap_diagnostics import (
    bone_mask_overlap,
    boundary_interior_masks,
    calibration_slope_intercept,
    ct_resize_roundtrip_floor,
    hu_bin_errors,
    patient_bone_diagnostic,
)


def test_bone_mask_overlap_perfect():
    gt = np.zeros((4, 16, 16), np.float32)
    pred = np.zeros_like(gt)
    mask = np.ones_like(gt)
    gt[:, 4:12, 4:12] = 800.0
    pred[:, 4:12, 4:12] = 800.0
    ov = bone_mask_overlap(pred, gt, mask)
    assert ov["recall"] == 1.0
    assert ov["precision"] == 1.0
    assert ov["dice"] == 1.0


def test_calibration_underestimation_slope_lt_one():
    rng = np.random.default_rng(0)
    ref = rng.uniform(200, 1500, size=(8, 32, 32)).astype(np.float32)
    pred = 0.5 * ref + 50.0
    region = ref >= 200
    cal = calibration_slope_intercept(pred, ref, region)
    assert 0.4 < cal["slope"] < 0.6
    assert cal["r2"] > 0.99


def test_hu_bins_counts():
    gt = np.zeros((2, 8, 8), np.float32)
    pred = np.zeros_like(gt)
    mask = np.ones_like(gt)
    gt[0, 0, 0] = 300
    gt[0, 0, 1] = 700
    gt[0, 0, 2] = 1200
    pred[0, 0, :] = gt[0, 0, :] - 100
    bins = hu_bin_errors(pred, gt, mask)
    assert bins["bone_200_500"]["n_voxels"] == 1
    assert bins["bone_500_1000"]["n_voxels"] == 1
    assert bins["bone_ge_1000"]["n_voxels"] == 1
    assert bins["bone_ge_1000"]["signed_mean_hu"] == -100.0


def test_boundary_interior_physical_spacing():
    bone = np.zeros((5, 21, 21), dtype=bool)
    bone[2, 5:16, 5:16] = True
    interior, boundary, meta = boundary_interior_masks(bone, (1.0, 1.0, 3.0), boundary_mm=2.0)
    assert meta["n_interior"] + meta["n_boundary"] == int(bone.sum())
    assert interior.any() and boundary.any()
    # Boundary should include the outer ring of the in-plane square
    assert boundary[2, 5, 10]
    assert interior[2, 10, 10]


def test_resize_floor_small_on_smooth_field():
    ct = np.full((3, 64, 64), 400.0, np.float32)
    mask = np.ones_like(ct)
    floor = ct_resize_roundtrip_floor(ct, mask, image_size=(32, 32))
    assert floor["ref_bone"]["mae_hu"] < 5.0


def test_patient_diagnostic_bundle_keys():
    gt = np.full((4, 24, 24), -100.0, np.float32)
    pred = gt.copy()
    mask = np.ones_like(gt)
    gt[:, 8:16, 8:16] = 900.0
    pred[:, 8:16, 8:16] = 100.0  # below bone threshold → FN + underestimation
    diag = patient_bone_diagnostic(pred, gt, mask, (1.0, 1.0, 3.0))
    assert diag["bone_hu"]["signed_mean_hu"] < 0
    assert diag["mask_overlap"]["recall"] < 1.0
    assert diag["hu_bins"]["bone_500_1000"]["n_voxels"] > 0
