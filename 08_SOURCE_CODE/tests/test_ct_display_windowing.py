"""CPU-only checks for CT/sCT display windowing (synthetic arrays only)."""

from __future__ import annotations

import numpy as np
import pytest

from synthrad_sct.evaluation.visualization import (
    apply_ct_window,
    ct_hu_to_display,
    ct_window_bounds,
)


def test_window_bounds_soft_tissue():
    assert ct_window_bounds(40.0, 400.0) == (-160.0, 240.0)


def test_window_bounds_rejects_nonpositive_width():
    with pytest.raises(ValueError):
        ct_window_bounds(40.0, 0.0)


def test_display_values_at_and_beyond_window_boundaries():
    hu = np.array([-1024.0, -160.0, 40.0, 240.0, 3071.0], dtype=np.float32)
    disp = ct_hu_to_display(hu, 40.0, 400.0)
    np.testing.assert_allclose(disp, [0.0, 0.0, 0.5, 1.0, 1.0])


def test_display_is_linear_inside_window():
    hu = np.linspace(-160.0, 240.0, 9)
    np.testing.assert_allclose(ct_hu_to_display(hu, 40.0, 400.0), np.linspace(0.0, 1.0, 9))


def test_bone_window_mapping():
    # Project bone preset: W/L 1500/300 → [-450, 1050] HU.
    assert ct_window_bounds(300.0, 1500.0) == (-450.0, 1050.0)
    hu = np.array([-450.0, 300.0, 1050.0, 2000.0])
    np.testing.assert_allclose(ct_hu_to_display(hu, 300.0, 1500.0), [0.0, 0.5, 1.0, 1.0])


def test_no_extra_denormalization():
    # 0 HU (water) must stay at its windowed position; a second denormalize_ct
    # would move it to ~1023.5 HU and saturate it to 1.0.
    assert ct_hu_to_display(np.array([0.0]), 40.0, 400.0)[0] == pytest.approx(0.4)


def test_soft_tissue_ct_is_not_binary():
    hu = np.array([-50.0, 0.0, 40.0, 100.0])
    disp = ct_hu_to_display(hu, 40.0, 400.0)
    assert np.all((disp > 0.0) & (disp < 1.0))


def test_legacy_pack_mapping_was_binary():
    # Documents the original defect: apply_ct_window returns HU, so clipping to [0, 1]
    # sends every soft-tissue value to 0 or 1.
    hu = np.array([-50.0, 0.0, 0.5, 40.0, 100.0])
    legacy = np.clip(apply_ct_window(hu, 40.0, 400.0), 0.0, 1.0)
    assert set(np.unique(legacy)).issubset({0.0, 0.5, 1.0})
    assert np.sum((legacy > 0) & (legacy < 1)) == 1  # only the sub-1-HU value survives


def test_display_does_not_modify_input():
    hu = np.array([[-1024.0, 40.0], [300.0, 3000.0]], dtype=np.float32)
    before = hu.copy()
    ct_hu_to_display(hu, 40.0, 400.0)
    np.testing.assert_array_equal(hu, before)


def test_same_parameters_give_identical_mapping_for_all_sources():
    rng = np.random.default_rng(0)
    shared = rng.uniform(-1024, 3071, size=(8, 8)).astype(np.float32)
    ref, base, dense = shared.copy(), shared.copy(), shared.copy()
    outs = [ct_hu_to_display(a, 40.0, 400.0) for a in (ref, base, dense)]
    np.testing.assert_array_equal(outs[0], outs[1])
    np.testing.assert_array_equal(outs[0], outs[2])
