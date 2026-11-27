"""CPU unit tests for native patch extraction / padding (Phase 1)."""

from __future__ import annotations

import numpy as np
import pytest

from synthrad_sct.data.patch_padding import (
    DEFAULT_PATCH_SIZE,
    body_mask_fraction,
    extract_native_patch,
)


def _make_slice(h: int, w: int, *, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mr = rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32)
    ct = rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32)
    body = np.zeros((h, w), dtype=np.float32)
    # Central ellipse-ish body; leave a border of real background.
    body[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
    return mr, ct, body


def test_fully_in_bounds_extraction():
    mr, ct, body = _make_slice(400, 400)
    out = extract_native_patch(mr, ct, body, (10, 20), patch_size=256)
    assert out["mr"].shape == (256, 256)
    assert out["valid_mask"].shape == (256, 256)
    assert np.allclose(out["mr"], mr[10:266, 20:276])
    assert np.allclose(out["ct"], ct[10:266, 20:276])
    assert np.allclose(out["body_mask"], body[10:266, 20:276])
    assert np.all(out["valid_mask"] == 1.0)


def test_negative_y_origin():
    mr, ct, body = _make_slice(300, 300)
    out = extract_native_patch(mr, ct, body, (-128, 0), patch_size=256)
    assert np.all(out["valid_mask"][:128, :] == 0.0)
    assert np.all(out["valid_mask"][128:, :] == 1.0)
    assert np.allclose(out["mr"][:128], -1.0)
    assert np.allclose(out["mr"][128:], mr[0:128, 0:256])
    assert np.allclose(out["body_mask"][:128], 0.0)


def test_negative_x_origin():
    mr, ct, body = _make_slice(300, 300)
    out = extract_native_patch(mr, ct, body, (0, -128), patch_size=256)
    assert np.all(out["valid_mask"][:, :128] == 0.0)
    assert np.all(out["valid_mask"][:, 128:] == 1.0)
    assert np.allclose(out["ct"][:, :128], -1.0)
    assert np.allclose(out["ct"][:, 128:], ct[0:256, 0:128])


def test_overhang_bottom_and_right():
    mr, ct, body = _make_slice(300, 300)
    # y0 = 300 - 128 = 172: native rows 172..299 = 128 rows, pad 128 at bottom.
    y0, x0 = 300 - 128, 300 - 128
    out = extract_native_patch(mr, ct, body, (y0, x0), patch_size=256)
    assert np.all(out["valid_mask"][:128, :128] == 1.0)
    assert np.all(out["valid_mask"][128:, :] == 0.0)
    assert np.all(out["valid_mask"][:, 128:] == 0.0)
    assert np.allclose(out["mr"][128:, :], -1.0)
    assert np.allclose(out["mr"][:128, :128], mr[y0:300, x0:300])


def test_overhang_multiple_sides_corner():
    mr, ct, body = _make_slice(280, 280)
    out = extract_native_patch(mr, ct, body, (-128, -128), patch_size=256)
    # Only bottom-right 128×128 of patch overlaps native [0,128)×[0,128)
    assert int(out["valid_mask"].sum()) == 128 * 128
    assert np.all(out["valid_mask"][128:, 128:] == 1.0)
    assert np.allclose(out["mr"][128:, 128:], mr[0:128, 0:128])
    assert np.allclose(out["mr"][:128, :], -1.0)


def test_native_dimensions_below_256():
    mr, ct, body = _make_slice(200, 180, seed=3)
    # Origin chosen so the full native FOV fits inside 256 (legal §D.6.2 range).
    y0, x0 = 200 - 256, 180 - 256  # (-56, -76)
    out = extract_native_patch(mr, ct, body, (y0, x0), patch_size=256)
    assert out["mr"].shape == (256, 256)
    assert int(out["valid_mask"].sum()) == 200 * 180
    assert np.allclose(out["mr"][-y0 : -y0 + 200, -x0 : -x0 + 180], mr)
    assert np.allclose(out["ct"][0, 0], -1.0)
    # Halo-corner origin only covers 128×128 of a 200×180 FOV inside one patch.
    corner = extract_native_patch(mr, ct, body, (-128, -128), patch_size=256)
    assert int(corner["valid_mask"].sum()) == 128 * 128


def test_exactly_128_pixel_boundary_overhang():
    mr, ct, body = _make_slice(400, 400)
    out = extract_native_patch(mr, ct, body, (-128, 50), patch_size=256)
    assert np.all(out["valid_mask"][:128, :] == 0.0)
    assert np.all(out["valid_mask"][128:, :] == 1.0)
    assert int((out["valid_mask"] == 0).sum()) == 128 * 256


def test_real_background_remains_valid_outside_body():
    mr, ct, body = _make_slice(300, 300)
    # Origin fully inside FOV but covers body border so both body and background appear.
    out = extract_native_patch(mr, ct, body, (0, 0), patch_size=256)
    assert np.all(out["valid_mask"] == 1.0)
    bg = (out["body_mask"] == 0) & (out["valid_mask"] == 1)
    assert bool(bg.any())
    # Pad region empty for this origin.
    assert not bool(((out["valid_mask"] == 0) & (out["body_mask"] > 0)).any())


def test_body_fraction_denominator_includes_pad():
    mr, ct, body = _make_slice(200, 200)
    # Single body pixel at (0,0); origin (-255,-255) → that pixel at patch (255,255)
    body[:, :] = 0
    body[0, 0] = 1
    out = extract_native_patch(mr, ct, body, (-255, -255), patch_size=256)
    assert out["body_mask"][255, 255] == 1.0
    frac = body_mask_fraction(out["body_mask"], patch_size=256)
    assert frac == pytest.approx(1.0 / (256 * 256))
    assert frac == pytest.approx(body_mask_fraction(out["body_mask"]))


def test_inputs_not_mutated():
    mr, ct, body = _make_slice(260, 260)
    mr0, ct0, body0 = mr.copy(), ct.copy(), body.copy()
    extract_native_patch(mr, ct, body, (-10, 5), patch_size=256)
    assert np.array_equal(mr, mr0)
    assert np.array_equal(ct, ct0)
    assert np.array_equal(body, body0)


def test_rejects_shape_mismatch_and_bad_origin():
    mr, ct, body = _make_slice(100, 100)
    with pytest.raises(ValueError, match="shape mismatch"):
        extract_native_patch(mr, ct, body[:50], (0, 0))
    with pytest.raises(TypeError, match="origin"):
        extract_native_patch(mr, ct, body, (0.5, 0))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="origin"):
        extract_native_patch(mr, ct, body, (True, 0))  # type: ignore[arg-type]


def test_default_patch_size_constant():
    assert DEFAULT_PATCH_SIZE == 256
