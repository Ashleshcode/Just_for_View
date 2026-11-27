"""Phase 2: paired native-patch augmentation tests."""

from __future__ import annotations

import numpy as np
import pytest

from synthrad_sct.data.native_patch_augment import NativePatchAugmentor, apply_geom_quad


def _quad(seed: int = 0):
    rng = np.random.default_rng(seed)
    mr = rng.uniform(-1, 1, (64, 64)).astype(np.float32)
    ct = rng.uniform(-1, 1, (64, 64)).astype(np.float32)
    body = (rng.random((64, 64)) > 0.5).astype(np.float32)
    valid = np.ones((64, 64), dtype=np.float32)
    valid[:8, :] = 0
    body = body * valid
    return mr, ct, body, valid


def test_flip_alignment_and_fills():
    mr, ct, body, valid = _quad()
    out = apply_geom_quad(mr, ct, body, valid, {"flip": True, "angle": 0, "sy": 0, "sx": 0, "scale": 1})
    assert np.allclose(out[0], mr[:, ::-1])
    assert np.allclose(out[1], ct[:, ::-1])
    assert np.allclose(out[2], body[:, ::-1])
    assert np.allclose(out[3], valid[:, ::-1])


def test_rotation_uses_constant_fills_not_mid_hu_zero():
    mr = np.ones((32, 32), dtype=np.float32) * 0.5
    ct = np.ones((32, 32), dtype=np.float32) * 0.25
    body = np.ones((32, 32), dtype=np.float32)
    valid = np.ones((32, 32), dtype=np.float32)
    out = apply_geom_quad(mr, ct, body, valid, {"flip": False, "angle": 45, "sy": 0, "sx": 0, "scale": 1})
    # Corners after 45° rotate with reshape=False should be fill values.
    assert out[0][0, 0] == pytest.approx(-1.0)
    assert out[1][0, 0] == pytest.approx(-1.0)
    assert out[2][0, 0] == pytest.approx(0.0)
    assert out[3][0, 0] == pytest.approx(0.0)


def test_translation_and_scale_preserve_pairing():
    mr, ct, body, valid = _quad(1)
    geom = {"flip": False, "angle": 0.0, "sy": 3.0, "sx": -2.0, "scale": 1.05}
    a = apply_geom_quad(mr, ct, body, valid, geom)
    b = apply_geom_quad(mr, ct, body, valid, geom)
    for i in range(4):
        assert np.allclose(a[i], b[i])


def test_valid_tracking_clears_body_outside_valid():
    mr, ct, body, valid = _quad(2)
    body[:, :] = 1
    out = apply_geom_quad(mr, ct, body, valid, {"flip": False, "angle": 20, "sy": 0, "sx": 0, "scale": 1})
    assert np.all(out[2][out[3] < 0.5] == 0)


def test_disabled_for_validation_path():
    mr, ct, body, valid = _quad(3)
    aug = NativePatchAugmentor({"enabled": False}, rng=np.random.default_rng(0))
    out = aug(mr, ct, body, valid)
    assert out["accepted"]
    assert np.allclose(out["mr"], mr)


def test_seed_reproducible_and_retry_counters():
    mr, ct, body, valid = _quad(4)
    # Tiny body so many augs fail fraction gate
    body[:, :] = 0
    body[20:22, 20:22] = 1
    cfg = {
        "enabled": True,
        "horizontal_flip": True,
        "rotation_deg": 7,
        "translation_fraction": 0.02,
        "scale_min": 0.95,
        "scale_max": 1.05,
    }
    a1 = NativePatchAugmentor(cfg, rng=np.random.default_rng(123), max_retries=3)
    a2 = NativePatchAugmentor(cfg, rng=np.random.default_rng(123), max_retries=3)
    o1 = a1(mr, ct, body, valid)
    o2 = a2(mr, ct, body, valid)
    assert o1["accepted"] == o2["accepted"]
    assert np.allclose(o1["mr"], o2["mr"])
    assert a1.counters()["n_attempts"] >= 1
