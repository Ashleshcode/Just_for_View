"""Phase 6: tiled native inference tests."""

from __future__ import annotations

import numpy as np
import torch

from synthrad_sct.data.patch_padding import HALO, inference_tile_origins_native, legal_origin_bounds
from synthrad_sct.inference.tiled_inference import IdentityGenerator, predict_slice_tiled


def test_identity_reconstruction():
    g = IdentityGenerator()
    device = torch.device("cpu")
    rng = np.random.default_rng(0)
    img = rng.uniform(-1, 1, (200, 220)).astype(np.float32)
    out = predict_slice_tiled(g, img, device)
    assert out.shape == img.shape
    assert np.allclose(out, img, atol=1e-5)


def test_constant_image_preservation():
    g = IdentityGenerator()
    img = np.full((257, 300), 0.3, dtype=np.float32)
    out = predict_slice_tiled(g, img, torch.device("cpu"))
    assert np.allclose(out, 0.3, atol=1e-5)


def test_ramp_and_sinusoid_no_nans():
    g = IdentityGenerator()
    device = torch.device("cpu")
    yy, xx = np.mgrid[0:180, 0:190]
    ramp = (yy + xx).astype(np.float32)
    ramp = (ramp / ramp.max()) * 2 - 1
    out_r = predict_slice_tiled(g, ramp, device)
    assert np.isfinite(out_r).all()
    assert np.allclose(out_r, ramp, atol=1e-4)
    sine = np.sin(xx / 12.0).astype(np.float32) * np.cos(yy / 15.0).astype(np.float32)
    out_s = predict_slice_tiled(g, sine, device)
    assert np.isfinite(out_s).all()
    assert np.allclose(out_s, sine, atol=1e-4)


def test_small_below_256_and_not_divisible_by_128():
    g = IdentityGenerator()
    img = np.random.default_rng(1).normal(size=(200, 180)).astype(np.float32)
    out = predict_slice_tiled(g, img, torch.device("cpu"))
    assert out.shape == (200, 180)
    img2 = np.random.default_rng(2).normal(size=(300, 350)).astype(np.float32)
    out2 = predict_slice_tiled(g, img2, torch.device("cpu"))
    assert out2.shape == img2.shape
    assert np.allclose(out2, img2, atol=1e-5)


def test_train_box_contains_infer_origins():
    h, w = 400, 360
    (ymin, ymax), (xmin, xmax) = legal_origin_bounds(h, w)
    for y0, x0 in inference_tile_origins_native(h, w):
        assert ymin <= y0 <= ymax
        assert xmin <= x0 <= xmax


def test_global_boundary_halo_matches_oracle_crop():
    """Edge pixels after halo+crop match identity on explicitly padded oracle."""
    g = IdentityGenerator()
    img = np.random.default_rng(3).uniform(-1, 1, (128, 140)).astype(np.float32)
    out = predict_slice_tiled(g, img, torch.device("cpu"))
    # Oracle: pad, identity, crop
    ha = HALO
    canvas = np.pad(img, ((ha, ha), (ha, ha)), mode="constant", constant_values=-1.0)
    oracle = canvas[ha : ha + img.shape[0], ha : ha + img.shape[1]]
    assert np.allclose(out, oracle, atol=1e-5)
    assert np.allclose(out, img, atol=1e-5)
