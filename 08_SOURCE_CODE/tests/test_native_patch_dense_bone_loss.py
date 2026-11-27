"""CPU tests for native-patch nested dense-bone auxiliary L1 (A1-compatible)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from synthrad_sct.constants import CT_MAX_HU, CT_MIN_HU
from synthrad_sct.data.normalization import normalize_ct
from synthrad_sct.losses.native_patch_losses import (
    DEFAULT_DENSE_LAMBDA,
    dense_bone_l1_native,
    dense_bone_mask_native,
    native_patch_reconstruction_loss,
    valid_region_l1,
)
from synthrad_sct.losses.pix2pix_losses import dense_bone_l1_loss, hu_threshold_to_normalized


def _hu_tensor(hu: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(normalize_ct(hu.astype(np.float32), CT_MIN_HU, CT_MAX_HU))


def test_500_hu_threshold_matches_existing_helper():
    t = hu_threshold_to_normalized(500.0)
    assert t == pytest.approx((500.0 - CT_MIN_HU) / (CT_MAX_HU - CT_MIN_HU) * 2.0 - 1.0)
    assert t == pytest.approx(-0.25567765567765566)


def test_dense_mask_intersects_body_and_valid_excludes_pad_and_background():
    # Layout 2x2: soft, bone300, dense800 in-body, dense900 out-of-body; pad strip via valid=0
    hu = np.array([[[[0.0, 300.0], [800.0, 900.0]]]], dtype=np.float32)
    real = _hu_tensor(hu)
    body = torch.tensor([[[[1.0, 1.0], [1.0, 0.0]]]])
    valid = torch.tensor([[[[1.0, 1.0], [1.0, 1.0]]]])
    dense = dense_bone_mask_native(real, body, valid, dense_hu_threshold=500.0)
    assert dense.sum().item() == 1
    assert bool(dense[0, 0, 1, 0].item()) is True

    # Synthetic pad: valid=0 on dense voxel → excluded
    valid_pad = valid.clone()
    valid_pad[..., 1, 0] = 0
    dense2 = dense_bone_mask_native(real, body, valid_pad, dense_hu_threshold=500.0)
    assert dense2.sum().item() == 0

    # Real background (valid=1, body=0) with high HU must not enter dense
    hu_bg = np.array([[[[900.0]]]], dtype=np.float32)
    real_bg = _hu_tensor(hu_bg)
    body0 = torch.zeros_like(real_bg)
    valid1 = torch.ones_like(real_bg)
    assert dense_bone_mask_native(real_bg, body0, valid1).sum().item() == 0


def test_below_500_excluded():
    hu = np.full((1, 1, 4, 4), 400.0, dtype=np.float32)
    real = _hu_tensor(hu)
    body = torch.ones_like(real)
    valid = torch.ones_like(real)
    assert dense_bone_mask_native(real, body, valid).sum().item() == 0


def test_a1_global_reduction_semantics_match():
    """Native L_dense equals A1 dense mean when body=valid=ones (global selected-voxel mean)."""
    torch.manual_seed(0)
    hu = np.array([[[[100.0, 200.0], [600.0, 900.0]]]], dtype=np.float32)
    real = _hu_tensor(hu)
    fake = real + torch.tensor([[[[0.1, -0.2], [0.3, -0.4]]]])
    body = torch.ones_like(real)
    valid = torch.ones_like(real)
    l_native, st_n = dense_bone_l1_native(fake, real, body, valid, dense_hu_threshold=500.0)
    _l_recon, st_a1 = dense_bone_l1_loss(
        fake, real, body, dense_hu_threshold=500.0, lambda_dense=0.015
    )
    assert float(st_n["n_dense"]) == float(st_a1["n_dense"]) == 2.0
    assert torch.allclose(l_native, st_a1["l1_dense"], atol=1e-6)


def test_uneven_dense_occupancy_uses_global_not_per_sample_mean():
    # Batch of 2: sample0 has 1 dense voxel err=0.2; sample1 has 3 dense voxels err=0.6
    hu0 = np.array([[[[800.0, 0.0], [0.0, 0.0]]]], dtype=np.float32)
    hu1 = np.array([[[[800.0, 800.0], [800.0, 0.0]]]], dtype=np.float32)
    real = torch.cat([_hu_tensor(hu0), _hu_tensor(hu1)], dim=0)
    fake = real.clone()
    fake[0, 0, 0, 0] = fake[0, 0, 0, 0] - 0.2
    fake[1, 0, 0, 0] = fake[1, 0, 0, 0] - 0.6
    fake[1, 0, 0, 1] = fake[1, 0, 0, 1] - 0.6
    fake[1, 0, 1, 0] = fake[1, 0, 1, 0] - 0.6
    body = torch.ones_like(real)
    valid = torch.ones_like(real)
    l_dense, st = dense_bone_l1_native(fake, real, body, valid)
    # Global mean over 4 dense voxels: (0.2 + 0.6*3) / 4 = 0.5
    assert float(st["n_dense"]) == 4.0
    assert float(l_dense) == pytest.approx(0.5, abs=1e-5)
    # Per-sample-then-average would be (0.2 + 0.6) / 2 = 0.4 — must NOT match.
    assert float(l_dense) != pytest.approx(0.4, abs=1e-3)


def test_empty_dense_finite_zero_and_grads():
    fake = torch.randn(1, 1, 8, 8, requires_grad=True)
    real = torch.full((1, 1, 8, 8), hu_threshold_to_normalized(100.0))
    body = torch.ones_like(real)
    valid = torch.ones_like(real)
    l_dense, st = dense_bone_l1_native(fake, real, body, valid)
    assert float(st["n_dense"]) == 0.0
    assert float(l_dense) == 0.0
    assert torch.isfinite(l_dense)
    total, parts = native_patch_reconstruction_loss(
        fake,
        real,
        valid,
        body_mask=body,
        dense_bone_l1={"enabled": True, "lambda_dense": 0.015, "dense_hu_threshold": 500.0},
    )
    assert torch.isfinite(total)
    assert float(parts["dense_l1_raw"]) == 0.0
    total.backward()
    assert fake.grad is not None
    assert torch.isfinite(fake.grad).all()


def test_dense_aux_gradients_only_on_dense_voxels():
    hu = np.array([[[[0.0, 300.0], [800.0, 900.0]]]], dtype=np.float32)
    real = _hu_tensor(hu)
    body = torch.tensor([[[[1.0, 1.0], [1.0, 0.0]]]])
    valid = torch.ones_like(real)
    # Nonzero error on dense voxel so |·| has a defined nonzero subgradient.
    fake = real.detach().clone()
    fake[0, 0, 1, 0] = fake[0, 0, 1, 0] + 0.25
    fake = fake.requires_grad_(True)
    l_dense, _ = dense_bone_l1_native(fake, real, body, valid)
    # Isolate aux: backward only L_dense
    l_dense.backward()
    g = fake.grad
    assert g is not None
    # Only (1,0) is dense in-body
    assert float(g[0, 0, 1, 0].abs()) > 0.0
    assert float(g[0, 0, 0, 0].abs()) == 0.0
    assert float(g[0, 0, 0, 1].abs()) == 0.0
    assert float(g[0, 0, 1, 1].abs()) == 0.0


def test_weighted_dense_term_equals_1_5_times_raw():
    # 16×16 so SSIM Gaussian window padding succeeds.
    hu = np.full((1, 1, 16, 16), 800.0, dtype=np.float32)
    real = _hu_tensor(hu)
    fake = real + 0.1
    body = torch.ones_like(real)
    valid = torch.ones_like(real)
    total, parts = native_patch_reconstruction_loss(
        fake,
        real,
        valid,
        body_mask=body,
        l1_weight=100.0,
        ssim_weight=50.0,
        dense_bone_l1={"enabled": True, "lambda_dense": 0.015, "dense_hu_threshold": 500.0},
    )
    assert float(parts["dense_l1_weighted"]) == pytest.approx(
        1.5 * float(parts["dense_l1_raw"]), abs=1e-6
    )
    # Formula check
    l1 = valid_region_l1(fake, real, valid)
    l_dense, _ = dense_bone_l1_native(fake, real, body, valid)
    from synthrad_sct.losses.native_patch_losses import valid_region_ssim_loss

    ssim_raw, _ = valid_region_ssim_loss(fake, real, valid)
    expected = 100.0 * (l1 + 0.015 * l_dense) + 50.0 * ssim_raw
    assert torch.allclose(total, expected, atol=1e-5)
    assert DEFAULT_DENSE_LAMBDA == 0.015


def test_lambda_zero_or_disabled_matches_baseline():
    torch.manual_seed(3)
    fake = torch.randn(2, 1, 32, 32).clamp(-1, 1)
    real = torch.randn(2, 1, 32, 32).clamp(-1, 1)
    # Inject some dense GT
    real[:, :, 10:14, 10:14] = hu_threshold_to_normalized(800.0)
    body = torch.ones_like(real)
    valid = torch.ones_like(real)
    base, parts_b = native_patch_reconstruction_loss(fake, real, valid)
    zero_lam, parts_z = native_patch_reconstruction_loss(
        fake,
        real,
        valid,
        body_mask=body,
        dense_bone_l1={"enabled": True, "lambda_dense": 0.0, "dense_hu_threshold": 500.0},
    )
    disabled, parts_d = native_patch_reconstruction_loss(
        fake,
        real,
        valid,
        body_mask=body,
        dense_bone_l1={"enabled": False},
    )
    assert torch.allclose(base, zero_lam, atol=1e-5)
    assert torch.allclose(base, disabled, atol=1e-5)
    assert float(parts_z["dense_l1_weighted"]) == 0.0
    assert float(parts_d["dense_bone_l1_enabled"]) == 0.0
    assert float(parts_b.get("dense_bone_l1_enabled", 0.0)) == 0.0


def test_requires_body_mask_when_enabled():
    fake = torch.zeros(1, 1, 8, 8)
    real = torch.zeros(1, 1, 8, 8)
    valid = torch.ones_like(fake)
    with pytest.raises(ValueError, match="body_mask"):
        native_patch_reconstruction_loss(
            fake, real, valid, dense_bone_l1={"enabled": True, "lambda_dense": 0.015}
        )


def test_cpu_execution():
    fake = torch.randn(1, 1, 16, 16)
    real = torch.randn(1, 1, 16, 16)
    real[..., 4:8, 4:8] = hu_threshold_to_normalized(700.0)
    body = torch.ones_like(real)
    valid = torch.ones_like(real)
    total, parts = native_patch_reconstruction_loss(
        fake.cpu(),
        real.cpu(),
        valid.cpu(),
        body_mask=body.cpu(),
        dense_bone_l1={"enabled": True, "lambda_dense": 0.015},
    )
    assert total.device.type == "cpu"
    assert torch.isfinite(total)
