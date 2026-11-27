"""CPU unit tests for native-patch L1 + SSIM (Phase 1)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from synthrad_sct.losses.native_patch_losses import (
    V1_SSIM_DATA_RANGE,
    V1_SSIM_EFFECTIVE_KERNEL,
    V1_SSIM_GAUSSIAN_KERNEL,
    V1_SSIM_K1,
    V1_SSIM_K2,
    V1_SSIM_KERNEL_SIZE,
    V1_SSIM_REDUCTION,
    V1_SSIM_SIGMA,
    native_patch_reconstruction_loss,
    valid_region_l1,
    valid_region_ssim_loss,
    v1_ssim_torchmetrics_kwargs,
)
from synthrad_sct.losses.pix2pix_losses import generator_loss, ssim_reconstruction_loss


def _rand_pair(n: int = 2, h: int = 256, w: int = 256, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    real = torch.randn(n, 1, h, w, generator=g).clamp(-1, 1)
    fake = (real + 0.05 * torch.randn(n, 1, h, w, generator=g)).clamp(-1, 1)
    return fake, real


def test_pinned_v1_ssim_kwargs_match_library_defaults_used_by_v1():
    """Document and pin the TorchMetrics defaults V1 relies on."""
    kw = v1_ssim_torchmetrics_kwargs(2.0)
    assert kw["gaussian_kernel"] is True and V1_SSIM_GAUSSIAN_KERNEL is True
    assert kw["sigma"] == V1_SSIM_SIGMA == 1.5
    assert kw["kernel_size"] == V1_SSIM_KERNEL_SIZE == 11
    assert kw["reduction"] == V1_SSIM_REDUCTION == "elementwise_mean"
    assert kw["data_range"] == V1_SSIM_DATA_RANGE == 2.0
    assert kw["k1"] == V1_SSIM_K1 == 0.01
    assert kw["k2"] == V1_SSIM_K2 == 0.03
    assert V1_SSIM_EFFECTIVE_KERNEL == 11
    # Effective gaussian size from sigma (torchmetrics formula).
    assert int(3.5 * V1_SSIM_SIGMA + 0.5) * 2 + 1 == 11


def test_unpadded_l1_parity_against_v1():
    fake, real = _rand_pair(seed=1)
    valid = torch.ones_like(fake)
    l1 = valid_region_l1(fake, real, valid)
    assert torch.allclose(l1, F.l1_loss(fake, real), rtol=0.0, atol=1e-6)


def test_unpadded_ssim_parity_against_v1():
    fake, real = _rand_pair(seed=2)
    valid = torch.ones_like(fake)
    raw, stats = valid_region_ssim_loss(fake, real, valid, data_range=2.0)
    v1 = ssim_reconstruction_loss(fake, real, data_range=2.0)
    assert torch.allclose(raw, v1, rtol=0.0, atol=1e-6)
    assert float(stats["ssim_skipped_no_valid_window"]) == 0.0


def test_unpadded_combined_objective_parity():
    fake, real = _rand_pair(seed=3)
    fake = fake.detach().requires_grad_(True)
    valid = torch.ones_like(real)
    total, parts = native_patch_reconstruction_loss(fake, real, valid)
    v1_total, v1_parts = generator_loss(
        None,
        fake,
        real,
        adversarial_weight=0.0,
        l1_weight=100.0,
        adversarial_training=False,
        ssim_weight=50.0,
        ssim_data_range=2.0,
    )
    assert torch.allclose(total, v1_total, rtol=0.0, atol=1e-5)
    assert torch.allclose(parts["l1"], v1_parts["l1"], rtol=0.0, atol=1e-6)
    assert torch.allclose(parts["ssim"], v1_parts["ssim"], rtol=0.0, atol=1e-6)


def test_padded_pixels_excluded_from_l1():
    fake, real = _rand_pair(n=1, seed=4)
    valid = torch.ones_like(fake)
    valid[..., :40, :] = 0  # top pad strip
    # Baseline L1 on valid region
    l1 = valid_region_l1(fake, real, valid)
    # Corrupt only invalid region of pred and target — L1 must not change.
    fake2 = fake.clone()
    real2 = real.clone()
    fake2[..., :40, :] = 0.9
    real2[..., :40, :] = -0.9
    l1_b = valid_region_l1(fake2, real2, valid)
    assert torch.allclose(l1, l1_b, rtol=0.0, atol=1e-7)
    # Hand check: mean abs on valid only
    expected = (fake - real).abs()[valid > 0].mean()
    assert torch.allclose(l1, expected, rtol=0.0, atol=1e-6)


def test_altering_only_invalid_padded_values_does_not_change_loss():
    fake, real = _rand_pair(n=1, seed=5)
    valid = torch.ones_like(fake)
    valid[..., :, :64] = 0
    fake = fake.detach().requires_grad_(True)
    total_a, parts_a = native_patch_reconstruction_loss(fake, real, valid)
    fake_b = fake.detach().clone()
    real_b = real.clone()
    fake_b[..., :, :64] = torch.linspace(-1, 1, 64).view(1, 1, 1, 64).expand_as(fake_b[..., :, :64])
    real_b[..., :, :64] = 0.42
    fake_b = fake_b.requires_grad_(True)
    total_b, parts_b = native_patch_reconstruction_loss(fake_b, real_b, valid)
    assert torch.allclose(total_a, total_b, rtol=0.0, atol=1e-5)
    assert torch.allclose(parts_a["l1"], parts_b["l1"], rtol=0.0, atol=1e-6)
    assert torch.allclose(parts_a["ssim"], parts_b["ssim"], rtol=0.0, atol=1e-5)


def test_ssim_windows_touching_padding_excluded():
    """Eligible-window count drops vs full map when a pad strip exists."""
    fake, real = _rand_pair(n=1, seed=6)
    valid_full = torch.ones_like(fake)
    valid_pad = valid_full.clone()
    valid_pad[..., :20, :] = 0
    _raw_f, stats_f = valid_region_ssim_loss(fake, real, valid_full)
    _raw_p, stats_p = valid_region_ssim_loss(fake, real, valid_pad)
    assert float(stats_p["n_eligible_windows"]) < float(stats_f["n_eligible_windows"])
    assert float(stats_p["n_eligible_windows"]) > 0
    assert float(stats_p["ssim_skipped_no_valid_window"]) == 0.0


def test_mixed_batch_padded_and_unpadded():
    fake, real = _rand_pair(n=2, seed=7)
    valid = torch.ones_like(fake)
    valid[1, :, :30, :] = 0  # second sample padded
    total, parts = native_patch_reconstruction_loss(fake, real, valid)
    assert torch.isfinite(total)
    assert float(parts["ssim_skipped_no_valid_window"]) == 0.0
    # First sample alone matches V1 SSIM term contribution path.
    raw0, _ = valid_region_ssim_loss(fake[:1], real[:1], valid[:1])
    assert torch.allclose(raw0, ssim_reconstruction_loss(fake[:1], real[:1], data_range=2.0))


def test_empty_valid_mask_raises():
    fake, real = _rand_pair(n=1, seed=8)
    valid = torch.zeros_like(fake)
    with pytest.raises(ValueError, match="no valid pixels"):
        valid_region_l1(fake, real, valid)
    with pytest.raises(ValueError, match="no valid pixels"):
        native_patch_reconstruction_loss(fake, real, valid)


def test_zero_eligible_ssim_windows_handled_and_counted():
    # Tiny valid island smaller than SSIM kernel → no eligible windows.
    fake, real = _rand_pair(n=1, h=64, w=64, seed=9)
    valid = torch.zeros_like(fake)
    valid[..., 30:33, 30:33] = 1  # 3×3 << 11
    raw, stats = valid_region_ssim_loss(fake, real, valid)
    assert float(raw) == 0.0
    assert float(stats["ssim_skipped_no_valid_window"]) == 1.0
    assert float(stats["n_eligible_windows"]) == 0.0
    # Combined loss still finite (L1 only effectively for SSIM term).
    total, parts = native_patch_reconstruction_loss(fake, real, valid)
    assert torch.isfinite(total)
    assert float(parts["ssim"]) == 0.0
    assert float(parts["ssim_skipped_no_valid_window"]) == 1.0


def test_outputs_finite_and_gradients_propagate():
    fake, real = _rand_pair(n=2, seed=10)
    valid = torch.ones_like(fake)
    valid[0, :, :16, :16] = 0
    fake = fake.detach().requires_grad_(True)
    total, parts = native_patch_reconstruction_loss(fake, real, valid)
    assert torch.isfinite(total)
    for k, v in parts.items():
        if k == "ssim_mean" and torch.isnan(v):
            continue
        assert torch.isfinite(v).all(), k
    total.backward()
    assert fake.grad is not None
    assert torch.isfinite(fake.grad).all()
    assert float(fake.grad.abs().sum()) > 0.0


def test_rejects_bad_shapes_and_nonbinary_mask():
    fake, real = _rand_pair(n=1, seed=11)
    with pytest.raises(ValueError, match="NCHW"):
        valid_region_l1(fake[0], real, torch.ones_like(fake))
    bad = torch.ones_like(fake) * 0.5
    with pytest.raises(ValueError, match="binary"):
        valid_region_l1(fake, real, bad)


def test_cpu_only_no_cuda_required():
    assert not torch.cuda.is_available() or True  # suite must pass on CPU
    fake, real = _rand_pair(n=1, seed=12)
    valid = torch.ones_like(fake)
    total, _ = native_patch_reconstruction_loss(fake.cpu(), real.cpu(), valid.cpu())
    assert total.device.type == "cpu"
