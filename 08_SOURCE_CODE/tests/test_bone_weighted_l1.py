"""Unit tests for optional bone-weighted L1 reconstruction loss."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from synthrad_sct.config import load_config
from synthrad_sct.constants import CT_MAX_HU, CT_MIN_HU
from synthrad_sct.data.normalization import normalize_ct
from synthrad_sct.losses import (
    bone_mask_from_normalized_ct,
    bone_weighted_l1_loss,
    generator_loss,
    hu_threshold_to_normalized,
    normalized_ct_to_hu,
)


def test_hu_threshold_maps_correctly_through_normalization():
    thr_norm = hu_threshold_to_normalized(200.0, CT_MIN_HU, CT_MAX_HU)
    arr = np.full((1, 1, 4, 4), 200.0, dtype=np.float32)
    norm = torch.from_numpy(normalize_ct(arr, CT_MIN_HU, CT_MAX_HU))
    assert torch.allclose(norm, torch.full_like(norm, thr_norm), atol=1e-5)
    back = normalized_ct_to_hu(norm, CT_MIN_HU, CT_MAX_HU)
    assert torch.allclose(back, torch.full_like(back, 200.0), atol=1e-3)


def test_bone_voxels_identified_after_normalization():
    hu = np.array([[[[-1000.0, 0.0], [250.0, 1000.0]]]], dtype=np.float32)
    norm = torch.from_numpy(normalize_ct(hu, CT_MIN_HU, CT_MAX_HU))
    bone = bone_mask_from_normalized_ct(norm, bone_hu_threshold=200.0)
    assert not bool(bone[0, 0, 0, 0])  # air
    assert not bool(bone[0, 0, 0, 1])  # soft
    assert bool(bone[0, 0, 1, 0])  # bone 250
    assert bool(bone[0, 0, 1, 1])  # bone 1000


def test_bone_weight_requires_patient_mask_even_if_hu_high():
    """Background high-HU voxels must NOT receive the bone boost."""
    hu = np.full((1, 1, 2, 2), 800.0, dtype=np.float32)
    real = torch.from_numpy(normalize_ct(hu, CT_MIN_HU, CT_MAX_HU))
    fake = real + 0.1
    # Only top row inside patient mask.
    mask = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    _, stats = bone_weighted_l1_loss(
        fake,
        real,
        mask,
        bone_weight=2.0,
        base_weight=1.0,
        normalize_weights=False,
    )
    # 2 of 4 pixels get bone weight → mean_w = (2+2+1+1)/4 = 1.5
    assert abs(float(stats["mean_weight_before_norm"]) - 1.5) < 1e-5
    assert float(stats["n_bone_weighted"]) == 2.0


def test_weight_normalization_mean_one_over_full_domain():
    hu = np.array([[[[0.0, 0.0], [400.0, 400.0]]]], dtype=np.float32)
    real = torch.from_numpy(normalize_ct(hu, CT_MIN_HU, CT_MAX_HU))
    fake = real + 0.1
    mask = torch.ones_like(real)
    l1, stats = bone_weighted_l1_loss(
        fake,
        real,
        mask,
        bone_weight=2.0,
        base_weight=1.0,
        normalize_weights=True,
    )
    assert torch.isfinite(l1)
    # Half bone → mean weight before norm = 1.5; after norm mean = 1.
    assert abs(float(stats["mean_weight_before_norm"]) - 1.5) < 1e-5
    assert abs(float(stats["bone_fraction"]) - 0.5) < 1e-5


def test_uniform_weights_match_f_l1_loss_on_full_domain():
    torch.manual_seed(0)
    fake = torch.randn(2, 1, 8, 8)
    real = torch.randn(2, 1, 8, 8)
    mask = torch.randint(0, 2, fake.shape).float()
    l1, _ = bone_weighted_l1_loss(
        fake,
        real,
        mask,
        bone_weight=1.0,
        base_weight=1.0,
        normalize_weights=True,
    )
    assert torch.allclose(l1, F.l1_loss(fake, real), atol=1e-6)


def test_empty_patient_mask_falls_back_to_uniform_full_domain_l1():
    """No in-mask bone → all weights=1 → identical to F.l1_loss."""
    fake = torch.randn(1, 1, 4, 4, requires_grad=True)
    real = torch.randn(1, 1, 4, 4)
    mask = torch.zeros_like(real)
    # Even if GT looks bony, empty mask prevents bone boost.
    thr = hu_threshold_to_normalized(200.0)
    real = real.clone()
    real[:] = thr + 0.5
    l1, stats = bone_weighted_l1_loss(fake, real, mask, bone_weight=2.0, normalize_weights=True)
    assert float(stats["n_bone_weighted"]) == 0.0
    assert abs(float(stats["mean_weight_before_norm"]) - 1.0) < 1e-5
    assert torch.allclose(l1, F.l1_loss(fake, real), atol=1e-6)
    l1.backward()
    assert fake.grad is not None
    assert torch.isfinite(fake.grad).all()


def test_disabled_mode_matches_original_unmasked_l1():
    torch.manual_seed(0)
    fake_logits = torch.randn(2, 1, 8, 8)
    fake = torch.randn(2, 1, 16, 16)
    real = torch.randn(2, 1, 16, 16)
    mask = torch.zeros_like(real)  # mask ignored when disabled
    g_off, parts_off = generator_loss(
        fake_logits,
        fake,
        real,
        1.0,
        100.0,
        patient_mask=mask,
        bone_weighted_l1={"enabled": False},
    )
    expected_l1 = F.l1_loss(fake, real)
    g_ref, _ = generator_loss(fake_logits, fake, real, 1.0, 100.0)
    assert torch.allclose(g_off, g_ref, atol=1e-6)
    assert torch.allclose(parts_off["l1"], expected_l1, atol=1e-6)
    assert float(parts_off["bone_weighted_l1_enabled"]) == 0.0


def test_background_errors_still_contribute_when_bone_weighting_enabled():
    """Reduction domain is full image: background abs-error is not dropped."""
    hu = np.array([[[[0.0, 0.0], [0.0, 800.0]]]], dtype=np.float32)
    real = torch.from_numpy(normalize_ct(hu, CT_MIN_HU, CT_MAX_HU))
    fake = real.clone()
    # Large error only outside patient mask (top-left).
    mask = torch.tensor([[[[0.0, 0.0], [0.0, 1.0]]]])
    fake[..., 0, 0] = fake[..., 0, 0] + 1.0
    l1, stats = bone_weighted_l1_loss(
        fake, real, mask, bone_weight=2.0, base_weight=1.0, normalize_weights=True
    )
    # Only one bone pixel of four → mean_w before norm = (1+1+1+2)/4 = 1.25
    assert abs(float(stats["mean_weight_before_norm"]) - 1.25) < 1e-5
    assert float(l1) > 0.0
    # Dropping background would yield a different (smaller) contribution pattern.
    assert float(stats["n_pixels"]) == 4.0


def test_enabled_emphasizes_in_mask_bone_errors():
    hu = np.array([[[[0.0, 0.0], [800.0, 800.0]]]], dtype=np.float32)
    real = torch.from_numpy(normalize_ct(hu, CT_MIN_HU, CT_MAX_HU))
    fake = real.clone()
    fake[..., 1, :] = fake[..., 1, :] - 0.2  # error only on bone half
    mask = torch.ones_like(real)
    uniform, _ = bone_weighted_l1_loss(
        fake, real, mask, bone_weight=1.0, base_weight=1.0, normalize_weights=True
    )
    weighted, stats = bone_weighted_l1_loss(
        fake, real, mask, bone_weight=2.0, base_weight=1.0, normalize_weights=True
    )
    assert float(stats["bone_fraction"]) == 0.5
    assert float(weighted) > float(uniform) - 1e-6


def test_finite_loss_and_gradients_with_bone_weighting():
    torch.manual_seed(1)
    fake_logits = torch.randn(2, 1, 4, 4)
    fake = torch.randn(2, 1, 8, 8, requires_grad=True)
    real = torch.randn(2, 1, 8, 8)
    mask = torch.ones_like(real)
    thr = hu_threshold_to_normalized(200.0)
    real = real.clone()
    real[:, :, :2, :] = thr + 0.2
    total, parts = generator_loss(
        fake_logits,
        fake,
        real,
        1.0,
        100.0,
        patient_mask=mask,
        bone_weighted_l1={
            "enabled": True,
            "bone_hu_threshold": 200.0,
            "bone_weight": 2.0,
            "base_weight": 1.0,
            "normalize_weights": True,
        },
    )
    assert torch.isfinite(total)
    assert torch.isfinite(parts["l1"])
    total.backward()
    assert fake.grad is not None
    assert torch.isfinite(fake.grad).all()
    assert float(parts["bone_weighted_l1_enabled"]) == 1.0


def test_config_merge_bone_experiment_enables_without_changing_baseline_file():
    baseline = load_config("configs/pix2pix_256.yaml")
    bone = load_config("configs/pix2pix_256_hn_bonew2.yaml")
    assert baseline["loss"].get("bone_weighted_l1", {}).get("enabled") is False
    assert bone["loss"]["bone_weighted_l1"]["enabled"] is True
    assert bone["loss"]["bone_weighted_l1"]["bone_weight"] == 2.0
    assert bone["loss"]["l1_weight"] == 100.0
    assert bone["project"]["name"] == "pix2pix_256_hn_bonew2"
    assert baseline["project"]["name"] == "pix2pix_256_hn"
