"""CPU tests for differentiable SSIM reconstruction loss (no training / no GPU)."""

from __future__ import annotations

import torch

from synthrad_sct.config import (
    load_config,
    model_config_with_adversarial,
    resolve_adversarial_training,
)
from synthrad_sct.losses.pix2pix_losses import generator_loss, ssim_reconstruction_loss
from synthrad_sct.models.registry import build_model


def test_ssim_loss_identical_images_near_zero():
    x = torch.randn(2, 1, 64, 64).clamp(-1, 1)
    loss = ssim_reconstruction_loss(x, x.clone(), data_range=2.0)
    assert float(loss) < 1e-5


def test_ssim_loss_backward_finite_and_nonzero_grad():
    g = torch.Generator().manual_seed(0)
    real = torch.randn(2, 1, 128, 128, generator=g).clamp(-1, 1)
    fake = (real + 0.1 * torch.randn(2, 1, 128, 128, generator=g)).clamp(-1, 1)
    fake = fake.detach().requires_grad_(True)
    loss = ssim_reconstruction_loss(fake, real, data_range=2.0)
    assert torch.isfinite(loss)
    assert float(loss) > 0.0
    loss.backward()
    assert fake.grad is not None
    assert torch.isfinite(fake.grad).all()
    assert float(fake.grad.abs().sum()) > 0.0


def test_generator_loss_l1_ssim_combined_magnitudes():
    """Document order-of-magnitude balance for proposed coefficients (CPU synthetic)."""
    g = torch.Generator().manual_seed(1)
    real = torch.randn(2, 1, 256, 256, generator=g) * 0.3
    fake = real + torch.randn(2, 1, 256, 256, generator=g) * 0.05
    fake = fake.clamp(-1, 1).requires_grad_(True)
    real = real.clamp(-1, 1)
    total, parts = generator_loss(
        None,
        fake,
        real,
        adversarial_weight=0.0,
        l1_weight=100.0,
        adversarial_training=False,
        ssim_weight=50.0,
        ssim_data_range=2.0,
    )
    l1_term = 100.0 * float(parts["l1"])
    ssim_term = 50.0 * float(parts["ssim"])
    assert torch.isfinite(total)
    assert float(parts["gan"]) == 0.0
    assert float(parts["ssim"]) > 0.0
    # Same order of magnitude (within 20×) on this mild-error probe.
    ratio = max(l1_term, ssim_term) / max(min(l1_term, ssim_term), 1e-8)
    assert ratio < 20.0, f"unbalanced terms L1={l1_term} SSIM={ssim_term}"
    total.backward()
    assert torch.isfinite(fake.grad).all()


def test_ssim_weight_zero_matches_l1_only():
    fake = torch.randn(1, 1, 32, 32, requires_grad=True)
    real = torch.randn(1, 1, 32, 32)
    t0, p0 = generator_loss(
        None, fake, real, l1_weight=100.0, adversarial_training=False, ssim_weight=0.0
    )
    t1, p1 = generator_loss(
        None, fake.detach().requires_grad_(True), real, l1_weight=100.0, adversarial_training=False
    )
    assert torch.allclose(t0, 100.0 * torch.nn.functional.l1_loss(fake, real))
    assert float(p0["ssim"]) == 0.0
    assert float(p1["ssim"]) == 0.0


def test_candidate_config_resolves_generator_only_with_ssim():
    cfg = load_config("configs/unet_l1_ssim_256_hn_seed42.yaml")
    assert resolve_adversarial_training(cfg) is False
    assert cfg["training"]["adversarial_training"] is False
    assert cfg["loss"]["l1_weight"] == 100.0
    assert cfg["loss"]["ssim_weight"] == 50.0
    assert cfg["loss"]["ssim_data_range"] == 2.0
    assert cfg["loss"]["bone_weighted_l1"]["enabled"] is False
    assert cfg["loss"]["adaptive_tissue_l1"]["enabled"] is False
    assert cfg["loss"]["dense_bone_l1"]["enabled"] is False
    assert cfg["split"]["output"] == "data/splits/split_seed42.json"
    assert cfg["licensing"]["allowed_centers"] == ["A", "C"]
    assert cfg["early_stopping"]["monitor"] == "val_mae"
    model = build_model(model_config_with_adversarial(cfg))
    assert model.discriminator is None
    model.eval()
    # Full U-Net (num_downs=8) requires ≥256 spatial size (InstanceNorm).
    x = torch.randn(1, 1, 256, 256)
    with torch.no_grad():
        y = model(x)
    assert y.shape == x.shape
    assert float(y.min()) >= -1.01 and float(y.max()) <= 1.01
