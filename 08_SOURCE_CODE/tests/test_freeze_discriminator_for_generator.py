"""Equivalence checks for freeze_discriminator_for_generator."""

from __future__ import annotations

import torch

from synthrad_sct.losses import discriminator_loss, generator_loss
from synthrad_sct.models.registry import build_model
from synthrad_sct.utils.performance import set_requires_grad


def test_freeze_d_preserves_d_update_from_d_loss_and_g_grads_through_d():
    """D still updates from D-loss; G still receives adversarial grads via D.

    With freeze enabled during the G backward, D parameters must not receive
    G-adversarial gradients (standard Pix2Pix), while fake/G still do.
    """
    torch.manual_seed(0)
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    mr = torch.randn(2, 1, 64, 64)
    ct = torch.randn(2, 1, 64, 64)

    # --- D step (always updates D) ---
    set_requires_grad(model.discriminator, True)
    fake = model.generator(mr)
    d_loss = discriminator_loss(
        model.discriminator(mr, ct),
        model.discriminator(mr, fake.detach()),
    )
    d_loss.backward()
    d_grad_from_d_loss = {
        n: p.grad.detach().clone()
        for n, p in model.discriminator.named_parameters()
        if p.grad is not None
    }
    assert d_grad_from_d_loss, "D must receive grads from discriminator loss"

    # Clear grads; freeze D for G step
    model.zero_grad(set_to_none=True)
    set_requires_grad(model.discriminator, False)
    fake2 = model.generator(mr)
    fake2.retain_grad()
    g_loss, _ = generator_loss(
        model.discriminator(mr, fake2),
        fake2,
        ct,
        adaptive_tissue_l1={"enabled": False},
        bone_weighted_l1={"enabled": False},
    )
    g_loss.backward()

    # D params: no grad from G step when frozen
    for p in model.discriminator.parameters():
        assert p.grad is None

    # Generator / fake must still get adversarial pathway grads
    assert fake2.grad is not None
    assert torch.isfinite(fake2.grad).all()
    assert any(p.grad is not None for p in model.generator.parameters())

    # Unfreeze restores D trainability for the next D step
    set_requires_grad(model.discriminator, True)
    assert all(p.requires_grad for p in model.discriminator.parameters())


def test_without_freeze_d_receives_g_adversarial_grads():
    """Document baseline (freeze off): G backward also accumulates into D."""
    torch.manual_seed(0)
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    mr = torch.randn(1, 1, 64, 64)
    ct = torch.randn(1, 1, 64, 64)
    set_requires_grad(model.discriminator, True)
    fake = model.generator(mr)
    g_loss, _ = generator_loss(
        model.discriminator(mr, fake),
        fake,
        ct,
        adaptive_tissue_l1={"enabled": False},
    )
    g_loss.backward()
    assert any(p.grad is not None for p in model.discriminator.parameters())
