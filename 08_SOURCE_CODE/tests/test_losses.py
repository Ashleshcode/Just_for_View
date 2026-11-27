import torch

from synthrad_sct.losses import discriminator_loss, generator_loss


def test_losses_finite():
    fake_logits = torch.randn(2, 1, 8, 8)
    real_logits = torch.randn(2, 1, 8, 8)
    fake_ct = torch.randn(2, 1, 32, 32)
    real_ct = torch.randn(2, 1, 32, 32)
    g, parts = generator_loss(fake_logits, fake_ct, real_ct, 1.0, 100.0)
    d = discriminator_loss(real_logits, fake_logits)
    assert torch.isfinite(g) and torch.isfinite(d)
    assert "gan" in parts and "l1" in parts
