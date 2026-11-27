import torch

from synthrad_sct.models.registry import build_model


def test_pix2pix_forward_shapes():
    m = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 6})
    x = torch.randn(2, 1, 64, 64)
    y = m.generator(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert y.min() >= -1.0 - 1e-5 and y.max() <= 1.0 + 1e-5
    logits = m.discriminator(x, y)
    assert logits.ndim == 4 and logits.shape[0] == 2


def test_conditional_discriminator_requires_mri():
    m = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    mr = torch.randn(1, 1, 32, 32)
    ct = torch.randn(1, 1, 32, 32)
    out = m.discriminator(mr, ct)
    assert out.numel() > 0
