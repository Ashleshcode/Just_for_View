import torch

from synthrad_sct.utils.performance import build_adam, set_requires_grad


def test_set_requires_grad_toggles_discriminator_params():
    m = torch.nn.Linear(4, 2)
    set_requires_grad(m, False)
    assert all(not p.requires_grad for p in m.parameters())
    set_requires_grad(m, True)
    assert all(p.requires_grad for p in m.parameters())


def test_build_adam_returns_optimizer():
    p = torch.nn.Parameter(torch.zeros(3))
    opt = build_adam([p], lr=1e-3, betas=(0.5, 0.999), fused=False)
    assert isinstance(opt, torch.optim.Adam)
