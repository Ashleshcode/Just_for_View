"""Conditional PatchGAN discriminator (≈70×70 receptive field for 256×256).

The discriminator always conditions on MRI: input is ``concat(MRI, CT)``.
"""

from __future__ import annotations

import torch
from torch import nn


class PatchDiscriminator(nn.Module):
    """70×70-style PatchGAN for conditional image translation."""

    def __init__(self, in_channels: int = 1, base_channels: int = 64, n_layers: int = 3):
        super().__init__()
        # First layer: no normalization (Pix2Pix convention).
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels * 2, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            layers += [
                nn.Conv2d(
                    base_channels * nf_mult_prev,
                    base_channels * nf_mult,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                ),
                nn.InstanceNorm2d(base_channels * nf_mult, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        layers += [
            nn.Conv2d(
                base_channels * nf_mult_prev,
                base_channels * nf_mult,
                kernel_size=4,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.InstanceNorm2d(base_channels * nf_mult, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * nf_mult, 1, kernel_size=4, stride=1, padding=1),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, mr: torch.Tensor, ct: torch.Tensor) -> torch.Tensor:
        if mr.shape != ct.shape:
            raise ValueError(f"MRI/CT shape mismatch for discriminator: {mr.shape} vs {ct.shape}")
        return self.net(torch.cat([mr, ct], dim=1))
