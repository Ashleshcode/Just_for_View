"""Pix2Pix-style U-Net generator (Isola et al., 2017) for 256×256 inputs.

Architecture is modular so future work can add attention, residual blocks,
or a 3D variant without rewriting the training loop.

Note: the innermost encoder feature map is 1×1 for 256×256 with 8 downs.
Normalization is therefore omitted on the bottleneck (Pix2Pix convention /
numerical necessity for InstanceNorm / BatchNorm).
"""

from __future__ import annotations

import torch
from torch import nn


class DownBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        norm: bool = True,
        activation: str = "leaky",
    ):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not norm)
        ]
        if norm:
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        if activation == "leaky":
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == "relu":
            layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, *, dropout: bool = False, norm: bool = True):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not norm)
        ]
        if norm:
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        layers.append(nn.ReLU(inplace=True))
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetGenerator(nn.Module):
    """Encoder–decoder U-Net with skip connections and Tanh output in [-1, 1]."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        num_downs: int = 8,
    ):
        super().__init__()
        if num_downs < 3:
            raise ValueError("num_downs must be >= 3")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.num_downs = num_downs

        enc_channels: list[int] = []
        for i in range(num_downs):
            if i == 0:
                enc_channels.append(base_channels)
            elif i == 1:
                enc_channels.append(base_channels * 2)
            elif i == 2:
                enc_channels.append(base_channels * 4)
            else:
                enc_channels.append(base_channels * 8)

        self.encoder = nn.ModuleList()
        prev = in_channels
        for i, ch in enumerate(enc_channels):
            is_first = i == 0
            is_last = i == num_downs - 1
            # No norm on first layer; no norm on bottleneck (1×1 spatial).
            use_norm = (not is_first) and (not is_last)
            act = "relu" if is_last else "leaky"
            self.encoder.append(DownBlock(prev, ch, norm=use_norm, activation=act))
            prev = ch

        self.decoder = nn.ModuleList()
        for i in range(num_downs - 1):
            in_ch = enc_channels[-1 - i] * (2 if i > 0 else 1)
            out_ch = enc_channels[-2 - i]
            dropout = i < 3
            self.decoder.append(UpBlock(in_ch, out_ch, dropout=dropout, norm=True))

        self.final = nn.Sequential(
            nn.ConvTranspose2d(enc_channels[0] * 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        h = x
        for block in self.encoder:
            h = block(h)
            skips.append(h)
        h = skips[-1]
        for i, block in enumerate(self.decoder):
            h = block(h)
            skip = skips[-2 - i]
            if h.shape[-2:] != skip.shape[-2:]:
                h = torch.nn.functional.interpolate(
                    h, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            h = torch.cat([h, skip], dim=1)
        return self.final(h)


def count_parameters(module: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def summarize_model(module: nn.Module, input_size: tuple[int, ...] = (1, 1, 256, 256)) -> dict:
    counts = count_parameters(module)
    param_mb = counts["total"] * 4 / (1024**2)
    return {
        **counts,
        "approx_param_memory_mb": round(param_mb, 2),
        "example_input": list(input_size),
    }
