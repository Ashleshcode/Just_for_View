"""U-Net + occupancy head wrapper (Option B pilot).

Default ``forward`` returns HU only (backwards compatible with callers that
expect a single tensor). Pass ``return_occupancy=True`` for ``(hu, logits)``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from synthrad_sct.models.occupancy_head import (
    FROZEN_P_OCC,
    OccupancyHead,
    init_occupancy_head,
    make_occupancy_head,
)
from synthrad_sct.models.unet import UNetGenerator


class UNetWithOccupancy(nn.Module):
    """Shared U-Net HU path plus dormant/active occupancy head (no HU gating)."""

    def __init__(
        self,
        generator: UNetGenerator,
        occupancy_head: OccupancyHead | None = None,
        *,
        head_init_seed: int = 101,
        p_occ: float = FROZEN_P_OCC,
    ) -> None:
        super().__init__()
        self.generator = generator
        if occupancy_head is None:
            head, meta = make_occupancy_head(seed=int(head_init_seed), p_occ=float(p_occ))
            self.occupancy_head = head
            self.head_meta: dict[str, Any] = meta
        else:
            self.occupancy_head = occupancy_head
            self.head_meta = init_occupancy_head(
                self.occupancy_head, seed=int(head_init_seed), p_occ=float(p_occ)
            )

    def encode_decode_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (hu, pre_final_feat) without occupancy coupling into HU."""
        unet = self.generator
        skips: list[torch.Tensor] = []
        h = x
        for block in unet.encoder:
            h = block(h)
            skips.append(h)
        h = skips[-1]
        for i, block in enumerate(unet.decoder):
            h = block(h)
            skip = skips[-2 - i]
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
        feat = h
        hu = unet.final(feat)
        return hu, feat

    def forward(
        self, x: torch.Tensor, *, return_occupancy: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hu, feat = self.encode_decode_features(x)
        if return_occupancy:
            return hu, self.occupancy_head(feat)
        return hu

    def occupancy_parameters(self) -> list[nn.Parameter]:
        return list(self.occupancy_head.parameters())

    def hu_parameters(self) -> list[nn.Parameter]:
        return list(self.generator.parameters())
