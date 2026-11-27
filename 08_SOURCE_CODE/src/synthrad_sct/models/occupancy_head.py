"""Occupancy head for Option B pilot (identical across M0/A/B/C).

Does not modify the HU pathway. Attach beside the U-Net pre-final features.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import torch
from torch import nn


FROZEN_P_OCC: float = 0.1075547
V1_INIT_SHA256: str = "7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164"


def occupancy_logit_bias(p_occ: float = FROZEN_P_OCC) -> float:
    p = float(min(max(p_occ, 1e-6), 1.0 - 1e-6))
    return float(math.log(p / (1.0 - p)))


def _snapshot_rng_states() -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if state["cuda_available"]:
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_states(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    if state.get("cuda_available") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class OccupancyHead(nn.Module):
    """ConvTranspose2d(128→64,k4,s2) + ReLU + Conv2d(64→1,k1) → occupancy logits."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)

    @property
    def final_bias(self) -> nn.Parameter:
        bias = self.net[-1].bias
        assert bias is not None
        return bias


def init_occupancy_head(
    head: OccupancyHead,
    *,
    seed: int,
    p_occ: float = FROZEN_P_OCC,
) -> dict[str, Any]:
    """Deterministic head init with isolated RNG; restores global torch RNG states.

    Note: constructing ``OccupancyHead()`` itself may consume global RNG via
    default ``nn.Conv*`` reset. Prefer :func:`make_occupancy_head` when RNG
    isolation across construction+init is required.
    """
    snap = _snapshot_rng_states()
    try:
        return _init_occupancy_head_unlocked(head, seed=seed, p_occ=p_occ)
    finally:
        _restore_rng_states(snap)


def _init_occupancy_head_unlocked(
    head: OccupancyHead,
    *,
    seed: int,
    p_occ: float,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    for m in head.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5), generator=g)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    logit = occupancy_logit_bias(p_occ)
    with torch.no_grad():
        head.final_bias.fill_(logit)
    return {
        "init_seed": int(seed),
        "p_occ": float(p_occ),
        "logit_bias": float(logit),
        "param_count": int(sum(p.numel() for p in head.parameters())),
        "param_sha256": occupancy_head_param_sha256(head),
    }


def make_occupancy_head(*, seed: int, p_occ: float = FROZEN_P_OCC) -> tuple[OccupancyHead, dict[str, Any]]:
    """Construct + initialise occupancy head under full RNG isolation."""
    snap = _snapshot_rng_states()
    try:
        head = OccupancyHead()
        meta = _init_occupancy_head_unlocked(head, seed=seed, p_occ=p_occ)
        return head, meta
    finally:
        _restore_rng_states(snap)


def occupancy_head_param_sha256(head: OccupancyHead) -> str:
    h = hashlib.sha256()
    for p in head.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
