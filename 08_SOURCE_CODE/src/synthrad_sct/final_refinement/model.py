"""V1-preserving, bone-selective residual refinement wrapper.

final_hu = clip(v1_hu + g(p_bone) * tanh(raw_delta) * delta_max_hu, -1024, 3071)

The V1 generator is frozen (eval, requires_grad=False, run under no_grad).
Its output is exactly ``generator(x)``; the last decoder feature (input of
``generator.final``) is captured by a forward pre-hook, not by re-implementing
the V1 forward.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from synthrad_sct.final_refinement import constants as K
from synthrad_sct.models.unet import UNetGenerator


def denormalize_ct_torch(x: torch.Tensor, low: float = K.CT_MIN_HU, high: float = K.CT_MAX_HU) -> torch.Tensor:
    """Torch twin of ``normalization.denormalize_ct`` (clip to [-1, 1] then linear map)."""
    return (x.clamp(-1.0, 1.0) + 1.0) * 0.5 * (high - low) + low


def gate_fn(p: torch.Tensor, tau: float = K.GATE_TAU) -> torch.Tensor:
    """Smoothstep gate: exactly 0 for p <= tau, rises C1-smoothly to 1 at p = 1."""
    s = ((p - tau) / (1.0 - tau)).clamp(0.0, 1.0)
    g = s * s * (3.0 - 2.0 * s)
    return torch.where(p > tau, g, torch.zeros_like(g))


def state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


class FrozenV1(nn.Module):
    """Frozen V1 generator returning (normalised output, last decoder feature)."""

    def __init__(self, generator: UNetGenerator):
        super().__init__()
        self.generator = generator
        for p in self.generator.parameters():
            p.requires_grad_(False)
        self.generator.eval()
        self._feature: torch.Tensor | None = None
        self.generator.final.register_forward_pre_hook(self._capture)
        self.feature_channels = int(self.generator.final[0].in_channels)
        self.in_channels = int(self.generator.in_channels)

    def _capture(self, _module, inputs):
        self._feature = inputs[0]

    def train(self, mode: bool = True):  # noqa: ARG002 - V1 always stays in eval mode
        super().train(False)
        self.generator.eval()
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.generator.eval()
        self._feature = None
        y = self.generator(x)
        feat = self._feature
        self._feature = None
        if feat is None:
            raise RuntimeError("V1 feature hook did not fire")
        return y, feat


class RefinementHead(nn.Module):
    """Lightweight head on the frozen last-decoder feature + V1 output + MRI."""

    def __init__(self, feature_channels: int, in_channels: int, mid: int = K.HEAD_MID_CHANNELS, out_bias: float = 0.0):
        super().__init__()
        self.reduce = nn.Conv2d(feature_channels, mid, kernel_size=1)
        self.body = nn.Sequential(
            nn.Conv2d(mid + in_channels + 1, mid, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
        )
        self.out = nn.Conv2d(mid, 1, kernel_size=1)
        nn.init.constant_(self.out.bias, float(out_bias))

    def forward(self, feat: torch.Tensor, v1_norm: torch.Tensor, mr: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.reduce(feat), 0.2)
        if h.shape[-2:] != v1_norm.shape[-2:]:
            h = F.interpolate(h, size=v1_norm.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(self.body(torch.cat([h, v1_norm, mr], dim=1)))


class RefinementHeads(nn.Module):
    """Trainable part only: occupancy head + residual head."""

    def __init__(self, feature_channels: int, in_channels: int, *, delta_max_hu: float, tau: float = K.GATE_TAU):
        super().__init__()
        if not (K.CAP_CLAMP_HU[0] <= float(delta_max_hu) <= K.CAP_CLAMP_HU[1]):
            raise ValueError(f"delta_max_hu {delta_max_hu} outside frozen clamp {K.CAP_CLAMP_HU}")
        self.delta_max_hu = float(delta_max_hu)
        self.tau = float(tau)
        prior = K.OCC_INIT_PRIOR
        self.occupancy = RefinementHead(feature_channels, in_channels, out_bias=math.log(prior / (1.0 - prior)))
        self.residual = RefinementHead(feature_channels, in_channels, out_bias=0.0)

    def forward(
        self,
        feat: torch.Tensor,
        v1_norm: torch.Tensor,
        mr: torch.Tensor,
        *,
        _calibration_gate_open: bool = False,
    ) -> dict[str, torch.Tensor]:
        v1_hu = denormalize_ct_torch(v1_norm)
        occ_logits = self.occupancy(feat, v1_norm, mr)
        p = torch.sigmoid(occ_logits)
        gate = torch.ones_like(p) if _calibration_gate_open else gate_fn(p, self.tau)
        raw = self.residual(feat, v1_norm, mr)
        delta = torch.tanh(raw) * self.delta_max_hu
        gated = torch.where(gate > 0, gate * delta, torch.zeros_like(delta))
        final = (v1_hu + gated).clamp(K.CT_MIN_HU, K.CT_MAX_HU)
        return {
            "v1_norm": v1_norm,
            "v1_hu": v1_hu,
            "occupancy_logits": occ_logits,
            "occupancy_probability": p,
            "gate": gate,
            "raw_delta": raw,
            "gated_delta_hu": gated,
            "final_hu": final,
        }


class V1PreservingBoneRefiner(nn.Module):
    """Frozen V1 + trainable refinement heads."""

    def __init__(self, generator: UNetGenerator, *, delta_max_hu: float, tau: float = K.GATE_TAU):
        super().__init__()
        self.v1 = FrozenV1(generator)
        self.heads = RefinementHeads(self.v1.feature_channels, self.v1.in_channels, delta_max_hu=delta_max_hu, tau=tau)

    def train(self, mode: bool = True):
        super().train(mode)
        self.v1.train(False)
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.heads.parameters())

    def forward(self, x: torch.Tensor, *, _calibration_gate_open: bool = False) -> dict[str, torch.Tensor]:
        v1_norm, feat = self.v1(x)
        out = self.heads(feat.detach(), v1_norm.detach(), x, _calibration_gate_open=_calibration_gate_open)
        return out


def build_v1_generator() -> UNetGenerator:
    return UNetGenerator(
        K.V1_ARCH["in_channels"], K.V1_ARCH["out_channels"], K.V1_ARCH["base_channels"], K.V1_ARCH["num_downs"]
    )


def load_frozen_v1(checkpoint: str | Path = K.V1_CHECKPOINT, *, device: torch.device | str = "cpu") -> UNetGenerator:
    """Load V1 ``best_mae.pt`` generator weights (SHA must be verified by the caller first)."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg_model = (state.get("config") or {}).get("model") or {}
    for key, val in K.V1_ARCH.items():
        src = {"in_channels": "input_channels", "out_channels": "output_channels"}.get(key, key)
        if src in cfg_model and int(cfg_model[src]) != int(val):
            raise ValueError(f"V1 checkpoint {src}={cfg_model[src]} != frozen {val}")
    gen = build_v1_generator()
    gen.load_state_dict(state["generator"], strict=True)
    del state
    gen.to(device)
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen


def heads_payload_sha(heads: RefinementHeads) -> str:
    return state_dict_sha256(heads.state_dict())


def v1_param_sha(generator: nn.Module) -> str:
    return state_dict_sha256(generator.state_dict())


def describe_heads(heads: RefinementHeads) -> dict[str, Any]:
    n = sum(p.numel() for p in heads.parameters())
    return {
        "trainable_parameters": int(n),
        "delta_max_hu": heads.delta_max_hu,
        "tau": heads.tau,
        "gate": "smoothstep(clamp((p-tau)/(1-tau),0,1)); exactly 0 for p<=tau",
        "residual_bound": "tanh(raw) * delta_max_hu",
        "head_input": "V1 last-decoder feature (pre-hook on generator.final) + V1 normalised output + MRI",
        "occupancy_init_bias": "logit(0.1) (gate closed at initialisation)",
    }
