"""V1-preserving bone-core refinement wrapper.

Training forward (256x256, per slice):
    v1_hu         = denorm(V1(x))                      (frozen)
    occupancy     = sigmoid(occ_head(feat, v1_norm, x)) (bone-core probability p_core)
    bounded_delta = tanh(raw_residual) * delta_max_hu   (HU, bounded)
    train_final   = clip(v1_hu + bounded_delta, -1024, 3071)   # no soft gate

At inference the composition is native and hard-gated (see ``evaluation``):
    gate          = (p_core_native >= frozen_threshold) & mri_body_mask
    delta_applied = gate * bounded_delta_native           (exactly 0 elsewhere)
    final         = clip(v1_native + delta_applied, -1024, 3071)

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

from synthrad_sct.bone_core_refinement import constants as K
from synthrad_sct.models.unet import UNetGenerator


def denormalize_ct_torch(x: torch.Tensor, low: float = K.CT_MIN_HU, high: float = K.CT_MAX_HU) -> torch.Tensor:
    """Torch twin of ``normalization.denormalize_ct`` (clip to [-1, 1] then linear map)."""
    return (x.clamp(-1.0, 1.0) + 1.0) * 0.5 * (high - low) + low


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
    """Trainable part only: occupancy (bone-core) head + residual head."""

    def __init__(self, feature_channels: int, in_channels: int, *, delta_max_hu: float, threshold: float | None = None):
        super().__init__()
        if not (K.CAP_CLAMP_HU[0] <= float(delta_max_hu) <= K.CAP_CLAMP_HU[1]):
            raise ValueError(f"delta_max_hu {delta_max_hu} outside frozen clamp {K.CAP_CLAMP_HU}")
        self.delta_max_hu = float(delta_max_hu)
        # Frozen inference gate threshold (set after OOF calibration). Plain attribute: it is NOT a learned
        # parameter and is deliberately excluded from state_dict / heads hash.
        self.inference_threshold: float | None = None if threshold is None else float(threshold)
        prior = K.OCC_INIT_PRIOR
        self.occupancy = RefinementHead(feature_channels, in_channels, out_bias=math.log(prior / (1.0 - prior)))
        self.residual = RefinementHead(feature_channels, in_channels, out_bias=0.0)

    def set_inference_threshold(self, threshold: float) -> None:
        t = float(threshold)
        if not (0.0 < t < 1.0):
            raise ValueError(f"inference threshold must be in (0, 1), got {t}")
        self.inference_threshold = t

    def forward(self, feat: torch.Tensor, v1_norm: torch.Tensor, mr: torch.Tensor) -> dict[str, torch.Tensor]:
        v1_hu = denormalize_ct_torch(v1_norm)
        occ_logits = self.occupancy(feat, v1_norm, mr)
        raw = self.residual(feat, v1_norm, mr)
        bounded = torch.tanh(raw) * self.delta_max_hu
        final = (v1_hu + bounded).clamp(K.CT_MIN_HU, K.CT_MAX_HU)
        return {
            "v1_norm": v1_norm,
            "v1_hu": v1_hu,
            "occupancy_logits": occ_logits,
            "occupancy_probability": torch.sigmoid(occ_logits),
            "raw_delta": raw,
            "bounded_delta_hu": bounded,
            # ungated training-time composition (only ever scored inside the reference bone core)
            "train_final_hu": final,
        }


class V1PreservingBoneRefiner(nn.Module):
    """Frozen V1 + trainable refinement heads."""

    def __init__(self, generator: UNetGenerator, *, delta_max_hu: float, threshold: float | None = None):
        super().__init__()
        self.v1 = FrozenV1(generator)
        self.heads = RefinementHeads(
            self.v1.feature_channels, self.v1.in_channels, delta_max_hu=delta_max_hu, threshold=threshold
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.v1.train(False)
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.heads.parameters())

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        v1_norm, feat = self.v1(x)
        return self.heads(feat.detach(), v1_norm.detach(), x)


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
        "inference_threshold": heads.inference_threshold,
        "gate": "inference: (p_core_native >= frozen_threshold) & mri_body_mask, hard; delta exactly 0 elsewhere",
        "residual_bound": "tanh(raw) * delta_max_hu",
        "head_input": "V1 last-decoder feature (pre-hook on generator.final) + V1 normalised output + MRI",
        "occupancy_init_bias": f"logit({K.OCC_INIT_PRIOR})",
    }
