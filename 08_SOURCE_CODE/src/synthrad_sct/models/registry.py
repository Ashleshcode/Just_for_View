"""Model registry for Pix2Pix and future CycleGAN / 3D / diffusion models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from synthrad_sct.models.pix2pix import Pix2Pix

MODEL_REGISTRY: dict[str, Callable[..., Any]] = {
    "pix2pix": Pix2Pix,
}


def register_model(name: str, factory: Callable[..., Any]) -> None:
    MODEL_REGISTRY[name] = factory


def build_model(config: dict[str, Any]):
    name = config.get("name", "pix2pix")
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Registered: {sorted(MODEL_REGISTRY)}")
    if name == "pix2pix":
        adv = config.get("adversarial_training", True)
        if not isinstance(adv, bool):
            raise ValueError(
                "model.adversarial_training must be a boolean, "
                f"got {type(adv).__name__}: {adv!r}"
            )
        return Pix2Pix(
            input_channels=int(config.get("input_channels", 1)),
            output_channels=int(config.get("output_channels", 1)),
            base_channels=int(config.get("base_channels", 64)),
            num_downs=int(config.get("num_downs", 8)),
            discriminator_layers=int(config.get("discriminator_layers", 3)),
            adversarial_training=adv,
        )
    return MODEL_REGISTRY[name](**{k: v for k, v in config.items() if k != "name"})


def list_models() -> list[str]:
    return sorted(MODEL_REGISTRY)
