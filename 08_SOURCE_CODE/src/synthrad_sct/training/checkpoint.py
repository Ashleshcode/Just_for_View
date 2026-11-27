"""Checkpoint save / load with optimizer, scheduler, and AMP state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class CheckpointChannelMismatchError(ValueError):
    """Built model input channels disagree with checkpoint provenance."""


def input_channels_from_checkpoint_state(state: dict[str, Any]) -> int | None:
    """Return ``config.model.input_channels`` when present in a checkpoint payload."""
    cfg = state.get("config")
    if not isinstance(cfg, dict):
        return None
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict) or "input_channels" not in model_cfg:
        return None
    try:
        return int(model_cfg["input_channels"])
    except (TypeError, ValueError):
        return None


def assert_checkpoint_input_channels_compatible(model, state: dict[str, Any]) -> None:
    """Raise a clear error when checkpoint vs model MRI channel counts disagree."""
    model_ch = int(getattr(getattr(model, "generator", model), "in_channels", 1))
    ckpt_ch = input_channels_from_checkpoint_state(state)
    if ckpt_ch is not None and ckpt_ch != model_ch:
        raise CheckpointChannelMismatchError(
            f"checkpoint config model.input_channels={ckpt_ch} is incompatible with "
            f"built model generator.in_channels={model_ch}. "
            "Use the matching 1-channel (V1) or 3-channel (2.5D) configuration."
        )
    # Second safeguard: first encoder convolution weight shape when present.
    gen_state = state.get("generator")
    if isinstance(gen_state, dict):
        weight = None
        preferred = (
            "encoder.0.net.0.weight",
            "encoder.0.weight",
        )
        for key in preferred:
            if key in gen_state and getattr(gen_state[key], "ndim", 0) == 4:
                weight = gen_state[key]
                break
        if weight is None:
            for key, tensor in gen_state.items():
                if "encoder.0" in key and key.endswith("weight") and getattr(tensor, "ndim", 0) == 4:
                    weight = tensor
                    break
        if weight is not None:
            ckpt_in = int(weight.shape[1])
            if ckpt_in != model_ch:
                raise CheckpointChannelMismatchError(
                    f"checkpoint generator first-conv in_channels={ckpt_in} is incompatible "
                    f"with built model generator.in_channels={model_ch}."
                )


def save_checkpoint(
    path: str | Path,
    *,
    model,
    optim_g,
    optim_d,
    sched_g=None,
    sched_d=None,
    scaler=None,
    epoch: int,
    config: dict[str, Any],
    best_scores: dict[str, float] | None = None,
    early_stopping: dict[str, Any] | None = None,
    tissue_weight_controller: dict[str, Any] | None = None,
    review: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
    experiment_id: str = "",
    seed: int | None = None,
    git_commit: str | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_d = getattr(model, "discriminator", None) is not None
    adversarial = bool(getattr(model, "adversarial_training", has_d))
    payload = {
        "epoch": epoch,
        "generator": model.generator.state_dict(),
        "discriminator": model.discriminator.state_dict() if has_d else None,
        "optim_g": optim_g.state_dict(),
        "optim_d": optim_d.state_dict() if optim_d is not None else None,
        "sched_g": sched_g.state_dict() if sched_g is not None else None,
        "sched_d": sched_d.state_dict() if sched_d is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "best_scores": best_scores or {},
        "early_stopping": early_stopping or {},
        "tissue_weight_controller": tissue_weight_controller or {},
        "review": review or {},
        "rng_state": rng_state,
        "config": config,
        "experiment_id": experiment_id,
        "seed": seed,
        "git_commit": git_commit,
        "adversarial_training": adversarial,
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    model,
    optim_g=None,
    optim_d=None,
    sched_g=None,
    sched_d=None,
    scaler=None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    state = torch.load(path, map_location=device, weights_only=False)
    assert_checkpoint_input_channels_compatible(model, state)
    if "generator" in state:
        model.generator.load_state_dict(state["generator"])
        disc_state = state.get("discriminator")
        # Inference / generator-only: load D only when both the model and the
        # checkpoint carry discriminator weights.
        if getattr(model, "discriminator", None) is not None and disc_state is not None:
            model.discriminator.load_state_dict(disc_state)
    elif "model" in state:
        # Backward compatibility with earlier stub checkpoints.
        model.load_state_dict(state["model"])
    if optim_g is not None and state.get("optim_g"):
        optim_g.load_state_dict(state["optim_g"])
    if optim_d is not None and state.get("optim_d"):
        optim_d.load_state_dict(state["optim_d"])
    if sched_g is not None and state.get("sched_g"):
        sched_g.load_state_dict(state["sched_g"])
    if sched_d is not None and state.get("sched_d"):
        sched_d.load_state_dict(state["sched_d"])
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    return state
