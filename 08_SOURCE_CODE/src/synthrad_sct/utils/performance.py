"""Optional runtime performance flags (execution-oriented; config-gated).

These helpers do not change HN cohort rules, splits, or loss formulas.
Any flag that can alter numerics/training dynamics is documented in configs.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn

logger = logging.getLogger(__name__)


def apply_runtime_performance_flags(cfg: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Apply optional CUDA/cuDNN/TF32 flags from ``cfg['performance']``."""
    perf = cfg.get("performance") or {}
    applied: dict[str, Any] = {"device": str(device)}
    if device.type != "cuda":
        applied["skipped"] = "non-cuda device"
        return applied

    cudnn_benchmark = perf.get("cudnn_benchmark")
    if cudnn_benchmark is not None:
        torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
        applied["cudnn_benchmark"] = bool(cudnn_benchmark)

    allow_tf32 = perf.get("allow_tf32")
    if allow_tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
        # PyTorch 2.x also exposes float32 matmul precision.
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        applied["allow_tf32"] = bool(allow_tf32)

    applied["channels_last"] = bool(perf.get("channels_last", False))
    applied["reuse_generator_forward"] = bool(perf.get("reuse_generator_forward", False))
    applied["freeze_discriminator_for_generator"] = bool(
        perf.get("freeze_discriminator_for_generator", False)
    )
    applied["fused_adam"] = bool(perf.get("fused_adam", False))
    applied["torch_compile"] = bool(perf.get("torch_compile", False))
    logger.info("Performance flags: %s", applied)
    return applied


def maybe_channels_last(module: nn.Module, enabled: bool) -> nn.Module:
    if enabled:
        module = module.to(memory_format=torch.channels_last)
        logger.info("Converted model to channels_last memory format")
    return module


def maybe_compile_module(module: nn.Module, enabled: bool, **kwargs: Any) -> nn.Module:
    if not enabled:
        return module
    try:
        compiled = torch.compile(module, **kwargs)
        logger.info("torch.compile enabled (%s)", kwargs or {"mode": "default"})
        return compiled  # type: ignore[return-value]
    except Exception as exc:  # pragma: no cover - hardware/backend dependent
        logger.warning("torch.compile failed (%s); continuing without compile", exc)
        return module


def set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for param in module.parameters():
        param.requires_grad = requires_grad


def build_adam(params, *, lr: float, betas: tuple[float, float], fused: bool) -> torch.optim.Optimizer:
    kwargs: dict[str, Any] = {"lr": lr, "betas": betas}
    if fused and torch.cuda.is_available():
        try:
            return torch.optim.Adam(params, fused=True, **kwargs)
        except (TypeError, RuntimeError) as exc:
            logger.warning("Fused Adam unavailable (%s); using standard Adam", exc)
    return torch.optim.Adam(params, **kwargs)
