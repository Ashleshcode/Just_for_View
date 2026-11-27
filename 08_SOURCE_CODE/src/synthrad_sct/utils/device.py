"""Device selection for NVIDIA GPU / CPU fallback."""

from __future__ import annotations

import logging
import warnings

import torch

logger = logging.getLogger(__name__)


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_cuda:
        warnings.warn(
            "CUDA is unavailable. Falling back to CPU. "
            "This project targets an NVIDIA GPU (e.g. RTX 4060 8 GB).",
            RuntimeWarning,
            stacklevel=2,
        )
        logger.warning("CUDA unavailable — using CPU")
    return torch.device("cpu")


def gpu_memory_mb() -> float | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / (1024**2)


def describe_device(device: torch.device) -> dict[str, object]:
    info: dict[str, object] = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            {
                "gpu_name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
            }
        )
    return info
