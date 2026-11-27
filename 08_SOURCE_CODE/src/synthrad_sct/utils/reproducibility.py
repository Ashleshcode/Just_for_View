"""Environment and reproducibility snapshots for each experiment run."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

from synthrad_sct.config import config_hash
from synthrad_sct.utils.device import describe_device
from synthrad_sct.utils.git_info import collect_git_info


def file_sha256(path: str | Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_environment(device=None) -> dict[str, Any]:
    import torch

    env: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    if device is not None:
        env.update(describe_device(device))
    for package in (
        "numpy",
        "pandas",
        "SimpleITK",
        "scikit-image",
        "torchvision",
        "torchmetrics",
        "OmegaConf",
        "nibabel",
    ):
        try:
            import importlib.metadata as md

            env[package] = md.version(package)
        except Exception:
            env[package] = "unknown"
    return env


def write_reproducibility(
    run_dir: str | Path,
    cfg: dict[str, Any],
    *,
    device=None,
    manifest_path: str | Path | None = None,
    split_path: str | Path | None = None,
) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    env = collect_environment(device)
    git = collect_git_info()
    repro = {
        "seed": cfg.get("reproducibility", {}).get("seed", cfg.get("split", {}).get("seed")),
        "config_hash": config_hash(cfg),
        "manifest_hash": file_sha256(manifest_path) if manifest_path else None,
        "split_hash": file_sha256(split_path) if split_path else None,
        "git": git,
        "deterministic_cudnn": cfg.get("reproducibility", {}).get("deterministic_cudnn", False),
        "note": (
            "Full CUDA determinism can reduce throughput; "
            "enable reproducibility.deterministic_cudnn only when required."
        ),
    }
    (run_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    (run_dir / "git_info.json").write_text(json.dumps(git, indent=2), encoding="utf-8")
    (run_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
