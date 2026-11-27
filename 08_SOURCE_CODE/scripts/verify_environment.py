#!/usr/bin/env python
"""Verify Python / PyTorch / CUDA environment for this project."""

from __future__ import annotations

import importlib.metadata as md
import json
import platform
import sys


def main() -> int:
    allow_cpu = "--allow-cpu" in sys.argv
    report: dict = {
        "python": sys.version,
        "python_version_ok": sys.version_info[:2] >= (3, 11),
        "os": platform.platform(),
        "allow_cpu": allow_cpu,
    }
    # Runtime guard retained for accidental use with older interpreters outside the package metadata.
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 11):
        print(json.dumps(report, indent=2))
        print("ERROR: Python >= 3.11 required", file=sys.stderr)
        return 1

    try:
        import torch

        report.update(
            {
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_runtime": torch.version.cuda,
            }
        )
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            x = torch.tensor([1.0], device="cuda")
            report.update(
                {
                    "gpu": props.name,
                    "vram_bytes": props.total_memory,
                    "vram_gb": round(props.total_memory / (1024**3), 2),
                    "cuda_tensor_result": float((x + 1).item()),
                }
            )
        else:
            report["cuda_tensor_result"] = "skipped (CUDA unavailable)"
            if not allow_cpu:
                print(json.dumps(report, indent=2))
                print(
                    "ERROR: CUDA is unavailable. Install a CUDA-enabled PyTorch build "
                    "matching your NVIDIA driver (see scripts/setup_windows.ps1). "
                    "Pass --allow-cpu only for CI/CPU smoke tests.",
                    file=sys.stderr,
                )
                return 1
            report["warning"] = "CPU fallback enabled via --allow-cpu"
    except Exception as exc:  # noqa: BLE001
        report["torch_error"] = str(exc)
        print(json.dumps(report, indent=2))
        return 1

    for package in [
        "SimpleITK",
        "numpy",
        "pandas",
        "PyYAML",
        "scikit-image",
        "torchvision",
        "torchmetrics",
        "nibabel",
        "OmegaConf",
    ]:
        try:
            report[package] = md.version(package)
        except md.PackageNotFoundError:
            report[package] = "not installed"

    print(json.dumps(report, indent=2))
    print("Environment OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
