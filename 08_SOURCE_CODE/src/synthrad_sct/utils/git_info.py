"""Best-effort git metadata for experiment reproducibility."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def collect_git_info(repo_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root else Path.cwd()
    info: dict[str, Any] = {"available": False}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        info = {
            "available": True,
            "commit": commit,
            "branch": branch,
            "dirty": bool(dirty),
        }
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        pass
    return info
