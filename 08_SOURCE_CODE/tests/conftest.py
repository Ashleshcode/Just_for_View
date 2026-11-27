"""Shared fixtures: tiny synthetic MHA cohort (never uses real SynthRAD data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from synthrad_sct.data.mha_io import write_mha


def _write_case(root: Path, pid: str, size: int = 24, depth: int = 6) -> None:
    case = root / pid
    case.mkdir(parents=True)
    zz, yy, xx = np.mgrid[:depth, :size, :size]
    mask = (((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (size * 0.35) ** 2).astype(np.float32)
    mr = (mask * (40 + zz * 2 + yy)).astype(np.float32)
    ct = (mask * (150 + zz * 10) - 1024.0 * (1.0 - mask)).astype(np.float32)
    meta = {
        "spacing": (1.0, 1.0, 1.0),
        "origin": (0.0, 0.0, 0.0),
        "direction": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    }
    write_mha(mr, case / "mr.mha", meta)
    write_mha(ct, case / "ct.mha", meta)
    write_mha(mask, case / "mask.mha", meta)


@pytest.fixture()
def synthetic_hn_root(tmp_path: Path) -> Path:
    root = tmp_path / "Task1" / "HN"
    for i, center in enumerate(["A", "A", "A", "C", "C", "C"]):
        _write_case(root, f"1HN{center}{i:03d}")
    return root
