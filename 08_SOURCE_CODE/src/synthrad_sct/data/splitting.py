"""Patient-level train/val/test splitting with optional center stratification."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _stratified_patient_split(
    ids: list[str],
    centers: dict[str, str],
    seed: int,
    ratios: tuple[float, float, float],
) -> dict[str, list[str]]:
    """Deterministic center-stratified split; falls back to global shuffle."""
    rng = np.random.default_rng(seed)
    by_center: dict[str, list[str]] = {}
    for pid in ids:
        by_center.setdefault(centers.get(pid, "UNKNOWN"), []).append(pid)

    train: list[str] = []
    val: list[str] = []
    test: list[str] = []
    for center in sorted(by_center):
        group = sorted(by_center[center])
        rng.shuffle(group)
        n = len(group)
        if n == 0:
            continue
        # For tiny groups, put at least one in train when possible.
        train_n = int(round(n * ratios[0]))
        val_n = int(round(n * ratios[1]))
        if n >= 3:
            train_n = max(1, train_n)
            val_n = max(1, min(val_n, n - train_n - 1))
            test_n = n - train_n - val_n
            if test_n < 1:
                # steal from train
                train_n = max(1, train_n - 1)
                test_n = n - train_n - val_n
        else:
            # Extremely small center groups: keep deterministic assignment.
            train_n = min(n, max(1, train_n)) if n else 0
            val_n = 1 if n >= 2 and val_n > 0 else 0
            test_n = n - train_n - val_n
        train.extend(group[:train_n])
        val.extend(group[train_n : train_n + val_n])
        test.extend(group[train_n + val_n :])

    return {
        "train": sorted(train),
        "val": sorted(val),
        "test": sorted(test),
    }


def make_patient_split(
    manifest: pd.DataFrame,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    stratify_by_center: bool = True,
) -> dict[str, list[str]]:
    """Create a patient-level split. Never splits individual slices."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    eligible = manifest[
        (manifest["validation_status"] == "valid") & (manifest["licensing_status"] == "allowed")
    ]
    if eligible.empty:
        raise ValueError(
            "No eligible patients for split. Check validation_status and licensing_status "
            "(allowed_centers must include at least one present center)."
        )

    ids = eligible["patient_id"].drop_duplicates().tolist()
    centers = dict(zip(eligible["patient_id"], eligible["center"], strict=False))

    if stratify_by_center:
        result = _stratified_patient_split(ids, centers, seed, ratios)
    else:
        rng = np.random.default_rng(seed)
        shuffled = list(ids)
        rng.shuffle(shuffled)
        n = len(shuffled)
        train_n = int(round(n * ratios[0]))
        val_n = int(round(n * ratios[1]))
        result = {
            "train": sorted(shuffled[:train_n]),
            "val": sorted(shuffled[train_n : train_n + val_n]),
            "test": sorted(shuffled[train_n + val_n :]),
        }

    assert_no_overlap(result)
    result["meta"] = {  # type: ignore[assignment]
        "seed": seed,
        "ratios": list(ratios),
        "stratify_by_center": stratify_by_center,
        "n_eligible": len(ids),
        "n_train": len(result["train"]),
        "n_val": len(result["val"]),
        "n_test": len(result["test"]),
        "center_counts": {
            split_name: {
                str(center): int(count)
                for center, count in eligible[eligible["patient_id"].isin(result[split_name])]["center"]
                .value_counts()
                .sort_index()
                .items()
            }
            for split_name in ("train", "val", "test")
        },
    }
    # Ensure JSON-serializable seed / counts
    result["meta"]["seed"] = int(seed)
    result["meta"]["n_eligible"] = int(len(ids))
    result["meta"]["n_train"] = int(len(result["train"]))
    result["meta"]["n_val"] = int(len(result["val"]))
    result["meta"]["n_test"] = int(len(result["test"]))
    return result


def assert_no_overlap(split: dict[str, list[str]]) -> None:
    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
    if train & val:
        raise AssertionError(f"train/val patient overlap: {sorted(train & val)}")
    if train & test:
        raise AssertionError(f"train/test patient overlap: {sorted(train & test)}")
    if val & test:
        raise AssertionError(f"val/test patient overlap: {sorted(val & test)}")


def save_split(split: dict[str, list[str]], path: str | Path, *, overwrite: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Split already exists: {path}. Reuse it to prevent leakage "
            f"(pass overwrite=True only when intentionally regenerating)."
        )
    # Persist patient lists + meta; also write simple txt lists for convenience.
    path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    for name in ("train", "val", "test"):
        txt = path.parent / f"{name}.txt"
        txt.write_text("\n".join(split[name]) + ("\n" if split[name] else ""), encoding="utf-8")
    logger.info("Saved split to %s", path)


def load_split(path: str | Path) -> dict[str, list[str]]:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert_no_overlap(data)
    return data


def split_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
