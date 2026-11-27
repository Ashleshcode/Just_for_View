"""Fixed native-patch validation catalogue (freeze §E)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from synthrad_sct.data.patch_padding import DEFAULT_PATCH_SIZE, legal_origin_bounds
from synthrad_sct.data.patch_sampling import VALC_SALT, build_eligible_origin_index, stream_seed

PATCHES_PER_VAL_PATIENT = 32


def catalogue_hash(entries: list[dict[str, Any]]) -> str:
    blob = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _stratify_4x4(
    origins: list[tuple[int, int]],
    y_bounds: tuple[int, int],
    x_bounds: tuple[int, int],
) -> list[list[tuple[int, int]]]:
    y_min, y_max = y_bounds
    x_min, x_max = x_bounds
    bins: list[list[tuple[int, int]]] = [[] for _ in range(16)]
    y_span = max(y_max - y_min + 1, 1)
    x_span = max(x_max - x_min + 1, 1)
    for y0, x0 in origins:
        yi = min(3, int((y0 - y_min) * 4 / y_span))
        xi = min(3, int((x0 - x_min) * 4 / x_span))
        bins[yi * 4 + xi].append((y0, x0))
    return bins


def build_patient_catalogue_entries(
    patient_id: str,
    patient_index: int,
    get_volume: Callable[[str], Any],
    *,
    base_seed: int = 42,
    n_patches: int = PATCHES_PER_VAL_PATIENT,
) -> tuple[list[dict[str, Any]], bool]:
    """Build ``n_patches`` fixed (z,y0,x0) entries for one val patient."""
    ss = np.random.SeedSequence([stream_seed(base_seed), VALC_SALT, int(patient_index)])
    rng = np.random.default_rng(ss)
    vol = get_volume(patient_id)
    retained = list(vol.retained_indices)
    if not retained:
        raise ValueError(f"val patient {patient_id} has no retained slices")

    # Pool: for each retained z, all eligible origins; store as (z,y0,x0)
    pool: list[tuple[int, int, int]] = []
    # Use first retained slice geometry for 4x4 box (same H,W all z)
    h, w = int(vol.mask.shape[1]), int(vol.mask.shape[2])
    yb, xb = legal_origin_bounds(h, w)
    for z in retained:
        # Compact index → iterator (avoid retaining per-slice Python origin lists).
        for y0, x0 in build_eligible_origin_index(np.asarray(vol.mask[z])).iter_origins():
            pool.append((int(z), int(y0), int(x0)))
    if not pool:
        raise ValueError(f"val patient {patient_id} has no eligible patch origins")

    # Stratify by origin position (ignore z for binning), then round-robin.
    origin_only = [(y0, x0) for _z, y0, x0 in pool]
    # Map origin -> list of (z,y0,x0)
    by_origin: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for z, y0, x0 in pool:
        by_origin.setdefault((y0, x0), []).append((z, y0, x0))
    bins = _stratify_4x4(list(by_origin.keys()), yb, xb)
    # Shuffle within bins
    ordered_origins: list[tuple[int, int]] = []
    for b in bins:
        rng.shuffle(b)
    # Round-robin across non-empty bins
    ptrs = [0] * 16
    while len(ordered_origins) < len(by_origin):
        progressed = False
        for bi, b in enumerate(bins):
            if ptrs[bi] < len(b):
                ordered_origins.append(b[ptrs[bi]])
                ptrs[bi] += 1
                progressed = True
        if not progressed:
            break

    # Expand origins to concrete (z,y0,x0) by sampling z among available for that origin
    candidates: list[tuple[int, int, int]] = []
    for y0, x0 in ordered_origins:
        opts = list(by_origin[(y0, x0)])
        rng.shuffle(opts)
        candidates.extend(opts)

    replacement_used = False
    selected: list[tuple[int, int, int]] = []
    if len(candidates) >= n_patches:
        # unique first
        seen: set[tuple[int, int, int]] = set()
        for item in candidates:
            if item in seen:
                continue
            seen.add(item)
            selected.append(item)
            if len(selected) >= n_patches:
                break
        if len(selected) < n_patches:
            replacement_used = True
            while len(selected) < n_patches:
                selected.append(candidates[int(rng.integers(0, len(candidates)))])
    else:
        replacement_used = True
        selected = list(candidates)
        while len(selected) < n_patches:
            selected.append(candidates[int(rng.integers(0, len(candidates)))])

    entries = [
        {
            "patient_id": str(patient_id),
            "z": int(z),
            "y0": int(y0),
            "x0": int(x0),
            "patch_size": DEFAULT_PATCH_SIZE,
        }
        for z, y0, x0 in selected[:n_patches]
    ]
    return entries, replacement_used


def build_val_catalogue(
    val_patient_ids: Sequence[str],
    get_volume: Callable[[str], Any],
    *,
    base_seed: int = 42,
    n_patches: int = PATCHES_PER_VAL_PATIENT,
) -> dict[str, Any]:
    ids = sorted(str(x) for x in val_patient_ids)
    all_entries: list[dict[str, Any]] = []
    replacement_flags: dict[str, bool] = {}
    for i, pid in enumerate(ids):
        entries, repl = build_patient_catalogue_entries(
            pid, i, get_volume, base_seed=base_seed, n_patches=n_patches
        )
        all_entries.extend(entries)
        replacement_flags[pid] = repl
    if len(all_entries) != len(ids) * n_patches:
        raise RuntimeError(
            f"catalogue size {len(all_entries)} != {len(ids)}*{n_patches}"
        )
    payload = {
        "name": "native_patch_val_catalogue_seed42",
        "metric_label": "native_patch_monitor",
        "n_patients": len(ids),
        "patches_per_patient": n_patches,
        "n_patches_total": len(all_entries),
        "base_seed": int(base_seed),
        "stream_seed": stream_seed(base_seed),
        "replacement_used_by_patient": replacement_flags,
        "entries": all_entries,
    }
    payload["catalogue_sha256"] = catalogue_hash(all_entries)
    return payload


def save_val_catalogue(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_val_catalogue(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
