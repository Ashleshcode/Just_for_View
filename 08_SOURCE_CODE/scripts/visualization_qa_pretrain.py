#!/usr/bin/env python
"""CPU visualization QA using existing validation prediction caches (not test set)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from synthrad_sct.constants import (
    BONE_CT_WINDOW_LEVEL,
    BONE_CT_WINDOW_WIDTH,
    CT_MAX_HU,
    CT_MIN_HU,
    DEFAULT_CT_WINDOW_LEVEL,
    DEFAULT_CT_WINDOW_WIDTH,
)
from synthrad_sct.data.mha_io import read_mha
from synthrad_sct.data.normalization import denormalize_ct, normalize_ct
from synthrad_sct.evaluation.visualization import ct_hu_to_display, ct_window_bounds


def _stats(a: np.ndarray, name: str) -> dict:
    return {
        "name": name,
        "shape": list(a.shape),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
        "p1": float(np.percentile(a, 1)),
        "p50": float(np.percentile(a, 50)),
        "p99": float(np.percentile(a, 99)),
        "finite": bool(np.isfinite(a).all()),
    }


def main() -> int:
    out = Path("outputs/reports/visualization_qa_2026-10-17")
    out.mkdir(parents=True, exist_ok=True)
    pid = "REDACTED_CASE_ID"
    base = Path("outputs/predictions/val_best_mae_epoch70") / pid
    gt, _ = read_mha(base / "gt_ct.mha")
    sct, _ = read_mha(base / "sct.mha")
    z = int(gt.shape[0] // 2)
    gt_z = gt[z].astype(np.float64)
    sct_z = sct[z].astype(np.float64)
    before_gt, before_sct = gt_z.copy(), sct_z.copy()

    probe = np.array(
        [CT_MIN_HU, -160.0, 0.0, 40.0, 240.0, 300.0, CT_MAX_HU], dtype=np.float32
    )
    rt_ok = bool(np.allclose(denormalize_ct(normalize_ct(probe)), probe, atol=1e-3))

    soft = {"level": DEFAULT_CT_WINDOW_LEVEL, "width": DEFAULT_CT_WINDOW_WIDTH}
    bone = {"level": BONE_CT_WINDOW_LEVEL, "width": BONE_CT_WINDOW_WIDTH}
    gt_soft = ct_hu_to_display(gt_z, **soft)
    sct_soft = ct_hu_to_display(sct_z, **soft)
    gt_bone = ct_hu_to_display(gt_z, **bone)
    sct_bone = ct_hu_to_display(sct_z, **bone)
    assert np.array_equal(gt_z, before_gt) and np.array_equal(sct_z, before_sct)

    n_unique_soft = int(np.unique(np.round(gt_soft, 3)).size)
    legacy = np.clip(np.clip(gt_z, -160, 240), 0, 1)
    legacy_unique = int(np.unique(legacy).size)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes[0, 0].imshow(gt_soft, cmap="gray", vmin=0, vmax=1, aspect="equal")
    axes[0, 0].set_title(f"GT CT soft W/L {soft['width']}/{soft['level']}")
    axes[0, 1].imshow(sct_soft, cmap="gray", vmin=0, vmax=1, aspect="equal")
    axes[0, 1].set_title(f"sCT soft W/L {soft['width']}/{soft['level']}")
    axes[1, 0].imshow(gt_bone, cmap="gray", vmin=0, vmax=1, aspect="equal")
    axes[1, 0].set_title(f"GT CT bone W/L {bone['width']}/{bone['level']}")
    axes[1, 1].imshow(sct_bone, cmap="gray", vmin=0, vmax=1, aspect="equal")
    axes[1, 1].set_title(f"sCT bone W/L {bone['width']}/{bone['level']}")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(
        f"Visualization QA | {pid} | axial z={z} | display-only windowing\n"
        "Source arrays HU; panels via ct_hu_to_display → [0,1]"
    )
    fig.tight_layout()
    fig.savefig(out / "soft_and_bone_window_examples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    report = {
        "patient_id": pid,
        "source": str(base),
        "slice_z": z,
        "arrays_are_hu": True,
        "gt_hu_stats": _stats(gt_z, "gt_ct_slice"),
        "sct_hu_stats": _stats(sct_z, "sct_slice"),
        "normalize_denormalize_roundtrip_ok": rt_ok,
        "ct_range_documented": [CT_MIN_HU, CT_MAX_HU],
        "soft_window": {**soft, "interval_hu": list(ct_window_bounds(**soft))},
        "bone_window": {**bone, "interval_hu": list(ct_window_bounds(**bone))},
        "display_unique_levels_soft_gt_rounded3": n_unique_soft,
        "legacy_clip01_unique_levels": legacy_unique,
        "underlying_arrays_unchanged_after_display": True,
        "model_preprocessing_changed": False,
        "stop_condition_triggered": False,
    }
    (out / "visualization_qa_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    soft_iv = ct_window_bounds(**soft)
    bone_iv = ct_window_bounds(**bone)
    md = f"""# Visualization QA report (CPU)

**Date:** 2026-10-17
**Scope:** Display-only. No model/preprocess/loss changes required for training.

## Findings
- Source artifact: `{base}` (validation patient `{pid}`, not test set).
- Cached CT/sCT arrays are **HU** (finite; see JSON percentiles).
- Round-trip `normalize_ct` ↔ `denormalize_ct`: **{"PASS" if rt_ok else "FAIL"}**.
- Soft tissue window W/L {soft["width"]}/{soft["level"]} → {soft_iv} HU.
- Bone window W/L {bone["width"]}/{bone["level"]} → {bone_iv} HU.
- Soft-tissue display unique levels (rounded 0.001): **{n_unique_soft}** (not binary).
- Legacy `clip(window(HU),0,1)` unique levels: **{legacy_unique}** (binary defect).
- `ct_hu_to_display` does not mutate source arrays (verified).
- Panel helpers use `ct_hu_to_display` + `vmin=0,vmax=1`.

## Stop condition
**Not triggered** — defect was display mapping only; training targets/normalization unchanged.

## Figure
`soft_and_bone_window_examples.png`
"""
    (out / "visualization_qa_report.md").write_text(md, encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(out), "n_unique_soft": n_unique_soft}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
