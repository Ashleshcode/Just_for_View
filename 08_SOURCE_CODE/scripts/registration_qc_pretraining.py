#!/usr/bin/env python
"""Validation-only MR–CT registration visual QC (read-only; no training).

Produces checkerboard and edge-contour overlays for representative val patients
from Centers A and C. Does not modify source data, re-register, or touch test.
Geometry match is reported but is NOT treated as proof of registration quality.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage

from synthrad_sct.config import load_config
from synthrad_sct.constants import DEFAULT_CT_WINDOW_LEVEL, DEFAULT_CT_WINDOW_WIDTH
from synthrad_sct.data.cohort import validate_split_cohort
from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import geometries_match, read_mha
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.evaluation.visualization import apply_ct_window
from synthrad_sct.utils.logging import setup_logging

OUT_DEFAULT = Path(
    "outputs/reports/adaptive_tissue_weighting/bone_gap_diagnostic/"
    "registration_qc_pretraining"
)


def _select_val_patients(manifest: pd.DataFrame, val_ids: list[str]) -> list[dict[str, Any]]:
    """Deterministic representative picks: 2×A + 2×C covering cranial/mid/caudal."""
    picks: list[dict[str, Any]] = []
    for center, n in (("A", 2), ("C", 2)):
        ids = [
            pid
            for pid in val_ids
            if str(manifest.loc[manifest.patient_id == pid, "center"].iloc[0]) == center
        ]
        # Spread across the sorted ID list (stable, reproducible).
        ids = sorted(ids)
        if not ids:
            continue
        idxs = np.linspace(0, len(ids) - 1, num=min(n, len(ids)), dtype=int)
        for i in idxs:
            row = manifest.loc[manifest.patient_id == ids[int(i)]].iloc[0].to_dict()
            picks.append(row)
    return picks


def _normalize01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, (1, 99))
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _checkerboard(a: np.ndarray, b: np.ndarray, tile: int = 32) -> np.ndarray:
    h, w = a.shape
    yy, xx = np.indices((h, w))
    use_a = ((yy // tile) + (xx // tile)) % 2 == 0
    out = np.where(use_a, a, b)
    return out


def _edge_mag(x: np.ndarray) -> np.ndarray:
    gx = ndimage.sobel(x.astype(np.float32), axis=1)
    gy = ndimage.sobel(x.astype(np.float32), axis=0)
    mag = np.hypot(gx, gy)
    thr = float(np.percentile(mag, 90))
    return mag >= thr if thr > 0 else mag > 0


def _slice_indices(n_z: int) -> list[int]:
    """Cranial / mid / caudal thirds."""
    return sorted(
        {
            max(0, n_z // 6),
            n_z // 2,
            min(n_z - 1, (5 * n_z) // 6),
        }
    )


def _save_overlay_panel(
    *,
    mr: np.ndarray,
    ct: np.ndarray,
    mask: np.ndarray,
    path: Path,
    patient_id: str,
    center: str,
    z: int,
    spacing: tuple[float, float, float],
    origin: tuple[float, ...],
    direction: tuple[float, ...],
    size_xyz: tuple[int, ...],
    geom_ok: bool,
    ct_level: float,
    ct_width: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mr_n = _normalize01(mr)
    ct_w = apply_ct_window(ct, ct_level, ct_width)
    ct_n = _normalize01(ct_w)
    board = _checkerboard(mr_n, ct_n, tile=32)
    mr_e = _edge_mag(mr_n)
    ct_e = _edge_mag(ct_n)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(mr_n, cmap="gray", aspect="equal")
    axes[0, 0].set_title("MRI (p1–p99 norm)")
    axes[0, 1].imshow(ct_n, cmap="gray", aspect="equal")
    axes[0, 1].set_title(f"CT window {ct_width:.0f}/{ct_level:.0f}")
    axes[0, 2].imshow(board, cmap="gray", aspect="equal")
    axes[0, 2].set_title("MR|CT checkerboard (32px)")
    axes[1, 0].imshow(mr_n, cmap="gray", aspect="equal")
    axes[1, 0].contour(mask > 0, colors="lime", linewidths=0.6)
    axes[1, 0].set_title("MRI + mask contour")
    axes[1, 1].imshow(ct_n, cmap="gray", aspect="equal")
    axes[1, 1].contour(mask > 0, colors="cyan", linewidths=0.6)
    axes[1, 1].set_title("CT + mask contour")
    # Edge overlay: MR edges green, CT edges magenta
    rgb = np.stack([mr_n, mr_n, mr_n], axis=-1)
    rgb[mr_e, 1] = 1.0
    rgb[mr_e, 0] *= 0.3
    rgb[mr_e, 2] *= 0.3
    rgb[ct_e, 0] = 1.0
    rgb[ct_e, 1] *= 0.3
    rgb[ct_e, 2] = 1.0
    axes[1, 2].imshow(np.clip(rgb, 0, 1), aspect="equal")
    axes[1, 2].set_title("Edges: MR=green CT=magenta")
    for ax in axes.ravel():
        ax.axis("off")
    orient = (
        f"array=[z,y,x] z={z}/{mr.shape[0]} | spacing_xyz={spacing} | "
        f"size_xyz={size_xyz} | geom_match={geom_ok}"
    )
    fig.suptitle(
        f"{patient_id} | center {center} | val | {orient}\n"
        f"origin={origin} | direction={tuple(round(d, 4) for d in direction)}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/pix2pix_256_hn_dense_bone_aux_l015.yaml")
    p.add_argument("--output", default=str(OUT_DEFAULT))
    args = p.parse_args()
    setup_logging("INFO")

    cfg = load_config(args.config)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    img_dir = out / "overlays"
    img_dir.mkdir(parents=True, exist_ok=True)

    split = load_split(cfg["split"]["output"])
    assert_no_overlap(split)
    validate_split_cohort(split, allowed_centers=cfg["licensing"]["allowed_centers"])
    val_ids = list(split["val"])
    test_ids = set(split["test"])
    if set(val_ids) & test_ids:
        raise RuntimeError("val/test overlap")

    manifest = pd.read_csv(cfg["paths"]["manifest_csv"])
    picks = _select_val_patients(manifest, val_ids)
    if len(picks) < 4:
        raise RuntimeError(f"Expected ≥4 val picks, got {len(picks)}")

    wl = float(cfg.get("evaluation", {}).get("ct_window_level", DEFAULT_CT_WINDOW_LEVEL))
    ww = float(cfg.get("evaluation", {}).get("ct_window_width", DEFAULT_CT_WINDOW_WIDTH))

    rows: list[dict[str, Any]] = []
    files: list[str] = []
    flags: list[str] = []

    for case in picks:
        pid = str(case["patient_id"])
        center = str(case["center"])
        if pid in test_ids:
            raise RuntimeError(f"Refusing test patient {pid}")
        if center not in {"A", "C"}:
            raise RuntimeError(f"Unexpected center {center} for {pid}")

        mr, mr_meta = read_mha(resolve_data_path(case["mr_path"]))
        ct, ct_meta = read_mha(resolve_data_path(case["ct_path"]))
        mask, mask_meta = read_mha(resolve_data_path(case["mask_path"]))

        # Confirm orientation convention before drawing
        if mr.ndim != 3 or ct.ndim != 3 or mask.ndim != 3:
            raise RuntimeError(f"{pid}: expected 3D volumes")
        if mr.shape != ct.shape or mr.shape != mask.shape:
            flags.append(f"{pid}: SHAPE_MISMATCH mr={mr.shape} ct={ct.shape} mask={mask.shape}")

        geom_mr_ct = geometries_match(mr_meta, ct_meta)
        geom_mask_ct = geometries_match(mask_meta, ct_meta)
        geom_ok = bool(geom_mr_ct and geom_mask_ct)
        if not geom_ok:
            flags.append(f"{pid}: GEOMETRY_MISMATCH mr_ct={geom_mr_ct} mask_ct={geom_mask_ct}")

        spacing = tuple(float(x) for x in ct_meta["spacing"])
        for z in _slice_indices(mr.shape[0]):
            fname = f"val_center{center}_{pid}_z{z:04d}.png"
            path = img_dir / fname
            _save_overlay_panel(
                mr=mr[z],
                ct=ct[z],
                mask=mask[z],
                path=path,
                patient_id=pid,
                center=center,
                z=z,
                spacing=spacing,
                origin=tuple(float(x) for x in ct_meta["origin"]),
                direction=tuple(float(x) for x in ct_meta["direction"]),
                size_xyz=tuple(int(x) for x in ct_meta["size"]),
                geom_ok=geom_ok,
                ct_level=wl,
                ct_width=ww,
            )
            files.append(str(path))
            rows.append(
                {
                    "patient_id": pid,
                    "center": center,
                    "split": "val",
                    "slice_index_z": z,
                    "array_shape_zyx": list(mr.shape),
                    "spacing_xyz": list(spacing),
                    "origin": list(ct_meta["origin"]),
                    "direction": list(ct_meta["direction"]),
                    "size_xyz": list(ct_meta["size"]),
                    "geometries_match_mr_ct_mask": geom_ok,
                    "overlay_path": str(path),
                }
            )

    pd.DataFrame(rows).to_csv(out / "overlay_index.csv", index=False)

    # Qualitative gate: geometry failures block; visual judgment is human.
    status = "PASS_GEOMETRY_INCONCLUSIVE_VISUAL"
    if any("SHAPE_MISMATCH" in f or "GEOMETRY_MISMATCH" in f for f in flags):
        status = "BLOCKED_GEOMETRY"
    elif flags:
        status = "REVIEW_FLAGS"

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "status": status,
        "training_blocked": status.startswith("BLOCKED"),
        "claim_limit": (
            "Geometry match and visual overlays do NOT certify deformable "
            "registration quality. Gross misalignment, if present, should be "
            "visible on checkerboard/edge panels; absence of obvious failure "
            "is inconclusive."
        ),
        "split": "val_only",
        "n_val_patients_available": len(val_ids),
        "n_patients_audited": len(picks),
        "patients": [
            {"patient_id": c["patient_id"], "center": c["center"]} for c in picks
        ],
        "n_overlay_pngs": len(files),
        "flags": flags,
        "test_set_used": False,
        "source_data_modified": False,
        "array_orientation": "[z, y, x] via SimpleITK GetArrayFromImage",
        "files": files,
    }
    (out / "qc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = [
        "# Registration QC (pre-training, validation only)",
        "",
        f"**UTC:** {summary['generated_utc']}",
        f"**Status:** `{status}`",
        f"**Training blocked by this QC:** {summary['training_blocked']}",
        "",
        "## Scope",
        "",
        "- Validation patients only (seed-42 split); **test set not used**.",
        "- Centers A and C; read-only MHA load; no re-registration or resampling writes.",
        "- Array convention: `[z, y, x]` from SimpleITK.",
        "",
        "## Patients and slices",
        "",
        "| Patient | Center | Slices (z) | Geometry match |",
        "|---------|--------|------------|----------------|",
    ]
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_pid.setdefault(r["patient_id"], []).append(r)
    for pid, rs in by_pid.items():
        zs = ",".join(str(r["slice_index_z"]) for r in rs)
        report.append(
            f"| {pid} | {rs[0]['center']} | {zs} | {rs[0]['geometries_match_mr_ct_mask']} |"
        )
    report += [
        "",
        "## Findings",
        "",
        f"- Flags: {flags if flags else 'none'}.",
        f"- Overlay PNGs: `{img_dir}` ({len(files)} files).",
        "- Index CSV: `overlay_index.csv`.",
        "",
        "## Interpretation limit",
        "",
        summary["claim_limit"],
        "",
        "Human review of checkerboard and MR/CT edge overlays is required before "
        "treating registration as adequate for training. This automated step only "
        "checks array shapes, SimpleITK geometry equality, and produces visuals.",
        "",
    ]
    (out / "registration_qc_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": status, "out": str(out), "n_pngs": len(files)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
