#!/usr/bin/env python
"""Targeted MRI–CT alignment investigation for three validation patients.

Read-only: does not modify source volumes, transforms, models, or prior QC artifacts.
Writes only under registration_qc_validation24_corrected/targeted_alignment_investigation/.
"""

from __future__ import annotations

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
from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import geometries_match, read_mha
from synthrad_sct.data.preprocessing import load_aligned_case
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.evaluation.registration_qc_slices import (
    physical_point_xyz,
    slice_indices_physical,
    superior_coordinate_mm,
)
from synthrad_sct.evaluation.visualization import apply_ct_window

OUT = Path("outputs/reports/registration_qc_validation24_corrected/targeted_alignment_investigation")
FIG = OUT / "figures"
PIDS = ("REDACTED_CASE_ID", "REDACTED_CASE_ID", "REDACTED_CASE_ID")
PRIORITY = {"REDACTED_CASE_ID": "high", "REDACTED_CASE_ID": "high", "REDACTED_CASE_ID": "secondary"}


def _norm01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, (1, 99))
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _edge(x: np.ndarray) -> np.ndarray:
    gx = ndimage.sobel(x.astype(np.float32), axis=1)
    gy = ndimage.sobel(x.astype(np.float32), axis=0)
    mag = np.hypot(gx, gy)
    thr = float(np.percentile(mag, 90))
    return mag >= thr if thr > 0 else mag > 0


def _extent(meta: dict[str, Any], shape_zyx: tuple[int, ...]) -> dict[str, Any]:
    nz, ny, nx = shape_zyx
    c0 = physical_point_xyz((0, 0, 0), origin=meta["origin"], spacing=meta["spacing"], direction=meta["direction"])
    c1 = physical_point_xyz(
        (nx - 1, ny - 1, nz - 1), origin=meta["origin"], spacing=meta["spacing"], direction=meta["direction"]
    )
    return {
        "lps_min": [float(min(c0[i], c1[i])) for i in range(3)],
        "lps_max": [float(max(c0[i], c1[i])) for i in range(3)],
        "fov_mm_xyz": [float(meta["size"][i] * meta["spacing"][i]) for i in range(3)],
    }


def _corners(meta: dict[str, Any], shape_zyx: tuple[int, ...]) -> list[dict[str, Any]]:
    nz, ny, nx = shape_zyx
    out = []
    for ix, iy, iz in ((0, 0, 0), (nx - 1, 0, 0), (0, ny - 1, 0), (0, 0, nz - 1), (nx - 1, ny - 1, nz - 1)):
        p = physical_point_xyz(
            (ix, iy, iz), origin=meta["origin"], spacing=meta["spacing"], direction=meta["direction"]
        )
        out.append({"index_xyz": [ix, iy, iz], "lps_mm": [float(p[0]), float(p[1]), float(p[2])]})
    return out


def _mask_centroid_zyx(mask: np.ndarray) -> tuple[float, float, float]:
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return (float("nan"),) * 3
    c = coords.mean(axis=0)
    return float(c[0]), float(c[1]), float(c[2])


def _exploratory_edge_centroid_offset(
    mr_slice: np.ndarray, ct_slice: np.ndarray
) -> dict[str, float]:
    """Exploratory 2D edge-centroid offset in pixels (NOT a registration certificate)."""
    mr_e = _edge(_norm01(mr_slice))
    ct_e = _edge(_norm01(ct_slice))
    def _cent(e: np.ndarray) -> tuple[float, float]:
        ys, xs = np.where(e)
        if len(xs) == 0:
            return float("nan"), float("nan")
        return float(ys.mean()), float(xs.mean())
    my, mx = _cent(mr_e)
    cy, cx = _cent(ct_e)
    return {
        "edge_centroid_dy_px_ct_minus_mr": cy - my,
        "edge_centroid_dx_px_ct_minus_mr": cx - mx,
        "note": "exploratory multimodal edge centroid; not a registration proof",
    }


def _unique(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suf = path.stem, path.suffix
    i = 2
    while True:
        cand = path.with_name(f"{stem}_v{i}{suf}")
        if not cand.exists():
            return cand
        i += 1


def audit_patient(case: dict[str, Any], wl: float, ww: float) -> dict[str, Any]:
    pid = str(case["patient_id"])
    center = str(case["center"])
    mr_path = resolve_data_path(case["mr_path"])
    ct_path = resolve_data_path(case["ct_path"])
    mask_path = resolve_data_path(case["mask_path"])

    mr, mr_m = read_mha(mr_path)
    ct, ct_m = read_mha(ct_path)
    mask, mask_m = read_mha(mask_path)
    mr_a, ct_a, mask_a, ct_meta_a, resampled = load_aligned_case(case)

    origin = tuple(float(x) for x in ct_meta_a["origin"])
    spacing = tuple(float(x) for x in ct_meta_a["spacing"])
    direction = tuple(float(x) for x in ct_meta_a["direction"])
    labeled = slice_indices_physical(mask_a, origin=origin, spacing=spacing, direction=direction)

    same_grid = bool(geometries_match(mr_m, ct_m) and geometries_match(mask_m, ct_m) and mr.shape == ct.shape)

    slice_cmp = []
    for lab, z, meta in labeled:
        mr_sup_same = superior_coordinate_mm(
            z, shape_zyx=tuple(mr.shape), origin=mr_m["origin"], spacing=mr_m["spacing"], direction=mr_m["direction"]
        )
        slice_cmp.append(
            {
                "label": lab,
                "array_z": int(z),
                "lps_superior_mm": float(meta["lps_superior_mm"]),
                "mr_same_index_lps_superior_mm": float(mr_sup_same),
                "same_index_same_physical_plane": abs(mr_sup_same - meta["lps_superior_mm"]) < 1e-4,
                "exploratory_edge_offset": _exploratory_edge_centroid_offset(mr_a[z], apply_ct_window(ct_a[z], wl, ww)),
            }
        )

    # Orthogonal mid-mask indices (shared grid ⇒ same physical plane)
    mz, my, mx = _mask_centroid_zyx(mask_a)
    orth = {
        "mask_centroid_array_zyx": [mz, my, mx],
        "sagittal_x_index": int(np.clip(round(mx), 0, mask_a.shape[2] - 1)),
        "coronal_y_index": int(np.clip(round(my), 0, mask_a.shape[1] - 1)),
    }
    sx = orth["sagittal_x_index"]
    cy = orth["coronal_y_index"]
    # Physical coords at orthogonal cut centers
    nz, ny, nx = mr_a.shape
    sag_phys = physical_point_xyz(
        (sx, ny / 2, nz / 2), origin=origin, spacing=spacing, direction=direction
    )
    cor_phys = physical_point_xyz(
        (nx / 2, cy, nz / 2), origin=origin, spacing=spacing, direction=direction
    )
    orth["sagittal_physical_lps_mm"] = [float(sag_phys[0]), float(sag_phys[1]), float(sag_phys[2])]
    orth["coronal_physical_lps_mm"] = [float(cor_phys[0]), float(cor_phys[1]), float(cor_phys[2])]

    # --- Figures ---
    fig_paths: list[str] = []

    # A. Axial multi-level
    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
    for i, (lab, z, meta) in enumerate(labeled):
        mr_n = _norm01(mr_a[z])
        ct_n = _norm01(apply_ct_window(ct_a[z], wl, ww))
        axes[i, 0].imshow(mr_n, cmap="gray", aspect="equal")
        axes[i, 0].set_title(f"MRI {lab}\nz={z} LPS_S={meta['lps_superior_mm']:.1f}mm", fontsize=8)
        axes[i, 1].imshow(ct_n, cmap="gray", aspect="equal")
        axes[i, 1].set_title(f"CT {lab}\nsame grid z={z}", fontsize=8)
        axes[i, 2].imshow(mr_n, cmap="gray", aspect="equal")
        axes[i, 2].contour((mask_a[z] > 0).astype(float), levels=[0.5], colors="lime", linewidths=0.6)
        axes[i, 2].set_title("MRI + mask", fontsize=8)
        rgb = np.stack([mr_n, mr_n, mr_n], axis=-1)
        me, ce = _edge(mr_n), _edge(ct_n)
        rgb[me, 1] = 1.0
        rgb[me, 0] *= 0.35
        rgb[me, 2] *= 0.35
        rgb[ce, 0] = 1.0
        rgb[ce, 2] = 1.0
        rgb[ce, 1] *= 0.35
        axes[i, 3].imshow(np.clip(rgb, 0, 1), aspect="equal")
        axes[i, 3].set_title("Edges MR=green CT=magenta\n(same physical plane)", fontsize=8)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle(
        f"{pid} center {center} | axial LPS convention | shared physical grid={same_grid} | "
        f"resampled={resampled} | arrays [z,y,x]",
        fontsize=10,
    )
    fig.tight_layout()
    p = _unique(FIG / f"{center}_{pid}_axial_physical_levels.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p))

    # B. Orthogonal
    # Sagittal: image is [z, y] at fixed x; display with superior up => flip vertical for conventional radiology?
    # Keep array orientation with labels rather than flipping by eye: row0 = low z (inferior for identity).
    mr_sag = _norm01(mr_a[:, :, sx])
    ct_sag = _norm01(apply_ct_window(ct_a[:, :, sx], wl, ww))
    mr_cor = _norm01(mr_a[:, cy, :])
    ct_cor = _norm01(apply_ct_window(ct_a[:, cy, :], wl, ww))
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    panels = [
        (0, 0, mr_sag, f"MRI sagittal x={sx}\nLPS≈{orth['sagittal_physical_lps_mm']}"),
        (0, 1, ct_sag, f"CT sagittal x={sx}\n(same index = same physical)"),
        (0, 2, None, "sag_overlay"),
        (0, 3, None, "sag_edges"),
        (1, 0, mr_cor, f"MRI coronal y={cy}\nLPS≈{orth['coronal_physical_lps_mm']}"),
        (1, 1, ct_cor, f"CT coronal y={cy}"),
        (1, 2, None, "cor_overlay"),
        (1, 3, None, "cor_edges"),
    ]
    # Draw
    axes[0, 0].imshow(mr_sag, cmap="gray", aspect="auto", origin="lower")
    axes[0, 0].set_title(panels[0][3], fontsize=8)
    axes[0, 1].imshow(ct_sag, cmap="gray", aspect="auto", origin="lower")
    axes[0, 1].set_title(panels[1][3], fontsize=8)
    axes[0, 2].imshow(mr_sag, cmap="gray", aspect="auto", origin="lower", alpha=0.7)
    axes[0, 2].contour(ct_sag, levels=np.linspace(0.2, 0.9, 4), colors="cyan", linewidths=0.4)
    axes[0, 2].set_title("MRI + CT contours (exploratory)", fontsize=8)
    rgb = np.stack([mr_sag, mr_sag, mr_sag], axis=-1)
    me, ce = _edge(mr_sag), _edge(ct_sag)
    rgb[me, 1] = 1.0
    rgb[me, 0] *= 0.35
    rgb[me, 2] *= 0.35
    rgb[ce, 0] = 1.0
    rgb[ce, 2] = 1.0
    rgb[ce, 1] *= 0.35
    axes[0, 3].imshow(np.clip(rgb, 0, 1), aspect="auto", origin="lower")
    axes[0, 3].set_title("Sag edges MR=green CT=magenta", fontsize=8)

    axes[1, 0].imshow(mr_cor, cmap="gray", aspect="auto", origin="lower")
    axes[1, 0].set_title(panels[4][3], fontsize=8)
    axes[1, 1].imshow(ct_cor, cmap="gray", aspect="auto", origin="lower")
    axes[1, 1].set_title(panels[5][3], fontsize=8)
    axes[1, 2].imshow(mr_cor, cmap="gray", aspect="auto", origin="lower", alpha=0.7)
    axes[1, 2].contour(ct_cor, levels=np.linspace(0.2, 0.9, 4), colors="cyan", linewidths=0.4)
    axes[1, 2].set_title("MRI + CT contours (exploratory)", fontsize=8)
    rgb = np.stack([mr_cor, mr_cor, mr_cor], axis=-1)
    me, ce = _edge(mr_cor), _edge(ct_cor)
    rgb[me, 1] = 1.0
    rgb[me, 0] *= 0.35
    rgb[me, 2] *= 0.35
    rgb[ce, 0] = 1.0
    rgb[ce, 2] = 1.0
    rgb[ce, 1] *= 0.35
    axes[1, 3].imshow(np.clip(rgb, 0, 1), aspect="auto", origin="lower")
    axes[1, 3].set_title("Cor edges MR=green CT=magenta", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(
        f"{pid} center {center} | orthogonal cuts on shared grid | "
        f"origin=lower (array z increases upward in plot) | identity direction ⇒ +z = superior",
        fontsize=10,
    )
    fig.tight_layout()
    p = _unique(FIG / f"{center}_{pid}_orthogonal_sagittal_coronal.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p))

    # C. Focused details for high-priority / secondary
    focus_labels = ["central", "superior"] if pid != "REDACTED_CASE_ID" else ["central"]
    by = {lab: (z, meta) for lab, z, meta in labeled}
    for lab in focus_labels:
        if lab not in by:
            continue
        z, meta = by[lab]
        mr_n = _norm01(mr_a[z])
        ct_n = _norm01(apply_ct_window(ct_a[z], wl, ww))
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
        axes[0].imshow(mr_n, cmap="gray", aspect="equal")
        axes[0].set_title(f"MRI detail {lab} z={z}", fontsize=9)
        axes[1].imshow(ct_n, cmap="gray", aspect="equal")
        axes[1].set_title(f"CT detail {lab} z={z}", fontsize=9)
        rgb = np.stack([mr_n, mr_n, mr_n], axis=-1)
        me, ce = _edge(mr_n), _edge(ct_n)
        rgb[me, 1] = 1.0
        rgb[me, 0] *= 0.35
        rgb[me, 2] *= 0.35
        rgb[ce, 0] = 1.0
        rgb[ce, 2] = 1.0
        rgb[ce, 1] *= 0.35
        axes[2].imshow(np.clip(rgb, 0, 1), aspect="equal")
        axes[2].set_title("Edge overlay (same physical plane)", fontsize=9)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(
            f"{pid} {center} FOCUSED {lab} | LPS_S={meta['lps_superior_mm']:.1f}mm | "
            f"priority={PRIORITY[pid]} | no eye-warping applied",
            fontsize=10,
        )
        fig.tight_layout()
        p = _unique(FIG / f"{center}_{pid}_focused_{lab}_z{z:04d}.png")
        fig.savefig(p, dpi=140, bbox_inches="tight")
        plt.close(fig)
        fig_paths.append(str(p))

    return {
        "patient_id": pid,
        "center": center,
        "priority": PRIORITY[pid],
        "split": "val",
        "mr_path": str(mr_path),
        "ct_path": str(ct_path),
        "mask_path": str(mask_path),
        "mr_shape_zyx": list(mr.shape),
        "ct_shape_zyx": list(ct.shape),
        "mask_shape_zyx": list(mask.shape),
        "mr_size_xyz_sitk": list(mr_m["size"]),
        "ct_size_xyz_sitk": list(ct_m["size"]),
        "mr_spacing_xyz": list(mr_m["spacing"]),
        "ct_spacing_xyz": list(ct_m["spacing"]),
        "mask_spacing_xyz": list(mask_m["spacing"]),
        "mr_origin": list(mr_m["origin"]),
        "ct_origin": list(ct_m["origin"]),
        "mask_origin": list(mask_m["origin"]),
        "mr_direction": list(mr_m["direction"]),
        "ct_direction": list(ct_m["direction"]),
        "mask_direction": list(mask_m["direction"]),
        "geometries_match_mr_ct": geometries_match(mr_m, ct_m),
        "geometries_match_mask_ct": geometries_match(mask_m, ct_m),
        "pipeline_resampled_to_ct": bool(resampled),
        "same_physical_grid": same_grid,
        "origin_delta_mr_minus_ct_mm": [float(mr_m["origin"][i] - ct_m["origin"][i]) for i in range(3)],
        "mr_extent": _extent(mr_m, mr.shape),
        "ct_extent": _extent(ct_m, ct.shape),
        "mr_corners": _corners(mr_m, mr.shape),
        "ct_corners": _corners(ct_m, ct.shape),
        "direction_is_identity": bool(np.allclose(ct_m["direction"], np.eye(3).ravel())),
        "slice_index_vs_physical": slice_cmp,
        "orthogonal": orth,
        "figure_paths": fig_paths,
        "axis_convention": "[z,y,x] SimpleITK GetArrayFromImage; meta (x,y,z)",
        "loader": "load_aligned_case → read_mha; resample only if geometry mismatch",
    }


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/pix2pix_256.yaml")
    split = load_split(cfg["split"]["output"])
    assert_no_overlap(split)
    val, train, test = set(split["val"]), set(split["train"]), set(split["test"])
    for pid in PIDS:
        if pid not in val:
            raise RuntimeError(f"{pid} not in validation")
        if pid in train or pid in test:
            raise RuntimeError(f"{pid} overlaps train/test")

    manifest = pd.read_csv(cfg["paths"]["manifest_csv"])
    wl = float(cfg.get("evaluation", {}).get("ct_window_level", DEFAULT_CT_WINDOW_LEVEL))
    ww = float(cfg.get("evaluation", {}).get("ct_window_width", DEFAULT_CT_WINDOW_WIDTH))

    patients: list[dict[str, Any]] = []
    for pid in PIDS:
        case = manifest.loc[manifest.patient_id == pid].iloc[0].to_dict()
        if str(case["center"]) != "C":
            raise RuntimeError(f"{pid} expected center C, got {case['center']}")
        patients.append(audit_patient(case, wl, ww))

    # Geometry comparison outputs (may already exist from earlier step — overwrite only if same path is intended new content; use unique if needed)
    geo_json = OUT / "physical_geometry_comparison.json"
    geo_csv = OUT / "physical_geometry_comparison.csv"
    # Refresh with full detail from this run
    geo_json.write_text(
        json.dumps({"generated_utc": datetime.now(UTC).isoformat(), "patients": patients}, indent=2, default=str),
        encoding="utf-8",
    )
    flat = []
    for r in patients:
        ovr = []
        for i, _ax in enumerate("LPS"):
            lo = max(r["mr_extent"]["lps_min"][i], r["ct_extent"]["lps_min"][i])
            hi = min(r["mr_extent"]["lps_max"][i], r["ct_extent"]["lps_max"][i])
            ovr.append(float(max(0.0, hi - lo)))
        flat.append(
            {
                "patient_id": r["patient_id"],
                "center": r["center"],
                "priority": r["priority"],
                "split": "val",
                "mr_shape_zyx": r["mr_shape_zyx"],
                "ct_shape_zyx": r["ct_shape_zyx"],
                "mask_shape_zyx": r["mask_shape_zyx"],
                "mr_spacing_xyz": r["mr_spacing_xyz"],
                "ct_spacing_xyz": r["ct_spacing_xyz"],
                "mr_origin": r["mr_origin"],
                "ct_origin": r["ct_origin"],
                "mr_direction": r["mr_direction"],
                "ct_direction": r["ct_direction"],
                "geometries_match_mr_ct": r["geometries_match_mr_ct"],
                "geometries_match_mask_ct": r["geometries_match_mask_ct"],
                "pipeline_resampled_to_ct": r["pipeline_resampled_to_ct"],
                "same_physical_grid": r["same_physical_grid"],
                "origin_delta_x_mm": r["origin_delta_mr_minus_ct_mm"][0],
                "origin_delta_y_mm": r["origin_delta_mr_minus_ct_mm"][1],
                "origin_delta_z_mm": r["origin_delta_mr_minus_ct_mm"][2],
                "overlap_L_mm": ovr[0],
                "overlap_P_mm": ovr[1],
                "overlap_S_mm": ovr[2],
                "direction_is_identity": r["direction_is_identity"],
                "same_index_same_physical_all_levels": all(
                    s["same_index_same_physical_plane"] for s in r["slice_index_vs_physical"]
                ),
                "mr_path": r["mr_path"],
                "ct_path": r["ct_path"],
                "mask_path": r["mask_path"],
            }
        )
    pd.DataFrame(flat).to_csv(geo_csv, index=False)

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "patients": [p["patient_id"] for p in patients],
        "all_same_physical_grid": all(p["same_physical_grid"] for p in patients),
        "any_resampled": any(p["pipeline_resampled_to_ct"] for p in patients),
        "n_figures": sum(len(p["figure_paths"]) for p in patients),
    }
    (OUT / "investigation_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
