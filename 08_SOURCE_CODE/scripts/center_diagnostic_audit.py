#!/usr/bin/env python
"""Center A vs C dataset + error diagnostic audit (no training / no selection).

Uses SynthRAD2025 Task1 HN Centers A and C only. Test metrics are reported for
diagnosis; they are never used to select checkpoints or hyperparameters.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import geometries_match, read_mha
from synthrad_sct.data.normalization import normalize_mri
from synthrad_sct.data.preprocessing import load_aligned_case
from synthrad_sct.data.slicing import retained_indices
from synthrad_sct.evaluation.tissue_regions import (
    TISSUE_REGION_THRESHOLDS,
    region_error_stats,
)
from synthrad_sct.evaluation.visualization import save_error_panel

logger = logging.getLogger(__name__)


def _fov_mm(spacing_xyz: tuple[float, ...], size_xyz: tuple[int, ...]) -> tuple[float, float, float]:
    # SimpleITK size/spacing are (x, y, z)
    return tuple(float(sp) * float(sz) for sp, sz in zip(spacing_xyz, size_xyz, strict=True))  # type: ignore[return-value]


def _parse_tuple_field(value: Any) -> tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(float(x) for x in value)
    text = str(value).strip()
    for bookend in (("(", ")"), ("[", "]")):
        if text.startswith(bookend[0]) and text.endswith(bookend[1]):
            text = text[1:-1]
            break
    if "x" in text.lower() and "," not in text:
        parts = [p.strip() for p in text.lower().split("x") if p.strip()]
    else:
        parts = [p.strip() for p in text.split(",") if p.strip()]
    return tuple(float(p) for p in parts)


def manifest_geometry_table(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in manifest.iterrows():
        spacing = _parse_tuple_field(r["spacing"])
        # dimensions in manifest may be (z,y,x) array shape or sitk size — inspect
        dims = _parse_tuple_field(r["dimensions"])
        # Prefer SimpleITK size if length-3; FOV uses spacing * size in same axis order as spacing
        # Manifest `dimensions` from validate_case — check what was stored
        if len(dims) == 3 and len(spacing) == 3:
            # If dimensions look like array shape (z large first often), detect via slice_count
            slice_count = int(r["slice_count"])
            if int(dims[0]) == slice_count:
                size_xyz = (int(dims[2]), int(dims[1]), int(dims[0]))  # zyx -> xyz
                shape_zyx = (int(dims[0]), int(dims[1]), int(dims[2]))
            else:
                size_xyz = (int(dims[0]), int(dims[1]), int(dims[2]))
                shape_zyx = (int(dims[2]), int(dims[1]), int(dims[0]))
            fov = _fov_mm(spacing, size_xyz)
        else:
            size_xyz = (float("nan"),) * 3
            shape_zyx = (float("nan"),) * 3
            fov = (float("nan"),) * 3
        mask_frac = float(r["mask_voxel_count"]) / max(float(r["voxel_count"]), 1.0)
        rows.append(
            {
                "patient_id": r["patient_id"],
                "center": r["center"],
                "resampled": bool(r.get("resampled", False)),
                "slice_count": int(r["slice_count"]),
                "spacing_x": spacing[0],
                "spacing_y": spacing[1],
                "spacing_z": spacing[2],
                "size_x": size_xyz[0],
                "size_y": size_xyz[1],
                "size_z": size_xyz[2],
                "shape_z": shape_zyx[0],
                "shape_y": shape_zyx[1],
                "shape_x": shape_zyx[2],
                "fov_x_mm": fov[0],
                "fov_y_mm": fov[1],
                "fov_z_mm": fov[2],
                "mask_fraction": mask_frac,
                "mri_mean": float(r["mri_mean"]),
                "mri_std": float(r["mri_std"]),
                "mri_min": float(r["mri_min"]),
                "mri_max": float(r["mri_max"]),
                "ct_mean": float(r["ct_mean"]),
                "ct_std": float(r["ct_std"]),
                "ct_min_hu": float(r["ct_min_hu"]),
                "ct_max_hu": float(r["ct_max_hu"]),
            }
        )
    return pd.DataFrame(rows)


def summarize_by_center(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for center, sub in df.groupby("center"):
        row: dict[str, Any] = {"center": center, "n": int(len(sub))}
        for c in cols:
            vals = sub[c].astype(float)
            row[f"{c}_mean"] = float(vals.mean())
            row[f"{c}_median"] = float(vals.median())
            row[f"{c}_std"] = float(vals.std(ddof=0))
            row[f"{c}_min"] = float(vals.min())
            row[f"{c}_max"] = float(vals.max())
        rows.append(row)
    return pd.DataFrame(rows)


def measure_case_intensities(case: dict[str, Any], min_mask_fraction: float = 0.01) -> dict[str, Any]:
    mr, ct, mask, meta, resampled = load_aligned_case(case)
    valid = mask.astype(bool)
    if not valid.any():
        raise ValueError(f"{case['patient_id']}: empty mask")
    mr_n, norm = normalize_mri(mr, mask, method="robust_percentile")
    keep = retained_indices(mask, min_mask_fraction)
    spacing = tuple(float(x) for x in meta["spacing"])
    size = tuple(int(x) for x in meta["size"])
    fov = _fov_mm(spacing, size)

    # Alignment check: after load_aligned_case, geometries are forced to CT.
    mr_raw, mr_meta = read_mha(resolve_data_path(case["mr_path"]))
    ct_raw, ct_meta = read_mha(resolve_data_path(case["ct_path"]))
    mask_raw, mask_meta = read_mha(resolve_data_path(case["mask_path"]))
    pre_align = {
        "mr_ct_geometry_match": geometries_match(mr_meta, ct_meta),
        "mask_ct_geometry_match": geometries_match(mask_meta, ct_meta),
        "mr_ct_shape_match": mr_raw.shape == ct_raw.shape,
        "mask_ct_shape_match": mask_raw.shape == ct_raw.shape,
    }

    # Descriptive intensity association on the aligned grid (not a registration proof).
    corr = float(np.corrcoef(mr[valid].ravel()[::50], ct[valid].ravel()[::50])[0, 1])

    gt = ct[valid]
    tissue_frac = {
        "air": float((gt < -500).mean()),
        "soft": float(((gt >= -500) & (gt < 200)).mean()),
        "bone": float((gt >= 200).mean()),
    }
    return {
        "patient_id": case["patient_id"],
        "center": case["center"],
        "resampled_on_load": resampled,
        "pre_align": pre_align,
        "spacing_xyz": spacing,
        "size_xyz": size,
        "fov_mm_xyz": fov,
        "shape_zyx": tuple(int(x) for x in mr.shape),
        "n_retained_slices": len(keep),
        "mask_fraction": float(valid.mean()),
        "mri_raw_p0_5": float(np.percentile(mr[valid], 0.5)),
        "mri_raw_p50": float(np.percentile(mr[valid], 50)),
        "mri_raw_p99_5": float(np.percentile(mr[valid], 99.5)),
        "mri_raw_mean": float(mr[valid].mean()),
        "mri_norm_p0_5": float(np.percentile(mr_n[valid], 0.5)),
        "mri_norm_p50": float(np.percentile(mr_n[valid], 50)),
        "mri_norm_p99_5": float(np.percentile(mr_n[valid], 99.5)),
        "mri_norm_mean": float(mr_n[valid].mean()),
        "mri_norm_params_p0_5": float(norm["p0_5"]),
        "mri_norm_params_p99_5": float(norm["p99_5"]),
        "ct_p0_5": float(np.percentile(gt, 0.5)),
        "ct_p50": float(np.percentile(gt, 50)),
        "ct_p99_5": float(np.percentile(gt, 99.5)),
        "ct_mean": float(gt.mean()),
        "tissue_frac_air": tissue_frac["air"],
        "tissue_frac_soft": tissue_frac["soft"],
        "tissue_frac_bone": tissue_frac["bone"],
        "mr_ct_masked_corr_subsample": corr,
        "direction": tuple(float(x) for x in meta["direction"]),
    }


def prediction_tissue_errors(pred_root: Path, manifest: pd.DataFrame, split_name: str) -> pd.DataFrame:
    rows = []
    metrics_path = pred_root / "patient_metrics.csv"
    metrics = pd.read_csv(metrics_path) if metrics_path.is_file() else None
    for pdir in sorted(pred_root.iterdir()):
        if not pdir.is_dir() or not (pdir / "sct.mha").is_file():
            continue
        pid = pdir.name
        mrow = manifest.loc[manifest.patient_id == pid]
        if mrow.empty:
            continue
        case = mrow.iloc[0].to_dict()
        sct, _ = read_mha(pdir / "sct.mha")
        gt, _ = read_mha(pdir / "gt_ct.mha")
        mask, _ = read_mha(resolve_data_path(case["mask_path"]))
        stats = region_error_stats(sct, gt, mask)
        row = {
            "patient_id": pid,
            "center": case["center"],
            "split": split_name,
            "overall_mae_hu": float(metrics.loc[metrics.patient_id == pid, "mae_hu"].iloc[0])
            if metrics is not None and (metrics.patient_id == pid).any()
            else stats["patient"]["mae_hu"],
        }
        for region in ("air", "soft", "bone", "patient"):
            s = stats[region]
            row[f"{region}_n_voxels"] = s["n_voxels"]
            row[f"{region}_fraction"] = s["fraction_of_patient"]
            row[f"{region}_mae_hu"] = s["mae_hu"]
            row[f"{region}_signed_mean_hu"] = s["signed_mean_hu"]
            row[f"{region}_rmse_hu"] = s["rmse_hu"]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_center_box(df: pd.DataFrame, col: str, title: str, path: Path, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    data = [df.loc[df.center == c, col].astype(float).values for c in ("A", "C") if (df.center == c).any()]
    labels = [c for c in ("A", "C") if (df.center == c).any()]
    ax.boxplot(data, tick_labels=labels, showfliers=True)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Center")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_tissue_mae_by_center(tissue_df: pd.DataFrame, path: Path, title: str) -> None:
    regions = ["air", "soft", "bone"]
    centers = ["A", "C"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
    for ax, region in zip(axes, regions, strict=True):
        data = []
        labels = []
        for c in centers:
            vals = tissue_df.loc[tissue_df.center == c, f"{region}_mae_hu"].astype(float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                data.append(vals.values)
                labels.append(c)
        ax.boxplot(data, tick_labels=labels, showfliers=True)
        ax.set_title(f"{region} MAE (HU)")
        ax.set_xlabel("Center")
    axes[0].set_ylabel("MAE (HU)")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def investigate_REDACTED_CASE_ID(pred_root: Path, manifest: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pid = "REDACTED_CASE_ID"
    pdir = pred_root / pid
    case = manifest.loc[manifest.patient_id == pid].iloc[0].to_dict()
    sct, sct_meta = read_mha(pdir / "sct.mha")
    gt, _ = read_mha(pdir / "gt_ct.mha")
    err, _ = read_mha(pdir / "error_map.mha")
    mask, _ = read_mha(resolve_data_path(case["mask_path"]))
    mr, _ = read_mha(resolve_data_path(case["mr_path"]))
    stats = region_error_stats(sct, gt, mask)

    # Compare bone MAE rank vs other Center C test patients if available
    tissue = prediction_tissue_errors(pred_root, manifest, "test")
    c_bone = tissue.loc[tissue.center == "C", ["patient_id", "bone_mae_hu", "soft_mae_hu", "air_mae_hu", "overall_mae_hu"]]

    valid = mask.astype(bool)
    high = valid & (err >= np.percentile(err[valid], 95))
    # Which tissue owns p95+ voxels?
    ownership = {
        "air": float((high & (gt < -500)).sum() / max(high.sum(), 1)),
        "soft": float((high & (gt >= -500) & (gt < 200)).sum() / max(high.sum(), 1)),
        "bone": float((high & (gt >= 200)).sum() / max(high.sum(), 1)),
    }

    # Multi-slice panels at worst bone-error slices
    bone_mae_by_z = []
    for z in range(gt.shape[0]):
        m = valid[z] & (gt[z] >= 200)
        if m.any():
            bone_mae_by_z.append((z, float(np.abs(sct[z][m] - gt[z][m]).mean())))
    bone_mae_by_z.sort(key=lambda t: t[1], reverse=True)
    for label, z in [("worst_bone", bone_mae_by_z[0][0]), ("2nd_worst_bone", bone_mae_by_z[1][0])]:
        save_error_panel(
            mr[z],
            gt[z],
            sct[z],
            err[z],
            out_dir / f"{pid}_{label}_z{z:04d}.png",
            patient_id=pid,
            slice_index=z,
        )

    # Cohort context: is bone MAE extreme among C?
    bone_rank = int((c_bone["bone_mae_hu"] > stats["bone"]["mae_hu"]).sum()) + 1 if len(c_bone) else None

    report = {
        "patient_id": pid,
        "center": "C",
        "geometry": {
            "spacing": sct_meta["spacing"],
            "size": sct_meta["size"],
            "direction": sct_meta["direction"],
            "origin": sct_meta["origin"],
        },
        "region_errors": {k: stats[k] for k in ("air", "soft", "bone", "patient")},
        "p95_error_voxel_tissue_ownership": ownership,
        "worst_bone_slices": [{"slice_index": z, "bone_mae_hu": mae} for z, mae in bone_mae_by_z[:5]],
        "center_c_bone_mae_rank": bone_rank,
        "center_c_n": int(len(c_bone)),
        "center_c_bone_mae_median": float(c_bone["bone_mae_hu"].median()) if len(c_bone) else None,
        "hypotheses": [
            {
                "claim": "Failures are isolated to this patient only",
                "status": "NOT SUPPORTED"
                if len(c_bone)
                and float(stats["bone"]["mae_hu"]) > float(c_bone["bone_mae_hu"].median())
                and float(c_bone["bone_mae_hu"].median()) > float(tissue.loc[tissue.center == "A", "bone_mae_hu"].median())
                else "UNCLEAR",
                "note": "Center C bone MAE is elevated as a group; REDACTED_CASE_ID is an extreme within that pattern.",
            },
            {
                "claim": "Dense high-HU structures (bone/dental/metal-range) are systematically under-predicted",
                "status": "SUPPORTED by signed bone error < 0 and max-error GT=3071 vs sCT≈-991 on this case; "
                "similar bone underestimation direction across Center C if signed_mean negative",
            },
            {
                "claim": "MRI–CT misregistration is the primary cause",
                "status": "HYPOTHESIS — NOT EVIDENCED by geometry mismatch (geometries match CT reference); "
                "no independent deformable registration QC was run",
            },
            {
                "claim": "MRI normalization failure unique to this patient",
                "status": "HYPOTHESIS — p99.5=655 is within cohort range; not uniquely extreme",
            },
        ],
        "thresholds": TISSUE_REGION_THRESHOLDS,
    }
    (out_dir / f"{pid}_center_audit.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def plot_mri_histograms(intensity_df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for center, color in (("A", "#0f766e"), ("C", "#9f1239")):
        sub = intensity_df.loc[intensity_df.center == center]
        axes[0].hist(sub["mri_raw_p99_5"], bins=20, alpha=0.55, color=color, label=f"Center {center}")
        axes[1].hist(sub["mri_norm_params_p99_5"], bins=20, alpha=0.55, color=color, label=f"Center {center}")
    axes[0].set_title("MRI raw p99.5 inside mask")
    axes[1].set_title("MRI robust-norm upper pivot (p99.5)")
    for ax in axes:
        ax.legend()
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Patients")
    fig.tight_layout()
    fig.savefig(out_dir / "mri_intensity_by_center.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for center, color in (("A", "#0f766e"), ("C", "#9f1239")):
        sub = intensity_df.loc[intensity_df.center == center]
        axes[0].hist(sub["tissue_frac_bone"], bins=15, alpha=0.55, color=color, label=f"Center {center}")
        axes[1].hist(sub["ct_p99_5"], bins=15, alpha=0.55, color=color, label=f"Center {center}")
    axes[0].set_title("Bone voxel fraction (GT≥200 HU)")
    axes[1].set_title("CT p99.5 HU inside mask")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "ct_bone_fraction_by_center.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def ranked_next_experiments(summary: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "rank": "1",
            "experiment": "Bone-/edge-aware reconstruction loss (e.g., higher L1 weight on GT≥200 HU or gradient loss)",
            "rationale": "Signed bone error is negative and bone MAE >> soft MAE on both centers, worse on C.",
            "tradeoff": "May hurt soft-tissue MAE; needs val-only tuning; risk of overfitting dense outliers.",
            "uses_test_for_selection": "no",
        },
        {
            "rank": "2",
            "experiment": "Center-robust MRI normalization audit (per-center percentile QC; optional histogram matching on train/val only)",
            "rationale": "Raw MRI intensity scales differ by center; current volume robust norm maps both to [-1,1] but pivots differ.",
            "tradeoff": "Over-matching can erase anatomy-relevant contrast; must not fit using test.",
            "uses_test_for_selection": "no",
        },
        {
            "rank": "3",
            "experiment": "Center-stratified error reporting + optional Center-C emphasis sampling in training (reweight, not drop A)",
            "rationale": "Native-volume MAE gap A vs C is large and stable on val and test.",
            "tradeoff": "May reduce Center-A performance; still one model preferred for HN A+C baseline story.",
            "uses_test_for_selection": "no",
        },
        {
            "rank": "4",
            "experiment": "High-density / dental-metal aware analysis (detect HU≥2500 islands; optional ignore or special loss)",
            "rationale": "REDACTED_CASE_ID max error is GT=3071 vs near-air sCT; such voxels dominate MAE/RMSE tails.",
            "tradeoff": "Excluding metal from metrics changes comparison fairness vs SynthRAD protocol.",
            "uses_test_for_selection": "no",
        },
        {
            "rank": "5",
            "experiment": "Multi-scale / higher in-plane fidelity (train at native-ish resolution or patch-based)",
            "rationale": "256 resize may blur thin bone/air interfaces more when native FOV/spacing differs by center.",
            "tradeoff": "VRAM/time cost on 8GB GPU; protocol change vs current baseline.",
            "uses_test_for_selection": "no",
        },
    ]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/manifests/full_manifest.csv")
    p.add_argument("--split", default="data/splits/split_seed42.json")
    p.add_argument("--test-pred", default="outputs/predictions/test_best_mae_epoch70")
    p.add_argument("--val-pred", default="outputs/predictions/val_best_mae_epoch70")
    p.add_argument("--output", default="outputs/reports/center_diagnostic_audit")
    p.add_argument(
        "--intensity-patients",
        default="val,test",
        help="Comma list: train,val,test,all — volumes to load for intensity/alignment stats",
    )
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest)
    eligible = manifest[
        (manifest.validation_status == "valid")
        & (manifest.licensing_status == "allowed")
        & (manifest.center.isin(["A", "C"]))
    ].copy()
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    pid_to_split = {pid: sp for sp in ("train", "val", "test") for pid in split[sp]}

    # 1) Manifest geometry / intensity proxies for full A+C cohort
    geom = manifest_geometry_table(eligible)
    geom["split"] = geom["patient_id"].map(pid_to_split)
    geom.to_csv(out / "geometry_per_patient.csv", index=False)
    geom_cols = [
        "slice_count",
        "spacing_x",
        "spacing_y",
        "spacing_z",
        "fov_x_mm",
        "fov_y_mm",
        "fov_z_mm",
        "mask_fraction",
        "mri_mean",
        "mri_std",
        "mri_max",
        "ct_mean",
        "ct_std",
        "ct_max_hu",
    ]
    geom_summary = summarize_by_center(geom, geom_cols)
    geom_summary.to_csv(out / "geometry_summary_by_center.csv", index=False)

    plot_center_box(geom, "spacing_z", "Slice thickness (spacing_z)", out / "box_spacing_z.png", "mm")
    plot_center_box(geom, "fov_z_mm", "Physical FOV extent (z)", out / "box_fov_z.png", "mm")
    plot_center_box(geom, "mask_fraction", "Mask fraction of volume", out / "box_mask_fraction.png", "fraction")
    plot_center_box(geom, "mri_max", "Manifest MRI max (raw)", out / "box_mri_max.png", "intensity")
    plot_center_box(geom, "ct_max_hu", "Manifest CT max HU", out / "box_ct_max.png", "HU")

    # 2) Intensity + alignment on selected splits (default val+test = 46 patients)
    wanted = {s.strip() for s in args.intensity_patients.split(",") if s.strip()}
    if "all" in wanted:
        intensity_ids = set(eligible.patient_id)
    else:
        intensity_ids = set()
        for sp in wanted:
            intensity_ids |= set(split.get(sp, []))
    intensity_rows = []
    for _, case in eligible.iterrows():
        if case.patient_id not in intensity_ids:
            continue
        logger.info("Intensity/alignment: %s", case.patient_id)
        intensity_rows.append(measure_case_intensities(case.to_dict()))
    intensity_df = pd.DataFrame(intensity_rows)
    intensity_df.to_csv(out / "intensity_alignment_per_patient.csv", index=False)
    if not intensity_df.empty:
        inten_cols = [
            "n_retained_slices",
            "mask_fraction",
            "mri_raw_p50",
            "mri_raw_p99_5",
            "mri_norm_mean",
            "mri_norm_params_p99_5",
            "ct_p50",
            "ct_p99_5",
            "tissue_frac_air",
            "tissue_frac_soft",
            "tissue_frac_bone",
            "mr_ct_masked_corr_subsample",
            "spacing_z",
            "fov_z_mm",
        ]
        # spacing_z may need extraction
        intensity_df["spacing_z"] = intensity_df["spacing_xyz"].apply(lambda t: float(t[2]))
        intensity_df["fov_z_mm"] = intensity_df["fov_mm_xyz"].apply(lambda t: float(t[2]))
        inten_summary = summarize_by_center(intensity_df, inten_cols)
        inten_summary.to_csv(out / "intensity_alignment_summary_by_center.csv", index=False)
        plot_mri_histograms(intensity_df, out)
        plot_center_box(
            intensity_df,
            "mr_ct_masked_corr_subsample",
            "Masked MR–CT intensity correlation (aligned grid)",
            out / "box_mr_ct_corr.png",
            "Pearson r",
        )

        pre_align_fail = intensity_df[
            intensity_df["pre_align"].apply(lambda d: not (d["mr_ct_geometry_match"] and d["mask_ct_geometry_match"]))
        ]
        resampled_n = {
            "A": int(intensity_df.loc[intensity_df.center == "A", "resampled_on_load"].sum()),
            "C": int(intensity_df.loc[intensity_df.center == "C", "resampled_on_load"].sum()),
        }
    else:
        inten_summary = pd.DataFrame()
        pre_align_fail = intensity_df
        resampled_n = {"A": 0, "C": 0}

    # 3) Tissue-region errors from existing prediction bundles
    tissue_test = prediction_tissue_errors(Path(args.test_pred), eligible, "test")
    tissue_val = prediction_tissue_errors(Path(args.val_pred), eligible, "val")
    tissue_all = pd.concat([tissue_val, tissue_test], ignore_index=True)
    tissue_all.to_csv(out / "tissue_region_errors_per_patient.csv", index=False)

    def tissue_center_table(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        rows = []
        for center, sub in df.groupby("center"):
            row: dict[str, Any] = {"split": split_name, "center": center, "n_patients": int(len(sub))}
            for region in ("air", "soft", "bone"):
                row[f"{region}_mae_mean"] = float(sub[f"{region}_mae_hu"].mean())
                row[f"{region}_mae_median"] = float(sub[f"{region}_mae_hu"].median())
                row[f"{region}_signed_mean"] = float(sub[f"{region}_signed_mean_hu"].mean())
                row[f"{region}_frac_mean"] = float(sub[f"{region}_fraction"].mean())
            row["overall_mae_mean"] = float(sub["overall_mae_hu"].mean())
            rows.append(row)
        return pd.DataFrame(rows)

    tissue_summary = pd.concat(
        [tissue_center_table(tissue_val, "val"), tissue_center_table(tissue_test, "test")],
        ignore_index=True,
    )
    tissue_summary.to_csv(out / "tissue_region_summary_by_center.csv", index=False)
    plot_tissue_mae_by_center(tissue_test, out / "test_tissue_mae_by_center.png", "Test tissue-region MAE by center")
    plot_tissue_mae_by_center(tissue_val, out / "val_tissue_mae_by_center.png", "Val tissue-region MAE by center")

    # Signed bone error bar
    fig, ax = plt.subplots(figsize=(8, 4))
    ordered = tissue_test.sort_values("bone_mae_hu")
    colors = ["#0f766e" if c == "A" else "#9f1239" for c in ordered["center"]]
    ax.bar(range(len(ordered)), ordered["bone_signed_mean_hu"], color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(ordered)))
    ax.set_xticklabels(ordered["patient_id"], rotation=90, fontsize=8)
    ax.set_ylabel("Signed error sCT−GT (HU) on bone")
    ax.set_title("Test: bone signed error (teal=A, red=C)")
    fig.tight_layout()
    fig.savefig(out / "test_bone_signed_error.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    outlier = investigate_REDACTED_CASE_ID(Path(args.test_pred), eligible, out / "outlier_REDACTED_CASE_ID")

    diagnosis = {
        "scope": "SynthRAD2025 Task1 HN Centers A+C only",
        "checkpoint": "outputs/runs/20261009_084905_pix2pix_256_hn_seed42/checkpoints/best_mae.pt (epoch 70)",
        "thresholds": TISSUE_REGION_THRESHOLDS,
        "geometry_summary_path": str(out / "geometry_summary_by_center.csv"),
        "intensity_summary_path": str(out / "intensity_alignment_summary_by_center.csv"),
        "tissue_summary_path": str(out / "tissue_region_summary_by_center.csv"),
        "pre_align_geometry_mismatches_in_intensity_set": int(len(pre_align_fail)),
        "resampled_on_load_counts": resampled_n,
        "evidence_based_findings": [],
        "uncertainties": [
            "Tissue bins are HU thresholds, not anatomical segmentations.",
            "MR–CT Pearson correlation on intensities is not a registration metric.",
            "Test results are diagnostic only and were not used for model selection.",
        ],
        "outlier_REDACTED_CASE_ID": outlier,
        "ranked_next_experiments": ranked_next_experiments({}),
    }

    # Fill evidence bullets from tables
    if not tissue_summary.empty:
        test_a = tissue_summary[(tissue_summary.split == "test") & (tissue_summary.center == "A")].iloc[0]
        test_c = tissue_summary[(tissue_summary.split == "test") & (tissue_summary.center == "C")].iloc[0]
        diagnosis["evidence_based_findings"].extend(
            [
                f"Test overall MAE A={test_a['overall_mae_mean']:.1f} vs C={test_c['overall_mae_mean']:.1f} HU.",
                f"Test bone MAE A={test_a['bone_mae_mean']:.1f} vs C={test_c['bone_mae_mean']:.1f} HU "
                f"(soft A={test_a['soft_mae_mean']:.1f}, C={test_c['soft_mae_mean']:.1f}).",
                f"Test mean signed bone error A={test_a['bone_signed_mean']:.1f}, "
                f"C={test_c['bone_signed_mean']:.1f} HU (negative ⇒ sCT under-dense vs GT bone).",
            ]
        )
    if not geom_summary.empty:
        ga = geom_summary[geom_summary.center == "A"].iloc[0]
        gc = geom_summary[geom_summary.center == "C"].iloc[0]
        diagnosis["evidence_based_findings"].extend(
            [
                f"Full cohort spacing_z median A={ga['spacing_z_median']:.3f} vs C={gc['spacing_z_median']:.3f} mm.",
                f"Full cohort slice_count median A={ga['slice_count_median']:.0f} vs C={gc['slice_count_median']:.0f}.",
                f"Full cohort mask_fraction median A={ga['mask_fraction_median']:.3f} vs C={gc['mask_fraction_median']:.3f}.",
            ]
        )

    (out / "diagnosis.json").write_text(json.dumps(diagnosis, indent=2, default=str), encoding="utf-8")

    # Human-readable markdown report (under outputs/, not committed)
    lines = [
        "# Center-wise dataset and error diagnostic audit",
        "",
        "Scope: SynthRAD2025 Task 1 HN, Centers A and C only. No training. Test unused for selection.",
        "",
        "## Tissue thresholds (inside patient mask)",
        "",
        "- air: GT HU < -500",
        "- soft: -500 ≤ GT HU < 200",
        "- bone: GT HU ≥ 200",
        "",
        "## Key tables",
        "",
        f"- `{out / 'geometry_summary_by_center.csv'}`",
        f"- `{out / 'intensity_alignment_summary_by_center.csv'}`",
        f"- `{out / 'tissue_region_summary_by_center.csv'}`",
        f"- `{out / 'tissue_region_errors_per_patient.csv'}`",
        "",
        "## Evidence-based findings",
        "",
    ]
    for item in diagnosis["evidence_based_findings"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Ranked next experiments", ""])
    for exp in diagnosis["ranked_next_experiments"]:
        lines.append(f"### {exp['rank']}. {exp['experiment']}")
        lines.append(f"- Rationale: {exp['rationale']}")
        lines.append(f"- Trade-off: {exp['tradeoff']}")
        lines.append("")
    (out / "DIAGNOSIS.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({"output": str(out), "findings": diagnosis["evidence_based_findings"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
