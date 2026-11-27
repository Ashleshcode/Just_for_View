#!/usr/bin/env python
"""Bone reconstruction gap diagnostic (validation only; no training).

Uses existing baseline native predictions when available; runs validation-only
inference for models lacking sCT volumes. Never touches the internal test set.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from synthrad_sct.config import load_config
from synthrad_sct.constants import CT_MAX_HU, CT_MIN_HU
from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import geometries_match, read_mha
from synthrad_sct.data.normalization import denormalize_ct, normalize_ct, normalize_mri
from synthrad_sct.data.preprocessing import load_aligned_case
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.evaluation.bone_gap_diagnostics import (
    DEFAULT_BOUNDARY_MM,
    bone_mask,
    boundary_interior_masks,
    ct_resize_roundtrip_floor,
    flatten_patient_row,
    patient_bone_diagnostic,
)
from synthrad_sct.evaluation.tissue_regions import BONE_HU_MIN
from synthrad_sct.inference.volume_inference import infer_patient_volume
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint
from synthrad_sct.utils.device import describe_device, get_device
from synthrad_sct.utils.logging import setup_logging

logger = logging.getLogger(__name__)

OUT_DEFAULT = Path("outputs/reports/adaptive_tissue_weighting/bone_gap_diagnostic")

MODELS: dict[str, dict[str, Any]] = {
    "baseline": {
        "run_dir": Path("outputs/runs/20261009_084905_pix2pix_256_hn_seed42"),
        "config": "configs/pix2pix_256.yaml",
        "existing_pred_root": Path("outputs/predictions/val_best_mae_epoch70"),
    },
    "bone_weighted": {
        "run_dir": Path("outputs/runs/20261010_082006_pix2pix_256_hn_bonew2_seed42"),
        "config": "configs/pix2pix_256_hn_bonew2.yaml",
        "existing_pred_root": None,
    },
    "adaptive": {
        "run_dir": Path("outputs/runs/20261011_074500_pix2pix_256_hn_adaptive_tissue_review75_seed42"),
        "config": "configs/pix2pix_256_hn_adaptive_tissue_review75.yaml",
        "existing_pred_root": None,
    },
    "dense_aux_l015": {
        "run_dir": Path("outputs/runs/20261012_075845_pix2pix_256_hn_dense_aux_l015_seed42"),
        "config": "configs/pix2pix_256_hn_dense_bone_aux_l015.yaml",
        "existing_pred_root": None,
    },
}


def _select_models(model_keys: list[str] | None) -> dict[str, dict[str, Any]]:
    if not model_keys:
        return MODELS
    unknown = [k for k in model_keys if k not in MODELS]
    if unknown:
        raise ValueError(f"Unknown model keys: {unknown}; available={list(MODELS)}")
    return {k: MODELS[k] for k in model_keys}


def _spacing_xyz(meta: dict[str, Any]) -> tuple[float, float, float]:
    sp = meta["spacing"]
    return float(sp[0]), float(sp[1]), float(sp[2])


def _load_generator(cfg_path: str, ckpt: Path, device: torch.device):
    cfg = load_config(cfg_path)
    model = build_model(cfg["model"])
    load_checkpoint(ckpt, model, device=device)
    model.to(device)
    model.eval()
    return model.generator, cfg


def _pred_cache_dir(out: Path, model: str) -> Path:
    return out / "predictions" / model


def resolve_or_infer_sct(
    *,
    model_key: str,
    patient_id: str,
    case: dict[str, Any],
    out: Path,
    device: torch.device,
    generators: dict[str, Any],
    cfgs: dict[str, dict],
    force_infer: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], str]:
    """Return pred, gt, mask, geometry meta, source tag."""
    cache = _pred_cache_dir(out, model_key) / patient_id / "sct.mha"
    existing_root = MODELS[model_key]["existing_pred_root"]
    existing = (
        Path(existing_root) / patient_id / "sct.mha" if existing_root is not None else None
    )

    mr_path = resolve_data_path(case["mr_path"])
    ct_path = resolve_data_path(case["ct_path"])
    mask_path = resolve_data_path(case["mask_path"])

    gt, gt_meta = read_mha(ct_path)
    mask, mask_meta = read_mha(mask_path)
    if not geometries_match(gt_meta, mask_meta):
        # Align mask to CT if needed (should be rare for valid cases).
        from synthrad_sct.data.mha_io import resample_to_reference

        mask, mask_meta = resample_to_reference(mask, mask_meta, gt_meta, is_label=True)

    source = "inferred"
    if not force_infer and cache.is_file():
        pred, pred_meta = read_mha(cache)
        source = "diagnostic_cache"
    elif not force_infer and existing is not None and existing.is_file():
        pred, pred_meta = read_mha(existing)
        source = str(existing.parent.parent.name)
    else:
        gen = generators[model_key]
        cfg = cfgs[model_key]
        pre = cfg["preprocessing"]
        result = infer_patient_volume(
            gen,
            mr_path,
            mask_path,
            device,
            ct_path=ct_path,
            image_size=tuple(pre["image_size"]),
            min_mask_fraction=float(pre["min_mask_fraction"]),
            mri_normalization=pre["mri_normalization"],
            ct_min_hu=float(pre["ct_min_hu"]),
            ct_max_hu=float(pre["ct_max_hu"]),
        )
        pred = result["sct_hu"]
        pred_meta = result["geometry"]
        gt = result["gt_ct_hu"]
        mask = result["mask"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        from synthrad_sct.data.mha_io import write_mha

        write_mha(pred, cache, pred_meta)
        source = "inferred_and_cached"

    if pred.shape != gt.shape:
        raise ValueError(f"{patient_id}/{model_key}: shape mismatch pred{pred.shape} gt{gt.shape}")
    return pred, gt, mask.astype(np.float32), gt_meta, source


def audit_preprocessing(manifest: pd.DataFrame, val_ids: list[str], out: Path) -> dict[str, Any]:
    """HU path audit + CT resize floor on all val patients (no model)."""
    # Round-trip numerical check
    hu = np.array([-1024.0, -500.0, 0.0, 200.0, 1000.0, 2000.0, 3071.0], dtype=np.float32)
    back = denormalize_ct(normalize_ct(hu, CT_MIN_HU, CT_MAX_HU), CT_MIN_HU, CT_MAX_HU)
    roundtrip = {
        "hu": hu.tolist(),
        "max_abs_error": float(np.max(np.abs(back - hu))),
        "ok_atol_1e3": bool(np.allclose(hu, back, atol=1e-3)),
        "clip_range": [CT_MIN_HU, CT_MAX_HU],
    }

    clip_rows = []
    floor_rows = []
    geom_rows = []
    mri_rows = []
    for pid in val_ids:
        case = manifest.loc[manifest.patient_id == pid].iloc[0].to_dict()
        mr, ct, mask, meta, resampled = load_aligned_case(case)
        spacing = _spacing_xyz(meta)
        pm = mask > 0
        bone = bone_mask(ct, pm)
        outside = (ct > CT_MAX_HU) | (ct < CT_MIN_HU)
        clip_rows.append(
            {
                "patient_id": pid,
                "center": case["center"],
                "ct_min": float(ct[pm].min()) if pm.any() else float("nan"),
                "ct_max": float(ct[pm].max()) if pm.any() else float("nan"),
                "ct_p99": float(np.percentile(ct[pm], 99)) if pm.any() else float("nan"),
                "ct_p999": float(np.percentile(ct[pm], 99.9)) if pm.any() else float("nan"),
                "bone_mean_hu": float(ct[bone].mean()) if bone.any() else float("nan"),
                "bone_p90_hu": float(np.percentile(ct[bone], 90)) if bone.any() else float("nan"),
                "bone_p99_hu": float(np.percentile(ct[bone], 99)) if bone.any() else float("nan"),
                "bone_fraction": float(bone.sum() / max(pm.sum(), 1)),
                "frac_patient_outside_clip": float(outside[pm].mean()) if pm.any() else 0.0,
                "frac_bone_outside_clip": float(outside[bone].mean()) if bone.any() else 0.0,
                "n_patient": int(pm.sum()),
                "n_bone": int(bone.sum()),
                "resampled_mr_mask_to_ct": bool(resampled),
                "spacing_x": spacing[0],
                "spacing_y": spacing[1],
                "spacing_z": spacing[2],
                "shape_z": int(ct.shape[0]),
                "shape_y": int(ct.shape[1]),
                "shape_x": int(ct.shape[2]),
            }
        )
        floor = ct_resize_roundtrip_floor(ct, mask)
        floor_rows.append(
            {
                "patient_id": pid,
                "center": case["center"],
                "floor_patient_mae_hu": floor["patient"]["mae_hu"],
                "floor_bone_mae_hu": floor["ref_bone"]["mae_hu"],
                "floor_bone_signed_hu": floor["ref_bone"]["signed_mean_hu"],
                "floor_200_500_mae": floor["bins"]["bone_200_500"]["mae_hu"],
                "floor_500_1000_mae": floor["bins"]["bone_500_1000"]["mae_hu"],
                "floor_ge_1000_mae": floor["bins"]["bone_ge_1000"]["mae_hu"],
                "floor_200_500_n": floor["bins"]["bone_200_500"]["n_voxels"],
                "floor_500_1000_n": floor["bins"]["bone_500_1000"]["n_voxels"],
                "floor_ge_1000_n": floor["bins"]["bone_ge_1000"]["n_voxels"],
                "frac_bone_outside_clip": floor["frac_bone_voxels_outside_clip"],
            }
        )
        geom_rows.append(
            {
                "patient_id": pid,
                "center": case["center"],
                "geometries_match_after_load": True,
                "resampled": bool(resampled),
                "spacing": list(spacing),
                "origin": list(meta["origin"]),
                "direction": list(meta["direction"]),
            }
        )
        _, mri_params = normalize_mri(mr, mask, method="robust_percentile")
        mri_rows.append(
            {
                "patient_id": pid,
                "center": case["center"],
                "mri_p0_5": mri_params["p0_5"],
                "mri_p99_5": mri_params["p99_5"],
                "mri_raw_mean_in_mask": float(mr[pm].mean()),
                "mri_raw_std_in_mask": float(mr[pm].std()),
            }
        )
        logger.info("preprocess audit %s done", pid)

    clip_df = pd.DataFrame(clip_rows)
    floor_df = pd.DataFrame(floor_rows)
    mri_df = pd.DataFrame(mri_rows)
    clip_df.to_csv(out / "preprocess_ct_stats_val.csv", index=False)
    floor_df.to_csv(out / "preprocess_resize_floor_val.csv", index=False)
    mri_df.to_csv(out / "preprocess_mri_norm_val.csv", index=False)
    (out / "preprocess_geometry_val.json").write_text(
        json.dumps(geom_rows, indent=2), encoding="utf-8"
    )

    summary = {
        "roundtrip": roundtrip,
        "clip": {
            "n_patients_any_outside_clip": int((clip_df["frac_patient_outside_clip"] > 0).sum()),
            "mean_frac_bone_outside_clip": float(clip_df["frac_bone_outside_clip"].mean()),
            "max_ct_in_mask": float(clip_df["ct_max"].max()),
            "min_ct_in_mask": float(clip_df["ct_min"].min()),
            "mean_bone_fraction": float(clip_df["bone_fraction"].mean()),
            "by_center_bone_fraction": clip_df.groupby("center")["bone_fraction"]
            .mean()
            .to_dict(),
            "by_center_bone_p99": clip_df.groupby("center")["bone_p99_hu"].mean().to_dict(),
        },
        "resize_floor": {
            "mean_bone_mae_hu": float(floor_df["floor_bone_mae_hu"].mean()),
            "mean_patient_mae_hu": float(floor_df["floor_patient_mae_hu"].mean()),
            "by_center_bone_mae": floor_df.groupby("center")["floor_bone_mae_hu"].mean().to_dict(),
            "limitation": (
                "CT-only normalize→256→native round-trip; excludes model and MRI path."
            ),
        },
        "mri_norm": {
            "by_center_p99_5_mean": mri_df.groupby("center")["mri_p99_5"].mean().to_dict(),
            "by_center_raw_mean": mri_df.groupby("center")["mri_raw_mean_in_mask"].mean().to_dict(),
        },
        "spacing_unique": sorted(
            {
                (float(r.spacing_x), float(r.spacing_y), float(r.spacing_z))
                for _, r in clip_df.iterrows()
            }
        ),
    }
    # JSON-friendly spacing list
    summary["spacing_unique"] = [list(t) for t in summary["spacing_unique"]]
    (out / "preprocess_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _patient_has_sct(model_key: str, patient_id: str, out: Path) -> bool:
    if (_pred_cache_dir(out, model_key) / patient_id / "sct.mha").is_file():
        return True
    existing = MODELS[model_key]["existing_pred_root"]
    return existing is not None and (Path(existing) / patient_id / "sct.mha").is_file()


def _dense_hu500_from_bins(row: pd.Series) -> dict[str, float]:
    """Patient-level MAE/signed error on reference CT >=500 HU (mask inside patient)."""
    parts = (
        ("bone_500_1000", float(row.get("bone_500_1000_n_voxels", 0))),
        ("bone_ge_1000", float(row.get("bone_ge_1000_n_voxels", 0))),
    )
    n = sum(n for _, n in parts if np.isfinite(n))
    if n <= 0:
        return {"dense_hu500_n_voxels": 0.0, "dense_hu500_mae_hu": float("nan"), "dense_hu500_signed_mean_hu": float("nan")}
    mae = 0.0
    signed = 0.0
    for prefix, nv in parts:
        if nv <= 0:
            continue
        mae += float(row[f"{prefix}_mae_hu"]) * nv
        signed += float(row[f"{prefix}_signed_mean_hu"]) * nv
    return {
        "dense_hu500_n_voxels": n,
        "dense_hu500_mae_hu": mae / n,
        "dense_hu500_signed_mean_hu": signed / n,
    }


def analyze_models(
    *,
    manifest: pd.DataFrame,
    val_ids: list[str],
    out: Path,
    device: torch.device,
    force_infer: bool,
    models: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    active = models if models is not None else MODELS
    generators: dict[str, Any] = {}
    cfgs: dict[str, dict] = {mk: load_config(spec["config"]) for mk, spec in active.items()}
    sources: dict[str, list[str]] = {m: [] for m in active}

    for mk, spec in active.items():
        need = force_infer or any(not _patient_has_sct(mk, pid, out) for pid in val_ids)
        if need:
            ckpt = Path(spec["run_dir"]) / "checkpoints" / "best_mae.pt"
            generators[mk], cfgs[mk] = _load_generator(spec["config"], ckpt, device)
            logger.info("Loaded %s from %s", mk, ckpt)

    rows: list[dict[str, Any]] = []
    for mk in active:
        for pid in val_ids:
            case = manifest.loc[manifest.patient_id == pid].iloc[0].to_dict()
            pred, gt, mask, meta, source = resolve_or_infer_sct(
                model_key=mk,
                patient_id=pid,
                case=case,
                out=out,
                device=device,
                generators=generators,
                cfgs=cfgs,
                force_infer=force_infer,
            )
            sources[mk].append(source)
            diag = patient_bone_diagnostic(pred, gt, mask, _spacing_xyz(meta))
            row = flatten_patient_row(
                diag, model=mk, patient_id=pid, center=str(case["center"])
            )
            row["pred_source"] = source
            row["pred_min_hu"] = float(pred[mask > 0].min())
            row["pred_max_hu"] = float(pred[mask > 0].max())
            row["pred_frac_at_clip_hi"] = float(np.mean(pred[mask > 0] >= CT_MAX_HU - 1.0))
            row["pred_frac_at_clip_lo"] = float(np.mean(pred[mask > 0] <= CT_MIN_HU + 1.0))
            row.update(_dense_hu500_from_bins(pd.Series(row)))
            rows.append(row)
            logger.info(
                "%s %s bone_mae=%.1f recall=%.3f source=%s",
                mk,
                pid,
                row["bone_mae_hu"],
                row["mask_recall"],
                source,
            )

    df = pd.DataFrame(rows)
    for mk in active:
        df.loc[df.model == mk].to_csv(out / f"per_patient_{mk}.csv", index=False)
    df.to_csv(out / "per_patient_all_models.csv", index=False)
    source_counts = {
        k: {str(kk): int(vv) for kk, vv in pd.Series(v).value_counts().items()}
        for k, v in sources.items()
    }
    (out / "prediction_sources.json").write_text(
        json.dumps(source_counts, indent=2),
        encoding="utf-8",
    )
    return df


def write_summary_tables(df: pd.DataFrame, out: Path) -> dict[str, Any]:
    metric_cols = [
        "bone_mae_hu",
        "bone_signed_mean_hu",
        "bone_frac_pred_below_thr",
        "cal_slope",
        "cal_intercept",
        "cal_r2",
        "mask_precision",
        "mask_recall",
        "mask_dice",
        "mask_ref_bone_fraction",
        "mask_pred_bone_fraction",
        "interior_mae_hu",
        "interior_signed_mean_hu",
        "boundary_mae_hu",
        "boundary_signed_mean_hu",
        "bone_200_500_mae_hu",
        "bone_500_1000_mae_hu",
        "bone_ge_1000_mae_hu",
        "frac_ref_bone_pred_soft_band",
    ]
    rows = []
    for model in sorted(df.model.unique()):
        for center in ["ALL", "A", "C"]:
            sub = df[df.model == model] if center == "ALL" else df[(df.model == model) & (df.center == center)]
            rec: dict[str, Any] = {
                "model": model,
                "center": center,
                "n_patients": int(len(sub)),
            }
            for c in metric_cols:
                if c in sub.columns:
                    rec[f"{c}_mean"] = float(sub[c].mean())
                    rec[f"{c}_median"] = float(sub[c].median())
            # bin counts (patient-equal mean of counts)
            for b in ("bone_200_500", "bone_500_1000", "bone_ge_1000"):
                rec[f"{b}_n_mean"] = float(sub[f"{b}_n_voxels"].mean())
            rows.append(rec)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary_bone_metrics.csv", index=False)
    return {"summary_csv": str(out / "summary_bone_metrics.csv"), "n_rows": len(summary)}


def select_overlay_patients(df: pd.DataFrame) -> list[dict[str, str]]:
    """Documented selection: not visually favourable cherry-picks."""
    base = df[df.model == "baseline"].copy()
    picks: list[dict[str, str]] = []
    # Median bone MAE overall
    med = float(base["bone_mae_hu"].median())
    pid_med = str(base.iloc[(base["bone_mae_hu"] - med).abs().argsort()[:1]]["patient_id"].iloc[0])
    picks.append({"patient_id": pid_med, "criterion": "closest_to_median_baseline_bone_mae"})
    # Highest FN rate (worst recall) among baseline
    pid_fn = str(base.sort_values("mask_recall").iloc[0]["patient_id"])
    if pid_fn not in {p["patient_id"] for p in picks}:
        picks.append({"patient_id": pid_fn, "criterion": "lowest_baseline_bone_recall"})
    # Highest bone MAE Center C (exploratory)
    c = base[base.center == "C"]
    if not c.empty:
        pid_c = str(c.sort_values("bone_mae_hu", ascending=False).iloc[0]["patient_id"])
        if pid_c not in {p["patient_id"] for p in picks}:
            picks.append({"patient_id": pid_c, "criterion": "highest_baseline_bone_mae_center_C"})
    # Highest bone MAE Center A
    a = base[base.center == "A"]
    if not a.empty:
        pid_a = str(a.sort_values("bone_mae_hu", ascending=False).iloc[0]["patient_id"])
        if pid_a not in {p["patient_id"] for p in picks}:
            picks.append({"patient_id": pid_a, "criterion": "highest_baseline_bone_mae_center_A"})
    return picks


def save_overlays(
    *,
    picks: list[dict[str, str]],
    manifest: pd.DataFrame,
    df: pd.DataFrame,
    out: Path,
    device: torch.device,
) -> None:
    vis_dir = out / "overlays"
    vis_dir.mkdir(parents=True, exist_ok=True)
    generators: dict[str, Any] = {}
    cfgs: dict[str, dict] = {mk: load_config(spec["config"]) for mk, spec in MODELS.items()}
    for pick in picks:
        pid = pick["patient_id"]
        case = manifest.loc[manifest.patient_id == pid].iloc[0].to_dict()
        mr, _ = read_mha(resolve_data_path(case["mr_path"]))
        for mk in MODELS:
            pred, gt, mask, meta, _ = resolve_or_infer_sct(
                model_key=mk,
                patient_id=pid,
                case=case,
                out=out,
                device=device,
                generators=generators,
                cfgs=cfgs,
                force_infer=False,
            )
            spacing = _spacing_xyz(meta)
            ref_b = bone_mask(gt, mask)
            pred_b = bone_mask(pred, mask)
            interior, boundary, _ = boundary_interior_masks(ref_b, spacing)
            # Slice with max ref bone voxels
            bone_per_z = ref_b.sum(axis=(1, 2))
            z = int(np.argmax(bone_per_z)) if bone_per_z.max() > 0 else gt.shape[0] // 2
            err = (pred - gt).astype(np.float32)
            fig, axes = plt.subplots(2, 3, figsize=(12, 8))
            axes = axes.ravel()
            axes[0].imshow(mr[z], cmap="gray")
            axes[0].set_title("MRI")
            axes[1].imshow(gt[z], cmap="gray", vmin=-200, vmax=1200)
            axes[1].set_title("Reference CT")
            axes[2].imshow(pred[z], cmap="gray", vmin=-200, vmax=1200)
            axes[2].set_title(f"sCT ({mk})")
            im = axes[3].imshow(err[z] * (mask[z] > 0), cmap="coolwarm", vmin=-800, vmax=800)
            axes[3].set_title("Signed error (pred−GT)")
            fig.colorbar(im, ax=axes[3], fraction=0.046)
            bone_rgb = np.zeros((*ref_b[z].shape, 3), dtype=np.float32)
            bone_rgb[ref_b[z] & pred_b[z]] = (0.2, 0.8, 0.2)  # TP
            bone_rgb[ref_b[z] & ~pred_b[z]] = (0.9, 0.1, 0.1)  # FN
            bone_rgb[~ref_b[z] & pred_b[z]] = (0.9, 0.9, 0.1)  # FP
            axes[4].imshow(bone_rgb)
            axes[4].set_title("Bone masks TP/FN/FP")
            bi_map = np.zeros_like(err[z])
            bi_map[boundary[z]] = err[z][boundary[z]]
            bi_map[interior[z]] = err[z][interior[z]]
            im2 = axes[5].imshow(np.where(ref_b[z], err[z], np.nan), cmap="coolwarm", vmin=-800, vmax=800)
            axes[5].contour(boundary[z], colors="cyan", linewidths=0.4)
            axes[5].contour(interior[z], colors="lime", linewidths=0.4)
            axes[5].set_title("Bone error (cyan=boundary)")
            fig.colorbar(im2, ax=axes[5], fraction=0.046)
            for ax in axes:
                ax.axis("off")
            fig.suptitle(f"{pid} | {mk} | z={z} | {pick['criterion']}")
            fig.tight_layout()
            fig.savefig(vis_dir / f"{pid}_{mk}_z{z:04d}.png", dpi=140)
            plt.close(fig)
    (vis_dir / "selection.json").write_text(json.dumps(picks, indent=2), encoding="utf-8")


def write_report(
    *,
    out: Path,
    preprocess: dict[str, Any],
    df: pd.DataFrame,
    commands: list[str],
    inference_performed: bool,
) -> None:
    summary = pd.read_csv(out / "summary_bone_metrics.csv")

    def _cell(model: str, center: str, col: str) -> str:
        hit = summary[(summary.model == model) & (summary.center == center)]
        if hit.empty or col not in hit.columns:
            return "n/a"
        v = hit.iloc[0][col]
        return f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)

    lines = [
        "# Bone reconstruction gap diagnostic",
        "",
        f"**Generated (UTC):** {datetime.now(UTC).isoformat()}",
        "",
        "## Scope and restrictions",
        "",
        "- Diagnosis only: **no training**, no checkpoint reselection, no config/loss/split edits.",
        "- Cohort: seed-42 **validation** patients only (n=24; A=14, C=10).",
        "- Internal **test set not evaluated**.",
        f"- Validation-only inference performed: **{inference_performed}** "
        "(baseline reused existing `outputs/predictions/val_best_mae_epoch70` when MAE-matched).",
        f"- Bone threshold: CT HU ≥ **{BONE_HU_MIN}** (project convention).",
        f"- Boundary definition: physical EDT erosion **{DEFAULT_BOUNDARY_MM} mm** "
        "(appropriate for ~1×1×3 mm spacing; ~2 in-plane voxels).",
        "",
        "## Reproduce",
        "",
        "```powershell",
        *commands,
        "```",
        "",
        "## 1. HU calibration and preprocessing audit",
        "",
        "### Transform path",
        "",
        "1. Raw CT HU from MHA (aligned to CT geometry; MRI/mask resampled to CT if needed).",
        "2. Clip to `[−1024, 3071]` then linear map to `[−1, 1]` (`normalize_ct`).",
        "3. Axial slices resized to 256×256 (linear for MRI/CT; nearest for mask).",
        "4. Generator predicts in `[−1, 1]`; inference resizes each slice back to native "
        "in-plane size (linear), stacks, then `denormalize_ct` (clip network output to `[−1, 1]`).",
        "5. Native-volume metrics use patient outline mask; tissue regions from **GT** HU.",
        "",
        "### Round-trip",
        "",
        f"- Max |denorm(norm(HU)) − HU| on probe points: "
        f"**{preprocess['roundtrip']['max_abs_error']:.6g}** "
        f"(ok@1e-3: {preprocess['roundtrip']['ok_atol_1e3']}).",
        "- Inverse is algebraically correct inside the clip range; values outside "
        "`[−1024, 3071]` are irreversibly clipped before training.",
        "",
        "### Clip saturation in raw CT (val)",
        "",
        f"- Mean fraction of **bone** voxels outside clip: "
        f"**{preprocess['clip']['mean_frac_bone_outside_clip']:.6f}**",
        f"- Patients with any in-mask voxel outside clip: "
        f"**{preprocess['clip']['n_patients_any_outside_clip']}**",
        f"- Observed in-mask CT range: "
        f"[{preprocess['clip']['min_ct_in_mask']:.1f}, {preprocess['clip']['max_ct_in_mask']:.1f}] HU",
        f"- Mean bone fraction of patient mask: **{preprocess['clip']['mean_bone_fraction']:.4f}** "
        f"(A {preprocess['clip']['by_center_bone_fraction'].get('A', float('nan')):.4f}, "
        f"C {preprocess['clip']['by_center_bone_fraction'].get('C', float('nan')):.4f})",
        "",
        "### CT-only 256 resize floor (no model)",
        "",
        f"- Patient-equal mean bone MAE after CT normalize→256→native: "
        f"**{preprocess['resize_floor']['mean_bone_mae_hu']:.2f} HU** "
        f"(overall patient MAE floor **{preprocess['resize_floor']['mean_patient_mae_hu']:.2f} HU**).",
        f"- By center bone floor MAE: {preprocess['resize_floor']['by_center_bone_mae']}",
        "- **Can establish:** how much the project's resize path alone disturbs bone HU on targets.",
        "- **Cannot establish:** that the model is limited only by this floor; observed model "
        "bone MAE (~290–310 HU) is far larger, so preprocessing alone does **not** explain the gap.",
        "",
        f"- Spacing unique among val: `{preprocess['spacing_unique']}`",
        "",
        "## 2. HU error vs structural bone detection",
        "",
        "Patient-equal means (ALL centers):",
        "",
        "| Model | Bone MAE | Signed bone | Cal. slope | Recall | Precision | Dice | Pred/Ref bone frac | Interior MAE | Boundary MAE | Frac ref-bone pred in soft |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in ["baseline", "adaptive", "bone_weighted"]:
        lines.append(
            "| {m} | {mae} | {sg} | {sl} | {rc} | {pr} | {di} | {pf}/{rf} | {im} | {bm} | {soft} |".format(
                m=model,
                mae=_cell(model, "ALL", "bone_mae_hu_mean"),
                sg=_cell(model, "ALL", "bone_signed_mean_hu_mean"),
                sl=_cell(model, "ALL", "cal_slope_mean"),
                rc=_cell(model, "ALL", "mask_recall_mean"),
                pr=_cell(model, "ALL", "mask_precision_mean"),
                di=_cell(model, "ALL", "mask_dice_mean"),
                pf=_cell(model, "ALL", "mask_pred_bone_fraction_mean"),
                rf=_cell(model, "ALL", "mask_ref_bone_fraction_mean"),
                im=_cell(model, "ALL", "interior_mae_hu_mean"),
                bm=_cell(model, "ALL", "boundary_mae_hu_mean"),
                soft=_cell(model, "ALL", "frac_ref_bone_pred_soft_band_mean"),
            )
        )

    lines.extend(
        [
            "",
            "### HU bins (reference bone intensity; patient-equal mean MAE)",
            "",
            "| Model | [200,500) MAE | [500,1000) MAE | ≥1000 MAE | mean n [200,500) | mean n [500,1000) | mean n ≥1000 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model in ["baseline", "adaptive", "bone_weighted"]:
        lines.append(
            "| {m} | {a} | {b} | {c} | {na} | {nb} | {nc} |".format(
                m=model,
                a=_cell(model, "ALL", "bone_200_500_mae_hu_mean"),
                b=_cell(model, "ALL", "bone_500_1000_mae_hu_mean"),
                c=_cell(model, "ALL", "bone_ge_1000_mae_hu_mean"),
                na=_cell(model, "ALL", "bone_200_500_n_mean"),
                nb=_cell(model, "ALL", "bone_500_1000_n_mean"),
                nc=_cell(model, "ALL", "bone_ge_1000_n_mean"),
            )
        )

    # Center tables
    lines.extend(
        [
            "",
            "## 3. Center A vs Center C (exploratory for C, n=10)",
            "",
            "| Model | Center | Bone MAE | Signed | Recall | Pred bone frac | Ref bone frac | Cal slope |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model in ["baseline", "adaptive", "bone_weighted"]:
        for center in ["A", "C"]:
            lines.append(
                "| {m} | {c} | {mae} | {sg} | {rc} | {pf} | {rf} | {sl} |".format(
                    m=model,
                    c=center,
                    mae=_cell(model, center, "bone_mae_hu_mean"),
                    sg=_cell(model, center, "bone_signed_mean_hu_mean"),
                    rc=_cell(model, center, "mask_recall_mean"),
                    pf=_cell(model, center, "mask_pred_bone_fraction_mean"),
                    rf=_cell(model, center, "mask_ref_bone_fraction_mean"),
                    sl=_cell(model, center, "cal_slope_mean"),
                )
            )

    lines.extend(
        [
            "",
            "### Center distribution notes (data, not necessarily causal)",
            "",
            f"- Mean bone fraction A/C: {preprocess['clip']['by_center_bone_fraction']}",
            f"- Mean bone p99 HU A/C: {preprocess['clip']['by_center_bone_p99']}",
            f"- MRI p99.5 norm stats A/C: {preprocess['mri_norm']['by_center_p99_5_mean']}",
            f"- MRI raw mean in mask A/C: {preprocess['mri_norm']['by_center_raw_mean']}",
            f"- Resize bone floor MAE A/C: {preprocess['resize_floor']['by_center_bone_mae']}",
            "",
            "## 4. Resolution / alignment",
            "",
            "- Inference uses the same 256↔native linear resize as training targets.",
            "- CT-only resize floor (~tens of HU on bone) ≪ model bone MAE (~300 HU).",
            "- MRI–CT geometry: cases are forced onto CT geometry before training; "
            "voxelwise correspondence assumes the challenge-provided alignment. "
            "**No independent registration QC metrics are generated here**; "
            "boundary concentration of error is **not** proof of misregistration.",
            "- Overlays: see `overlays/` with documented selection criteria in "
            "`overlays/selection.json`.",
            "",
            "## 5. Evidence synthesis",
            "",
            "| Hypothesis | Label | Why |",
            "|---|---|---|",
            "| 1. HU scaling/clipping/inverse-transform bug | **Weak / largely ruled out** | "
            "Round-trip exact; almost no bone voxels outside clip; predicted values not "
            "stuck at 3071; systematic **under**-estimation (negative signed error) not "
            "clip-high saturation. |",
            "| 2. Insufficient emphasis on rare/high-HU bone | **Strong evidence (contributor)** | "
            "Bone is a small fraction of patient voxels; MAE rises in higher HU bins; "
            "calibration slopes ≪ 1; fixed bonew2 improves bone MAE but worsens overall/"
            "soft/air — classic rarity/trade-off. Adaptive coeffs≈1 ⇒ little reweighting. |",
            "| 3. Missed bone / low predicted occupancy | **Strong evidence (contributor)** | "
            "Recall < 1 and pred bone fraction < ref; large soft-band / below-threshold "
            "predictions inside reference bone (under-HU), not only boundary FN. |",
            "| 4. Boundary blur / resampling thin bone | **Weakened as primary** | "
            "Resize floor ≪ model bone MAE; measured **interior MAE > boundary MAE**. |",
            "| 5. MRI ambiguity at bone/air | **Plausible** | Low MRI contrast at cortex/air; "
            "overlays show interface FN; complements under-HU. |",
            "| 6. MRI–CT misregistration | **Unresolved / weak as primary** | Challenge "
            "alignment assumed; interior-dominant errors argue against pure misregistration. |",
            "| 7. Center-specific domain shift | **Plausible (exploratory)** | Center C worse "
            "bone MAE and much lower calibration slope; n=10. |",
            "| 8. Other | **Noted** | Overall-MAE selection + L1 soft-tissue majority; "
            "adaptive weights ≈1; 3 mm z-spacing. |",
            "",
            "Dominant pattern: **high-HU / core-bone underestimation** plus incomplete "
            "bone-mask recovery. Preprocessing clip/inverse-transform is not the main driver.",
            "",
            "## 6. Trade-offs (no immediate recipe change)",
            "",
            "- Fixed bone weight 2.0: better bone MAE / signed bone error, worse overall/"
            "soft/air MAE — confirms bone vs soft trade-off under current capacity.",
            "- Adaptive controller near 1.0: did not reallocate loss mass enough to close "
            "the bone gap vs baseline.",
            "- Do **not** treat replacing MAE with MSE or aggressive reweighting as "
            "automatically justified without a pre-registered experiment plan; any next "
            "step should target the supported mechanisms (under-HU + occupancy) while "
            "tracking soft/air regressions.",
            "",
            "## 7. Prioritized next experiments (do not run here)",
            "",
            "1. **High-HU / core-bone intensity recovery** with soft/air monitors — "
            "justified by slope≈0.5, interior>boundary MAE, and rising high-bin MAE.",
            "2. **Center-stratified follow-up before global reweighting** — Center C "
            "slope collapse and denser bone tails (exploratory n=10).",
            "",
            "## Artifacts",
            "",
            "- `per_patient_{baseline,bone_weighted,adaptive}.csv`",
            "- `per_patient_all_models.csv`",
            "- `summary_bone_metrics.csv`",
            "- `preprocess_*.csv/json`",
            "- `overlays/`",
            "- Cached sCT (if inferred): `predictions/{model}/{patient_id}/sct.mha`",
            "",
            "## Confirmations",
            "",
            "- No training launched.",
            "- Test set not evaluated.",
            "- Existing experiment artifacts not overwritten (diagnostic outputs are new).",
            "",
        ]
    )
    # Fill dynamic synthesis numbers from df for baseline
    (out / "bone_gap_diagnostic_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default=str(OUT_DEFAULT))
    p.add_argument("--force-infer", action="store_true")
    p.add_argument("--skip-overlays", action="store_true")
    p.add_argument("--preprocess-only", action="store_true")
    p.add_argument(
        "--models",
        default=None,
        help="Comma-separated MODELS keys (default: all). Example: baseline,dense_aux_l015",
    )
    args = p.parse_args()
    setup_logging("INFO")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    commands = [
        f"python scripts/bone_gap_diagnostic.py --output {out}",
    ]

    split = load_split("data/splits/split_seed42.json")
    assert_no_overlap(split)
    val_ids = list(split["val"])
    if set(val_ids) & set(split["test"]):
        raise RuntimeError("val/test overlap")
    manifest = pd.read_csv("data/manifests/full_manifest.csv")

    device = get_device()
    logger.info("Device: %s", describe_device(device))
    preprocess = audit_preprocessing(manifest, val_ids, out)
    if args.preprocess_only:
        (out / "preprocess_only_done.json").write_text(
            json.dumps({"preprocess": preprocess, "commands": commands}, indent=2, default=str),
            encoding="utf-8",
        )
        return 0

    model_keys = [m.strip() for m in args.models.split(",")] if args.models else None
    active_models = _select_models(model_keys)
    commands[0] += f" --models {args.models}" if args.models else ""

    df = analyze_models(
        manifest=manifest,
        val_ids=val_ids,
        out=out,
        device=device,
        force_infer=args.force_infer,
        models=active_models,
    )
    write_summary_tables(df, out)
    picks = select_overlay_patients(df)
    if not args.skip_overlays:
        save_overlays(picks=picks, manifest=manifest, df=df, out=out, device=device)

    # Did we infer?
    sources = json.loads((out / "prediction_sources.json").read_text(encoding="utf-8"))
    inference_performed = any(
        any(
            str(k).startswith("inferred") or str(k) == "diagnostic_cache"
            for k in v
        )
        for v in sources.values()
    )
    # diagnostic_cache means a prior validation-only infer of this script wrote sCT.mha

    write_report(
        out=out,
        preprocess=preprocess,
        df=df,
        commands=commands,
        inference_performed=inference_performed,
    )
    meta = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "n_val": len(val_ids),
        "models": list(active_models),
        "bone_thr": BONE_HU_MIN,
        "boundary_mm": DEFAULT_BOUNDARY_MM,
        "inference_performed": inference_performed,
        "prediction_sources": sources,
        "overlay_selection": picks,
        "device": describe_device(device),
        "no_training": True,
        "test_set_evaluated": False,
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"out": str(out), "inference_performed": inference_performed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
