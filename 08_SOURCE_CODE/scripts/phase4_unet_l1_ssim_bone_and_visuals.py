#!/usr/bin/env python
"""Phase 4 bone metrics + qualitative comparison: U-Net L1+SSIM vs Pix2Pix baseline.

Validation-only. Reuses established inference and display windowing. No test set.
No error-heatmap panels. Selection rule is model-independent (baseline metrics).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from synthrad_sct.config import load_config
from synthrad_sct.constants import (
    BONE_CT_WINDOW_LEVEL,
    BONE_CT_WINDOW_WIDTH,
    DEFAULT_CT_WINDOW_LEVEL,
    DEFAULT_CT_WINDOW_WIDTH,
)
from synthrad_sct.data.cohort import validate_split_cohort
from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import read_mha
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.evaluation.bone_gap_diagnostics import hu_error_summary, patient_bone_diagnostic
from synthrad_sct.evaluation.tissue_regions import region_error_stats
from synthrad_sct.evaluation.visualization import ct_hu_to_display, ct_window_bounds
from synthrad_sct.evaluation.volume_metrics import patient_volume_metrics
from synthrad_sct.inference.volume_inference import infer_patient_volume
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint
from synthrad_sct.utils.device import get_device
from synthrad_sct.utils.logging import setup_logging

FLAGGED = ("REDACTED_CASE_ID", "REDACTED_CASE_ID", "REDACTED_CASE_ID")
SOFT = {"name": "soft-tissue", "level": DEFAULT_CT_WINDOW_LEVEL, "width": DEFAULT_CT_WINDOW_WIDTH}
BONE = {"name": "bone", "level": BONE_CT_WINDOW_LEVEL, "width": BONE_CT_WINDOW_WIDTH}


def _dense_hu500(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    region = mask.astype(bool) & (gt.astype(np.float32) >= 500.0)
    stats = hu_error_summary(pred, gt, region)
    return {
        "dense_hu500_n_voxels": float(stats["n_voxels"]),
        "dense_hu500_mae_hu": float(stats["mae_hu"]),
        "dense_hu500_signed_mean_hu": float(stats["signed_mean_hu"]),
    }


def _pick_z(mask: np.ndarray) -> int:
    per_z = (mask > 0).sum(axis=(1, 2))
    return int(np.argmax(per_z)) if per_z.max() > 0 else int(mask.shape[0] // 2)


def _spacing_xyz(meta: dict[str, Any]) -> tuple[float, float, float]:
    sp = meta["spacing"]
    return float(sp[0]), float(sp[1]), float(sp[2])


def select_patients(df: pd.DataFrame) -> list[dict[str, str]]:
    """Model-independent rule using baseline native MAE / bone MAE only."""
    base = df[df.model == "baseline"].copy()
    picks: list[dict[str, str]] = []

    def add(pid: str, criterion: str) -> None:
        if pid not in {p["patient_id"] for p in picks}:
            picks.append({"patient_id": pid, "criterion": criterion})

    med = float(base["mae_hu"].median())
    add(
        str(base.iloc[(base["mae_hu"] - med).abs().argsort()[:1]]["patient_id"].iloc[0]),
        "closest_to_median_baseline_overall_mae",
    )
    bone_med = float(base["bone_mae_hu"].median())
    add(
        str(base.iloc[(base["bone_mae_hu"] - bone_med).abs().argsort()[:1]]["patient_id"].iloc[0]),
        "closest_to_median_baseline_bone_mae",
    )
    for center in ("A", "C"):
        sub = base[base.center == center]
        if sub.empty:
            continue
        add(
            str(sub.sort_values("mae_hu", ascending=False).iloc[0]["patient_id"]),
            f"highest_baseline_overall_mae_center_{center}",
        )
        add(
            str(sub.sort_values("mae_hu", ascending=True).iloc[0]["patient_id"]),
            f"lowest_baseline_overall_mae_center_{center}",
        )
    for pid in FLAGGED:
        if pid in set(base["patient_id"]):
            add(pid, "registration_flagged_alignment_concern")
    return picks


def _load_generator(cfg: dict[str, Any], ckpt: Path, device):
    model = build_model(cfg["model"])
    load_checkpoint(ckpt, model, device=device)
    model.to(device)
    model.eval()
    return model


def evaluate_and_collect(
    *,
    model_key: str,
    cfg: dict[str, Any],
    ckpt: Path,
    patient_ids: list[str],
    manifest: pd.DataFrame,
    device,
    cache_pred: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    model = _load_generator(cfg, ckpt, device)
    pre = cfg["preprocessing"]
    rows: list[dict[str, Any]] = []
    volumes: dict[str, dict[str, np.ndarray]] = {}
    for pid in patient_ids:
        case = manifest.loc[manifest.patient_id == pid].iloc[0].to_dict()
        result = infer_patient_volume(
            model.generator,
            resolve_data_path(case["mr_path"]),
            resolve_data_path(case["mask_path"]),
            device,
            ct_path=resolve_data_path(case["ct_path"]),
            image_size=tuple(pre["image_size"]),
            min_mask_fraction=float(pre["min_mask_fraction"]),
            mri_normalization=pre["mri_normalization"],
            ct_min_hu=float(pre["ct_min_hu"]),
            ct_max_hu=float(pre["ct_max_hu"]),
        )
        pred = result["sct_hu"]
        gt = result["gt_ct_hu"]
        mask = result["mask"]
        mr, _ = read_mha(resolve_data_path(case["mr_path"]))
        if mr.shape != pred.shape:
            from synthrad_sct.data.preprocessing import load_aligned_case

            mr, _, _, _, _ = load_aligned_case(case)
        spacing = _spacing_xyz(result["geometry"])

        overall = patient_volume_metrics(pred, gt, mask)
        tissue = region_error_stats(pred, gt, mask)
        diag = patient_bone_diagnostic(pred, gt, mask, spacing)
        dense = _dense_hu500(pred, gt, mask)
        ov = diag["mask_overlap"]

        row: dict[str, Any] = {
            "model": model_key,
            "patient_id": pid,
            "center": str(case["center"]),
            "mae_hu": overall["mae_hu"],
            "rmse_hu": overall["rmse_hu"],
            "ssim": overall["ssim"],
            "ms_ssim": overall["ms_ssim"],
            "air_mae_hu": tissue["air"]["mae_hu"],
            "soft_mae_hu": tissue["soft"]["mae_hu"],
            "bone_mae_hu": tissue["bone"]["mae_hu"],
            "bone_signed_mean_hu": tissue["bone"]["signed_mean_hu"],
            "mask_precision": ov["precision"],
            "mask_recall": ov["recall"],
            "mask_dice": ov["dice"],
            "mask_specificity": ov["specificity"],
            "mask_accuracy": (
                (ov["tp"] + ov["tn"]) / max(ov["tp"] + ov["tn"] + ov["fp"] + ov["fn"], 1)
            ),
            **dense,
        }
        rows.append(row)
        volumes[pid] = {"mr": np.asarray(mr), "gt": gt, "pred": pred, "mask": mask}

        if cache_pred is not None:
            dest = cache_pred / model_key / pid
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                dest / "arrays_hu.npz",
                pred=pred.astype(np.float32),
                gt=gt.astype(np.float32),
                mask=mask.astype(np.uint8),
            )
    return rows, volumes


def _summarize(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_patients": len(rows), "aggregation": "patient_equal_mean_median"}
    for key in keys:
        vals = np.array([r[key] for r in rows if np.isfinite(r.get(key, np.nan))], dtype=np.float64)
        if vals.size == 0:
            continue
        out[key] = {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "std": float(vals.std(ddof=0)),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    return out


def save_comparison_figure(
    *,
    pid: str,
    center: str,
    criterion: str,
    mr: np.ndarray,
    gt: np.ndarray,
    base: np.ndarray,
    cand: np.ndarray,
    mask: np.ndarray,
    out_path: Path,
    flagged: bool,
) -> dict[str, Any]:
    z = _pick_z(mask)
    # Confirm display does not mutate arrays
    gt_before = gt[z].copy()
    soft_lo, soft_hi = ct_window_bounds(**{k: SOFT[k] for k in ("level", "width")})
    bone_lo, bone_hi = ct_window_bounds(**{k: BONE[k] for k in ("level", "width")})

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    windows = (SOFT, BONE)
    titles = ["MRI", "Reference CT", "Baseline Pix2Pix sCT", "U-Net L1+SSIM sCT"]
    for r, w in enumerate(windows):
        axes[r, 0].imshow(mr[z], cmap="gray", aspect="equal")
        axes[r, 0].set_ylabel(
            f"{w['name']} window\nW/L {w['width']:.0f}/{w['level']:.0f}",
            fontsize=9,
        )
        for c, arr, title in (
            (1, gt, titles[1]),
            (2, base, titles[2]),
            (3, cand, titles[3]),
        ):
            disp = ct_hu_to_display(arr[z], w["level"], w["width"])
            axes[r, c].imshow(disp, cmap="gray", aspect="equal", vmin=0.0, vmax=1.0)
            if r == 0:
                axes[r, c].set_title(title, fontsize=10)
        if r == 0:
            axes[r, 0].set_title(titles[0], fontsize=10)
        for c in range(4):
            axes[r, c].axis("off")

    assert np.allclose(gt[z], gt_before), "display pipeline mutated GT HU array"
    flag_note = (
        " | ALIGNMENT CONCERN (flagged registration case — not unequivocal model failure)"
        if flagged
        else ""
    )
    fig.suptitle(
        f"VAL {pid} center={center} axial z={z} | criterion={criterion}{flag_note}\n"
        f"CT/sCT display-only: soft [{soft_lo:.0f},{soft_hi:.0f}] HU; "
        f"bone [{bone_lo:.0f},{bone_hi:.0f}] HU. MRI not CT-windowed. Units: HU→display [0,1].",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    def hu_stats(a: np.ndarray) -> dict[str, float]:
        v = a[mask > 0].astype(np.float64)
        return {
            "min": float(v.min()),
            "max": float(v.max()),
            "p1": float(np.percentile(v, 1)),
            "p50": float(np.percentile(v, 50)),
            "p99": float(np.percentile(v, 99)),
        }

    return {
        "patient_id": pid,
        "center": center,
        "z": z,
        "criterion": criterion,
        "flagged_alignment": flagged,
        "figure": str(out_path),
        "raw_hu_ranges": {
            "gt": hu_stats(gt),
            "baseline_sct": hu_stats(base),
            "unet_l1_ssim_sct": hu_stats(cand),
        },
        "display_arrays_unaltered": True,
        "windows": {
            "soft": {**SOFT, "interval_hu": [soft_lo, soft_hi]},
            "bone": {**BONE, "interval_hu": [bone_lo, bone_hi]},
        },
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--candidate-run",
        default="outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42",
    )
    p.add_argument("--candidate-config", default="configs/unet_l1_ssim_256_hn_seed42.yaml")
    p.add_argument(
        "--baseline-run",
        default="outputs/runs/20261009_084905_pix2pix_256_hn_seed42",
    )
    p.add_argument("--baseline-config", default="configs/pix2pix_256.yaml")
    args = p.parse_args()
    setup_logging("INFO")

    cand_run = Path(args.candidate_run)
    out = cand_run / "reports" / "phase4_bone_and_visuals"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()

    cfg_b = load_config(args.baseline_config)
    cfg_c = load_config(args.candidate_config)
    split = load_split(cfg_b["split"]["output"])
    validate_split_cohort(split, allowed_centers=cfg_b["licensing"]["allowed_centers"])
    assert_no_overlap(split)
    val_ids = list(split["val"])
    if set(val_ids) & set(split["test"]):
        raise RuntimeError("val/test overlap — abort")
    sens_ids = [x for x in val_ids if x not in FLAGGED]
    if len(val_ids) != 24 or len(sens_ids) != 21:
        raise RuntimeError(f"unexpected n primary={len(val_ids)} sens={len(sens_ids)}")

    manifest = pd.read_csv(cfg_b["paths"]["manifest_csv"])
    models = {
        "baseline": {
            "cfg": cfg_b,
            "ckpt": Path(args.baseline_run) / "checkpoints" / "best_mae.pt",
        },
        "unet_l1_ssim": {
            "cfg": cfg_c,
            "ckpt": cand_run / "checkpoints" / "best_mae.pt",
        },
    }

    all_rows: list[dict[str, Any]] = []
    vols: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for name, m in models.items():
        rows, volumes = evaluate_and_collect(
            model_key=name,
            cfg=m["cfg"],
            ckpt=m["ckpt"],
            patient_ids=val_ids,
            manifest=manifest,
            device=device,
            cache_pred=None,
        )
        all_rows.extend(rows)
        vols[name] = volumes

    df = pd.DataFrame(all_rows)
    df.to_csv(out / "patient_bone_metrics_n24.csv", index=False)

    metric_keys = [
        "mae_hu",
        "rmse_hu",
        "ssim",
        "ms_ssim",
        "air_mae_hu",
        "soft_mae_hu",
        "bone_mae_hu",
        "bone_signed_mean_hu",
        "dense_hu500_mae_hu",
        "mask_precision",
        "mask_recall",
        "mask_dice",
        "mask_specificity",
        "mask_accuracy",
    ]

    summaries: dict[str, Any] = {}
    for name in ("baseline", "unet_l1_ssim"):
        sub = df[df.model == name]
        primary = sub.to_dict("records")
        sens = sub[~sub.patient_id.isin(FLAGGED)].to_dict("records")
        summaries[name] = {
            "primary_n24": _summarize(primary, metric_keys),
            "sensitivity_n21": _summarize(sens, metric_keys),
            "center_counts": dict(Counter(sub["center"])),
        }

    deltas = {}
    for cohort in ("primary_n24", "sensitivity_n21"):
        deltas[cohort] = {}
        for k in metric_keys:
            b = summaries["baseline"][cohort].get(k, {}).get("mean")
            c = summaries["unet_l1_ssim"][cohort].get(k, {}).get("mean")
            if b is None or c is None:
                continue
            deltas[cohort][k] = {"baseline": b, "unet_l1_ssim": c, "delta": c - b}

    picks = select_patients(df)
    (out / "selection.json").write_text(
        json.dumps(
            {
                "rule": [
                    "closest_to_median_baseline_overall_mae",
                    "closest_to_median_baseline_bone_mae",
                    "highest/lowest baseline overall MAE per center A and C",
                    "plus flagged alignment cases REDACTED_CASE_ID/066/039 with explicit labels",
                ],
                "picks": picks,
                "model_independent": True,
                "uses_baseline_metrics_only_for_selection": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fig_meta: list[dict[str, Any]] = []
    fig_dir = out / "figures"
    for pick in picks:
        pid = pick["patient_id"]
        case = manifest.loc[manifest.patient_id == pid].iloc[0]
        center = str(case["center"])
        flagged = pid in FLAGGED
        meta = save_comparison_figure(
            pid=pid,
            center=center,
            criterion=pick["criterion"],
            mr=vols["baseline"][pid]["mr"],
            gt=vols["baseline"][pid]["gt"],
            base=vols["baseline"][pid]["pred"],
            cand=vols["unet_l1_ssim"][pid]["pred"],
            mask=vols["baseline"][pid]["mask"],
            out_path=fig_dir / f"{center}_{pid}_{pick['criterion'][:40]}.png",
            flagged=flagged,
        )
        fig_meta.append(meta)

    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "test_set_evaluated": False,
        "summaries": summaries,
        "deltas": deltas,
        "figures": fig_meta,
        "windows": {
            "soft": {**SOFT, "interval_hu": list(ct_window_bounds(SOFT["level"], SOFT["width"]))},
            "bone": {**BONE, "interval_hu": list(ct_window_bounds(BONE["level"], BONE["width"]))},
        },
    }
    (out / "bone_and_visual_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps({"out": str(out), "n_figures": len(fig_meta), "deltas_primary": deltas["primary_n24"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
