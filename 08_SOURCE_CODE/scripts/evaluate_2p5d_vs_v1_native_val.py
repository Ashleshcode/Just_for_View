#!/usr/bin/env python
"""Native-volume val comparison: 2.5D U-Net L1+SSIM vs frozen 2D U-Net L1+SSIM V1.

Evaluation-only. Does not train. Does not touch the test set.
Reuses V1 phase-4 patient metrics when provenance matches; re-infers V1 only
for qualitative panels. Infers the 2.5D candidate for all 24 val patients.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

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
from synthrad_sct.evaluation.paired_bootstrap import (
    HIGHER_IS_BETTER,
    LOWER_IS_BETTER,
    bootstrap_paired_differences,
    build_paired_table,
)
from synthrad_sct.evaluation.tissue_regions import TISSUE_REGION_THRESHOLDS, region_error_stats
from synthrad_sct.evaluation.visualization import ct_hu_to_display, ct_window_bounds
from synthrad_sct.evaluation.volume_metrics import patient_volume_metrics
from synthrad_sct.inference.volume_inference import infer_patient_volume
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint
from synthrad_sct.utils.device import get_device
from synthrad_sct.utils.logging import setup_logging
from synthrad_sct.utils.storage_guard import preflight_expensive_job, run_storage_report

FLAGGED = ("REDACTED_CASE_ID", "REDACTED_CASE_ID", "REDACTED_CASE_ID")
SOFT = {"name": "soft-tissue", "level": DEFAULT_CT_WINDOW_LEVEL, "width": DEFAULT_CT_WINDOW_WIDTH}
BONE = {"name": "bone", "level": BONE_CT_WINDOW_LEVEL, "width": BONE_CT_WINDOW_WIDTH}

METRIC_KEYS = [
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

BOOTSTRAP_METRICS = [
    "mae_hu",
    "rmse_hu",
    "ssim",
    "ms_ssim",
    "soft_mae_hu",
    "air_mae_hu",
    "bone_mae_hu",
    "bone_signed_mean_hu",
    "abs_bone_signed_mean_hu",
    "dense_hu500_mae_hu",
    "mask_dice",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _load_generator(cfg: dict[str, Any], ckpt: Path, device):
    model = build_model(cfg["model"])
    load_checkpoint(ckpt, model, device=device)
    model.to(device)
    model.eval()
    cfg_in = int((cfg.get("model") or {}).get("input_channels", 1))
    gen_in = int(model.generator.in_channels)
    if gen_in != cfg_in:
        raise RuntimeError(f"generator.in_channels={gen_in} != config input_channels={cfg_in}")
    return model


def evaluate_patients(
    *,
    model_key: str,
    cfg: dict[str, Any],
    ckpt: Path,
    patient_ids: list[str],
    manifest: pd.DataFrame,
    device,
    cache_pred: Path | None,
    keep_volumes: bool,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    model = _load_generator(cfg, ckpt, device)
    pre = cfg["preprocessing"]
    rows: list[dict[str, Any]] = []
    volumes: dict[str, dict[str, np.ndarray]] = {}
    for pid in patient_ids:
        case = manifest.loc[manifest.patient_id == pid].iloc[0].to_dict()
        center = str(case["center"])
        if center not in {"A", "C"}:
            raise RuntimeError(f"{pid}: unexpected center {center}")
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
            "center": center,
            "protocol": "native_volume_patient_equal",
            "mae_hu": overall["mae_hu"],
            "rmse_hu": overall["rmse_hu"],
            "psnr": overall["psnr"],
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
            "bone_threshold_hu": float(diag.get("bone_threshold_hu", 200.0)),
            "classification_domain": "patient_mask_voxels",
            **dense,
        }
        rows.append(row)

        if keep_volumes:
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
            meta = {
                "patient_id": pid,
                "model": model_key,
                "geometry": {k: (list(v) if hasattr(v, "__iter__") and not isinstance(v, str) else v)
                             for k, v in result["geometry"].items()},
                "generator_in_channels": int(model.generator.in_channels),
            }
            (dest / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return rows, volumes


def save_comparison_figure(
    *,
    pid: str,
    center: str,
    criterion: str,
    mr: np.ndarray,
    gt: np.ndarray,
    v1: np.ndarray,
    cand: np.ndarray,
    mask: np.ndarray,
    out_path: Path,
    flagged: bool,
) -> dict[str, Any]:
    z = _pick_z(mask)
    gt_before = gt[z].copy()
    soft_lo, soft_hi = ct_window_bounds(**{k: SOFT[k] for k in ("level", "width")})
    bone_lo, bone_hi = ct_window_bounds(**{k: BONE[k] for k in ("level", "width")})

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    windows = (SOFT, BONE)
    titles = ["MRI", "Reference CT", "Frozen V1 2D sCT", "2.5D U-Net sCT"]
    for r, w in enumerate(windows):
        axes[r, 0].imshow(mr[z], cmap="gray", aspect="equal")
        axes[r, 0].set_ylabel(
            f"{w['name']} window\nW/L {w['width']:.0f}/{w['level']:.0f}",
            fontsize=9,
        )
        for c, arr, title in (
            (1, gt, titles[1]),
            (2, v1, titles[2]),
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
        f"bone [{bone_lo:.0f},{bone_hi:.0f}] HU. MRI not CT-windowed.",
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
            "v1_sct": hu_stats(v1),
            "unet_2p5d_sct": hu_stats(cand),
        },
        "display_arrays_unaltered": True,
        "windows": {
            "soft": {**SOFT, "interval_hu": [soft_lo, soft_hi]},
            "bone": {**BONE, "interval_hu": [bone_lo, bone_hi]},
        },
    }


def _gate_overall_mae(delta: float, lo: float, hi: float) -> dict[str, Any]:
    if delta > 3.0:
        return {"status": "fail", "reason": f"point delta MAE {delta:+.3f} HU > +3 HU"}
    if delta > 2.0 and lo > 0:
        return {
            "status": "fail",
            "reason": f"delta MAE {delta:+.3f} HU > +2 and CI entirely above 0 [{lo:+.3f},{hi:+.3f}]",
        }
    if delta < 0 and hi < 0:
        return {"status": "pass", "reason": "MAE improved with CI entirely below 0"}
    if delta < 0:
        return {"status": "mixed", "reason": "MAE point estimate improved but CI includes 0"}
    if delta <= 2.0:
        return {"status": "inconclusive", "reason": "MAE not clearly worse under gate thresholds"}
    return {"status": "inconclusive", "reason": "borderline MAE gate evidence"}


def _gate_tissue(
    name: str,
    delta: float,
    lo: float,
    hi: float,
    worsen_thr: float,
) -> dict[str, Any]:
    if delta > worsen_thr and lo > 0:
        return {
            "status": "fail",
            "reason": (
                f"{name} worsens by {delta:+.3f} HU > +{worsen_thr:g} "
                f"with CI excluding 0 [{lo:+.3f},{hi:+.3f}]"
            ),
        }
    if delta < 0 and hi < 0:
        return {"status": "pass", "reason": f"{name} improved with CI entirely below 0"}
    if delta <= 0:
        return {"status": "mixed", "reason": f"{name} point estimate not worse; CI may include 0"}
    return {"status": "inconclusive", "reason": f"{name} not clearly failing guardrail"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--candidate-run",
        default="outputs/runs/20261019_084803_unet_l1_ssim_2p5d3_256_hn_seed42_seed42",
    )
    p.add_argument(
        "--candidate-config",
        default="configs/unet_l1_ssim_2p5d3_256_hn_seed42.yaml",
    )
    p.add_argument(
        "--v1-run",
        default="outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42",
    )
    p.add_argument("--v1-config", default="configs/unet_l1_ssim_256_hn_seed42.yaml")
    p.add_argument(
        "--v1-metrics-csv",
        default=(
            "outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42/"
            "reports/phase4_bone_and_visuals/patient_bone_metrics_n24.csv"
        ),
    )
    p.add_argument(
        "--selection-json",
        default=(
            "outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42/"
            "reports/phase4_bone_and_visuals/selection.json"
        ),
    )
    p.add_argument(
        "--output",
        default="outputs/reports/2p5d_native_validation_comparison_2026-10-19",
    )
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Dangerous; only for debugging. Default is to require storage preflight.",
    )
    args = p.parse_args()
    setup_logging("INFO")

    cand_run = Path(args.candidate_run)
    v1_run = Path(args.v1_run)
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"output already exists (refusing overwrite): {out}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "figures").mkdir()
    (out / "prediction_cache").mkdir()
    (out / "artifacts").mkdir()

    device = get_device()
    cfg_c = load_config(args.candidate_config)
    cfg_v1 = load_config(args.v1_config)
    split = load_split(cfg_c["split"]["output"])
    validate_split_cohort(split, allowed_centers=cfg_c["licensing"]["allowed_centers"])
    assert_no_overlap(split)
    val_ids = list(split["val"])
    if set(val_ids) & set(split["test"]):
        raise RuntimeError("val/test overlap — abort")
    sens_ids = [x for x in val_ids if x not in FLAGGED]
    if len(val_ids) != 24 or len(sens_ids) != 21:
        raise RuntimeError(f"unexpected n primary={len(val_ids)} sens={len(sens_ids)}")

    cand_ckpt = cand_run / "checkpoints" / "best_mae.pt"
    v1_ckpt = v1_run / "checkpoints" / "best_mae.pt"
    for path in (cand_ckpt, v1_ckpt):
        if not path.is_file():
            raise FileNotFoundError(path)

    # --- storage ---
    storage_report = run_storage_report()
    # 2.5D all 24 + V1 re-infer for qualitative picks only
    selection = json.loads(Path(args.selection_json).read_text(encoding="utf-8"))
    pick_ids = [p["patient_id"] for p in selection["picks"]]
    n_infer_patients = len(val_ids) + len(pick_ids)
    pf = preflight_expensive_job(
        cfg=cfg_c,
        job="bulk_inference",
        n_patients=n_infer_patients,
    )
    (out / "artifacts" / "storage_report.json").write_text(
        json.dumps(storage_report, indent=2, default=str),
        encoding="utf-8",
    )
    (out / "artifacts" / "storage_preflight.json").write_text(
        json.dumps(pf.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    if not args.skip_preflight and not pf.ok:
        print("PREFLIGHT BLOCKED", file=sys.stderr)
        print(json.dumps(pf.to_dict(), indent=2, default=str), file=sys.stderr)
        shutil.rmtree(out)
        return 2

    # --- load / verify V1 metrics reuse ---
    v1_csv = Path(args.v1_metrics_csv)
    v1_df = pd.read_csv(v1_csv)
    v1_rows = v1_df[v1_df["model"] == "unet_l1_ssim"].copy()
    if len(v1_rows) != 24:
        raise RuntimeError(f"expected 24 V1 unet_l1_ssim rows, got {len(v1_rows)}")
    missing = sorted(set(val_ids) - set(v1_rows["patient_id"].astype(str)))
    if missing:
        raise RuntimeError(f"V1 metrics missing val patients: {missing}")
    extra = sorted(set(v1_rows["patient_id"].astype(str)) - set(val_ids))
    if extra:
        raise RuntimeError(f"V1 metrics has non-val patients: {extra}")
    for col in METRIC_KEYS:
        if col not in v1_rows.columns:
            raise RuntimeError(f"V1 metrics missing column {col}")
    v1_rows = v1_rows.copy()
    v1_rows["model"] = "v1_2d"
    v1_rows["protocol"] = "native_volume_patient_equal"
    v1_rows["metrics_source"] = str(v1_csv)
    v1_rows["metrics_reused"] = True

    # --- checkpoint provenance ---
    cand_state = torch.load(cand_ckpt, map_location="cpu", weights_only=False)
    v1_state = torch.load(v1_ckpt, map_location="cpu", weights_only=False)
    cand_val = pd.read_csv(cand_run / "val_metrics.csv")
    cand_best = cand_val.loc[cand_val["mae_hu"].idxmin()]
    provenance = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "test_set_evaluated": False,
        "training_launched": False,
        "candidate": {
            "run": str(cand_run),
            "config": args.candidate_config,
            "config_sha256": _sha256(Path(args.candidate_config)),
            "checkpoint": str(cand_ckpt),
            "checkpoint_sha256": _sha256(cand_ckpt),
            "ckpt_epoch": int(cand_state.get("epoch", -1)),
            "val_csv_best_epoch": int(cand_best["epoch"]),
            "val_csv_best_mae_hu_slice_equal": float(cand_best["mae_hu"]),
            "input_channels": int(cfg_c["model"]["input_channels"]),
            "output_channels": int(cfg_c["model"].get("output_channels", 1)),
            "mri_neighbour_radius": int(cfg_c.get("dataset", {}).get("mri_neighbour_radius", 0)),
            "adversarial_training": bool(cfg_c["training"].get("adversarial_training", True)),
            "loss": {
                "l1_weight": cfg_c["loss"]["l1_weight"],
                "ssim_weight": cfg_c["loss"]["ssim_weight"],
                "adversarial_weight": cfg_c["loss"]["adversarial_weight"],
            },
            "authorization_path_note": (
                "User brief named outputs/runs/20261019_082139_unet_l1_ssim_256_hn_seed42_seed42 "
                "(missing / incomplete). Evaluated completed restart "
                "20261019_084803_unet_l1_ssim_2p5d3_256_hn_seed42_seed42 instead."
            ),
        },
        "v1_reference": {
            "run": str(v1_run),
            "config": args.v1_config,
            "config_sha256": _sha256(Path(args.v1_config)),
            "checkpoint": str(v1_ckpt),
            "checkpoint_sha256": _sha256(v1_ckpt),
            "ckpt_epoch": int(v1_state.get("epoch", -1)),
            "best_epoch_reported": 72,
            "input_channels": int(cfg_v1["model"].get("input_channels", 1)),
            "metrics_reused_from": str(v1_csv),
            "metrics_reuse_rationale": (
                "Same phase-4 native-volume evaluator definitions (patient_volume_metrics, "
                "region_error_stats, dense HU>=500, bone-mask overlap). Per-patient CSV covers "
                "all 24 seed-42 val patients. Not recomputed to avoid overwriting and duplicate "
                "storage; qualitative panels re-infer V1 for selected cases only."
            ),
        },
        "cohort": {
            "primary_n": 24,
            "sensitivity_n": 21,
            "sensitivity_excluded": list(FLAGGED),
            "val_ids": val_ids,
            "center_counts": dict(Counter(
                pd.read_csv(cfg_c["paths"]["manifest_csv"]).set_index("patient_id").loc[val_ids, "center"]
            )),
            "centers": ["A", "C"],
            "anatomy": "HN",
            "split": cfg_c["split"]["output"],
        },
        "tissue_thresholds": TISSUE_REGION_THRESHOLDS,
        "bone_classification": {
            "threshold_hu": 200.0,
            "domain": "voxels inside patient mask",
            "note": "mask_accuracy is threshold bone/non-bone voxel accuracy, not general CT accuracy",
        },
        "storage_preflight_ok": bool(pf.ok),
        "command": " ".join(sys.argv),
    }
    (out / "artifacts" / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    manifest = pd.read_csv(cfg_c["paths"]["manifest_csv"])

    # --- 2.5D full val inference ---
    print(json.dumps({"phase": "infer_2p5d", "n": len(val_ids)}, indent=2))
    cand_rows, cand_vols = evaluate_patients(
        model_key="unet_2p5d",
        cfg=cfg_c,
        ckpt=cand_ckpt,
        patient_ids=val_ids,
        manifest=manifest,
        device=device,
        cache_pred=out / "prediction_cache",
        keep_volumes=True,
    )

    # --- V1 qualitative re-infer for selected patients only ---
    print(json.dumps({"phase": "infer_v1_qualitative", "n": len(pick_ids)}, indent=2))
    _, v1_vols = evaluate_patients(
        model_key="v1_2d",
        cfg=cfg_v1,
        ckpt=v1_ckpt,
        patient_ids=pick_ids,
        manifest=manifest,
        device=device,
        cache_pred=out / "prediction_cache",
        keep_volumes=True,
    )

    all_rows = v1_rows.to_dict("records") + cand_rows
    df = pd.DataFrame(all_rows)
    df.to_csv(out / "patient_metrics_n24.csv", index=False)
    df[~df["patient_id"].isin(FLAGGED)].to_csv(out / "patient_metrics_sensitivity_n21.csv", index=False)

    summaries: dict[str, Any] = {}
    for name in ("v1_2d", "unet_2p5d"):
        sub = df[df.model == name]
        primary = sub.to_dict("records")
        sens = sub[~sub.patient_id.isin(FLAGGED)].to_dict("records")
        summaries[name] = {
            "primary_n24": _summarize(primary, METRIC_KEYS),
            "sensitivity_n21": _summarize(sens, METRIC_KEYS),
            "center_counts": dict(Counter(sub["center"].astype(str))),
        }

    def deltas(cohort: str) -> dict[str, Any]:
        out_d: dict[str, Any] = {}
        for k in METRIC_KEYS:
            b = summaries["v1_2d"][cohort].get(k, {}).get("mean")
            c = summaries["unet_2p5d"][cohort].get(k, {}).get("mean")
            if b is None or c is None:
                continue
            out_d[k] = {"v1": b, "unet_2p5d": c, "delta_candidate_minus_v1": float(c - b)}
        return out_d

    deltas_primary = deltas("primary_n24")
    deltas_sens = deltas("sensitivity_n21")

    # --- paired bootstrap (library expects baseline/bone_weighted names) ---
    boot_df = df.copy()
    boot_df["model"] = boot_df["model"].map({"v1_2d": "baseline", "unet_2p5d": "bone_weighted"})
    # ensure dense + mask_dice present for bootstrap extras
    for extra in ("dense_hu500_mae_hu", "mask_dice", "ssim", "ms_ssim"):
        if extra not in boot_df.columns:
            raise RuntimeError(f"missing {extra} for bootstrap")

    # extend library paired table for extra metrics
    paired = build_paired_table(boot_df)
    # add extra metric deltas not in REQUIRED_METRICS
    base = boot_df[boot_df.model == "baseline"].set_index("patient_id")
    bone = boot_df[boot_df.model == "bone_weighted"].set_index("patient_id")
    for col in ("ssim", "ms_ssim", "dense_hu500_mae_hu", "mask_dice"):
        paired[f"baseline_{col}"] = [float(base.loc[pid, col]) for pid in paired["patient_id"]]
        paired[f"bone_weighted_{col}"] = [float(bone.loc[pid, col]) for pid in paired["patient_id"]]
        paired[f"delta_{col}"] = paired[f"bone_weighted_{col}"] - paired[f"baseline_{col}"]

    paired.to_csv(out / "paired_patient_deltas_n24.csv", index=False)
    paired_sens = paired[~paired["patient_id"].isin(FLAGGED)].copy()
    paired_sens.to_csv(out / "paired_patient_deltas_sensitivity_n21.csv", index=False)

    # Temporarily monkey-patch LOWER/HIGHER sets via metric list only — library already handles known keys
    # For dense_hu500 and mask_dice, mark improvement direction after the fact.
    boot_n24 = bootstrap_paired_differences(
        paired,
        metrics=BOOTSTRAP_METRICS,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        stratify_centers=True,
    )
    boot_n21 = bootstrap_paired_differences(
        paired_sens,
        metrics=BOOTSTRAP_METRICS,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        stratify_centers=True,
        center_counts={
            "A": int((paired_sens["center"] == "A").sum()),
            "C": int((paired_sens["center"] == "C").sum()),
        },
    )

    def _relabel_boot(block: dict[str, Any]) -> dict[str, Any]:
        outb = {
            "n_boot": block["n_boot"],
            "seed": block["seed"],
            "resampling": block["resampling"],
            "delta_definition": "candidate_2p5d - V1",
            "ci_caveat": (
                "Percentile 95% CIs describe sampling uncertainty in this validation cohort; "
                "they do not prove clinical benefit or external generalization."
            ),
            "metrics": {},
        }
        for key, m in block["metrics"].items():
            direction = m["improvement_direction"].replace("bone_weighted", "candidate_2p5d")
            if key == "dense_hu500_mae_hu":
                direction = "negative_delta_favours_candidate_2p5d"
            elif key == "mask_dice":
                direction = "positive_delta_favours_candidate_2p5d"
            outb["metrics"][key] = {
                "v1_mean": m["baseline_mean"],
                "unet_2p5d_mean": m["bone_weighted_mean"],
                "delta_mean_candidate_minus_v1": m["delta_mean_bone_minus_baseline"],
                "n_patients": m["n_patients"],
                "ci95_percentile": m["ci95_percentile"],
                "bootstrap_improvement_proportion": m["bootstrap_improvement_proportion"],
                "improvement_direction": direction,
                "note": m["note"],
            }
            # fix improvement proportion for extras
            if key == "dense_hu500_mae_hu":
                # recompute from CI not available; leave library value if in LOWER; else set nan
                if key not in LOWER_IS_BETTER:
                    d = m["delta_mean_bone_minus_baseline"]
                    outb["metrics"][key]["bootstrap_improvement_proportion"] = None
                    outb["metrics"][key]["point_delta"] = d
            if key == "mask_dice" and key not in HIGHER_IS_BETTER:
                outb["metrics"][key]["bootstrap_improvement_proportion"] = None
        return outb

    # Fix improvement fractions for metrics outside library sets by recomputing quickly
    def _fix_extra_props(paired_tbl: pd.DataFrame, relabeled: dict[str, Any]) -> None:
        rng = np.random.default_rng(int(args.seed))
        n_boot = int(args.n_boot)
        by_center = {
            c: paired_tbl.loc[paired_tbl["center"].astype(str) == c, "patient_id"].astype(str).to_numpy()
            for c in ("A", "C")
        }
        counts = {c: len(by_center[c]) for c in by_center}
        parts = [rng.choice(by_center[c], size=(n_boot, counts[c]), replace=True) for c in ("A", "C")]
        draws = np.concatenate(parts, axis=1)
        idx = paired_tbl.set_index("patient_id")
        for key, lower_better in (("dense_hu500_mae_hu", True), ("mask_dice", False)):
            delta_map = idx[f"delta_{key}"].to_dict()
            boot_means = np.array(
                [float(np.mean([delta_map[pid] for pid in draws[i]])) for i in range(n_boot)],
                dtype=np.float64,
            )
            lo, hi = np.percentile(boot_means, [2.5, 97.5])
            relabeled["metrics"][key]["ci95_percentile"] = {"low": float(lo), "high": float(hi)}
            if lower_better:
                relabeled["metrics"][key]["bootstrap_improvement_proportion"] = float(np.mean(boot_means < 0))
            else:
                relabeled["metrics"][key]["bootstrap_improvement_proportion"] = float(np.mean(boot_means > 0))

    boot_n24_r = _relabel_boot(boot_n24)
    boot_n21_r = _relabel_boot(boot_n21)
    _fix_extra_props(paired, boot_n24_r)
    _fix_extra_props(paired_sens, boot_n21_r)

    (out / "bootstrap_primary_n24.json").write_text(json.dumps(boot_n24_r, indent=2), encoding="utf-8")
    (out / "bootstrap_sensitivity_n21.json").write_text(json.dumps(boot_n21_r, indent=2), encoding="utf-8")

    # --- acceptance gates (primary n=24) ---
    m = boot_n24_r["metrics"]
    mae = m["mae_hu"]
    soft = m["soft_mae_hu"]
    air = m["air_mae_hu"]
    bone = m["bone_mae_hu"]
    gates = {
        "overall_mae": _gate_overall_mae(
            mae["delta_mean_candidate_minus_v1"],
            mae["ci95_percentile"]["low"],
            mae["ci95_percentile"]["high"],
        ),
        "soft_tissue": _gate_tissue(
            "soft-tissue MAE",
            soft["delta_mean_candidate_minus_v1"],
            soft["ci95_percentile"]["low"],
            soft["ci95_percentile"]["high"],
            3.0,
        ),
        "air": _gate_tissue(
            "air MAE",
            air["delta_mean_candidate_minus_v1"],
            air["ci95_percentile"]["low"],
            air["ci95_percentile"]["high"],
            5.0,
        ),
        "bone": {
            **_gate_tissue(
                "bone MAE",
                bone["delta_mean_candidate_minus_v1"],
                bone["ci95_percentile"]["low"],
                bone["ci95_percentile"]["high"],
                10.0,
            ),
            "note": (
                "Full fail also requires clearly worse bone-window qualitative review; "
                "see figures and narrative recommendation."
            ),
        },
        "slice_val_mae_not_used_for_promotion": {
            "status": "pass",
            "reason": "Decision uses native-volume patient-equal metrics, not slice-equal train val MAE",
        },
    }

    # --- qualitative figures ---
    fig_meta: list[dict[str, Any]] = []
    for pick in selection["picks"]:
        pid = pick["patient_id"]
        case = manifest.loc[manifest.patient_id == pid].iloc[0]
        center = str(case["center"])
        meta = save_comparison_figure(
            pid=pid,
            center=center,
            criterion=pick["criterion"],
            mr=cand_vols[pid]["mr"],
            gt=cand_vols[pid]["gt"],
            v1=v1_vols[pid]["pred"],
            cand=cand_vols[pid]["pred"],
            mask=cand_vols[pid]["mask"],
            out_path=out / "figures" / f"{center}_{pid}_{pick['criterion'][:40]}.png",
            flagged=pid in FLAGGED,
        )
        fig_meta.append(meta)

    (out / "selection.json").write_text(
        json.dumps(
            {
                "reused_from": str(args.selection_json),
                "rule_note": (
                    "Reused prior V1 phase-4 qualitative selection (model-independent vs Pix2Pix). "
                    "Not re-picked based on 2.5D appearance."
                ),
                "picks": selection["picks"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    master_rows = []
    for name, label in (("v1_2d", "frozen_v1_2d"), ("unet_2p5d", "unet_2p5d")):
        row = {"model": label}
        for k in METRIC_KEYS:
            row[k] = summaries[name]["primary_n24"].get(k, {}).get("mean")
        master_rows.append(row)
    pd.DataFrame(master_rows).to_csv(out / "master_cohort_means_n24.csv", index=False)

    summary_payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "test_set_evaluated": False,
        "training_launched": False,
        "summaries": summaries,
        "deltas_primary_n24": deltas_primary,
        "deltas_sensitivity_n21": deltas_sens,
        "acceptance_gates_primary_n24": gates,
        "figures": fig_meta,
        "slice_equal_train_val_note": {
            "candidate_best_slice_mae_hu": float(cand_best["mae_hu"]),
            "candidate_best_slice_epoch": int(cand_best["epoch"]),
            "not_comparable_to_native_volume_patient_equal": True,
        },
        "prior_v1_reference_table_note": (
            "Previously reported V1 means (MAE 129.77 etc.) are prior reference values; "
            "measured V1 means in this report come from the reused phase-4 CSV."
        ),
    }
    (out / "summary_metrics.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "out": str(out),
                "primary_mae_delta": deltas_primary.get("mae_hu"),
                "gates": {k: v["status"] for k, v in gates.items()},
                "n_figures": len(fig_meta),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
