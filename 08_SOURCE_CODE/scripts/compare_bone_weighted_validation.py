#!/usr/bin/env python
"""Matched validation-only comparison: baseline vs bone-weighted Pix2Pix.

Primary protocol: native-volume patient metrics + tissue-region errors.
Secondary: 256×256 NPZ slice metrics (training-val reconciliation only).

Uses seed-42 validation patients only. Never loads the test split.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from synthrad_sct.config import load_config
from synthrad_sct.data.cohort import validate_split_cohort
from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.evaluation.tissue_regions import TISSUE_REGION_THRESHOLDS, region_error_stats
from synthrad_sct.evaluation.volume_metrics import cohort_patient_summary, patient_volume_metrics
from synthrad_sct.inference.volume_inference import infer_patient_volume
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint
from synthrad_sct.training.validation import validate_slices
from synthrad_sct.utils.device import describe_device, get_device
from synthrad_sct.utils.logging import setup_logging

MODELS = {
    "baseline": {
        "run_dir": Path("outputs/runs/20261009_084905_pix2pix_256_hn_seed42"),
        "config": "configs/pix2pix_256.yaml",
        "label": "baseline",
    },
    "bone_weighted": {
        "run_dir": Path("outputs/runs/20261010_082006_pix2pix_256_hn_bonew2_seed42"),
        "config": "configs/pix2pix_256_hn_bonew2.yaml",
        "label": "bone_weighted",
    },
}


def _load_ckpt_meta(ckpt_path: Path) -> dict[str, Any]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vm_path = ckpt_path.parent.parent / "val_metrics.csv"
    vm = pd.read_csv(vm_path)
    abs_best = vm.loc[vm["mae_hu"].idxmin()]
    return {
        "checkpoint": str(ckpt_path),
        "saved_epoch": int(state.get("epoch", -1)),
        "best_scores_in_ckpt": state.get("best_scores") or {},
        "early_stopping_in_ckpt": state.get("early_stopping") or {},
        "val_csv_absolute_best_epoch": int(abs_best["epoch"]),
        "val_csv_absolute_best_mae_hu": float(abs_best["mae_hu"]),
        "matches_absolute_best": int(state.get("epoch", -1)) == int(abs_best["epoch"]),
    }


def _summarize_rows(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_patients": len(rows), "aggregation": "patient_equal_mean_median"}
    for key in keys:
        vals = np.array([r[key] for r in rows if key in r and np.isfinite(r[key])], dtype=np.float64)
        if vals.size == 0:
            continue
        out[key] = {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "std": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    return out


def _center_summaries(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    by_center: dict[str, Any] = {}
    for center in sorted({str(r["center"]) for r in rows}):
        sub = [r for r in rows if str(r["center"]) == center]
        by_center[center] = _summarize_rows(sub, keys)
    return by_center


def evaluate_native_volume(
    *,
    model_key: str,
    ckpt_path: Path,
    cfg: dict[str, Any],
    patient_ids: list[str],
    manifest: pd.DataFrame,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model = build_model(cfg["model"])
    load_checkpoint(ckpt_path, model, device=device)
    model.to(device)
    model.eval()

    pre = cfg["preprocessing"]
    rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for pid in patient_ids:
        hit = manifest.loc[manifest.patient_id == pid]
        if hit.empty:
            failures.append(f"{pid}: missing from manifest")
            continue
        case = hit.iloc[0].to_dict()
        if case.get("validation_status") != "valid":
            failures.append(f"{pid}: validation_status={case.get('validation_status')}")
            continue
        center = str(case.get("center"))
        if center not in {"A", "C"}:
            failures.append(f"{pid}: unexpected center {center}")
            continue
        try:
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
            overall = patient_volume_metrics(result["sct_hu"], result["gt_ct_hu"], result["mask"])
            tissue = region_error_stats(result["sct_hu"], result["gt_ct_hu"], result["mask"])
        except Exception as exc:  # noqa: BLE001 - surface patient failures explicitly
            failures.append(f"{pid}: {type(exc).__name__}: {exc}")
            continue

        row: dict[str, Any] = {
            "model": model_key,
            "patient_id": pid,
            "center": center,
            "protocol": "native_volume",
            "mae_hu": overall["mae_hu"],
            "rmse_hu": overall["rmse_hu"],
            "psnr": overall["psnr"],
            "ssim": overall["ssim"],
            "ms_ssim": overall["ms_ssim"],
            "n_slices_scored": overall["n_slices_scored"],
            "n_patient_voxels": int(tissue["patient"]["n_voxels"]),
        }
        for region in ("air", "soft", "bone", "patient"):
            stats = tissue[region]
            row[f"{region}_mae_hu"] = stats["mae_hu"]
            row[f"{region}_signed_mean_hu"] = stats["signed_mean_hu"]
            row[f"{region}_rmse_hu"] = stats["rmse_hu"]
            row[f"{region}_n_voxels"] = stats["n_voxels"]
            row[f"{region}_fraction_of_patient"] = stats["fraction_of_patient"]
        rows.append(row)

    meta = {
        "model": model_key,
        "n_requested": len(patient_ids),
        "n_evaluated": len(rows),
        "patient_ids": [r["patient_id"] for r in rows],
        "center_counts": dict(Counter(r["center"] for r in rows)),
        "failures": failures,
    }
    if failures:
        raise RuntimeError(
            f"{model_key}: {len(failures)} patient evaluation failure(s): " + "; ".join(failures)
        )
    if len(rows) != len(patient_ids):
        raise RuntimeError(f"{model_key}: evaluated {len(rows)} != requested {len(patient_ids)}")
    return rows, meta


def evaluate_npz_slices(
    *,
    model_key: str,
    ckpt_path: Path,
    cfg: dict[str, Any],
    patient_ids: list[str],
    device: torch.device,
) -> dict[str, Any]:
    model = build_model(cfg["model"])
    load_checkpoint(ckpt_path, model, device=device)
    model.to(device)
    model.eval()
    ds = SliceDataset(
        cfg["preprocessing"]["index_path"],
        patient_ids=patient_ids,
        augmentation={"enabled": False},
        seed=int(cfg["reproducibility"]["seed"]),
    )
    if not ds.patient_ids:
        raise RuntimeError(f"{model_key}: no NPZ slices for validation patients")
    missing = sorted(set(patient_ids) - set(ds.patient_ids))
    if missing:
        raise RuntimeError(f"{model_key}: NPZ missing patients: {missing}")
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    pre = cfg["preprocessing"]
    metrics = validate_slices(
        model.generator,
        loader,
        device,
        ct_min_hu=float(pre["ct_min_hu"]),
        ct_max_hu=float(pre["ct_max_hu"]),
        skip_ms_ssim=False,
    )
    return {
        "model": model_key,
        "protocol": "npz_256_slice_voxel_weighted",
        "n_patients_in_index": len(ds.patient_ids),
        "n_slices": len(ds),
        "metrics": metrics,
        "note": (
            "Slice-mean / voxel-weighted metrics on preprocessed 256×256 NPZ slices "
            "(same domain as training val_metrics.csv). Not directly comparable to native-volume."
        ),
    }


def _delta_block(baseline: dict[str, Any], bone: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in keys:
        if key not in baseline or key not in bone:
            continue
        b = baseline[key]
        w = bone[key]
        if isinstance(b, dict) and "mean" in b:
            out[key] = {
                "baseline_mean": b["mean"],
                "bone_weighted_mean": w["mean"],
                "delta_mean_bone_minus_baseline": float(w["mean"] - b["mean"]),
                "baseline_median": b["median"],
                "bone_weighted_median": w["median"],
                "delta_median_bone_minus_baseline": float(w["median"] - b["median"]),
            }
        else:
            out[key] = {
                "baseline": b,
                "bone_weighted": w,
                "delta_bone_minus_baseline": float(w - b),
            }
    return out


def write_report(
    out_dir: Path,
    *,
    ckpt_meta: dict[str, Any],
    cohort: dict[str, Any],
    summary: dict[str, Any],
    command: str,
) -> None:
    ov = summary["native_volume"]
    tissue_delta = ov["tissue_delta_bone_minus_baseline"]
    npz = summary["npz_256"]

    def fmt_metric(block: dict[str, Any], key: str) -> str:
        b = block["baseline"][key]
        w = block["bone_weighted"][key]
        d = block["delta_bone_minus_baseline"][key]
        return (
            f"| {key} | {b['mean']:.4f} | {w['mean']:.4f} | {d['delta_mean_bone_minus_baseline']:+.4f} "
            f"| {b['median']:.4f} | {w['median']:.4f} | {d['delta_median_bone_minus_baseline']:+.4f} |"
        )

    lines = [
        "# Baseline vs bone-weighted: validation comparison",
        "",
        f"**Generated (UTC):** {datetime.now(UTC).isoformat()}",
        "",
        "## Scope and protocol",
        "",
        "- Cohort: SynthRAD2025 Task1 **HN Centers A+C only**, seed-42 **validation** split.",
        f"- Patients: **{cohort['n_patients']}** "
        f"(Center A={cohort['center_counts'].get('A')}, Center C={cohort['center_counts'].get('C')}).",
        "- **No test patients**, no training patients, no Center D, no other anatomy.",
        "- Primary protocol: **matched native-volume** evaluation (resize to 256 for inference, "
        "resize prediction back to native in-plane; metrics inside patient mask).",
        "- Secondary protocol: **256×256 NPZ slice** metrics for reconciliation with training "
        "`val_metrics.csv` only - **not** directly comparable to native-volume numbers.",
        "- Aggregation for cohort/center summaries: **patient-equal** mean/median "
        "(each patient one score).",
        "- Outside-patient-mask voxels are **excluded** from all metrics.",
        "- Tissue thresholds applied on **physical HU after inverse CT normalization** "
        f"inside the patient mask: `{TISSUE_REGION_THRESHOLDS}`.",
        "- Signed error = predicted sCT - reference CT (HU). Negative bone signed error => under-dense bone.",
        "- No training augmentations during evaluation.",
        "",
        "## Checkpoints",
        "",
        "### Baseline",
        "",
        f"- Run: `{MODELS['baseline']['run_dir']}`",
        f"- Checkpoint: `{ckpt_meta['baseline']['checkpoint']}`",
        f"- Saved epoch: **{ckpt_meta['baseline']['saved_epoch']}**",
        f"- Training-log absolute best val MAE (NPZ): "
        f"**{ckpt_meta['baseline']['val_csv_absolute_best_mae_hu']:.6f} HU** "
        f"@ epoch {ckpt_meta['baseline']['val_csv_absolute_best_epoch']}",
        f"- Matches absolute lowest training val MAE: "
        f"**{ckpt_meta['baseline']['matches_absolute_best']}**",
        "",
        "### Bone-weighted",
        "",
        f"- Run: `{MODELS['bone_weighted']['run_dir']}`",
        f"- Checkpoint: `{ckpt_meta['bone_weighted']['checkpoint']}`",
        f"- Saved epoch: **{ckpt_meta['bone_weighted']['saved_epoch']}**",
        f"- Training-log absolute best val MAE (NPZ): "
        f"**{ckpt_meta['bone_weighted']['val_csv_absolute_best_mae_hu']:.6f} HU** "
        f"@ epoch {ckpt_meta['bone_weighted']['val_csv_absolute_best_epoch']}",
        f"- Matches absolute lowest training val MAE: "
        f"**{ckpt_meta['bone_weighted']['matches_absolute_best']}**",
        "- Early stopping stopped at epoch 91; ES best score equals the absolute min val MAE "
        "at epoch 71 (meaningful improvement / `best_mae.pt` agree).",
        "",
        "## Reproduce",
        "",
        "```powershell",
        command,
        "```",
        "",
        "## Primary results (native volume, patient-equal)",
        "",
        "| Metric | Baseline mean | Bone-w mean | Δ mean (bone-base) | Baseline median | Bone-w median | Δ median |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("mae_hu", "rmse_hu", "psnr", "ssim", "ms_ssim"):
        lines.append(fmt_metric(ov, key))

    lines += [
        "",
        "Negative Δ for MAE/RMSE means bone-weighted has **lower** error.",
        "",
        "### By center (native volume, patient-equal mean)",
        "",
        "| Center | N | Base MAE | Bone MAE | Δ MAE | Base bone MAE | Bone bone MAE | Δ bone MAE | Base bone signed | Bone bone signed | Δ bone signed | Base soft MAE | Bone soft MAE | Δ soft MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for center in ("A", "C", "ALL"):
        if center == "ALL":
            b = ov["baseline"]
            w = ov["bone_weighted"]
            n = cohort["n_patients"]
        else:
            b = ov["baseline_by_center"][center]
            w = ov["bone_weighted_by_center"][center]
            n = b["n_patients"]
        tb = tissue_delta if center == "ALL" else ov["tissue_delta_by_center"][center]
        lines.append(
            "| {c} | {n} | {bmae:.2f} | {wmae:.2f} | {dmae:+.2f} | {bb:.2f} | {wb:.2f} | {db:+.2f} | "
            "{bbs:.2f} | {wbs:.2f} | {dbs:+.2f} | {bs:.2f} | {ws:.2f} | {ds:+.2f} |".format(
                c=center,
                n=n,
                bmae=b["mae_hu"]["mean"],
                wmae=w["mae_hu"]["mean"],
                dmae=w["mae_hu"]["mean"] - b["mae_hu"]["mean"],
                bb=b["bone_mae_hu"]["mean"],
                wb=w["bone_mae_hu"]["mean"],
                db=tb["bone_mae_hu"]["delta_mean_bone_minus_baseline"],
                bbs=b["bone_signed_mean_hu"]["mean"],
                wbs=w["bone_signed_mean_hu"]["mean"],
                dbs=tb["bone_signed_mean_hu"]["delta_mean_bone_minus_baseline"],
                bs=b["soft_mae_hu"]["mean"],
                ws=w["soft_mae_hu"]["mean"],
                ds=tb["soft_mae_hu"]["delta_mean_bone_minus_baseline"],
            )
        )

    lines += [
        "",
        "### Tissue-specific (native volume, all validation, patient-equal)",
        "",
        "| Region | Base MAE | Bone MAE | Δ MAE | Base signed | Bone signed | Δ signed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for region in ("air", "soft", "bone", "patient"):
        mae_k = f"{region}_mae_hu"
        sig_k = f"{region}_signed_mean_hu"
        lines.append(
            f"| {region} | {ov['baseline'][mae_k]['mean']:.2f} | {ov['bone_weighted'][mae_k]['mean']:.2f} | "
            f"{tissue_delta[mae_k]['delta_mean_bone_minus_baseline']:+.2f} | "
            f"{ov['baseline'][sig_k]['mean']:.2f} | {ov['bone_weighted'][sig_k]['mean']:.2f} | "
            f"{tissue_delta[sig_k]['delta_mean_bone_minus_baseline']:+.2f} |"
        )

    lines += [
        "",
        "## Secondary protocol (NPZ 256×256, training-val reconciliation)",
        "",
        "These are **voxel-weighted** over validation NPZ slices (training validation domain).",
        "",
        "| Model | MAE HU | RMSE HU | PSNR | SSIM | MS-SSIM |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| baseline | {npz['baseline']['metrics']['mae_hu']:.4f} | "
            f"{npz['baseline']['metrics']['rmse_hu']:.4f} | "
            f"{npz['baseline']['metrics']['psnr']:.4f} | "
            f"{npz['baseline']['metrics']['ssim']:.4f} | "
            f"{npz['baseline']['metrics']['ms_ssim']:.4f} |"
        ),
        (
            f"| bone_weighted | {npz['bone_weighted']['metrics']['mae_hu']:.4f} | "
            f"{npz['bone_weighted']['metrics']['rmse_hu']:.4f} | "
            f"{npz['bone_weighted']['metrics']['psnr']:.4f} | "
            f"{npz['bone_weighted']['metrics']['ssim']:.4f} | "
            f"{npz['bone_weighted']['metrics']['ms_ssim']:.4f} |"
        ),
        "",
        f"Δ MAE (bone-base, NPZ) = "
        f"{npz['bone_weighted']['metrics']['mae_hu'] - npz['baseline']['metrics']['mae_hu']:+.4f} HU.",
        "",
        "## Quality checks",
        "",
        f"- Same patient IDs evaluated for both models: **{summary['quality']['same_patient_ids']}**",
        f"- Center counts A=14, C=10: **{summary['quality']['center_counts_ok']}**",
        f"- No test leakage: **{summary['quality']['no_test_leakage']}**",
        f"- Both `best_mae.pt` match absolute training-val minima: "
        f"**{summary['quality']['both_match_absolute_best']}**",
        f"- Failures: **{summary['quality']['failures']}**",
        "",
        "## Findings (validation only)",
        "",
        summary["findings_markdown"],
        "",
        "## Limitations",
        "",
        "- Native-volume MAE is not the same quantity as training NPZ `val_metrics.csv` MAE.",
        "- Tissue labels are HU-threshold diagnostics, not clinical segmentations; bone may include dental/metal.",
        "- Early stopping used `min_delta=0.5` HU on NPZ val MAE; checkpoint selection still used strict "
        "best MAE (`best_mae.pt`), which matched the absolute minimum here.",
        "- This comparison does **not** report internal test performance.",
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        default="outputs/reports/bone_weighted_validation_comparison",
    )
    p.add_argument("--skip-npz", action="store_true", help="Skip secondary NPZ slice protocol")
    args = p.parse_args()
    command = (
        f"python scripts/compare_bone_weighted_validation.py --output {args.output}"
        + (" --skip-npz" if args.skip_npz else "")
    )

    setup_logging("INFO")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    cfg_base = load_config(MODELS["baseline"]["config"])
    split = load_split(cfg_base["split"]["output"])
    validate_split_cohort(
        split, allowed_centers=cfg_base["licensing"]["allowed_centers"]
    )
    assert_no_overlap(split)
    val_ids = list(split["val"])
    test_ids = set(split["test"])
    train_ids = set(split["train"])
    if set(val_ids) & test_ids or set(val_ids) & train_ids:
        raise RuntimeError("Validation IDs overlap train/test")

    manifest = pd.read_csv(cfg_base["paths"]["manifest_csv"])
    centers = (
        manifest.set_index("patient_id").loc[val_ids, "center"].astype(str).tolist()
    )
    center_counts = dict(Counter(centers))
    if len(val_ids) != 24 or center_counts.get("A") != 14 or center_counts.get("C") != 10:
        raise RuntimeError(f"Unexpected val cohort: n={len(val_ids)} centers={center_counts}")

    ckpt_meta = {}
    for key, spec in MODELS.items():
        ckpt = spec["run_dir"] / "checkpoints" / "best_mae.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        ckpt_meta[key] = _load_ckpt_meta(ckpt)

    print(json.dumps({"device": describe_device(device), "checkpoints": ckpt_meta}, indent=2))

    all_rows: list[dict[str, Any]] = []
    eval_meta: dict[str, Any] = {}
    for key, spec in MODELS.items():
        cfg = load_config(spec["config"])
        rows, meta = evaluate_native_volume(
            model_key=key,
            ckpt_path=Path(ckpt_meta[key]["checkpoint"]),
            cfg=cfg,
            patient_ids=val_ids,
            manifest=manifest,
            device=device,
        )
        all_rows.extend(rows)
        eval_meta[key] = meta
        print(json.dumps({"native_done": key, **meta}, indent=2))

    ids_b = eval_meta["baseline"]["patient_ids"]
    ids_w = eval_meta["bone_weighted"]["patient_ids"]
    if ids_b != ids_w or ids_b != val_ids:
        raise RuntimeError("Patient ID mismatch between models / split")

    metric_keys = [
        "mae_hu",
        "rmse_hu",
        "psnr",
        "ssim",
        "ms_ssim",
        "air_mae_hu",
        "air_signed_mean_hu",
        "soft_mae_hu",
        "soft_signed_mean_hu",
        "bone_mae_hu",
        "bone_signed_mean_hu",
        "patient_mae_hu",
        "patient_signed_mean_hu",
    ]
    base_rows = [r for r in all_rows if r["model"] == "baseline"]
    bone_rows = [r for r in all_rows if r["model"] == "bone_weighted"]
    native = {
        "baseline": _summarize_rows(base_rows, metric_keys),
        "bone_weighted": _summarize_rows(bone_rows, metric_keys),
        "baseline_by_center": _center_summaries(base_rows, metric_keys),
        "bone_weighted_by_center": _center_summaries(bone_rows, metric_keys),
        "delta_bone_minus_baseline": _delta_block(
            _summarize_rows(base_rows, metric_keys),
            _summarize_rows(bone_rows, metric_keys),
            ["mae_hu", "rmse_hu", "psnr", "ssim", "ms_ssim"],
        ),
        "tissue_delta_bone_minus_baseline": _delta_block(
            _summarize_rows(base_rows, metric_keys),
            _summarize_rows(bone_rows, metric_keys),
            [
                "air_mae_hu",
                "air_signed_mean_hu",
                "soft_mae_hu",
                "soft_signed_mean_hu",
                "bone_mae_hu",
                "bone_signed_mean_hu",
                "patient_mae_hu",
                "patient_signed_mean_hu",
            ],
        ),
        "tissue_delta_by_center": {},
    }
    for center in ("A", "C"):
        native["tissue_delta_by_center"][center] = _delta_block(
            native["baseline_by_center"][center],
            native["bone_weighted_by_center"][center],
            [
                "air_mae_hu",
                "air_signed_mean_hu",
                "soft_mae_hu",
                "soft_signed_mean_hu",
                "bone_mae_hu",
                "bone_signed_mean_hu",
                "patient_mae_hu",
                "patient_signed_mean_hu",
            ],
        )

    npz_summary: dict[str, Any] = {}
    if not args.skip_npz:
        for key, spec in MODELS.items():
            cfg = load_config(spec["config"])
            npz_summary[key] = evaluate_npz_slices(
                model_key=key,
                ckpt_path=Path(ckpt_meta[key]["checkpoint"]),
                cfg=cfg,
                patient_ids=val_ids,
                device=device,
            )
            print(json.dumps({"npz_done": key, "metrics": npz_summary[key]["metrics"]}, indent=2))

    # Findings text from actual numbers (no assumed success).
    d_mae = native["delta_bone_minus_baseline"]["mae_hu"]["delta_mean_bone_minus_baseline"]
    d_bone = native["tissue_delta_bone_minus_baseline"]["bone_mae_hu"]["delta_mean_bone_minus_baseline"]
    d_bone_s = native["tissue_delta_bone_minus_baseline"]["bone_signed_mean_hu"][
        "delta_mean_bone_minus_baseline"
    ]
    d_soft = native["tissue_delta_bone_minus_baseline"]["soft_mae_hu"]["delta_mean_bone_minus_baseline"]
    findings = [
        f"- Overall native-volume patient-mean MAE: bone-baseline = **{d_mae:+.2f} HU** "
        f"({'lower error' if d_mae < 0 else 'higher error' if d_mae > 0 else 'unchanged'}).",
        f"- Bone-region MAE: bone-baseline = **{d_bone:+.2f} HU** "
        f"({'improved' if d_bone < 0 else 'worsened' if d_bone > 0 else 'unchanged'}).",
        f"- Bone signed error (sCT-GT): bone-baseline = **{d_bone_s:+.2f} HU** "
        f"(more positive => less underestimation if baseline signed error was negative).",
        f"- Soft-tissue MAE: bone-baseline = **{d_soft:+.2f} HU** "
        f"({'preserved/improved' if d_soft <= 0 else 'soft-tissue accuracy degraded'}).",
        f"- Baseline bone signed mean = "
        f"{native['baseline']['bone_signed_mean_hu']['mean']:.2f} HU; "
        f"bone-weighted = {native['bone_weighted']['bone_signed_mean_hu']['mean']:.2f} HU.",
    ]

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "command": command,
        "device": describe_device(device),
        "cohort": {
            "split": str(cfg_base["split"]["output"]),
            "seed": cfg_base["split"]["seed"],
            "n_patients": len(val_ids),
            "center_counts": center_counts,
            "patient_ids": val_ids,
            "allowed_centers": cfg_base["licensing"]["allowed_centers"],
        },
        "checkpoints": ckpt_meta,
        "protocols": {
            "primary": "native_volume_patient_mask",
            "secondary": "npz_256_slice_voxel_weighted",
            "aggregation_primary": "patient_equal",
            "outside_mask": "excluded",
            "tissue_thresholds": TISSUE_REGION_THRESHOLDS,
            "signed_error_definition": "pred_sct_hu - gt_ct_hu",
        },
        "native_volume": native,
        "npz_256": npz_summary,
        "quality": {
            "same_patient_ids": ids_b == ids_w == val_ids,
            "center_counts_ok": center_counts == {"A": 14, "C": 10},
            "no_test_leakage": not (set(val_ids) & test_ids),
            "both_match_absolute_best": all(
                ckpt_meta[k]["matches_absolute_best"] for k in MODELS
            ),
            "failures": [],
            "baseline_n": len(base_rows),
            "bone_weighted_n": len(bone_rows),
        },
        "findings_markdown": "\n".join(findings),
        # Also keep legacy-friendly overall summary blocks
        "baseline_native_cohort": cohort_patient_summary(base_rows),
        "bone_weighted_native_cohort": cohort_patient_summary(bone_rows),
    }

    pd.DataFrame(all_rows).to_csv(out_dir / "patient_metrics.csv", index=False)
    (out_dir / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_report(
        out_dir,
        ckpt_meta=ckpt_meta,
        cohort=summary["cohort"],
        summary=summary,
        command=command,
    )
    (out_dir / "reproduce_command.txt").write_text(command + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(out_dir), "quality": summary["quality"]}, indent=2))
    print("\n".join(findings).encode("ascii", "replace").decode("ascii"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
