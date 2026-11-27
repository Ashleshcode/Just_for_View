#!/usr/bin/env python
"""Offline model-selection analysis from saved validation metrics only.

No training, inference, or test-set evaluation.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "reports" / "final_model_selection_analysis_2026-10-18"
FLAGGED = ("REDACTED_CASE_ID", "REDACTED_CASE_ID", "REDACTED_CASE_ID")
N_BOOT = 10_000
SEED = 42

# Native patient-level sources (validation only)
SOURCES = {
    "baseline_vs_unet": ROOT
    / "outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42/reports/phase4_bone_and_visuals/patient_bone_metrics_n24.csv",
    "bone_weighted": ROOT
    / "outputs/reports/bone_weighted_validation_comparison/patient_metrics.csv",
    "adaptive": ROOT
    / "outputs/reports/adaptive_tissue_weighting/native_val_adaptive/patient_metrics.csv",
    "dense": ROOT
    / "outputs/reports/adaptive_tissue_weighting/native_val_dense_aux_l015/patient_metrics.csv",
    "dense_bone_gap": ROOT
    / "outputs/reports/adaptive_tissue_weighting/dense_aux_l015_bone_gap/per_patient_all_models.csv",
}

RUNS = {
    "baseline": {
        "run": "outputs/runs/20261009_084905_pix2pix_256_hn_seed42",
        "config": "configs/pix2pix_256.yaml",
        "best_epoch": 70,
    },
    "bone_weighted": {
        "run": "outputs/runs/20261010_082006_pix2pix_256_hn_bonew2_seed42",
        "config": "configs/pix2pix_256_hn_bonew2.yaml",
        "best_epoch": 71,
    },
    "adaptive": {
        "run": "outputs/runs/20261011_074500_pix2pix_256_hn_adaptive_tissue_review75_seed42",
        "config": "configs/pix2pix_256_hn_adaptive_tissue_review75.yaml",
        "best_epoch": 61,
    },
    "dense_aux_l015": {
        "run": "outputs/runs/20261012_075845_pix2pix_256_hn_dense_aux_l015_seed42",
        "config": "configs/pix2pix_256_hn_dense_bone_aux_l015.yaml",
        "best_epoch": 68,
    },
    "unet_l1_ssim": {
        "run": "outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42",
        "config": "configs/unet_l1_ssim_256_hn_seed42.yaml",
        "best_epoch": 72,
    },
}

METRIC_KEYS = [
    "mae_hu",
    "rmse_hu",
    "ssim",
    "ms_ssim",
    "soft_mae_hu",
    "air_mae_hu",
    "bone_mae_hu",
    "bone_signed_mean_hu",
    "dense_hu500_mae_hu",
    "mask_precision",
    "mask_recall",
    "mask_dice",
    "mask_specificity",
    "mask_accuracy",
]


def _mean_row(df: pd.DataFrame, model: str) -> dict[str, float]:
    sub = df.loc[df["model"] == model]
    out: dict[str, float] = {"n_patients": float(len(sub))}
    for k in METRIC_KEYS:
        if k in sub.columns:
            out[k] = float(pd.to_numeric(sub[k], errors="coerce").mean())
    return out


def bootstrap_paired(
    a: pd.DataFrame,
    b: pd.DataFrame,
    *,
    metrics: list[str],
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    """Patient-level paired percentile bootstrap for mean(b - a)."""
    a = a.set_index("patient_id")
    b = b.set_index("patient_id")
    ids = sorted(set(a.index.astype(str)) & set(b.index.astype(str)))
    if len(ids) < 2:
        raise ValueError("need paired patients")
    centers = a.loc[ids, "center"].astype(str)
    rng = np.random.default_rng(SEED)
    # Center-stratified draws matching cohort counts
    by_c = {c: [i for i in ids if centers.loc[i] == c] for c in sorted(centers.unique())}
    results: dict[str, Any] = {
        "label_a": label_a,
        "label_b": label_b,
        "n_patients": len(ids),
        "n_boot": N_BOOT,
        "seed": SEED,
        "method": "percentile_bootstrap_mean_paired_delta_center_stratified",
        "delta_definition": f"mean({label_b} - {label_a}) over patients",
        "metrics": {},
    }
    for metric in metrics:
        if metric not in a.columns or metric not in b.columns:
            continue
        delta_obs = float((b.loc[ids, metric].astype(float) - a.loc[ids, metric].astype(float)).mean())
        boots = np.empty(N_BOOT, dtype=np.float64)
        for t in range(N_BOOT):
            draw: list[str] = []
            for _c, pool in by_c.items():
                draw.extend(rng.choice(pool, size=len(pool), replace=True).tolist())
            d = b.loc[draw, metric].astype(float).to_numpy() - a.loc[draw, metric].astype(float).to_numpy()
            boots[t] = float(d.mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        results["metrics"][metric] = {
            "point_delta": delta_obs,
            "ci95": [float(lo), float(hi)],
            "ci_excludes_zero": bool(lo > 0 or hi < 0),
        }
    return results


def plot_convergence(run_rel: str, title: str, out_path: Path) -> None:
    vm = ROOT / run_rel / "val_metrics.csv"
    tm = ROOT / run_rel / "train_metrics.csv"
    if not vm.is_file():
        return
    val = pd.read_csv(vm)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(val["epoch"], val["mae_hu"], color="#1f4e79", lw=1.5)
    axes[0].set_title(f"{title}\nslice-val MAE (HU)")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("MAE (HU)")
    axes[0].grid(True, alpha=0.3)
    if tm.is_file():
        train = pd.read_csv(tm)
        ycol = "g_total" if "g_total" in train.columns else train.columns[1]
        axes[1].plot(train["epoch"], train[ycol], color="#8b4513", lw=1.5)
        axes[1].set_title(f"train {ycol}")
        axes[1].set_xlabel("epoch")
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    for _k, p in SOURCES.items():
        if not p.is_file():
            missing.append(str(p))

    # --- Build master means from verified CSVs ---
    master: dict[str, Any] = {}

    bu = pd.read_csv(SOURCES["baseline_vs_unet"])
    master["baseline"] = {
        "source": str(SOURCES["baseline_vs_unet"].relative_to(ROOT)),
        "means": _mean_row(bu, "baseline"),
        **RUNS["baseline"],
    }
    master["unet_l1_ssim"] = {
        "source": str(SOURCES["baseline_vs_unet"].relative_to(ROOT)),
        "means": _mean_row(bu, "unet_l1_ssim"),
        **RUNS["unet_l1_ssim"],
    }

    bw = pd.read_csv(SOURCES["bone_weighted"])
    # normalize model names if needed
    master["bone_weighted"] = {
        "source": str(SOURCES["bone_weighted"].relative_to(ROOT)),
        "means": _mean_row(bw, "bone_weighted"),
        **RUNS["bone_weighted"],
        "note": "dense_hu500 / bone Dice not in this native CSV",
    }

    ad = pd.read_csv(SOURCES["adaptive"])
    # adaptive file may be single-model
    if "model" not in ad.columns:
        ad = ad.copy()
        ad["model"] = "adaptive"
    master["adaptive"] = {
        "source": str(SOURCES["adaptive"].relative_to(ROOT)),
        "means": _mean_row(ad, "adaptive") if "adaptive" in set(ad["model"]) else {
            k: float(pd.to_numeric(ad[k], errors="coerce").mean())
            for k in METRIC_KEYS
            if k in ad.columns
        } | {"n_patients": float(len(ad))},
        **RUNS["adaptive"],
        "note": "dense_hu500 / mask Dice not in this native CSV",
    }

    dn = pd.read_csv(SOURCES["dense"])
    master["dense_aux_l015"] = {
        "source": str(SOURCES["dense"].relative_to(ROOT)),
        "means": _mean_row(dn, "dense_aux_l015"),
        **RUNS["dense_aux_l015"],
    }
    # Enrich dense/baseline bone dice + dense MAE from bone-gap if present
    gap = pd.read_csv(SOURCES["dense_bone_gap"])
    for model_key, gap_name in (("baseline", "baseline"), ("dense_aux_l015", "dense_aux_l015")):
        sub = gap.loc[gap["model"] == gap_name]
        if sub.empty:
            continue
        enrich = {}
        for src, dst in (
            ("dense_hu500_mae_hu", "dense_hu500_mae_hu"),
            ("mask_precision", "mask_precision"),
            ("mask_recall", "mask_recall"),
            ("mask_dice", "mask_dice"),
            ("mask_specificity", "mask_specificity"),
        ):
            if src in sub.columns:
                enrich[dst] = float(pd.to_numeric(sub[src], errors="coerce").mean())
        master[model_key].setdefault("bone_gap_enrichment", enrich)
        for k, v in enrich.items():
            master[model_key]["means"].setdefault(k, v)

    # Bone-gap dice for bone_weighted / adaptive from other gap file
    gap2 = ROOT / "outputs/reports/adaptive_tissue_weighting/bone_gap_diagnostic/per_patient_all_models.csv"
    if gap2.is_file():
        g2 = pd.read_csv(gap2)
        for model_key, gap_name in (("bone_weighted", "bone_weighted"), ("adaptive", "adaptive")):
            sub = g2.loc[g2["model"] == gap_name]
            if sub.empty:
                continue
            enrich = {}
            for src, dst in (
                ("mask_precision", "mask_precision"),
                ("mask_recall", "mask_recall"),
                ("mask_dice", "mask_dice"),
            ):
                if src in sub.columns:
                    enrich[dst] = float(pd.to_numeric(sub[src], errors="coerce").mean())
            master[model_key]["bone_gap_enrichment"] = enrich
            for k, v in enrich.items():
                master[model_key]["means"].setdefault(k, v)

    # --- Bootstraps ---
    boot: dict[str, Any] = {}
    base_u = bu.loc[bu.model == "baseline"]
    unet = bu.loc[bu.model == "unet_l1_ssim"]
    boot["baseline_vs_unet_l1_ssim_n24"] = bootstrap_paired(
        base_u,
        unet,
        metrics=["mae_hu", "rmse_hu", "soft_mae_hu", "air_mae_hu", "bone_mae_hu", "dense_hu500_mae_hu", "ssim"],
        label_a="baseline",
        label_b="unet_l1_ssim",
    )
    # sensitivity
    sens_ids = [i for i in base_u.patient_id.astype(str) if i not in FLAGGED]
    boot["baseline_vs_unet_l1_ssim_n21"] = bootstrap_paired(
        base_u.loc[base_u.patient_id.isin(sens_ids)],
        unet.loc[unet.patient_id.isin(sens_ids)],
        metrics=["mae_hu", "bone_mae_hu", "air_mae_hu", "soft_mae_hu"],
        label_a="baseline",
        label_b="unet_l1_ssim",
    )

    # dense native patient csv has both models
    if "model" in dn.columns and set(dn.model) >= {"baseline", "dense_aux_l015"}:
        boot["baseline_vs_dense_aux_l015_n24"] = bootstrap_paired(
            dn.loc[dn.model == "baseline"],
            dn.loc[dn.model == "dense_aux_l015"],
            metrics=["mae_hu", "rmse_hu", "soft_mae_hu", "air_mae_hu", "bone_mae_hu", "ssim"],
            label_a="baseline",
            label_b="dense_aux_l015",
        )
    # dense bone metrics from gap
    if set(gap.model) >= {"baseline", "dense_aux_l015"}:
        boot["baseline_vs_dense_aux_l015_bone_gap_n24"] = bootstrap_paired(
            gap.loc[gap.model == "baseline"],
            gap.loc[gap.model == "dense_aux_l015"],
            metrics=["bone_mae_hu", "dense_hu500_mae_hu", "mask_dice", "mask_recall"],
            label_a="baseline",
            label_b="dense_aux_l015",
        )

    # --- Convergence plots ---
    fig_dir = OUT / "figures"
    for key, meta in RUNS.items():
        plot_convergence(meta["run"], key, fig_dir / f"convergence_{key}.png")

    # Master table CSV
    rows = []
    for name, payload in master.items():
        row = {"model": name, **{k: payload["means"].get(k) for k in METRIC_KEYS}}
        row["source"] = payload.get("source")
        row["best_epoch"] = payload.get("best_epoch")
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "master_comparison_means_n24.csv", index=False)

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "test_set_used_for_selection": False,
        "primary_cohort": "validation n=24 patient-equal native-volume (or bone-gap where noted)",
        "sensitivity_excluded": list(FLAGGED),
        "missing_sources": missing,
        "master": master,
        "bootstrap": boot,
        "dense_bone_definition": "Reference CT voxels with HU >= 500 inside patient mask (dense_hu500_mae_hu)",
        "bone_mask_definition": "Patient-mask voxels with HU >= bone threshold (typically 200 HU); Dice/precision/recall are thresholded occupancy metrics, not general CT accuracy",
        "figures": sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in fig_dir.glob("*.png")),
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (OUT / "bootstrap_results.json").write_text(json.dumps(boot, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "missing": missing, "n_boot_comparisons": len(boot)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
