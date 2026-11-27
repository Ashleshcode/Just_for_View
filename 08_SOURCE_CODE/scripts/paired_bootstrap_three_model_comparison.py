#!/usr/bin/env python
"""Paired center-stratified bootstrap: baseline vs bonew2 vs adaptive (val only).

Reads existing native-volume patient_metrics CSVs. Does not train or re-infer.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthrad_sct.data.splitting import load_split
from synthrad_sct.evaluation.paired_bootstrap import (
    HIGHER_IS_BETTER,
    LOWER_IS_BETTER,
    bootstrap_paired_differences,
    build_paired_table,
    validate_paired_patient_metrics,
)
from synthrad_sct.utils.logging import setup_logging

BASELINE_BONE_CSV = Path(
    "outputs/reports/bone_weighted_validation_comparison/patient_metrics.csv"
)
ADAPTIVE_CSV = Path(
    "outputs/reports/adaptive_tissue_weighting/native_val_adaptive/patient_metrics.csv"
)
DEFAULT_OUT = Path(
    "outputs/reports/adaptive_tissue_weighting/paired_bootstrap_model_comparison"
)

ANALYSIS_METRICS = [
    "mae_hu",
    "rmse_hu",
    "bone_mae_hu",
    "soft_mae_hu",
    "air_mae_hu",
    "bone_signed_mean_hu",
    "abs_bone_signed_mean_hu",
    "ssim",
    "ms_ssim",
]

# For remapping into the existing two-arm bootstrap API:
#   first arm → "baseline", second arm → "bone_weighted"
# so delta = second - first.
COMPARISONS = [
    {
        "name": "adaptive_minus_baseline",
        "first": "baseline",
        "second": "adaptive",
        "delta_label": "adaptive - baseline",
        "note": "For MAE/RMSE/tissue MAE, negative Δ favours adaptive.",
    },
    {
        "name": "adaptive_minus_bone_weighted",
        "first": "bone_weighted",
        "second": "adaptive",
        "delta_label": "adaptive - bone_weighted",
        "note": "For MAE/RMSE/tissue MAE, negative Δ favours adaptive.",
    },
    {
        "name": "bone_weighted_minus_baseline",
        "first": "baseline",
        "second": "bone_weighted",
        "delta_label": "bone_weighted - baseline",
        "note": "Reference pair (same direction as prior bonew2 bootstrap).",
    },
]


def _load_and_merge() -> pd.DataFrame:
    bw = pd.read_csv(BASELINE_BONE_CSV)
    ad = pd.read_csv(ADAPTIVE_CSV)
    ad = ad.copy()
    ad["model"] = "adaptive"
    need = {
        "model",
        "patient_id",
        "center",
        "mae_hu",
        "rmse_hu",
        "bone_mae_hu",
        "soft_mae_hu",
        "air_mae_hu",
        "bone_signed_mean_hu",
        "ssim",
        "ms_ssim",
    }
    for name, df in (("baseline_bone_csv", bw), ("adaptive_csv", ad)):
        missing = sorted(need - set(df.columns))
        if missing:
            raise ValueError(f"{name} missing columns: {missing}")
    keep = sorted(need)
    merged = pd.concat([bw[keep], ad[keep]], ignore_index=True)
    return merged


def _validate_three_arm(df: pd.DataFrame, split: dict[str, Any]) -> dict[str, Any]:
    issues: list[str] = []
    models = sorted(df["model"].astype(str).unique())
    if set(models) != {"adaptive", "baseline", "bone_weighted"}:
        issues.append(f"unexpected models: {models}")
    if df.duplicated(["model", "patient_id"]).any():
        issues.append("duplicate model/patient_id rows")

    ids_by_model = {
        m: set(df.loc[df["model"] == m, "patient_id"].astype(str)) for m in models
    }
    ref = ids_by_model.get("baseline", set())
    for m, ids in ids_by_model.items():
        if ids != ref:
            issues.append(
                f"patient ID mismatch vs baseline for {m}: "
                f"only_{m}={sorted(ids - ref)} only_baseline={sorted(ref - ids)}"
            )
        if len(ids) != 24:
            issues.append(f"{m}: expected 24 patients, got {len(ids)}")

    val_ids, train_ids, test_ids = set(split["val"]), set(split["train"]), set(split["test"])
    if not ref <= val_ids:
        issues.append(f"non-validation patients: {sorted(ref - val_ids)}")
    if ref & train_ids:
        issues.append(f"train leakage: {sorted(ref & train_ids)}")
    if ref & test_ids:
        issues.append(f"test leakage: {sorted(ref & test_ids)}")

    for m in models:
        sub = df.loc[df["model"] == m]
        counts = sub["center"].astype(str).value_counts().to_dict()
        if int(counts.get("A", 0)) != 14 or int(counts.get("C", 0)) != 10:
            issues.append(f"{m} center counts {counts}, expected A=14 C=10")

    metric_cols = [
        "mae_hu",
        "rmse_hu",
        "bone_mae_hu",
        "soft_mae_hu",
        "air_mae_hu",
        "bone_signed_mean_hu",
        "ssim",
        "ms_ssim",
    ]
    for col in metric_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=np.float64)).all():
            bad = df.loc[~np.isfinite(vals.to_numpy(dtype=np.float64)), ["model", "patient_id", col]]
            issues.append(f"non-finite {col}: {bad.to_dict(orient='records')}")

    if issues:
        raise ValueError("three-arm validation failed:\n- " + "\n- ".join(issues))

    return {
        "n_patients": 24,
        "center_counts": {"A": 14, "C": 10},
        "patient_ids": sorted(ref),
        "models": models,
        "in_validation_only": True,
        "no_train_leakage": True,
        "no_test_leakage": True,
        "all_required_metrics_finite": True,
        "protocol_note": (
            "baseline/bone_weighted rows from bone_weighted_validation_comparison; "
            "adaptive rows from native_val_adaptive (same evaluate_native_volume protocol)."
        ),
    }


def _pair_for_api(df: pd.DataFrame, first: str, second: str) -> pd.DataFrame:
    """Remap arms so existing bootstrap treats delta as second - first."""
    sub = df.loc[df["model"].isin([first, second])].copy()
    sub["model"] = sub["model"].map({first: "baseline", second: "bone_weighted"})
    # Existing validator expects exactly these two model names.
    split = load_split("data/splits/split_seed42.json")
    validate_paired_patient_metrics(
        sub,
        val_ids=set(split["val"]),
        train_ids=set(split["train"]),
        test_ids=set(split["test"]),
    )
    paired = build_paired_table(sub)
    # Ensure abs bone bias column exists for bootstrap metrics list.
    if "delta_abs_bone_signed_mean_hu" not in paired.columns:
        raise RuntimeError("build_paired_table missing abs bone bias deltas")
    # Attach SSIM/MS-SSIM into the paired table (not in REQUIRED_METRICS).
    base = sub.loc[sub["model"] == "baseline"].set_index("patient_id")
    bone = sub.loc[sub["model"] == "bone_weighted"].set_index("patient_id")
    for col in ("ssim", "ms_ssim"):
        paired[f"baseline_{col}"] = paired["patient_id"].map(
            lambda pid, c=col: float(base.loc[pid, c])
        )
        paired[f"bone_weighted_{col}"] = paired["patient_id"].map(
            lambda pid, c=col: float(bone.loc[pid, c])
        )
        paired[f"delta_{col}"] = paired[f"bone_weighted_{col}"] - paired[f"baseline_{col}"]
    return paired


def _relabel_bootstrap(
    result: dict[str, Any],
    *,
    first: str,
    second: str,
    delta_label: str,
) -> dict[str, Any]:
    out = {
        "n_boot": result["n_boot"],
        "seed": result["seed"],
        "resampling": result["resampling"],
        "delta_definition": delta_label,
        "arm_first": first,
        "arm_second": second,
        "metrics": {},
    }
    for metric, block in result["metrics"].items():
        favours_second_if_neg = metric in LOWER_IS_BETTER
        favours_second_if_pos = metric in HIGHER_IS_BETTER
        out["metrics"][metric] = {
            f"{first}_mean": block["baseline_mean"],
            f"{second}_mean": block["bone_weighted_mean"],
            "delta_mean_second_minus_first": block["delta_mean_bone_minus_baseline"],
            "n_patients": block["n_patients"],
            "ci95_percentile": block["ci95_percentile"],
            "bootstrap_fraction_delta_negative": (
                float(block["bootstrap_improvement_proportion"])
                if favours_second_if_neg
                else None
            ),
            "bootstrap_fraction_delta_positive": (
                float(block["bootstrap_improvement_proportion"])
                if favours_second_if_pos
                else (
                    float(block["bootstrap_improvement_proportion"])
                    if metric == "bone_signed_mean_hu"
                    else None
                )
            ),
            "interpretation": (
                "negative_delta_favours_second_arm_for_lower_is_better"
                if favours_second_if_neg
                else (
                    "positive_delta_favours_second_arm_for_higher_is_better"
                    if favours_second_if_pos
                    else (
                        "positive_delta_moves_signed_bone_error_upward"
                        if metric == "bone_signed_mean_hu"
                        else "see_note"
                    )
                )
            ),
            "note": (
                "Exploratory validation bootstrap; same cohort used for model "
                "selection/investigation. Not independent confirmatory evidence."
            ),
        }
        # For lower-is-better, library's improve_frac is P(delta<0) = favours second.
        if favours_second_if_neg:
            out["metrics"][metric]["bootstrap_fraction_favours_second"] = block[
                "bootstrap_improvement_proportion"
            ]
            out["metrics"][metric]["bootstrap_fraction_favours_first"] = (
                1.0 - block["bootstrap_improvement_proportion"]
            )
        elif favours_second_if_pos:
            out["metrics"][metric]["bootstrap_fraction_favours_second"] = block[
                "bootstrap_improvement_proportion"
            ]
            out["metrics"][metric]["bootstrap_fraction_favours_first"] = (
                1.0 - block["bootstrap_improvement_proportion"]
            )
        elif metric == "bone_signed_mean_hu":
            out["metrics"][metric]["bootstrap_fraction_delta_positive"] = block[
                "bootstrap_improvement_proportion"
            ]
            # Absolute bias: also report if present as separate metric.
    return out


def _fmt_row(metric: str, block: dict[str, Any], first: str, second: str) -> str:
    d = block["delta_mean_second_minus_first"]
    lo = block["ci95_percentile"]["low"]
    hi = block["ci95_percentile"]["high"]
    fav = block.get("bootstrap_fraction_favours_second")
    fav_s = f"{fav:.3f}" if fav is not None else "n/a"
    return (
        f"| {metric} | {block[f'{first}_mean']:.4f} | {block[f'{second}_mean']:.4f} | "
        f"{d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {fav_s} |"
    )


def write_markdown(
    out_dir: Path,
    *,
    checks: dict[str, Any],
    comparisons: dict[str, Any],
    command: str,
) -> None:
    lines = [
        "# Paired bootstrap: baseline vs bone-weight-2.0 vs adaptive",
        "",
        f"**Generated (UTC):** {datetime.now(UTC).isoformat()}",
        "",
        "## Methods",
        "",
        "- Inputs: existing native-volume `patient_metrics.csv` artifacts (no re-inference).",
        "- Cohort: seed-42 **validation** patients only (n=24; A=14, C=10).",
        "- Bootstrap: **10,000** paired patient replicates, RNG seed **42**.",
        "- Overall: center-stratified resampling (14×A + 10×C with replacement); "
        "same patient IDs applied to all arms in a replicate.",
        "- Per-center: with-replacement within that center (A: n=14; C: n=10 — small).",
        "- Δ = second − first. For MAE/RMSE/tissue MAE/|bone bias|, negative Δ favours the second arm.",
        "- For SSIM/MS-SSIM, positive Δ favours the second arm.",
        "- Signed bone error: direction reported; |signed bone error| used as absolute-bias.",
        "- Exploratory validation uncertainty only — **not** independent confirmatory testing "
        "(all models were selected/investigated on this validation cohort).",
        "",
        "## Reproduce",
        "",
        "```powershell",
        command,
        "```",
        "",
        "## Data checks",
        "",
        f"- Patients: **{checks['n_patients']}**; centers: **{checks['center_counts']}**",
        f"- Models: **{checks['models']}**",
        f"- Validation-only / no train / no test leakage: "
        f"{checks['in_validation_only']} / {checks['no_train_leakage']} / {checks['no_test_leakage']}",
        f"- All analysed metrics finite: **{checks['all_required_metrics_finite']}**",
        f"- {checks['protocol_note']}",
        "",
    ]
    order = [
        "mae_hu",
        "rmse_hu",
        "bone_mae_hu",
        "soft_mae_hu",
        "air_mae_hu",
        "bone_signed_mean_hu",
        "abs_bone_signed_mean_hu",
        "ssim",
        "ms_ssim",
    ]
    for comp_name, payload in comparisons.items():
        spec = next(c for c in COMPARISONS if c["name"] == comp_name)
        lines.extend(
            [
                f"## {comp_name}",
                "",
                f"- Δ definition: **{spec['delta_label']}**",
                f"- {spec['note']}",
                "",
            ]
        )
        for scope, title in (
            ("overall", "Overall (center-stratified)"),
            ("center_A", "Center A (n=14)"),
            ("center_C", "Center C (n=10; small)"),
        ):
            block = payload[scope]
            lines.extend(
                [
                    f"### {title}",
                    "",
                    f"- Resampling: `{block['resampling']}`",
                    "",
                    f"| Metric | {spec['first']} mean | {spec['second']} mean | "
                    f"Δ ({spec['delta_label']}) | 95% CI (Δ) | "
                    f"Bootstrap fraction favouring {spec['second']}* |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for metric in order:
                lines.append(
                    _fmt_row(metric, block["metrics"][metric], spec["first"], spec["second"])
                )
            lines.extend(
                [
                    "",
                    "* For lower-is-better metrics: fraction with Δ<0. "
                    "For SSIM/MS-SSIM: fraction with Δ>0. "
                    "For signed bone error: see JSON (`bootstrap_fraction_delta_positive`).",
                    "",
                ]
            )
        # Short reading for overall MAE
        mae = payload["overall"]["metrics"]["mae_hu"]
        lines.extend(
            [
                "### Overall MAE reading",
                "",
                f"- Observed Δ MAE = **{mae['delta_mean_second_minus_first']:+.2f} HU** "
                f"(95% CI [{mae['ci95_percentile']['low']:+.2f}, "
                f"{mae['ci95_percentile']['high']:+.2f}]).",
                f"- Bootstrap fraction favouring {spec['second']} (lower MAE): "
                f"**{mae.get('bootstrap_fraction_favours_second', float('nan')):.3f}**.",
                "",
            ]
        )
    lines.extend(
        [
            "## Limitations",
            "",
            "- Same validation cohort used for checkpoint selection / prior investigation.",
            "- Center C has only 10 patients; center-specific intervals are wide.",
            "- Internal test set was not used.",
            "",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default=str(DEFAULT_OUT))
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    setup_logging("INFO")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    command = (
        f"python scripts/paired_bootstrap_three_model_comparison.py "
        f"--output {out} --n-boot {args.n_boot} --seed {args.seed}"
    )

    split = load_split("data/splits/split_seed42.json")
    merged = _load_and_merge()
    checks = _validate_three_arm(merged, split)
    merged.to_csv(out / "merged_patient_metrics.csv", index=False)

    comparisons: dict[str, Any] = {}
    for spec in COMPARISONS:
        paired = _pair_for_api(merged, spec["first"], spec["second"])
        paired.to_csv(out / f"paired_{spec['name']}.csv", index=False)
        overall = bootstrap_paired_differences(
            paired,
            metrics=ANALYSIS_METRICS,
            n_boot=args.n_boot,
            seed=args.seed,
            stratify_centers=True,
            center_counts={"A": 14, "C": 10},
        )
        by_a = bootstrap_paired_differences(
            paired,
            metrics=ANALYSIS_METRICS,
            n_boot=args.n_boot,
            seed=args.seed,
            stratify_centers=False,
            center_filter="A",
        )
        by_c = bootstrap_paired_differences(
            paired,
            metrics=ANALYSIS_METRICS,
            n_boot=args.n_boot,
            seed=args.seed,
            stratify_centers=False,
            center_filter="C",
        )
        comparisons[spec["name"]] = {
            "overall": _relabel_bootstrap(
                overall, first=spec["first"], second=spec["second"], delta_label=spec["delta_label"]
            ),
            "center_A": _relabel_bootstrap(
                by_a, first=spec["first"], second=spec["second"], delta_label=spec["delta_label"]
            ),
            "center_C": _relabel_bootstrap(
                by_c, first=spec["first"], second=spec["second"], delta_label=spec["delta_label"]
            ),
        }

    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "command": command,
        "checks": checks,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "comparisons": comparisons,
        "interpretation_safeguard": (
            "Descriptive validation uncertainty on the same cohort used for "
            "model selection/investigation; not confirmatory clinical evidence."
        ),
    }
    (out / "bootstrap_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(out, checks=checks, comparisons=comparisons, command=command)
    print(json.dumps({"out": str(out), "checks": checks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
