#!/usr/bin/env python
"""Paired patient-level bootstrap on existing bone-weighted validation comparison.

Does not retrain or rerun inference. Reads:
  outputs/reports/bone_weighted_validation_comparison/patient_metrics.csv
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from synthrad_sct.data.splitting import load_split
from synthrad_sct.evaluation.paired_bootstrap import (
    REQUIRED_METRICS,
    bootstrap_paired_differences,
    build_paired_table,
    validate_paired_patient_metrics,
)
from synthrad_sct.utils.logging import setup_logging

DEFAULT_INPUT = Path("outputs/reports/bone_weighted_validation_comparison/patient_metrics.csv")
DEFAULT_OUT = Path(
    "outputs/reports/bone_weighted_validation_comparison/paired_bootstrap"
)

ANALYSIS_METRICS = list(REQUIRED_METRICS) + ["abs_bone_signed_mean_hu"]


def _fmt_ci(block: dict[str, Any]) -> str:
    d = block["delta_mean_bone_minus_baseline"]
    lo = block["ci95_percentile"]["low"]
    hi = block["ci95_percentile"]["high"]
    prop = block["bootstrap_improvement_proportion"]
    return (
        f"| {block.get('_name', '')} | {block['baseline_mean']:.4f} | "
        f"{block['bone_weighted_mean']:.4f} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
        f"{prop:.3f} |"
    )


def write_report(
    out_dir: Path,
    *,
    checks: dict[str, Any],
    overall: dict[str, Any],
    by_center: dict[str, Any],
    command: str,
    paired: pd.DataFrame,
) -> None:
    def section(title: str, result: dict[str, Any]) -> list[str]:
        lines = [
            f"### {title}",
            "",
            f"- Resampling: `{result['resampling']}`",
            f"- Replicates: **{result['n_boot']}**, seed **{result['seed']}**",
            "",
            "| Metric | Baseline mean | Bone-w mean | Delta (bone-base) | 95% CI (delta) | Bootstrap improvement proportion |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        order = [
            "mae_hu",
            "rmse_hu",
            "bone_mae_hu",
            "bone_signed_mean_hu",
            "abs_bone_signed_mean_hu",
            "soft_mae_hu",
            "air_mae_hu",
        ]
        for key in order:
            block = dict(result["metrics"][key])
            block["_name"] = key
            lines.append(_fmt_ci(block))
        lines.append("")
        return lines

    # Consistency helpers from patient deltas
    n = len(paired)
    bone_mae_improved = int((paired["delta_bone_mae_hu"] < 0).sum())
    soft_worse = int((paired["delta_soft_mae_hu"] > 0).sum())
    overall_worse = int((paired["delta_mae_hu"] > 0).sum())
    bone_signed_up = int((paired["delta_bone_signed_mean_hu"] > 0).sum())
    abs_bias_improved = int((paired["delta_abs_bone_signed_mean_hu"] < 0).sum())

    a = paired.loc[paired["center"] == "A"]
    c = paired.loc[paired["center"] == "C"]

    lines = [
        "# Paired patient-level bootstrap: baseline vs bone-weighted",
        "",
        f"**Generated (UTC):** {datetime.now(UTC).isoformat()}",
        "",
        "## Methods",
        "",
        "- Input: existing native-volume `patient_metrics.csv` (no retraining / no re-inference).",
        "- Protocol: primary matched native-volume, **patient-equal** means.",
        "- Difference: bone-weighted − baseline.",
        "- Bootstrap: **10,000** patient-level paired replicates, RNG seed **42**.",
        "- Overall cohort: **center-stratified** (14×A + 10×C with replacement); same IDs applied to both models.",
        "- Per-center: bootstrap with replacement within that center.",
        "- Units are patients, not voxels/slices.",
        "- For MAE/RMSE/tissue MAE and absolute bone bias, negative Δ favours bone weighting.",
        "- For signed bone error (sCT−GT), positive Δ moves the mean upward (less underestimation if baseline < 0).",
        "- `bootstrap_improvement_proportion` is a **resampling fraction**, not a posterior probability.",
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
        f"- Matched models: **{checks['models']}**",
        f"- Validation-only: **{checks['in_validation_only']}**; "
        f"no train leak: **{checks['no_train_leakage']}**; "
        f"no test leak: **{checks['no_test_leakage']}**",
        f"- Duplicates: **{checks['duplicates']}**; all required metrics finite: "
        f"**{checks['all_required_metrics_finite']}**",
        "",
        "## Cohort-wide results",
        "",
    ]
    lines.extend(section("All validation (center-stratified)", overall))
    lines.extend(section("Center A", by_center["A"]))
    lines.extend(section("Center C", by_center["C"]))

    o = overall["metrics"]
    lines += [
        "## Interpretation",
        "",
        "### Consistency across patients",
        "",
        f"- Bone MAE improved (Δ < 0) in **{bone_mae_improved}/{n}** patients "
        f"(A: {(a['delta_bone_mae_hu'] < 0).sum()}/{len(a)}, "
        f"C: {(c['delta_bone_mae_hu'] < 0).sum()}/{len(c)}).",
        f"- Bone signed error moved upward (Δ > 0) in **{bone_signed_up}/{n}** patients "
        f"(A: {(a['delta_bone_signed_mean_hu'] > 0).sum()}/{len(a)}, "
        f"C: {(c['delta_bone_signed_mean_hu'] > 0).sum()}/{len(c)}).",
        f"- Absolute bone bias (|signed|) improved in **{abs_bias_improved}/{n}** patients.",
        f"- Soft-tissue MAE worsened (Δ > 0) in **{soft_worse}/{n}** patients.",
        f"- Overall MAE worsened (Δ > 0) in **{overall_worse}/{n}** patients.",
        "",
        "### Bootstrap intervals (exploratory)",
        "",
        (
            f"- Overall bone MAE Δ = {o['bone_mae_hu']['delta_mean_bone_minus_baseline']:+.2f} HU, "
            f"95% CI [{o['bone_mae_hu']['ci95_percentile']['low']:+.2f}, "
            f"{o['bone_mae_hu']['ci95_percentile']['high']:+.2f}]; "
            f"bootstrap improvement proportion = "
            f"{o['bone_mae_hu']['bootstrap_improvement_proportion']:.3f}."
        ),
        (
            f"- Overall signed bone Δ = {o['bone_signed_mean_hu']['delta_mean_bone_minus_baseline']:+.2f} HU, "
            f"95% CI [{o['bone_signed_mean_hu']['ci95_percentile']['low']:+.2f}, "
            f"{o['bone_signed_mean_hu']['ci95_percentile']['high']:+.2f}]; "
            f"upward-move proportion = "
            f"{o['bone_signed_mean_hu']['bootstrap_improvement_proportion']:.3f}."
        ),
        (
            f"- Absolute bone bias Δ = {o['abs_bone_signed_mean_hu']['delta_mean_bone_minus_baseline']:+.2f} HU, "
            f"95% CI [{o['abs_bone_signed_mean_hu']['ci95_percentile']['low']:+.2f}, "
            f"{o['abs_bone_signed_mean_hu']['ci95_percentile']['high']:+.2f}]."
        ),
        (
            f"- Soft MAE Δ = {o['soft_mae_hu']['delta_mean_bone_minus_baseline']:+.2f} HU, "
            f"95% CI [{o['soft_mae_hu']['ci95_percentile']['low']:+.2f}, "
            f"{o['soft_mae_hu']['ci95_percentile']['high']:+.2f}]."
        ),
        (
            f"- Overall MAE Δ = {o['mae_hu']['delta_mean_bone_minus_baseline']:+.2f} HU, "
            f"95% CI [{o['mae_hu']['ci95_percentile']['low']:+.2f}, "
            f"{o['mae_hu']['ci95_percentile']['high']:+.2f}]."
        ),
        "",
        "With n=24 (14/10 by center), intervals are wide. A CI excluding zero is **not** "
        "proof of clinical benefit — this is an exploratory analysis on one validation cohort.",
        "",
        "Trade-off reading: bone-region errors tend to improve while soft-tissue and overall "
        "MAE tend to worsen; whether that trade-off is acceptable is a research decision, "
        "not established by these intervals alone.",
        "",
        "## Limitations",
        "",
        "- Single seed-42 validation split; not an independent confirmation set.",
        "- No test-set evaluation in this analysis.",
        "- Tissue labels are HU-threshold diagnostics, not clinical segmentations.",
        "- Bootstrap assumes patients are exchangeable within strata; it does not model "
        "spatial correlation inside volumes.",
        "- Early-stopping / checkpoint selection used the same validation split "
        "(optimistic selection bias relative to a truly held-out set).",
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", default="data/splits/split_seed42.json")
    args = p.parse_args()
    command = (
        f"python scripts/paired_bootstrap_bone_weighted.py "
        f"--input {args.input} --output {args.output} "
        f"--n-boot {args.n_boot} --seed {args.seed}"
    )
    setup_logging("INFO")

    df = pd.read_csv(args.input)
    split = load_split(args.split)
    checks = validate_paired_patient_metrics(
        df,
        val_ids=set(split["val"]),
        train_ids=set(split["train"]),
        test_ids=set(split["test"]),
        expected_n=24,
        expected_centers={"A": 14, "C": 10},
    )
    paired = build_paired_table(df)

    overall = bootstrap_paired_differences(
        paired,
        metrics=ANALYSIS_METRICS,
        n_boot=args.n_boot,
        seed=args.seed,
        stratify_centers=True,
        center_counts={"A": 14, "C": 10},
    )
    by_center = {
        "A": bootstrap_paired_differences(
            paired,
            metrics=ANALYSIS_METRICS,
            n_boot=args.n_boot,
            seed=args.seed,
            center_filter="A",
        ),
        "C": bootstrap_paired_differences(
            paired,
            metrics=ANALYSIS_METRICS,
            n_boot=args.n_boot,
            seed=args.seed,
            center_filter="C",
        ),
    }

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out_dir / "patient_paired_differences.csv", index=False)

    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "command": command,
        "input_csv": str(args.input),
        "data_checks": checks,
        "analysis_metrics": ANALYSIS_METRICS,
        "protocol": "native_volume_patient_equal_paired_bootstrap",
        "difference_definition": "bone_weighted_minus_baseline",
        "overall_center_stratified": overall,
        "center_A": by_center["A"],
        "center_C": by_center["C"],
        "patient_consistency": {
            "n": int(len(paired)),
            "bone_mae_improved_n": int((paired["delta_bone_mae_hu"] < 0).sum()),
            "bone_signed_upward_n": int((paired["delta_bone_signed_mean_hu"] > 0).sum()),
            "abs_bone_bias_improved_n": int((paired["delta_abs_bone_signed_mean_hu"] < 0).sum()),
            "soft_mae_worsened_n": int((paired["delta_soft_mae_hu"] > 0).sum()),
            "overall_mae_worsened_n": int((paired["delta_mae_hu"] > 0).sum()),
        },
    }
    (out_dir / "bootstrap_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    write_report(
        out_dir,
        checks=checks,
        overall=overall,
        by_center=by_center,
        command=command,
        paired=paired,
    )
    (out_dir / "reproduce_command.txt").write_text(command + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(out_dir), "checks": checks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
