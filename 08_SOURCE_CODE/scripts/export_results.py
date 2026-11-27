#!/usr/bin/env python
"""Export an experiment summary report from a training run directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    args = p.parse_args()
    run = Path(args.run)
    if not run.is_dir():
        print(f"Run directory not found: {run}")
        return 1

    reports = Path("outputs/reports") / run.name
    reports.mkdir(parents=True, exist_ok=True)

    cfg = {}
    if (run / "config.yaml").is_file():
        from synthrad_sct.config import load_config

        cfg = load_config(run / "config.yaml")
    best = {}
    if (run / "best_scores.json").is_file():
        best = json.loads((run / "best_scores.json").read_text(encoding="utf-8"))

    val_csv = run / "val_metrics.csv"
    metrics_table = None
    if val_csv.is_file():
        metrics_table = pd.read_csv(val_csv)
        metrics_table.to_csv(reports / "metrics_table.csv", index=False)

    summary = {
        "experiment_id": run.name,
        "config": cfg.get("project", {}),
        "model": cfg.get("model", {}),
        "best_scores": best,
        "seed": cfg.get("reproducibility", {}).get("seed"),
        "limitations": [
            "Research prototype — not clinically validated.",
            "Spatial error heatmaps require ground-truth CT.",
            "No dosimetric validation in this report.",
            "Internal metrics are not claimed identical to official SynthRAD2025 evaluator.",
        ],
        "final_val_row": metrics_table.iloc[-1].to_dict() if metrics_table is not None and len(metrics_table) else None,
    }
    (reports / "experiment_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    md = [
        f"# Experiment summary: {run.name}",
        "",
        "Research prototype for MRI→sCT. Not clinically validated.",
        "",
        f"- Seed: {summary['seed']}",
        f"- Model: {summary['model']}",
        f"- Best scores: `{json.dumps(best)}`",
        "",
        "## Limitations",
        "",
    ]
    md.extend(f"- {x}" for x in summary["limitations"])
    (reports / "experiment_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
