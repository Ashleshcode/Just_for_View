#!/usr/bin/env python
"""Validation-only native-volume eval for adaptive best_mae (24 val patients).

Reuses the protocol from scripts/compare_bone_weighted_validation.py.
Does not train, resume, or touch the internal test set.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from synthrad_sct.config import load_config
from synthrad_sct.data.cohort import validate_split_cohort
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.utils.device import describe_device, get_device
from synthrad_sct.utils.logging import setup_logging

# Import shared evaluator from the established comparison script.
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from compare_bone_weighted_validation import (  # noqa: E402
    _center_summaries,
    _load_ckpt_meta,
    _summarize_rows,
    evaluate_native_volume,
)

ADAPTIVE = {
    "run_dir": Path("outputs/runs/20261011_074500_pix2pix_256_hn_adaptive_tissue_review75_seed42"),
    "config": "configs/pix2pix_256_hn_adaptive_tissue_review75.yaml",
    "label": "adaptive",
}

METRIC_KEYS = [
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


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        default="outputs/reports/adaptive_tissue_weighting/native_val_adaptive",
    )
    p.add_argument(
        "--prior-summary",
        default="outputs/reports/bone_weighted_validation_comparison/summary_metrics.json",
        help="Existing baseline/bonew2 native-volume summary for deltas (not re-inferred).",
    )
    args = p.parse_args()

    setup_logging("INFO")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()

    cfg = load_config(ADAPTIVE["config"])
    split = load_split(cfg["split"]["output"])
    validate_split_cohort(split, allowed_centers=cfg["licensing"]["allowed_centers"])
    assert_no_overlap(split)
    val_ids = list(split["val"])
    if set(val_ids) & set(split["test"]):
        raise RuntimeError("val/test overlap")

    manifest = pd.read_csv(cfg["paths"]["manifest_csv"])
    centers = manifest.set_index("patient_id").loc[val_ids, "center"].astype(str).tolist()
    center_counts = dict(Counter(centers))
    if len(val_ids) != 24 or center_counts.get("A") != 14 or center_counts.get("C") != 10:
        raise RuntimeError(f"Unexpected val cohort: n={len(val_ids)} centers={center_counts}")

    ckpt = ADAPTIVE["run_dir"] / "checkpoints" / "best_mae.pt"
    meta = _load_ckpt_meta(ckpt)
    rows, eval_meta = evaluate_native_volume(
        model_key="adaptive",
        ckpt_path=ckpt,
        cfg=cfg,
        patient_ids=val_ids,
        manifest=manifest,
        device=device,
    )
    summary = _summarize_rows(rows, METRIC_KEYS)
    by_center = _center_summaries(rows, METRIC_KEYS)

    prior = {}
    prior_path = Path(args.prior_summary)
    if prior_path.is_file():
        prior = json.loads(prior_path.read_text(encoding="utf-8"))

    deltas = {}
    if prior.get("native_volume"):
        nv = prior["native_volume"]
        for name, block in (
            ("adaptive_minus_baseline", nv.get("baseline")),
            ("adaptive_minus_bone_weighted", nv.get("bone_weighted")),
        ):
            if not block:
                continue
            deltas[name] = {}
            for key in ("mae_hu", "rmse_hu", "bone_mae_hu", "soft_mae_hu", "air_mae_hu", "bone_signed_mean_hu"):
                if key in summary and key in block:
                    deltas[name][key] = float(summary[key]["mean"] - block[key]["mean"])

    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "protocol": "native_volume_patient_mask_same_as_compare_bone_weighted_validation",
        "split": "val",
        "n_patients": len(val_ids),
        "center_counts": center_counts,
        "patient_ids": val_ids,
        "device": describe_device(device),
        "checkpoint": meta,
        "eval_meta": eval_meta,
        "adaptive_native": summary,
        "adaptive_by_center": by_center,
        "prior_summary_path": str(prior_path) if prior_path.is_file() else None,
        "prior_native_baseline": (prior.get("native_volume") or {}).get("baseline"),
        "prior_native_bone_weighted": (prior.get("native_volume") or {}).get("bone_weighted"),
        "deltas_adaptive_minus_prior": deltas,
        "note": "Validation only; internal test not used. Point estimates only.",
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "patient_metrics.csv", index=False)
    print(json.dumps({k: payload[k] for k in ("checkpoint", "adaptive_native", "deltas_adaptive_minus_prior")}, indent=2))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
