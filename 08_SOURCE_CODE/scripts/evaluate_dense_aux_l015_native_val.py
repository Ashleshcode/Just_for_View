#!/usr/bin/env python
"""Validation-only native-volume eval for dense-aux lambda=0.015 best_mae.

Reuses evaluate_native_volume from compare_bone_weighted_validation.py.
Does not train, resume, or touch the internal test set.

Example (after training completes — do not run during preparation):

  .\\.venv\\Scripts\\python.exe scripts/evaluate_dense_aux_l015_native_val.py `
    --run-dir outputs/runs/<TIMESTAMP>_pix2pix_256_hn_dense_aux_l015_seed42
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

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from compare_bone_weighted_validation import (  # noqa: E402
    _center_summaries,
    _load_ckpt_meta,
    _summarize_rows,
    evaluate_native_volume,
)

CANDIDATE_CONFIG = "configs/pix2pix_256_hn_dense_bone_aux_l015.yaml"
BASELINE_PRIOR = Path(
    "outputs/reports/bone_weighted_validation_comparison/summary_metrics.json"
)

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
        "--run-dir",
        required=True,
        help="Candidate run directory containing checkpoints/best_mae.pt",
    )
    p.add_argument(
        "--config",
        default=CANDIDATE_CONFIG,
        help="Candidate config (default: dense-aux lambda=0.015)",
    )
    p.add_argument(
        "--output",
        default="outputs/reports/adaptive_tissue_weighting/native_val_dense_aux_l015",
    )
    p.add_argument("--prior-summary", default=str(BASELINE_PRIOR))
    args = p.parse_args()

    setup_logging("INFO")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir)
    ckpt = run_dir / "checkpoints" / "best_mae.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

    cfg = load_config(args.config)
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

    device = get_device()
    meta = _load_ckpt_meta(ckpt)
    rows, eval_meta = evaluate_native_volume(
        model_key="dense_aux_l015",
        ckpt_path=ckpt,
        cfg=cfg,
        patient_ids=val_ids,
        manifest=manifest,
        device=device,
    )
    summary = _summarize_rows(rows, METRIC_KEYS)
    by_center = _center_summaries(rows, METRIC_KEYS)
    pd.DataFrame(rows).to_csv(out / "patient_metrics.csv", index=False)

    prior = {}
    prior_path = Path(args.prior_summary)
    if prior_path.is_file():
        prior = json.loads(prior_path.read_text(encoding="utf-8"))

    deltas = {}
    if prior.get("native_volume", {}).get("baseline"):
        base = prior["native_volume"]["baseline"]
        deltas["dense_aux_l015_minus_baseline"] = {}
        for key in (
            "mae_hu",
            "rmse_hu",
            "bone_mae_hu",
            "soft_mae_hu",
            "air_mae_hu",
            "bone_signed_mean_hu",
            "ssim",
            "ms_ssim",
        ):
            if key in summary and key in base:
                deltas["dense_aux_l015_minus_baseline"][key] = {
                    "candidate_mean": summary[key]["mean"],
                    "baseline_mean": base[key]["mean"],
                    "delta_mean": summary[key]["mean"] - base[key]["mean"],
                }

    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "device": describe_device(device),
        "run_dir": str(run_dir),
        "config": args.config,
        "checkpoint_meta": meta,
        "eval_meta": eval_meta,
        "summary": summary,
        "by_center": by_center,
        "deltas_vs_prior_baseline": deltas,
        "protocol": "native_volume_patient_equal_24_val",
        "test_set_evaluated": False,
        "note": (
            "Dense-bone MAE (>=500 HU) and bone mask precision/recall/Dice are "
            "produced by scripts/bone_gap_diagnostic.py after adding this run to MODELS; "
            "native volume here matches compare_bone_weighted_validation tissue regions."
        ),
    }
    (out / "summary_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "n_patients": len(rows), "ckpt": meta}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
