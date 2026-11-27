#!/usr/bin/env python
"""Native-volume val eval: U-Net L1+SSIM vs Pix2Pix baseline (n=24 + sensitivity n=21).

Evaluation-only. Does not train. Does not touch the test set.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from synthrad_sct.config import load_config
from synthrad_sct.data.cohort import validate_split_cohort
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.utils.device import get_device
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

FLAGGED = ("REDACTED_CASE_ID", "REDACTED_CASE_ID", "REDACTED_CASE_ID")

METRIC_KEYS = [
    "mae_hu",
    "rmse_hu",
    "psnr",
    "ssim",
    "ms_ssim",
    "air_mae_hu",
    "soft_mae_hu",
    "bone_mae_hu",
    "bone_signed_mean_hu",
]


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
    p.add_argument(
        "--output",
        default=None,
        help="Defaults to <candidate-run>/reports/native_val_comparison",
    )
    args = p.parse_args()
    setup_logging("INFO")
    cand_run = Path(args.candidate_run)
    out = Path(args.output) if args.output else cand_run / "reports" / "native_val_comparison"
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
    sens_ids = [p for p in val_ids if p not in FLAGGED]
    if len(val_ids) != 24 or len(sens_ids) != 21:
        raise RuntimeError(f"unexpected n: primary={len(val_ids)} sens={len(sens_ids)}")

    manifest = pd.read_csv(cfg_b["paths"]["manifest_csv"])
    models = {
        "baseline": {
            "run_dir": Path(args.baseline_run),
            "config": cfg_b,
            "ckpt": Path(args.baseline_run) / "checkpoints" / "best_mae.pt",
        },
        "unet_l1_ssim": {
            "run_dir": cand_run,
            "config": cfg_c,
            "ckpt": cand_run / "checkpoints" / "best_mae.pt",
        },
    }
    for name, m in models.items():
        if not m["ckpt"].is_file():
            raise FileNotFoundError(f"missing checkpoint for {name}: {m['ckpt']}")

    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for name, m in models.items():
        meta = _load_ckpt_meta(m["ckpt"])
        rows, eval_meta = evaluate_native_volume(
            model_key=name,
            ckpt_path=m["ckpt"],
            cfg=m["config"],
            patient_ids=val_ids,
            manifest=manifest,
            device=device,
        )
        for r in rows:
            r["model"] = name
        all_rows.extend(rows)
        summaries[name] = {
            "checkpoint_meta": meta,
            "eval_meta": eval_meta,
            "primary_n24": _summarize_rows(rows, METRIC_KEYS),
            "primary_by_center": _center_summaries(rows, METRIC_KEYS),
            "sensitivity_n21": _summarize_rows(
                [r for r in rows if r["patient_id"] not in FLAGGED], METRIC_KEYS
            ),
        }

    pd.DataFrame(all_rows).to_csv(out / "patient_metrics_n24.csv", index=False)
    pd.DataFrame([r for r in all_rows if r["patient_id"] not in FLAGGED]).to_csv(
        out / "patient_metrics_sensitivity_n21.csv", index=False
    )

    deltas_primary: dict[str, Any] = {}
    deltas_sens: dict[str, Any] = {}
    for key in METRIC_KEYS:
        bp = summaries["baseline"]["primary_n24"].get(key, {}).get("mean")
        cp = summaries["unet_l1_ssim"]["primary_n24"].get(key, {}).get("mean")
        bs = summaries["baseline"]["sensitivity_n21"].get(key, {}).get("mean")
        cs = summaries["unet_l1_ssim"]["sensitivity_n21"].get(key, {}).get("mean")
        if bp is not None and cp is not None:
            deltas_primary[key] = {
                "baseline": bp,
                "unet_l1_ssim": cp,
                "delta": float(cp - bp),
            }
        if bs is not None and cs is not None:
            deltas_sens[key] = {
                "baseline": bs,
                "unet_l1_ssim": cs,
                "delta": float(cs - bs),
            }

    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "test_set_evaluated": False,
        "primary_n": 24,
        "sensitivity_n": 21,
        "sensitivity_excluded": list(FLAGGED),
        "checkpoint_selection": "best_mae.pt by primary validation MAE (training)",
        "summaries": summaries,
        "deltas_primary_n24_candidate_minus_baseline": deltas_primary,
        "deltas_sensitivity_n21_candidate_minus_baseline": deltas_sens,
        "center_counts_val": dict(Counter(manifest.set_index("patient_id").loc[val_ids, "center"])),
    }
    (out / "summary_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "primary_mae_delta": deltas_primary.get("mae_hu")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
