#!/usr/bin/env python
"""Native-volume validation eval: dense-aux l015 vs baseline (24 val patients).

Evaluation-only. Does not train or touch the test set.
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

MODELS = {
    "baseline": {
        "run_dir": Path("outputs/runs/20261009_084905_pix2pix_256_hn_seed42"),
        "config": "configs/pix2pix_256.yaml",
    },
    "dense_aux_l015": {
        "run_dir": Path("outputs/runs/20261012_075845_pix2pix_256_hn_dense_aux_l015_seed42"),
        "config": "configs/pix2pix_256_hn_dense_bone_aux_l015.yaml",
    },
}


def _delta_table(
    cand_summary: dict[str, Any],
    base_summary: dict[str, Any],
    keys: list[str],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key in keys:
        if key not in cand_summary or key not in base_summary:
            continue
        cm = cand_summary[key]["mean"]
        bm = base_summary[key]["mean"]
        out[key] = {
            "candidate_mean": float(cm),
            "baseline_mean": float(bm),
            "delta_candidate_minus_baseline": float(cm - bm),
        }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        default="outputs/reports/adaptive_tissue_weighting/native_val_dense_aux_l015",
    )
    args = p.parse_args()
    setup_logging("INFO")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()

    cfg0 = load_config(MODELS["baseline"]["config"])
    split = load_split(cfg0["split"]["output"])
    validate_split_cohort(split, allowed_centers=cfg0["licensing"]["allowed_centers"])
    assert_no_overlap(split)
    val_ids = list(split["val"])
    if set(val_ids) & set(split["test"]):
        raise RuntimeError("val/test overlap")

    manifest = pd.read_csv(cfg0["paths"]["manifest_csv"])
    centers = manifest.set_index("patient_id").loc[val_ids, "center"].astype(str).tolist()
    center_counts = dict(Counter(centers))
    if len(val_ids) != 24 or center_counts.get("A") != 14 or center_counts.get("C") != 10:
        raise RuntimeError(f"Unexpected val cohort: n={len(val_ids)} centers={center_counts}")

    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    ckpt_meta: dict[str, Any] = {}
    for key, spec in MODELS.items():
        ckpt = spec["run_dir"] / "checkpoints" / "best_mae.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        cfg = load_config(spec["config"])
        ckpt_meta[key] = _load_ckpt_meta(ckpt)
        rows, eval_meta = evaluate_native_volume(
            model_key=key,
            ckpt_path=ckpt,
            cfg=cfg,
            patient_ids=val_ids,
            manifest=manifest,
            device=device,
        )
        all_rows.extend(rows)
        summaries[key] = _summarize_rows(rows, METRIC_KEYS)
        summaries[f"{key}_by_center"] = _center_summaries(rows, METRIC_KEYS)
        summaries[f"{key}_eval_meta"] = eval_meta

    df = pd.DataFrame(all_rows)
    df.to_csv(out / "patient_metrics.csv", index=False)
    df.loc[df.model == "baseline"].to_csv(out / "patient_metrics_baseline.csv", index=False)
    df.loc[df.model == "dense_aux_l015"].to_csv(out / "patient_metrics_dense_aux_l015.csv", index=False)

    deltas = _delta_table(summaries["dense_aux_l015"], summaries["baseline"], METRIC_KEYS)
    deltas_by_center: dict[str, Any] = {}
    for center in ("A", "C"):
        deltas_by_center[center] = _delta_table(
            summaries["dense_aux_l015_by_center"][center],
            summaries["baseline_by_center"][center],
            METRIC_KEYS,
        )

    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "device": describe_device(device),
        "protocol": "native_volume_patient_equal_24_val",
        "test_set_evaluated": False,
        "models": MODELS,
        "checkpoint_meta": ckpt_meta,
        "summaries": {k: v for k, v in summaries.items() if not k.endswith("_eval_meta")},
        "delta_dense_minus_baseline": deltas,
        "delta_by_center": deltas_by_center,
        "n_patients_per_model": df.groupby("model").size().to_dict(),
    }
    (out / "summary_metrics.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"out": str(out), "n_rows": len(df), "deltas": deltas.get("mae_hu")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
