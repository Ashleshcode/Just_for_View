#!/usr/bin/env python
"""Patient-level evaluation with HU metrics and optional error maps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from synthrad_sct.config import load_config, model_config_with_adversarial
from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import read_mha
from synthrad_sct.data.splitting import load_split
from synthrad_sct.evaluation.visualization import save_error_panel
from synthrad_sct.evaluation.volume_metrics import cohort_patient_summary, patient_volume_metrics
from synthrad_sct.inference.volume_inference import infer_patient_volume, save_prediction_bundle
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint
from synthrad_sct.utils.device import get_device
from synthrad_sct.utils.logging import setup_logging


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/evaluation.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--output", default=None)
    p.add_argument("--max-patients", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg.get("logging", {}).get("level", "INFO"))
    device = get_device()

    manifest = pd.read_csv(cfg["paths"]["manifest_csv"])
    split = load_split(cfg["split"]["output"])
    patient_ids = list(split[args.split])
    if args.max_patients:
        patient_ids = patient_ids[: args.max_patients]

    # Storage preflight for bulk patient inference (read-only; never deletes).
    from synthrad_sct.utils.storage_guard import preflight_expensive_job

    storage_pf = preflight_expensive_job(
        cfg=cfg,
        job="bulk_inference",
        n_patients=max(len(patient_ids), 1),
    )
    print(json.dumps({"STORAGE_PREFLIGHT": storage_pf.to_dict()}, indent=2, default=str))
    if not storage_pf.ok:
        print(
            "ERROR: storage preflight blocked evaluation/inference launch.\n"
            + "\n".join(f"- {r}" for r in storage_pf.reasons)
            + "\nSafe next step: free disk space or adjust storage thresholds after review. "
            "The guard never auto-deletes. Inspect: python scripts/storage_report.py",
            file=sys.stderr,
        )
        return 2

    model = build_model(model_config_with_adversarial(cfg))
    # load_checkpoint asserts config/weight input_channels vs built model.
    load_checkpoint(args.checkpoint, model, device=device)
    model.to(device)
    model.eval()
    cfg_in = int((cfg.get("model") or {}).get("input_channels", 1))
    if int(model.generator.in_channels) != cfg_in:
        print(
            f"ERROR: built generator.in_channels={model.generator.in_channels} "
            f"!= config model.input_channels={cfg_in}",
            file=sys.stderr,
        )
        return 1

    out_root = Path(args.output or Path(cfg["paths"]["outputs"]) / "predictions" / args.split)
    patient_rows = []
    pre = cfg["preprocessing"]
    ev = cfg.get("evaluation", {})

    for pid in patient_ids:
        row = manifest.loc[manifest.patient_id == pid]
        if row.empty:
            continue
        case = row.iloc[0].to_dict()
        if case.get("validation_status") != "valid":
            continue
        mr_path = resolve_data_path(case["mr_path"])
        ct_path = resolve_data_path(case["ct_path"])
        mask_path = resolve_data_path(case["mask_path"])
        result = infer_patient_volume(
            model.generator,
            mr_path,
            mask_path,
            device,
            ct_path=ct_path,
            image_size=tuple(pre["image_size"]),
            min_mask_fraction=float(pre["min_mask_fraction"]),
            mri_normalization=pre["mri_normalization"],
            ct_min_hu=float(pre["ct_min_hu"]),
            ct_max_hu=float(pre["ct_max_hu"]),
        )
        metrics = patient_volume_metrics(result["sct_hu"], result["gt_ct_hu"], result["mask"])
        metrics["patient_id"] = pid
        metrics["center"] = case.get("center")
        patient_rows.append(metrics)

        if ev.get("save_patient_predictions", True):
            save_prediction_bundle(result, out_root, pid)

        if ev.get("generate_error_maps", True):
            mr_vol, _ = read_mha(mr_path)
            zs = result["retained_indices"]
            z = zs[len(zs) // 2] if zs else result["sct_hu"].shape[0] // 2
            save_error_panel(
                mr_vol[z],
                result["gt_ct_hu"][z],
                result["sct_hu"][z],
                result["error_map_hu"][z],
                out_root / pid / f"panel_slice_{z:04d}.png",
                patient_id=pid,
                slice_index=z,
                ct_level=float(ev.get("ct_window_level", 40)),
                ct_width=float(ev.get("ct_window_width", 400)),
            )

    summary = cohort_patient_summary(patient_rows)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "patient_metrics.json").write_text(json.dumps(patient_rows, indent=2), encoding="utf-8")
    (out_root / "cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if patient_rows:
        # Drop nested slice_stats for flat CSV
        flat = []
        for r in patient_rows:
            flat.append({k: v for k, v in r.items() if k != "slice_stats"})
        pd.DataFrame(flat).to_csv(out_root / "patient_metrics.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
