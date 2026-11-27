#!/usr/bin/env python
"""Preprocess eligible patients into paired NPZ axial slices + index.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from synthrad_sct.config import load_config
from synthrad_sct.data.cohort import validate_patient_in_allowed_centers
from synthrad_sct.data.preprocessing import preprocess_case, write_index
from synthrad_sct.data.splitting import load_split
from synthrad_sct.utils.logging import setup_logging


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    args = p.parse_args()
    cfg = load_config(args.config)
    log = setup_logging(cfg.get("logging", {}).get("level", "INFO"))

    manifest_path = Path(cfg["paths"]["manifest_csv"])
    split_path = Path(cfg["split"]["output"])
    if not manifest_path.is_file():
        print("Manifest missing. Run build_manifest.py")
        return 1
    if not split_path.is_file():
        print("Split missing. Run make_split.py")
        return 1

    frame = pd.read_csv(manifest_path)
    split = load_split(split_path)
    patient_to_split = {
        pid: split_name
        for split_name in ("train", "val", "test")
        for pid in split[split_name]
    }
    if args.split == "all":
        patients = set(patient_to_split)
    else:
        patients = set(split[args.split])

    eligible = frame[
        (frame.patient_id.isin(patients))
        & (frame.validation_status == "valid")
        & (frame.licensing_status == "allowed")
    ]
    if eligible.empty:
        print("No eligible patients to preprocess.")
        return 1

    allowed_centers = cfg.get("licensing", {}).get("allowed_centers", ["A", "C"])
    for pid in eligible["patient_id"].tolist():
        validate_patient_in_allowed_centers(str(pid), allowed_centers)

    out_dir = Path(cfg["preprocessing"]["output_dir"])
    base_pre = {
        "ct_min_hu": cfg["preprocessing"]["ct_min_hu"],
        "ct_max_hu": cfg["preprocessing"]["ct_max_hu"],
        "min_mask_fraction": cfg["preprocessing"]["min_mask_fraction"],
        "image_size": cfg["preprocessing"]["image_size"],
        "mri_normalization": cfg["preprocessing"]["mri_normalization"],
    }

    all_records = []
    per_patient = []
    for _, row in eligible.iterrows():
        case = row.to_dict()
        pid = case["patient_id"]
        pre_cfg = {**base_pre, "split_name": patient_to_split.get(pid)}
        log.info("Preprocessing %s (split=%s, center=%s)", pid, pre_cfg["split_name"], case.get("center"))
        records = preprocess_case(case, out_dir, pre_cfg)
        all_records.extend(records)
        meta_path = out_dir / pid / "preprocess_meta.json"
        total = None
        retained = len(records)
        excluded = None
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            total = meta.get("total_slices")
            excluded = meta.get("excluded_slices")
        per_patient.append(
            {
                "patient_id": pid,
                "center": case.get("center"),
                "split": patient_to_split.get(pid),
                "retained_slices": retained,
                "total_slices": total,
                "excluded_slices": excluded,
            }
        )

    index_path = Path(cfg["preprocessing"]["index_path"])
    write_index(all_records, index_path)

    # Leakage check at slice level via patient membership
    by_split = {"train": set(), "val": set(), "test": set()}
    for rec in all_records:
        by_split.setdefault(rec.get("split"), set()).add(rec["patient_id"])
    overlap = {
        "train_val": sorted(by_split["train"] & by_split["val"]),
        "train_test": sorted(by_split["train"] & by_split["test"]),
        "val_test": sorted(by_split["val"] & by_split["test"]),
    }

    slice_counts = {
        s: sum(1 for r in all_records if r.get("split") == s) for s in ("train", "val", "test")
    }
    summary = {
        "n_patients": int(eligible.patient_id.nunique()),
        "n_slices_retained": len(all_records),
        "n_slices_discarded_total": int(
            sum((p["excluded_slices"] or 0) for p in per_patient if p["excluded_slices"] is not None)
        ),
        "slices_per_split": slice_counts,
        "patients_per_split": {s: len(by_split[s]) for s in ("train", "val", "test")},
        "patient_overlap_after_slicing": overlap,
        "index_path": str(index_path),
        "split_filter": args.split,
        "per_patient": per_patient,
    }
    (out_dir / "preprocess_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Compact stdout
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "per_patient"},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
