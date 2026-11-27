#!/usr/bin/env python
"""Validate all MRI/CT/mask triplets and write a validation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from synthrad_sct.config import load_config
from synthrad_sct.data.manifest import build_manifest, save_manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--dataset-root", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    root = Path(args.dataset_root or cfg["dataset"]["root"])
    if not root.exists():
        print(f"Dataset not found: {root}")
        return 1

    names = {
        "mr": cfg["dataset"]["mr_filename"],
        "ct": cfg["dataset"]["ct_filename"],
        "mask": cfg["dataset"]["mask_filename"],
    }
    lic = cfg.get("licensing", {})
    frame = build_manifest(
        root,
        names,
        allowed_centers=lic.get("allowed_centers"),
        excluded_centers=lic.get("excluded_centers"),
    )
    out_dir = Path("outputs/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "n_cases": int(len(frame)),
        "n_valid": int((frame.validation_status == "valid").sum()) if len(frame) else 0,
        "n_invalid": int((frame.validation_status != "valid").sum()) if len(frame) else 0,
        "n_allowed": int((frame.licensing_status == "allowed").sum()) if len(frame) else 0,
        "invalid_cases": frame.loc[frame.validation_status != "valid", ["patient_id", "reason"]].to_dict(
            orient="records"
        )
        if len(frame)
        else [],
        "excluded_licensing": frame.loc[
            frame.licensing_status != "allowed", ["patient_id", "center", "licensing_status"]
        ].to_dict(orient="records")
        if len(frame)
        else [],
        "allowed_centers": lic.get("allowed_centers"),
        "excluded_centers": lic.get("excluded_centers"),
    }
    path = out_dir / "dataset_validation.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Also refresh manifest artifacts.
    save_manifest(frame, cfg["paths"]["manifest_csv"], cfg["paths"]["manifest_json"])
    print(json.dumps(report, indent=2))
    print(f"Wrote {path}")
    return 0 if report["n_valid"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
