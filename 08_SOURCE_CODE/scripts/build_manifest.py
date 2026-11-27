#!/usr/bin/env python
"""Build the canonical dataset manifest (CSV + JSON)."""

from __future__ import annotations

import argparse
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
        print(
            f"Dataset not found at {root}. Place SynthRAD2025 Task1 HN data there "
            "or set SYNTHRAD_DATASET_ROOT."
        )
        return 1

    names = {
        "mr": cfg["dataset"]["mr_filename"],
        "ct": cfg["dataset"]["ct_filename"],
        "mask": cfg["dataset"]["mask_filename"],
    }
    lic = cfg.get("licensing", {})
    if lic.get("allow_center_d") and "D" not in lic.get("allowed_centers", []):
        lic = {**lic, "allowed_centers": list(lic.get("allowed_centers", [])) + ["D"]}

    frame = build_manifest(
        root,
        names,
        allowed_centers=lic.get("allowed_centers"),
        excluded_centers=lic.get("excluded_centers"),
    )
    if frame.empty:
        print("No patient folders found.")
        return 1

    save_manifest(frame, cfg["paths"]["manifest_csv"], cfg["paths"]["manifest_json"])
    n_valid = int(((frame.validation_status == "valid") & (frame.licensing_status == "allowed")).sum())
    print(
        f"Manifest written: {len(frame)} cases | valid+allowed={n_valid} | "
        f"allowed_centers={lic.get('allowed_centers')} | Center D excluded by default"
    )
    print(cfg["paths"]["manifest_csv"])
    print(cfg["paths"]["manifest_json"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
