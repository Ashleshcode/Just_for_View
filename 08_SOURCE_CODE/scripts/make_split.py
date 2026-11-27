#!/usr/bin/env python
"""Create a deterministic patient-level train/val/test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from synthrad_sct.config import load_config
from synthrad_sct.data.cohort import validate_split_cohort
from synthrad_sct.data.splitting import (
    assert_no_overlap,
    load_split,
    make_patient_split,
    save_split,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    manifest_path = Path(cfg["paths"]["manifest_csv"])
    if not manifest_path.is_file():
        print(f"Manifest missing: {manifest_path}. Run scripts/build_manifest.py first.")
        return 1

    out = Path(cfg["split"]["output"])
    if out.exists() and not args.overwrite:
        split = load_split(out)
        print(f"Reusing existing split: {out}")
        print(json.dumps({k: len(v) if isinstance(v, list) else v for k, v in split.items()}, indent=2))
        assert_no_overlap(split)
        validate_split_cohort(split, allowed_centers=cfg.get("licensing", {}).get("allowed_centers"))
        return 0

    frame = pd.read_csv(manifest_path)
    split = make_patient_split(
        frame,
        seed=int(cfg["split"]["seed"]),
        ratios=(
            float(cfg["split"]["train_ratio"]),
            float(cfg["split"]["val_ratio"]),
            float(cfg["split"]["test_ratio"]),
        ),
        stratify_by_center=bool(cfg["split"].get("stratify_by_center", True)),
    )
    validate_split_cohort(split, allowed_centers=cfg.get("licensing", {}).get("allowed_centers"))
    save_split(split, out, overwrite=args.overwrite)
    print(json.dumps(split.get("meta", {}), indent=2))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
