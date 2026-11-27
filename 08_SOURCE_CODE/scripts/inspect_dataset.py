#!/usr/bin/env python
"""Inspect SynthRAD Task1 HN raw dataset layout (no download)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from synthrad_sct.config import load_config
from synthrad_sct.data.manifest import center_from_patient_id, is_patient_directory


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--output", default="outputs/reports/dataset_inspection.json")
    args = p.parse_args()
    cfg = load_config(args.config)
    root = Path(args.dataset_root or cfg["dataset"]["root"])

    report: dict = {
        "dataset_root": str(root.resolve()) if root.exists() else str(root),
        "dataset_root_configured": str(root),
        "exists": root.exists(),
        "expected_layout": "<root>/<patient_id>/{mr,ct,mask}.mha",
        "official_source": "SynthRAD2025 Task 1 training release",
        "anatomy_focus": "HN",
    }
    if not root.exists():
        report["error"] = (
            f"Dataset not found at {root}. Set SYNTHRAD_DATASET_ROOT, configs/local.yaml, "
            "or --dataset-root to the HN folder (…/Task1/HN)."
        )
        print(json.dumps(report, indent=2))
        return 1

    names = {
        "mr": cfg["dataset"]["mr_filename"],
        "ct": cfg["dataset"]["ct_filename"],
        "mask": cfg["dataset"]["mask_filename"],
    }
    all_dirs = sorted([d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")])
    patients = [d for d in all_dirs if is_patient_directory(d.name)]
    non_patients = [d.name for d in all_dirs if not is_patient_directory(d.name)]

    centers = {"A": 0, "C": 0, "D": 0, "OTHER": 0}
    complete = 0
    missing_mr: list[str] = []
    missing_ct: list[str] = []
    missing_mask: list[str] = []
    incomplete: list[str] = []

    for case in patients:
        center = center_from_patient_id(case.name)
        if center in ("A", "C", "D"):
            centers[center] += 1
        else:
            centers["OTHER"] += 1
        has = {k: (case / names[k]).is_file() for k in names}
        if all(has.values()):
            complete += 1
        else:
            incomplete.append(case.name)
            if not has["mr"]:
                missing_mr.append(case.name)
            if not has["ct"]:
                missing_ct.append(case.name)
            if not has["mask"]:
                missing_mask.append(case.name)

    primary = centers["A"] + centers["C"]
    report.update(
        {
            "n_top_level_dirs": len(all_dirs),
            "n_patient_dirs": len(patients),
            "skipped_non_patient_dirs": non_patients,
            "n_complete_triplets": complete,
            "n_incomplete": len(incomplete),
            "incomplete_examples": incomplete[:20],
            "missing_mri": missing_mr,
            "missing_ct": missing_ct,
            "missing_mask": missing_mask,
            "centers": centers,
            "primary_unrestricted_cohort_A_plus_C": primary,
            "center_d_present": centers["D"] > 0,
            "filenames": names,
            "note": (
                "Center D is excluded from the primary experiment by licensing. "
                "Counts below are what exists on disk, not what is licensed for use."
            ),
        }
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
