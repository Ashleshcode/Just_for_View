#!/usr/bin/env python
"""Regenerate ground-truth-based spatial error maps for a run's predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from synthrad_sct.data.mha_io import read_mha, write_mha
from synthrad_sct.evaluation.error_maps import (
    best_error_slices,
    spatial_error_map,
    worst_error_slices,
)
from synthrad_sct.evaluation.visualization import save_error_panel


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="Prediction patient dir or parent of patient dirs")
    p.add_argument("--mr", default=None)
    args = p.parse_args()
    root = Path(args.run)
    patients = [root] if (root / "sct.mha").is_file() else [d for d in root.iterdir() if (d / "sct.mha").is_file()]
    for pdata in patients:
        if not (pdata / "gt_ct.mha").is_file():
            print(f"Skip {pdata.name}: no gt_ct.mha (MRI-only — cannot compute true error)")
            continue
        sct, meta = read_mha(pdata / "sct.mha")
        gt, _ = read_mha(pdata / "gt_ct.mha")
        mask_path = pdata / "mask.mha"
        if mask_path.is_file():
            mask, _ = read_mha(mask_path)
        else:
            mask = (gt > -1024).astype("float32")
        error, summary = spatial_error_map(sct, gt, mask)
        write_mha(error, pdata / "error_map.mha", meta)
        (pdata / "error_summary.json").write_text(
            json.dumps(
                {
                    **summary,
                    "type": "ground-truth-based spatial error map",
                    "worst_slices": worst_error_slices(error, mask),
                    "best_slices": best_error_slices(error, mask),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if args.mr:
            mr, _ = read_mha(args.mr)
            z = worst_error_slices(error, mask, top_k=1)[0]["slice_index"]
            save_error_panel(mr[z], gt[z], sct[z], error[z], pdata / f"worst_error_slice_{z:04d}.png", patient_id=pdata.name, slice_index=z)
        print(pdata.name, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
