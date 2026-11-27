#!/usr/bin/env python
"""Generate comparison / film-export figures from a prediction bundle."""

from __future__ import annotations

import argparse
from pathlib import Path

from synthrad_sct.config import load_config
from synthrad_sct.data.mha_io import read_mha
from synthrad_sct.evaluation.visualization import (
    export_film_slice,
    save_error_panel,
    save_triptych,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/evaluation.yaml")
    p.add_argument("--pred-dir", required=True, help="Patient prediction directory with sct.mha")
    p.add_argument("--mr", default=None)
    p.add_argument("--slice", type=int, default=None)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    pred_dir = Path(args.pred_dir)
    sct, _ = read_mha(pred_dir / "sct.mha")
    gt_path = pred_dir / "gt_ct.mha"
    err_path = pred_dir / "error_map.mha"
    out = Path(args.output or pred_dir / "figures")
    out.mkdir(parents=True, exist_ok=True)
    z = args.slice if args.slice is not None else sct.shape[0] // 2
    wl = float(cfg.get("evaluation", {}).get("ct_window_level", 40))
    ww = float(cfg.get("evaluation", {}).get("ct_window_width", 400))
    pid = pred_dir.name

    export_film_slice(sct[z], out / f"film_sct_slice_{z:04d}.png", label="sCT", patient_id=pid, slice_index=z, ct_level=wl, ct_width=ww)

    if gt_path.is_file() and err_path.is_file() and args.mr:
        mr, _ = read_mha(args.mr)
        gt, _ = read_mha(gt_path)
        err, _ = read_mha(err_path)
        save_triptych(mr[z], gt[z], sct[z], out / f"triptych_{z:04d}.png", patient_id=pid, slice_index=z, ct_level=wl, ct_width=ww)
        save_error_panel(mr[z], gt[z], sct[z], err[z], out / f"error_panel_{z:04d}.png", patient_id=pid, slice_index=z, ct_level=wl, ct_width=ww)
        export_film_slice(gt[z], out / f"film_gt_ct_slice_{z:04d}.png", label="Ground-truth CT", patient_id=pid, slice_index=z, ct_level=wl, ct_width=ww)
        print(f"Wrote GT comparison figures to {out}")
    else:
        print(f"Wrote sCT film export to {out} (GT panel skipped — provide --mr and gt_ct.mha/error_map.mha)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
