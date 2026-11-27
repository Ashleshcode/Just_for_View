#!/usr/bin/env python
"""Visual QA panels: MRI | GT CT | Mask for representative real cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from synthrad_sct.config import load_config
from synthrad_sct.constants import DEFAULT_CT_WINDOW_LEVEL, DEFAULT_CT_WINDOW_WIDTH
from synthrad_sct.data.manifest import resolve_data_path
from synthrad_sct.data.mha_io import read_mha
from synthrad_sct.data.splitting import load_split
from synthrad_sct.evaluation.visualization import apply_ct_window


def _pick_patients(manifest: pd.DataFrame, split: dict, n_per_group: int = 1) -> list[dict]:
    picks: list[dict] = []
    for split_name in ("train", "val", "test"):
        for center in ("A", "C"):
            ids = [
                pid
                for pid in split[split_name]
                if not manifest.loc[manifest.patient_id == pid].empty
                and str(manifest.loc[manifest.patient_id == pid, "center"].iloc[0]) == center
            ]
            for pid in ids[:n_per_group]:
                row = manifest.loc[manifest.patient_id == pid].iloc[0].to_dict()
                picks.append({**row, "split": split_name})
    return picks


def _save_panel(
    mr: np.ndarray,
    ct: np.ndarray,
    mask: np.ndarray,
    path: Path,
    *,
    patient_id: str,
    center: str,
    split_name: str,
    slice_index: int,
    ct_level: float,
    ct_width: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ct_disp = apply_ct_window(ct, ct_level, ct_width)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(mr, cmap="gray", aspect="equal")
    axes[0].set_title("MRI")
    axes[1].imshow(ct_disp, cmap="gray", aspect="equal")
    axes[1].set_title(f"GT CT (W/L {ct_width:.0f}/{ct_level:.0f})")
    axes[2].imshow(mask > 0, cmap="gray", aspect="equal")
    axes[2].set_title("Mask")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{patient_id} | center {center} | {split_name} | slice {slice_index}")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--output", default="outputs/data_qc")
    p.add_argument("--n-per-group", type=int, default=1)
    args = p.parse_args()

    cfg = load_config(args.config)
    manifest = pd.read_csv(cfg["paths"]["manifest_csv"])
    split = load_split(cfg["split"]["output"])
    picks = _pick_patients(manifest, split, n_per_group=args.n_per_group)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    wl = float(cfg.get("evaluation", {}).get("ct_window_level", DEFAULT_CT_WINDOW_LEVEL))
    ww = float(cfg.get("evaluation", {}).get("ct_window_width", DEFAULT_CT_WINDOW_WIDTH))

    written = []
    for case in picks:
        mr, _ = read_mha(resolve_data_path(case["mr_path"]))
        ct, _ = read_mha(resolve_data_path(case["ct_path"]))
        mask, _ = read_mha(resolve_data_path(case["mask_path"]))
        # Mid-body and a more cranial slice for orientation check
        zs = [mr.shape[0] // 2, max(0, mr.shape[0] // 3)]
        for z in zs:
            fname = f"{case['split']}_center{case['center']}_{case['patient_id']}_z{z:04d}.png"
            path = out / fname
            _save_panel(
                mr[z],
                ct[z],
                mask[z],
                path,
                patient_id=case["patient_id"],
                center=str(case["center"]),
                split_name=case["split"],
                slice_index=z,
                ct_level=wl,
                ct_width=ww,
            )
            written.append(str(path))

    summary = {
        "n_panels": len(written),
        "patients": [
            {"patient_id": c["patient_id"], "center": c["center"], "split": c["split"]} for c in picks
        ],
        "output_dir": str(out),
        "files": written,
        "purpose": "Visual QA before training: MRI/CT correspondence, orientation, mask, CT windowing",
    }
    (out / "qc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
