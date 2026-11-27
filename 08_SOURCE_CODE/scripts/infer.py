#!/usr/bin/env python
"""MRI-only inference: MRI → sCT (no ground-truth CT, no error map)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from synthrad_sct.config import load_config, model_config_with_adversarial
from synthrad_sct.evaluation.visualization import save_mri_sct_pair
from synthrad_sct.inference.volume_inference import infer_patient_volume, save_prediction_bundle
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint
from synthrad_sct.utils.device import get_device


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/pix2pix_256.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mr", required=True, help="Path to MRI MHA")
    p.add_argument("--mask", required=True, help="Path to patient outline mask MHA")
    p.add_argument("--patient-id", default="mri_only_case")
    p.add_argument("--output", default="outputs/predictions/mri_only")
    args = p.parse_args()

    cfg = load_config(args.config)

    # Storage preflight before model load / inference (read-only; never deletes).
    from synthrad_sct.utils.storage_guard import preflight_expensive_job

    storage_pf = preflight_expensive_job(cfg=cfg, job="bulk_inference", n_patients=1)
    print(json.dumps({"STORAGE_PREFLIGHT": storage_pf.to_dict()}, indent=2, default=str))
    if not storage_pf.ok:
        print(
            "ERROR: storage preflight blocked inference launch.\n"
            + "\n".join(f"- {r}" for r in storage_pf.reasons)
            + "\nSafe next step: free disk space or adjust storage thresholds after review. "
            "The guard never auto-deletes. Inspect: python scripts/storage_report.py",
            file=sys.stderr,
        )
        return 2

    device = get_device()
    model = build_model(model_config_with_adversarial(cfg))
    load_checkpoint(args.checkpoint, model, device=device)
    model.to(device).eval()

    pre = cfg["preprocessing"]
    result = infer_patient_volume(
        model.generator,
        args.mr,
        args.mask,
        device,
        ct_path=None,
        image_size=tuple(pre["image_size"]),
        min_mask_fraction=float(pre["min_mask_fraction"]),
        mri_normalization=pre["mri_normalization"],
        ct_min_hu=float(pre["ct_min_hu"]),
        ct_max_hu=float(pre["ct_max_hu"]),
    )
    assert not result["has_ground_truth"]
    out = save_prediction_bundle(result, args.output, args.patient_id)

    from synthrad_sct.data.mha_io import read_mha

    mr, _ = read_mha(args.mr)
    zs = result["retained_indices"]
    z = zs[len(zs) // 2] if zs else mr.shape[0] // 2
    save_mri_sct_pair(
        mr[z],
        result["sct_hu"][z],
        Path(out) / f"mri_sct_slice_{z:04d}.png",
        patient_id=args.patient_id,
        slice_index=z,
        ct_level=float(cfg.get("evaluation", {}).get("ct_window_level", 40)),
        ct_width=float(cfg.get("evaluation", {}).get("ct_window_width", 400)),
    )
    print(f"MRI-only sCT written to {out}")
    print("Note: no ground-truth-based spatial error map (CT unavailable).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
