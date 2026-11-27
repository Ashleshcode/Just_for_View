#!/usr/bin/env python
"""Synthetic end-to-end software integrity test (NOT a scientific experiment)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.manifest import build_manifest, save_manifest
from synthrad_sct.data.mha_io import write_mha
from synthrad_sct.data.preprocessing import preprocess_case, write_index
from synthrad_sct.data.splitting import make_patient_split, save_split
from synthrad_sct.evaluation.error_maps import spatial_error_map
from synthrad_sct.evaluation.image_metrics import image_metrics
from synthrad_sct.inference.volume_inference import infer_patient_volume, save_prediction_bundle
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint
from synthrad_sct.training.trainer import Pix2PixTrainer


def _make_case(root: Path, pid: str) -> None:
    case = root / pid
    case.mkdir(parents=True)
    zz, yy, xx = np.mgrid[:8, :32, :32]
    mask = (((yy - 16) ** 2 + (xx - 16) ** 2) < 120).astype(np.float32)
    mr = (mask * (50 + zz * 3 + yy)).astype(np.float32)
    ct = (mask * (200 + zz * 15) - 1024 * (1 - mask)).astype(np.float32)
    meta = {
        "spacing": (1.0, 1.0, 1.0),
        "origin": (0.0, 0.0, 0.0),
        "direction": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    }
    write_mha(mr, case / "mr.mha", meta)
    write_mha(ct, case / "ct.mha", meta)
    write_mha(mask, case / "mask.mha", meta)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        root = tmp_path / "HN"
        # Enough cases for a tiny stratified split across centers A/C.
        for i, center in enumerate(["A", "A", "A", "C", "C", "C"]):
            _make_case(root, f"1HN{center}{i:03d}")

        frame = build_manifest(
            root,
            {"mr": "mr.mha", "ct": "ct.mha", "mask": "mask.mha"},
            allowed_centers=["A", "C"],
        )
        assert (frame.validation_status == "valid").all()
        save_manifest(frame, tmp_path / "manifest.csv", tmp_path / "manifest.json")
        split = make_patient_split(frame, seed=42, ratios=(0.5, 0.25, 0.25))
        save_split(split, tmp_path / "split.json")

        records = []
        pre_cfg = {
            "ct_min_hu": -1024,
            "ct_max_hu": 3071,
            "min_mask_fraction": 0.01,
            "image_size": [64, 64],
            "mri_normalization": "robust_percentile",
        }
        for _, row in frame.iterrows():
            records.extend(preprocess_case(row.to_dict(), tmp_path / "processed", pre_cfg))
        index_path = tmp_path / "index.json"
        write_index(records, index_path)

        train_ds = SliceDataset(index_path, patient_ids=split["train"], augmentation={"enabled": False})
        val_ds = SliceDataset(index_path, patient_ids=split["val"], augmentation={"enabled": False})
        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

        cfg = {
            "project": {"name": "synthetic_e2e"},
            "loss": {"adversarial_weight": 1.0, "l1_weight": 100.0},
            "optimizer": {"learning_rate": 2e-4, "beta1": 0.5, "beta2": 0.999},
            "scheduler": {"decay_start_epoch": 1, "total_epochs": 2},
            "training": {
                "epochs": 2,
                "batch_size": 1,
                "amp": False,
                "max_batches_per_epoch": 2,
                "validate_every": 1,
                "save_every": 1,
            },
            "preprocessing": pre_cfg,
            "reproducibility": {"seed": 42},
        }
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(
            {"name": "pix2pix", "base_channels": 16, "num_downs": 6, "input_channels": 1, "output_channels": 1}
        )
        run_dir = tmp_path / "run"
        trainer = Pix2PixTrainer(model, train_loader, val_loader, cfg, run_dir, device)
        trainer.fit()
        ckpt = run_dir / "checkpoints" / "latest.pt"
        assert ckpt.is_file()
        model2 = build_model(
            {"name": "pix2pix", "base_channels": 16, "num_downs": 6, "input_channels": 1, "output_channels": 1}
        )
        load_checkpoint(ckpt, model2, device=device)
        model2.to(device)

        # GT evaluation + error map
        pid = split["test"][0]
        case = frame.loc[frame.patient_id == pid].iloc[0].to_dict()
        result = infer_patient_volume(
            model2.generator,
            case["mr_path"],
            case["mask_path"],
            device,
            ct_path=case["ct_path"],
            image_size=(64, 64),
            min_mask_fraction=0.01,
        )
        assert result["has_ground_truth"]
        err, summary = spatial_error_map(result["sct_hu"], result["gt_ct_hu"], result["mask"])
        assert err.shape == result["sct_hu"].shape
        save_prediction_bundle(result, tmp_path / "preds", pid)

        # MRI-only path
        result_mri = infer_patient_volume(
            model2.generator,
            case["mr_path"],
            case["mask_path"],
            device,
            ct_path=None,
            image_size=(64, 64),
        )
        assert not result_mri["has_ground_truth"]
        assert "error_map_hu" not in result_mri

        # Metric sanity on identical arrays
        m = image_metrics(result["gt_ct_hu"][0], result["gt_ct_hu"][0], result["mask"][0])
        assert m["mae_hu"] == 0.0

        print(
            json.dumps(
                {
                    "status": "PASS",
                    "note": "Synthetic integrity test only — not a scientific result",
                    "slices": len(records),
                    "checkpoint": str(ckpt),
                    "error_summary": summary,
                    "device": str(device),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
