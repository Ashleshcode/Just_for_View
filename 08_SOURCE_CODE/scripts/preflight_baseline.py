#!/usr/bin/env python
"""Preflight checks for the first full Pix2Pix baseline (does not train)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import yaml

from synthrad_sct.config import load_config
from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.training.scheduler import build_scheduler, lr_multiplier


def main() -> int:
    report: dict = {"status": "READY", "checks": []}

    def ok(name: str, detail: object) -> None:
        report["checks"].append({"name": name, "pass": True, "detail": detail})

    def fail(name: str, detail: object) -> None:
        report["status"] = "BLOCKED"
        report["checks"].append({"name": name, "pass": False, "detail": detail})

    cfg = load_config("configs/pix2pix_256.yaml")
    report["effective_config"] = {
        "project": cfg["project"]["name"],
        "dataset_root": cfg["dataset"]["root"],
        "manifest": cfg["paths"]["manifest_csv"],
        "split": cfg["split"]["output"],
        "index": cfg["preprocessing"]["index_path"],
        "model": cfg["model"],
        "preprocessing": {
            k: cfg["preprocessing"][k]
            for k in (
                "image_size",
                "ct_min_hu",
                "ct_max_hu",
                "mri_normalization",
                "use_mask",
                "min_mask_fraction",
            )
        },
        "loss": cfg["loss"],
        "optimizer": cfg["optimizer"],
        "scheduler": cfg["scheduler"],
        "training": {
            k: cfg["training"][k]
            for k in (
                "epochs",
                "batch_size",
                "amp",
                "grad_accum_steps",
                "num_workers",
                "validate_every",
                "save_every",
                "seed",
                "debug",
                "max_batches_per_epoch",
            )
        },
        "reproducibility": cfg["reproducibility"],
        "env_SYNTHRAD_DATASET_ROOT": os.environ.get("SYNTHRAD_DATASET_ROOT"),
    }

    root = Path(cfg["dataset"]["root"])
    if root.exists():
        ok("dataset_root_exists", str(root.resolve()))
    else:
        fail("dataset_root_exists", str(root))

    for label, path in [
        ("manifest", cfg["paths"]["manifest_csv"]),
        ("split", cfg["split"]["output"]),
        ("index", cfg["preprocessing"]["index_path"]),
    ]:
        if Path(path).is_file():
            ok(f"{label}_exists", path)
        else:
            fail(f"{label}_exists", path)

    if cfg["training"].get("debug"):
        fail("debug_flag", True)
    else:
        ok("debug_flag", False)

    if cfg["training"].get("max_batches_per_epoch") is not None:
        fail("max_batches_per_epoch", cfg["training"]["max_batches_per_epoch"])
    else:
        ok("max_batches_per_epoch", None)

    expected = {
        "epochs": 100,
        "batch_size": 2,
        "amp": True,
        "image_size": [256, 256],
        "lr": 0.0002,
        "l1": 100.0,
        "base_channels": 64,
        "num_downs": 8,
    }
    if cfg["training"]["epochs"] != expected["epochs"]:
        fail("epochs", cfg["training"]["epochs"])
    else:
        ok("epochs", 100)
    if cfg["training"]["batch_size"] != expected["batch_size"]:
        fail("batch_size", cfg["training"]["batch_size"])
    else:
        ok("batch_size", 2)
    if cfg["training"]["amp"] is not True:
        fail("amp", cfg["training"]["amp"])
    else:
        ok("amp", True)
    if cfg["preprocessing"]["image_size"] != expected["image_size"]:
        fail("image_size", cfg["preprocessing"]["image_size"])
    else:
        ok("image_size", [256, 256])
    if float(cfg["optimizer"]["learning_rate"]) != expected["lr"]:
        fail("learning_rate", cfg["optimizer"]["learning_rate"])
    else:
        ok("learning_rate", 2e-4)
    if float(cfg["loss"]["l1_weight"]) != expected["l1"]:
        fail("l1_weight", cfg["loss"]["l1_weight"])
    else:
        ok("l1_weight", 100.0)
    if int(cfg["model"]["base_channels"]) != expected["base_channels"]:
        fail("base_channels", cfg["model"]["base_channels"])
    else:
        ok("base_channels", 64)
    if int(cfg["model"]["num_downs"]) != expected["num_downs"]:
        fail("num_downs", cfg["model"]["num_downs"])
    else:
        ok("num_downs", 8)

    split = load_split(cfg["split"]["output"])
    assert_no_overlap(split)
    index_path = Path(cfg["preprocessing"]["index_path"])
    train_ds = SliceDataset(index_path, patient_ids=split["train"], augmentation={"enabled": False})
    val_ds = SliceDataset(index_path, patient_ids=split["val"], augmentation={"enabled": False})
    report["dataset_counts"] = {
        "train_patients": len(split["train"]),
        "val_patients": len(split["val"]),
        "test_patients": len(split["test"]),
        "train_slices": len(train_ds),
        "val_slices": len(val_ds),
    }
    if len(train_ds) != 8750 or len(val_ds) != 1969:
        fail("slice_counts", report["dataset_counts"])
    else:
        ok("slice_counts", report["dataset_counts"])

    recs = json.loads(index_path.read_text(encoding="utf-8"))
    train_recs = [r for r in recs if r["patient_id"] in set(split["train"])][:5]
    paths_ok = all(str(r["path"]).replace("\\", "/").startswith("data/processed/") for r in train_recs)
    ids_ok = all(str(r["patient_id"]).startswith("1HN") for r in train_recs)
    centers_ok = all(r.get("center") in {"A", "C"} for r in train_recs)
    if paths_ok and ids_ok and centers_ok:
        ok(
            "real_synthrad_provenance",
            [{k: r[k] for k in ("patient_id", "center", "split", "slice_index")} for r in train_recs],
        )
    else:
        fail("real_synthrad_provenance", train_recs)

    # Scheduler multipliers
    mults = {e: lr_multiplier(e, decay_start_epoch=50, total_epochs=100) for e in (0, 49, 50, 51, 99)}
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=2e-4)
    sched = build_scheduler(opt, total_epochs=100, decay_start_epoch=50)
    lrs = {}
    for epoch in range(100):
        # Match trainer order: optimizer.step() then scheduler.step()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["params"][0].grad = torch.zeros_like(opt.param_groups[0]["params"][0])
        opt.step()
        sched.step()
        lrs[epoch] = float(opt.param_groups[0]["lr"])
    report["scheduler"] = {
        "multipliers": mults,
        "lr_after_epoch": {str(k): lrs[k] for k in (0, 49, 50, 51, 99)},
        "note": "Trainer calls sched.step() once per epoch after optimizer updates.",
    }
    if abs(lrs[0] - 2e-4) > 1e-12 or abs(lrs[49] - 2e-4) > 1e-12:
        fail("scheduler_constant_phase", lrs[49])
    else:
        ok("scheduler_constant_phase", {"lr_after_0": lrs[0], "lr_after_49": lrs[49]})
    # Decay window: still ~base at epoch 50 boundary, then strictly decreasing
    if not (lrs[51] < lrs[50] and lrs[50] <= 2e-4 + 1e-12):
        fail("scheduler_decay_starts", {"lr50": lrs[50], "lr51": lrs[51]})
    else:
        ok("scheduler_decay_starts", {"lr50": lrs[50], "lr51": lrs[51]})
    if lrs[99] > 1e-6:
        fail("scheduler_final_near_zero", lrs[99])
    else:
        ok("scheduler_final_near_zero", lrs[99])

    # Debug run inspection
    run = Path("outputs/runs/20261008_222054_debug_pipeline_seed42")
    if not run.is_dir():
        fail("debug_run_dir", str(run))
    else:
        dbg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        env = json.loads((run / "environment.json").read_text(encoding="utf-8"))
        train_csv = (run / "train_metrics.csv").read_text(encoding="utf-8")
        detail = {
            "dataset_root": dbg["dataset"]["root"],
            "debug": dbg["training"].get("debug"),
            "max_batches": dbg["training"].get("max_batches_per_epoch"),
            "cuda_available": env.get("cuda_available"),
            "gpu_name": env.get("gpu_name") or env.get("gpu"),
            "latest_ckpt": (run / "checkpoints" / "latest.pt").is_file(),
            "samples": sorted(p.name for p in (run / "samples").glob("*.png")),
            "train_csv_lines": len(train_csv.strip().splitlines()),
        }
        if (
            "SynthRAD2025" in str(dbg["dataset"]["root"])
            and dbg["training"].get("debug") is True
            and detail["latest_ckpt"]
            and detail["train_csv_lines"] >= 2
            and env.get("cuda_available") is True
        ):
            ok("debug_run_verified", detail)
        else:
            fail("debug_run_verified", detail)

    # Checkpoint direction constants used by trainer
    report["checkpoint_logic"] = {
        "primary": "validation mae_hu (lower is better) → best_mae.pt",
        "also_saved": ["best_psnr.pt (higher)", "best_ssim.pt (higher)", "latest.pt", "epoch_XXXX.pt"],
        "directions": {"mae_hu": "lower", "psnr": "higher", "ssim": "higher"},
    }
    ok("checkpoint_directions_documented", report["checkpoint_logic"])

    out = Path("outputs/reports/preflight_baseline.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")
    return 0 if report["status"] == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
