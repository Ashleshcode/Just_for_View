#!/usr/bin/env python
"""Train Pix2Pix MRI→sCT with AMP, validation, and checkpointing."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from torch.utils.data import DataLoader

from synthrad_sct.config import (
    apply_debug_overrides,
    load_config,
    model_config_with_adversarial,
    save_config,
)
from synthrad_sct.data.cohort import (
    CohortValidationError,
    validate_index_records_cohort,
    validate_split_cohort,
)
from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.data.transforms import PairedAugmentor
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.review_point import (
    REVIEW_PAUSE_EXIT_CODE,
    REVIEW_PAUSE_STATUS,
    resume_requires_review_approval,
)
from synthrad_sct.training.trainer import Pix2PixTrainer
from synthrad_sct.utils.device import describe_device, get_device
from synthrad_sct.utils.logging import setup_logging
from synthrad_sct.utils.performance import (
    apply_runtime_performance_flags,
    maybe_channels_last,
    maybe_compile_module,
)
from synthrad_sct.utils.reproducibility import write_reproducibility
from synthrad_sct.utils.seed import set_seed


def _mri_neighbour_radius_from_cfg(cfg: dict) -> int:
    ds = cfg.get("dataset") or {}
    return int(ds.get("mri_neighbour_radius", 0))


def _assert_model_dataset_channels(model, dataset: SliceDataset) -> None:
    model_ch = int(model.generator.in_channels)
    data_ch = int(dataset.mri_input_channels)
    if model_ch != data_ch:
        raise ValueError(
            f"model.input_channels / generator.in_channels={model_ch} != "
            f"dataset.mri_input_channels={data_ch} "
            f"(mri_neighbour_radius={dataset.mri_neighbour_radius}). "
            "Fix the configuration before training."
        )


def _startup_banner(cfg: dict, train_ds, val_ds, device) -> None:
    split_path = Path(cfg["split"]["output"])
    split = load_split(split_path) if split_path.is_file() else {}
    index_path = cfg["preprocessing"]["index_path"]
    info = {
        "PROJECT": cfg["project"]["name"],
        "DATASET": "SynthRAD2025 Task 1 HN",
        "DATASET_ROOT": cfg["dataset"]["root"],
        "PROCESSED_INDEX": index_path,
        "SPLIT_FILE": cfg["split"]["output"],
        "TRAIN": {
            "patients": len(split.get("train", [])),
            "slices": len(train_ds),
        },
        "VALIDATION": {
            "patients": len(split.get("val", [])),
            "slices": len(val_ds) if val_ds is not None else 0,
        },
        "INTERNAL_TEST_PATIENTS": len(split.get("test", [])),
        "CENTER_DISTRIBUTION": (split.get("meta") or {}).get("center_counts"),
        "MODEL": {
            "name": cfg["model"]["name"],
            "generator": cfg["model"].get("generator"),
            "discriminator": cfg["model"].get("discriminator"),
            "base_channels": cfg["model"].get("base_channels"),
            "num_downs": cfg["model"].get("num_downs"),
        },
        "CONFIGURATION": {
            "image_size": cfg["preprocessing"]["image_size"],
            "batch_size": cfg["training"]["batch_size"],
            "epochs": cfg["training"]["epochs"],
            "learning_rate": cfg["optimizer"]["learning_rate"],
            "lambda_L1": cfg["loss"]["l1_weight"],
            "AMP": cfg["training"].get("amp"),
            "debug": cfg["training"].get("debug"),
            "max_batches_per_epoch": cfg["training"].get("max_batches_per_epoch"),
            "scheduler": cfg.get("scheduler"),
            "seed": cfg["reproducibility"]["seed"],
            "validate_every": cfg["training"].get("validate_every"),
            "num_workers": cfg["training"].get("num_workers"),
            "persistent_workers": cfg["training"].get("persistent_workers"),
            "prefetch_factor": cfg["training"].get("prefetch_factor"),
        },
        "EARLY_STOPPING": cfg.get("early_stopping") or {},
        "LOSS_WEIGHTING": {
            "bone_weighted_l1": (cfg.get("loss") or {}).get("bone_weighted_l1"),
            "adaptive_tissue_l1": (cfg.get("loss") or {}).get("adaptive_tissue_l1"),
        },
        "PERFORMANCE": cfg.get("performance") or {},
        "VALIDATION_CFG": cfg.get("validation") or {},
        "REVIEW": cfg.get("review") or {},
        "GPU": describe_device(device),
        "AUGMENTATION": PairedAugmentor(cfg.get("augmentation", {})).describe(),
        "PRIMARY_CHECKPOINT": "best_mae.pt (lowest validation mae_hu)",
        "NOTE": "Checkpoint selection and early stopping use validation only; test set is never used for training decisions.",
    }
    print(json.dumps(info, indent=2, default=str))
    # Hard guardrails for accidental wrong-mode full runs
    if cfg["training"].get("debug"):
        print("WARNING: training.debug=true — this is NOT a full baseline run.", file=sys.stderr)
    if cfg["training"].get("max_batches_per_epoch") is not None:
        print(
            "WARNING: max_batches_per_epoch is set — epoch will be truncated.",
            file=sys.stderr,
        )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/pix2pix_256.yaml")
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--init-generator",
        default=None,
        help="Load generator weights only from a checkpoint (warm start). "
        "Does not restore optimizer, scheduler, scaler, or epoch. "
        "Mutually exclusive with --resume.",
    )
    p.add_argument(
        "--run-dir",
        default=None,
        help="Existing run directory. With --approve-review, defaults to the "
        "parent of the resume checkpoint's checkpoints/ folder.",
    )
    p.add_argument(
        "--approve-review",
        action="store_true",
        help="Approve continuation past a review-pause checkpoint (required; "
        "does not auto-continue merely because a checkpoint exists).",
    )
    p.add_argument("--debug", action="store_true")
    p.add_argument("--index", default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.debug or cfg["training"].get("debug"):
        cfg = apply_debug_overrides(cfg)
        # Prefer dedicated debug model depth if present in debug.yaml already merged.
        if args.debug and Path("configs/debug.yaml").is_file() and "debug" in args.config:
            pass
    # Config-level approval (documented alternative to --approve-review).
    if bool((cfg.get("review") or {}).get("continue_approved", False)):
        args.approve_review = True

    setup_logging(cfg.get("logging", {}).get("level", "INFO"))
    seed = int(cfg["reproducibility"]["seed"])
    set_seed(seed, deterministic_cudnn=bool(cfg["reproducibility"].get("deterministic_cudnn")))

    index_path = Path(args.index or cfg["preprocessing"]["index_path"])
    split_path = Path(cfg["split"]["output"])
    manifest_path = Path(cfg["paths"]["manifest_csv"])

    for required, label in [
        (Path(cfg["dataset"]["root"]), "dataset root"),
        (manifest_path, "manifest"),
        (split_path, "split"),
        (index_path, "processed index"),
    ]:
        # Dataset root may be absent only in pure synthetic/debug offline tests;
        # for real training, fail clearly.
        if label != "dataset root" and not required.exists():
            print(f"ERROR: missing {label}: {required}", file=sys.stderr)
            print("Run: build_manifest → make_split → preprocess", file=sys.stderr)
            return 1

    split = load_split(split_path)
    assert_no_overlap(split)

    lic = cfg.get("licensing", {})
    allowed_centers = lic.get("allowed_centers", ["A", "C"])
    if str(cfg.get("dataset", {}).get("anatomy", "HN")).upper() != "HN":
        print("ERROR: this project only supports SynthRAD Task 1 HN anatomy.", file=sys.stderr)
        return 1
    try:
        validate_split_cohort(split, allowed_centers=allowed_centers)
        index_records = json.loads(index_path.read_text(encoding="utf-8"))
        train_val_ids = set(split["train"]) | set(split["val"])
        validate_index_records_cohort(
            index_records,
            allowed_centers=allowed_centers,
            patient_ids=train_val_ids,
        )
    except CohortValidationError as exc:
        print(f"ERROR: cohort validation failed: {exc}", file=sys.stderr)
        return 1

    mri_radius = _mri_neighbour_radius_from_cfg(cfg)
    train_ds = SliceDataset(
        index_path,
        patient_ids=split["train"],
        augmentation=cfg.get("augmentation"),
        seed=seed,
        mri_neighbour_radius=mri_radius,
    )
    val_ds = SliceDataset(
        index_path,
        patient_ids=split["val"],
        augmentation={"enabled": False},
        seed=seed,
        mri_neighbour_radius=mri_radius,
    )
    if len(train_ds) == 0:
        print("ERROR: training set has 0 slices", file=sys.stderr)
        return 1

    device = get_device(prefer_cuda=bool(cfg.get("hardware", {}).get("prefer_cuda", True)))

    # Storage preflight (read-only checks; never deletes). Blocks critical shortages.
    from synthrad_sct.utils.storage_guard import preflight_expensive_job

    storage_pf = preflight_expensive_job(cfg=cfg, job="training")
    print(json.dumps({"STORAGE_PREFLIGHT": storage_pf.to_dict()}, indent=2, default=str))
    if not storage_pf.ok:
        print(
            "ERROR: storage preflight blocked training launch.\n"
            + "\n".join(f"- {r}" for r in storage_pf.reasons)
            + "\nSafe next step: free disk space or adjust configs storage.* thresholds "
            "after explicit review. The guard never auto-deletes files. "
            "Inspect with: python scripts/storage_report.py",
            file=sys.stderr,
        )
        return 2

    # Optional performance overrides after seed (seed may set cudnn.benchmark).
    perf_applied = apply_runtime_performance_flags(cfg, device)
    _startup_banner(cfg, train_ds, val_ds, device)
    print(json.dumps({"PERFORMANCE_APPLIED": perf_applied}, indent=2))
    print(
        json.dumps(
            {
                "MRI_STACK": {
                    "mri_neighbour_radius": mri_radius,
                    "dataset_mri_input_channels": train_ds.mri_input_channels,
                    "config_model_input_channels": int(
                        (cfg.get("model") or {}).get("input_channels", 1)
                    ),
                }
            },
            indent=2,
        )
    )

    train_cfg = cfg["training"]
    n_workers = int(train_cfg.get("num_workers", 0))
    loader_kwargs: dict = dict(
        batch_size=int(train_cfg["batch_size"]),
        num_workers=n_workers,
        pin_memory=bool(train_cfg.get("pin_memory", True)) and device.type == "cuda",
    )
    if n_workers > 0:
        loader_kwargs["persistent_workers"] = bool(train_cfg.get("persistent_workers", False))
        prefetch = train_cfg.get("prefetch_factor")
        if prefetch is not None:
            loader_kwargs["prefetch_factor"] = int(prefetch)

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs) if len(val_ds) else None

    model = build_model(model_config_with_adversarial(cfg))
    try:
        _assert_model_dataset_channels(model, train_ds)
        _assert_model_dataset_channels(model, val_ds)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(model.summary(image_size=int(cfg["preprocessing"]["image_size"][0])), indent=2))
    perf = cfg.get("performance") or {}
    model = maybe_channels_last(model, bool(perf.get("channels_last", False)))
    if bool(perf.get("torch_compile", False)):
        # Compile submodules separately; full GAN graph capture is fragile.
        model.generator = maybe_compile_module(
            model.generator,
            True,
            mode=str(perf.get("torch_compile_mode", "default")),
        )
        if model.discriminator is not None:
            model.discriminator = maybe_compile_module(
                model.discriminator,
                True,
                mode=str(perf.get("torch_compile_mode", "default")),
            )

    resume_path = Path(args.resume) if args.resume else None
    init_gen_path = Path(args.init_generator) if args.init_generator else None
    if resume_path is not None and init_gen_path is not None:
        print(
            "ERROR: --resume and --init-generator are mutually exclusive "
            "(resume restores optim/sched/epoch; init-generator is weights-only).",
            file=sys.stderr,
        )
        return 1
    if init_gen_path is not None and not init_gen_path.is_file():
        print(f"ERROR: --init-generator checkpoint not found: {init_gen_path}", file=sys.stderr)
        return 1
    if resume_path is not None:
        if not resume_path.is_file():
            print(f"ERROR: resume checkpoint not found: {resume_path}", file=sys.stderr)
            return 1
        # Gate review-pause checkpoints before creating/touching run dirs.
        import torch

        ckpt_probe = torch.load(resume_path, map_location="cpu", weights_only=False)
        blocked, msg = resume_requires_review_approval(
            ckpt_probe, approve=bool(args.approve_review)
        )
        if blocked:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 1

    if args.run_dir:
        run = Path(args.run_dir)
        if not run.is_dir():
            print(f"ERROR: --run-dir does not exist: {run}", file=sys.stderr)
            return 1
    elif resume_path is not None and args.approve_review:
        # Continue logging in the original run directory (do not create a sibling).
        run = resume_path.resolve().parent.parent
        if not (run / "checkpoints").is_dir():
            print(
                f"ERROR: cannot infer run directory from checkpoint {resume_path}; "
                "pass --run-dir explicitly.",
                file=sys.stderr,
            )
            return 1
    else:
        run = (
            Path(cfg["paths"]["outputs"])
            / "runs"
            / f"{datetime.now():%Y%m%d_%H%M%S}_{cfg['project']['name']}_seed{seed}"
        )
        run.mkdir(parents=True)

    # Never overwrite an existing resolved config on approve-resume; append a note.
    cfg_path = run / "config.yaml"
    if cfg_path.is_file() and (args.approve_review or args.run_dir):
        note = run / "resume_after_review.json"
        note.write_text(
            json.dumps(
                {
                    "resume_checkpoint": str(resume_path) if resume_path else None,
                    "approve_review": bool(args.approve_review),
                    "config_cli": args.config,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        save_config(cfg, cfg_path)
        write_reproducibility(
            run, cfg, device=device, manifest_path=manifest_path, split_path=split_path
        )

    trainer = Pix2PixTrainer(model, train_loader, val_loader, cfg, run, device)
    if init_gen_path is not None:
        trainer.load_generator_weights_only(init_gen_path)
        (run / "init_generator.json").write_text(
            json.dumps(
                {
                    "init_generator": str(init_gen_path),
                    "note": "generator weights only; fresh optimizer/scheduler/epoch",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if resume_path is not None:
        trainer.resume(resume_path, approve_review=bool(args.approve_review))
    out = trainer.fit()
    if trainer.stop_status == REVIEW_PAUSE_STATUS:
        print(
            f"REVIEW PAUSE (not full-schedule completion): {out} | "
            f"exit_code={REVIEW_PAUSE_EXIT_CODE}"
        )
        return REVIEW_PAUSE_EXIT_CODE
    print(f"Training complete: {out} | status={trainer.stop_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
