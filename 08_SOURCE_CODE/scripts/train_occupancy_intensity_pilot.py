#!/usr/bin/env python
"""Option B occupancy×intensity pilot trainer entrypoint.

Fail-closed by default: exits before dataset/checkpoint/CUDA factories unless
``OPTION_B_TRAINING_AUTHORISED=1`` and ``--arm`` are provided.

Historical ``scripts/train_native_patch.py`` is unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

from synthrad_sct.training.occupancy_intensity_pilot import (  # noqa: E402
    EXPECTED_V1_SHA,
    PilotConfigError,
    resolve_option_b_pilot_config,
    sha256_file,
    validate_pilot_config,
)
from synthrad_sct.training.option_b_training_loop import (  # noqa: E402
    PilotFactories,
    PilotSafetyError,
    assert_consumer_seed101_reference_ready,
    assert_training_authorised,
    load_v1_generator_weights,
    prepare_and_run_authorised_pilot,
    reject_test_split,
    validate_c_gate_artifact,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Option B pilot trainer (fail-closed)")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument(
        "--arm",
        default=None,
        help="Explicit arm name (M0/A/B/C); required for authorised training",
    )
    p.add_argument(
        "--dry-validate-config",
        action="store_true",
        help="Validate fully resolved config only; never open data/checkpoints/CUDA",
    )
    p.add_argument("--init-generator", type=Path, default=None)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--digest-store-dir", type=Path, default=None)
    p.add_argument("--c-gate-artifact", type=Path, default=None)
    p.add_argument("--split", type=Path, default=None)
    p.add_argument("--index", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None)
    args = p.parse_args(argv)

    cfg_path = args.config
    if not cfg_path.is_file():
        cfg_path = _REPO / args.config
    if not cfg_path.is_file():
        print(f"ERROR: config not found: {args.config}", file=sys.stderr)
        return 2

    overrides = {
        "split": args.split,
        "index": args.index,
        "manifest": args.manifest,
        "init_generator": args.init_generator,
        "output_root": args.output_root,
        "digest_store_dir": args.digest_store_dir,
        "c_gate_artifact": args.c_gate_artifact,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}

    try:
        resolved = resolve_option_b_pilot_config(cfg_path, cli_overrides=overrides or None)
        reject_test_split(resolved.cfg)
    except (PilotConfigError, PilotSafetyError, FileNotFoundError, ValueError) as exc:
        print(f"PILOT_CONFIG_REJECTED: {exc}", file=sys.stderr)
        return 3

    info = resolved.info
    print(
        f"PILOT_CONFIG_OK arm={info['arm']} seed={info['seed']} "
        f"alpha={info['alpha']} beta={info['beta']}"
    )
    print("RESOLVED_SUMMARY " + json.dumps(resolved.summary, sort_keys=True))

    if args.dry_validate_config:
        if info["requires_c_gate_artifact"]:
            # Structural contract: path must be provided for future launch; if provided, validate artifact
            art = args.c_gate_artifact or (resolved.cfg.get("occupancy_intensity_pilot") or {}).get(
                "c_gate_artifact"
            )
            if art is None:
                print(
                    "C_GATE_CONTRACT: c_gate_artifact required for C-101 launch "
                    "(not sufficient for training authorisation)",
                    file=sys.stderr,
                )
                return 6
            try:
                validate_c_gate_artifact(Path(art), expected_config_sha=resolved.config_sha256)
                print("C_GATE_ARTIFACT_STRUCTURALLY_OK")
            except PilotSafetyError as exc:
                print(f"C_GATE_REJECTED: {exc}", file=sys.stderr)
                return 6
        return 0

    # ----- authorisation gate BEFORE dataset/checkpoint/CUDA factories -----
    try:
        if args.arm is None:
            raise PilotSafetyError("authorised training requires explicit --arm")
        assert_training_authorised(arm=info["arm"], require_arm_cli=args.arm)
    except PilotSafetyError as exc:
        print(f"REFUSING_TRAINING: {exc}", file=sys.stderr)
        return 4

    try:
        return _run_authorised(resolved, args)
    except PilotSafetyError as exc:
        print(f"PILOT_SAFETY: {exc}", file=sys.stderr)
        return 7
    except Exception as exc:
        print(f"PILOT_ERROR: {exc}", file=sys.stderr)
        return 8


def _run_authorised(resolved: Any, args: Any) -> int:
    """Construct real-data factories and run. Only reachable after AUTH env=1."""
    import json as _json
    import os

    import pandas as pd
    import torch

    from synthrad_sct.data.native_patch_dataset import build_train_epoch_dataset
    from synthrad_sct.data.native_volume_store import (
        NativeVolumeLRU,
        build_native_volume_record,
        load_volume_memmap,
        save_volume_memmap,
    )
    from synthrad_sct.data.patch_sampling import verify_train_slice_count
    from synthrad_sct.data.splitting import assert_no_overlap, load_split
    from synthrad_sct.models.unet import UNetGenerator
    from synthrad_sct.models.unet_with_occupancy import UNetWithOccupancy
    from synthrad_sct.training.epoch_draw_store_lifecycle import (
        assert_ready_for_new_epoch_store,
        delete_draw_store_file,
        finalize_completed_epoch_draw_store,
        list_draw_stores,
    )
    from synthrad_sct.utils.seed import set_seed

    cfg = resolved.cfg
    info = resolved.info

    out_root = Path(
        args.output_root
        or (cfg.get("occupancy_intensity_pilot") or {}).get("output_root")
        or (_REPO / "outputs" / "runs" / "option_b_pilot")
    )
    digest_store = Path(
        args.digest_store_dir
        or (cfg.get("occupancy_intensity_pilot") or {}).get("digest_store_dir")
        or (out_root / "_seed101_digest_store")
    )
    # Consumers fail before checkpoint/dataset/CUDA factories when M0-101 reference is absent.
    assert_consumer_seed101_reference_ready(
        arm=str(info["arm"]),
        seed=int(info["seed"]),
        store_dir=digest_store,
    )

    init_path = Path(
        args.init_generator
        or (cfg.get("occupancy_intensity_pilot") or {}).get("init_generator")
        or ""
    )
    if not init_path.is_file():
        raise PilotSafetyError("--init-generator is required for authorised training")

    gen_sd = load_v1_generator_weights(
        checkpoint_path=init_path,
        expected_sha=EXPECTED_V1_SHA,
        sha_fn=sha256_file,
        torch_load_fn=lambda p: torch.load(p, map_location="cpu", weights_only=False),
    )
    actual_sha = sha256_file(init_path)

    split_path = Path(args.split or cfg.get("split", {}).get("output", ""))
    index_path = Path(args.index or cfg.get("preprocessing", {}).get("index_path", ""))
    manifest_path = Path(args.manifest or cfg.get("paths", {}).get("manifest_csv", ""))
    for label, path in [("split", split_path), ("index", index_path), ("manifest", manifest_path)]:
        if not path.is_file():
            raise PilotSafetyError(f"missing {label}: {path}")

    split = load_split(split_path)
    assert_no_overlap(split)
    train_ids = list(split["train"])
    forbidden = set(split["val"]) | set(split["test"])
    index_records = _json.loads(index_path.read_text(encoding="utf-8"))
    verify_train_slice_count(index_records, train_ids)

    seed = int(info["seed"])
    set_seed(seed, deterministic_cudnn=bool(cfg.get("reproducibility", {}).get("deterministic_cudnn")))

    prefer_cuda = bool(cfg.get("hardware", {}).get("prefer_cuda", True))
    device = torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")

    pt = cfg.get("patch_training") or {}
    cache_root = _REPO / str(pt.get("native_cache_dir", "outputs/native_volume_cache"))
    manifest = pd.read_csv(manifest_path)
    pre = cfg["preprocessing"]

    def ensure_volume(pid: str):
        if pid in forbidden:
            raise PilotSafetyError(f"refusing forbidden patient id {pid}")
        cdir = cache_root / pid
        if (cdir / "native_volume_meta.json").is_file():
            return load_volume_memmap(cdir, mmap_mode="r")
        row = manifest.loc[manifest.patient_id == pid]
        if row.empty:
            raise KeyError(pid)
        case = row.iloc[0].to_dict()
        rec = build_native_volume_record(
            case,
            ct_min_hu=float(pre["ct_min_hu"]),
            ct_max_hu=float(pre["ct_max_hu"]),
            mri_normalization=str(pre.get("mri_normalization", "robust_percentile")),
            min_mask_fraction=float(pre.get("min_mask_fraction", 0.01)),
        )
        save_volume_memmap(rec, cache_root)
        return load_volume_memmap(cache_root / pid, mmap_mode="r")

    lru = NativeVolumeLRU(int(pt.get("lru_capacity", 4)), loader=ensure_volume)

    run_dir = out_root / f"{info['arm']}_{info['seed']}"
    # Large epoch memmaps must NOT land in Windows %TEMP% on C:.
    # Default: D: under this trial repo (override via OPTION_B_DRAW_STORE_ROOT).
    draw_store_root = Path(
        os.environ.get(
            "OPTION_B_DRAW_STORE_ROOT",
            str(_REPO / "outputs" / "temp" / "epoch_draw_store"),
        )
    )
    if draw_store_root.resolve().drive.upper() == "C:":
        raise PilotSafetyError(
            f"refusing draw_store on C: drive: {draw_store_root} "
            "(set OPTION_B_DRAW_STORE_ROOT to a non-C volume, typically D:)"
        )
    draw_store_dir = draw_store_root / f"{info['arm']}_{info['seed']}"
    draw_store_dir.mkdir(parents=True, exist_ok=True)
    print(f"DRAW_STORE_DIR {draw_store_dir}")

    _draw_prev: dict[str, Any] = {"ds": None, "store": None}

    def _finalize_prev_draw_store() -> None:
        if _draw_prev["ds"] is None and _draw_prev["store"] is None:
            return
        finalize_completed_epoch_draw_store(
            store_path=_draw_prev["store"],
            dataset=_draw_prev["ds"],
            loader=None,
        )
        _draw_prev["ds"] = None
        _draw_prev["store"] = None

    def open_train_batches(epoch: int):
        _finalize_prev_draw_store()
        leftovers = list_draw_stores(draw_store_dir)
        for leftover in leftovers:
            delete_draw_store_file(leftover)
        assert_ready_for_new_epoch_store(draw_store_dir)
        ds, stats = build_train_epoch_dataset(
            train_patient_ids=train_ids,
            get_volume=lru.get,
            epoch=epoch,
            base_seed=seed,
            augmentation=cfg.get("augmentation"),
            forbidden_ids=forbidden,
            max_draws=None,
            draw_store_dir=draw_store_dir,
            keep_arrays_in_memory=False,
        )
        from torch.utils.data import DataLoader

        _draw_prev["ds"] = ds
        _draw_prev["store"] = Path(stats.draw_store_path) if stats.draw_store_path else None
        loader = DataLoader(
            ds,
            batch_size=int(cfg["training"]["batch_size"]),
            shuffle=False,
            num_workers=int(cfg["training"].get("num_workers", 0)),
        )
        for batch in loader:
            yield batch

    unet = UNetGenerator(1, 1, 64, 8)
    model = UNetWithOccupancy(
        unet,
        head_init_seed=seed,
        p_occ=float((cfg.get("occupancy_intensity_pilot") or {}).get("p_occ", 0.1075547)),
    )

    factories = PilotFactories(
        open_train_batches=open_train_batches,
        load_generator_state_dict=lambda: gen_sd,
        sha256_bytes_or_path=lambda x: sha256_file(Path(x)),
        get_torch_device=lambda: device,
        train_patient_ids=train_ids,
    )

    result = None
    try:
        result = prepare_and_run_authorised_pilot(
            cfg=cfg,
            arm_cli=str(args.arm),
            run_dir=run_dir,
            digest_store_dir=digest_store,
            factories=factories,
            model=model,
            config_sha256=resolved.config_sha256,
            source_revision="option_b_pilot",
            actual_init_sha=actual_sha,
            c_gate_artifact=args.c_gate_artifact,
            use_amp=bool(cfg.get("training", {}).get("amp", True)) and device.type == "cuda",
        )
    finally:
        _finalize_prev_draw_store()
    if result is None:
        return 8
    print(_json.dumps({"completed": not result.aborted, "run_dir": str(result.run_dir)}, indent=2))
    return 0 if not result.aborted else 9


if __name__ == "__main__":
    raise SystemExit(main())
