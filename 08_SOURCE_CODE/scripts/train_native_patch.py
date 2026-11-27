#!/usr/bin/env python
"""Native-FOV patch U-Net training entrypoint (experiment worktree only).

Does not replace ``scripts/train.py`` (V1). Checkpoint selection uses
``native_patch_monitor`` → ``best_monitor.pt`` (NOT Protocol A/B).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

# Ensure experiment worktree src is first on path when launched from data host cwd.
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from synthrad_sct.config import load_config, model_config_with_adversarial, save_config
from synthrad_sct.data.native_patch_dataset import NativePatchValDataset, build_train_epoch_dataset
from synthrad_sct.data.native_patch_val_catalogue import build_val_catalogue, save_val_catalogue
from synthrad_sct.data.native_volume_store import (
    NativeVolumeLRU,
    build_native_volume_record,
    load_volume_memmap,
    save_volume_memmap,
)
from synthrad_sct.data.patch_sampling import (
    DRAWS_PER_EPOCH,
    verify_train_slice_count,
    write_quota_assignment,
)
from synthrad_sct.data.splitting import assert_no_overlap, load_split
from synthrad_sct.losses.native_patch_losses import native_patch_reconstruction_loss
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint, save_checkpoint
from synthrad_sct.training.epoch_draw_store_lifecycle import (
    DrawStoreLifecycleError,
    append_epoch_metrics,
    assert_ready_for_new_epoch_store,
    finalize_completed_epoch_draw_store,
    list_draw_stores,
)
from synthrad_sct.training.native_patch_monitor import monitor_native_patches
from synthrad_sct.training.scheduler import build_scheduler
from synthrad_sct.utils.device import get_device
from synthrad_sct.utils.git_info import collect_git_info
from synthrad_sct.utils.logging import setup_logging
from synthrad_sct.utils.seed import set_seed


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _case_from_manifest(manifest: pd.DataFrame, pid: str) -> dict:
    row = manifest.loc[manifest.patient_id == pid]
    if row.empty:
        raise KeyError(pid)
    return row.iloc[0].to_dict()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/unet_l1_ssim_native_patch_256_hn_seed42.yaml")
    p.add_argument("--init-generator", required=True)
    p.add_argument("--split", default=None, help="Override split JSON path")
    p.add_argument("--index", default=None, help="Override processed index JSON")
    p.add_argument("--manifest", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--max-epochs", type=int, default=None)
    args = p.parse_args()

    # Resolve config relative to experiment repo.
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = _REPO / args.config
    cfg = load_config(str(cfg_path))
    setup_logging(cfg.get("logging", {}).get("level", "INFO"))
    seed = int(cfg["reproducibility"]["seed"])
    set_seed(seed, deterministic_cudnn=bool(cfg["reproducibility"].get("deterministic_cudnn")))

    split_path = Path(args.split or cfg["split"]["output"])
    index_path = Path(args.index or cfg["preprocessing"]["index_path"])
    manifest_path = Path(args.manifest or cfg["paths"]["manifest_csv"])
    for label, path in [("split", split_path), ("index", index_path), ("manifest", manifest_path)]:
        if not path.is_file():
            print(f"ERROR: missing {label}: {path}", file=sys.stderr)
            return 1

    split = load_split(split_path)
    assert_no_overlap(split)
    index_records = json.loads(index_path.read_text(encoding="utf-8"))
    verify_train_slice_count(index_records, split["train"])
    forbidden = set(split["val"]) | set(split["test"])

    init_path = Path(args.init_generator)
    if not init_path.is_file():
        print(f"ERROR: init-generator not found: {init_path}", file=sys.stderr)
        return 1
    init_sha = _sha256_file(init_path)
    expected = "7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164"
    if init_sha != expected:
        print(f"ERROR: V1 checkpoint SHA mismatch: {init_sha} != {expected}", file=sys.stderr)
        return 1

    device = get_device(prefer_cuda=bool(cfg.get("hardware", {}).get("prefer_cuda", True)))
    pt = cfg.get("patch_training") or {}
    cache_root = _REPO / str(pt.get("native_cache_dir", "outputs/native_volume_cache"))
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(manifest_path)
    pre = cfg["preprocessing"]

    def ensure_volume(pid: str):
        cdir = cache_root / pid
        if (cdir / "native_volume_meta.json").is_file():
            return load_volume_memmap(cdir, mmap_mode="r")
        case = _case_from_manifest(manifest, pid)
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
    get_volume = lru.get

    # Validation catalogue
    cat_path = _REPO / str(pt.get("val_catalogue_path", "outputs/native_patch_val_catalogue_seed42.json"))
    if cat_path.is_file():
        catalogue = json.loads(cat_path.read_text(encoding="utf-8"))
    else:
        print("Building validation catalogue (one-time)...")
        catalogue = build_val_catalogue(split["val"], get_volume, base_seed=seed)
        save_val_catalogue(catalogue, cat_path)
        print(f"Wrote catalogue {cat_path} sha={catalogue['catalogue_sha256']}")

    val_ds = NativePatchValDataset(catalogue, get_volume)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["training"]["batch_size"]), shuffle=False)

    model = build_model(model_config_with_adversarial(cfg))
    load_checkpoint(str(init_path), model, device=device)
    model.to(device)
    # Warm-start: new optim/sched/scaler/epoch
    optim = torch.optim.Adam(
        model.generator.parameters(),
        lr=float(cfg["optimizer"]["learning_rate"]),
        betas=(float(cfg["optimizer"]["beta1"]), float(cfg["optimizer"]["beta2"])),
    )
    sch = cfg.get("scheduler") or {}
    sched = build_scheduler(
        optim,
        total_epochs=int(sch.get("total_epochs", cfg["training"]["epochs"])),
        decay_start_epoch=int(sch.get("decay_start_epoch", 20)),
    )
    scaler = GradScaler(enabled=bool(cfg["training"].get("amp", True)) and device.type == "cuda")

    run_root = Path(args.output or (_REPO / "outputs" / "runs"))
    run_root.mkdir(parents=True, exist_ok=True)
    from datetime import datetime

    run_dir = run_root / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{cfg['project']['name']}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()
    draw_store_dir = run_dir / "epoch_draw_store"
    draw_store_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    meta = {
        "git": collect_git_info(_REPO),
        "init_generator": str(init_path),
        "init_generator_sha256": init_sha,
        "split_path": str(split_path),
        "split_sha256": _sha256_file(split_path),
        "index_path": str(index_path),
        "index_sha256": _sha256_file(index_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "catalogue_sha256": catalogue.get("catalogue_sha256"),
        "draws_per_epoch": DRAWS_PER_EPOCH,
        "checkpoint_selection": "native_patch_monitor_mae_hu -> best_monitor.pt",
        "not_protocol_a": True,
        "not_protocol_b": True,
        "train_slice_count_gate": 8750,
        "draw_store_rotation": "delete_after_successful_epoch",
        "metrics_path": "metrics/train_val_epoch.csv",
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    max_epochs = int(args.max_epochs or cfg["training"]["epochs"])
    max_batches = cfg["training"].get("max_batches_per_epoch")
    smoke_draws = pt.get("smoke_draws")
    best = float("inf")
    patience = int((cfg.get("early_stopping") or {}).get("patience", 8))
    min_epochs = int((cfg.get("early_stopping") or {}).get("min_epochs", 12))
    min_delta = float((cfg.get("early_stopping") or {}).get("min_delta", 0.5))
    es_enabled = bool((cfg.get("early_stopping") or {}).get("enabled", True))
    stale = 0
    amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    l1_w = float(cfg["loss"]["l1_weight"])
    ssim_w = float(cfg["loss"]["ssim_weight"])
    ssim_dr = float(cfg["loss"]["ssim_data_range"])
    dense_cfg = dict(cfg["loss"].get("dense_bone_l1") or {})
    dense_enabled = bool(dense_cfg.get("enabled", False))

    for epoch in range(max_epochs):
        # Gate: never start a new store while a previous one remains.
        try:
            assert_ready_for_new_epoch_store(draw_store_dir)
        except DrawStoreLifecycleError as exc:
            print(f"ERROR: draw-store gate: {exc}", file=sys.stderr)
            leftover = list_draw_stores(draw_store_dir)
            print(f"leftover_draw_stores={[str(p) for p in leftover]}", file=sys.stderr)
            return 3

        epoch_t0 = time.perf_counter()
        train_ds = None
        loader = None
        store_path: Path | None = None
        epoch_completed = False
        try:
            train_ds, stats = build_train_epoch_dataset(
                train_patient_ids=split["train"],
                get_volume=get_volume,
                epoch=epoch,
                base_seed=seed,
                augmentation=cfg.get("augmentation"),
                forbidden_ids=forbidden,
                max_draws=int(smoke_draws) if smoke_draws is not None else None,
                draw_store_dir=draw_store_dir,
                keep_arrays_in_memory=False,
            )
            store_path = Path(stats.draw_store_path) if stats.draw_store_path else None
            write_quota_assignment(
                run_dir / f"patient_quota_assignment_epoch_{epoch:04d}.json",
                epoch,
                stats.quota,
                stats.rng_digest,
            )
            loader = DataLoader(
                train_ds,
                batch_size=int(cfg["training"]["batch_size"]),
                shuffle=False,
                num_workers=int(cfg["training"].get("num_workers", 0)),
            )
            model.train()
            totals: list[float] = []
            l1_vals: list[float] = []
            ssim_vals: list[float] = []
            dense_raw_vals: list[float] = []
            dense_w_vals: list[float] = []
            dense_n_vals: list[float] = []
            for bi, batch in enumerate(loader):
                if max_batches is not None and bi >= int(max_batches):
                    break
                mr = batch["mr"].to(device)
                ct = batch["ct"].to(device)
                valid = batch["valid_mask"].to(device)
                body = batch["mask"].to(device)
                optim.zero_grad(set_to_none=True)
                with autocast(enabled=amp):
                    pred = model.generator(mr)
                    loss, parts = native_patch_reconstruction_loss(
                        pred,
                        ct,
                        valid,
                        body_mask=body,
                        l1_weight=l1_w,
                        ssim_weight=ssim_w,
                        ssim_data_range=ssim_dr,
                        dense_bone_l1=dense_cfg if dense_enabled else {"enabled": False},
                        ct_min_hu=float(pre["ct_min_hu"]),
                        ct_max_hu=float(pre["ct_max_hu"]),
                    )
                if amp:
                    scaler.scale(loss).backward()
                    scaler.step(optim)
                    scaler.update()
                else:
                    loss.backward()
                    optim.step()
                totals.append(float(loss.detach().cpu()))
                l1_vals.append(float(parts["l1_valid_raw"].detach().cpu()))
                ssim_vals.append(float(parts["ssim_loss_raw"].detach().cpu()))
                dense_raw_vals.append(float(parts["dense_l1_raw"].detach().cpu()))
                dense_w_vals.append(float(parts["dense_l1_weighted"].detach().cpu()))
                dense_n_vals.append(float(parts["n_dense"].detach().cpu()))
                if not np.isfinite(totals[-1]):
                    print("ERROR: non-finite loss", file=sys.stderr)
                    return 2
            if sched is not None:
                sched.step()

            mon = monitor_native_patches(
                model.generator,
                val_loader,
                device,
                ct_min_hu=float(pre["ct_min_hu"]),
                ct_max_hu=float(pre["ct_max_hu"]),
                compute_bone_diagnostics=True,
            )
            mae = float(mon["native_patch_monitor_mae_hu"])
            lr = float(optim.param_groups[0]["lr"])
            elapsed = float(time.perf_counter() - epoch_t0)
            epoch_record = {
                "epoch": epoch,
                "train_loss_mean": float(np.mean(totals)) if totals else None,
                "dense_bone_l1_enabled": dense_enabled,
                "native_patch_monitor": {
                    k: v
                    for k, v in mon.items()
                    if k != "native_patch_bone_diagnostic_per_patient"
                },
                "lru": lru.stats(),
                "sampler_digest": stats.rng_digest,
                "learning_rate": lr,
                "elapsed_epoch_sec": elapsed,
                "draw_store_path": str(store_path) if store_path else None,
            }
            print(json.dumps(epoch_record, indent=2, default=str))

            def _save(path: Path) -> None:
                save_checkpoint(
                    path,
                    model=model,
                    optim_g=optim,
                    optim_d=None,
                    sched_g=sched,
                    sched_d=None,
                    scaler=scaler,
                    epoch=epoch,
                    config=cfg,
                    best_scores={"native_patch_monitor_mae_hu": best},
                    git_commit=str((meta.get("git") or {}).get("commit")),
                )

            # Checkpoints BEFORE metrics-marked completion cleanup.
            _save(run_dir / "checkpoints" / "latest.pt")
            if (epoch + 1) % int(cfg["training"].get("save_every", 5)) == 0:
                _save(run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt")
            improved = epoch == 0 or mae < best - (0.0 if epoch < min_epochs else min_delta)
            if improved:
                best = mae
                stale = 0
                _save(run_dir / "checkpoints" / "best_monitor.pt")
            else:
                stale += 1

            lru_stats = lru.stats()
            def _mon_scalar(key: str) -> Any:
                v = mon.get(key)
                return "" if v is None else v

            append_epoch_metrics(
                run_dir,
                {
                    "epoch": epoch,
                    "train_loss_mean": float(np.mean(totals)) if totals else "",
                    "train_l1_mean": float(np.mean(l1_vals)) if l1_vals else "",
                    "train_ssim_mean": float(np.mean(ssim_vals)) if ssim_vals else "",
                    "train_dense_l1_raw_mean": float(np.mean(dense_raw_vals)) if dense_raw_vals else "",
                    "train_dense_l1_weighted_mean": float(np.mean(dense_w_vals)) if dense_w_vals else "",
                    "train_n_dense_mean": float(np.mean(dense_n_vals)) if dense_n_vals else "",
                    "native_patch_monitor_mae_hu": mae,
                    "native_patch_monitor_ssim": float(mon.get("native_patch_monitor_ssim")),
                    "native_patch_bone_diagnostic_bone_mae_hu": _mon_scalar(
                        "native_patch_bone_diagnostic_bone_mae_hu"
                    ),
                    "native_patch_bone_diagnostic_dense_mae_hu": _mon_scalar(
                        "native_patch_bone_diagnostic_dense_mae_hu"
                    ),
                    "native_patch_bone_diagnostic_bone_signed_mean_hu": _mon_scalar(
                        "native_patch_bone_diagnostic_bone_signed_mean_hu"
                    ),
                    "native_patch_bone_diagnostic_bone_precision": _mon_scalar(
                        "native_patch_bone_diagnostic_bone_precision"
                    ),
                    "native_patch_bone_diagnostic_bone_recall": _mon_scalar(
                        "native_patch_bone_diagnostic_bone_recall"
                    ),
                    "native_patch_bone_diagnostic_pred_bone_fraction": _mon_scalar(
                        "native_patch_bone_diagnostic_pred_bone_fraction"
                    ),
                    "native_patch_bone_diagnostic_dense_pred_mean_hu": _mon_scalar(
                        "native_patch_bone_diagnostic_dense_pred_mean_hu"
                    ),
                    "native_patch_bone_diagnostic_pct_patches_with_dense": _mon_scalar(
                        "native_patch_bone_diagnostic_pct_patches_with_dense"
                    ),
                    "learning_rate": lr,
                    "sampler_digest": stats.rng_digest,
                    "draw_store_path": str(store_path) if store_path else "",
                    "draw_store_sha256_optional": "",
                    "n_draws": int(stats.n_draws),
                    "n_train_patients": int(stats.n_patients),
                    "lru_capacity": lru_stats.get("capacity"),
                    "lru_size": lru_stats.get("size"),
                    "lru_hits": lru_stats.get("hits"),
                    "lru_misses": lru_stats.get("misses"),
                    "lru_evictions": lru_stats.get("evictions"),
                    "origin_index_cache_hits": stats.origin_index_cache_hits,
                    "origin_index_cache_misses": stats.origin_index_cache_misses,
                    "origin_index_cache_evictions": stats.origin_index_cache_evictions,
                    "elapsed_epoch_sec": elapsed,
                    "metric_label": mon.get("metric_label", "native_patch_monitor"),
                    "not_protocol_a": True,
                    "not_protocol_b": True,
                },
            )
            epoch_completed = True
        except DrawStoreLifecycleError as exc:
            print(f"ERROR: draw-store lifecycle: {exc}", file=sys.stderr)
            return 3
        finally:
            # Only delete the draw store after a fully successful epoch finalization.
            if epoch_completed and store_path is not None:
                try:
                    finalize_completed_epoch_draw_store(
                        store_path=store_path,
                        dataset=train_ds,
                        loader=loader,
                    )
                    train_ds = None
                    loader = None
                    print(json.dumps({"draw_store_deleted": str(store_path), "epoch": epoch}))
                except DrawStoreLifecycleError as exc:
                    print(f"ERROR: failed to delete completed draw store: {exc}", file=sys.stderr)
                    print(
                        "Refusing to continue — next epoch would accumulate stores.",
                        file=sys.stderr,
                    )
                    return 3
            elif not epoch_completed and store_path is not None:
                print(
                    json.dumps(
                        {
                            "draw_store_retained_after_failure": str(store_path),
                            "epoch": epoch,
                        }
                    ),
                    file=sys.stderr,
                )

        if es_enabled and epoch + 1 >= min_epochs and stale >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    print(f"Done. run_dir={run_dir} best_monitor_mae={best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
