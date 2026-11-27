#!/usr/bin/env python
"""Benchmark adaptive-training runtime opts + fast/full validation MAE agreement.

Does not launch a full research run. Writes JSON under
outputs/reports/adaptive_tissue_weighting/.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from synthrad_sct.config import load_config
from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.splitting import load_split
from synthrad_sct.losses import discriminator_loss, generator_loss
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint
from synthrad_sct.training.validation import validate_slices, validate_slices_fast
from synthrad_sct.utils.device import describe_device, get_device
from synthrad_sct.utils.performance import (
    apply_runtime_performance_flags,
    build_adam,
    maybe_channels_last,
    set_requires_grad,
)
from synthrad_sct.utils.seed import set_seed


def _median(xs: list[float]) -> float:
    return float(statistics.median(xs)) if xs else float("nan")


def make_loaders(cfg: dict[str, Any], device: torch.device) -> tuple[DataLoader, DataLoader]:
    split = load_split(cfg["split"]["output"])
    index = cfg["preprocessing"]["index_path"]
    train_ds = SliceDataset(
        index, patient_ids=split["train"], augmentation=cfg.get("augmentation"), seed=42
    )
    val_ds = SliceDataset(
        index, patient_ids=split["val"], augmentation={"enabled": False}, seed=42
    )
    kw: dict[str, Any] = dict(
        batch_size=int(cfg["training"]["batch_size"]),
        num_workers=0,
        pin_memory=bool(cfg["training"].get("pin_memory", True)) and device.type == "cuda",
    )
    return (
        DataLoader(train_ds, shuffle=True, **kw),
        DataLoader(val_ds, shuffle=False, **kw),
    )


def train_step_adaptive(
    model,
    batch,
    device,
    *,
    use_amp: bool,
    scaler,
    optim_g,
    optim_d,
    loss_cfg: dict[str, Any],
    pre: dict[str, Any],
    reuse_g: bool,
    freeze_d: bool,
    channels_last: bool,
    tissue_weights: dict[str, float] | None,
    accumulate_tissue_on_device: bool,
) -> dict[str, float]:
    mr = batch["mr"].to(device, non_blocking=True)
    ct = batch["ct"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True)
    if channels_last:
        mr = mr.contiguous(memory_format=torch.channels_last)
        ct = ct.contiguous(memory_format=torch.channels_last)
        mask = mask.contiguous(memory_format=torch.channels_last)

    set_requires_grad(model.discriminator, True)
    optim_g.zero_grad(set_to_none=True)
    optim_d.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.amp.autocast("cuda", enabled=use_amp):
        fake = model.generator(mr)
        d_loss = discriminator_loss(
            model.discriminator(mr, ct),
            model.discriminator(mr, fake.detach()),
        )
    scaler.scale(d_loss).backward()

    if freeze_d:
        set_requires_grad(model.discriminator, False)
    with torch.amp.autocast("cuda", enabled=use_amp):
        if not reuse_g:
            fake = model.generator(mr)
        g_loss, parts = generator_loss(
            model.discriminator(mr, fake),
            fake,
            ct,
            float(loss_cfg.get("adversarial_weight", 1.0)),
            float(loss_cfg.get("l1_weight", 100.0)),
            patient_mask=mask,
            bone_weighted_l1=loss_cfg.get("bone_weighted_l1"),
            adaptive_tissue_l1=loss_cfg.get("adaptive_tissue_l1"),
            tissue_weights=tissue_weights,
            ct_min_hu=float(pre.get("ct_min_hu", -1024)),
            ct_max_hu=float(pre.get("ct_max_hu", 3071)),
        )
    scaler.scale(g_loss).backward()
    scaler.step(optim_d)
    scaler.step(optim_g)
    scaler.update()
    if freeze_d:
        set_requires_grad(model.discriminator, True)

    # Mimic trainer tissue bookkeeping cost (on-device accumulate vs per-batch float sync).
    if accumulate_tissue_on_device:
        _ = parts["abs_sum_air"].detach() + parts["abs_sum_soft"].detach() + parts["abs_sum_bone"].detach()
        _ = parts["n_air"].detach() + parts["n_soft"].detach() + parts["n_bone"].detach()
    else:
        for key in ("air", "soft", "bone"):
            _ = float(parts[f"abs_sum_{key}"].detach())
            _ = float(parts[f"n_{key}"].detach())
            _ = float(parts[f"eff_w_{key}"].detach())

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "step_s": time.perf_counter() - t0,
        "g_loss": float(parts["total"].detach()),
        "d_loss": float(d_loss.detach()),
    }


def benchmark_cfg(
    name: str,
    cfg: dict[str, Any],
    *,
    warmup: int,
    steps: int,
    accumulate_tissue_on_device: bool,
) -> dict[str, Any]:
    device = get_device(True)
    set_seed(42, deterministic_cudnn=False)
    apply_runtime_performance_flags(cfg, device)
    perf = cfg.get("performance") or {}
    train_loader, _ = make_loaders(cfg, device)
    model = build_model(cfg["model"]).to(device)
    model = maybe_channels_last(model, bool(perf.get("channels_last", False)))
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    fused = bool(perf.get("fused_adam", False)) and device.type == "cuda"
    opt = cfg["optimizer"]
    optim_g = build_adam(
        model.generator.parameters(),
        lr=float(opt["learning_rate"]),
        betas=(float(opt["beta1"]), float(opt["beta2"])),
        fused=fused,
    )
    optim_d = build_adam(
        model.discriminator.parameters(),
        lr=float(opt["learning_rate"]),
        betas=(float(opt["beta1"]), float(opt["beta2"])),
        fused=fused,
    )
    tissue_w = (cfg.get("loss") or {}).get("adaptive_tissue_l1", {}).get("initial_weights")
    it = iter(train_loader)

    def next_batch():
        nonlocal it
        try:
            return next(it)
        except StopIteration:
            it = iter(train_loader)
            return next(it)

    for _ in range(warmup):
        train_step_adaptive(
            model,
            next_batch(),
            device,
            use_amp=use_amp,
            scaler=scaler,
            optim_g=optim_g,
            optim_d=optim_d,
            loss_cfg=cfg["loss"],
            pre=cfg["preprocessing"],
            reuse_g=bool(perf.get("reuse_generator_forward", False)),
            freeze_d=bool(perf.get("freeze_discriminator_for_generator", False)),
            channels_last=bool(perf.get("channels_last", False)),
            tissue_weights=tissue_w,
            accumulate_tissue_on_device=accumulate_tissue_on_device,
        )

    batches = []
    for _ in range(steps):
        b = next_batch()
        batches.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()})

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    times: list[float] = []
    numerical_ok = True
    for batch in batches:
        out = train_step_adaptive(
            model,
            batch,
            device,
            use_amp=use_amp,
            scaler=scaler,
            optim_g=optim_g,
            optim_d=optim_d,
            loss_cfg=cfg["loss"],
            pre=cfg["preprocessing"],
            reuse_g=bool(perf.get("reuse_generator_forward", False)),
            freeze_d=bool(perf.get("freeze_discriminator_for_generator", False)),
            channels_last=bool(perf.get("channels_last", False)),
            tissue_weights=tissue_w,
            accumulate_tissue_on_device=accumulate_tissue_on_device,
        )
        times.append(out["step_s"])
        if not (out["g_loss"] == out["g_loss"] and out["d_loss"] == out["d_loss"]):
            numerical_ok = False

    peak = float(torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else None
    med = _median(times)
    bs = int(cfg["training"]["batch_size"])
    return {
        "name": name,
        "median_step_s": med,
        "mean_step_s": float(statistics.mean(times)) if times else float("nan"),
        "samples_per_s": (bs / med) if med > 0 else float("nan"),
        "n_steps": len(times),
        "peak_vram_mb": peak,
        "numerical_ok": numerical_ok,
        "performance": copy.deepcopy(perf),
        "accumulate_tissue_on_device": accumulate_tissue_on_device,
    }


def overlay(base: dict[str, Any], **perf_flags: Any) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    perf = dict(cfg.get("performance") or {})
    perf.update(perf_flags)
    cfg["performance"] = perf
    return cfg


def compare_val_modes(cfg: dict[str, Any], checkpoint: Path) -> dict[str, Any]:
    device = get_device(True)
    set_seed(42, deterministic_cudnn=False)
    _, val_loader = make_loaders(cfg, device)
    model = build_model(cfg["model"])
    load_checkpoint(checkpoint, model, device=device)
    model.to(device)
    model.eval()
    pre = cfg["preprocessing"]
    ct_min = float(pre["ct_min_hu"])
    ct_max = float(pre["ct_max_hu"])

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fast = validate_slices_fast(model.generator, val_loader, device, ct_min_hu=ct_min, ct_max_hu=ct_max)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_fast = time.perf_counter() - t0

    t0 = time.perf_counter()
    full = validate_slices(
        model.generator, val_loader, device, ct_min_hu=ct_min, ct_max_hu=ct_max, skip_ms_ssim=False
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_full = time.perf_counter() - t0

    delta = abs(float(fast["mae_hu"]) - float(full["mae_hu"]))
    return {
        "checkpoint": str(checkpoint),
        "fast": fast,
        "full": {k: full[k] for k in ("mae_hu", "rmse_hu", "psnr", "ssim", "ms_ssim") if k in full},
        "mae_abs_delta_hu": delta,
        "mae_agrees_within_0_1_hu": delta <= 0.1,
        "fast_seconds": t_fast,
        "full_seconds": t_full,
        "aggregation_note": {
            "full_mae": "nanmean of per-slice masked MAE (slice-equal)",
            "fast_mae": "mean of per-slice masked MAE on GPU (slice-equal; matches full MAE)",
            "rmse_psnr_note": (
                "fast RMSE/PSNR use sqrt(mean slice MSE) / PSNR(mean MSE); "
                "full averages per-slice RMSE/PSNR — not identical; MAE is the selection metric"
            ),
        },
        "n_val_batches": len(val_loader),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument(
        "--checkpoint",
        default="outputs/runs/20261010_082006_pix2pix_256_hn_bonew2_seed42/checkpoints/best_mae.pt",
        help="Checkpoint for fast/full val MAE comparison (val patients only).",
    )
    p.add_argument(
        "--output",
        default="outputs/reports/adaptive_tissue_weighting/runtime_opt_benchmark.json",
    )
    args = p.parse_args()

    base = load_config("configs/pix2pix_256_hn_adaptive_tissue.yaml")
    # Keep reuse false, TF32 off for initial optimized comparison.
    base["performance"] = {"reuse_generator_forward": False, "allow_tf32": False}

    results: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "device": describe_device(get_device(True)),
        "warmup": args.warmup,
        "steps": args.steps,
    }

    ckpt = Path(args.checkpoint)
    if ckpt.is_file():
        results["validation_comparison"] = compare_val_modes(base, ckpt)
    else:
        results["validation_comparison"] = {"error": f"missing checkpoint {ckpt}"}

    configs = [
        ("baseline_adaptive", overlay(base)),
        ("channels_last", overlay(base, channels_last=True)),
        ("fused_adam", overlay(base, fused_adam=True)),
        ("freeze_d", overlay(base, freeze_discriminator_for_generator=True)),
        (
            "combined_no_tf32",
            overlay(
                base,
                channels_last=True,
                fused_adam=True,
                freeze_discriminator_for_generator=True,
                allow_tf32=False,
                reuse_generator_forward=False,
            ),
        ),
        (
            "baseline_sync_tissue_float",
            overlay(base),
        ),
    ]
    benches = []
    for name, cfg in configs:
        # For named opts, use on-device tissue accumulate (proposed trainer fix).
        if name == "baseline_adaptive":
            # Measure both sync styles under baseline flags.
            benches.append(
                benchmark_cfg(
                    "baseline_adaptive_per_batch_float_sync",
                    cfg,
                    warmup=args.warmup,
                    steps=args.steps,
                    accumulate_tissue_on_device=False,
                )
            )
            benches.append(
                benchmark_cfg(
                    "baseline_adaptive_on_device_tissue_accum",
                    cfg,
                    warmup=args.warmup,
                    steps=args.steps,
                    accumulate_tissue_on_device=True,
                )
            )
        elif name == "baseline_sync_tissue_float":
            continue
        else:
            benches.append(
                benchmark_cfg(
                    name,
                    cfg,
                    warmup=args.warmup,
                    steps=args.steps,
                    accumulate_tissue_on_device=True,
                )
            )

    ref = next(b for b in benches if b["name"] == "baseline_adaptive_on_device_tissue_accum")
    for b in benches:
        b["speedup_vs_baseline_on_device"] = (
            ref["median_step_s"] / b["median_step_s"] if b["median_step_s"] > 0 else float("nan")
        )
        b["overhead_vs_baseline_pct"] = (
            100.0 * (b["median_step_s"] - ref["median_step_s"]) / ref["median_step_s"]
            if ref["median_step_s"] > 0
            else float("nan")
        )

    results["step_benchmarks"] = benches
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
