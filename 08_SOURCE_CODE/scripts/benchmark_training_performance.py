#!/usr/bin/env python
"""Benchmark Pix2Pix HN training throughput on real processed slices.

Does not launch a full research run. Writes a local report under
``outputs/reports/performance_optimization/``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from synthrad_sct.config import load_config
from synthrad_sct.data.dataset import SliceDataset
from synthrad_sct.data.splitting import load_split
from synthrad_sct.losses import discriminator_loss, generator_loss
from synthrad_sct.models.registry import build_model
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


def _p95(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    ys = sorted(xs)
    idx = min(len(ys) - 1, int(round(0.95 * (len(ys) - 1))))
    return float(ys[idx])


def make_loaders(cfg: dict[str, Any], device: torch.device) -> tuple[DataLoader, DataLoader]:
    split = load_split(cfg["split"]["output"])
    index = cfg["preprocessing"]["index_path"]
    train_ds = SliceDataset(index, patient_ids=split["train"], augmentation=cfg.get("augmentation"), seed=42)
    val_ds = SliceDataset(index, patient_ids=split["val"], augmentation={"enabled": False}, seed=42)
    train_cfg = cfg["training"]
    n_workers = int(train_cfg.get("num_workers", 0))
    kw: dict[str, Any] = dict(
        batch_size=int(train_cfg["batch_size"]),
        num_workers=n_workers,
        pin_memory=bool(train_cfg.get("pin_memory", True)) and device.type == "cuda",
    )
    if n_workers > 0:
        kw["persistent_workers"] = bool(train_cfg.get("persistent_workers", False))
        if train_cfg.get("prefetch_factor") is not None:
            kw["prefetch_factor"] = int(train_cfg["prefetch_factor"])
    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    return train_loader, val_loader


def train_step(
    model,
    batch,
    device,
    *,
    use_amp: bool,
    scaler: Any,
    optim_g,
    optim_d,
    loss_cfg: dict[str, Any],
    pre: dict[str, Any],
    reuse_g: bool,
    freeze_d: bool,
    channels_last: bool,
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
            ct_min_hu=float(pre.get("ct_min_hu", -1024)),
            ct_max_hu=float(pre.get("ct_max_hu", 3071)),
        )
    scaler.scale(g_loss).backward()
    scaler.step(optim_d)
    scaler.step(optim_g)
    scaler.update()
    if freeze_d:
        set_requires_grad(model.discriminator, True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {
        "step_s": dt,
        "g_loss": float(parts["total"].detach()),
        "d_loss": float(d_loss.detach()),
    }


def benchmark_config(
    name: str,
    cfg: dict[str, Any],
    *,
    warmup: int,
    steps: int,
    val_batches: int | None,
) -> dict[str, Any]:
    device = get_device(True)
    set_seed(42, deterministic_cudnn=False)
    apply_runtime_performance_flags(cfg, device)
    perf = cfg.get("performance") or {}
    train_loader, val_loader = make_loaders(cfg, device)
    model = build_model(cfg["model"]).to(device)
    model = maybe_channels_last(model, bool(perf.get("channels_last", False)))
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    fused = bool(perf.get("fused_adam", False))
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

    it = iter(train_loader)
    # Warmup
    for _ in range(warmup):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        train_step(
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
        )

    torch.cuda.reset_peak_memory_stats()
    step_times: list[float] = []
    for _ in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        out = train_step(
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
        )
        step_times.append(out["step_s"])

    bs = int(cfg["training"]["batch_size"])
    med = _median(step_times)
    result: dict[str, Any] = {
        "name": name,
        "n_steps": steps,
        "warmup": warmup,
        "batch_size": bs,
        "step_s_median": med,
        "step_s_mean": float(statistics.mean(step_times)),
        "step_s_p95": _p95(step_times),
        "samples_per_s_median": bs / med if med > 0 else float("nan"),
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024**2)),
        "performance": perf,
        "training_loader": {
            "num_workers": cfg["training"].get("num_workers"),
            "persistent_workers": cfg["training"].get("persistent_workers"),
            "prefetch_factor": cfg["training"].get("prefetch_factor"),
            "pin_memory": cfg["training"].get("pin_memory"),
        },
        "device": describe_device(device),
    }

    # Validation timing (subset or full)
    pre = cfg["preprocessing"]
    if val_batches is None:
        # time one full pass estimate via timed subset * scale
        t0 = time.perf_counter()
        _ = validate_slices_fast(
            model.generator, val_loader, device,
            ct_min_hu=float(pre["ct_min_hu"]), ct_max_hu=float(pre["ct_max_hu"]),
            max_batches=50,
        )
        torch.cuda.synchronize()
        fast50 = time.perf_counter() - t0
        n_val_batches = max(1, (len(val_loader.dataset) + bs - 1) // bs)  # type: ignore[arg-type]
        result["val_fast_50batches_s"] = fast50
        result["val_fast_projected_full_s"] = fast50 * (n_val_batches / 50.0)

        t0 = time.perf_counter()
        _ = validate_slices(
            model.generator, val_loader, device,
            ct_min_hu=float(pre["ct_min_hu"]), ct_max_hu=float(pre["ct_max_hu"]),
            max_batches=20,
            skip_ms_ssim=False,
        )
        torch.cuda.synchronize()
        full20 = time.perf_counter() - t0
        result["val_full_20batches_s"] = full20
        result["val_full_projected_full_s"] = full20 * (n_val_batches / 20.0)

        t0 = time.perf_counter()
        _ = validate_slices(
            model.generator, val_loader, device,
            ct_min_hu=float(pre["ct_min_hu"]), ct_max_hu=float(pre["ct_max_hu"]),
            max_batches=20,
            skip_ms_ssim=True,
        )
        torch.cuda.synchronize()
        skip20 = time.perf_counter() - t0
        result["val_skip_ms_ssim_20batches_s"] = skip20
        result["val_skip_ms_ssim_projected_full_s"] = skip20 * (n_val_batches / 20.0)
        result["n_val_batches"] = n_val_batches

    # Projected epoch train time (8750 slices)
    n_train = 8750
    steps_per_epoch = (n_train + bs - 1) // bs
    result["projected_train_epoch_s"] = med * steps_per_epoch
    result["steps_per_epoch"] = steps_per_epoch
    return result


def overlay(cfg: dict[str, Any], **sections: dict[str, Any]) -> dict[str, Any]:
    import copy

    out = copy.deepcopy(cfg)
    for key, value in sections.items():
        out.setdefault(key, {})
        if isinstance(value, dict):
            out[key] = {**out.get(key, {}), **value}
        else:
            out[key] = value
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/pix2pix_256_hn_bonew2.yaml")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--output", default="outputs/reports/performance_optimization")
    args = p.parse_args()

    base = load_config(args.config)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    suites: list[tuple[str, dict[str, Any]]] = [
        ("baseline_bonew2", base),
        (
            "dataloader_w4_persistent_prefetch2",
            overlay(
                base,
                training={
                    "num_workers": 4,
                    "persistent_workers": True,
                    "prefetch_factor": 2,
                    "pin_memory": True,
                },
            ),
        ),
        (
            "dataloader_w0",
            overlay(base, training={"num_workers": 0, "persistent_workers": False}),
        ),
        (
            "channels_last",
            overlay(base, performance={"channels_last": True, "cudnn_benchmark": True}),
        ),
        (
            "tf32",
            overlay(base, performance={"allow_tf32": True, "cudnn_benchmark": True}),
        ),
        (
            "reuse_generator_forward",
            overlay(base, performance={"reuse_generator_forward": True}),
        ),
        (
            "freeze_d_for_g",
            overlay(base, performance={"freeze_discriminator_for_generator": True}),
        ),
        (
            "reuse_plus_freeze_d",
            overlay(
                base,
                performance={
                    "reuse_generator_forward": True,
                    "freeze_discriminator_for_generator": True,
                },
            ),
        ),
        (
            "fused_adam",
            overlay(base, performance={"fused_adam": True}),
        ),
        (
            "combined_fast_safe_exec",
            overlay(
                base,
                training={
                    "num_workers": 4,
                    "persistent_workers": True,
                    "prefetch_factor": 2,
                },
                performance={
                    "cudnn_benchmark": True,
                    "allow_tf32": True,
                    "channels_last": True,
                    "reuse_generator_forward": True,
                    "freeze_discriminator_for_generator": True,
                    "fused_adam": True,
                },
            ),
        ),
    ]

    results = []
    for name, cfg in suites:
        print(f"=== Benchmarking {name} ===", flush=True)
        try:
            res = benchmark_config(name, cfg, warmup=args.warmup, steps=args.steps, val_batches=None)
            results.append(res)
            print(json.dumps({k: res[k] for k in (
                "name", "step_s_median", "samples_per_s_median", "peak_vram_mb",
                "projected_train_epoch_s", "val_fast_projected_full_s", "val_full_projected_full_s",
            ) if k in res}, indent=2), flush=True)
        except Exception as exc:
            results.append({"name": name, "error": str(exc)})
            print(f"FAILED {name}: {exc}", flush=True)

    # Rank by median step time
    ok = [r for r in results if "step_s_median" in r]
    ok.sort(key=lambda r: r["step_s_median"])
    baseline = next((r for r in ok if r["name"] == "baseline_bonew2"), ok[0] if ok else None)
    for r in ok:
        if baseline and baseline["step_s_median"] > 0:
            r["speedup_vs_baseline"] = baseline["step_s_median"] / r["step_s_median"]
            r["projected_100ep_train_hours"] = (r["projected_train_epoch_s"] * 100) / 3600.0
            # Assume validate_every=1 full vs fast
            if "val_full_projected_full_s" in r:
                r["projected_100ep_with_full_val_hours"] = (
                    (r["projected_train_epoch_s"] + r["val_full_projected_full_s"]) * 100
                ) / 3600.0
            if "val_fast_projected_full_s" in r:
                r["projected_100ep_train_plus_fast_val_every2_hours"] = (
                    (r["projected_train_epoch_s"] + 0.5 * r["val_fast_projected_full_s"]) * 100
                ) / 3600.0

    report = {
        "note": "Real HN processed NPZ benchmark on local machine; not a full training result.",
        "warmup_steps": args.warmup,
        "timed_steps": args.steps,
        "base_config": args.config,
        "results": results,
        "ranked_by_step_median": [r["name"] for r in ok],
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"ranked": report["ranked_by_step_median"], "output": str(out_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
