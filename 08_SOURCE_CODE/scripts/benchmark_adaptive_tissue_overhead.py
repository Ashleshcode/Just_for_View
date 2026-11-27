#!/usr/bin/env python
"""Matched step-latency benchmark: baseline L1 vs adaptive tissue L1.

Isolates reconstruction-path overhead only (no unrelated performance flags).
Does not launch a full research run.
"""

from __future__ import annotations

import argparse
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
from synthrad_sct.utils.device import describe_device, get_device
from synthrad_sct.utils.performance import build_adam, set_requires_grad
from synthrad_sct.utils.seed import set_seed


def _median(xs: list[float]) -> float:
    return float(statistics.median(xs)) if xs else float("nan")


def _p95(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    ys = sorted(xs)
    idx = min(len(ys) - 1, int(round(0.95 * (len(ys) - 1))) )
    return float(ys[idx])


def make_loader(cfg: dict[str, Any], device: torch.device) -> DataLoader:
    split = load_split(cfg["split"]["output"])
    ds = SliceDataset(
        cfg["preprocessing"]["index_path"],
        patient_ids=split["train"],
        augmentation=cfg.get("augmentation"),
        seed=42,
    )
    return DataLoader(
        ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=0,
        pin_memory=bool(cfg["training"].get("pin_memory", True)) and device.type == "cuda",
    )


def train_step(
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
) -> dict[str, float]:
    mr = batch["mr"].to(device, non_blocking=True)
    ct = batch["ct"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True)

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

    with torch.amp.autocast("cuda", enabled=use_amp):
        # Match experiment: reuse_generator_forward=false → second G forward.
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
            tissue_weights=(loss_cfg.get("adaptive_tissue_l1") or {}).get("initial_weights"),
            ct_min_hu=float(pre.get("ct_min_hu", -1024)),
            ct_max_hu=float(pre.get("ct_max_hu", 3071)),
        )
    scaler.scale(g_loss).backward()
    scaler.step(optim_d)
    scaler.step(optim_g)
    scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "step_s": time.perf_counter() - t0,
        "g_loss": float(parts["total"].detach()),
        "d_loss": float(d_loss.detach()),
    }


def benchmark(name: str, cfg: dict[str, Any], *, warmup: int, steps: int) -> dict[str, Any]:
    device = get_device(True)
    set_seed(42, deterministic_cudnn=False)
    loader = make_loader(cfg, device)
    model = build_model(cfg["model"]).to(device)
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    opt = cfg["optimizer"]
    optim_g = build_adam(
        model.generator.parameters(),
        lr=float(opt["learning_rate"]),
        betas=(float(opt["beta1"]), float(opt["beta2"])),
        fused=False,
    )
    optim_d = build_adam(
        model.discriminator.parameters(),
        lr=float(opt["learning_rate"]),
        betas=(float(opt["beta1"]), float(opt["beta2"])),
        fused=False,
    )

    it = iter(loader)
    for _ in range(warmup):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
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
        )

    batches = []
    for _ in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        batches.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()})

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    times: list[float] = []
    numerical_ok = True
    for batch in batches:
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
        )
        times.append(out["step_s"])
        if not (out["g_loss"] == out["g_loss"] and out["d_loss"] == out["d_loss"]):
            numerical_ok = False

    peak_mb = float(torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else None
    return {
        "name": name,
        "median_step_s": _median(times),
        "p95_step_s": _p95(times),
        "mean_step_s": float(statistics.mean(times)) if times else float("nan"),
        "n_steps": len(times),
        "peak_vram_mb": peak_mb,
        "numerical_ok": numerical_ok,
        "adaptive_enabled": bool((cfg.get("loss") or {}).get("adaptive_tissue_l1", {}).get("enabled")),
        "bone_enabled": bool((cfg.get("loss") or {}).get("bone_weighted_l1", {}).get("enabled")),
        "g_forwards_per_step": 2,
        "extra_backward_passes": 0,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument(
        "--output",
        default="outputs/reports/adaptive_tissue_weighting/overhead_benchmark.json",
    )
    args = p.parse_args()

    base = load_config("configs/pix2pix_256.yaml")
    adaptive = load_config("configs/pix2pix_256_hn_adaptive_tissue.yaml")
    for cfg in (base, adaptive):
        cfg["performance"] = {"reuse_generator_forward": False}

    r_base = benchmark("baseline_l1", base, warmup=args.warmup, steps=args.steps)
    r_ad = benchmark("adaptive_tissue_l1", adaptive, warmup=args.warmup, steps=args.steps)
    overhead_pct = (
        100.0 * (r_ad["median_step_s"] - r_base["median_step_s"]) / r_base["median_step_s"]
        if r_base["median_step_s"] > 0
        else float("nan")
    )
    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "device": describe_device(get_device(True)),
        "warmup": args.warmup,
        "steps": args.steps,
        "baseline": r_base,
        "adaptive": r_ad,
        "relative_overhead_pct_median": overhead_pct,
        "notes": [
            "Matched Pix2Pix step: 2 generator forwards (reuse_generator_forward=false).",
            "Adaptive path adds tissue mask / weight map inside the reconstruction term only.",
            "Controller epoch-level update is not included in per-step timing.",
            "No fused Adam, channels_last, or freeze_d optimizations.",
        ],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
