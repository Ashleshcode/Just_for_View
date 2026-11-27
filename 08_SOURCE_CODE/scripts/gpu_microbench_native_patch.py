#!/usr/bin/env python
"""Synthetic GPU microbenchmark for native-patch U-Net (batch 2, AMP)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

from synthrad_sct.config import load_config, model_config_with_adversarial
from synthrad_sct.losses.native_patch_losses import native_patch_reconstruction_loss
from synthrad_sct.models.registry import build_model


def main() -> int:
    if not torch.cuda.is_available():
        print(json.dumps({"ok": False, "reason": "cuda_unavailable"}))
        return 2
    device = torch.device("cuda")
    cfg = load_config(str(_REPO / "configs/unet_l1_ssim_native_patch_256_hn_seed42.yaml"))
    model = build_model(model_config_with_adversarial(cfg)).to(device)
    model.train()
    optim = torch.optim.Adam(model.generator.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    results = {}
    for bs in (2, 1):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mr = torch.randn(bs, 1, 256, 256, device=device)
        ct = torch.randn(bs, 1, 256, 256, device=device)
        valid = torch.ones(bs, 1, 256, 256, device=device)
        # warmup
        for _ in range(3):
            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                pred = model.generator(mr)
                loss, _ = native_patch_reconstruction_loss(pred, ct, valid)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        n = 20
        for _ in range(n):
            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                pred = model.generator(mr)
                loss, _ = native_patch_reconstruction_loss(pred, ct, valid)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n
        peak = torch.cuda.max_memory_allocated() / (1024**3)
        results[f"batch_{bs}"] = {
            "seconds_per_step": dt,
            "peak_allocated_gb": peak,
            "ok": peak < 7.0,
        }
        if bs == 2 and peak < 7.0:
            break
    print(json.dumps({"ok": True, "device": torch.cuda.get_device_name(0), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
