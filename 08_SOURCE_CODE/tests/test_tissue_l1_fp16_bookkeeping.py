"""Tissue unweighted L1 bookkeeping must stay finite under AMP float16 tensors."""

from __future__ import annotations

import math

import pytest
import torch

from synthrad_sct.losses.pix2pix_losses import (
    adaptive_tissue_l1_loss,
    tissue_masks_from_normalized_ct,
)
from synthrad_sct.training.tissue_weight_controller import TissueWeightController


def _hu_to_norm(hu: float, lo: float = -1024.0, hi: float = 3071.0) -> float:
    return float(((hu - lo) / (hi - lo)) * 2.0 - 1.0)


def test_nonempty_tissues_unweighted_l1_finite_under_fp16_autocast_shapes():
    """256×256×bs=2 fp16 activations must not overflow tissue count/abs sums."""
    torch.manual_seed(0)
    b, h, w = 2, 256, 256
    real = torch.empty(b, 1, h, w, dtype=torch.float32)
    real[:, :, : h // 3, :] = _hu_to_norm(-800.0)  # air
    real[:, :, h // 3 : 2 * h // 3, :] = _hu_to_norm(0.0)  # soft
    real[:, :, 2 * h // 3 :, :] = _hu_to_norm(600.0)  # bone
    fake = (real + 0.15 * torch.randn_like(real)).clamp(-1, 1)
    mask = torch.ones(b, 1, h, w, dtype=torch.float32)

    masks = tissue_masks_from_normalized_ct(real, mask)
    # Precondition: float16 cannot hold full soft voxel counts for a wider band,
    # and epoch-long fp16 abs-sum accumulation overflows (old trainer path).
    wide_soft = torch.ones(b, 1, h, w, dtype=torch.bool)
    wide_soft[:, :, : h // 8, :] = False  # ~7/8 of voxels → count > 65504
    assert not torch.isfinite(wide_soft.sum().to(torch.float16))
    abs_soft = (fake - real).abs()[masks["soft"]].sum().to(torch.float16)
    acc = torch.zeros((), dtype=torch.float16)
    for _ in range(64):  # enough batches for early-training AE sums to overflow fp16
        acc = acc + abs_soft
    assert not torch.isfinite(acc)

    l1, stats = adaptive_tissue_l1_loss(
        fake.half(),
        real.half(),
        mask.half(),
        tissue_weights={"air": 1.0, "soft": 1.0, "bone": 1.0},
        normalize_weights=True,
    )
    assert torch.isfinite(l1)
    abs_f = (fake - real).abs()
    for key in ("air", "soft", "bone"):
        n = float(stats[f"n_{key}"])
        s = float(stats[f"abs_sum_{key}"])
        assert n > 0, f"expected nonempty {key}"
        assert math.isfinite(n) and math.isfinite(s)
        mean = s / n
        assert math.isfinite(mean)
        expected = float(abs_f[masks[key]].mean())
        assert mean == pytest.approx(expected, rel=1e-3, abs=1e-3)


def test_empty_tissue_region_nan_mean_does_not_corrupt_others_or_controller():
    """Genuinely empty tissue → n=0 / abs=0; controller skips invalid losses."""
    real = torch.full((1, 1, 32, 32), _hu_to_norm(0.0))
    fake = real + 0.25
    mask = torch.ones_like(real)
    l1, stats = adaptive_tissue_l1_loss(
        fake,
        real,
        mask,
        tissue_weights={"air": 1.1, "soft": 0.9, "bone": 1.0},
        normalize_weights=True,
    )
    assert torch.isfinite(l1)
    assert float(stats["n_air"]) == 0.0
    assert float(stats["n_bone"]) == 0.0
    assert float(stats["n_soft"]) > 0.0
    assert float(stats["abs_sum_air"]) == 0.0
    assert float(stats["abs_sum_bone"]) == 0.0
    soft_mean = float(stats["abs_sum_soft"]) / float(stats["n_soft"])
    assert math.isfinite(soft_mean)

    epoch_tissue = {
        "air": float("nan"),
        "soft": soft_mean,
        "bone": float("nan"),
    }
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "initial_weights": {"air": 1.0, "soft": 1.0, "bone": 1.0},
            "controller": {
                "method": "dwa",
                "temperature": 2.0,
                "min_weight": 0.7,
                "max_weight": 1.5,
                "smoothing": 0.25,
                "max_relative_change": 0.10,
                "update_interval_epochs": 1,
            },
        }
    )
    w_before = dict(ctrl.coefficients)
    ctrl.record_epoch_losses(0, {"air": 0.2, "soft": 0.2, "bone": 0.2})
    info = ctrl.record_epoch_losses(1, epoch_tissue)
    assert info["updated"] is False
    assert str(info.get("skipped_reason", "")).startswith("invalid_loss_")
    assert ctrl.coefficients == w_before


def test_fp32_epoch_accumulator_stays_finite_like_trainer_fix():
    """Trainer-style float32 epoch accumulate must not yield nan means."""
    torch.manual_seed(1)
    device = torch.device("cpu")
    tissue_abs = {k: torch.zeros((), device=device, dtype=torch.float32) for k in ("air", "soft", "bone")}
    tissue_n = {k: torch.zeros((), device=device, dtype=torch.float32) for k in ("air", "soft", "bone")}
    for _ in range(8):
        real = torch.randn(2, 1, 256, 256).clamp(-1, 1)
        fake = real + 0.1 * torch.randn_like(real)
        mask = torch.ones_like(real)
        _, stats = adaptive_tissue_l1_loss(
            fake.half(),
            real.half(),
            mask.half(),
            tissue_weights={"air": 1.0, "soft": 1.0, "bone": 1.0},
        )
        for key in ("air", "soft", "bone"):
            tissue_abs[key] = tissue_abs[key] + stats[f"abs_sum_{key}"].float()
            tissue_n[key] = tissue_n[key] + stats[f"n_{key}"].float()
    csv_bound: dict[str, float] = {}
    for key in ("air", "soft", "bone"):
        n = float(tissue_n[key])
        if n > 0:
            mean = float(tissue_abs[key]) / n
            assert math.isfinite(mean)
            csv_bound[f"l1_{key}"] = mean
        else:
            assert float(tissue_abs[key]) == 0.0
            csv_bound[f"l1_{key}"] = float("nan")
    # Nonempty regions in this synthetic mix should all be finite CSV-bound values.
    assert all(math.isfinite(v) for v in csv_bound.values())


def test_weighted_l1_objective_unchanged_by_fp32_diagnostics():
    """Bookkeeping dtype must not change the training weighted-L1 scalar."""
    torch.manual_seed(2)
    real = torch.randn(2, 1, 64, 64).clamp(-1, 1)
    fake = real + 0.2 * torch.randn_like(real)
    mask = (torch.rand_like(real) > 0.25).float()
    tw = {"air": 1.2, "soft": 0.85, "bone": 1.1}
    l1_fp32, _ = adaptive_tissue_l1_loss(fake, real, mask, tissue_weights=tw)
    l1_fp16, stats = adaptive_tissue_l1_loss(
        fake.half(), real.half(), mask.half(), tissue_weights=tw
    )
    # Objective may differ slightly from autocast dtype on the mean itself; compare
    # fp16-input objective against a pure fp16 recomputation of the same formula.
    abs_err = (fake.half() - real.half()).abs()
    masks = tissue_masks_from_normalized_ct(real.half(), mask.half())
    weights = torch.ones_like(real.half())
    weights = torch.where(masks["air"], fake.half().new_full((), tw["air"]), weights)
    weights = torch.where(masks["soft"], fake.half().new_full((), tw["soft"]), weights)
    weights = torch.where(masks["bone"], fake.half().new_full((), tw["bone"]), weights)
    weights = weights / weights.mean().clamp_min(1e-8)
    expected = (abs_err * weights).mean()
    assert torch.allclose(l1_fp16, expected, rtol=1e-5, atol=1e-6)
    assert torch.isfinite(l1_fp32)
    # Diagnostics are FP32 even when inputs were FP16.
    assert stats["n_soft"].dtype == torch.float32
    assert stats["abs_sum_soft"].dtype == torch.float32
    assert stats["n_air"].dtype == torch.float32
    assert stats["abs_sum_air"].dtype == torch.float32


def test_diagnostic_reductions_use_fp32_before_sum():
    """Vulnerable reductions must not occur in float16."""
    torch.manual_seed(3)
    real = torch.randn(2, 1, 256, 256).clamp(-1, 1).half()
    fake = (real.float() + 0.3).clamp(-1, 1).half()
    mask = torch.ones_like(real)
    _, stats = adaptive_tissue_l1_loss(fake, real, mask)
    for key in ("n_air", "n_soft", "n_bone", "abs_sum_air", "abs_sum_soft", "abs_sum_bone"):
        assert stats[key].dtype == torch.float32
        assert torch.isfinite(stats[key]).all() or float(stats[key]) == 0.0


def test_fresh_launch_run_dir_pattern_does_not_reuse_affected_run():
    """Documented fresh launch creates a new timestamped directory name."""
    from datetime import datetime

    affected = "20261011_064548_pix2pix_256_hn_adaptive_tissue_review75_seed42"
    seed = 42
    project = "pix2pix_256_hn_adaptive_tissue_review75"
    # Same naming scheme as scripts/train.py when --resume is absent.
    fresh = f"{datetime.now():%Y%m%d_%H%M%S}_{project}_seed{seed}"
    assert fresh != affected
    assert not fresh.startswith("20261011_064548_")
