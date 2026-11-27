"""Tests for adaptive tissue-weighted L1 and DWA controller."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from synthrad_sct.config import load_config
from synthrad_sct.losses.pix2pix_losses import (
    adaptive_tissue_l1_loss,
    generator_loss,
    hu_threshold_to_normalized,
    tissue_masks_from_normalized_ct,
)
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint, save_checkpoint
from synthrad_sct.training.tissue_weight_controller import TissueWeightController


def _hu_to_norm(hu: float, ct_min: float = -1024.0, ct_max: float = 3071.0) -> float:
    return (hu - ct_min) / (ct_max - ct_min) * 2.0 - 1.0


def test_tissue_threshold_boundaries():
    """Exact HU thresholds -500 and 200 after inverse normalization."""
    t_air = hu_threshold_to_normalized(-500.0)
    t_bone = hu_threshold_to_normalized(200.0)
    # Place values in normalized space relative to exact threshold constants.
    ct = torch.tensor(
        [[
            [
                [t_air - 1e-6, t_air],  # air | soft@-500
                [t_bone - 1e-6, t_bone],  # soft | bone@200
            ]
        ]],
        dtype=torch.float32,
    )
    mask = torch.ones_like(ct)
    m = tissue_masks_from_normalized_ct(ct, mask)
    assert bool(m["air"][0, 0, 0, 0]) and not bool(m["soft"][0, 0, 0, 0])
    assert bool(m["soft"][0, 0, 0, 1]) and not bool(m["air"][0, 0, 0, 1])  # -500 inclusive soft
    assert bool(m["soft"][0, 0, 1, 0]) and not bool(m["bone"][0, 0, 1, 0])
    assert bool(m["bone"][0, 0, 1, 1]) and not bool(m["soft"][0, 0, 1, 1])  # 200 inclusive bone


def test_outside_mask_weight_one_before_norm_and_empty_region():
    ct = torch.tensor([[[[_hu_to_norm(400.0), _hu_to_norm(0.0)]]]])
    fake = torch.zeros_like(ct)
    mask = torch.tensor([[[[1.0, 0.0]]]])  # only first pixel inside (bone)
    l1, stats = adaptive_tissue_l1_loss(
        fake,
        ct,
        mask,
        tissue_weights={"air": 1.2, "soft": 0.8, "bone": 1.5},
        normalize_weights=False,
    )
    assert torch.isfinite(l1)
    assert float(stats["n_air"]) == 0.0
    assert float(stats["n_soft"]) == 0.0
    assert float(stats["n_bone"]) == 1.0
    # Outside pixel keeps coefficient 1 before normalization.
    # Reconstruct weight map implicitly: mean_w = (1.5 + 1.0) / 2
    assert float(stats["mean_weight_before_norm"]) == pytest.approx(1.25)


def test_all_ones_recovers_baseline_l1():
    torch.manual_seed(0)
    fake = torch.randn(2, 1, 32, 32)
    real = torch.randn(2, 1, 32, 32)
    mask = (torch.rand(2, 1, 32, 32) > 0.3).float()
    baseline = F.l1_loss(fake, real)
    adaptive, _ = adaptive_tissue_l1_loss(
        fake,
        real,
        mask,
        tissue_weights={"air": 1.0, "soft": 1.0, "bone": 1.0},
        normalize_weights=True,
    )
    assert torch.allclose(adaptive, baseline, rtol=1e-5, atol=1e-6)


def test_weight_map_normalization_finite_and_mean_one_effect():
    torch.manual_seed(1)
    fake = torch.randn(1, 1, 16, 16)
    # Mix of tissues
    hu = torch.full((1, 1, 16, 16), _hu_to_norm(0.0))
    hu[:, :, :4, :] = _hu_to_norm(-800.0)
    hu[:, :, 12:, :] = _hu_to_norm(500.0)
    mask = torch.ones_like(hu)
    l1, stats = adaptive_tissue_l1_loss(
        fake,
        hu,
        mask,
        tissue_weights={"air": 1.4, "soft": 0.9, "bone": 1.2},
        normalize_weights=True,
    )
    assert torch.isfinite(l1)
    assert float(stats["mean_weight_before_norm"]) > 0
    # Effective weights after norm should be finite where regions exist.
    assert torch.isfinite(stats["eff_w_air"])
    assert torch.isfinite(stats["eff_w_soft"])
    assert torch.isfinite(stats["eff_w_bone"])


def test_controller_bounds_and_max_relative_change():
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "initial_weights": {"air": 1.0, "soft": 1.0, "bone": 1.0},
            "controller": {
                "temperature": 2.0,
                "min_weight": 0.7,
                "max_weight": 1.5,
                "smoothing": 1.0,  # take proposal fully after projection
                "max_relative_change": 0.10,
                "update_interval_epochs": 1,
            },
        }
    )
    proposed = {"air": 10.0, "soft": 0.01, "bone": 10.0}
    out = ctrl.apply_proposal(proposed)
    for v in out.values():
        assert 0.7 - 1e-9 <= v <= 1.5 + 1e-9
    assert abs(sum(out.values()) / 3.0 - 1.0) < 1e-8
    assert all(abs(out[k] - 1.0) <= 0.10 + 1e-9 for k in out)


def test_controller_direction_slower_improving_gets_higher_weight():
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "controller": {
                "temperature": 2.0,
                "smoothing": 1.0,
                "max_relative_change": 1.0,  # allow full proposal movement for direction test
                "min_weight": 0.7,
                "max_weight": 1.5,
                "update_interval_epochs": 1,
            },
        }
    )
    # Bone improves slowly (rate ~1), soft improves fast (rate 0.5), air mid
    rates = {"air": 0.8, "soft": 0.5, "bone": 1.0}
    prop = ctrl.propose_from_rates(rates)
    assert prop["bone"] > prop["soft"]
    assert prop["bone"] > prop["air"] > prop["soft"]


def test_controller_smoothing_and_normalization():
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "initial_weights": {"air": 1.0, "soft": 1.0, "bone": 1.0},
            "controller": {
                "smoothing": 0.25,
                "max_relative_change": 1.0,
                "min_weight": 0.7,
                "max_weight": 1.5,
                "update_interval_epochs": 1,
            },
        }
    )
    proposed = {"air": 1.2, "soft": 0.9, "bone": 1.5}
    out = ctrl.apply_proposal(proposed)
    assert abs(sum(out.values()) / 3.0 - 1.0) < 1e-6


def test_controller_update_interval_and_history():
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "controller": {"update_interval_epochs": 2, "smoothing": 1.0, "max_relative_change": 1.0},
        }
    )
    info0 = ctrl.record_epoch_losses(0, {"air": 1.0, "soft": 1.0, "bone": 1.0})
    assert info0["updated"] is False
    info1 = ctrl.record_epoch_losses(1, {"air": 0.9, "soft": 0.5, "bone": 0.95})
    assert info1["updated"] is True
    assert ctrl.n_updates == 1
    assert ctrl.last_update_epoch == 1
    w1 = dict(ctrl.weights)
    info2 = ctrl.record_epoch_losses(2, {"air": 0.8, "soft": 0.4, "bone": 0.9})
    assert info2["updated"] is False  # interval
    assert ctrl.weights == w1


def test_checkpoint_roundtrip_controller(tmp_path: Path):
    ctrl = TissueWeightController({"enabled": True, "controller": {"update_interval_epochs": 1, "smoothing": 1.0}})
    ctrl.record_epoch_losses(0, {"air": 1.0, "soft": 1.0, "bone": 1.0})
    ctrl.record_epoch_losses(1, {"air": 0.9, "soft": 0.5, "bone": 1.0})
    assert ctrl.n_updates == 1

    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=1e-4)
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=1e-4)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optim_g=opt_g,
        optim_d=opt_d,
        epoch=1,
        config={},
        tissue_weight_controller=ctrl.state_dict(),
    )
    ctrl2 = TissueWeightController({"enabled": True})
    state = load_checkpoint(path, model, opt_g, opt_d)
    ctrl2.load_state_dict(state["tissue_weight_controller"])
    assert ctrl2.n_updates == 1
    assert ctrl2.last_update_epoch == 1
    assert ctrl2.weights == pytest.approx(ctrl.weights)
    assert len(ctrl2.loss_history) == 2


def test_generator_loss_rejects_stacked_weighting():
    fake_logits = torch.zeros(1, 1, 4, 4)
    fake = torch.zeros(1, 1, 8, 8)
    real = torch.zeros(1, 1, 8, 8)
    with pytest.raises(ValueError, match="At most one"):
        generator_loss(
            fake_logits,
            fake,
            real,
            bone_weighted_l1={"enabled": True},
            adaptive_tissue_l1={"enabled": True},
        )


def test_amp_compatible_adaptive_loss():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for AMP smoke test")
    device = torch.device("cuda")
    fake = torch.randn(2, 1, 32, 32, device=device, requires_grad=True)
    real = torch.randn(2, 1, 32, 32, device=device)
    mask = torch.ones_like(real)
    with torch.amp.autocast("cuda", enabled=True):
        l1, stats = adaptive_tissue_l1_loss(
            fake,
            real,
            mask,
            tissue_weights={"air": 1.1, "soft": 0.9, "bone": 1.2},
        )
        total = l1 * 100.0
    assert torch.isfinite(total)
    total.backward()
    assert fake.grad is not None
    assert torch.isfinite(fake.grad).all()
    assert torch.isfinite(stats["abs_sum_bone"])


def test_config_adaptive_disables_bone_and_keeps_cohort():
    cfg = load_config("configs/pix2pix_256_hn_adaptive_tissue.yaml")
    baseline = load_config("configs/pix2pix_256.yaml")
    bone = load_config("configs/pix2pix_256_hn_bonew2.yaml")
    assert cfg["loss"]["adaptive_tissue_l1"]["enabled"] is True
    assert cfg["loss"]["bone_weighted_l1"]["enabled"] is False
    assert bone["loss"]["bone_weighted_l1"]["enabled"] is True
    assert baseline["loss"].get("adaptive_tissue_l1", {}).get("enabled") is False
    assert cfg["licensing"]["allowed_centers"] == ["A", "C"]
    assert cfg["split"]["seed"] == 42
    assert cfg["training"]["epochs"] == 100
    assert cfg["training"]["validate_every"] == 2
    assert cfg["early_stopping"]["enabled"] is True
    assert cfg["early_stopping"]["min_epochs"] == 50
    assert cfg["early_stopping"]["patience"] == 10
    assert cfg["early_stopping"]["min_delta"] == 0.5
    assert cfg["performance"]["reuse_generator_forward"] is False
    assert cfg["loss"]["l1_weight"] == 100.0
    ctrl = cfg["loss"]["adaptive_tissue_l1"]["controller"]
    assert ctrl["temperature"] == 2.0
    assert ctrl["min_weight"] == 0.7
    assert ctrl["max_weight"] == 1.5
    assert ctrl["smoothing"] == 0.25
    assert ctrl["max_relative_change"] == 0.10
    assert ctrl["update_interval_epochs"] == 2


def test_adaptive_fast_config_preserves_scientific_controls():
    base = load_config("configs/pix2pix_256_hn_adaptive_tissue.yaml")
    fast = load_config("configs/pix2pix_256_hn_adaptive_tissue_fast.yaml")
    assert fast["validation"]["mode"] == "fast"
    assert base["validation"].get("mode", "full") == "full"
    assert fast["training"]["batch_size"] == base["training"]["batch_size"] == 2
    assert fast["loss"]["adaptive_tissue_l1"] == base["loss"]["adaptive_tissue_l1"]
    assert fast["performance"]["reuse_generator_forward"] is False
    assert fast["performance"].get("allow_tf32", False) is False
    assert fast["early_stopping"] == base["early_stopping"]
    assert fast["training"]["validate_every"] == base["training"]["validate_every"] == 2


def _assert_invariants(prev: dict[str, float], out: dict[str, float], *, max_rel: float = 0.10) -> None:
    keys = ("air", "soft", "bone")
    for k in keys:
        assert 0.7 - 1e-9 <= out[k] <= 1.5 + 1e-9
        rel = abs(out[k] - prev[k]) / max(prev[k], 1e-12)
        assert rel <= max_rel + 1e-9
    assert abs(sum(out[k] for k in keys) / 3.0 - 1.0) < 1e-8


def test_regression_near_boundary_extreme_proposal_stays_feasible():
    """Deterministic case that previously leaked soft below 0.7 after normalize."""
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "controller": {
                "smoothing": 0.25,
                "max_relative_change": 0.10,
                "min_weight": 0.7,
                "max_weight": 1.5,
            },
        }
    )
    # Exact failing start from the pre-training audit stress test.
    prev = {
        "air": 1.3638431882224822,
        "soft": 0.7079636486458335,
        "bone": 0.9281931631316843,
    }
    ctrl.weights = dict(prev)
    out = ctrl.apply_proposal({"air": 10.0, "soft": 0.01, "bone": 10.0})
    _assert_invariants(prev, out)
    assert out["soft"] >= 0.7 - 1e-12


def test_stress_random_feasible_starts_extreme_proposals_seed42():
    rng = np.random.default_rng(42)
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "controller": {
                "smoothing": 0.25,
                "max_relative_change": 0.10,
                "min_weight": 0.7,
                "max_weight": 1.5,
            },
        }
    )
    n_ok = 0
    max_bound_dev = 0.0
    max_mean_dev = 0.0
    max_rel = 0.0
    for _ in range(20_000):
        a, b = rng.uniform(0.7, 1.5, size=2)
        c = 3.0 - a - b
        if not (0.7 <= c <= 1.5):
            continue
        prev = {"air": float(a), "soft": float(b), "bone": float(c)}
        ctrl.weights = dict(prev)
        prop = {
            "air": float(rng.choice([0.01, 10.0, 0.7, 1.5])),
            "soft": float(rng.choice([0.01, 10.0, 0.7, 1.5])),
            "bone": float(rng.choice([0.01, 10.0, 0.7, 1.5])),
        }
        out = ctrl.apply_proposal(prop)
        _assert_invariants(prev, out)
        for k in ("air", "soft", "bone"):
            max_bound_dev = max(
                max_bound_dev,
                max(0.0, 0.7 - out[k], out[k] - 1.5),
            )
            max_rel = max(max_rel, abs(out[k] - prev[k]) / max(prev[k], 1e-12))
        max_mean_dev = max(max_mean_dev, abs(sum(out.values()) / 3.0 - 1.0))
        n_ok += 1
    assert n_ok > 1000
    assert max_bound_dev <= 1e-12
    assert max_mean_dev < 1e-8
    assert max_rel <= 0.10 + 1e-9


def test_production_equal_init_updates_keep_invariants():
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "controller": {
                "smoothing": 0.25,
                "max_relative_change": 0.10,
                "update_interval_epochs": 1,
                "temperature": 2.0,
            },
        }
    )
    L = {"air": 1.0, "soft": 1.0, "bone": 1.0}
    ctrl.record_epoch_losses(0, L)
    for i in range(1, 201):
        prev = dict(ctrl.weights)
        L = {
            "air": max(1e-4, L["air"] * 0.95),
            "soft": max(1e-4, L["soft"] * 0.5),
            "bone": L["bone"] * 1.05,
        }
        info = ctrl.record_epoch_losses(i, L)
        if info["updated"]:
            _assert_invariants(prev, ctrl.weights)
    assert ctrl.n_updates > 0


def test_adaptation_direction_after_projection():
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "initial_weights": {"air": 1.0, "soft": 1.0, "bone": 1.0},
            "controller": {
                "smoothing": 1.0,
                "max_relative_change": 0.10,
                "temperature": 2.0,
            },
        }
    )
    prop = ctrl.propose_from_rates({"air": 0.8, "soft": 0.5, "bone": 1.0})
    assert prop["bone"] > prop["air"] > prop["soft"]
    out = ctrl.apply_proposal(prop)
    _assert_invariants({"air": 1.0, "soft": 1.0, "bone": 1.0}, out)
    assert out["bone"] > out["soft"]


def test_nonfinite_proposal_keeps_previous_weights():
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "initial_weights": {"air": 1.1, "soft": 0.95, "bone": 0.95},
        }
    )
    prev = dict(ctrl.weights)
    out = ctrl.apply_proposal({"air": float("nan"), "soft": 1.0, "bone": 1.0})
    assert out == prev


def test_checkpoint_roundtrip_after_projected_update(tmp_path: Path):
    ctrl = TissueWeightController(
        {
            "enabled": True,
            "controller": {"update_interval_epochs": 1, "smoothing": 0.25},
        }
    )
    ctrl.weights = {
        "air": 1.3638431882224822,
        "soft": 0.7079636486458335,
        "bone": 0.9281931631316843,
    }
    ctrl.record_epoch_losses(0, {"air": 1.0, "soft": 1.0, "bone": 1.0})
    ctrl.record_epoch_losses(1, {"air": 0.9, "soft": 0.4, "bone": 1.1})
    assert ctrl.n_updates == 1
    _assert_invariants(
        {
            "air": 1.3638431882224822,
            "soft": 0.7079636486458335,
            "bone": 0.9281931631316843,
        },
        ctrl.weights,
    )

    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=1e-4)
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=1e-4)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optim_g=opt_g,
        optim_d=opt_d,
        epoch=1,
        config={},
        tissue_weight_controller=ctrl.state_dict(),
    )
    ctrl2 = TissueWeightController({"enabled": True})
    state = load_checkpoint(path, model, opt_g, opt_d)
    ctrl2.load_state_dict(state["tissue_weight_controller"])
    assert ctrl2.n_updates == 1
    assert ctrl2.weights == pytest.approx(ctrl.weights)
    assert abs(sum(ctrl2.weights.values()) / 3.0 - 1.0) < 1e-8
