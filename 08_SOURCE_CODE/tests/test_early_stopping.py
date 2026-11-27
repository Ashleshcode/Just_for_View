"""Unit tests for validation-based early stopping."""

from __future__ import annotations

from pathlib import Path

import torch

from synthrad_sct.config import load_config
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint, save_checkpoint
from synthrad_sct.training.early_stopping import EarlyStopping
from synthrad_sct.training.scheduler import build_scheduler


def _es(**kwargs) -> EarlyStopping:
    cfg = {
        "enabled": True,
        "monitor": "val_mae",
        "mode": "min",
        "min_epochs": 50,
        "patience": 10,
        "min_delta": 0.5,
    }
    cfg.update(kwargs)
    return EarlyStopping(cfg)


def test_improvement_detection_min_delta():
    es = _es()
    assert es.is_improvement(100.0)  # first score
    es.best_score = 100.0
    assert es.is_improvement(99.5)  # exactly min_delta
    assert es.is_improvement(99.4)
    assert not es.is_improvement(99.6)  # < 0.5 HU drop
    assert not es.is_improvement(100.0)


def test_patience_reset_on_meaningful_improvement():
    es = _es(min_epochs=0, patience=3)
    assert not es.step(0, {"mae_hu": 100.0}, max_epochs=100)
    assert es.bad_checks == 0
    assert not es.step(1, {"mae_hu": 99.8}, max_epochs=100)  # not enough
    assert es.bad_checks == 1
    assert not es.step(2, {"mae_hu": 99.0}, max_epochs=100)  # improves by 1.0
    assert es.bad_checks == 0
    assert es.best_score == 99.0
    assert es.best_epoch == 2


def test_patience_exhaustion_stops():
    es = _es(min_epochs=0, patience=3, min_delta=0.5)
    es.step(0, {"mae_hu": 100.0}, max_epochs=100)
    assert not es.step(1, {"mae_hu": 100.0}, max_epochs=100)
    assert not es.step(2, {"mae_hu": 100.0}, max_epochs=100)
    assert es.step(3, {"mae_hu": 100.0}, max_epochs=100)
    assert es.stopped
    assert es.bad_checks == 3
    assert "early_stopping" in es.stop_reason


def test_min_epochs_enforced_before_stop():
    es = _es(min_epochs=50, patience=2, min_delta=0.5)
    es.step(0, {"mae_hu": 100.0}, max_epochs=100)
    # Non-improvements before min_epochs do not accrue patience.
    for ep in (10, 20, 30, 40, 48, 49):
        assert not es.step(ep, {"mae_hu": 100.0}, max_epochs=100)
        assert es.bad_checks == 0
        assert not es.stopped
    # After floor: first bad check
    assert not es.step(50, {"mae_hu": 100.0}, max_epochs=100)
    assert es.bad_checks == 1
    assert es.step(51, {"mae_hu": 100.0}, max_epochs=100)
    assert es.stopped
    assert es.best_epoch == 0


def test_max_epochs_completion_reason():
    es = _es(min_epochs=50, patience=10)
    es.step(50, {"mae_hu": 90.0}, max_epochs=100)
    # Improving path never trips patience; mark normal completion.
    es.mark_max_epochs_reached(100)
    assert es.stop_reason == "reached_max_epochs: 100"
    assert not es.stopped


def test_disabled_never_stops():
    es = _es(enabled=False, min_epochs=0, patience=1)
    for ep in range(20):
        assert not es.step(ep, {"mae_hu": 100.0}, max_epochs=100)
    assert not es.stopped
    assert es.n_checks == 0  # step returns immediately when disabled


def test_skipped_epochs_are_not_checks():
    """Trainer must only call step on validation epochs; simulate that contract."""
    es = _es(min_epochs=0, patience=2, min_delta=0.5)
    # validate_every=2 → checks on epochs 1, 3, 5 (matching trainer (epoch+1)%2==0)
    assert not es.step(1, {"mae_hu": 100.0}, max_epochs=100)
    # epoch 2 skipped — no step call
    assert not es.step(3, {"mae_hu": 100.0}, max_epochs=100)
    assert es.n_checks == 2
    assert es.bad_checks == 1
    assert es.step(5, {"mae_hu": 100.0}, max_epochs=100)
    assert es.n_checks == 3


def test_checkpoint_resume_restores_best_and_patience(tmp_path: Path):
    es = _es(min_epochs=50, patience=10)
    es.step(1, {"mae_hu": 120.0}, max_epochs=100)
    es.step(51, {"mae_hu": 119.8}, max_epochs=100)  # not meaningful; accrues
    es.step(53, {"mae_hu": 119.7}, max_epochs=100)
    assert es.bad_checks == 2
    assert es.best_score == 120.0

    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=1e-4)
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=1e-4)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optim_g=opt_g,
        optim_d=opt_d,
        epoch=53,
        config={"early_stopping": es.state_dict()},
        best_scores={"mae_hu": 120.0},
        early_stopping=es.state_dict(),
    )

    es2 = _es(min_epochs=50, patience=10)
    state = load_checkpoint(path, model, opt_g, opt_d)
    es2.load_state_dict(state.get("early_stopping"))
    assert es2.best_score == 120.0
    assert es2.best_epoch == 1
    assert es2.bad_checks == 2
    assert es2.n_checks == 3
    # Continue: one more bad check does not yet stop (patience 10)
    assert not es2.step(55, {"mae_hu": 119.6}, max_epochs=100)
    assert es2.bad_checks == 3


def test_bonew2_config_enables_early_stopping_baseline_disabled():
    baseline = load_config("configs/pix2pix_256.yaml")
    bone = load_config("configs/pix2pix_256_hn_bonew2.yaml")
    assert baseline.get("early_stopping", {}).get("enabled") is False
    assert bone["early_stopping"]["enabled"] is True
    assert bone["early_stopping"]["monitor"] == "val_mae"
    assert bone["early_stopping"]["mode"] == "min"
    assert bone["early_stopping"]["min_epochs"] == 50
    assert bone["early_stopping"]["patience"] == 10
    assert bone["early_stopping"]["min_delta"] == 0.5
    assert bone["training"]["validate_every"] == 2
    assert bone["training"]["epochs"] == 100
    assert bone["scheduler"]["decay_start_epoch"] == 50
    assert bone["scheduler"]["total_epochs"] == 100
    assert bone.get("performance", {}).get("reuse_generator_forward") is False
    # Cohort / split unchanged
    assert bone["licensing"]["allowed_centers"] == ["A", "C"]
    assert bone["split"]["seed"] == 42


def test_scheduler_boundaries_unchanged_with_early_stop_config():
    """Decay still starts at epoch 50 over a 100-epoch budget."""
    bone = load_config("configs/pix2pix_256_hn_bonew2.yaml")
    sched = bone["scheduler"]
    assert sched["decay_start_epoch"] == 50
    assert sched["total_epochs"] == 100
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([param], lr=2e-4)
    lr_sched = build_scheduler(
        opt,
        total_epochs=int(sched["total_epochs"]),
        decay_start_epoch=int(sched["decay_start_epoch"]),
    )
    for _ in range(50):
        opt.step()
        lr_sched.step()
    assert abs(opt.param_groups[0]["lr"] - 2e-4) < 1e-12
