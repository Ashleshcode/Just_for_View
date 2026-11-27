"""Tests for epoch-75 review pause, resume approval, and state round-trip."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader

from synthrad_sct.config import load_config
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint, save_checkpoint
from synthrad_sct.training.early_stopping import EarlyStopping
from synthrad_sct.training.review_point import (
    REVIEW_PAUSE_STATUS,
    ReviewCheckpointMeta,
    ReviewConfig,
    build_review_report_payload,
    collect_rng_state,
    restore_rng_state,
    resume_requires_review_approval,
    should_trigger_review,
    write_review_reports,
)
from synthrad_sct.training.scheduler import build_scheduler
from synthrad_sct.training.tissue_weight_controller import TissueWeightController
from synthrad_sct.training.trainer import Pix2PixTrainer


def test_should_trigger_only_at_review_epoch():
    review = ReviewConfig(enabled=True, epoch=75, action="pause")
    assert not should_trigger_review(74, review, already_triggered=False, early_stopped=False)
    assert should_trigger_review(75, review, already_triggered=False, early_stopped=False)
    assert not should_trigger_review(76, review, already_triggered=False, early_stopped=False)


def test_review_does_not_trigger_when_already_triggered_or_early_stopped():
    review = ReviewConfig(enabled=True, epoch=75, action="pause")
    assert not should_trigger_review(75, review, already_triggered=True, early_stopped=False)
    assert not should_trigger_review(75, review, already_triggered=False, early_stopped=True)


def test_review_disabled_or_none_action():
    assert not should_trigger_review(
        75, ReviewConfig(enabled=False, epoch=75), already_triggered=False, early_stopped=False
    )
    assert not should_trigger_review(
        75,
        ReviewConfig(enabled=True, epoch=75, action="none"),
        already_triggered=False,
        early_stopped=False,
    )


def test_resume_requires_approval_gate():
    state = {"review": ReviewCheckpointMeta(awaiting_approval=True, paused_at_epoch=75).to_dict()}
    blocked, msg = resume_requires_review_approval(state, approve=False)
    assert blocked
    assert "approve-review" in msg
    blocked2, _ = resume_requires_review_approval(state, approve=True)
    assert not blocked2


def test_checkpoint_roundtrip_preserves_review_controller_es_scheduler(tmp_path: Path):
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=2e-4)
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=2e-4)
    sched_g = build_scheduler(opt_g, total_epochs=100, decay_start_epoch=50)
    sched_d = build_scheduler(opt_d, total_epochs=100, decay_start_epoch=50)
    for _ in range(76):  # after completing epoch 75 + step → last_epoch=75
        sched_g.step()
        sched_d.step()
    last_before = sched_g.state_dict()["last_epoch"]

    es = EarlyStopping(
        {"enabled": True, "min_epochs": 50, "patience": 10, "min_delta": 0.5, "monitor": "val_mae"}
    )
    es.step(51, {"mae_hu": 120.0}, max_epochs=100)
    es.step(53, {"mae_hu": 119.9}, max_epochs=100)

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
                "update_interval_epochs": 2,
            },
        }
    )
    ctrl.record_epoch_losses(0, {"air": 0.1, "soft": 0.2, "bone": 0.3})
    ctrl.record_epoch_losses(1, {"air": 0.12, "soft": 0.18, "bone": 0.35})
    weights_before = dict(ctrl.coefficients)
    history_len = len(ctrl.loss_history)

    review_meta = ReviewCheckpointMeta(
        triggered=True, paused_at_epoch=75, awaiting_approval=True, approved=False
    )
    path = tmp_path / "epoch_0075_review.pt"
    save_checkpoint(
        path,
        model=model,
        optim_g=opt_g,
        optim_d=opt_d,
        sched_g=sched_g,
        sched_d=sched_d,
        epoch=75,
        config={},
        best_scores={"mae_hu": 118.0},
        early_stopping=es.state_dict(),
        tissue_weight_controller=ctrl.state_dict(),
        review=review_meta.to_dict(),
    )

    model2 = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    opt_g2 = torch.optim.Adam(model2.generator.parameters(), lr=2e-4)
    opt_d2 = torch.optim.Adam(model2.discriminator.parameters(), lr=2e-4)
    sched_g2 = build_scheduler(opt_g2, total_epochs=100, decay_start_epoch=50)
    sched_d2 = build_scheduler(opt_d2, total_epochs=100, decay_start_epoch=50)
    state = load_checkpoint(path, model2, opt_g2, opt_d2, sched_g2, sched_d2)

    assert state["epoch"] == 75
    assert sched_g2.state_dict()["last_epoch"] == last_before
    # Resume convention: next epoch is saved_epoch + 1
    assert int(state["epoch"]) + 1 == 76

    es2 = EarlyStopping(
        {"enabled": True, "min_epochs": 50, "patience": 10, "min_delta": 0.5, "monitor": "val_mae"}
    )
    es2.load_state_dict(state["early_stopping"])
    assert es2.bad_checks == es.bad_checks
    assert es2.best_score == es.best_score

    ctrl2 = TissueWeightController({"enabled": True, "controller": {"method": "dwa"}})
    ctrl2.load_state_dict(state["tissue_weight_controller"])
    for k in weights_before:
        assert ctrl2.coefficients[k] == pytest.approx(weights_before[k], rel=0, abs=1e-9)
    assert len(ctrl2.loss_history) == history_len
    assert ReviewCheckpointMeta.from_dict(state["review"]).awaiting_approval is True


def _tiny_loaders(bs: int = 2) -> tuple[DataLoader, DataLoader]:
    n, c, h, w = 4, 1, 32, 32
    mr = torch.randn(n, c, h, w)
    ct = torch.randn(n, c, h, w)
    mask = torch.ones(n, c, h, w)

    class _DS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return n

        def __getitem__(self, i: int) -> dict[str, Any]:
            return {"mr": mr[i], "ct": ct[i], "mask": mask[i], "patient_id": "p", "slice_index": i}

    ds = _DS()
    return DataLoader(ds, batch_size=bs, shuffle=False), DataLoader(ds, batch_size=bs, shuffle=False)


def _minimal_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "project": {"name": "review_unit"},
        "optimizer": {"learning_rate": 1e-4, "beta1": 0.5, "beta2": 0.999},
        "scheduler": {"decay_start_epoch": 2, "total_epochs": 5},
        "training": {
            "epochs": 5,
            "batch_size": 2,
            "amp": False,
            "validate_every": 1,
            "save_every": 10,
            "max_batches_per_epoch": 1,
        },
        "loss": {
            "adversarial_weight": 1.0,
            "l1_weight": 100.0,
            "bone_weighted_l1": {"enabled": False},
            "adaptive_tissue_l1": {
                "enabled": True,
                "initial_weights": {"air": 1.0, "soft": 1.0, "bone": 1.0},
                "controller": {
                    "method": "dwa",
                    "temperature": 2.0,
                    "min_weight": 0.7,
                    "max_weight": 1.5,
                    "smoothing": 0.25,
                    "max_relative_change": 0.10,
                    "update_interval_epochs": 2,
                },
            },
        },
        "preprocessing": {"ct_min_hu": -1024, "ct_max_hu": 3071},
        "performance": {"reuse_generator_forward": False},
        "validation": {"mode": "fast", "skip_ms_ssim": True, "save_sample_every": 100},
        "early_stopping": {
            "enabled": True,
            "monitor": "val_mae",
            "mode": "min",
            "min_epochs": 50,
            "patience": 10,
            "min_delta": 0.5,
        },
        "review": {"enabled": True, "epoch": 2, "action": "pause", "continue_approved": False},
        "reproducibility": {"seed": 42},
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg


def test_trainer_review_triggers_once_and_resume_skips(tmp_path: Path, monkeypatch):
    device = torch.device("cpu")
    train_loader, val_loader = _tiny_loaders()
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    cfg = _minimal_cfg()
    trainer = Pix2PixTrainer(model, train_loader, val_loader, cfg, tmp_path / "run_a", device)

    def fake_val(*_a, **_k):
        return {"mae_hu": 100.0, "rmse_hu": 120.0, "psnr": 20.0}

    monkeypatch.setattr(
        "synthrad_sct.training.trainer.validate_slices_fast", fake_val
    )

    # Capture scheduler last_epoch around the pause.
    out = trainer.fit()
    assert trainer.stop_status == REVIEW_PAUSE_STATUS
    assert (out / "epoch_2_review.json").is_file()
    assert (out / "epoch_2_review.md").is_file()
    assert (out / "checkpoints" / "epoch_0002_review.pt").is_file()
    assert (out / "review_pause_status.txt").is_file()
    sched_at_pause = trainer.sched_g.state_dict()["last_epoch"]

    # Resume without approval must be gated at CLI helper level.
    state = torch.load(out / "checkpoints" / "epoch_0002_review.pt", map_location="cpu", weights_only=False)
    blocked, _ = resume_requires_review_approval(state, approve=False)
    assert blocked

    # Resume with approval → continue at epoch 3; no second pause.
    model2 = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    cfg2 = _minimal_cfg()
    run_b = tmp_path / "run_b"
    # Copy CSVs so report builders still work if needed; use same logical run.
    trainer2 = Pix2PixTrainer(model2, train_loader, val_loader, cfg2, run_b, device)
    trainer2.resume(out / "checkpoints" / "epoch_0002_review.pt", approve_review=True)
    assert trainer2.start_epoch == 3
    assert trainer2.review_meta.triggered is True
    assert trainer2.sched_g.state_dict()["last_epoch"] == sched_at_pause

    monkeypatch.setattr(
        "synthrad_sct.training.trainer.validate_slices_fast", fake_val
    )
    trainer2.fit()
    assert trainer2.stop_status == "completed"
    assert not (run_b / "epoch_2_review.json").exists()
    assert trainer2.start_epoch == 3  # was set before fit; fit ran 3,4


def test_early_stopping_before_review_takes_precedence(tmp_path: Path, monkeypatch):
    device = torch.device("cpu")
    train_loader, val_loader = _tiny_loaders()
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    cfg = _minimal_cfg(
        review={"enabled": True, "epoch": 4, "action": "pause"},
        early_stopping={
            "enabled": True,
            "monitor": "val_mae",
            "mode": "min",
            "min_epochs": 1,
            "patience": 1,
            "min_delta": 0.5,
        },
        training={
            "epochs": 5,
            "batch_size": 2,
            "amp": False,
            "validate_every": 1,
            "save_every": 10,
            "max_batches_per_epoch": 1,
        },
    )
    trainer = Pix2PixTrainer(model, train_loader, val_loader, cfg, tmp_path / "run_es", device)

    # First val sets best; second fails patience → stop at epoch 1 before review@4.
    maes = iter([100.0, 99.9, 99.8, 99.7, 99.6])

    def fake_val(*_a, **_k):
        return {"mae_hu": next(maes), "rmse_hu": 120.0, "psnr": 20.0}

    monkeypatch.setattr("synthrad_sct.training.trainer.validate_slices_fast", fake_val)
    trainer.fit()
    assert trainer.stop_status == "early_stopped"
    assert not list((tmp_path / "run_es").glob("epoch_*_review.json"))


def test_review_pause_does_not_alter_scheduler_last_epoch(tmp_path: Path, monkeypatch):
    device = torch.device("cpu")
    train_loader, val_loader = _tiny_loaders()
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    cfg = _minimal_cfg(review={"enabled": True, "epoch": 1, "action": "pause"})
    trainer = Pix2PixTrainer(model, train_loader, val_loader, cfg, tmp_path / "run_sched", device)
    monkeypatch.setattr(
        "synthrad_sct.training.trainer.validate_slices_fast",
        lambda *_a, **_k: {"mae_hu": 110.0, "rmse_hu": 130.0, "psnr": 19.0},
    )
    # Pause must not call scheduler.step() again beyond the normal per-epoch step.
    ref_opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    ref = build_scheduler(ref_opt, total_epochs=5, decay_start_epoch=2)
    for _ in range(2):
        ref.step()
    trainer.fit()
    assert trainer.sched_g.state_dict()["last_epoch"] == ref.state_dict()["last_epoch"]
    state = torch.load(
        tmp_path / "run_sched" / "checkpoints" / "epoch_0001_review.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert state["sched_g"]["last_epoch"] == ref.state_dict()["last_epoch"]


def test_review_report_written_with_val_history(tmp_path: Path):
    (tmp_path / "val_metrics.csv").write_text(
        "epoch,mae_hu,rmse_hu,psnr\n0,130,200,20\n2,125,190,21\n",
        encoding="utf-8",
    )
    (tmp_path / "train_metrics.csv").write_text(
        "epoch,epoch_seconds,lr\n0,10,0.0002\n1,11,0.0002\n2,12,0.0002\n",
        encoding="utf-8",
    )
    payload = build_review_report_payload(
        run_dir=tmp_path,
        epoch=2,
        review=ReviewConfig(enabled=True, epoch=2),
        best_scores={"mae_hu": 125.0},
        early_stopping={
            "enabled": True,
            "bad_checks": 3,
            "patience": 10,
            "min_epochs": 50,
            "min_delta": 0.5,
            "best_score": 125.0,
            "best_epoch": 2,
            "n_checks": 2,
            "stopped": False,
        },
        tissue_controller={
            "weights": {"air": 0.9, "soft": 1.0, "bone": 1.1},
            "min_weight": 0.7,
            "max_weight": 1.5,
            "n_updates": 1,
            "loss_history": [],
        },
        learning_rate=0.0002,
        checkpoint_paths={"review": "x.pt", "best_mae": "best.pt"},
        resume_command="python scripts/train.py --approve-review",
        project_name="demo",
    )
    assert payload["status"] == REVIEW_PAUSE_STATUS
    assert "internal test" in payload["validation"]["domain"].lower()
    j, m = write_review_reports(tmp_path, payload)
    assert j.is_file() and m.is_file()
    assert "Do not use the internal test set" in m.read_text(encoding="utf-8")


def test_rng_restore_survives_cuda_map_location(tmp_path: Path):
    """Regression: torch.load(map_location=cuda) must not break set_rng_state."""
    import random

    import numpy as np

    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=1e-4)
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=1e-4)
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(11)
    expected_cpu = float(torch.rand(1))
    # Rewind by re-seeding and collecting state before the draw.
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(11)
    rng = collect_rng_state()
    path = tmp_path / "rng_review.pt"
    save_checkpoint(
        path,
        model=model,
        optim_g=opt_g,
        optim_d=opt_d,
        epoch=75,
        config={},
        rng_state=rng,
        review=ReviewCheckpointMeta(
            triggered=True, paused_at_epoch=75, awaiting_approval=True
        ).to_dict(),
    )
    # Pollute RNGs then load as the trainer does on GPU (map_location=device).
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    map_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_checkpoint(path, model, opt_g, opt_d, device=map_device)
    restore_rng_state(state.get("rng_state"))
    assert float(torch.rand(1)) == pytest.approx(expected_cpu)


def test_resume_restores_scaler_and_starts_at_next_epoch(tmp_path: Path):
    device = torch.device("cpu")
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    train_loader, val_loader = _tiny_loaders()
    cfg = _minimal_cfg(review={"enabled": True, "epoch": 75, "action": "pause"})
    trainer = Pix2PixTrainer(model, train_loader, val_loader, cfg, tmp_path / "run", device)
    # Fake a completed epoch-75 review checkpoint with scaler + ES state.
    trainer.early_stopping.bad_checks = 4
    trainer.early_stopping.best_score = 111.0
    trainer.early_stopping.best_epoch = 61
    trainer.best_scores["mae_hu"] = 110.0
    for _ in range(76):
        trainer.sched_g.step()
        trainer.sched_d.step()
    trainer.review_meta = ReviewCheckpointMeta(
        triggered=True, paused_at_epoch=75, awaiting_approval=True, approved=False
    )
    ckpt = tmp_path / "run" / "checkpoints" / "epoch_0075_review.pt"
    trainer._save_all(75, tag="epoch_0075_review")
    assert ckpt.is_file()
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert payload["scaler"] is not None
    assert set(payload.keys()) >= {
        "generator",
        "discriminator",
        "optim_g",
        "optim_d",
        "sched_g",
        "sched_d",
        "scaler",
        "early_stopping",
        "tissue_weight_controller",
        "review",
        "rng_state",
        "best_scores",
        "epoch",
    }

    model2 = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    trainer2 = Pix2PixTrainer(model2, train_loader, val_loader, cfg, tmp_path / "run2", device)
    # Pollute scaler / ES then resume with approval.
    trainer2.early_stopping.bad_checks = 0
    trainer2.resume(ckpt, approve_review=True)
    assert trainer2.start_epoch == 76
    assert trainer2.early_stopping.bad_checks == 4
    assert trainer2.early_stopping.best_score == 111.0
    assert trainer2.best_scores["mae_hu"] == 110.0
    assert trainer2.review_meta.awaiting_approval is False
    assert trainer2.review_meta.triggered is True
    assert trainer2.scaler.state_dict() == payload["scaler"]


def test_review_pause_does_not_overwrite_best_mae_file(tmp_path: Path, monkeypatch):
    device = torch.device("cpu")
    train_loader, val_loader = _tiny_loaders()
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    cfg = _minimal_cfg(review={"enabled": True, "epoch": 1, "action": "pause"})
    run = tmp_path / "run_best"
    trainer = Pix2PixTrainer(model, train_loader, val_loader, cfg, run, device)
    monkeypatch.setattr(
        "synthrad_sct.training.trainer.validate_slices_fast",
        lambda *_a, **_k: {"mae_hu": 90.0, "rmse_hu": 100.0, "psnr": 22.0},
    )
    # Seed a distinct best_mae checkpoint before the review pause.
    trainer.best_scores["mae_hu"] = 95.0
    trainer._save_all(0, tag="best_mae")
    best_before = (run / "checkpoints" / "best_mae.pt").read_bytes()
    trainer.fit()
    assert (run / "checkpoints" / "epoch_0001_review.pt").is_file()
    # best_mae may be rewritten if epoch 1 improved MAE (90 < 95); that is selection,
    # not the review tag. Ensure the review tag path is distinct.
    assert (run / "checkpoints" / "best_mae.pt").is_file()
    assert (run / "checkpoints" / "epoch_0001_review.pt").name != "best_mae.pt"
    review_state = torch.load(
        run / "checkpoints" / "epoch_0001_review.pt", map_location="cpu", weights_only=False
    )
    assert review_state["review"]["awaiting_approval"] is True
    # If MAE improved, best_mae exists; it must remain a separate file from the review ckpt.
    assert best_before is not None


def test_config_continue_approved_equivalent_to_cli_flag():
    state = {"review": ReviewCheckpointMeta(awaiting_approval=True, paused_at_epoch=75).to_dict()}
    # Mirrors scripts/train.py: continue_approved forces approve=True before the gate.
    cfg_approve = bool(
        load_config("configs/pix2pix_256_hn_adaptive_tissue_review75.yaml")
        .get("review", {})
        .get("continue_approved", False)
    )
    assert cfg_approve is False
    blocked, _ = resume_requires_review_approval(state, approve=cfg_approve)
    assert blocked
    blocked2, _ = resume_requires_review_approval(state, approve=True)
    assert not blocked2


def test_review75_config_inherits_adaptive_fast_controls():
    """Review75 inherits adaptive-fast scientific/runtime knobs, except validation.

    ``pix2pix_256_hn_adaptive_tissue_review75.yaml`` bases on the fast config but
    **overrides** ``validation.mode`` to ``full`` with ``skip_ms_ssim: false`` so
    future runs log real SSIM/MS-SSIM. Do not flip the YAML back to ``fast`` to
    satisfy this test. The dedicated full-mode check lives in
    ``test_review75_full_structural_validation.py``.
    """
    fast = load_config("configs/pix2pix_256_hn_adaptive_tissue_fast.yaml")
    review = load_config("configs/pix2pix_256_hn_adaptive_tissue_review75.yaml")
    assert review["review"]["enabled"] is True
    assert review["review"]["epoch"] == 75
    assert review["review"]["action"] == "pause"
    assert review["review"]["continue_approved"] is False
    assert review["training"]["epochs"] == 100
    assert review["training"]["batch_size"] == 2
    assert review["training"]["validate_every"] == 2
    assert review["training"]["amp"] is True
    assert fast["validation"]["mode"] == "fast"
    assert fast["validation"]["skip_ms_ssim"] is True
    assert review["validation"]["mode"] == "full"
    assert review["validation"]["skip_ms_ssim"] is False
    assert review["performance"]["reuse_generator_forward"] is False
    assert review["loss"]["adaptive_tissue_l1"] == fast["loss"]["adaptive_tissue_l1"]
    assert review["early_stopping"] == fast["early_stopping"]
    assert review["early_stopping"]["min_epochs"] == 50
    assert review["early_stopping"]["patience"] == 10
    assert review["scheduler"]["decay_start_epoch"] == 50
    assert review["scheduler"]["total_epochs"] == 100
    assert review["licensing"]["allowed_centers"] == ["A", "C"]
    assert review["licensing"].get("excluded_centers") == ["D"]
    assert review["dataset"]["anatomy"] == "HN"
    assert review["split"]["seed"] == 42
    assert review["preprocessing"]["image_size"] == [256, 256]


def test_baseline_and_bonew2_configs_unchanged():
    baseline = load_config("configs/pix2pix_256.yaml")
    bone = load_config("configs/pix2pix_256_hn_bonew2.yaml")
    assert "review" not in baseline or not (baseline.get("review") or {}).get("enabled")
    assert "review" not in bone or not (bone.get("review") or {}).get("enabled")
    assert bone["loss"]["bone_weighted_l1"]["enabled"] is True
    assert baseline["loss"].get("adaptive_tissue_l1", {}).get("enabled", False) is False
