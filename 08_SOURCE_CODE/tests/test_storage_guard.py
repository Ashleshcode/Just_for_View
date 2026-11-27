"""Lightweight tests for storage guard (mocked disk; no large files; no deletes of research data)."""

from __future__ import annotations

from pathlib import Path

import pytest

from synthrad_sct.utils.storage_guard import (
    DiskStatus,
    Thresholds,
    build_dry_run_cleanup_manifest,
    classify_level,
    estimate_training_output_bytes,
    gated_launch,
    is_protected_relative,
    preflight_expensive_job,
    prune_epoch_checkpoints,
    resolve_project_root,
)


def test_classify_safe_warning_critical():
    thr = Thresholds(
        warning_free_gb=40, critical_free_gb=20, max_project_gb=80, safety_reserve_gb=15
    )
    level, _ = classify_level(free_gb=50, project_gb=40, projected_high_gb=1, thresholds=thr)
    assert level == "ok"
    level, reasons = classify_level(
        free_gb=30, project_gb=40, projected_high_gb=1, thresholds=thr
    )
    assert level == "warning"
    assert reasons
    level, reasons = classify_level(
        free_gb=10, project_gb=40, projected_high_gb=1, thresholds=thr
    )
    assert level == "critical"


def test_projected_growth_blocks_when_reserve_violated():
    thr = Thresholds(
        warning_free_gb=40, critical_free_gb=20, max_project_gb=200, safety_reserve_gb=15
    )
    level, reasons = classify_level(
        free_gb=25, project_gb=40, projected_high_gb=20, thresholds=thr
    )
    assert level == "critical"
    assert any("projected" in r for r in reasons)


def test_estimate_training_retention_vs_keep_all():
    retained = estimate_training_output_bytes(
        epochs=100, save_every=5, checkpoint_bytes=600_000_000, max_epoch_checkpoints=2
    )
    keep_all = estimate_training_output_bytes(
        epochs=100, save_every=5, checkpoint_bytes=600_000_000, max_epoch_checkpoints=-1
    )
    assert retained["estimate_high_bytes"] < keep_all["estimate_high_bytes"]


def test_preflight_blocks_when_disk_critical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Fake a project root with pyproject.toml
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    disk = DiskStatus(path=str(tmp_path), total_bytes=100 * 10**9, used_bytes=95 * 10**9, free_bytes=5 * 10**9)
    pf = preflight_expensive_job(
        root=tmp_path,
        cfg={"training": {"epochs": 100, "save_every": 5}},
        job="training",
        checkpoint_bytes=600_000_000,
        disk_override=disk,
        project_bytes_override=10 * 10**9,
    )
    assert not pf.ok
    assert pf.level in {"critical", "error"}

    called = {"n": 0}

    def launch():
        called["n"] += 1
        return "launched"

    with pytest.raises(RuntimeError, match="storage preflight blocked"):
        gated_launch(pf, launch)
    assert called["n"] == 0


def test_preflight_allows_mocked_launch_when_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    disk = DiskStatus(
        path=str(tmp_path),
        total_bytes=500 * 10**9,
        used_bytes=100 * 10**9,
        free_bytes=400 * 10**9,
    )
    pf = preflight_expensive_job(
        root=tmp_path,
        cfg={
            "training": {
                "epochs": 10,
                "save_every": 5,
                "checkpoint_retention": {"max_epoch_checkpoints": 2},
            },
            "storage": {
                "warning_free_gb": 40,
                "critical_free_gb": 20,
                "max_project_gb": 80,
                "safety_reserve_gb": 15,
            },
        },
        job="training",
        checkpoint_bytes=100_000_000,
        disk_override=disk,
        project_bytes_override=5 * 10**9,
    )
    assert pf.ok
    assert gated_launch(pf, lambda: "ok") == "ok"


def test_missing_disk_info_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")

    def boom(_path):
        raise OSError("disk unavailable")

    monkeypatch.setattr(
        "synthrad_sct.utils.storage_guard.disk_status_for",
        boom,
    )
    pf = preflight_expensive_job(root=tmp_path, cfg={}, job="training", checkpoint_bytes=1)
    assert not pf.ok
    assert pf.level == "error"


def test_protected_paths():
    assert is_protected_relative("outputs/runs/x/checkpoints/best_mae.pt")
    assert is_protected_relative("outputs/predictions/val_best_mae_epoch70/a/sct.mha")
    assert is_protected_relative("SynthRAD2025/foo.mha")
    assert is_protected_relative("src/synthrad_sct/utils/storage_guard.py")
    assert not is_protected_relative("outputs/runs/x/checkpoints/epoch_0001.pt")


def test_prune_epoch_checkpoints_never_deletes(tmp_path: Path):
    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    names = ("best_mae.pt", "latest.pt", "epoch_0001.pt", "epoch_0002.pt", "epoch_0003.pt")
    for name in names:
        (ckpt / name).write_bytes(b"keep")
    for max_keep in (0, 1, 2, -1):
        removed = prune_epoch_checkpoints(ckpt, max_keep=max_keep)
        assert removed == []
        for name in names:
            path = ckpt / name
            assert path.is_file()
            assert path.read_bytes() == b"keep"


def test_dry_run_manifest_no_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    run_ckpt = tmp_path / "outputs" / "runs" / "r1" / "checkpoints"
    run_ckpt.mkdir(parents=True)
    target = run_ckpt / "epoch_0001.pt"
    target.write_bytes(b"data")
    best = run_ckpt / "best_mae.pt"
    best.write_bytes(b"best")
    monkeypatch.chdir(tmp_path)
    man = build_dry_run_cleanup_manifest(tmp_path, hash_files=False)
    assert man["read_only"] is True
    assert man["auto_delete"] is False
    assert target.is_file() and best.is_file()
    # epoch candidate present; best should be marked protected if listed
    epoch_rows = [c for c in man["candidates"] if c["relative_path"].endswith("epoch_0001.pt")]
    assert epoch_rows
    assert epoch_rows[0]["protected"] is False
    assert epoch_rows[0]["executable_by_default"] is False


def test_resolve_project_root_contains_pyproject():
    root = resolve_project_root(Path(__file__).resolve())
    assert (root / "pyproject.toml").is_file()


def test_preflight_training_estimate_uses_keep_all_not_retention(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    disk = DiskStatus(
        path=str(tmp_path),
        total_bytes=500 * 10**9,
        used_bytes=100 * 10**9,
        free_bytes=400 * 10**9,
    )
    cfg = {
        "training": {
            "epochs": 100,
            "save_every": 5,
            "checkpoint_retention": {"max_epoch_checkpoints": 2},
        },
        "storage": {
            "warning_free_gb": 40,
            "critical_free_gb": 20,
            "max_project_gb": 80,
            "safety_reserve_gb": 15,
        },
    }
    ckpt_b = 100_000_000
    pf = preflight_expensive_job(
        root=tmp_path,
        cfg=cfg,
        job="training",
        checkpoint_bytes=ckpt_b,
        disk_override=disk,
        project_bytes_override=5 * 10**9,
    )
    assert pf.ok
    est = pf.details["estimate"]
    assert est["max_epoch_checkpoints"] == -1
    assert est["config_max_epoch_checkpoints"] == 2
    retained = estimate_training_output_bytes(
        epochs=100, save_every=5, checkpoint_bytes=ckpt_b, max_epoch_checkpoints=2
    )
    keep_all = estimate_training_output_bytes(
        epochs=100, save_every=5, checkpoint_bytes=ckpt_b, max_epoch_checkpoints=-1
    )
    assert est["estimate_high_bytes"] == keep_all["estimate_high_bytes"]
    assert est["estimate_high_bytes"] > retained["estimate_high_bytes"]


def test_trainer_save_does_not_delete_prior_epoch_checkpoints(tmp_path: Path):
    import torch
    from torch.utils.data import DataLoader, Dataset

    from synthrad_sct.models.registry import build_model
    from synthrad_sct.training.trainer import Pix2PixTrainer

    class _Tiny(Dataset):
        def __len__(self) -> int:
            return 1

        def __getitem__(self, i: int) -> dict:
            return {
                "mr": torch.zeros(1, 16, 16),
                "ct": torch.zeros(1, 16, 16),
                "mask": torch.ones(1, 16, 16),
                "patient_id": "syn",
                "slice_index": i,
            }

    device = torch.device("cpu")
    model = build_model(
        {
            "name": "pix2pix",
            "base_channels": 8,
            "num_downs": 4,
            "adversarial_training": False,
        }
    )
    cfg = {
        "project": {"name": "no_prune"},
        "optimizer": {"learning_rate": 1e-3, "beta1": 0.5, "beta2": 0.999},
        "scheduler": {"decay_start_epoch": 2, "total_epochs": 4},
        "training": {
            "epochs": 4,
            "batch_size": 1,
            "amp": False,
            "validate_every": 100,
            "save_every": 1,
            "adversarial_training": False,
            "checkpoint_retention": {"max_epoch_checkpoints": 2},
        },
        "loss": {
            "adversarial_weight": 0.0,
            "l1_weight": 100.0,
            "bone_weighted_l1": {"enabled": False},
            "adaptive_tissue_l1": {"enabled": False},
            "dense_bone_l1": {"enabled": False},
        },
        "preprocessing": {"ct_min_hu": -1024, "ct_max_hu": 3071},
        "performance": {"reuse_generator_forward": False},
        "validation": {"mode": "fast", "skip_ms_ssim": True, "save_sample_every": 100},
        "early_stopping": {"enabled": False},
        "review": {"enabled": False},
        "reproducibility": {"seed": 42},
    }
    run = tmp_path / "run"
    trainer = Pix2PixTrainer(
        model, DataLoader(_Tiny(), batch_size=1), None, cfg, run, device
    )
    ckpt = run / "checkpoints"
    prior = ckpt / "epoch_0001.pt"
    best = ckpt / "best_mae.pt"
    prior.write_bytes(b"prior-epoch")
    best.write_bytes(b"best-keep")
    trainer._save_all(2)
    assert prior.is_file() and prior.read_bytes() == b"prior-epoch"
    assert best.is_file() and best.read_bytes() == b"best-keep"
    assert (ckpt / "epoch_0002.pt").is_file()
    assert (ckpt / "latest.pt").is_file()


def test_bulk_inference_requires_n_patients(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    disk = DiskStatus(path=str(tmp_path), total_bytes=10**12, used_bytes=0, free_bytes=10**12)
    pf = preflight_expensive_job(
        root=tmp_path,
        job="bulk_inference",
        n_patients=0,
        disk_override=disk,
        project_bytes_override=1,
    )
    assert not pf.ok
