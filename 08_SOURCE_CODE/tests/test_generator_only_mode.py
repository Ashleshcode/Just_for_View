"""Generator-only vs adversarial training mode (CPU, synthetic tensors only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from synthrad_sct.config import (
    load_config,
    model_config_with_adversarial,
    resolve_adversarial_training,
)
from synthrad_sct.losses.pix2pix_losses import generator_loss
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import load_checkpoint, save_checkpoint
from synthrad_sct.training.trainer import Pix2PixTrainer


class _TinyPaired(Dataset):
    def __init__(self, n: int = 2, size: int = 32):
        self.n = n
        self.size = size

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict[str, Any]:
        g = torch.Generator().manual_seed(i + 7)
        mr = torch.randn(1, self.size, self.size, generator=g)
        ct = torch.randn(1, self.size, self.size, generator=g)
        mask = torch.ones(1, self.size, self.size)
        return {"mr": mr, "ct": ct, "mask": mask, "patient_id": "syn", "slice_index": i}


def _loader(n: int = 2, size: int = 32, bs: int = 2) -> DataLoader:
    return DataLoader(_TinyPaired(n=n, size=size), batch_size=bs, shuffle=False)


def _cfg(*, adversarial_training: bool | None = None, **overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "project": {"name": "generator_only_unit"},
        "optimizer": {"learning_rate": 1e-3, "beta1": 0.5, "beta2": 0.999},
        "scheduler": {"decay_start_epoch": 2, "total_epochs": 4},
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "amp": False,
            "validate_every": 100,
            "save_every": 100,
            "max_batches_per_epoch": 1,
        },
        "loss": {
            "adversarial_weight": 1.0,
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
    if adversarial_training is not None:
        cfg["training"]["adversarial_training"] = adversarial_training
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


def test_resolve_adversarial_training_default_true():
    assert resolve_adversarial_training({}) is True
    assert resolve_adversarial_training({"training": {}}) is True
    assert resolve_adversarial_training({"training": {"epochs": 10}}) is True


def test_resolve_adversarial_training_explicit():
    assert resolve_adversarial_training({"training": {"adversarial_training": True}}) is True
    assert resolve_adversarial_training({"training": {"adversarial_training": False}}) is False


@pytest.mark.parametrize("bad", [0, 1, "false", "true", None, 0.0])
def test_resolve_adversarial_training_rejects_non_bool(bad):
    with pytest.raises(ValueError, match="adversarial_training must be a boolean"):
        resolve_adversarial_training({"training": {"adversarial_training": bad}})


def test_frozen_v1_config_is_generator_only():
    """Frozen V1 YAML is the verified generator-only reference (not the 2026-10-14 draft dump)."""
    path = Path("configs/unet_l1_ssim_256_hn_seed42.yaml")
    assert path.is_file()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["training"]["adversarial_training"] is False
    assert raw["loss"]["adversarial_weight"] == 0.0
    assert raw["loss"]["l1_weight"] == 100.0
    assert raw["loss"]["bone_weighted_l1"]["enabled"] is False
    assert raw["loss"]["adaptive_tissue_l1"]["enabled"] is False
    assert raw["loss"]["dense_bone_l1"]["enabled"] is False
    cfg = load_config(path)
    assert resolve_adversarial_training(cfg) is False


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def test_build_model_generator_only_skips_discriminator():
    m = build_model(
        {
            "name": "pix2pix",
            "base_channels": 8,
            "num_downs": 4,
            "adversarial_training": False,
        }
    )
    assert m.discriminator is None
    assert m.adversarial_training is False
    x = torch.randn(1, 1, 32, 32)
    y = m(x)
    assert y.shape == x.shape


def test_build_model_default_keeps_discriminator():
    m = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    assert m.discriminator is not None
    assert m.adversarial_training is True


def test_model_config_with_adversarial_injects_flag():
    cfg = {"model": {"name": "pix2pix"}, "training": {"adversarial_training": False}}
    mc = model_config_with_adversarial(cfg)
    assert mc["adversarial_training"] is False


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def test_generator_loss_l1_only_when_adversarial_disabled():
    fake = torch.randn(2, 1, 16, 16, requires_grad=True)
    real = torch.randn(2, 1, 16, 16)
    total, parts = generator_loss(
        None,
        fake,
        real,
        adversarial_weight=99.0,
        l1_weight=100.0,
        adversarial_training=False,
    )
    expected = 100.0 * torch.nn.functional.l1_loss(fake, real)
    assert torch.allclose(total, expected)
    assert float(parts["gan"]) == 0.0
    assert float(parts["adversarial_training"]) == 0.0
    total.backward()
    assert fake.grad is not None and fake.grad.abs().sum() > 0


def test_generator_loss_requires_logits_when_adversarial():
    fake = torch.randn(1, 1, 8, 8)
    real = torch.randn(1, 1, 8, 8)
    with pytest.raises(ValueError, match="fake_logits"):
        generator_loss(None, fake, real, adversarial_training=True)


# ---------------------------------------------------------------------------
# Trainer: generator-only
# ---------------------------------------------------------------------------


def test_generator_only_trainer_updates_g_not_d(tmp_path: Path):
    device = torch.device("cpu")
    model = build_model(
        {
            "name": "pix2pix",
            "base_channels": 8,
            "num_downs": 4,
            "adversarial_training": False,
        }
    )
    assert model.discriminator is None
    cfg = _cfg(adversarial_training=False)
    loader = _loader()
    trainer = Pix2PixTrainer(model, loader, None, cfg, tmp_path / "run_g", device)

    assert trainer.optim_d is None
    assert trainer.sched_d is None
    assert trainer.adversarial_training is False

    g_before = {n: p.detach().clone() for n, p in model.generator.named_parameters()}
    # Spy: discriminator must never be invoked in this mode.
    spy = MagicMock(name="discriminator_should_not_be_called")
    model.discriminator = spy

    averages = trainer._train_epoch(0)

    assert spy.call_count == 0
    model.discriminator = None
    assert averages["adversarial_training"] == 0.0
    assert averages["g_gan"] == 0.0
    assert averages["g_l1"] > 0.0
    # Unused D loss is logged as NaN (not a real discriminator step).
    assert averages["d"] != averages["d"]

    g_changed = any(
        not torch.equal(g_before[n], p.detach())
        for n, p in model.generator.named_parameters()
    )
    assert g_changed, "generator parameters must update"


def test_generator_only_checkpoint_loads_for_inference(tmp_path: Path):
    device = torch.device("cpu")
    model = build_model(
        {
            "name": "pix2pix",
            "base_channels": 8,
            "num_downs": 4,
            "adversarial_training": False,
        }
    )
    cfg = _cfg(adversarial_training=False)
    loader = _loader()
    trainer = Pix2PixTrainer(model, loader, None, cfg, tmp_path / "run_ckpt", device)
    trainer._train_epoch(0)
    ckpt = tmp_path / "run_ckpt" / "checkpoints" / "g_only.pt"
    trainer._save_all(0, tag="g_only")
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert saved["discriminator"] is None
    assert saved["optim_d"] is None
    assert saved["adversarial_training"] is False
    assert "generator" in saved

    # Inference path: generator-only model + synthetic input.
    model2 = build_model(
        {
            "name": "pix2pix",
            "base_channels": 8,
            "num_downs": 4,
            "adversarial_training": False,
        }
    )
    load_checkpoint(ckpt, model2, device=device)
    model2.eval()
    x = torch.randn(1, 1, 32, 32)
    with torch.no_grad():
        y = model2(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    # Also loadable into a full Pix2Pix shell (G weights only; D unused at infer).
    model3 = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    load_checkpoint(ckpt, model3, device=device)
    model3.eval()
    with torch.no_grad():
        y3 = model3.generator(x)
    assert torch.allclose(y, y3)


# ---------------------------------------------------------------------------
# Trainer: adversarial (historical behavior)
# ---------------------------------------------------------------------------


def test_adversarial_mode_still_steps_discriminator(tmp_path: Path):
    device = torch.device("cpu")
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    cfg = _cfg()  # omit adversarial_training → default True
    assert "adversarial_training" not in cfg["training"]
    loader = _loader()
    trainer = Pix2PixTrainer(model, loader, None, cfg, tmp_path / "run_adv", device)

    assert trainer.adversarial_training is True
    assert trainer.optim_d is not None
    assert trainer.sched_d is not None

    d_before = {n: p.detach().clone() for n, p in model.discriminator.named_parameters()}
    g_before = {n: p.detach().clone() for n, p in model.generator.named_parameters()}
    averages = trainer._train_epoch(0)

    assert averages["adversarial_training"] == 1.0
    assert averages["d"] == averages["d"]  # finite
    assert averages["g_gan"] > 0.0 or averages["g_gan"] >= 0.0

    d_changed = any(
        not torch.equal(d_before[n], p.detach())
        for n, p in model.discriminator.named_parameters()
    )
    g_changed = any(
        not torch.equal(g_before[n], p.detach())
        for n, p in model.generator.named_parameters()
    )
    assert d_changed, "discriminator must update in adversarial mode"
    assert g_changed, "generator must update in adversarial mode"


def test_adversarial_checkpoint_still_stores_discriminator(tmp_path: Path):
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=1e-4)
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=1e-4)
    path = tmp_path / "full.pt"
    save_checkpoint(
        path,
        model=model,
        optim_g=opt_g,
        optim_d=opt_d,
        epoch=1,
        config={"training": {}},
    )
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["discriminator"] is not None
    assert state["optim_d"] is not None
    assert state["adversarial_training"] is True


def test_trainer_rejects_mismatched_model_and_config(tmp_path: Path):
    device = torch.device("cpu")
    # Model has D, config says generator-only.
    model = build_model({"name": "pix2pix", "base_channels": 8, "num_downs": 4})
    cfg = _cfg(adversarial_training=False)
    with pytest.raises(ValueError, match="inconsistent"):
        Pix2PixTrainer(model, _loader(), None, cfg, tmp_path / "bad", device)
