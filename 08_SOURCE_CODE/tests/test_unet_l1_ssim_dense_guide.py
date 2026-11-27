"""CPU-only tests for isolated V1 + dense-bone guidance (Option A1) config/loss.

Does not launch training, inference, evaluation, or load real patient volumes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from synthrad_sct.config import load_config
from synthrad_sct.constants import CT_MAX_HU, CT_MIN_HU
from synthrad_sct.data.normalization import normalize_ct
from synthrad_sct.inference.volume_inference import build_mri_network_input
from synthrad_sct.losses import dense_bone_l1_loss, generator_loss, hu_threshold_to_normalized
from synthrad_sct.models.registry import build_model
from synthrad_sct.training.checkpoint import (
    CheckpointChannelMismatchError,
    assert_checkpoint_input_channels_compatible,
    save_checkpoint,
)
from synthrad_sct.training.trainer import Pix2PixTrainer

DENSE_GUIDE_CFG = "configs/unet_l1_ssim_dense_guide_hn_seed42.yaml"
V1_CFG = "configs/unet_l1_ssim_256_hn_seed42.yaml"


def _hu_tensor(hu: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(normalize_ct(hu.astype(np.float32), CT_MIN_HU, CT_MAX_HU))


def test_dense_guide_config_resolves_isolated_from_v1():
    v1 = load_config(V1_CFG)
    cfg = load_config(DENSE_GUIDE_CFG)
    assert v1["loss"]["dense_bone_l1"]["enabled"] is False
    assert cfg["loss"]["dense_bone_l1"]["enabled"] is True
    assert cfg["loss"]["dense_bone_l1"]["lambda_dense"] == 0.015
    assert cfg["loss"]["dense_bone_l1"]["dense_hu_threshold"] == 500.0
    assert cfg["loss"]["l1_weight"] == 100.0
    assert cfg["loss"]["ssim_weight"] == 50.0
    assert cfg["loss"]["ssim_data_range"] == 2.0
    assert cfg["loss"]["adversarial_weight"] == 0.0
    assert cfg["training"]["adversarial_training"] is False
    assert cfg["loss"]["bone_weighted_l1"]["enabled"] is False
    assert cfg["loss"]["adaptive_tissue_l1"]["enabled"] is False
    assert int(cfg["model"].get("input_channels", 1)) == 1
    assert int(cfg["model"].get("output_channels", 1)) == 1
    assert int(cfg.get("dataset", {}).get("mri_neighbour_radius", 0)) == 0
    assert cfg["licensing"]["allowed_centers"] == ["A", "C"]
    assert "D" in cfg["licensing"]["excluded_centers"]
    assert str(cfg["dataset"]["anatomy"]).upper() == "HN"
    assert cfg["reproducibility"]["seed"] == 42
    assert cfg["split"]["output"] == v1["split"]["output"]
    assert cfg["project"]["name"] == "unet_l1_ssim_dense_guide_hn_seed42"
    # Frozen V1 project name must remain unchanged when loading V1 config alone.
    assert v1["project"]["name"] == "unet_l1_ssim_256_hn_seed42"


def test_v1_without_dense_matches_l1_ssim_only():
    """Backward compatibility: V1 path (dense off) is pure 100*L1 + 50*(1-SSIM)."""
    torch.manual_seed(0)
    fake = torch.randn(2, 1, 16, 16)
    real = torch.randn(2, 1, 16, 16)
    mask = torch.ones_like(real)
    total, parts = generator_loss(
        None,
        fake,
        real,
        adversarial_weight=0.0,
        l1_weight=100.0,
        patient_mask=mask,
        dense_bone_l1={"enabled": False},
        adversarial_training=False,
        ssim_weight=50.0,
        ssim_data_range=2.0,
    )
    l1 = F.l1_loss(fake, real)
    from synthrad_sct.losses.pix2pix_losses import ssim_reconstruction_loss

    ssim_raw = ssim_reconstruction_loss(fake, real, data_range=2.0)
    expected = 100.0 * l1 + 50.0 * ssim_raw
    assert torch.allclose(total, expected, atol=1e-5)
    assert float(parts["dense_bone_l1_enabled"]) == 0.0
    assert float(parts["adversarial_training"]) == 0.0


def test_v1_plus_dense_total_composition_and_scale():
    """L_total = 100*(L_global + λ*L_dense) + 50*(1-SSIM) with nested λ=0.015."""
    torch.manual_seed(1)
    hu = np.full((2, 1, 8, 8), 0.0, dtype=np.float32)
    hu[:, :, 4:, :] = 900.0  # half dense
    real = _hu_tensor(hu)
    fake = real + 0.1
    mask = torch.ones_like(real)
    lam = 0.015
    total, parts = generator_loss(
        None,
        fake,
        real,
        adversarial_weight=0.0,
        l1_weight=100.0,
        patient_mask=mask,
        dense_bone_l1={
            "enabled": True,
            "dense_hu_threshold": 500.0,
            "lambda_dense": lam,
        },
        adversarial_training=False,
        ssim_weight=50.0,
        ssim_data_range=2.0,
    )
    l_recon, dense_stats = dense_bone_l1_loss(
        fake, real, mask, dense_hu_threshold=500.0, lambda_dense=lam
    )
    from synthrad_sct.losses.pix2pix_losses import ssim_reconstruction_loss

    ssim_raw = ssim_reconstruction_loss(fake, real, data_range=2.0)
    expected = 100.0 * l_recon + 50.0 * ssim_raw
    assert torch.allclose(total, expected, atol=1e-5)
    assert torch.allclose(parts["l1_global"], dense_stats["l1_global"], atol=1e-6)
    assert torch.allclose(parts["l1_dense"], dense_stats["l1_dense"], atol=1e-6)
    # Nested scale: effective outer coefficient on L_dense is l1_weight * λ = 1.5
    assert abs(float(parts["l1_dense_weighted"]) - lam * float(parts["l1_dense"])) < 1e-6
    assert float(parts["n_dense"]) == 2 * 1 * 4 * 8
    assert float(parts["dense_bone_l1_enabled"]) == 1.0


def test_dense_threshold_below_at_above_500_and_mask_intersection():
    thr = hu_threshold_to_normalized(500.0, CT_MIN_HU, CT_MAX_HU)
    just_below = _hu_tensor(np.array([[[[499.0]]]], dtype=np.float32))
    at_thr = _hu_tensor(np.array([[[[500.0]]]], dtype=np.float32))
    above = _hu_tensor(np.array([[[[501.0]]]], dtype=np.float32))
    assert float(just_below) < thr <= float(at_thr) <= float(above)

    # Four voxels: below, at, above-in-mask, above-outside-mask
    hu = np.array([[[[400.0, 500.0], [800.0, 1200.0]]]], dtype=np.float32)
    real = _hu_tensor(hu)
    fake = real + 0.2
    mask = torch.tensor([[[[1.0, 1.0], [1.0, 0.0]]]])
    _, stats = dense_bone_l1_loss(
        fake, real, mask, dense_hu_threshold=500.0, lambda_dense=0.015
    )
    # Dense in-mask: (0,1)=500 and (1,0)=800 → 2 voxels; (1,1) excluded by mask
    assert float(stats["n_dense"]) == 2.0


def test_empty_dense_mask_finite_grads_under_v1_objective():
    # Spatial size must be large enough for torchmetrics SSIM window.
    fake = torch.randn(1, 1, 16, 16, requires_grad=True)
    real = torch.full((1, 1, 16, 16), hu_threshold_to_normalized(100.0))
    mask = torch.ones_like(real)
    total, parts = generator_loss(
        None,
        fake,
        real,
        0.0,
        100.0,
        patient_mask=mask,
        dense_bone_l1={"enabled": True, "lambda_dense": 0.015, "dense_hu_threshold": 500.0},
        adversarial_training=False,
        ssim_weight=50.0,
    )
    assert float(parts["n_dense"]) == 0.0
    assert float(parts["l1_dense"]) == 0.0
    assert torch.isfinite(total)
    total.backward()
    assert fake.grad is not None
    assert torch.isfinite(fake.grad).all()


def test_deterministic_dense_guide_loss():
    torch.manual_seed(42)
    fake = torch.randn(1, 1, 8, 8)
    real = torch.randn(1, 1, 8, 8)
    # Force some dense voxels via HU map
    hu = np.full((1, 1, 8, 8), 0.0, dtype=np.float32)
    hu[..., :2, :2] = 1000.0
    real = _hu_tensor(hu)
    fake = real + 0.05
    mask = torch.ones_like(real)
    kwargs = dict(
        fake_logits=None,
        fake_ct=fake,
        real_ct=real,
        adversarial_weight=0.0,
        l1_weight=100.0,
        patient_mask=mask,
        dense_bone_l1={"enabled": True, "lambda_dense": 0.015, "dense_hu_threshold": 500.0},
        adversarial_training=False,
        ssim_weight=50.0,
        ssim_data_range=2.0,
    )
    t1, _ = generator_loss(**kwargs)
    t2, _ = generator_loss(**kwargs)
    assert torch.equal(t1, t2)


def test_model_contract_mri_only_single_channel_io():
    cfg = load_config(DENSE_GUIDE_CFG)
    model = build_model(cfg["model"])
    assert model.discriminator is None or cfg["training"]["adversarial_training"] is False
    # build_model with adversarial_training from config — V1-style may still build D object;
    # training.adversarial_training false is what matters. Check generator channels.
    assert int(model.generator.in_channels) == 1
    assert int(model.generator.out_channels) == 1
    # MRI-only stack builder (no CT argument)
    mr = np.zeros((5, 8, 8), dtype=np.float32)
    mr[2] = 1.0
    stacked = build_mri_network_input(mr, 2, [0, 1, 2, 3, 4], in_channels=1, image_size=(8, 8))
    assert stacked.ndim == 2  # single-channel plane (H, W), not a CT-augmented stack
    assert stacked.shape == (8, 8)


def test_checkpoint_warm_start_generator_only_fresh_epoch(tmp_path, monkeypatch):
    """Synthetic V1-shaped checkpoint: weights load; start_epoch stays 0."""
    cfg = load_config(DENSE_GUIDE_CFG)
    cfg = dict(cfg)
    cfg["training"] = dict(cfg["training"])
    cfg["training"]["amp"] = False

    model = build_model(cfg["model"])
    # Force discriminator None path consistent with adversarial_training false
    from synthrad_sct.config import model_config_with_adversarial

    model = build_model(model_config_with_adversarial(cfg))
    assert getattr(model, "adversarial_training", True) is False
    assert model.discriminator is None

    # Perturb generator so we can detect a reload from a different state
    with torch.no_grad():
        for p in model.generator.parameters():
            p.add_(0.1)
            break
    # Save a checkpoint from a fresh twin
    donor = build_model(model_config_with_adversarial(cfg))
    ckpt_path = tmp_path / "fake_v1_best_mae.pt"
    optim = torch.optim.Adam(donor.generator.parameters(), lr=1e-4)
    save_checkpoint(
        ckpt_path,
        model=donor,
        optim_g=optim,
        optim_d=None,
        epoch=72,
        config=cfg,
        best_scores={"mae_hu": 117.0},
    )

    monkeypatch.setattr(
        "synthrad_sct.training.trainer.SummaryWriter",
        lambda *a, **k: type(
            "W", (), {"add_scalar": lambda *x, **y: None, "close": lambda *x: None}
        )(),
    )
    trainer = Pix2PixTrainer(
        model,
        train_loader=[],
        val_loader=None,
        cfg=cfg,
        run_dir=tmp_path / "run",
        device=torch.device("cpu"),
    )
    assert trainer.start_epoch == 0
    before = next(trainer.model.generator.parameters()).detach().clone()
    trainer.load_generator_weights_only(ckpt_path)
    after = next(trainer.model.generator.parameters()).detach().clone()
    assert trainer.start_epoch == 0
    assert not torch.allclose(before, after)


def test_channel_mismatch_rejected_for_3ch_checkpoint_on_1ch_model():
    cfg = load_config(DENSE_GUIDE_CFG)
    from synthrad_sct.config import model_config_with_adversarial

    model = build_model(model_config_with_adversarial(cfg))
    fake_state = {
        "config": {"model": {"input_channels": 3}},
        "generator": {},
    }
    with pytest.raises(CheckpointChannelMismatchError):
        assert_checkpoint_input_channels_compatible(model, fake_state)


def test_v1_checkpoint_header_compatible_if_present():
    """Optional static check of real V1 best_mae.pt header (skip if missing)."""
    ckpt = Path(
        "outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42/checkpoints/best_mae.pt"
    )
    if not ckpt.is_file():
        pytest.skip("frozen V1 checkpoint not on disk")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = load_config(DENSE_GUIDE_CFG)
    from synthrad_sct.config import model_config_with_adversarial

    model = build_model(model_config_with_adversarial(cfg))
    assert_checkpoint_input_channels_compatible(model, state)
    w = state["generator"]["encoder.0.net.0.weight"]
    assert tuple(w.shape[0:2]) == (64, 1)  # out_ch, in_ch
    assert int(model.generator.in_channels) == 1
    assert int(model.generator.out_channels) == 1
    # Do not call model forward / inference — structural check only.


def test_actual_v1_best_mae_strict_load_into_a1_cpu(tmp_path, monkeypatch):
    """CPU-only: real V1 best_mae.pt loads strictly into A1; warm-start keeps epoch 0.

    No forward pass, no CUDA, no run artifacts outside tmp_path, no checkpoint rewrite.
    """
    import hashlib
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ckpt = Path(
        "outputs/runs/20261017_133339_unet_l1_ssim_256_hn_seed42_seed42/checkpoints/best_mae.pt"
    )
    if not ckpt.is_file():
        pytest.skip("frozen V1 checkpoint not on disk")

    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    sha_before = _sha256(ckpt)
    cfg = load_config(DENSE_GUIDE_CFG)
    cfg = dict(cfg)
    cfg["training"] = dict(cfg["training"])
    cfg["training"]["amp"] = False
    from synthrad_sct.config import model_config_with_adversarial

    model = build_model(model_config_with_adversarial(cfg))
    assert model.discriminator is None
    assert int(model.generator.in_channels) == 1
    assert int(model.generator.out_channels) == 1

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert "generator" in state
    gen_sd = state["generator"]
    assert isinstance(gen_sd, dict) and len(gen_sd) > 0

    # Strict load: missing/unexpected keys would raise.
    incompatible = model.generator.load_state_dict(gen_sd, strict=True)
    assert list(incompatible.missing_keys) == []
    assert list(incompatible.unexpected_keys) == []

    # Every checkpoint tensor must match the model exactly (no silent skips).
    model_sd = model.generator.state_dict()
    assert set(model_sd.keys()) == set(gen_sd.keys())
    for key in gen_sd:
        assert torch.equal(model_sd[key].cpu(), gen_sd[key].cpu()), key

    monkeypatch.setattr(
        "synthrad_sct.training.trainer.SummaryWriter",
        lambda *a, **k: type(
            "W", (), {"add_scalar": lambda *x, **y: None, "close": lambda *x: None}
        )(),
    )
    # Fresh model for trainer path (re-random then warm-start)
    model2 = build_model(model_config_with_adversarial(cfg))
    trainer = Pix2PixTrainer(
        model2,
        train_loader=[],
        val_loader=None,
        cfg=cfg,
        run_dir=tmp_path / "warm_start_probe",
        device=torch.device("cpu"),
    )
    opt_id_before = id(trainer.optim_g.state_dict())
    lr_before = float(trainer.optim_g.param_groups[0]["lr"])
    sched_state_before = trainer.sched_g.state_dict() if trainer.sched_g is not None else None
    assert trainer.start_epoch == 0

    returned = trainer.load_generator_weights_only(ckpt)
    assert "optim_g" in returned  # present on disk…
    # …but not applied: start_epoch and optim identity/LR unchanged from construction.
    assert trainer.start_epoch == 0
    assert float(trainer.optim_g.param_groups[0]["lr"]) == lr_before
    if sched_state_before is not None:
        assert trainer.sched_g.state_dict() == sched_state_before
    # Loaded weights match V1 generator
    for key, tensor in gen_sd.items():
        assert torch.equal(trainer.model.generator.state_dict()[key].cpu(), tensor.cpu()), key

    sha_after = _sha256(ckpt)
    assert sha_before == sha_after
    # No forward / inference — structural load only.
    _ = opt_id_before  # silence lint; identity of state_dict() object is not stable
