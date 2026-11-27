"""Unit tests for dense-bone auxiliary L1 (GT HU ≥ 500)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from synthrad_sct.config import load_config
from synthrad_sct.constants import CT_MAX_HU, CT_MIN_HU
from synthrad_sct.data.normalization import normalize_ct
from synthrad_sct.losses import dense_bone_l1_loss, generator_loss, hu_threshold_to_normalized
from synthrad_sct.training.trainer import Pix2PixTrainer


def _hu_tensor(hu: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(normalize_ct(hu.astype(np.float32), CT_MIN_HU, CT_MAX_HU))


def test_disabled_matches_baseline_objective():
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 4, 4)
    fake = torch.randn(2, 1, 8, 8)
    real = torch.randn(2, 1, 8, 8)
    mask = torch.ones_like(real)
    g_off, parts = generator_loss(
        logits,
        fake,
        real,
        1.0,
        100.0,
        patient_mask=mask,
        dense_bone_l1={"enabled": False},
    )
    g_ref, _ = generator_loss(logits, fake, real, 1.0, 100.0)
    assert torch.allclose(g_off, g_ref, atol=1e-6)
    assert torch.allclose(parts["l1"], F.l1_loss(fake, real), atol=1e-6)
    assert float(parts["dense_bone_l1_enabled"]) == 0.0


def test_lambda_zero_matches_baseline_global_l1():
    torch.manual_seed(1)
    logits = torch.randn(1, 1, 4, 4)
    hu = np.full((1, 1, 8, 8), 800.0, dtype=np.float32)
    real = _hu_tensor(hu)
    fake = real + 0.1
    mask = torch.ones_like(real)
    g, parts = generator_loss(
        logits,
        fake,
        real,
        1.0,
        100.0,
        patient_mask=mask,
        dense_bone_l1={
            "enabled": True,
            "dense_hu_threshold": 500.0,
            "lambda_dense": 0.0,
        },
    )
    g_ref, _ = generator_loss(logits, fake, real, 1.0, 100.0, patient_mask=mask)
    assert torch.allclose(g, g_ref, atol=1e-6)
    assert torch.allclose(parts["l1_global"], F.l1_loss(fake, real), atol=1e-6)
    assert float(parts["l1_dense_weighted"]) == 0.0


def test_dense_mask_uses_reference_hu_500_and_patient_mask():
    # Layout: soft 0, mid-bone 300, dense 800, dense outside mask 900
    hu = np.array([[[[0.0, 300.0], [800.0, 900.0]]]], dtype=np.float32)
    real = _hu_tensor(hu)
    fake = real.clone()
    mask = torch.tensor([[[[1.0, 1.0], [1.0, 0.0]]]])
    # Error only on the two right-column voxels
    fake[..., 0, 1] = fake[..., 0, 1] - 0.2  # 300 HU — below 500, not dense
    fake[..., 1, 0] = fake[..., 1, 0] - 0.3  # 800 HU — dense in mask
    fake[..., 1, 1] = fake[..., 1, 1] - 0.5  # 900 HU — dense HU but outside mask
    l_recon, stats = dense_bone_l1_loss(
        fake, real, mask, dense_hu_threshold=500.0, lambda_dense=0.05
    )
    assert float(stats["n_dense"]) == 1.0
    # L_dense must equal abs error on the single in-mask dense voxel
    assert torch.allclose(stats["l1_dense"], torch.tensor(0.3), atol=1e-5)
    assert torch.isfinite(l_recon)


def test_below_500_hu_does_not_enter_auxiliary():
    hu = np.full((1, 1, 4, 4), 400.0, dtype=np.float32)  # bone but < 500
    real = _hu_tensor(hu)
    fake = real + 0.25
    mask = torch.ones_like(real)
    _, stats = dense_bone_l1_loss(
        fake, real, mask, dense_hu_threshold=500.0, lambda_dense=0.05
    )
    assert float(stats["n_dense"]) == 0.0
    assert float(stats["l1_dense"]) == 0.0


def test_empty_dense_mask_zero_aux_finite_grads():
    fake = torch.randn(1, 1, 4, 4, requires_grad=True)
    real = torch.full((1, 1, 4, 4), hu_threshold_to_normalized(100.0))
    mask = torch.ones_like(real)
    l_recon, stats = dense_bone_l1_loss(
        fake, real, mask, dense_hu_threshold=500.0, lambda_dense=0.05
    )
    assert float(stats["n_dense"]) == 0.0
    assert float(stats["l1_dense"]) == 0.0
    assert torch.isfinite(l_recon)
    l_recon.backward()
    assert fake.grad is not None
    assert torch.isfinite(fake.grad).all()


def test_high_hu_errors_receive_extra_gradient():
    """Dense voxel gets extra grad ≈ λ / n_dense on top of the global 1/N term."""
    hu = np.array([[[[0.0, 0.0], [0.0, 1000.0]]]], dtype=np.float32)
    real = _hu_tensor(hu)
    mask = torch.ones_like(real)
    lam = 0.05

    fake = real.detach().clone()
    # Nonzero errors everywhere so L1 subgradient signs are unambiguous.
    fake[..., 0, 0] = fake[..., 0, 0] - 0.1  # soft
    fake[..., 1, 1] = fake[..., 1, 1] - 0.2  # dense
    fake = fake.requires_grad_(True)
    l_recon, stats = dense_bone_l1_loss(
        fake, real, mask, dense_hu_threshold=500.0, lambda_dense=lam
    )
    l_recon.backward()
    assert float(stats["n_dense"]) == 1.0
    n = float(fake.numel())
    expected_global = 1.0 / n
    expected_extra = lam / 1.0
    # fake < real ⇒ sign = -1
    g_dense = float(fake.grad[..., 1, 1])
    expected_dense = -expected_global - expected_extra
    assert abs(g_dense - expected_dense) < 1e-5
    g_soft = float(fake.grad[..., 0, 0])
    assert abs(g_soft - (-expected_global)) < 1e-5


def test_amp_half_inputs_finite():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for fp16 autocast smoke")
    device = torch.device("cuda")
    hu = np.full((2, 1, 16, 16), 200.0, dtype=np.float32)
    hu[:, :, 8:, :] = 1200.0
    real = _hu_tensor(hu).to(device)
    fake = (real + 0.05).to(device)
    mask = torch.ones_like(real)
    with torch.amp.autocast("cuda", enabled=True):
        l_recon, stats = dense_bone_l1_loss(
            fake.half(),
            real.half(),
            mask.half(),
            dense_hu_threshold=500.0,
            lambda_dense=0.05,
        )
    assert torch.isfinite(l_recon.float())
    assert torch.isfinite(stats["l1_dense"].float())
    assert float(stats["n_dense"]) > 0


def test_logging_keys_present():
    hu = np.full((1, 1, 4, 4), 900.0, dtype=np.float32)
    real = _hu_tensor(hu)
    fake = real + 0.1
    mask = torch.ones_like(real)
    logits = torch.zeros(1, 1, 2, 2)
    _, parts = generator_loss(
        logits,
        fake,
        real,
        1.0,
        100.0,
        patient_mask=mask,
        dense_bone_l1={"enabled": True, "lambda_dense": 0.05, "dense_hu_threshold": 500.0},
    )
    for key in (
        "l1_global",
        "l1_dense",
        "l1_dense_weighted",
        "n_dense",
        "n_pixels",
        "dense_fraction",
        "lambda_dense",
        "l1_dense_to_global_ratio",
    ):
        assert key in parts
        assert torch.isfinite(parts[key])
    assert abs(float(parts["lambda_dense"]) - 0.05) < 1e-6
    assert abs(float(parts["dense_fraction"]) - 1.0) < 1e-6
    assert abs(float(parts["l1_dense_weighted"]) - 0.05 * float(parts["l1_dense"])) < 1e-6


def test_mutual_exclusion_dense_and_bone_weighted():
    logits = torch.randn(1, 1, 2, 2)
    fake = torch.randn(1, 1, 4, 4)
    real = torch.randn(1, 1, 4, 4)
    with pytest.raises(ValueError, match="At most one"):
        generator_loss(
            logits,
            fake,
            real,
            1.0,
            100.0,
            patient_mask=torch.ones_like(real),
            bone_weighted_l1={"enabled": True},
            dense_bone_l1={"enabled": True, "lambda_dense": 0.05},
        )


def test_mutual_exclusion_dense_and_adaptive():
    logits = torch.randn(1, 1, 2, 2)
    fake = torch.randn(1, 1, 4, 4)
    real = torch.randn(1, 1, 4, 4)
    with pytest.raises(ValueError, match="At most one"):
        generator_loss(
            logits,
            fake,
            real,
            1.0,
            100.0,
            patient_mask=torch.ones_like(real),
            adaptive_tissue_l1={"enabled": True},
            dense_bone_l1={"enabled": True, "lambda_dense": 0.05},
        )


def test_trainer_init_rejects_dense_plus_bone_weighted(tmp_path, monkeypatch):
    """Trainer mirrors generator_loss mutual-exclusion before the run starts."""
    cfg = load_config("configs/pix2pix_256_hn_dense_bone_aux.yaml")
    cfg = dict(cfg)
    cfg["loss"] = dict(cfg["loss"])
    cfg["loss"]["bone_weighted_l1"] = {
        "enabled": True,
        "bone_hu_threshold": 200.0,
        "bone_weight": 2.0,
        "base_weight": 1.0,
        "normalize_weights": True,
    }
    cfg["training"] = dict(cfg["training"])
    cfg["training"]["amp"] = False

    class _Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, *args, **kwargs):
            return args[0] if args else self.p

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.generator = _Dummy()
            self.discriminator = _Dummy()

    monkeypatch.setattr(
        "synthrad_sct.training.trainer.SummaryWriter",
        lambda *a, **k: type(
            "W", (), {"add_scalar": lambda *x, **y: None, "close": lambda *x: None}
        )(),
    )
    with pytest.raises(ValueError, match="At most one"):
        Pix2PixTrainer(
            _M(),
            train_loader=[],
            val_loader=None,
            cfg=cfg,
            run_dir=tmp_path / "run",
            device=torch.device("cpu"),
        )


def test_config_dense_aux_resolved():
    baseline = load_config("configs/pix2pix_256.yaml")
    cfg = load_config("configs/pix2pix_256_hn_dense_bone_aux.yaml")
    assert baseline["loss"].get("dense_bone_l1", {}).get("enabled") is False
    assert cfg["loss"]["dense_bone_l1"]["enabled"] is True
    assert cfg["loss"]["dense_bone_l1"]["lambda_dense"] == 0.05
    assert cfg["loss"]["dense_bone_l1"]["dense_hu_threshold"] == 500.0
    assert cfg["loss"]["bone_weighted_l1"]["enabled"] is False
    assert cfg["loss"]["adaptive_tissue_l1"]["enabled"] is False
    assert cfg["validation"]["mode"] == "full"
    assert cfg["validation"]["skip_ms_ssim"] is False
    assert cfg["early_stopping"]["enabled"] is True
    assert cfg["training"]["validate_every"] == 2
    assert cfg["project"]["name"] == "pix2pix_256_hn_dense_bone_aux"


def test_config_dense_aux_l015_resolved_matches_baseline_schedule():
    """Revised λ=0.015 candidate: loss on, schedule matches baseline (not λ=0.05 ES)."""
    baseline = load_config("configs/pix2pix_256.yaml")
    cfg = load_config("configs/pix2pix_256_hn_dense_bone_aux_l015.yaml")
    assert cfg["project"]["name"] == "pix2pix_256_hn_dense_aux_l015"
    assert cfg["loss"]["dense_bone_l1"]["enabled"] is True
    assert cfg["loss"]["dense_bone_l1"]["lambda_dense"] == 0.015
    assert cfg["loss"]["dense_bone_l1"]["dense_hu_threshold"] == 500.0
    assert cfg["loss"]["bone_weighted_l1"]["enabled"] is False
    assert cfg["loss"]["adaptive_tissue_l1"]["enabled"] is False
    assert cfg["loss"]["adversarial_weight"] == baseline["loss"]["adversarial_weight"]
    assert cfg["loss"]["l1_weight"] == baseline["loss"]["l1_weight"]
    assert cfg["training"]["epochs"] == baseline["training"]["epochs"] == 100
    assert cfg["training"]["batch_size"] == baseline["training"]["batch_size"]
    assert cfg["training"]["validate_every"] == baseline["training"]["validate_every"] == 1
    assert cfg["training"]["save_every"] == baseline["training"]["save_every"]
    assert cfg["training"]["amp"] is True
    assert cfg["early_stopping"]["enabled"] is False
    assert cfg["model"] == baseline["model"]
    assert cfg["split"]["output"] == baseline["split"]["output"]
    assert cfg["reproducibility"]["seed"] == 42
    assert cfg["licensing"]["allowed_centers"] == ["A", "C"]
    assert "D" in cfg["licensing"]["excluded_centers"]
    assert str(cfg["dataset"]["anatomy"]).upper() == "HN"
    thr = hu_threshold_to_normalized(500.0, CT_MIN_HU, CT_MAX_HU)
    assert abs(thr - ((500.0 - CT_MIN_HU) / (CT_MAX_HU - CT_MIN_HU) * 2.0 - 1.0)) < 1e-9


def test_dense_denominator_is_n_dense_not_full_tensor():
    """L_dense averages over selected dense voxels only (not N_global)."""
    hu = np.full((1, 1, 4, 4), 0.0, dtype=np.float32)
    hu[0, 0, 0, 0] = 800.0
    hu[0, 0, 0, 1] = 900.0
    real = _hu_tensor(hu)
    fake = real.clone()
    fake[..., 0, 0] = fake[..., 0, 0] - 0.2
    fake[..., 0, 1] = fake[..., 0, 1] - 0.4
    mask = torch.ones_like(real)
    _, stats = dense_bone_l1_loss(
        fake, real, mask, dense_hu_threshold=500.0, lambda_dense=0.015
    )
    assert float(stats["n_dense"]) == 2.0
    assert float(stats["n_pixels"]) == 16.0
    # Mean of {0.2, 0.4} = 0.3 — not diluted by the 14 non-dense voxels.
    assert abs(float(stats["l1_dense"]) - 0.3) < 1e-5
    assert abs(float(stats["l1_dense_weighted"]) - 0.015 * 0.3) < 1e-6


def test_shape_mismatch_raises():
    fake = torch.zeros(1, 1, 4, 4)
    real = torch.zeros(1, 1, 8, 8)
    with pytest.raises(ValueError, match="Shape mismatch"):
        dense_bone_l1_loss(fake, real, None, lambda_dense=0.015)
    real = torch.zeros(1, 1, 4, 4)
    mask = torch.zeros(1, 1, 2, 2)
    with pytest.raises(ValueError, match="Mask shape"):
        dense_bone_l1_loss(fake, real, mask, lambda_dense=0.015)


def test_hu_threshold_500_matches_normalization_affine():
    """Reference CT threshold uses the same [-1024,3071]→[-1,1] affine as training."""
    thr = hu_threshold_to_normalized(500.0, CT_MIN_HU, CT_MAX_HU)
    just_below = _hu_tensor(np.array([[[[499.0]]]], dtype=np.float32))
    just_above = _hu_tensor(np.array([[[[500.0]]]], dtype=np.float32))
    assert float(just_below) < thr <= float(just_above)
    mask = torch.ones(1, 1, 1, 1)
    _, s_lo = dense_bone_l1_loss(
        just_below + 0.1, just_below, mask, dense_hu_threshold=500.0, lambda_dense=0.015
    )
    _, s_hi = dense_bone_l1_loss(
        just_above + 0.1, just_above, mask, dense_hu_threshold=500.0, lambda_dense=0.015
    )
    assert float(s_lo["n_dense"]) == 0.0
    assert float(s_hi["n_dense"]) == 1.0
