"""CPU-only synthetic acceptance suite for Option B G0–G6.

No patient arrays, checkpoints, CUDA, or network.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from synthrad_sct.data.patch_sampling import N_TRAIN_PATIENTS
from synthrad_sct.evaluation.g4_warning import G4InputError, evaluate_g4_warning
from synthrad_sct.evaluation.pilot_decision_harness import (
    DecisionHarnessError,
    c_gate_decision,
    evaluate_pilot_decision,
)
from synthrad_sct.losses.option_b_losses import (
    BIN_HU_EDGES,
    FROZEN_ALPHA,
    FROZEN_BETA,
    FROZEN_W_K,
    SOFT_DICE_EPS,
    conditional_intensity_loss,
    occupancy_loss,
    option_b_total_loss,
    soft_dice_loss,
)
from synthrad_sct.losses.pix2pix_losses import hu_threshold_to_normalized
from synthrad_sct.models.occupancy_head import (
    FROZEN_P_OCC,
    OccupancyHead,
    init_occupancy_head,
    make_occupancy_head,
    occupancy_logit_bias,
)
from synthrad_sct.models.unet import UNetGenerator
from synthrad_sct.models.unet_with_occupancy import UNetWithOccupancy
from synthrad_sct.training.occupancy_intensity_pilot import (
    CHECKPOINT_EPOCHS,
    PilotConfigError,
    assert_init_sha,
    assert_matched_digests,
    matched_seed101_digest_table,
    should_save_checkpoint,
    validate_pilot_config,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _fake_train_ids() -> list[str]:
    return [f"1HNA{i:03d}" for i in range(1, 65)] + [f"1HNC{i:03d}" for i in range(1, 47)]


def _tiny_unet() -> UNetGenerator:
    # Full 8-down UNet expects 256; use real size for shape tests
    return UNetGenerator(1, 1, 64, 8)


def test_01_common_architecture_across_arms():
    heads = [OccupancyHead() for _ in range(4)]
    shapes = [tuple(p.shape) for p in heads[0].parameters()]
    for h in heads[1:]:
        assert [tuple(p.shape) for p in h.parameters()] == shapes


def test_02_occupancy_head_spatial_shape():
    torch.manual_seed(0)
    unet = _tiny_unet()
    model = UNetWithOccupancy(unet, head_init_seed=101)
    x = torch.randn(1, 1, 256, 256)
    hu, logits = model(x, return_occupancy=True)
    assert hu.shape == (1, 1, 256, 256)
    assert logits.shape == (1, 1, 256, 256)


def test_03_occupancy_bias_frozen_prevalence_logit():
    head = OccupancyHead()
    meta = init_occupancy_head(head, seed=101, p_occ=FROZEN_P_OCC)
    expected = occupancy_logit_bias(FROZEN_P_OCC)
    assert abs(meta["logit_bias"] - expected) < 1e-12
    assert abs(float(head.final_bias.item()) - expected) < 1e-6


def test_04_deterministic_head_init_same_seed():
    h1, h2 = OccupancyHead(), OccupancyHead()
    m1 = init_occupancy_head(h1, seed=101)
    m2 = init_occupancy_head(h2, seed=101)
    assert m1["param_sha256"] == m2["param_sha256"]


def test_05_head_init_does_not_perturb_cpu_rng():
    torch.manual_seed(12345)
    before = torch.rand(4).clone()
    torch.manual_seed(12345)
    _head, _meta = make_occupancy_head(seed=999)
    after = torch.rand(4)
    assert torch.allclose(before, after)


def test_06_hu_unchanged_when_occ_params_mutated():
    unet = _tiny_unet()
    model = UNetWithOccupancy(unet, head_init_seed=7)
    model.eval()
    x = torch.randn(1, 1, 256, 256)
    with torch.no_grad():
        hu1, log1 = model(x, return_occupancy=True)
        for p in model.occupancy_parameters():
            p.add_(1.0)
        hu2, log2 = model(x, return_occupancy=True)
    assert torch.allclose(hu1, hu2)
    assert not torch.allclose(log1, log2)


def _arm_total(model, x, ct, body, valid, alpha, beta, train_head: bool):
    hu, logits = model(x, return_occupancy=True)
    total, parts = option_b_total_loss(
        hu, ct, valid, body, logits if alpha != 0.0 else None, alpha=alpha, beta=beta
    )
    params = model.hu_parameters() + (model.occupancy_parameters() if train_head else [])
    return total, parts, params


def test_07_m0_dormant_no_occ_grad():
    model = UNetWithOccupancy(_tiny_unet(), head_init_seed=101)
    x = torch.randn(1, 1, 256, 256)
    ct = torch.randn(1, 1, 256, 256) * 0.1
    body = torch.ones_like(x)
    valid = torch.ones_like(x)
    total, _, _ = _arm_total(model, x, ct, body, valid, 0.0, 0.0, False)
    grads = torch.autograd.grad(total, model.occupancy_parameters(), allow_unused=True)
    assert all(g is None for g in grads)


def test_08_b_dormant_no_occ_grad():
    model = UNetWithOccupancy(_tiny_unet(), head_init_seed=101)
    x = torch.randn(1, 1, 256, 256)
    ct = torch.full((1, 1, 256, 256), hu_threshold_to_normalized(800.0))
    body = torch.ones_like(x)
    valid = torch.ones_like(x)
    total, _, _ = _arm_total(model, x, ct, body, valid, 0.0, FROZEN_BETA, False)
    grads = torch.autograd.grad(total, model.occupancy_parameters(), allow_unused=True)
    assert all(g is None for g in grads)


def test_09_a_occ_receives_grads():
    model = UNetWithOccupancy(_tiny_unet(), head_init_seed=101)
    x = torch.randn(1, 1, 256, 256)
    ct = torch.full((1, 1, 256, 256), hu_threshold_to_normalized(400.0))
    body = torch.ones_like(x)
    valid = torch.ones_like(x)
    total, _, _ = _arm_total(model, x, ct, body, valid, FROZEN_ALPHA, 0.0, True)
    grads = torch.autograd.grad(total, model.occupancy_parameters(), allow_unused=True)
    assert any(g is not None and float(g.abs().sum()) > 0 for g in grads)


def test_10_c_occ_receives_grads():
    model = UNetWithOccupancy(_tiny_unet(), head_init_seed=101)
    x = torch.randn(1, 1, 256, 256)
    ct = torch.full((1, 1, 256, 256), hu_threshold_to_normalized(400.0))
    body = torch.ones_like(x)
    valid = torch.ones_like(x)
    total, _, _ = _arm_total(model, x, ct, body, valid, FROZEN_ALPHA, FROZEN_BETA, True)
    grads = torch.autograd.grad(total, model.occupancy_parameters(), allow_unused=True)
    assert any(g is not None and float(g.abs().sum()) > 0 for g in grads)


def test_11_locc_positive_mask_bce_and_dice():
    logits = torch.zeros(1, 1, 8, 8, requires_grad=True)
    ct = torch.full((1, 1, 8, 8), hu_threshold_to_normalized(400.0))
    body = torch.ones(1, 1, 8, 8)
    valid = torch.ones(1, 1, 8, 8)
    locc, st = occupancy_loss(logits, ct, body, valid)
    assert st["n_items"] == 1 and st["n_zero_pos"] == 0
    assert torch.isfinite(locc)
    assert st["L_occ_dice"] > 0 or st["L_occ_bce"] > 0


def test_12_zero_positive_omits_dice_keeps_bce():
    logits = torch.zeros(1, 1, 8, 8, requires_grad=True)
    ct = torch.full((1, 1, 8, 8), -0.9)
    body = torch.ones(1, 1, 8, 8)
    valid = torch.ones(1, 1, 8, 8)
    locc, st = occupancy_loss(logits, ct, body, valid)
    assert st["n_zero_pos"] == 1
    assert abs(st["L_occ_dice"]) < 1e-12
    assert st["L_occ_bce"] > 0
    assert torch.isfinite(locc)


def test_13_empty_domain_skipped():
    logits = torch.zeros(1, 1, 8, 8, requires_grad=True)
    ct = torch.zeros(1, 1, 8, 8)
    body = torch.zeros(1, 1, 8, 8)
    valid = torch.ones(1, 1, 8, 8)
    locc, st = occupancy_loss(logits, ct, body, valid)
    assert st["all_empty"] == 1.0
    assert float(locc) == 0.0


def test_14_lcond_frozen_weights_reference_bins():
    pred = torch.zeros(1, 1, 4, 4)
    ct = torch.full((1, 1, 4, 4), hu_threshold_to_normalized(300.0))
    ct[0, 0, 0, 0] = hu_threshold_to_normalized(600.0)
    ct[0, 0, 0, 1] = hu_threshold_to_normalized(1200.0)
    ct[0, 0, 0, 2] = hu_threshold_to_normalized(2000.0)
    body = torch.ones_like(pred)
    valid = torch.ones_like(pred)
    lc, st = conditional_intensity_loss(pred, ct, body, valid, FROZEN_W_K)
    assert st["bin_counts"]["[200,500)"] > 0
    assert st["bin_counts"]["[1500,3071]"] == 1.0
    assert torch.isfinite(lc)


def test_15_lcond_bin_boundaries_inclusive_upper():
    t3071 = hu_threshold_to_normalized(3071.0)
    pred = torch.zeros(1, 1, 1, 2)
    ct = torch.tensor([[[[t3071, hu_threshold_to_normalized(1500.0)]]]])
    body = torch.ones_like(pred)
    valid = torch.ones_like(pred)
    _, st = conditional_intensity_loss(pred, ct, body, valid, FROZEN_W_K)
    assert st["bin_counts"]["[1500,3071]"] == 2.0


def test_16_absent_bin_weights_not_renormalized():
    # only bin0 present; weighted mean uses w0 only in den — not renorm across 4 bins
    pred = torch.zeros(1, 1, 2, 2)
    ct = torch.full((1, 1, 2, 2), hu_threshold_to_normalized(300.0))
    pred[:] = ct + 0.2
    body = torch.ones_like(pred)
    valid = torch.ones_like(pred)
    lc, st = conditional_intensity_loss(pred, ct, body, valid, FROZEN_W_K)
    assert st["bin_counts"]["[1500,3071]"] == 0.0
    # equals ordinary L1 because single bin constant weight cancels
    assert abs(float(lc) - 0.2) < 1e-6


def test_17_zero_coefficients_omit_graph():
    pred = torch.randn(1, 1, 32, 32, requires_grad=True)
    logits = torch.randn(1, 1, 32, 32, requires_grad=True)
    ct = torch.full((1, 1, 32, 32), hu_threshold_to_normalized(400.0))
    body = torch.ones_like(pred)
    valid = torch.ones_like(pred)
    total, _ = option_b_total_loss(pred, ct, valid, body, None, alpha=0.0, beta=0.0)
    g_logits = torch.autograd.grad(total, logits, allow_unused=True)[0]
    assert g_logits is None


def test_18_matched_seed101_digests_across_arms():
    ids = _fake_train_ids()
    assert len(ids) == N_TRAIN_PATIENTS
    # Simulate arm-specific head inits that must not affect digest table
    for seed_head in (101, 202, 303, 404):
        make_occupancy_head(seed=seed_head)
    digs = {
        arm: matched_seed101_digest_table(ids, base_seed=101, n_epochs=12)
        for arm in ("M0", "A", "B", "C")
    }
    assert_matched_digests(digs, reference_arm="M0")


def test_19_g4_harmful_iqr_and_not_evaluable():
    rng = np.random.default_rng(0)
    m0 = pd.DataFrame(
        {
            "patient_id": [f"p{i}" for i in range(8)],
            "edge_localisation_error": rng.normal(1.0, 0.05, 8),
            "edge_width_deviation": rng.normal(0.1, 0.02, 8),
            "edge_strength_deviation": rng.normal(0.1, 0.02, 8),
            "through_plane_gradient_mae": rng.normal(2.0, 0.1, 8),
            "through_plane_gradient_correlation": rng.normal(0.9, 0.02, 8),
        }
    )
    # arm beyond harmful side on both families
    arm = m0.copy()
    arm["edge_localisation_error"] = m0["edge_localisation_error"] + 5.0
    arm["through_plane_gradient_mae"] = m0["through_plane_gradient_mae"] + 5.0
    out = evaluate_g4_warning(
        arm_patient_metrics=arm,
        m0_101_patient_metrics=m0,
        m0_202_patient_metrics=m0,
        meta={"split": "validation", "protocol": "A"},
    )
    assert out["controls_c_gate"] is False
    assert out["combined_warning"] is True
    # boundary equality: median == Q3 should NOT flag (strict >)
    q3 = float(np.quantile(m0["edge_localisation_error"], 0.75))
    arm2 = m0.copy()
    arm2["edge_localisation_error"] = q3
    arm2["through_plane_gradient_mae"] = float(np.quantile(m0["through_plane_gradient_mae"], 0.75))
    out2 = evaluate_g4_warning(
        arm_patient_metrics=arm2, m0_101_patient_metrics=m0, meta={"split": "validation", "protocol": "A"}
    )
    assert out2["metric_flags"]["edge_localisation_error"]["flagged"] is False
    # NOT EVALUABLE missing metric
    bad = m0.drop(columns=["through_plane_gradient_correlation"])
    out3 = evaluate_g4_warning(
        arm_patient_metrics=bad, m0_101_patient_metrics=bad, meta={"split": "validation", "protocol": "A"}
    )
    assert out3["overall_status"] == "NOT_EVALUABLE"
    with pytest.raises(G4InputError):
        evaluate_g4_warning(
            arm_patient_metrics=arm,
            m0_101_patient_metrics=m0,
            meta={"split": "test", "protocol": "A"},
        )


def test_20_g5_rejects_test_and_requires_epoch12():
    metrics = {
        "arm": {
            "bone_mae": 100.0,
            "soft_mae": 50.0,
            "air_mae": 20.0,
            "fp_bone_frac": 0.01,
            "auprc": 0.5,
            "recall_200": 0.5,
            "common_cond_mae": 80.0,
            "common_support_fraction": 0.5,
            "bias_1000_1500": 10.0,
        },
        "m0_101": {
            "bone_mae": 100.0,
            "soft_mae": 50.0,
            "air_mae": 20.0,
            "fp_bone_frac": 0.01,
            "auprc": 0.4,
            "recall_200": 0.4,
            "common_cond_mae": 90.0,
            "bias_1000_1500": 20.0,
        },
        "m0_202": {
            "bone_mae": 101.0,
            "soft_mae": 50.0,
            "air_mae": 20.0,
            "fp_bone_frac": 0.01,
            "auprc": 0.41,
            "recall_200": 0.41,
            "common_cond_mae": 91.0,
            "bias_1000_1500": 21.0,
        },
    }
    with pytest.raises(DecisionHarnessError):
        evaluate_pilot_decision(
            arm_name="A",
            cohort_metrics=metrics,
            meta={"split": "test", "protocol": "A", "epoch": 12},
        )
    with pytest.raises(DecisionHarnessError):
        evaluate_pilot_decision(
            arm_name="A",
            cohort_metrics=metrics,
            meta={"split": "validation", "protocol": "B", "epoch": 12},
        )
    with pytest.raises(DecisionHarnessError):
        evaluate_pilot_decision(
            arm_name="A",
            cohort_metrics=metrics,
            meta={"split": "validation", "protocol": "A", "epoch": 8},
        )
    out = evaluate_pilot_decision(
        arm_name="A",
        cohort_metrics=metrics,
        meta={"split": "validation", "protocol": "A", "epoch": 12, "path": "val_only"},
    )
    assert out["c_gate"]["g4_included_in_gate"] is False
    assert out["promotion"] is False
    assert out["not_clinical_evidence"] is True


def test_21_option_b_assembler_nested_not_outer_add():
    pred = torch.zeros(1, 1, 16, 16, requires_grad=True)
    logits = torch.zeros(1, 1, 16, 16, requires_grad=True)
    ct = torch.full((1, 1, 16, 16), hu_threshold_to_normalized(400.0))
    body = torch.ones_like(pred)
    valid = torch.ones_like(pred)
    total, parts = option_b_total_loss(
        pred, ct, valid, body, logits, alpha=FROZEN_ALPHA, beta=FROZEN_BETA
    )
    from synthrad_sct.losses.native_patch_losses import valid_region_l1, valid_region_ssim_loss

    l1 = valid_region_l1(pred, ct, valid)
    ssim, _ = valid_region_ssim_loss(pred, ct, valid)
    locc, _ = occupancy_loss(logits, ct, body, valid)
    lcond, _ = conditional_intensity_loss(pred, ct, body, valid, FROZEN_W_K)
    nested = 100 * (l1 + FROZEN_ALPHA * locc + FROZEN_BETA * lcond) + 50 * ssim
    outer = 100 * l1 + 50 * ssim + FROZEN_ALPHA * locc + FROZEN_BETA * lcond
    assert torch.allclose(total, nested, atol=1e-5)
    assert not torch.allclose(total, outer, atol=1e-3)


def test_22_no_double_100x_on_aux():
    # contrib field must be 100*alpha*Locc not 100*alpha*100*Locc
    pred = torch.zeros(1, 1, 8, 8, requires_grad=True)
    logits = torch.zeros(1, 1, 8, 8, requires_grad=True)
    ct = torch.full((1, 1, 8, 8), hu_threshold_to_normalized(400.0))
    body = torch.ones_like(pred)
    valid = torch.ones_like(pred)
    _, parts = option_b_total_loss(pred, ct, valid, body, logits, alpha=2.0, beta=0.0)
    locc = float(parts["L_occ"])
    contrib = float(parts["contrib_100_alpha_Locc"])
    assert abs(contrib - 100.0 * 2.0 * locc) < 1e-4


def test_23_save_epochs_and_es_disabled_and_sha_gate():
    saved = {e for e in range(12) if should_save_checkpoint(e)}
    assert saved == {3, 7, 11}  # 0-based indices for epochs 4,8,12
    assert set(CHECKPOINT_EPOCHS) == {4, 8, 12}
    cfg = {
        "occupancy_intensity_pilot": {
            "enabled": True,
            "arm": "M0",
            "alpha": 0.0,
            "beta": 0.0,
            "checkpoint_epochs": [4, 8, 12],
            "expected_init_sha256": "7857967d8802f2a1f1edad17c62d593c88362b0fb6263d6b3886c230483d0164",
        },
        "training": {"epochs": 12, "seed": 101},
        "reproducibility": {"seed": 101},
        "early_stopping": {"enabled": False},
        "scheduler": {"type": "none"},
    }
    info = validate_pilot_config(cfg)
    assert info["arm"] == "M0"
    cfg_es = {**cfg, "early_stopping": {"enabled": True}}
    with pytest.raises(PilotConfigError):
        validate_pilot_config(cfg_es)
    with pytest.raises(PilotConfigError):
        assert_init_sha("deadbeef")
    # C blocked without gate
    cfg_c = {
        **cfg,
        "occupancy_intensity_pilot": {
            **cfg["occupancy_intensity_pilot"],
            "arm": "C",
            "alpha": FROZEN_ALPHA,
            "beta": FROZEN_BETA,
            "c_gate_satisfied": False,
        },
    }
    with pytest.raises(PilotConfigError):
        validate_pilot_config(cfg_c)


def test_24_soft_dice_eps_and_nan_guards():
    logits = torch.zeros(1, 1, 4, 4)
    y = torch.ones(1, 1, 4, 4)
    dom = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    d = soft_dice_loss(logits, y, dom, eps=SOFT_DICE_EPS)
    assert abs(SOFT_DICE_EPS - 1e-6) < 1e-15
    assert torch.isfinite(d)
    # empty bone L_cond
    pred = torch.randn(1, 1, 4, 4)
    ct = torch.full((1, 1, 4, 4), -0.9)
    lc, st = conditional_intensity_loss(pred, ct, torch.ones_like(pred), torch.ones_like(pred), FROZEN_W_K)
    assert st["empty"] == 1.0 and float(lc) == 0.0


def test_25_c_gate_excludes_g4():
    gate = c_gate_decision(a_full_pass=True, b_full_pass=False)
    assert gate["run_c"] is True
    assert gate["g4_included_in_gate"] is False
    assert gate["promotion_allowed"] is False


def test_26_w_eq_1_equals_l1():
    pred = torch.randn(1, 1, 8, 8)
    ct = torch.full((1, 1, 8, 8), hu_threshold_to_normalized(400.0))
    body = torch.ones_like(pred)
    valid = torch.ones_like(pred)
    lc, _ = conditional_intensity_loss(pred, ct, body, valid, (1.0, 1.0, 1.0, 1.0))
    l1 = (pred - ct).abs().mean()
    assert abs(float(lc) - float(l1)) < 1e-6


def test_27_sparse_bin_not_per_bin_mean():
    pred = torch.zeros(1, 1, 4, 4)
    ct = torch.full((1, 1, 4, 4), hu_threshold_to_normalized(300.0))
    ct[0, 0, 0, 0] = hu_threshold_to_normalized(2000.0)
    ct[0, 0, 0, 1] = hu_threshold_to_normalized(2000.0)
    pred[0, 0, 0, 0] = ct[0, 0, 0, 0] + 1.0
    pred[0, 0, 0, 1] = ct[0, 0, 0, 1] + 1.0
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    mask[0, 0, 0, 0] = False
    mask[0, 0, 0, 1] = False
    pred = torch.where(mask, ct + 0.01, pred)
    w = (1.0, 1.0, 1.0, 5.0)
    lc, _ = conditional_intensity_loss(pred, ct, torch.ones_like(pred), torch.ones_like(pred), w)
    per_bin = (0.01 + 1.0) / 2.0
    expected = (14 * 1 * 0.01 + 2 * 5 * 1.0) / (14 + 10)
    assert abs(float(lc) - expected) < 1e-5
    assert abs(float(lc) - per_bin) > 1e-3
