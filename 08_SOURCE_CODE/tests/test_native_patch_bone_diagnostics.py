"""Synthetic tests for native-patch secondary bone diagnostics (not Protocol A)."""

from __future__ import annotations

import numpy as np
import pytest

from synthrad_sct.training.native_patch_bone_diagnostics import (
    DIAG_PREFIX,
    aggregate_patient_equal_bone_diagnostics,
    patch_bone_diagnostics,
    patch_eval_mask,
)


def test_eval_mask_is_body_and_valid_intersection():
    body = np.array([[1, 1], [0, 1]], dtype=np.float32)
    valid = np.array([[1, 0], [1, 1]], dtype=np.float32)
    m = patch_eval_mask(body, valid)
    assert m.tolist() == [[True, False], [False, True]]


def test_pad_and_out_of_body_excluded_from_bone_metrics():
    gt = np.array([[800.0, 800.0], [800.0, 100.0]], dtype=np.float32)
    pred = np.array([[700.0, 0.0], [0.0, 100.0]], dtype=np.float32)
    body = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    valid = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    # Only (0,0) is body∩valid∩dense; (0,1) out of body; (1,0) pad; (1,1) soft
    d = patch_bone_diagnostics(pred, gt, body, valid)
    assert d["n_ref_dense"] == 1
    assert d["n_ref_bone"] == 1
    assert d["dense_mae_hu"] == pytest.approx(100.0)
    assert d["bone_mae_hu"] == pytest.approx(100.0)


def test_empty_bone_returns_none_not_nan():
    gt = np.full((4, 4), -100.0, dtype=np.float32)
    pred = np.zeros_like(gt)
    body = np.ones_like(gt)
    valid = np.ones_like(gt)
    d = patch_bone_diagnostics(pred, gt, body, valid)
    assert d["n_ref_bone"] == 0
    assert d["bone_mae_hu"] is None
    assert d["dense_mae_hu"] is None
    assert d["bone_precision"] is None or d["bone_recall"] is None


def test_precision_recall_and_pred_fraction():
    # 2x2 support: ref bone at (0,0) and (0,1); pred bone only at (0,0) and false at (1,0)
    gt = np.array([[250.0, 250.0], [0.0, 0.0]], dtype=np.float32)
    pred = np.array([[250.0, 0.0], [250.0, 0.0]], dtype=np.float32)
    body = np.ones_like(gt)
    valid = np.ones_like(gt)
    d = patch_bone_diagnostics(pred, gt, body, valid)
    assert d["tp"] == 1
    assert d["fn"] == 1
    assert d["fp"] == 1
    assert d["bone_recall"] == pytest.approx(0.5)
    assert d["bone_precision"] == pytest.approx(0.5)
    assert d["pred_bone_fraction"] == pytest.approx(0.5)


def test_patient_equal_aggregation_and_prefix():
    rows_a = [
        {
            "has_dense": True,
            "bone_mae_hu": 10.0,
            "dense_mae_hu": 20.0,
            "bone_signed_mean_hu": -5.0,
            "bone_precision": 0.8,
            "bone_recall": 0.7,
            "pred_bone_fraction": 0.1,
            "dense_pred_mean_hu": 600.0,
            "dense_pred_p25_hu": 550.0,
            "dense_pred_p50_hu": 600.0,
            "dense_pred_p75_hu": 650.0,
        },
        {
            "has_dense": False,
            "bone_mae_hu": 30.0,
            "dense_mae_hu": None,
            "bone_signed_mean_hu": -1.0,
            "bone_precision": 0.6,
            "bone_recall": 0.5,
            "pred_bone_fraction": 0.2,
            "dense_pred_mean_hu": None,
            "dense_pred_p25_hu": None,
            "dense_pred_p50_hu": None,
            "dense_pred_p75_hu": None,
        },
    ]
    rows_b = [
        {
            "has_dense": True,
            "bone_mae_hu": 40.0,
            "dense_mae_hu": 80.0,
            "bone_signed_mean_hu": -10.0,
            "bone_precision": 0.5,
            "bone_recall": 0.4,
            "pred_bone_fraction": 0.15,
            "dense_pred_mean_hu": 700.0,
            "dense_pred_p25_hu": 680.0,
            "dense_pred_p50_hu": 700.0,
            "dense_pred_p75_hu": 720.0,
        }
    ]
    out = aggregate_patient_equal_bone_diagnostics({"A": rows_a, "B": rows_b})
    assert out[f"{DIAG_PREFIX}_n_patients"] == 2
    # Patient A mean bone MAE (10+30)/2=20; patient B=40; cohort (20+40)/2=30
    assert out[f"{DIAG_PREFIX}_bone_mae_hu"] == pytest.approx(30.0)
    assert out[f"{DIAG_PREFIX}_pct_patches_with_dense"] == pytest.approx(100.0 * 2 / 3)
    assert out["not_protocol_a"] is True
    assert out["checkpoint_selection"] is False
    assert all(k.startswith(DIAG_PREFIX) or k in {"not_protocol_a", "not_protocol_b", "checkpoint_selection"} for k in out)
