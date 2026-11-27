"""Occupancy / AUPRC / conditional-intensity helpers lifted from historical Protocol A audits.

Source of truth for definitions:
- ``bone_gap_diagnostics.bone_mask_overlap`` (precision/recall/dice/fpr @ 200 HU)
- bone_decomposition audit ``occupancy_block`` / ``average_precision_*`` / decompose
"""

from __future__ import annotations

from typing import Any

import numpy as np

from synthrad_sct.evaluation.bone_gap_diagnostics import bone_mask_overlap, hu_error_summary
from synthrad_sct.evaluation.option_b_protocol_a.constants import BONE_OCC_THR_HU, DENSE_BONE_HU_MIN
from synthrad_sct.evaluation.tissue_regions import BONE_HU_MIN


def dense_bone_mae(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    *,
    thr: float = DENSE_BONE_HU_MIN,
) -> dict[str, float]:
    """Dense-bone MAE for GT HU ≥ thr inside outline (historical Protocol A)."""
    region = mask.astype(bool) & (gt.astype(np.float32) >= float(thr))
    stats = hu_error_summary(pred, gt, region)
    return {
        "dense_bone_n_voxels": float(stats["n_voxels"]),
        "dense_bone_mae_hu": float(stats["mae_hu"]) if stats["n_voxels"] > 0 else float("nan"),
        "dense_bone_signed_mean_hu": (
            float(stats["signed_mean_hu"]) if stats["n_voxels"] > 0 else float("nan")
        ),
    }


def average_precision_score_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Binary AP / AUPRC (ranking metric; not calibrated probability)."""
    y = y_true.astype(np.int8)
    s = scores.astype(np.float64)
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def average_precision_patient(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    thr: float = BONE_OCC_THR_HU,
) -> dict[str, Any]:
    y_true = (gt[valid] >= thr).astype(np.int8)
    scores = pred[valid].astype(np.float64)
    n = int(y_true.size)
    n_pos = int(y_true.sum())
    if n == 0 or n_pos == 0 or n_pos == n:
        return {
            "auprc": float("nan"),
            "n_voxels": n,
            "n_positives": n_pos,
            "defined": False,
            "undefined_reason": (
                "empty_domain" if n == 0 else ("no_positives" if n_pos == 0 else "no_negatives")
            ),
        }
    return {
        "auprc": average_precision_score_binary(y_true, scores),
        "n_voxels": n,
        "n_positives": n_pos,
        "defined": True,
        "undefined_reason": "",
    }


def occupancy_metrics_patient(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    *,
    thr: float = BONE_OCC_THR_HU,
) -> dict[str, Any]:
    ov = bone_mask_overlap(pred, gt, mask, thr=thr)
    ap = average_precision_patient(pred, gt, mask.astype(bool), thr=thr)
    n_valid = max(int(mask.astype(bool).sum()), 1)
    return {
        "bone_precision": float(ov["precision"]),
        "bone_recall": float(ov["recall"]),
        "recall_200": float(ov["recall"]),
        "bone_dice": float(ov["dice"]),
        "bone_fpr": float(ov["fpr"]),
        "fp_bone_frac": float(ov["fp"] / n_valid),
        "auprc": float(ap["auprc"]),
        "auprc_defined": bool(ap["defined"]),
        "auprc_undefined_reason": ap.get("undefined_reason", ""),
        "bone_thr_hu": float(thr),
    }


def bias_bins_signed(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Signed mean (pred-gt) in high-HU reference bins used by G5 signal B keys."""
    valid = mask.astype(bool)
    bins = (
        ("bias_500_1000", 500.0, 1000.0),
        ("bias_1000_1500", 1000.0, 1500.0),
        ("bias_1500_3071", 1500.0, 3071.0),
    )
    out: dict[str, float] = {}
    for key, lo, hi in bins:
        region = valid & (gt >= lo) & (gt < hi) if hi is not None else valid & (gt >= lo)
        # last bin inclusive of upper CT clip edge
        if key == "bias_1500_3071":
            region = valid & (gt >= lo) & (gt <= hi)
        n = int(region.sum())
        if n == 0:
            out[key] = float("nan")
            out[f"{key}_n_voxels"] = 0.0
        else:
            out[key] = float((pred[region] - gt[region]).astype(np.float64).mean())
            out[f"{key}_n_voxels"] = float(n)
    return out


def common_support_conditional_mae(
    pred_arm: np.ndarray,
    pred_m0: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    *,
    thr: float = BONE_HU_MIN,
) -> dict[str, Any]:
    """Arm∩M0 common bone-detection support (decision-doc pairwise set).

    Labels conditional-comparability: metrics on this set are not strict
    all-model common support.
    """
    valid = mask.astype(bool)
    ref_bone = valid & (gt >= thr)
    arm_pos = valid & (pred_arm >= thr)
    m0_pos = valid & (pred_m0 >= thr)
    common = ref_bone & arm_pos & m0_pos
    n_ref = int(ref_bone.sum())
    n_common = int(common.sum())
    if n_common == 0:
        return {
            "common_cond_mae": float("nan"),
            "common_cond_mae_m0": float("nan"),
            "common_support_fraction": 0.0 if n_ref > 0 else float("nan"),
            "common_n_voxels": 0,
            "support_label": "arm_m0_intersection_empty",
            "comparability": "conditional_arm_m0_common_detection",
        }
    mae_arm = float(np.abs(pred_arm[common] - gt[common]).mean())
    mae_m0 = float(np.abs(pred_m0[common] - gt[common]).mean())
    return {
        "common_cond_mae": mae_arm,
        # M0_101's own MAE on the SAME pairwise set (reference for signal B).
        "common_cond_mae_m0": mae_m0,
        "common_support_fraction": float(n_common / max(n_ref, 1)),
        "common_n_voxels": n_common,
        "support_label": "arm_m0_intersection",
        "comparability": "conditional_arm_m0_common_detection",
    }


def mae_on_pairwise_set(
    pred_other: np.ndarray,
    pred_arm: np.ndarray,
    pred_m0: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    *,
    thr: float = BONE_HU_MIN,
) -> float:
    """MAE of ``pred_other`` on the (arm ∩ M0_101 ∩ ref-bone) pairwise set.

    Used for the M0_202 seed-variance control: M0_202 is scored on the same
    voxels as the pairwise set but never defines (or shrinks) that set.
    """
    valid = mask.astype(bool)
    common = valid & (gt >= thr) & (pred_arm >= thr) & (pred_m0 >= thr)
    if int(common.sum()) == 0:
        return float("nan")
    return float(np.abs(pred_other[common] - gt[common]).mean())


def three_way_common_support_conditional_mae(
    pred_m0: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    *,
    thr: float = BONE_HU_MIN,
) -> dict[str, Any]:
    """SUPPLEMENTARY all-three support: ref-bone ∩ M0_101 ∩ A ∩ B detected bone.

    The primary conditional comparison remains the pairwise A∩M0_101 and
    B∩M0_101 sets (:func:`common_support_conditional_mae`). M0_202 is a
    seed-variance control and is not part of either denominator.
    """
    valid = mask.astype(bool)
    ref_bone = valid & (gt >= thr)
    common = (
        ref_bone
        & (pred_m0 >= thr)
        & (pred_a >= thr)
        & (pred_b >= thr)
    )
    n_ref = int(ref_bone.sum())
    n_common = int(common.sum())
    base = {
        "all3_support_label": "m0_a_b_intersection_supplementary",
        "all3_comparability": "supplementary_all_three_common_detection",
    }
    if n_common == 0:
        return {
            **base,
            "all3_common_n_voxels": 0,
            "all3_common_support_fraction": 0.0 if n_ref > 0 else float("nan"),
            "all3_mae_m0": float("nan"),
            "all3_mae_a": float("nan"),
            "all3_mae_b": float("nan"),
        }
    return {
        **base,
        "all3_common_n_voxels": n_common,
        "all3_common_support_fraction": float(n_common / max(n_ref, 1)),
        "all3_mae_m0": float(np.abs(pred_m0[common] - gt[common]).mean()),
        "all3_mae_a": float(np.abs(pred_a[common] - gt[common]).mean()),
        "all3_mae_b": float(np.abs(pred_b[common] - gt[common]).mean()),
    }
