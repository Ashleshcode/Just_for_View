"""Secondary native-patch bone diagnostics (NOT Protocol A / NOT Protocol B).

Operate on fixed catalogue patches in HU after denormalization. Intersect tissue
regions with body ∩ valid. Never used for checkpoint selection.
"""

from __future__ import annotations

from typing import Any

import numpy as np

BONE_HU_MIN: float = 200.0
DENSE_HU_MIN: float = 500.0
DIAG_PREFIX: str = "native_patch_bone_diagnostic"


def _as_2d(name: str, arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2D or 1xHxW, got {a.shape}")
    return a


def patch_eval_mask(body_mask: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Boolean patient∩valid support for patch diagnostics."""
    body = _as_2d("body_mask", body_mask) > 0
    valid = _as_2d("valid_mask", valid_mask) > 0
    return body & valid


def patch_bone_diagnostics(
    pred_hu: np.ndarray,
    gt_hu: np.ndarray,
    body_mask: np.ndarray,
    valid_mask: np.ndarray,
    *,
    bone_hu_min: float = BONE_HU_MIN,
    dense_hu_min: float = DENSE_HU_MIN,
) -> dict[str, Any]:
    """Per-patch bone / dense diagnostics inside body ∩ valid.

    Empty regions yield ``None`` (serialized as NR / null by callers), never NaN
    for counts; float metrics use ``None`` when undefined.
    """
    pred = _as_2d("pred_hu", pred_hu).astype(np.float64)
    gt = _as_2d("gt_hu", gt_hu).astype(np.float64)
    support = patch_eval_mask(body_mask, valid_mask)
    n_support = int(support.sum())
    if n_support <= 0:
        return {
            "n_support": 0,
            "n_ref_bone": 0,
            "n_ref_dense": 0,
            "has_dense": False,
            "bone_mae_hu": None,
            "dense_mae_hu": None,
            "bone_signed_mean_hu": None,
            "bone_precision": None,
            "bone_recall": None,
            "pred_bone_fraction": None,
            "dense_pred_mean_hu": None,
            "dense_pred_p25_hu": None,
            "dense_pred_p50_hu": None,
            "dense_pred_p75_hu": None,
        }

    ref_bone = support & (gt >= float(bone_hu_min))
    ref_dense = support & (gt >= float(dense_hu_min))
    pred_bone = support & (pred >= float(bone_hu_min))
    n_ref_bone = int(ref_bone.sum())
    n_ref_dense = int(ref_dense.sum())
    n_pred_bone = int(pred_bone.sum())

    tp = int((ref_bone & pred_bone).sum())
    fp = int((~ref_bone & pred_bone).sum())
    fn = int((ref_bone & ~pred_bone).sum())
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None

    if n_ref_bone > 0:
        err = pred[ref_bone] - gt[ref_bone]
        bone_mae = float(np.abs(err).mean())
        bone_signed = float(err.mean())
    else:
        bone_mae = None
        bone_signed = None

    if n_ref_dense > 0:
        dpred = pred[ref_dense]
        dense_mae = float(np.abs(dpred - gt[ref_dense]).mean())
        dense_mean = float(dpred.mean())
        q25, q50, q75 = [float(x) for x in np.percentile(dpred, [25, 50, 75])]
    else:
        dense_mae = None
        dense_mean = None
        q25 = q50 = q75 = None

    return {
        "n_support": n_support,
        "n_ref_bone": n_ref_bone,
        "n_ref_dense": n_ref_dense,
        "has_dense": n_ref_dense > 0,
        "bone_mae_hu": bone_mae,
        "dense_mae_hu": dense_mae,
        "bone_signed_mean_hu": bone_signed,
        "bone_precision": float(precision) if precision is not None else None,
        "bone_recall": float(recall) if recall is not None else None,
        "pred_bone_fraction": float(n_pred_bone / n_support),
        "dense_pred_mean_hu": dense_mean,
        "dense_pred_p25_hu": q25,
        "dense_pred_p50_hu": q50,
        "dense_pred_p75_hu": q75,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_pred_bone": n_pred_bone,
    }


def _nanmean(vals: list[float | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not xs:
        return None
    return float(np.mean(xs))


def aggregate_patient_equal_bone_diagnostics(
    per_patient_patch_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Equal mean over patients of each patient's mean over its catalogue patches."""
    if not per_patient_patch_rows:
        return {
            f"{DIAG_PREFIX}_n_patients": 0,
            f"{DIAG_PREFIX}_pct_patches_with_dense": None,
        }

    patient_summaries: list[dict[str, Any]] = []
    n_patches_total = 0
    n_patches_with_dense = 0
    for pid, rows in per_patient_patch_rows.items():
        n_patches_total += len(rows)
        n_patches_with_dense += sum(1 for r in rows if r.get("has_dense"))
        patient_summaries.append(
            {
                "patient_id": pid,
                "n_patches": len(rows),
                "bone_mae_hu": _nanmean([r.get("bone_mae_hu") for r in rows]),
                "dense_mae_hu": _nanmean([r.get("dense_mae_hu") for r in rows]),
                "bone_signed_mean_hu": _nanmean([r.get("bone_signed_mean_hu") for r in rows]),
                "bone_precision": _nanmean([r.get("bone_precision") for r in rows]),
                "bone_recall": _nanmean([r.get("bone_recall") for r in rows]),
                "pred_bone_fraction": _nanmean([r.get("pred_bone_fraction") for r in rows]),
                "dense_pred_mean_hu": _nanmean([r.get("dense_pred_mean_hu") for r in rows]),
                "dense_pred_p25_hu": _nanmean([r.get("dense_pred_p25_hu") for r in rows]),
                "dense_pred_p50_hu": _nanmean([r.get("dense_pred_p50_hu") for r in rows]),
                "dense_pred_p75_hu": _nanmean([r.get("dense_pred_p75_hu") for r in rows]),
                "pct_patches_with_dense": float(
                    100.0 * sum(1 for r in rows if r.get("has_dense")) / max(len(rows), 1)
                ),
            }
        )

    def _cohort(key: str) -> float | None:
        return _nanmean([p.get(key) for p in patient_summaries])  # type: ignore[arg-type]

    pct_dense = (
        float(100.0 * n_patches_with_dense / n_patches_total) if n_patches_total else None
    )
    return {
        f"{DIAG_PREFIX}_n_patients": len(patient_summaries),
        f"{DIAG_PREFIX}_n_patches": n_patches_total,
        f"{DIAG_PREFIX}_bone_mae_hu": _cohort("bone_mae_hu"),
        f"{DIAG_PREFIX}_dense_mae_hu": _cohort("dense_mae_hu"),
        f"{DIAG_PREFIX}_bone_signed_mean_hu": _cohort("bone_signed_mean_hu"),
        f"{DIAG_PREFIX}_bone_precision": _cohort("bone_precision"),
        f"{DIAG_PREFIX}_bone_recall": _cohort("bone_recall"),
        f"{DIAG_PREFIX}_pred_bone_fraction": _cohort("pred_bone_fraction"),
        f"{DIAG_PREFIX}_dense_pred_mean_hu": _cohort("dense_pred_mean_hu"),
        f"{DIAG_PREFIX}_dense_pred_p25_hu": _cohort("dense_pred_p25_hu"),
        f"{DIAG_PREFIX}_dense_pred_p50_hu": _cohort("dense_pred_p50_hu"),
        f"{DIAG_PREFIX}_dense_pred_p75_hu": _cohort("dense_pred_p75_hu"),
        f"{DIAG_PREFIX}_pct_patches_with_dense": pct_dense,
        f"{DIAG_PREFIX}_per_patient": patient_summaries,
        "not_protocol_a": True,
        "not_protocol_b": True,
        "checkpoint_selection": False,
    }
