"""Bone-gap diagnostic metrics (validation research only).

Separates continuous HU error inside reference bone from thresholded bone-mask
overlap and boundary/interior partitions. Does not alter training or evaluation
defaults used for model selection.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage
from skimage.transform import resize

from synthrad_sct.constants import CT_MAX_HU, CT_MIN_HU
from synthrad_sct.data.normalization import denormalize_ct, normalize_ct
from synthrad_sct.evaluation.tissue_regions import BONE_HU_MIN

# Physical-space erosion for interior vs boundary (spacing typically 1×1×3 mm).
DEFAULT_BOUNDARY_MM: float = 2.0

HU_BINS: tuple[tuple[str, float, float | None], ...] = (
    ("bone_200_500", 200.0, 500.0),
    ("bone_500_1000", 500.0, 1000.0),
    ("bone_ge_1000", 1000.0, None),
)


def bone_mask(hu: np.ndarray, patient_mask: np.ndarray, thr: float = BONE_HU_MIN) -> np.ndarray:
    return patient_mask.astype(bool) & (hu.astype(np.float32) >= float(thr))


def hu_error_summary(pred: np.ndarray, ref: np.ndarray, region: np.ndarray) -> dict[str, float]:
    if not region.any():
        return {
            "n_voxels": 0,
            "mae_hu": float("nan"),
            "signed_mean_hu": float("nan"),
            "rmse_hu": float("nan"),
            "p10_signed_hu": float("nan"),
            "p50_signed_hu": float("nan"),
            "p90_signed_hu": float("nan"),
            "ref_mean_hu": float("nan"),
            "pred_mean_hu": float("nan"),
            "ref_p50_hu": float("nan"),
            "pred_p50_hu": float("nan"),
            "ref_p90_hu": float("nan"),
            "pred_p90_hu": float("nan"),
            "frac_pred_below_thr": float("nan"),
        }
    p = pred[region].astype(np.float64)
    r = ref[region].astype(np.float64)
    d = p - r
    return {
        "n_voxels": int(region.sum()),
        "mae_hu": float(np.abs(d).mean()),
        "signed_mean_hu": float(d.mean()),
        "rmse_hu": float(np.sqrt(np.mean(d * d))),
        "p10_signed_hu": float(np.percentile(d, 10)),
        "p50_signed_hu": float(np.percentile(d, 50)),
        "p90_signed_hu": float(np.percentile(d, 90)),
        "ref_mean_hu": float(r.mean()),
        "pred_mean_hu": float(p.mean()),
        "ref_p50_hu": float(np.median(r)),
        "pred_p50_hu": float(np.median(p)),
        "ref_p90_hu": float(np.percentile(r, 90)),
        "pred_p90_hu": float(np.percentile(p, 90)),
        "frac_pred_below_thr": float(np.mean(p < BONE_HU_MIN)),
    }


def hu_bin_errors(
    pred: np.ndarray,
    ref: np.ndarray,
    patient_mask: np.ndarray,
    bins: tuple[tuple[str, float, float | None], ...] = HU_BINS,
) -> dict[str, dict[str, float]]:
    valid = patient_mask.astype(bool)
    out: dict[str, dict[str, float]] = {}
    for name, lo, hi in bins:
        if hi is None:
            region = valid & (ref >= lo)
        else:
            region = valid & (ref >= lo) & (ref < hi)
        stats = hu_error_summary(pred, ref, region)
        out[name] = {"bin_lo": lo, "bin_hi": float("inf") if hi is None else hi, **stats}
    return out


def calibration_slope_intercept(
    pred: np.ndarray,
    ref: np.ndarray,
    region: np.ndarray,
    *,
    max_points: int = 200_000,
    seed: int = 42,
) -> dict[str, float]:
    """Ordinary least squares: pred ≈ slope * ref + intercept on region voxels."""
    if region.sum() < 2:
        return {
            "n_points": int(region.sum()),
            "slope": float("nan"),
            "intercept": float("nan"),
            "r2": float("nan"),
        }
    p = pred[region].astype(np.float64)
    r = ref[region].astype(np.float64)
    if p.size > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(p.size, size=max_points, replace=False)
        p, r = p[idx], r[idx]
    # Closed-form OLS
    r_mean = r.mean()
    p_mean = p.mean()
    var_r = np.mean((r - r_mean) ** 2)
    if var_r < 1e-12:
        return {"n_points": int(p.size), "slope": float("nan"), "intercept": float(p_mean), "r2": float("nan")}
    cov = np.mean((r - r_mean) * (p - p_mean))
    slope = float(cov / var_r)
    intercept = float(p_mean - slope * r_mean)
    pred_hat = slope * r + intercept
    ss_res = float(np.sum((p - pred_hat) ** 2))
    ss_tot = float(np.sum((p - p_mean) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"n_points": int(p.size), "slope": slope, "intercept": intercept, "r2": r2}


def bone_mask_overlap(
    pred: np.ndarray,
    ref: np.ndarray,
    patient_mask: np.ndarray,
    thr: float = BONE_HU_MIN,
) -> dict[str, float]:
    pm = patient_mask.astype(bool)
    ref_b = bone_mask(ref, pm, thr)
    pred_b = bone_mask(pred, pm, thr)
    tp = int((ref_b & pred_b).sum())
    fp = int((~ref_b & pred_b).sum())
    fn = int((ref_b & ~pred_b).sum())
    tn = int((~ref_b & ~pred_b & pm).sum())
    n_ref = int(ref_b.sum())
    n_pred = int(pred_b.sum())
    n_pat = max(int(pm.sum()), 1)
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return {
        "bone_thr_hu": float(thr),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "dice": float(dice),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "fnr": float(fn / (fn + tp)) if (fn + tp) else float("nan"),
        "ref_bone_fraction": float(n_ref / n_pat),
        "pred_bone_fraction": float(n_pred / n_pat),
        "ref_bone_n": n_ref,
        "pred_bone_n": n_pred,
    }


def boundary_interior_masks(
    ref_bone: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    *,
    boundary_mm: float = DEFAULT_BOUNDARY_MM,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Split reference bone into interior vs boundary via Euclidean distance transform.

    ``spacing_xyz`` is SimpleITK order (x, y, z). Array is ``[z, y, x]``.
    Interior: distance to background ≥ ``boundary_mm``.
    Boundary: reference bone with distance < ``boundary_mm``.
    """
    if not ref_bone.any():
        z = np.zeros_like(ref_bone, dtype=bool)
        return z, z, {"boundary_mm": boundary_mm, "spacing_zyx_mm": None, "note": "empty_ref_bone"}
    spacing_zyx = (float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0]))
    dist = ndimage.distance_transform_edt(ref_bone, sampling=spacing_zyx)
    interior = ref_bone & (dist >= float(boundary_mm))
    boundary = ref_bone & (dist < float(boundary_mm))
    meta = {
        "boundary_mm": float(boundary_mm),
        "spacing_zyx_mm": spacing_zyx,
        "n_interior": int(interior.sum()),
        "n_boundary": int(boundary.sum()),
        "n_ref_bone": int(ref_bone.sum()),
        "note": (
            f"Anisotropic EDT with sampling={spacing_zyx}; "
            f"interior = dist≥{boundary_mm} mm from non-bone."
        ),
    }
    return interior, boundary, meta


def boundary_interior_errors(
    pred: np.ndarray,
    ref: np.ndarray,
    patient_mask: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    *,
    boundary_mm: float = DEFAULT_BOUNDARY_MM,
    thr: float = BONE_HU_MIN,
) -> dict[str, Any]:
    ref_b = bone_mask(ref, patient_mask, thr)
    interior, boundary, meta = boundary_interior_masks(ref_b, spacing_xyz, boundary_mm=boundary_mm)
    return {
        "meta": meta,
        "interior": hu_error_summary(pred, ref, interior),
        "boundary": hu_error_summary(pred, ref, boundary),
        "all_ref_bone": hu_error_summary(pred, ref, ref_b),
    }


def ct_resize_roundtrip_floor(
    ct_hu: np.ndarray,
    patient_mask: np.ndarray,
    *,
    image_size: tuple[int, int] = (256, 256),
    ct_min_hu: float = CT_MIN_HU,
    ct_max_hu: float = CT_MAX_HU,
) -> dict[str, Any]:
    """Estimate HU error from normalize → resize-to-256 → resize-back → denorm on CT only.

    This is a preprocessing/resampling floor (no model). It cannot prove that the
    network is limited only by this floor; it only shows how much bone HU is
    disturbed by the training/eval resize path applied to the target itself.
    """
    native_shape = ct_hu.shape[1:]
    recon = np.empty_like(ct_hu, dtype=np.float32)
    for z in range(ct_hu.shape[0]):
        n = normalize_ct(ct_hu[z], ct_min_hu, ct_max_hu)
        small = resize(n, image_size, order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
        back = resize(small, native_shape, order=1, preserve_range=True, anti_aliasing=True).astype(
            np.float32
        )
        recon[z] = denormalize_ct(back, ct_min_hu, ct_max_hu)
    bone = bone_mask(ct_hu, patient_mask)
    patient = patient_mask.astype(bool)
    clipped = (ct_hu.astype(np.float64) > ct_max_hu) | (ct_hu.astype(np.float64) < ct_min_hu)
    return {
        "image_size": list(image_size),
        "ct_clip_range": [ct_min_hu, ct_max_hu],
        "frac_voxels_outside_clip_in_patient": float(clipped[patient].mean()) if patient.any() else 0.0,
        "frac_bone_voxels_outside_clip": float(clipped[bone].mean()) if bone.any() else 0.0,
        "patient": hu_error_summary(recon, ct_hu, patient),
        "ref_bone": hu_error_summary(recon, ct_hu, bone),
        "bins": hu_bin_errors(recon, ct_hu, patient_mask),
        "limitation": (
            "Measures self-consistency of CT under the project's slice resize path; "
            "does not include MRI resampling, model capacity, or MRI–CT correspondence error."
        ),
    }


def patient_bone_diagnostic(
    pred_hu: np.ndarray,
    gt_hu: np.ndarray,
    patient_mask: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    *,
    boundary_mm: float = DEFAULT_BOUNDARY_MM,
    bone_thr: float = BONE_HU_MIN,
) -> dict[str, Any]:
    """Full per-patient bone diagnostic bundle."""
    if pred_hu.shape != gt_hu.shape or gt_hu.shape != patient_mask.shape:
        raise ValueError("pred/gt/mask shape mismatch")
    ref_bone = bone_mask(gt_hu, patient_mask, bone_thr)
    cal = calibration_slope_intercept(pred_hu, gt_hu, ref_bone)
    overlap = bone_mask_overlap(pred_hu, gt_hu, patient_mask, bone_thr)
    bins = hu_bin_errors(pred_hu, gt_hu, patient_mask)
    bi = boundary_interior_errors(
        pred_hu, gt_hu, patient_mask, spacing_xyz, boundary_mm=boundary_mm, thr=bone_thr
    )
    bone_hu = hu_error_summary(pred_hu, gt_hu, ref_bone)
    # Low-HU inside real bone vs spatial omission proxy: FN voxels among ref bone.
    pred_in_ref_bone = pred_hu[ref_bone]
    return {
        "bone_hu": bone_hu,
        "calibration": cal,
        "mask_overlap": overlap,
        "hu_bins": bins,
        "boundary_interior": bi,
        "frac_ref_bone_pred_below_0": (
            float(np.mean(pred_in_ref_bone < 0)) if ref_bone.any() else float("nan")
        ),
        "frac_ref_bone_pred_soft_band": (
            float(np.mean((pred_in_ref_bone >= -500) & (pred_in_ref_bone < bone_thr)))
            if ref_bone.any()
            else float("nan")
        ),
    }


def flatten_patient_row(diag: dict[str, Any], *, model: str, patient_id: str, center: str) -> dict[str, Any]:
    """Flatten nested diagnostic dict into a CSV-friendly row."""
    row: dict[str, Any] = {"model": model, "patient_id": patient_id, "center": center}
    bh = diag["bone_hu"]
    for k, v in bh.items():
        row[f"bone_{k}"] = v
    cal = diag["calibration"]
    for k, v in cal.items():
        row[f"cal_{k}"] = v
    ov = diag["mask_overlap"]
    for k, v in ov.items():
        row[f"mask_{k}"] = v
    for bin_name, stats in diag["hu_bins"].items():
        for k in ("n_voxels", "mae_hu", "signed_mean_hu", "ref_mean_hu", "pred_mean_hu"):
            row[f"{bin_name}_{k}"] = stats[k]
    bi = diag["boundary_interior"]
    for part in ("interior", "boundary"):
        for k in ("n_voxels", "mae_hu", "signed_mean_hu"):
            row[f"{part}_{k}"] = bi[part][k]
    row["boundary_mm"] = bi["meta"]["boundary_mm"]
    row["frac_ref_bone_pred_below_0"] = diag["frac_ref_bone_pred_below_0"]
    row["frac_ref_bone_pred_soft_band"] = diag["frac_ref_bone_pred_soft_band"]
    return row
